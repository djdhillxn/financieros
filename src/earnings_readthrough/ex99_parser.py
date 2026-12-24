"""Form 8-K Item 2.02 & Exhibit 99.1 Structured Financial and Narrative Parser.

Extracts strictly point-in-time disclosures from SEC Form 8-K earnings submissions:
  1. Press-release issue dates from Item 2.02 prose and Exhibit 99.1 wire datelines.
  2. Clean `prose_narrative` separated from multi-row financial statement grids (preserving
     1-row layout/bullet tables and management quotes while eliminating `[NUM]` table walls).
  3. As-announced 3-month GAAP revenue (current quarter & prior-year comparative) from
     Exhibit 99.1 condensed income statement HTML tables (with Q4 table-header year fallback).
  4. Organic / constant-currency vs. GAAP consolidated revenue growth wedges (Channel c6).
  5. Forward next-quarter consolidated revenue guidance ranges ($ range, $ +/- band, YoY % range,
     across both prose and HTML guidance tables, strictly rejecting Full-Year ranges).
  6. Shared `parse_complete_8k_release` pipeline used across audit and async ingestion scripts.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import hashlib
import html
from html.parser import HTMLParser
import re
from typing import Any

from earnings_readthrough.entity_neuterer import (
    UniverseEntityGazetteer,
    neuter_release_text,
)

MONTH_MAP: dict[str, int] = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sept": 9,
    "sep": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}

MONTH_PATTERN = (
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December|"
    r"Jan\.?|Feb\.?|Mar\.?|Apr\.?|Jun\.?|Jul\.?|Aug\.?|Sept\.?|Sep\.?|Oct\.?|Nov\.?|Dec\.?)"
)

DATE_MDY_RE = re.compile(
    rf"\b({MONTH_PATTERN})\s+([0-3]?\d)\s*,\s*(20[12]\d)\b",
    re.IGNORECASE,
)

_STANDALONE_NUMERIC_CELL_RE = re.compile(
    r"^(?:\$?\s*\(?-?\d[\d,]*(?:\.\d+)?\)?\s*%?(?:\s*\([a-z0-9]\))?|"
    r"[\$%—–\-]+|n/?a|nm|\*+)$",
    re.IGNORECASE,
)


def parse_english_date(month_str: str, day_str: str, year_str: str) -> date | None:
    m_key = month_str.lower().rstrip(".")
    month = MONTH_MAP.get(m_key)
    if month is None:
        return None
    try:
        return date(int(year_str), month, int(day_str))
    except ValueError:
        return None


def _is_accounting_grid_table(rows: list[list[str]]) -> bool:
    """Distinguish multi-row numeric accounting tables from HTML bullet/layout wrapper tables.

    Many issuers wrap individual bullet points (`<tr><td>•</td><td>Narrative...</td></tr>`)
    inside 1-row or multi-row layout `<table>` tags. Those have long prose cells and < 2
    standalone numeric cells per row, so they MUST be kept in `prose_narrative`.
    True financial grids (Income Statements, Balance Sheets, Cash Flows, Reconciliations)
    contain >= 3 rows each with >= 2 standalone numeric/currency/percent cells.
    """
    if len(rows) < 3:
        return False

    numeric_grid_rows = 0
    total_numeric_cells = 0
    for row in rows:
        non_empty = [c.strip() for c in row if c.strip()]
        if len(non_empty) < 2:
            continue
        num_cells = sum(1 for c in non_empty if len(c) <= 24 and _STANDALONE_NUMERIC_CELL_RE.match(c))
        # Exclude rows containing a long narrative sentence (>= 16 words in a single cell)
        max_words = max((len(c.split()) for c in non_empty), default=0)
        if num_cells >= 2 and max_words < 16:
            numeric_grid_rows += 1
            total_numeric_cells += num_cells

    return numeric_grid_rows >= 3 or (numeric_grid_rows >= 2 and total_numeric_cells >= 6)


def _trim_safe_harbor_boilerplate(text: str, min_offset: int = 800) -> str:
    """Trim trailing PSLRA Forward-Looking Statements / Safe Harbor legal boilerplate when safe.

    Handles standard headers as well as prefix variants such as Texas Instruments'
    'Notice regarding forward-looking statements' and 'Information regarding forward-looking statements'.
    """
    pattern = re.compile(
        r"(?:^|\n)\s*(?:(?:(?:CAUTION(?:ARY)?|NOTICE|INFORMATION|SPECIAL\s+NOTE|NOTE|STATEMENT|ADVISORY)"
        r"(?:\s+(?:NOTE|STATEMENT|INFORMATION|LANGUAGE))?\s+(?:REGARDING|CONCERNING|ON)\s+)?"
        r"FORWARD[- ]LOOKING\s+(?:STATEMENTS|INFORMATION)|"
        r"SAFE\s+HARBOR(?:\s+STATEMENT|\s+PROVISION|\s+FOR\s+FORWARD[- ]LOOKING)?|"
        r"CAUTIONARY\s+(?:NOTE|STATEMENT|INFORMATION|LANGUAGE)\s*(?:(?:REGARDING|CONCERNING)\s+FORWARD[- ]LOOKING)?)\b",
        re.IGNORECASE,
    )
    for m in pattern.finditer(text):
        if m.start() < min_offset:
            continue
        tail_lower = text[m.start() : m.start() + 3200].lower()
        # Verify this is truly a legal safe-harbor section (mentions PSLRA, SEC filings, or actual results differing)
        # or sits near the end of the narrative, and no Business Outlook section follows after it.
        is_legal_block = any(
            kw in tail_lower
            for kw in (
                "differ materially",
                "litigation reform act",
                "risks and uncertainties",
                "undue reliance",
                "form 10-k",
                "sec filings",
                "obligation to update",
            )
        ) or (len(text) - m.start() < 8000)
        if not is_legal_block:
            continue
        if not re.search(
            r"\n\s*(?:business\s+outlook|(?:third|fourth|first|second)\s+quarter[^\n]{0,40}(?:outlook|guidance))",
            tail_lower,
        ):
            return text[: m.start()].rstrip()
    return text


@dataclass(frozen=True)
class ParsedHTMLDocument:
    full_text: str
    prose_narrative: str
    tables: list[list[list[str]]]
    table_captions: list[str]


class _StructuredHTMLParser(HTMLParser):
    """Extracts full text, table-stripped prose narrative, and 2D tables while skipping iXBRL hidden blocks."""

    SKIP_TAGS = frozenset({"style", "script", "head", "title", "ix:header", "ix:hidden"})
    BLOCK_TAGS = frozenset(
        {"p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "br", "hr", "ul", "ol", "blockquote", "section", "article"}
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._pre_depth = 0
        self._saw_block_tag = False
        self._in_table = 0
        self._in_cell = False
        self._current_cell: list[str] = []
        self._current_colspan = 1
        self._current_row: list[str] = []
        self._current_table: list[list[str]] = []
        self._current_table_caption: str = ""
        self._current_table_text_chunks: list[str] = []
        self.tables: list[list[list[str]]] = []
        self.table_captions: list[str] = []
        self._text_chunks: list[str] = []
        self._prose_chunks: list[str] = []

    def _append_chunk(self, s: str) -> None:
        self._text_chunks.append(s)
        if self._in_table > 0:
            self._current_table_text_chunks.append(s)
        else:
            self._prose_chunks.append(s)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self.SKIP_TAGS or t.startswith("ix:hidden"):
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if t == "pre":
            self._pre_depth += 1
            self._append_chunk("\n")
            return
        if t == "table":
            self._saw_block_tag = True
            if self._in_table == 0:
                recent_tail = "".join(self._text_chunks[-60:])
                self._current_table_caption = " ".join(recent_tail.split())[-450:]
                self._current_table = []
                self._current_table_text_chunks = ["\n"]
            self._in_table += 1
            self._text_chunks.append("\n")
            return
        if t in self.BLOCK_TAGS:
            self._saw_block_tag = True
            self._append_chunk("\n")
        if t == "tr" and self._in_table == 1:
            self._current_row = []
        elif t in {"td", "th"} and self._in_table == 1:
            self._in_cell = True
            self._current_cell = []
            colspan = 1
            for k, v in attrs:
                if k.lower() == "colspan" and v and v.isdigit():
                    colspan = min(max(int(v), 1), 12)
            self._current_colspan = colspan

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self.SKIP_TAGS or t.startswith("ix:hidden"):
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return
        if t == "pre":
            if self._pre_depth > 0:
                self._pre_depth -= 1
            self._append_chunk("\n")
            return
        if t in {"td", "th"} and self._in_table == 1 and self._in_cell:
            cell_txt = " ".join("".join(self._current_cell).split())
            self._current_row.append(cell_txt)
            for _ in range(self._current_colspan - 1):
                self._current_row.append("")
            self._in_cell = False
            self._append_chunk(" ")
        elif t == "tr" and self._in_table == 1:
            if any(c.strip() for c in self._current_row):
                self._current_table.append(self._current_row)
            self._append_chunk("\n")
        elif t == "table":
            if self._in_table == 1:
                if self._current_table:
                    self.table_captions.append(self._current_table_caption or "")
                    self.tables.append(self._current_table)
                    if not _is_accounting_grid_table(self._current_table):
                        self._prose_chunks.extend(self._current_table_text_chunks)
                        self._prose_chunks.append("\n")
                else:
                    self._prose_chunks.extend(self._current_table_text_chunks)
                self._current_table_text_chunks = []
            if self._in_table > 0:
                self._in_table -= 1
        elif t in self.BLOCK_TAGS:
            self._append_chunk("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._saw_block_tag and self._pre_depth == 0:
            cleaned = re.sub(r"[\r\n\t\xa0]+", " ", data)
        else:
            cleaned = data.replace("\xa0", " ")
        self._append_chunk(cleaned)
        if self._in_cell:
            self._current_cell.append(cleaned)

    @staticmethod
    def _normalize_chunks(chunks: list[str]) -> str:
        raw = html.unescape("".join(chunks))
        lines = [" ".join(line.split()) for line in raw.splitlines()]
        return "\n".join(line for line in lines if line)

    def get_clean_text(self) -> str:
        return self._normalize_chunks(self._text_chunks)

    def get_prose_narrative(self) -> str:
        prose = self._normalize_chunks(self._prose_chunks)
        return _trim_safe_harbor_boilerplate(prose)


def parse_html_document_structured(raw_html: str) -> ParsedHTMLDocument:
    parser = _StructuredHTMLParser()
    parser.feed(raw_html)
    parser.close()
    full_txt = parser.get_clean_text()
    prose_txt = parser.get_prose_narrative()
    # Fallback if an unusual release wrapped 100% of prose inside giant mixed tables
    if len(prose_txt) < 350 and len(full_txt) > 800:
        prose_txt = _trim_safe_harbor_boilerplate(full_txt)
    return ParsedHTMLDocument(
        full_text=full_txt,
        prose_narrative=prose_txt,
        tables=parser.tables,
        table_captions=parser.table_captions,
    )


def parse_html_document(raw_html: str) -> tuple[str, list[list[list[str]]]]:
    """Backward-compatible 2-tuple wrapper returning `(full_text, tables)`."""
    doc = parse_html_document_structured(raw_html)
    return doc.full_text, doc.tables


def rank_candidate_earnings_exhibits(index_json: dict[str, Any], primary_doc: str = "") -> list[str]:
    """Rank all candidate Exhibit 99* HTML/text files in an 8-K directory so multi-exhibit filings
    (e.g., EX-99.1 call notice or cover note + EX-99.2 actual financial tables) are all screened.
    """
    items = index_json.get("directory", {}).get("item", [])
    candidates: list[tuple[int, int, str]] = []
    for it in items:
        name = str(it.get("name", ""))
        lower = name.lower()
        if not lower.endswith((".htm", ".html", ".txt")):
            continue
        if name == primary_doc or lower.endswith(("-index.htm", "-index.html", "-index-headers.html")):
            continue
        if lower.startswith("r") and lower[1:].split(".")[0].isdigit():
            continue
        score = 0
        if re.search(r"99[\._\-]?0?1\b|ex991|991", lower):
            score += 100
        elif "99" in lower:
            if re.search(r"99[\._\-]?0?[2345]\b|ex99[2345]", lower):
                score += 45
            else:
                score += 75
        if any(tok in lower for tok in ("er", "earn", "press", "release", "pr", "fin", "q1", "q2", "q3", "q4")):
            score += 25
        if any(tok in lower for tok in ("slide", "pres", "deck", "script", "transcript")):
            score -= 35
        size_raw = str(it.get("size", "0")).replace(",", "")
        size_val = int(size_raw) if size_raw.isdigit() else 0
        if score > 0:
            candidates.append((score, size_val, name))

    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [c[2] for c in candidates]


def select_earnings_exhibit_filename(index_json: dict[str, Any], primary_doc: str = "") -> str | None:
    """Choose the top-ranked Exhibit 99.1 earnings press release HTML/text file from EDGAR index.json."""
    ranked = rank_candidate_earnings_exhibits(index_json, primary_doc=primary_doc)
    return ranked[0] if ranked else None


def extract_item202_issue_date(eight_k_text: str, period_end: date | None = None) -> date | None:
    """Extract explicit press-release issue date from Form 8-K Item 2.02 prose."""
    m_sec = re.search(r"Item\s+2\.02\b", eight_k_text, re.IGNORECASE)
    window = eight_k_text[m_sec.start() : m_sec.start() + 2500] if m_sec else eight_k_text[:4000]

    patterns = [
        rf"\bOn\s+({MONTH_PATTERN})\s+([0-3]?\d)\s*,\s*(20[12]\d)\b[^\n]{{0,240}}?\b(?:issued|furnished|released|announced|published)\b",
        rf"\b(?:press\s+release|news\s+release|release)\s+dated\s+(?:as\s+of\s+)?({MONTH_PATTERN})\s+([0-3]?\d)\s*,\s*(20[12]\d)\b",
        rf"\bdated\s+({MONTH_PATTERN})\s+([0-3]?\d)\s*,\s*(20[12]\d)\b[^\n]{{0,180}}?\b(?:announcing|reporting|financial\s+results)\b",
    ]
    for pat in patterns:
        for m in re.finditer(pat, window, re.IGNORECASE):
            d = parse_english_date(m.group(1), m.group(2), m.group(3))
            if d is not None and (period_end is None or d > period_end):
                return d
    return None


def extract_ex99_dateline_date(ex99_text: str, period_end: date | None = None) -> date | None:
    """Extract wire dateline date from the opening header of an Exhibit 99.1 earnings release."""
    head = ex99_text[:3000]
    wire_patterns = [
        rf"(?:[A-Z][A-Za-z\.\s]{{2,30}},\s*)?({MONTH_PATTERN})\s+([0-3]?\d)\s*,\s*(20[12]\d)\s*(?:--|—|–|/PRNewswire|\(BUSINESS\s+WIRE\)|\(GLOBE\s+NEWSWIRE\)|-)",
        rf"\((?:BUSINESS\s+WIRE|GLOBE\s+NEWSWIRE|PRNewswire)\)\s*(?:--|—|–|-)?\s*({MONTH_PATTERN})\s+([0-3]?\d)\s*,\s*(20[12]\d)",
        rf"\(({MONTH_PATTERN})\s+([0-3]?\d)\s*,\s*(20[12]\d)\)\s*(?:--|—|–|-)",
    ]
    for pat in wire_patterns:
        for m in re.finditer(pat, head):
            d = parse_english_date(m.group(1), m.group(2), m.group(3))
            if d is not None and (period_end is None or d > period_end):
                return d

    for m in DATE_MDY_RE.finditer(head[:550]):
        prefix = head[max(0, m.start() - 45) : m.start()].lower()
        suffix = head[m.end() : min(len(head), m.end() + 55)].lower()
        if any(
            w in prefix
            for w in (
                "ended",
                "ending",
                "as of",
                "through",
                "prior",
                "payable",
                "record",
                "acquired",
                "acquisition",
                "completed",
                "closed",
                "effective",
                "host",
                "hold",
                "call on",
                "webcast on",
                "maturity",
                "due",
                "scheduled for",
            )
        ):
            continue
        if any(w in suffix for w in ("dividend", "conference call", "webcast", "maturity", "notes due")):
            continue
        d = parse_english_date(m.group(1), m.group(2), m.group(3))
        if d is not None and (period_end is None or (d - period_end).days > 4):
            return d
    return None


_SPLIT_OPEN_PAREN_NUM_RE = re.compile(r"^\$?\s*\(\s*(\d[\d,]*(?:\.\d+)?)$")
_SPLIT_CLOSE_PAREN_RE = re.compile(r"^\)(?:\s*\([a-z0-9]+\))?\s*(%)?$", re.IGNORECASE)
_CHANGE_COL_HEADER_RE = re.compile(
    r"^(?:%\s*(?:change|chg|var|variance|inc|dec)|"
    r"(?:change|chg|variance)\s*\(?%\)?|"
    r"\$\s*(?:change|chg|variance)|"
    r"(?:change|chg)\s*\(\$\)|"
    r"fav\s*/\s*\(?unfav\)?|"
    r"b\s*/\s*\(w\)|"
    r"bps|pts|%|\+\s*/\s*-)$",
    re.IGNORECASE,
)
_SHORTHAND_QY_TOKEN_RE = re.compile(
    r"\b(?:([1-4])\s*Q|Q\s*([1-4]))\s*['’]?(20[012]\d|[12]\d)\b",
    re.IGNORECASE,
)
_WORDED_QY_TOKEN_RE = re.compile(
    r"\b(first|second|third|fourth)\s+(?:fiscal\s+)?quarter(?:\s+of|\s+ended)?\s+['’]?(20[012]\d|[12]\d)\b",
    re.IGNORECASE,
)
_YTD_ONLY_CELL_RE = re.compile(
    r"\b(?:six\s+months|nine\s+months|twelve\s+months|year\s+ended|years\s+ended|"
    r"full[- ]year|[12]h\s*['’]?\d{2,4}|[69]m\s*['’]?\d{2,4}|fy\s*['’]?\d{2,4})\b",
    re.IGNORECASE,
)
_NON_USD_TABLE_UNIT_RE = re.compile(
    r"(?:\bin\s+(?:millions|thousands|billions)\s+of\s+"
    r"(?:canadian\s+dollars|euros|pounds|sterling|yen|renminbi|yuan|swiss\s+francs)\b|"
    r"\bcanadian\s+dollars\b|"
    r"\breporting\s+currency\s*:\s*(?:cad|eur|gbp|jpy|chf|cny)\b|"
    r"\(\s*in\s+(?:cad|eur|gbp|jpy|chf|rmb|cny)\b|"
    r"\bc\$\s*in\s+(?:millions|thousands|billions)\b|"
    r"€\s*in\s+(?:millions|thousands|billions)\b|"
    r"£\s*in\s+(?:millions|thousands|billions)\b)",
    re.IGNORECASE,
)


def _normalize_2_or_4_digit_year(yr_s: str) -> int:
    v = int(yr_s)
    return (2000 + v) if v < 100 else v


def _extract_cell_period_tokens(cell: str, allow_ytd_cells: bool = True) -> list[tuple[int | None, int]]:
    """Parse `(quarter_1_to_4_or_None, four_digit_year)` tokens from a table header cell."""
    s = cell.strip()
    if not s:
        return []
    if not allow_ytd_cells and _YTD_ONLY_CELL_RE.search(s):
        return []

    tokens: list[tuple[int | None, int]] = []
    for m in _SHORTHAND_QY_TOKEN_RE.finditer(s):
        q_num = int(m.group(1) or m.group(2))
        tokens.append((q_num, _normalize_2_or_4_digit_year(m.group(3))))
    if tokens:
        return tokens

    q_word_map = {"first": 1, "second": 2, "third": 3, "fourth": 4}
    for m in _WORDED_QY_TOKEN_RE.finditer(s):
        q_num = q_word_map[m.group(1).lower()]
        tokens.append((q_num, _normalize_2_or_4_digit_year(m.group(2))))
    if tokens:
        return tokens

    for m in DATE_MDY_RE.finditer(s):
        d = parse_english_date(m.group(1), m.group(2), m.group(3))
        if d is not None:
            tokens.append(((d.month - 1) // 3 + 1, d.year))
    if tokens:
        return tokens

    for yr_m in re.finditer(r"\b(20[012]\d)\b", s):
        tokens.append((None, int(yr_m.group(1))))
    return tokens


def _parse_numeric_cell(cell: str) -> float | None:
    s = cell.strip()
    if not s or s in {"-", "—", "–", "$", "%", "N/A", "n/a", "*"}:
        return None
    s = s.replace("$", "").replace(",", "").strip()
    if "%" in s:
        return None
    neg = False
    if s.startswith("(") and s.endswith(")"):
        neg = True
        s = s[1:-1].strip()
    s = re.sub(r"\s+\(\d+\)$", "", s)
    if not re.fullmatch(r"-?\d+(?:\.\d+)?", s):
        return None
    val = float(s)
    return -val if neg else val


def _collapse_row_numbers_with_raw(
    row: list[str],
    excluded_cols: set[int] | None = None,
) -> list[tuple[int, float, str]]:
    """Extract `(col_index, numeric_value, raw_cell)` triples, stitching Workiva split-parenthesis negatives."""
    nums: list[tuple[int, float, str]] = []
    n = len(row)
    idx = 0
    while idx < n:
        if excluded_cols and idx in excluded_cols:
            idx += 1
            continue
        cell = row[idx]
        s = cell.strip()
        m_open = _SPLIT_OPEN_PAREN_NUM_RE.match(s)
        if m_open:
            close_idx: int | None = None
            close_pct = False
            for j in range(idx + 1, min(idx + 3, n)):
                sj = row[j].strip()
                if not sj:
                    continue
                m_close = _SPLIT_CLOSE_PAREN_RE.match(sj)
                if m_close:
                    close_idx = j
                    close_pct = bool(m_close.group(1))
                break
            if close_idx is not None:
                if close_pct:
                    idx = close_idx + 1
                    continue
                next_after_close = ""
                for k in range(close_idx + 1, min(close_idx + 3, n)):
                    if row[k].strip():
                        next_after_close = row[k].strip()
                        break
                if next_after_close in {"%", "pts", "bps"}:
                    idx = close_idx + 1
                    continue
                val = -float(m_open.group(1).replace(",", ""))
                nums.append((idx, val, f"({m_open.group(1)})"))
                idx = close_idx + 1
                continue

        val_single = _parse_numeric_cell(cell)
        if val_single is not None:
            next_non_empty = ""
            for j in range(idx + 1, min(idx + 3, n)):
                if row[j].strip():
                    next_non_empty = row[j].strip()
                    break
            if next_non_empty not in {"%", "pts", "bps"}:
                nums.append((idx, val_single, s))
        idx += 1
    return nums


def _collapse_row_numbers(
    row: list[str],
    excluded_cols: set[int] | None = None,
) -> list[tuple[int, float]]:
    """Extract (col_index, numeric_value) pairs from a table row, skipping standalone $, % and change columns."""
    return [(idx, val) for idx, val, _ in _collapse_row_numbers_with_raw(row, excluded_cols=excluded_cols)]


REVENUE_ROW_LABELS = (
    "total operating revenue",
    "total operating revenues",
    "total sales and revenues",
    "consolidated sales and revenues",
    "total revenues",
    "total revenue",
    "total net revenue",
    "total net revenues",
    "total net sales",
    "sales and revenues",
    "net revenues",
    "net revenue",
    "net sales",
    "operating revenues",
    "operating revenue",
    "revenues",
    "revenue",
)


@dataclass(frozen=True)
class TableRevenueExtraction:
    current_3m_revenue_usd: float
    prior_year_3m_revenue_usd: float | None
    yoy_growth_pp: float | None
    unit_multiplier: float
    matched_row_label: str
    has_explicit_3m_header: bool = True
    has_explicit_unit_header: bool = True
    quarantine_reason: str | None = None


def extract_table_3m_revenue(
    tables: list[list[list[str]]],
    period_end: date,
    full_text: str = "",
    table_captions: list[str] | None = None,
) -> TableRevenueExtraction | None:
    """Locate the Condensed Consolidated Statements of Operations table and parse 3M GAAP revenue.

    Includes automatic Q4 year-anchor fallback if an approximate post-Feb filing-derived `period_end`
    lands in year `Y` while the table headers report `Three Months Ended December 31, Y-1 and Y-2`.
    """
    base_cur_yr = str(period_end.year)
    base_prev_yr = str(period_end.year - 1)
    fallback_cur_yr = str(period_end.year - 1)
    fallback_prev_yr = str(period_end.year - 2)

    doc_lower = full_text.lower()
    doc_has_unit = any(
        u in doc_lower
        for u in (
            "in thousands",
            "($000",
            "$ in thousands",
            "in millions",
            "millions of dollars",
            "in billions",
            "billions of dollars",
        )
    )
    if "(in billions" in doc_lower and "(in millions" not in doc_lower:
        doc_default_mult = 1_000_000_000.0
    elif "(in thousands" in doc_lower and "(in millions" not in doc_lower:
        doc_default_mult = 1_000.0
    else:
        doc_default_mult = 1_000_000.0

    scored_candidates: list[tuple[int, TableRevenueExtraction]] = []

    for tbl_idx, tbl in enumerate(tables):
        if len(tbl) < 4:
            continue
        header_rows = tbl[: min(8, len(tbl))]
        header_blob = " ".join(" ".join(r) for r in header_rows).lower()
        cap_lower = (
            table_captions[tbl_idx].lower()[-320:]
            if (table_captions is not None and tbl_idx < len(table_captions) and table_captions[tbl_idx])
            else ""
        )
        unit_ctx = f"{header_blob} {cap_lower}".strip()

        if "balance sheet" in header_blob and "operations" not in header_blob and "income" not in header_blob:
            continue
        if "guidance" in header_blob or "outlook" in header_blob:
            continue
        if "consolidating data" in header_blob or "consolidating adjustments" in header_blob:
            continue
        if re.match(r"^\s*(?:non[- ]?gaap|adjusted)\b", header_blob):
            continue

        mult = doc_default_mult
        has_tbl_unit = False
        if any(u in unit_ctx for u in ("in thousands", "($000", "$ in thousands", "thousands of dollars")):
            mult = 1_000.0
            has_tbl_unit = True
        elif any(u in unit_ctx for u in ("in billions", "$ in billions", "billions of dollars", "($ billions")):
            mult = 1_000_000_000.0
            has_tbl_unit = True
        elif any(u in unit_ctx for u in ("in millions", "$ in millions", "millions of dollars", "($ millions", "($mm)")):
            mult = 1_000_000.0
            has_tbl_unit = True
        elif "(in dollars" in unit_ctx or "amounts in dollars" in unit_ctx:
            mult = 1.0
            has_tbl_unit = True

        is_non_usd_currency = bool(
            _NON_USD_TABLE_UNIT_RE.search(unit_ctx)
            and "u.s. dollar" not in unit_ctx
            and "us dollar" not in unit_ctx
            and "in usd" not in unit_ctx
        )

        excluded_cols: set[int] = set()
        for hr in header_rows[:5]:
            for col_i, hc in enumerate(hr):
                hc_s = " ".join(hc.strip().split())
                if hc_s and len(hc_s) <= 28 and _CHANGE_COL_HEADER_RE.match(hc_s):
                    excluded_cols.add(col_i)

        full_blob = " ".join(" ".join(r) for r in tbl[:25]).lower()
        is_income_stmt = sum(
            kw in full_blob
            for kw in ("operating income", "net income", "cost of", "operating expenses", "gross profit", "diluted")
        )
        if is_income_stmt == 0:
            continue

        has_shorthand_q = bool(
            re.search(
                r"\b(?:[1-4]q\s*['’]?\d{2,4}|q[1-4]\s*['’]?\d{2,4}|(?:first|second|third|fourth)\s+quarter)\b",
                header_blob,
            )
        )
        has_three_months = (
            "three months" in header_blob
            or "three and " in header_blob
            or "quarter ended" in header_blob
            or "quarters ended" in header_blob
            or "13 weeks" in header_blob
            or "12 weeks" in header_blob
            or has_shorthand_q
        )
        has_only_ytd_or_fy = (not has_three_months) and bool(_YTD_ONLY_CELL_RE.search(header_blob))
        if has_only_ytd_or_fy:
            continue
        col_hdr_blob = " ".join(
            " ".join(r) for r in header_rows if "three and " not in " ".join(r).lower()
        ).lower()
        three_m_pos = col_hdr_blob.find("three months")
        ytd_pos_candidates = [
            p
            for p in (
                col_hdr_blob.find("six months"),
                col_hdr_blob.find("nine months"),
                col_hdr_blob.find("twelve months"),
                col_hdr_blob.find("year ended"),
            )
            if p >= 0
        ]
        three_m_is_second_pair = bool(
            three_m_pos >= 0 and ytd_pos_candidates and min(ytd_pos_candidates) < three_m_pos
        )

        # Collect all 4-digit and 2-digit shorthand years across header rows; fall back to {Y-1, Y-2}
        # when a Feb/Mar Q4 filing had an approximate period_end in year Y and Y never appears in the header.
        all_hdr_years: list[str] = []
        col_period_tokens: list[tuple[int | None, int]] = []
        for hr in header_rows[:5]:
            # Stop scanning header rows once we hit the revenue data row itself
            first_non_empty = next((c.strip().lower() for c in hr if c.strip()), "")
            if any(first_non_empty.startswith(lbl) for lbl in ("total operating revenue", "total revenue", "net sales", "revenues")):
                break
            row_all_toks: list[tuple[int | None, int]] = []
            row_3m_toks: list[tuple[int | None, int]] = []
            for c in hr:
                t_all = _extract_cell_period_tokens(c, allow_ytd_cells=True)
                t_3m = _extract_cell_period_tokens(c, allow_ytd_cells=False)
                row_all_toks.extend(t_all)
                row_3m_toks.extend(t_3m)
                for _, yr_i in t_all:
                    all_hdr_years.append(str(yr_i))
            chosen_row_toks = row_3m_toks if len(row_3m_toks) >= 2 else row_all_toks
            if len(chosen_row_toks) >= 2 and not col_period_tokens:
                col_period_tokens = chosen_row_toks

        if base_cur_yr not in all_hdr_years and fallback_cur_yr in all_hdr_years and fallback_prev_yr in all_hdr_years:
            cur_yr, prev_yr = fallback_cur_yr, fallback_prev_yr
        else:
            cur_yr, prev_yr = base_cur_yr, base_prev_yr

        source_years = [str(y) for _, y in col_period_tokens] if col_period_tokens else all_hdr_years
        year_tokens = [ym for ym in source_years if ym in {cur_yr, prev_yr}]
        ascending_years = (
            len(year_tokens) >= 2 and year_tokens[0] == prev_yr and year_tokens[1] == cur_yr
        )

        for r in tbl:
            label_cells = [c.strip() for c in r[:3] if c.strip() and _parse_numeric_cell(c) is None and c.strip() != "$"]
            if not label_cells:
                continue
            raw_label = label_cells[0]
            norm_label = re.sub(r"[^a-z\s]", "", raw_label.lower()).strip()
            norm_label = " ".join(norm_label.split())
            if not norm_label:
                continue
            if any(bad in norm_label for bad in ("adjusted", "non gaap", "nongaap", "deferred", "cost of", "per share")):
                continue

            label_rank = -1
            for rk, target_lbl in enumerate(REVENUE_ROW_LABELS):
                if norm_label == target_lbl:
                    label_rank = 100 - rk
                    break
            if label_rank < 0:
                continue

            row_triples = _collapse_row_numbers_with_raw(r, excluded_cols=excluded_cols)
            row_has_decimals = any("." in raw_s for _, _, raw_s in row_triples)
            min_cell_val = 0.05 if mult >= 1e9 else 10.0
            raw_nums: list[float] = []
            for c_idx, v, raw_s in row_triples:
                if v <= min_cell_val:
                    continue
                # Guard "in billions" rows against bare integer footnote markers ("1", "2") before "$4.25"
                if (
                    mult >= 1e9
                    and row_has_decimals
                    and 1.0 <= v <= 9.0
                    and "." not in raw_s
                    and "$" not in raw_s
                    and (c_idx == 0 or r[c_idx - 1].strip() != "$")
                ):
                    continue
                raw_nums.append(v)

            if not raw_nums:
                continue
            if raw_nums[0] >= 5_000:
                nums = [v for v in raw_nums if v not in {100.0, 100}]
            else:
                nums = raw_nums

            if len(nums) >= 3 and len(year_tokens) >= 3 and year_tokens[:3] == [cur_yr, cur_yr, prev_yr]:
                cur_val_raw = nums[0]
                prior_val_raw = nums[2]
            elif len(nums) == 3 and len(year_tokens) == 3 and year_tokens[:3] == [prev_yr, cur_yr, cur_yr]:
                cur_val_raw = nums[2]
                prior_val_raw = nums[0]
            elif three_m_is_second_pair and len(nums) >= 4:
                pair = nums[2:4]
                cur_val_raw, prior_val_raw = pair[0], pair[1]
                if ascending_years:
                    cur_val_raw, prior_val_raw = prior_val_raw, cur_val_raw
            else:
                pair = nums[:2]
                cur_val_raw = pair[0]
                prior_val_raw = pair[1] if len(pair) >= 2 else None
                if ascending_years and prior_val_raw is not None:
                    cur_val_raw, prior_val_raw = prior_val_raw, cur_val_raw

            if has_tbl_unit:
                eff_mult = mult
                has_unit_resolved = True
            elif cur_val_raw >= 10_000_000:
                eff_mult = 1.0
                has_unit_resolved = True
            elif doc_has_unit:
                eff_mult = doc_default_mult
                has_unit_resolved = True
            else:
                eff_mult = mult
                has_unit_resolved = False

            cur_usd = cur_val_raw * eff_mult
            raw_prior_nonpos = (prior_val_raw is not None and prior_val_raw <= 0)
            prior_usd = (prior_val_raw * eff_mult) if (prior_val_raw is not None and prior_val_raw > 0) else None
            if prior_usd is not None and not (0.2 <= cur_usd / prior_usd <= 5.0):
                prior_usd = None

            q_reason: str | None = None
            if is_non_usd_currency:
                q_reason = "non_usd_currency_table"
            elif not has_unit_resolved:
                q_reason = "ambiguous_table_units"
            elif raw_prior_nonpos:
                q_reason = "nonpositive_prior_year_base"

            yoy_pp = (
                round(100.0 * (cur_usd - prior_usd) / prior_usd, 4)
                if (prior_usd is not None and prior_usd > 0)
                else None
            )
            table_score = (
                label_rank
                + (40 if has_three_months else 0)
                + 10 * is_income_stmt
                + (15 if q_reason is None else -50)
            )
            cand = TableRevenueExtraction(
                current_3m_revenue_usd=cur_usd,
                prior_year_3m_revenue_usd=prior_usd,
                yoy_growth_pp=yoy_pp,
                unit_multiplier=eff_mult,
                matched_row_label=raw_label,
                has_explicit_3m_header=bool(has_three_months),
                has_explicit_unit_header=has_unit_resolved,
                quarantine_reason=q_reason,
            )
            scored_candidates.append((table_score, cand))

    if not scored_candidates:
        return None
    scored_candidates.sort(key=lambda x: x[0], reverse=True)
    best_score, best_cand = scored_candidates[0]
    # Check for conflicting equal-priority rows differing by > 1% in the same release
    tied_conflicts = [
        c
        for sc, c in scored_candidates[1:]
        if sc == best_score
        and best_cand.current_3m_revenue_usd > 0
        and abs(c.current_3m_revenue_usd - best_cand.current_3m_revenue_usd) / best_cand.current_3m_revenue_usd > 0.01
    ]
    if tied_conflicts and best_cand.quarantine_reason is None:
        best_cand = TableRevenueExtraction(
            current_3m_revenue_usd=best_cand.current_3m_revenue_usd,
            prior_year_3m_revenue_usd=best_cand.prior_year_3m_revenue_usd,
            yoy_growth_pp=best_cand.yoy_growth_pp,
            unit_multiplier=best_cand.unit_multiplier,
            matched_row_label=best_cand.matched_row_label,
            has_explicit_3m_header=best_cand.has_explicit_3m_header,
            has_explicit_unit_header=best_cand.has_explicit_unit_header,
            quarantine_reason="conflicting_equal_priority_revenue_rows",
        )
    return best_cand


@dataclass(frozen=True)
class GuidanceRangeExtraction:
    basis: str  # "dollar_range" | "dollar_plus_minus" | "yoy_pct_range"
    low: float
    high: float
    midpoint: float
    unit: str  # "USD" | "pct"
    evidence_quote: str


_QUARTER_HORIZON_RE = re.compile(
    r"\b(?:(?:first|second|third|fourth|next)[-\s]+(?:fiscal\s+)?quarter|"
    r"[1-4]Q\s*['’]?\d{0,4}|Q[1-4](?:\s+20\d{2}|\s*['’]?\d{2})?|"
    r"(?:march|june|september|december)\s+quarter|"
    r"three\s+months\s+ending)\b",
    re.IGNORECASE,
)

_FULL_YEAR_HORIZON_RE = re.compile(
    r"\b(?:full[-\s]+year|fiscal[-\s]+year|annual|twelve\s+months\s+ending|FY\s*['’]?20?\d{2})\b",
    re.IGNORECASE,
)

_BACKWARD_GUIDANCE_RE = re.compile(
    r"\b(?:compared\s+(?:to|with)|versus\s+(?:our|the\s+company['’]?s)\s+guidance|"
    r"above\s+(?:the\s+midpoint\s+of\s+)?(?:our|prior)\s+guidance|"
    r"exceed(?:s|ed)\s+guidance|consistent\s+with\s+our\s+guidance|achieved\s+.*guidance)\b",
    re.IGNORECASE,
)

_NON_TOPLINE_REVENUE_QUALIFIERS = (
    "unit revenue",
    "trasm",
    "prasm",
    "rasm",
    "comparable sales",
    "comparable restaurant",
    "same-store",
    "systemwide sales",
    "system sales",
    "subscription revenue",
    "subscription revenues",
    "deferred revenue",
    "crpo",
    "remaining performance",
    "operating income",
    "operating margin",
    "gross margin",
    "gross profit",
    "operating expense",
    "per share",
    "diluted share",
    "eps",
)


def _unit_to_mult(unit_str: str | None, fallback_mult: float | None = None) -> float | None:
    if not unit_str:
        return fallback_mult
    u = unit_str.strip().lower()
    if u in {"billion", "billions", "b"}:
        return 1e9
    if u in {"million", "millions", "m"}:
        return 1e6
    if u in {"thousand", "thousands", "k"}:
        return 1e3
    return fallback_mult


def _passes_quarterly_usd_bounds(
    lo: float,
    hi: float,
    ref_quarterly_rev_usd: float | None,
) -> bool:
    if not (0.0 < lo <= hi):
        return False
    if (hi - lo) / lo > 0.40:
        return False
    # Consolidated quarterly revenue of $100M+ TTM issuers is at least $10M (blocks EPS ranges like $1.70-$2.00)
    if lo < 10_000_000.0:
        return False
    if ref_quarterly_rev_usd is not None and ref_quarterly_rev_usd > 0:
        ratio = (0.5 * (lo + hi)) / ref_quarterly_rev_usd
        # Blocks Full-Year (~4x quarterly revenue) and tiny sub-segment ranges!
        if not (0.45 <= ratio <= 1.85):
            return False
    return True


def _extract_guidance_from_tables(
    tables: list[list[list[str]]],
    table_captions: list[str] | None,
    ref_quarterly_rev_usd: float | None,
) -> GuidanceRangeExtraction | None:
    captions = table_captions or [""] * len(tables)
    for idx, tbl in enumerate(tables):
        if len(tbl) < 2 or len(tbl) > 20:
            continue
        cap = captions[idx] if idx < len(captions) else ""
        hdr_blob = " ".join(" ".join(r) for r in tbl[: min(3, len(tbl))])
        ctx = f"{cap} {hdr_blob}".strip()
        ctx_low = ctx.lower()

        # Skip historical financial statements
        if any(h in ctx_low for h in ("three months ended", "quarters ended", "six months ended", "nine months ended", "balance sheet")):
            continue
        has_forward_kw = any(k in ctx_low for k in ("guidance", "outlook", "forecast", "projected", "three months ending"))
        if not has_forward_kw and not _QUARTER_HORIZON_RE.search(hdr_blob):
            continue

        # Ensure table context is quarterly (and NOT a Full-Year guidance table!)
        if _FULL_YEAR_HORIZON_RE.search(hdr_blob):
            continue
        if not _QUARTER_HORIZON_RE.search(hdr_blob):
            # Check the closest sentence in caption right before the table
            tail_cap = cap[-240:]
            if not _QUARTER_HORIZON_RE.search(tail_cap):
                continue
            # If caption mentions both "third quarter and full year", make sure full-year isn't last
            q_matches = list(_QUARTER_HORIZON_RE.finditer(tail_cap))
            fy_matches = list(_FULL_YEAR_HORIZON_RE.finditer(tail_cap))
            if fy_matches and q_matches and fy_matches[-1].start() > q_matches[-1].start():
                continue

        tbl_mult: float | None = None
        if "in billions" in ctx_low or "$ billions" in ctx_low:
            tbl_mult = 1e9
        elif "in millions" in ctx_low or "$ millions" in ctx_low or "($ millions" in ctx_low:
            tbl_mult = 1e6

        for r in tbl:
            non_empty = [c.strip() for c in r if c.strip()]
            if len(non_empty) < 2:
                continue
            raw_lbl = non_empty[0]
            norm_lbl = re.sub(r"\b(?:yoy|year[- ]over[- ]year|y/y|gaap|growth)\b", "", raw_lbl.lower())
            norm_lbl = " ".join(re.sub(r"[^a-z\s]", " ", norm_lbl).split())
            if norm_lbl not in {
                "revenue",
                "revenues",
                "total revenue",
                "total revenues",
                "total operating revenue",
                "net sales",
                "total net sales",
            }:
                continue

            val_blob = " | ".join(non_empty[1:])
            quote = f"{raw_lbl}: {non_empty[1]}"

            # 1) Table dollar range: "$1,700 to $1,800 million" or "$12.5-13.5 billion"
            m_dr = re.search(
                r"\$\s*([\d,]+(?:\.\d+)?)\s*(billion|million)?\s*(?:to|and|–|—|-)\s*\$?\s*([\d,]+(?:\.\d+)?)\s*(billion|million)?",
                val_blob,
                re.IGNORECASE,
            )
            if m_dr:
                m2 = _unit_to_mult(m_dr.group(4), tbl_mult)
                m1 = _unit_to_mult(m_dr.group(2), m2)
                if m1 and m2:
                    lo = float(m_dr.group(1).replace(",", "")) * m1
                    hi = float(m_dr.group(3).replace(",", "")) * m2
                    if _passes_quarterly_usd_bounds(lo, hi, ref_quarterly_rev_usd):
                        return GuidanceRangeExtraction("dollar_range", lo, hi, 0.5 * (lo + hi), "USD", quote[:220])

            # 2) Table YoY % range: "Up 2% - 4%" or "13% - 15%"
            if "%" in val_blob or "percent" in val_blob.lower() or "yoy" in raw_lbl.lower():
                m_pr = re.search(
                    r"\b(up|down|increase|decrease|\+|-)?\s*(\d+(?:\.\d+)?)\s*(?:%|percent)?\s*(?:to|–|—|-)\s*(up|down|-)?\s*(\d+(?:\.\d+)?)\s*(?:%|percent)",
                    val_blob,
                    re.IGNORECASE,
                )
                if m_pr:
                    s1 = -1.0 if (m_pr.group(1) or "").lower() in {"down", "decrease", "-"} else 1.0
                    s2 = -1.0 if (m_pr.group(3) or "").lower() in {"down", "-"} else s1
                    v1, v2 = s1 * float(m_pr.group(2)), s2 * float(m_pr.group(4))
                    lo, hi = min(v1, v2), max(v1, v2)
                    if -60.0 <= lo <= hi <= 150.0 and (hi - lo) <= 25.0:
                        return GuidanceRangeExtraction("yoy_pct_range", lo, hi, 0.5 * (lo + hi), "pct", quote[:220])

    return None


_SENTENCE_SPLIT_RE = re.compile(
    r"(?<!\bInc)(?<!\bCorp)(?<!\bCo)(?<!\bLtd)(?<!\bvs)(?<!\bapprox)(?<!\bJan)(?<!\bFeb)(?<!\bMar)"
    r"(?<!\bApr)(?<!\bJun)(?<!\bJul)(?<!\bAug)(?<!\bSep)(?<!\bSept)(?<!\bOct)(?<!\bNov)(?<!\bDec)"
    r"(?<=[a-z0-9%\)\"”’])[\.\!\?]\s+(?=[A-Z•▪◦“\"\(])"
)


def _split_prose_sentences(line: str) -> list[str]:
    return [seg.strip() for seg in _SENTENCE_SPLIT_RE.split(line) if seg.strip()]


def extract_forward_revenue_guidance(
    ex99_text: str,
    *,
    tables: list[list[list[str]]] | None = None,
    table_captions: list[str] | None = None,
    reference_quarterly_revenue_usd: float | None = None,
) -> GuidanceRangeExtraction | None:
    """Extract explicit next-quarter consolidated revenue guidance across prose bullets and HTML tables."""
    # 1. Section-aware prose line scan (tracks quarterly vs. full-year outlook subheaders!)
    active_section: str | None = None  # "quarter" | "full_year" | None
    section_ttl = 0

    p_dollar_range_expect_first = re.compile(
        r"(\b(?:expect|expects|expected|forecast|forecasting|guidance|outlook|project|projects|estimating|estimates)\b"
        r"[^\n]{0,120}?\b(?:total\s+|consolidated\s+)?(?:net\s+sales|revenue[s]?)\b[^\n]{0,80}?"
        r"\$\s*([\d,]+(?:\.\d+)?)\s*(billion|million)?\s*(?:to|and|–|—|-)\s*\$?\s*([\d,]+(?:\.\d+)?)\s*(billion|million))",
        re.IGNORECASE,
    )
    p_dollar_range_rev_first = re.compile(
        r"(\b(?:total\s+|consolidated\s+)?(?:net\s+sales|revenue[s]?)\s+"
        r"(?:is\s+expected\s+to\s+be\s+|expected\s+to\s+be\s+|is\s+projected\s+to\s+be\s+|to\s+be\s+|of\s+|in\s+the\s+range\s+of\s+|between\s+)"
        r"(?:in\s+the\s+range\s+of\s+|between\s+)?\$\s*([\d,]+(?:\.\d+)?)\s*(billion|million)?\s*"
        r"(?:to|and|–|—|-)\s*\$?\s*([\d,]+(?:\.\d+)?)\s*(billion|million))",
        re.IGNORECASE,
    )
    p_dollar_pm = re.compile(
        r"(\b(?:total\s+|consolidated\s+)?(?:net\s+sales|revenue[s]?)\s+(?:is\s+expected\s+)?to\s+be\s+approximately\s+"
        r"\$\s*([\d,]+(?:\.\d+)?)\s*(billion|million)\s*,?\s*(?:plus\s+or\s+minus|\+/-|±)\s*\$\s*([\d,]+(?:\.\d+)?)\s*(billion|million)?)",
        re.IGNORECASE,
    )
    p_pct_growth = re.compile(
        r"(\b(?:expect|expects|expected|estimates|estimating|forecast|forecasting|guidance|outlook)\b[^\n]{0,110}?"
        r"\b(?:total\s+|consolidated\s+)?(?:net\s+sales|revenue[s]?)(?:\s+growth)?\b[^\n]{0,110}?"
        r"(?:range\s+of\s+(?:approximately\s+)?|between\s+|up\s+|down\s+|increase\s+(?:of\s+)?|decrease\s+(?:of\s+)?)?"
        r"(up|down|flat)?\s*(\d+(?:\.\d+)?)?\s*(?:%|percent)?\s*(?:to|and|–|—|-)\s*(up|down)?\s*(\d+(?:\.\d+)?)\s*(?:%|percent))",
        re.IGNORECASE,
    )

    for raw_line in ex99_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        low = line.lower()

        # Check if this short line is an Outlook/Guidance section subheader
        if len(line) <= 130:
            has_q = bool(_QUARTER_HORIZON_RE.search(line))
            has_fy = bool(_FULL_YEAR_HORIZON_RE.search(line))
            if has_fy and not has_q:
                active_section = "full_year"
                section_ttl = 10
                continue
            if has_q and not has_fy and (
                any(k in low for k in ("outlook", "guidance", "forecast")) or line.endswith(":")
            ):
                active_section = "quarter"
                section_ttl = 10
                continue

        if section_ttl > 0:
            section_ttl -= 1
            if section_ttl == 0:
                active_section = None

        # Split paragraph into individual sentences so a Full-Year sentence doesn't mask a following Q-ahead sentence
        for s in _split_prose_sentences(line):
            if len(s) < 18:
                continue
            s_low = s.lower()
            if _BACKWARD_GUIDANCE_RE.search(s):
                continue
            if _FULL_YEAR_HORIZON_RE.search(s):
                continue

            sent_has_q = bool(_QUARTER_HORIZON_RE.search(s))
            if active_section == "full_year" and not sent_has_q:
                continue
            is_valid_q_context = sent_has_q or (active_section == "quarter")
            if not is_valid_q_context:
                continue

            # Guard against non-top-line subjects (unit revenue, subscription revenue, EPS, etc.)
            # Check prefix up to the dollar/percent figure
            if any(bad in s_low for bad in _NON_TOPLINE_REVENUE_QUALIFIERS):
                # Allow if 'revenue' appears BEFORE 'earnings per share' (e.g., TXN/INTC combined sentence)
                rev_pos = min((p for p in (s_low.find("revenue"), s_low.find("net sales")) if p >= 0), default=9999)
                bad_before_rev = any(
                    0 <= s_low.find(bad) <= rev_pos + 18 for bad in _NON_TOPLINE_REVENUE_QUALIFIERS
                )
                if bad_before_rev:
                    continue

            for pat in (p_dollar_range_expect_first, p_dollar_range_rev_first):
                m = pat.search(s)
                if m:
                    m2 = _unit_to_mult(m.group(5))
                    m1 = _unit_to_mult(m.group(3), m2)
                    if m1 and m2:
                        lo = float(m.group(2).replace(",", "")) * m1
                        hi = float(m.group(4).replace(",", "")) * m2
                        if _passes_quarterly_usd_bounds(lo, hi, reference_quarterly_revenue_usd):
                            return GuidanceRangeExtraction(
                                "dollar_range", lo, hi, 0.5 * (lo + hi), "USD", m.group(1).strip()[:240]
                            )

            m_pm = p_dollar_pm.search(s)
            if m_pm:
                m_mid_u = _unit_to_mult(m_pm.group(3))
                m_band_u = _unit_to_mult(m_pm.group(5), m_mid_u)
                if m_mid_u and m_band_u:
                    mid = float(m_pm.group(2).replace(",", "")) * m_mid_u
                    band = float(m_pm.group(4).replace(",", "")) * m_band_u
                    lo, hi = mid - band, mid + band
                    if mid > band > 0 and _passes_quarterly_usd_bounds(lo, hi, reference_quarterly_revenue_usd):
                        return GuidanceRangeExtraction(
                            "dollar_plus_minus", lo, hi, mid, "USD", m_pm.group(1).strip()[:240]
                        )

            m_pct = p_pct_growth.search(s)
            if m_pct and ("organic net sales growth(" not in s_low or "reported basis" in s_low):
                dir1 = (m_pct.group(2) or "").lower()
                raw_v1 = 0.0 if dir1 == "flat" else (float(m_pct.group(3)) if m_pct.group(3) else None)
                if raw_v1 is not None:
                    s1 = -1.0 if dir1 == "down" or "decrease" in m_pct.group(1).lower() else 1.0
                    s2 = -1.0 if (m_pct.group(4) or "").lower() == "down" else s1
                    v1 = s1 * raw_v1
                    v2 = s2 * float(m_pct.group(5))
                    lo, hi = min(v1, v2), max(v1, v2)
                    if -60.0 <= lo <= hi <= 150.0 and (hi - lo) <= 25.0:
                        return GuidanceRangeExtraction(
                            "yoy_pct_range", lo, hi, 0.5 * (lo + hi), "pct", m_pct.group(1).strip()[:240]
                        )

    # 2. Structured HTML guidance tables (DAL, ON, INTC)
    if tables:
        tbl_res = _extract_guidance_from_tables(tables, table_captions, reference_quarterly_revenue_usd)
        if tbl_res is not None:
            return tbl_res

    return None


_GUIDANCE_WITHDRAWAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:withdraw(?:s|ing|n)|suspend(?:s|ing|ed)|retract(?:s|ing|ed)|discontinu(?:es|ing|ed))\b"
        r"[^\n\.]{0,95}?\b(?:financial\s+|full[- ]year\s+|quarterly\s+|revenue\s+|sales\s+|earnings\s+|\d{4}\s+)?(?:guidance|outlook)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:financial\s+|full[- ]year\s+|quarterly\s+|revenue\s+|sales\s+|\d{4}\s+)?(?:guidance|outlook)\b"
        r"[^\n\.]{0,65}?\b(?:has\s+been|is\s+being|was|remains)\s+(?:withdrawn|suspended)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:not\s+providing|unable\s+to\s+provide|will\s+not\s+provide|declining\s+to\s+provide|pausing)\s+"
        r"(?:first|second|third|fourth|next|quarterly|full[- ]year|financial|forward|\d{4})?[-\s]*"
        r"(?:quarter\s+)?(?:financial\s+|revenue\s+|sales\s+)?(?:guidance|outlook)\b",
        re.IGNORECASE,
    ),
)


def extract_guidance_withdrawal_flag(text: str) -> bool:
    """Detect explicit management withdrawal or suspension of financial/revenue guidance (e.g., 2020 COVID releases)."""
    if not text:
        return False
    for raw_line in text[:20000].splitlines():
        for sent in _split_prose_sentences(raw_line.strip()):
            s_low = sent.lower()
            if "guidance" not in s_low and "outlook" not in s_low:
                continue
            if any(
                boiler in s_low
                for boiler in (
                    "obligation to",
                    "undertakes no",
                    "duty to",
                    "forward-looking statements",
                    "litigation reform act",
                )
            ):
                continue
            if any(pat.search(sent) for pat in _GUIDANCE_WITHDRAWAL_PATTERNS):
                return True
    return False


_ENDED_PERIOD_CLAUSE_RE = re.compile(
    rf"\b(?:Three\s+Months|Quarter|Quarters|13\s+Weeks|12\s+Weeks)\s+Ended\s+"
    rf"({MONTH_PATTERN}\s+[0-3]?\d\s*,\s*20[012]\d(?:\s*(?:and|,)\s*(?:{MONTH_PATTERN}\s+[0-3]?\d\s*,\s*)?20[012]\d)?)",
    re.IGNORECASE,
)


def extract_reported_period_end_hint(
    full_text: str,
    tables: list[list[list[str]]] | None = None,
) -> date | None:
    """Infer the release's reported quarterly period-end date to prevent cross-quarter / 8-K/A hijacks."""
    ended_dates: list[date] = []
    search_blobs: list[str] = []
    if tables:
        for tbl in tables[:6]:
            search_blobs.append(" ".join(" ".join(r) for r in tbl[:6]))
    if full_text:
        search_blobs.append(full_text[:3500])

    for blob in search_blobs:
        for m_clause in _ENDED_PERIOD_CLAUSE_RE.finditer(blob):
            clause = m_clause.group(1)
            first_m = DATE_MDY_RE.search(clause)
            if first_m:
                d0 = parse_english_date(first_m.group(1), first_m.group(2), first_m.group(3))
                if d0 is not None:
                    ended_dates.append(d0)
                # Also handle "June 30, 2023 and 2024" where second year shares month/day of first_m!
                for yr_str in re.findall(r"\b(20[012]\d)\b", clause):
                    d_yr = parse_english_date(first_m.group(1), first_m.group(2), yr_str)
                    if d_yr is not None:
                        ended_dates.append(d_yr)
            for dm in DATE_MDY_RE.finditer(clause):
                d_val = parse_english_date(dm.group(1), dm.group(2), dm.group(3))
                if d_val is not None:
                    ended_dates.append(d_val)
        if ended_dates:
            return max(ended_dates)

    # Headline quarter-year fallback (e.g., "Reports Fourth Quarter 2019 Results" or "1Q20 Financial Results")
    head = (full_text or "")[:1400]
    q_end_md = {1: (3, 31), 2: (6, 30), 3: (9, 30), 4: (12, 31)}
    q_word_map = {"first": 1, "second": 2, "third": 3, "fourth": 4}
    for line in head.splitlines()[:18]:
        low = line.lower()
        if any(skip in low for skip in ("guidance", "outlook", "schedules", "will host", "conference call")):
            continue
        m_w = _WORDED_QY_TOKEN_RE.search(line)
        if m_w:
            qn = q_word_map[m_w.group(1).lower()]
            yr = _normalize_2_or_4_digit_year(m_w.group(2))
            mm, dd = q_end_md[qn]
            return date(yr, mm, dd)
        m_s = _SHORTHAND_QY_TOKEN_RE.search(line)
        if m_s:
            qn = int(m_s.group(1) or m_s.group(2))
            yr = _normalize_2_or_4_digit_year(m_s.group(3))
            mm, dd = q_end_md[qn]
            return date(yr, mm, dd)

    return None


_FORWARD_OR_YTD_DISQUALIFIER_RE = re.compile(
    r"\b(?:guidance|outlook|expect|expects|expected|estimates|estimating|projects|projected|forecast|"
    r"full[-\s]+year|fiscal[-\s]+year|six\s+months|nine\s+months|year[-\s]+to[-\s]+date|1H\d{2}|"
    r"trailing\s+twelve)\b",
    re.IGNORECASE,
)

_NON_TOPLINE_ORG_DISQUALIFIERS = (
    "subscription revenue",
    "subscription revenues",
    "crpo",
    "remaining performance",
    "systemwide sales",
    "system sales",
    "comparable sales",
    "same-store",
    "operating income",
    "operating profit",
    "gross profit",
    "net income",
    "per share",
    "diluted",
    "medsurg",
    "orthopaedics",
    "diagnostics",
    "nutrition",
)


def extract_organic_or_cc_growth_pp(ex99_text: str) -> tuple[float | None, str | None]:
    """Detect explicit consolidated organic or constant-currency YoY revenue/net-sales growth rate."""
    # Prefer organic (strips both FX and M&A) over constant-currency (strips FX) when both appear
    best_cc: tuple[float, str] | None = None

    p_direct_organic = re.compile(
        r"(\borganic\s+(?:constant[- ]currency\s+)?(?:net\s+sales|revenue[s]?|sales)"
        r"(?:\s+growth(?:\s+for\s+underlying\s+base\s+business)?)?\s+"
        r"(?:of\s+|grew\s+|increased\s+|rose\s+|declined\s+|decreased\s+|was\s+up\s+|was\s+down\s+)"
        r"(?:by\s+|approximately\s+|about\s+)?(-?\d+(?:\.\d+)?)\s*(?:%|percent))",
        re.IGNORECASE,
    )
    p_reported_then_organic = re.compile(
        r"(\b(?:consolidated\s+|total\s+|reported\s+)?(?:net\s+sales|revenue[s]?|sales(?:\s+growth)?)\b"
        r"[^\n]{0,170}?\b(up|down|increased|decreased|grew|growing|declined|rose|fell)?\s*"
        r"(\d+(?:\.\d+)?)\s*(?:%|percent)\s+(?:on\s+an\s+|in\s+)?organic(?:\s+basis)?)",
        re.IGNORECASE,
    )
    p_paren_cc = re.compile(
        r"(\b(?:consolidated\s+|total\s+)?(?:revenue[s]?|net\s+sales)\b[^\n]{0,115}?"
        r"\b(?:increased|decreased|grew|declined|rose|fell|up|down|flat)\b[^\n]{0,45}?"
        r"\(\s*(up|down|increased|decreased|\+|-)?\s*(?:about\s+|approximately\s+)?(\d+(?:\.\d+)?)\s*(?:%|percent)"
        r"\s+(?:in\s+|on\s+a\s+)?constant\s+currenc(?:y|ies)\s*\))",
        re.IGNORECASE,
    )
    p_clause_cc = re.compile(
        r"(\b(?:consolidated\s+|total\s+|reported\s+)?(?:revenue[s]?|net\s+sales)\b[^\n]{0,135}?"
        r"(?:(?:\b(?:up|down|increased|decreased|grew|growing|declined|representing)\s+\d+(?:\.\d+)?\s*(?:%|percent)"
        r"[^\n]{0,90}?(?:,|\band\b|\bor\b)\s*(up|down|increased|decreased|-)?\s*(\d+(?:\.\d+)?)\s*(?:%|percent)"
        r"\s+(?:in\s+|on\s+a\s+)?constant[- ]currenc(?:y|ies)(?:\s+basis)?)|"
        r"(?:\b(increase|decrease)\s+over\s+prior\s+year\s+of\s+(?:about\s+|approximately\s+)?(\d+(?:\.\d+)?)\s*(?:%|percent)"
        r"\s+in\s+constant\s+currenc(?:y|ies))))",
        re.IGNORECASE,
    )

    for raw_line in ex99_text[:20000].splitlines():
        for s in _split_prose_sentences(raw_line.strip()):
            if len(s) < 18 or len(s) > 450:
                continue
            s_low = s.lower()
            if "constant currenc" not in s_low and "organic" not in s_low:
                continue
            if _FORWARD_OR_YTD_DISQUALIFIER_RE.search(s):
                continue
            if any(bad in s_low for bad in _NON_TOPLINE_ORG_DISQUALIFIERS):
                continue

            m1 = p_direct_organic.search(s)
            if m1:
                quote = m1.group(1).strip()
                val = float(m1.group(2))
                if any(w in quote.lower() for w in ("declined", "decreased", "was down")) and val > 0:
                    val = -val
                return val, quote

            m2 = p_reported_then_organic.search(s)
            if m2:
                quote = m2.group(1).strip()
                dir_tok = (m2.group(2) or "").lower()
                val = float(m2.group(3))
                if dir_tok in {"down", "decreased", "declined", "fell"}:
                    val = -val
                return val, quote

            if best_cc is None:
                m3 = p_paren_cc.search(s)
                if m3:
                    quote = m3.group(1).strip()
                    dir_tok = (m3.group(2) or "").lower()
                    val = float(m3.group(3))
                    if dir_tok in {"down", "decreased", "-"} or (
                        not dir_tok and any(w in quote.lower().split("(")[0] for w in ("decreased", "declined", "down"))
                    ):
                        val = -val
                    best_cc = (val, quote)
                    continue

                m4 = p_clause_cc.search(s)
                if m4:
                    quote = m4.group(1).strip()
                    if m4.group(3) is not None:
                        dir_tok = (m4.group(2) or "").lower()
                        val = float(m4.group(3))
                        if dir_tok in {"down", "decreased", "-"}:
                            val = -val
                    else:
                        dir_tok = (m4.group(4) or "").lower()
                        val = float(m4.group(5))
                        if dir_tok == "decrease":
                            val = -val
                    best_cc = (val, quote)

    if best_cc is not None:
        return best_cc
    return None, None


CHANNEL_SEED_PATTERNS: dict[str, re.Pattern[str]] = {
    "c1_shared_end_market_demand": re.compile(
        r"\b(demand|customer\s+spending|traffic|procedure\s+volume|macroeconomic|bookings|end[- ]market|travel\s+demand)\b",
        re.IGNORECASE,
    ),
    "c2_industry_pricing_capacity": re.compile(
        r"\b(pricing|unit\s+revenue|trasm|average\s+selling\s+price|industry\s+capacity|oversupply|promotional|discounting)\b",
        re.IGNORECASE,
    ),
    "c3_competitive_share_shift": re.compile(
        r"\b(market\s+share|share\s+gain|share\s+shift|competitive\s+win|displac(?:ed|ing)|took\s+share)\b",
        re.IGNORECASE,
    ),
    "c4_supply_chain_input_shock": re.compile(
        r"\b(supply\s+chain|shortage|bottleneck|component\s+availability|freight|tariff|raw\s+material)\b",
        re.IGNORECASE,
    ),
    "c5_idiosyncratic_operational": re.compile(
        r"\b(outage|recall|strike|plant\s+closure|fda\s+approval|clinical\s+hold|system\s+disruption)\b",
        re.IGNORECASE,
    ),
    "c6_inorganic_accounting_wedge": re.compile(
        r"\b(acquisition\s+of|divestiture|constant\s+currency|foreign\s+exchange|foreign\s+currency|refinery|53rd\s+week)\b",
        re.IGNORECASE,
    ),
    "c7_forward_run_rate_inflection": re.compile(
        r"\b(inflect(?:ion|ing)?|accelerat(?:ed|ing)|decelerat(?:ed|ing)|exit\s+rate|momentum\s+entering|backlog\s+growth)\b",
        re.IGNORECASE,
    ),
}


def extract_driver_evidence_snippets(ex99_text: str, max_per_channel: int = 2) -> dict[str, list[str]]:
    """Extract candidate verbatim narrative sentences for each DEACS economic channel."""
    narrative_window = ex99_text[:18000]
    sentences = re.split(r"(?<=[\.\!\?])\s+|\n+", narrative_window)
    results: dict[str, list[str]] = {k: [] for k in CHANNEL_SEED_PATTERNS}

    for sent in sentences:
        s = sent.strip()
        if len(s) < 45 or len(s) > 450:
            continue
        lower = s.lower()
        if "forward-looking statements" in lower or "safe harbor" in lower or "private securities litigation" in lower:
            continue
        for cname, pat in CHANNEL_SEED_PATTERNS.items():
            if len(results[cname]) < max_per_channel and pat.search(s):
                results[cname].append(s)
    return {k: v for k, v in results.items() if v}


def neuter_narrative_text(
    text: str,
    entity_aliases: tuple[str, ...] = (),
    mask_numbers: bool = True,
    *,
    entity_name: str = "",
    ticker: str = "",
    header_sample: str = "",
    peer_gazetteer: UniverseEntityGazetteer | None = None,
) -> str:
    """Deterministic Entity, Peer, Exec, City, Date, and Numeric Neutering (delegates to `entity_neuterer`)."""
    return neuter_release_text(
        text,
        entity_name=entity_name,
        ticker=ticker,
        entity_aliases=entity_aliases,
        header_sample=header_sample,
        peer_gazetteer=peer_gazetteer,
        mask_numbers=mask_numbers,
    )


_CALL_NOTICE_RE = re.compile(
    r"\b(?:will\s+(?:host|hold|conduct)\s+a\s+conference\s+call|"
    r"schedules?\s+(?:first|second|third|fourth|[1-4]q|q[1-4]|quarterly|annual)[^\n]{0,45}"
    r"(?:earnings|results|conference\s+call)|"
    r"to\s+announce\s+(?:first|second|third|fourth|[1-4]q|q[1-4]|quarterly)[^\n]{0,35}results\s+on)\b",
    re.IGNORECASE,
)

_PRELIMINARY_RESULTS_RE = re.compile(
    r"\b(?:preliminary\s+(?:and\s+unaudited\s+)?(?:fourth|first|second|third|quarterly|q[1-4]|[1-4]q|"
    r"full[- ]year|financial|revenue|sales)|"
    r"announces\s+preliminary|selected\s+preliminary)\b",
    re.IGNORECASE,
)

_ADJUSTED_REVENUE_COMMENTARY_RE = re.compile(
    r"\b(?:adjusted\s+(?:operating\s+)?(?:revenue[s]?|net\s+sales)|"
    r"adjusted\s+financial\s+results|"
    r"adjusted\s+primarily\s+for\s+(?:the\s+)?(?:third[- ]party\s+)?refinery\s+sales|"
    r"excluding\s+(?:third[- ]party\s+)?refinery\s+sales|"
    r"organic\s+(?:constant[- ]currency\s+)?(?:revenue[s]?|net\s+sales|sales)(?:\s+growth)?|"
    r"operational\s+(?:\d+\s+)?basis|"
    r"in\s+constant\s+currenc(?:y|ies)|"
    r"on\s+a\s+constant[- ]currency\s+basis)\b",
    re.IGNORECASE,
)


def classify_release_document_kind(
    doc: ParsedHTMLDocument,
    table_revenue: TableRevenueExtraction | None,
) -> str:
    """Classify an 8-K exhibit into:
      - `"full_results_release"` (contains a 3-month consolidated revenue table)
      - `"call_notice_or_schedule"` (schedules an earnings call/release date without actual tables, e.g., Terex Oct 21)
      - `"preliminary_results"` (reports preliminary revenue prior to full tables, e.g., ISRG JPM Jan 15)
      - `"other_or_non_results"`
    """
    head = doc.full_text[:3500]
    if table_revenue is not None and table_revenue.current_3m_revenue_usd > 0:
        if _PRELIMINARY_RESULTS_RE.search(head) and len(doc.tables) <= 1:
            return "preliminary_results"
        return "full_results_release"
    if _PRELIMINARY_RESULTS_RE.search(head):
        return "preliminary_results"
    if _CALL_NOTICE_RE.search(head) and len(doc.full_text) < 9000:
        return "call_notice_or_schedule"
    return "other_or_non_results"


@dataclass(frozen=True)
class ParsedReleaseBundle:
    """Unified output of parsing a Form 8-K + Exhibit 99.1 earnings release."""

    item202_issue_date: date | None
    ex99_sha256: str | None
    ex99_dateline_date: date | None
    table_revenue: TableRevenueExtraction | None
    organic_or_cc_growth_pp: float | None
    organic_or_cc_quote: str | None
    guidance: GuidanceRangeExtraction | None
    driver_snippets: dict[str, list[str]]
    prose_narrative: str | None
    neutered_narrative: str | None
    release_kind: str = "full_results_release"
    commentary_basis_differs_from_gaap: bool = False
    reported_period_end_hint: date | None = None
    guidance_withdrawn: bool = False


def parse_complete_8k_release(
    raw_ex99_html: str | None,
    *,
    period_end: date,
    raw_8k_html: str | None = None,
    entity_name: str = "",
    ticker: str = "",
    entity_aliases: tuple[str, ...] = (),
    peer_gazetteer: UniverseEntityGazetteer | None = None,
    reference_quarterly_revenue_usd: float | None = None,
    max_narrative_chars: int = 24000,
) -> ParsedReleaseBundle:
    """Single source-of-truth Form 8-K + Exhibit 99.1 parser shared across audit and async ingestion."""
    item202_dt: date | None = None
    if raw_8k_html:
        txt_8k, _ = parse_html_document(raw_8k_html)
        item202_dt = extract_item202_issue_date(txt_8k, period_end=period_end)

    if not raw_ex99_html:
        return ParsedReleaseBundle(
            item202_issue_date=item202_dt,
            ex99_sha256=None,
            ex99_dateline_date=None,
            table_revenue=None,
            organic_or_cc_growth_pp=None,
            organic_or_cc_quote=None,
            guidance=None,
            driver_snippets={},
            prose_narrative=None,
            neutered_narrative=None,
            release_kind="missing_exhibit",
            commentary_basis_differs_from_gaap=False,
            reported_period_end_hint=None,
            guidance_withdrawn=False,
        )

    ex99_sha = hashlib.sha256(raw_ex99_html.encode("utf-8")).hexdigest()
    doc = parse_html_document_structured(raw_ex99_html)
    dateline_dt = extract_ex99_dateline_date(doc.full_text, period_end=period_end)
    trev = extract_table_3m_revenue(
        doc.tables,
        period_end,
        full_text=doc.full_text,
        table_captions=doc.table_captions,
    )
    reported_pe_hint = extract_reported_period_end_hint(doc.full_text, doc.tables)
    rel_kind = classify_release_document_kind(doc, trev)
    basis_diff = bool(_ADJUSTED_REVENUE_COMMENTARY_RE.search(doc.prose_narrative))

    ref_rev = reference_quarterly_revenue_usd
    if ref_rev is None and trev is not None and trev.current_3m_revenue_usd > 0:
        ref_rev = trev.current_3m_revenue_usd

    org_pp, org_quote = extract_organic_or_cc_growth_pp(doc.prose_narrative)
    if org_pp is None:
        org_pp, org_quote = extract_organic_or_cc_growth_pp(doc.full_text)

    guide = extract_forward_revenue_guidance(
        doc.prose_narrative,
        tables=doc.tables,
        table_captions=doc.table_captions,
        reference_quarterly_revenue_usd=ref_rev,
    )
    if guide is None:
        guide = extract_forward_revenue_guidance(
            doc.full_text,
            tables=doc.tables,
            table_captions=doc.table_captions,
            reference_quarterly_revenue_usd=ref_rev,
        )
    guide_withdrawn = extract_guidance_withdrawal_flag(doc.prose_narrative) or extract_guidance_withdrawal_flag(
        doc.full_text
    )

    snippets = extract_driver_evidence_snippets(doc.prose_narrative, max_per_channel=2)
    prose_clipped = doc.prose_narrative[:max_narrative_chars]
    neutered = neuter_release_text(
        prose_clipped,
        entity_name=entity_name,
        ticker=ticker,
        entity_aliases=entity_aliases,
        header_sample=doc.full_text[:2000],
        peer_gazetteer=peer_gazetteer,
        mask_numbers=True,
    )

    return ParsedReleaseBundle(
        item202_issue_date=item202_dt,
        ex99_sha256=ex99_sha,
        ex99_dateline_date=dateline_dt,
        table_revenue=trev,
        organic_or_cc_growth_pp=org_pp,
        organic_or_cc_quote=org_quote,
        guidance=guide,
        driver_snippets=snippets,
        prose_narrative=prose_clipped,
        neutered_narrative=neutered,
        release_kind=rel_kind,
        commentary_basis_differs_from_gaap=basis_diff,
        reported_period_end_hint=reported_pe_hint,
        guidance_withdrawn=guide_withdrawn,
    )
