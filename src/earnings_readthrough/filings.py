"""Read SEC filings: dates, HTML tables and prose, the earnings exhibit, and the 10-K business section.

Item 1 of a 10-K is easy to get wrong, so the reader
  - pairs each `Item 1` heading with the very next `Item 1A`, `1B`, `1C`, `1D` or `2`, and prefers the body
    over the table of contents;
  - finds the business section of filings that only have a cross-reference index at the back (Intel);
  - drops accounting grids, page headers, officer biographies and website notices;
  - keeps short product bullets and attaches subheadings to the paragraph below them.
"""

from dataclasses import dataclass
from datetime import date
import html
from html.parser import HTMLParser
import re


# ------------------------------------------------------------------------------------------------------------
# Dates, HTML and exhibits
# ------------------------------------------------------------------------------------------------------------

MONTH_MAP = {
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


def parse_english_date(month_str, day_str, year_str):
    m_key = month_str.lower().rstrip(".")
    month = MONTH_MAP.get(m_key)
    if month is None:
        return None
    try:
        return date(int(year_str), month, int(day_str))
    except ValueError:
        return None


def _is_accounting_grid_table(rows):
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


def _trim_safe_harbor_boilerplate(text, min_offset=800):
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
    tables: list
    table_captions: list


class _StructuredHTMLParser(HTMLParser):
    """Extracts full text, table-stripped prose narrative, and 2D tables while skipping iXBRL hidden blocks."""

    SKIP_TAGS = frozenset({"style", "script", "head", "title", "ix:header", "ix:hidden"})
    BLOCK_TAGS = frozenset(
        {"p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "br", "hr", "ul", "ol", "blockquote", "section", "article"}
    )

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._pre_depth = 0
        self._saw_block_tag = False
        self._in_table = 0
        self._in_cell = False
        self._current_cell = []
        self._current_colspan = 1
        self._current_row = []
        self._current_table = []
        self._current_table_caption = ""
        self._current_table_text_chunks = []
        self.tables = []
        self.table_captions = []
        self._text_chunks = []
        self._prose_chunks = []

    def _append_chunk(self, s):
        self._text_chunks.append(s)
        if self._in_table > 0:
            self._current_table_text_chunks.append(s)
        else:
            self._prose_chunks.append(s)

    def handle_starttag(self, tag, attrs):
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

    def handle_endtag(self, tag):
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

    def handle_data(self, data):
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
    def _normalize_chunks(chunks):
        raw = html.unescape("".join(chunks))
        lines = [" ".join(line.split()) for line in raw.splitlines()]
        return "\n".join(line for line in lines if line)

    def get_clean_text(self):
        return self._normalize_chunks(self._text_chunks)

    def get_prose_narrative(self):
        prose = self._normalize_chunks(self._prose_chunks)
        return _trim_safe_harbor_boilerplate(prose)


def parse_html_document_structured(raw_html):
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


def parse_html_document(raw_html):
    """Backward-compatible 2-tuple wrapper returning `(full_text, tables)`."""
    doc = parse_html_document_structured(raw_html)
    return doc.full_text, doc.tables


def rank_candidate_earnings_exhibits(index_json, primary_doc=""):
    """Rank all candidate Exhibit 99* HTML/text files in an 8-K directory so multi-exhibit filings
    (e.g., EX-99.1 call notice or cover note + EX-99.2 actual financial tables) are all screened.
    """
    items = index_json.get("directory", {}).get("item", [])
    candidates = []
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


def extract_item202_issue_date(eight_k_text, period_end=None):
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


def extract_ex99_dateline_date(ex99_text, period_end=None):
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


def _normalize_2_or_4_digit_year(yr_s):
    v = int(yr_s)
    return (2000 + v) if v < 100 else v


def _extract_cell_period_tokens(cell, allow_ytd_cells=True):
    """Parse `(quarter_1_to_4_or_None, four_digit_year)` tokens from a table header cell."""
    s = cell.strip()
    if not s:
        return []
    if not allow_ytd_cells and _YTD_ONLY_CELL_RE.search(s):
        return []

    tokens = []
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


_SENTENCE_SPLIT_RE = re.compile(
    r"(?<!\bInc)(?<!\bCorp)(?<!\bCo)(?<!\bLtd)(?<!\bvs)(?<!\bapprox)(?<!\bJan)(?<!\bFeb)(?<!\bMar)"
    r"(?<!\bApr)(?<!\bJun)(?<!\bJul)(?<!\bAug)(?<!\bSep)(?<!\bSept)(?<!\bOct)(?<!\bNov)(?<!\bDec)"
    r"(?<=[a-z0-9%\)\"”’])[\.\!\?]\s+(?=[A-Z•▪◦“\"\(])"
)


def _split_prose_sentences(line):
    return [seg.strip() for seg in _SENTENCE_SPLIT_RE.split(line) if seg.strip()]


_ENDED_PERIOD_CLAUSE_RE = re.compile(
    rf"\b(?:Three\s+Months|Quarter|Quarters|13\s+Weeks|12\s+Weeks)\s+Ended\s+"
    rf"({MONTH_PATTERN}\s+[0-3]?\d\s*,\s*20[012]\d(?:\s*(?:and|,)\s*(?:{MONTH_PATTERN}\s+[0-3]?\d\s*,\s*)?20[012]\d)?)",
    re.IGNORECASE,
)


def extract_reported_period_end_hint(full_text, tables=None):
    """Infer the release's reported quarterly period-end date to prevent cross-quarter / 8-K/A hijacks."""
    ended_dates = []
    search_blobs = []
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


# ------------------------------------------------------------------------------------------------------------
# 10-K Item 1 (the business description)
# ------------------------------------------------------------------------------------------------------------

ITEM1_START_RE = re.compile(
    r"(?:^|\n)\s*(?:PART\s+I\b[\.\s]*\n\s*)?ITEM\s+1\b\.?\s*(?:[—–\-:]\s*)?(?:BUSINESS\b[^\n]{0,40}|\n)",
    re.IGNORECASE,
)

ITEM1_END_RE = re.compile(
    r"(?:^|\n)\s*ITEM\s+(?:1A|1B|1C|1D|2)\b"
    r"(?:\s*[\.\:—–\-]|\s+(?:RISK|UNRESOLVED|CYBERSECURITY|INFORMATION|PROPERTIES|NOT\s+APPLICABLE)|\s*(?=\n|$))",
    re.IGNORECASE,
)

COVER_PAGE_SIC_RE = re.compile(
    r"Standard\s+Industrial\s+Classification[^\d\n]{0,120}?\[?\s*(\d{4})\s*\]?",
    re.IGNORECASE,
)

CROSS_REF_INDEX_MARKER_RE = re.compile(
    r"\b(?:Form\s+10-K\s+Cross[- ]Reference\s+Index|10-K\s+Cross[- ]Reference)\b",
    re.IGNORECASE,
)

CROSS_REF_BIZ_START_RE = re.compile(
    r"(?:^|\n)\s*(?:Introduction\s+to\s+Our\s+Business|Fundamentals\s+of\s+Our\s+Business|"
    r"Description\s+of\s+(?:Our\s+)?Business|Business\s+Overview|Our\s+Business)\s*(?=\n|$)",
    re.IGNORECASE,
)

CROSS_REF_BIZ_END_RE = re.compile(
    r"(?:^|\n)\s*(?:Consolidated\s+Results\s+of\s+Operations|Liquidity\s+and\s+Capital\s+Resources|"
    r"Risk\s+Factors(?:\s+and\s+Other\s+Key\s+Information)?\s*\n\s*Risk\s+Factors|"
    r"Risk\s+Factors\s*\n\s*The\s+following)\b",
    re.IGNORECASE,
)

TOC_INTERIOR_MARKER_RE = re.compile(
    r"(?:\bPART\s+II\b|\bITEM\s+[578]\b\.?\s*(?:MARKET|MANAGEMENT|FINANCIAL))",
    re.IGNORECASE,
)

TAIL_NON_PRODUCT_HEADING_RE = re.compile(
    r"^(?:Item\s+1D\.?\s*[—–\-:]?\s*)?"
    r"(?:Information\s+About\s+Our\s+Executive\s+Officers|"
    r"Information\s+Regarding\s+(?:Our\s+)?Executive\s+Officers|"
    r"Executive\s+Officers\s+of\s+the\s+Registrant|"
    r"Executive\s+Officers|"
    r"Available\s+Information|"
    r"Website\s+Access(?:\s+to\s+Company\s+Reports)?|"
    r"Where\s+You\s+Can\s+Find\s+More\s+Information|"
    r"Internet\s+Availability\s+of\s+Information|"
    r"Company\s+Website(?:\s+and\s+Available\s+Information)?)\s*\.?$",
    re.IGNORECASE,
)

PRODUCT_SECTION_HEADING_RE = re.compile(
    r"^(?:Our\s+)?(?:Products?(?:\s+and\s+Services)?|Business\s+Segments?|Operating\s+Segments?|"
    r"Markets?(?:\s+and\s+Customers)?|Competition|Competitive\s+Strengths|Customers|"
    r"Manufacturing(?:\s+and\s+Supply)?|Research\s+and\s+Development|Principal\s+Products)\b",
    re.IGNORECASE,
)

BULLET_LINE_RE = re.compile(r"^(?:[•▪◦‣\-\*\u2022]|\(\d{1,2}\)|\d{1,2}[\.\)])\s*\S")


def parse_10k_html_prose_without_grids(raw_html):
    """Parse Form 10-K HTML while dropping multi-row numeric accounting grids (no safe-harbor truncation)."""
    parser = _StructuredHTMLParser()
    parser.feed(raw_html)
    parser.close()
    grid_free = parser._normalize_chunks(parser._prose_chunks)
    full_txt = parser.get_clean_text()
    # Fallback only if an unusual legacy 10-K nested its entire document inside one giant grid table
    if len(grid_free) < 2500 and len(full_txt) > 5000:
        return full_txt
    return grid_free


def extract_10k_cover_page_sic_from_text(clean_text):
    """Extract the 4-digit Standard Industrial Classification (SIC) code from a Form 10-K cover page."""
    head = clean_text[:20000]
    m = COVER_PAGE_SIC_RE.search(head)
    if m:
        return int(m.group(1))
    return None


def extract_10k_cover_page_sic(raw_html):
    """Extract 4-digit historical SIC code directly from raw Form 10-K cover-page HTML."""
    if not raw_html:
        return None
    clean_head, _ = parse_html_document(raw_html[:80000])
    return extract_10k_cover_page_sic_from_text(clean_head)


def has_leading_toc_leak(item1_text, window_chars=3500):
    """Return True if extracted Item 1 begins with an unstripped Table-of-Contents index block."""
    head = (item1_text or "")[:window_chars]
    has_1a_line = bool(
        re.search(r"(?:^|\n)\s*Item\s+1A\b[^\n]{0,65}Risk\s+Factors", head, re.IGNORECASE)
    )
    has_part2_line = bool(
        re.search(r"(?:^|\n)\s*(?:PART\s+II\b|Item\s+[78]\b\.?\s*(?:Management|Financial))", head, re.IGNORECASE)
    )
    return has_1a_line and has_part2_line


def clean_item1_boilerplate_and_headers(raw_item1):
    """Strip running page numbers / 'Table of Contents' headers and trailing executive-bio / website sections."""
    if not raw_item1:
        return ""

    raw_lines = raw_item1.splitlines()
    cleaned_lines = []
    # 1. Drop leading residual Table-of-Contents lines if any slipped before body prose
    idx = 0
    n_lines = len(raw_lines)
    while idx < min(n_lines, 45):
        s = raw_lines[idx].strip()
        if re.match(r"^Item\s+(?:1A|1B|1C|2|3|4|5|6|7|7A|8|9)\b", s, re.IGNORECASE):
            idx += 1
            if idx < n_lines and re.fullmatch(r"\d{1,3}", raw_lines[idx].strip()):
                idx += 1
            continue
        break

    # 2. Strip running page numbers and "Table of Contents" links throughout Item 1
    for j in range(idx, n_lines):
        s = raw_lines[j].strip()
        if not s:
            continue
        if re.fullmatch(r"(?:Page\s+)?\d{1,3}", s, re.IGNORECASE):
            continue
        if re.fullmatch(r"Table\s+of\s+Contents", s, re.IGNORECASE):
            continue
        cleaned_lines.append(s)

    if not cleaned_lines:
        return ""

    # 3. Excise trailing Reg S-K Item 401(b) Executive Officer bios & Available Information / SEC website blocks
    total_chars = sum(len(x) + 1 for x in cleaned_lines)
    running_chars = 0
    kept_out = []
    skipping_non_product = False

    for line in cleaned_lines:
        running_chars += len(line) + 1
        if len(line) <= 95 and running_chars >= max(800, int(0.30 * total_chars)):
            if TAIL_NON_PRODUCT_HEADING_RE.match(line):
                skipping_non_product = True
                continue
            if skipping_non_product and len(line.split()) <= 8 and PRODUCT_SECTION_HEADING_RE.match(line):
                skipping_non_product = False
        if not skipping_non_product:
            kept_out.append(line)

    result = "\n".join(kept_out).strip()
    return result if len(result) >= 400 else "\n".join(cleaned_lines).strip()


def _extract_cross_reference_10k_business_fallback(clean_text, min_chars=1200, max_chars=85000):
    """Fallback for SEC Rule 12b-23 Integrated 10-Ks containing a 'Form 10-K Cross-Reference Index' (e.g. INTC)."""
    if not CROSS_REF_INDEX_MARKER_RE.search(clean_text):
        return None

    start_candidates = []
    for m in CROSS_REF_BIZ_START_RE.finditer(clean_text):
        pos = m.start()
        # Reject hits sitting inside the opening Table of Contents (where >=3 bare page-number lines follow)
        lookahead = clean_text[m.end() : m.end() + 650]
        short_num_lines = sum(
            1 for ln in lookahead.splitlines()[:18] if re.fullmatch(r"\d{1,3}", ln.strip())
        )
        if short_num_lines >= 3:
            continue
        start_candidates.append(pos)

    if not start_candidates:
        return None

    s_idx = start_candidates[0]
    end_matches = [m.start() for m in CROSS_REF_BIZ_END_RE.finditer(clean_text) if m.start() > s_idx + min_chars]
    if not end_matches:
        return None
    e_idx = end_matches[0]
    if e_idx - s_idx < min_chars:
        return None
    raw_span = clean_text[s_idx : min(e_idx, s_idx + max_chars)].strip()
    cleaned = clean_item1_boilerplate_and_headers(raw_span)
    return cleaned[:max_chars].strip() if len(cleaned) >= min_chars else None


def extract_10k_item1_with_meta_from_text(clean_text, min_chars=1200, max_chars=85000):
    """Extract body Item 1 (Business) prose and return `(cleaned_item1_text, extraction_method)`."""
    start_matches = list(ITEM1_START_RE.finditer(clean_text))
    ends = [m.start() for m in ITEM1_END_RE.finditer(clean_text)]

    if start_matches and ends:
        starts_by_end = {}
        for m_s in start_matches:
            s_idx = m_s.start()
            s_end = m_s.end()
            # Pair immediately with the first Item 1A/1B/1C/1D/2 marker after the Item 1 header (no +200 ToC skip!)
            next_e = next((e_idx for e_idx in ends if e_idx >= s_end), None)
            if next_e is None:
                continue
            span_len = next_e - s_idx
            if min_chars <= span_len <= 450_000:
                starts_by_end.setdefault(next_e, []).append(s_idx)

        best_pair = None
        best_len = 0
        for e_idx, s_list in starts_by_end.items():
            s_list.sort()
            chosen_s = s_list[0]
            # If an earlier match wrapped the Table of Contents (PART II / Item 7 / Item 8) before body Item 1,
            # advance strictly to the post-ToC body Item 1 start!
            for later_s in s_list[1:]:
                if e_idx - later_s >= min_chars and TOC_INTERIOR_MARKER_RE.search(clean_text[chosen_s:later_s]):
                    chosen_s = later_s
            eff_len = e_idx - chosen_s
            if eff_len > best_len:
                best_len = eff_len
                best_pair = (chosen_s, e_idx)

        if best_pair is not None:
            s_best, e_best = best_pair
            # Clean running headers/exec tails BEFORE applying max_chars so boilerplate doesn't crowd out prose
            raw_section = clean_text[s_best : min(e_best, s_best + max_chars + 35000)].strip()
            cleaned = clean_item1_boilerplate_and_headers(raw_section)
            if len(cleaned) >= min(min_chars, 600):
                return cleaned[:max_chars].strip(), "standard_item1"

    xref_span = _extract_cross_reference_10k_business_fallback(
        clean_text, min_chars=min_chars, max_chars=max_chars
    )
    if xref_span is not None:
        return xref_span, "cross_reference_index_fallback"

    return None, "none"


def extract_10k_item1_from_text(clean_text, min_chars=1200, max_chars=85000):
    """Extract the body Item 1 (Business) text from already-cleaned 10-K plain text."""
    txt, _ = extract_10k_item1_with_meta_from_text(clean_text, min_chars=min_chars, max_chars=max_chars)
    return txt


def extract_10k_item1_with_meta_from_html(raw_html, min_chars=1200, max_chars=85000):
    """Parse 10-K HTML (dropping multi-row numeric accounting grids) and extract Item 1 + method tag."""
    if not raw_html:
        return None, "none"
    grid_free_text = parse_10k_html_prose_without_grids(raw_html)
    txt, method = extract_10k_item1_with_meta_from_text(grid_free_text, min_chars=min_chars, max_chars=max_chars)
    if txt is not None:
        return txt, method
    full_text, _ = parse_html_document(raw_html)
    return extract_10k_item1_with_meta_from_text(full_text, min_chars=min_chars, max_chars=max_chars)


def extract_10k_item1_from_html(raw_html, min_chars=1200, max_chars=85000):
    """Parse 10-K HTML and extract clean Item 1 (Business) prose."""
    txt, _ = extract_10k_item1_with_meta_from_html(raw_html, min_chars=min_chars, max_chars=max_chars)
    return txt


def split_item1_into_paragraphs(item1_text, min_words=25, max_paragraphs=64):
    """Chunk Item 1 Business text into substantive paragraphs while preserving bulleted product lists."""
    cleaned_text = clean_item1_boilerplate_and_headers(item1_text)
    source_text = cleaned_text if cleaned_text else item1_text
    paragraphs = []
    buffer = []

    for line in source_text.splitlines():
        s = line.strip()
        if not s:
            continue
        words = s.split()
        is_bullet = bool(BULLET_LINE_RE.match(s))
        is_heading = (
            not is_bullet
            and len(words) <= 9
            and not s.endswith((".", "!", "?", ";"))
            and not (s[0].islower())
        )
        if is_heading:
            if buffer:
                joined = " ".join(buffer)
                if len(joined.split()) >= min_words:
                    paragraphs.append(joined)
                    buffer = []
                    if len(paragraphs) >= max_paragraphs:
                        break
            heading_lbl = s.rstrip(":")
            buffer.append(f"{heading_lbl}:")
            continue

        buffer.append(s)
        if len(" ".join(buffer).split()) >= 140:
            paragraphs.append(" ".join(buffer))
            buffer = []
            if len(paragraphs) >= max_paragraphs:
                break

    if buffer and len(paragraphs) < max_paragraphs:
        joined = " ".join(buffer)
        if len(joined.split()) >= min_words:
            paragraphs.append(joined)
        elif paragraphs and len(joined.split()) >= 6:
            # Attach trailing short product bullet list onto final paragraph rather than dropping it
            paragraphs[-1] = f"{paragraphs[-1]} {joined}"

    return paragraphs[:max_paragraphs]
