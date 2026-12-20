"""Form 8-K Item 2.02 & Exhibit 99.1 Structured Financial and Narrative Parser.

Extracts strictly point-in-time disclosures from SEC Form 8-K earnings submissions:
  1. Press-release issue dates from Item 2.02 prose and Exhibit 99.1 wire datelines.
  2. As-announced 3-month GAAP revenue (current quarter & prior-year comparative) from
     Exhibit 99.1 condensed income statement HTML tables (with headline fallback).
  3. Organic / constant-currency vs. GAAP revenue growth wedges (Channel c6).
  4. Forward next-quarter revenue guidance ranges ($ range, $ +/- band, or YoY % range).
  5. Verbatim driver sentences and entity-/number-neutered narrative text for ChronoBERT.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import html
from html.parser import HTMLParser
import re
from typing import Any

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


def parse_english_date(month_str: str, day_str: str, year_str: str) -> date | None:
    m_key = month_str.lower().rstrip(".")
    month = MONTH_MAP.get(m_key)
    if month is None:
        return None
    try:
        return date(int(year_str), month, int(day_str))
    except ValueError:
        return None


class _StructuredHTMLParser(HTMLParser):
    """Extracts clean narrative paragraphs and structured 2D tables while skipping iXBRL hidden blocks."""

    SKIP_TAGS = frozenset({"style", "script", "head", "title", "ix:header", "ix:hidden"})
    BLOCK_TAGS = frozenset({"p", "div", "li", "tr", "h1", "h2", "h3", "h4", "br", "hr"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_table = 0
        self._in_cell = False
        self._current_cell: list[str] = []
        self._current_colspan = 1
        self._current_row: list[str] = []
        self._current_table: list[list[str]] = []
        self._current_table_caption: str = ""
        self.tables: list[list[list[str]]] = []
        self.table_captions: list[str] = []
        self._text_chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self.SKIP_TAGS or t.startswith("ix:hidden"):
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if t in self.BLOCK_TAGS:
            self._text_chunks.append("\n")
        if t == "table":
            self._in_table += 1
            if self._in_table == 1:
                self._current_table = []
                recent_tail = "".join(self._text_chunks[-40:])
                self._current_table_caption = " ".join(recent_tail.split())[-350:]
        elif t == "tr" and self._in_table == 1:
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
        if t in {"td", "th"} and self._in_table == 1 and self._in_cell:
            cell_txt = " ".join("".join(self._current_cell).split())
            self._current_row.append(cell_txt)
            # Pad colspan slots with empty markers so column alignment stays intact
            for _ in range(self._current_colspan - 1):
                self._current_row.append("")
            self._in_cell = False
            self._text_chunks.append(" ")
        elif t == "tr" and self._in_table == 1:
            if any(c.strip() for c in self._current_row):
                self._current_table.append(self._current_row)
        elif t == "table":
            if self._in_table == 1 and self._current_table:
                if self._current_table_caption:
                    # Prepend synthetic metadata caption check via companion list
                    self.table_captions.append(self._current_table_caption)
                else:
                    self.table_captions.append("")
                self.tables.append(self._current_table)
            if self._in_table > 0:
                self._in_table -= 1
        elif t in self.BLOCK_TAGS:
            self._text_chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        cleaned = data.replace("\xa0", " ")
        self._text_chunks.append(cleaned)
        if self._in_cell:
            self._current_cell.append(cleaned)

    def get_clean_text(self) -> str:
        raw = html.unescape("".join(self._text_chunks))
        lines = [" ".join(line.split()) for line in raw.splitlines()]
        return "\n".join(line for line in lines if line)


def parse_html_document(raw_html: str) -> tuple[str, list[list[list[str]]]]:
    parser = _StructuredHTMLParser()
    parser.feed(raw_html)
    parser.close()
    return parser.get_clean_text(), parser.tables


def select_earnings_exhibit_filename(index_json: dict[str, Any], primary_doc: str = "") -> str | None:
    """Choose the primary Exhibit 99.1 earnings press release HTML/text file from EDGAR index.json."""
    items = index_json.get("directory", {}).get("item", [])
    candidates: list[tuple[int, int, str]] = []
    for it in items:
        name = str(it.get("name", ""))
        lower = name.lower()
        if not lower.endswith((".htm", ".html", ".txt")):
            continue
        if name == primary_doc or lower.endswith(("-index.htm", "-index.html", "-index-headers.html")):
            continue
        if lower.startswith("R") and lower[1:].split(".")[0].isdigit():
            continue
        # Score exhibit names: strongly prefer 99.1 / ex991 / er / pressrelease over 99.2 slides
        score = 0
        if re.search(r"99[\._\-]?0?1\b|ex991|991", lower):
            score += 100
        elif "99" in lower:
            if re.search(r"99[\._\-]?0?[2345]\b|ex99[2345]", lower):
                score += 20
            else:
                score += 75
        if any(tok in lower for tok in ("er", "earn", "press", "release", "pr", "q1", "q2", "q3", "q4")):
            score += 25
        if any(tok in lower for tok in ("slide", "pres", "deck", "script", "supplement")):
            score -= 30
        size_raw = str(it.get("size", "0")).replace(",", "")
        size_val = int(size_raw) if size_raw.isdigit() else 0
        if score > 0:
            candidates.append((score, size_val, name))

    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return candidates[0][2]


def extract_item202_issue_date(eight_k_text: str, period_end: date | None = None) -> date | None:
    """Extract explicit press-release issue date from Form 8-K Item 2.02 prose."""
    # Focus around Item 2.02 section if present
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
    # Look for classic wire datelines: "CITY, State, Month DD, YYYY --" or "--(BUSINESS WIRE)--Month DD, YYYY"
    wire_patterns = [
        rf"(?:[A-Z][A-Za-z\.\s]{{2,30}},\s*)?({MONTH_PATTERN})\s+([0-3]?\d)\s*,\s*(20[12]\d)\s*(?:--|—|–|/PRNewswire|\(BUSINESS\s+WIRE\)|\(GLOBE\s+NEWSWIRE\)|-)",
        rf"\((?:BUSINESS\s+WIRE|GLOBE\s+NEWSWIRE|PRNewswire)\)\s*(?:--|—|–|-)?\s*({MONTH_PATTERN})\s+([0-3]?\d)\s*,\s*(20[12]\d)",
    ]
    for pat in wire_patterns:
        for m in re.finditer(pat, head):
            d = parse_english_date(m.group(1), m.group(2), m.group(3))
            if d is not None and (period_end is None or d > period_end):
                return d

    # Fallback: first post-period_end date in the top 1,500 chars that is not a quarter-end phrase
    for m in DATE_MDY_RE.finditer(head[:1800]):
        prefix = head[max(0, m.start() - 35) : m.start()].lower()
        if any(w in prefix for w in ("ended", "ending", "as of", "through", "prior")):
            continue
        d = parse_english_date(m.group(1), m.group(2), m.group(3))
        if d is not None and (period_end is None or (d - period_end).days > 4):
            return d
    return None


def _parse_numeric_cell(cell: str) -> float | None:
    s = cell.strip()
    if not s or s in {"-", "—", "–", "$", "%", "N/A", "n/a", "*"}:
        return None
    s = s.replace("$", "").replace(",", "").strip()
    # Ignore percentage cells
    if "%" in s:
        return None
    neg = False
    if s.startswith("(") and s.endswith(")"):
        neg = True
        s = s[1:-1].strip()
    # Strip trailing footnote superscripts if separated by space, e.g. "16,658 (1)"
    s = re.sub(r"\s+\(\d+\)$", "", s)
    if not re.fullmatch(r"-?\d+(?:\.\d+)?", s):
        return None
    val = float(s)
    return -val if neg else val


def _collapse_row_numbers(row: list[str]) -> list[tuple[int, float]]:
    """Extract (col_index, numeric_value) pairs from a table row, skipping standalone $ and split-cell % columns."""
    nums: list[tuple[int, float]] = []
    n = len(row)
    for idx, cell in enumerate(row):
        val = _parse_numeric_cell(cell)
        if val is not None:
            # Skip numbers immediately followed by a standalone '%' cell (e.g. ['11.1', '%'])
            next_non_empty = ""
            for j in range(idx + 1, min(idx + 3, n)):
                if row[j].strip():
                    next_non_empty = row[j].strip()
                    break
            if next_non_empty in {"%", "pts", "bps"}:
                continue
            nums.append((idx, val))
    return nums


REVENUE_ROW_LABELS = (
    "total operating revenue",
    "total operating revenues",
    "total revenues",
    "total revenue",
    "total net revenue",
    "total net revenues",
    "total net sales",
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


def extract_table_3m_revenue(
    tables: list[list[list[str]]],
    period_end: date,
    full_text: str = "",
) -> TableRevenueExtraction | None:
    """Locate the Condensed Consolidated Statements of Operations table and parse 3M GAAP revenue."""
    cur_yr = str(period_end.year)
    prev_yr = str(period_end.year - 1)
    doc_lower = full_text.lower()
    doc_default_mult = 1_000.0 if ("(in thousands" in doc_lower and "(in millions" not in doc_lower) else 1_000_000.0

    best_candidate: tuple[int, TableRevenueExtraction] | None = None

    for tbl in tables:
        if len(tbl) < 4:
            continue
        header_rows = tbl[: min(8, len(tbl))]
        header_blob = " ".join(" ".join(r) for r in header_rows).lower()

        # Skip pure balance sheet, cash flow, or guidance-only tables
        if "balance sheet" in header_blob and "operations" not in header_blob and "income" not in header_blob:
            continue
        if "guidance" in header_blob or "outlook" in header_blob:
            continue

        # Detect scale multiplier in table headers (falling back to document-level financial table convention)
        mult = doc_default_mult
        if "in thousands" in header_blob or "($000" in header_blob or "$ in thousands" in header_blob:
            mult = 1_000.0
        elif "in billions" in header_blob:
            mult = 1_000_000_000.0
        elif "in millions" in header_blob or "millions of dollars" in header_blob:
            mult = 1_000_000.0

        # Score table as an income statement
        full_blob = " ".join(" ".join(r) for r in tbl[:25]).lower()
        is_income_stmt = sum(
            kw in full_blob
            for kw in ("operating income", "net income", "cost of", "operating expenses", "gross profit", "diluted")
        )
        if is_income_stmt == 0:
            continue

        has_three_months = (
            "three months" in header_blob
            or "three and " in header_blob
            or "quarter ended" in header_blob
            or "13 weeks" in header_blob
            or "12 weeks" in header_blob
        )
        # Check column header row specifically (excluding title lines like "For the Three and Six Months")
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

        # Determine year ordering in header columns (e.g., [2024, 2023] vs [2023, 2024])
        year_tokens: list[str] = []
        for hr in header_rows:
            for c in hr:
                for ym in re.findall(r"\b(20[12]\d)\b", c):
                    if ym in {cur_yr, prev_yr}:
                        year_tokens.append(ym)
        ascending_years = (
            len(year_tokens) >= 2 and year_tokens[0] == prev_yr and year_tokens[1] == cur_yr
        )

        # Scan rows for top-line revenue label
        for r in tbl:
            label_cells = [c.strip() for c in r[:3] if c.strip() and _parse_numeric_cell(c) is None and c.strip() != "$"]
            if not label_cells:
                continue
            raw_label = label_cells[0]
            norm_label = re.sub(r"[^a-z\s]", "", raw_label.lower()).strip()
            norm_label = " ".join(norm_label.split())
            if not norm_label:
                continue
            # Exclude non-GAAP adjusted revenue rows or YoY % change rows
            if any(bad in norm_label for bad in ("adjusted", "non gaap", "nongaap", "deferred", "cost of", "per share")):
                continue

            label_rank = -1
            for rk, target_lbl in enumerate(REVENUE_ROW_LABELS):
                if norm_label == target_lbl:
                    label_rank = 100 - rk
                    break
            if label_rank < 0:
                continue

            raw_nums = [v for _, v in _collapse_row_numbers(r) if v > 10]
            if not raw_nums:
                continue
            # Filter out common-size "100.0" (% of revenue) columns when dollar cells are >> 1,000
            if raw_nums[0] >= 5_000:
                nums = [v for v in raw_nums if v not in {100.0, 100}]
            else:
                nums = raw_nums

            # Pick 3-month current & prior-year values
            if len(nums) >= 3 and len(year_tokens) >= 3 and year_tokens[:3] == [cur_yr, cur_yr, prev_yr]:
                # Sequential-quarter layout: [Q_t (cur_yr), Q_{t-1} (cur_yr), Q_{t-4} (prev_yr), ...]
                cur_val_raw = nums[0]
                prior_val_raw = nums[2]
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

            # Adjust unit multiplier if values are already reported in full raw dollars (> 5e7)
            eff_mult = 1.0 if cur_val_raw > 50_000_000 else mult
            cur_usd = cur_val_raw * eff_mult
            prior_usd = (prior_val_raw * eff_mult) if (prior_val_raw is not None and prior_val_raw > 0) else None
            # Guard against picking YTD or EPS columns by checking plausible ratio
            if prior_usd is not None and not (0.2 <= cur_usd / prior_usd <= 5.0):
                prior_usd = None

            yoy_pp = (
                round(100.0 * (cur_usd - prior_usd) / prior_usd, 4)
                if (prior_usd is not None and prior_usd > 0)
                else None
            )
            table_score = label_rank + (40 if has_three_months else 0) + 10 * is_income_stmt
            cand = TableRevenueExtraction(
                current_3m_revenue_usd=cur_usd,
                prior_year_3m_revenue_usd=prior_usd,
                yoy_growth_pp=yoy_pp,
                unit_multiplier=eff_mult,
                matched_row_label=raw_label,
            )
            if best_candidate is None or table_score > best_candidate[0]:
                best_candidate = (table_score, cand)

    return best_candidate[1] if best_candidate is not None else None


@dataclass(frozen=True)
class GuidanceRangeExtraction:
    basis: str  # "dollar_range" | "dollar_plus_minus" | "yoy_pct_range"
    low: float
    high: float
    midpoint: float
    unit: str  # "USD" | "pct"
    evidence_quote: str


def extract_forward_revenue_guidance(ex99_text: str) -> GuidanceRangeExtraction | None:
    """Extract explicit next-quarter consolidated revenue guidance range when disclosed."""
    # Pattern 1: "$X.XX billion to $Y.YY billion" (or million) near outlook/expects/guidance + revenue
    p_range = re.compile(
        r"([^\n\.]{0,120}?\b(?:expect|expects|guidance|outlook|forecast)[^\n\.]{0,100}?\brevenue[s]?\b[^\n\.]{0,80}?"
        r"\$\s*(\d+(?:\.\d+)?)\s*(billion|million)?\s*(?:to|and|–|—|-)\s*\$\s*(\d+(?:\.\d+)?)\s*(billion|million))",
        re.IGNORECASE,
    )
    m = p_range.search(ex99_text)
    if m:
        u2 = m.group(5).lower()
        u1 = (m.group(3) or u2).lower()
        m1 = 1e9 if u1 == "billion" else 1e6
        m2 = 1e9 if u2 == "billion" else 1e6
        lo, hi = float(m.group(2)) * m1, float(m.group(4)) * m2
        if 0 < lo <= hi and (hi - lo) / lo < 0.35:
            return GuidanceRangeExtraction("dollar_range", lo, hi, 0.5 * (lo + hi), "USD", m.group(1).strip())

    # Pattern 2: "revenue to be approximately $X.XX billion, plus or minus $Y million" (AMD / NVDA style)
    p_pm = re.compile(
        r"([^\n\.]{0,120}?\brevenue[s]?\s+to\s+be\s+approximately\s+\$\s*(\d+(?:\.\d+)?)\s*(billion|million)"
        r"\s*,?\s*plus\s+or\s+minus\s+\$\s*(\d+(?:\.\d+)?)\s*(billion|million))",
        re.IGNORECASE,
    )
    m = p_pm.search(ex99_text)
    if m:
        mid = float(m.group(2)) * (1e9 if m.group(3).lower() == "billion" else 1e6)
        band = float(m.group(4)) * (1e9 if m.group(5).lower() == "billion" else 1e6)
        if mid > band > 0:
            return GuidanceRangeExtraction(
                "dollar_plus_minus", mid - band, mid + band, mid, "USD", m.group(1).strip()
            )

    # Pattern 3: Quarterly YoY % revenue guidance, e.g., "Total Revenue YoY Up 2% - 4%"
    p_pct = re.compile(
        r"([^\n\.]{0,90}?\b(?:[1-4]Q\d{2}|quarter)\b[^\n\.]{0,80}?\brevenue[s]?\b[^\n\.]{0,50}?"
        r"\b(up|down|increase|decrease)?\s*(\d+(?:\.\d+)?)\s*(?:%|percent)\s*(?:to|–|—|-)\s*(\d+(?:\.\d+)?)\s*(?:%|percent))",
        re.IGNORECASE,
    )
    m = p_pct.search(ex99_text)
    if m:
        sign = -1.0 if (m.group(2) or "").lower() in {"down", "decrease"} else 1.0
        v1, v2 = sign * float(m.group(3)), sign * float(m.group(4))
        lo, hi = min(v1, v2), max(v1, v2)
        return GuidanceRangeExtraction("yoy_pct_range", lo, hi, 0.5 * (lo + hi), "pct", m.group(1).strip())

    return None


def extract_organic_or_cc_growth_pp(ex99_text: str) -> tuple[float | None, str | None]:
    """Detect explicit organic or constant-currency YoY revenue/net-sales growth rate when disclosed."""
    patterns = [
        r"([^\n\.]{0,100}?\borganic\s+(?:constant[- ]currency\s+)?(?:net\s+sales|revenue[s]?)\s+(?:grew|increased|rose|declined|decreased|was\s+up|was\s+down)\s+(?:by\s+)?(\d+(?:\.\d+)?)\s*(?:%|percent))",
        r"([^\n\.]{0,120}?\b(?:net\s+sales|revenue[s]?)\b[^\n\.]{0,80}?\b(?:up|down|increased|decreased|grew)\s+\d+(?:\.\d+)?\s*(?:%|percent)[^\n\.]{0,60}?\bor\s+(\d+(?:\.\d+)?)\s*(?:%|percent)\s+(?:on\s+an?\s+)?(?:organic|constant[- ]currency))",
    ]
    for pat in patterns:
        m = re.search(pat, ex99_text, re.IGNORECASE)
        if m:
            quote = m.group(1).strip()
            val = float(m.group(2))
            if any(w in quote.lower() for w in ("declined", "decreased", "was down")):
                val = -val
            return val, quote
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
        r"\b(outage|recall|strike|plant\s+closure|fda\s+approval|clinical\s+hold|crowdstrike)\b",
        re.IGNORECASE,
    ),
    "c6_inorganic_accounting_wedge": re.compile(
        r"\b(acquisition\s+of|divestiture|constant\s+currency|foreign\s+exchange|foreign\s+currency|refinery|53rd\s+week)\b",
        re.IGNORECASE,
    ),
}


def extract_driver_evidence_snippets(ex99_text: str, max_per_channel: int = 2) -> dict[str, list[str]]:
    """Extract candidate verbatim narrative sentences for each DEACS economic channel."""
    # Focus on narrative paragraphs (first 18,000 chars, skipping short table lines)
    narrative_Window = ex99_text[:18000]
    sentences = re.split(r"(?<=[\.\!\?])\s+|\n+", narrative_Window)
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
) -> str:
    """Deterministic Entity, Date, and Numeric Neutering (Engelberg et al., 2026)."""
    out = text
    for alias in sorted(set(a for a in entity_aliases if len(a) >= 2), key=len, reverse=True):
        out = re.sub(rf"\b{re.escape(alias)}\b", "[FIRM]", out, flags=re.IGNORECASE)
    # Mask wire city datelines and explicit dates
    out = DATE_MDY_RE.sub("[DATE]", out)
    out = re.sub(r"\b20[12]\d\b", "[YEAR]", out)
    if mask_numbers:
        out = re.sub(r"\$\s*\d[\d,]*(?:\.\d+)?\s*(?:billion|million|thousand)?", "[AMT]", out, flags=re.IGNORECASE)
        out = re.sub(r"\b\d+(?:\.\d+)?\s*(?:%|percent|bps|basis\s+points)\b", "[PCT]", out, flags=re.IGNORECASE)
        out = re.sub(r"\b\d[\d,]*(?:\.\d+)?\b", "[NUM]", out)
    return out
