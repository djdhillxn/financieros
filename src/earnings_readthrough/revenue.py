"""Quarterly revenue growth, from the press-release table and from XBRL company facts.

Press releases give the three-month revenue with its prior-year figure, organic or constant-currency growth,
next-quarter guidance (full-year ranges are rejected), and the text with the financial tables taken out.

Company facts are read as they were first reported:
  - only facts filed by the date in question, and the first filing of each period;
  - never the SEC's `frame` label, which moves to later, restated filings;
  - the prior year comes from the same filing where possible, so growth uses one accounting basis across the
    2018 change in revenue rules. The originally filed figure is kept beside it, and a gap between the two is
    flagged as a recast (Terex, third quarter of 2019: 9.84 points);
  - a fourth quarter worked out as full year minus nine months is checked against the press release when
    discontinued operations could distort it.
"""

from dataclasses import dataclass
from datetime import date, timedelta
import hashlib
import re

from earnings_readthrough.filings import (
    _YTD_ONLY_CELL_RE, _extract_cell_period_tokens, _split_prose_sentences, extract_ex99_dateline_date,
    extract_item202_issue_date, extract_reported_period_end_hint, parse_html_document,
    parse_html_document_structured, rank_candidate_earnings_exhibits,
)
from earnings_readthrough.masking import neuter_release_text


# ------------------------------------------------------------------------------------------------------------
# Press releases (8-K Exhibit 99)
# ------------------------------------------------------------------------------------------------------------


def select_earnings_exhibit_filename(index_json, primary_doc=""):
    """Choose the top-ranked Exhibit 99.1 earnings press release HTML/text file from EDGAR index.json."""
    ranked = rank_candidate_earnings_exhibits(index_json, primary_doc=primary_doc)
    return ranked[0] if ranked else None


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


def _parse_numeric_cell(cell):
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


def _collapse_row_numbers_with_raw(row, excluded_cols=None):
    """Extract `(col_index, numeric_value, raw_cell)` triples, stitching Workiva split-parenthesis negatives."""
    nums = []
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
            close_idx = None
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


def _collapse_row_numbers(row, excluded_cols=None):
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


def extract_table_3m_revenue(tables, period_end, full_text="", table_captions=None):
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

    scored_candidates = []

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

        excluded_cols = set()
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
        all_hdr_years = []
        col_period_tokens = []
        for hr in header_rows[:5]:
            # Stop scanning header rows once we hit the revenue data row itself
            first_non_empty = next((c.strip().lower() for c in hr if c.strip()), "")
            if any(first_non_empty.startswith(lbl) for lbl in ("total operating revenue", "total revenue", "net sales", "revenues")):
                break
            row_all_toks = []
            row_3m_toks = []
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
            raw_nums = []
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

            q_reason = None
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


def _unit_to_mult(unit_str, fallback_mult=None):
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


def _passes_quarterly_usd_bounds(lo, hi, ref_quarterly_rev_usd):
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


def _extract_guidance_from_tables(tables, table_captions, ref_quarterly_rev_usd):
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

        tbl_mult = None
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


def extract_forward_revenue_guidance(
    ex99_text, *, tables=None, table_captions=None, reference_quarterly_revenue_usd=None
):
    """Extract explicit next-quarter consolidated revenue guidance across prose bullets and HTML tables."""
    # 1. Section-aware prose line scan (tracks quarterly vs. full-year outlook subheaders!)
    active_section = None  # "quarter" | "full_year" | None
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


_GUIDANCE_WITHDRAWAL_PATTERNS = (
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


def extract_guidance_withdrawal_flag(text):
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


def extract_organic_or_cc_growth_pp(ex99_text):
    """Detect explicit consolidated organic or constant-currency YoY revenue/net-sales growth rate."""
    # Prefer organic (strips both FX and M&A) over constant-currency (strips FX) when both appear
    best_cc = None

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


CHANNEL_SEED_PATTERNS = {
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


def extract_driver_evidence_snippets(ex99_text, max_per_channel=2):
    """Extract candidate verbatim narrative sentences for each DEACS economic channel."""
    narrative_window = ex99_text[:18000]
    sentences = re.split(r"(?<=[\.\!\?])\s+|\n+", narrative_window)
    results = {k: [] for k in CHANNEL_SEED_PATTERNS}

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
    text,
    entity_aliases=(),
    mask_numbers=True,
    *,
    entity_name="",
    ticker="",
    header_sample="",
    peer_gazetteer=None,
):
    """Deterministic Entity, Peer, Exec, City, Date, and Numeric Neutering (delegates to `masking`)."""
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


def classify_release_document_kind(doc, table_revenue):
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
    driver_snippets: dict
    prose_narrative: str | None
    neutered_narrative: str | None
    release_kind: str = "full_results_release"
    commentary_basis_differs_from_gaap: bool = False
    reported_period_end_hint: date | None = None
    guidance_withdrawn: bool = False


def parse_complete_8k_release(
    raw_ex99_html,
    *,
    period_end,
    raw_8k_html=None,
    entity_name="",
    ticker="",
    entity_aliases=(),
    peer_gazetteer=None,
    reference_quarterly_revenue_usd=None,
    max_narrative_chars=24000,
):
    """Single source-of-truth Form 8-K + Exhibit 99.1 parser shared across audit and async ingestion."""
    item202_dt = None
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


# ------------------------------------------------------------------------------------------------------------
# Structured company facts (XBRL)
# ------------------------------------------------------------------------------------------------------------

DEFAULT_REVENUE_CONCEPTS = (
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "Revenues",
    "SalesRevenueNet",
    "SalesRevenueGoodsNet",
    "OperatingRevenues",
    "SalesRevenueServicesNet",
)

DISCONTINUED_OPS_CONCEPTS = (
    "IncomeLossFromDiscontinuedOperationsNetOfTax",
    "IncomeLossFromDiscontinuedOperationsNetOfTaxAttributableToReportingEntity",
    "DiscontinuedOperationIncomeLossFromDiscontinuedOperationBeforeIncomeTax",
    "DisposalGroupIncludingDiscontinuedOperationRevenue",
)

VALID_PERIODIC_FORMS = frozenset({"10-Q", "10-K", "10-Q/A", "10-K/A"})


@dataclass(frozen=True)
class RawSpanFact:
    concept: str
    concept_rank: int
    start: date
    end: date
    duration_days: int
    val: float
    filed: date
    form: str
    accn: str
    fp: str


@dataclass(frozen=True)
class QuarterlyRevenueRecord:
    period_start: date
    period_end: date
    duration_days: int
    fiscal_quarter_hint: str  # "Q1" | "Q2" | "Q3" | "Q4"
    revenue_usd: float
    first_filed_date: date
    source_form: str
    source_accn: str
    concept: str
    derivation: str  # "standalone_3m" | "derived_fy_minus_9m_ytd" | "retail_16wk"
    prior_year_revenue_usd: float | None = None
    prior_year_basis: str | None = None  # "same_accession_comparative" | "prior_year_first_reported"
    yoy_growth_pp: float | None = None
    orig_filed_prior_year_usd: float | None = None
    orig_vintage_yoy_growth_pp: float | None = None
    is_recast_denominator: bool = False
    recast_wedge_pp: float | None = None
    has_discontinued_ops_tag: bool = False
    is_backfilled_comparative_only: bool = False


@dataclass(frozen=True)
class FirstReleaseReconciliationResult:
    """Authoritative outcome/feature revenue reconciliation between first-release EX-99 and XBRL."""

    valid: bool
    quarantine_reason: str | None
    source_used: str  # "ex99_reconciled_with_xbrl" | "ex99_3m_authoritative" | "xbrl_same_accession"
    current_3m_revenue_usd: float | None
    prior_year_3m_revenue_usd: float | None
    yoy_growth_pp: float | None
    orig_filed_prior_year_usd: float | None
    is_recast_denominator: bool
    recast_wedge_pp: float | None
    dollar_diff_pct: float | None
    yoy_diff_pp: float | None
    orig_vintage_yoy_pp: float | None = None


def _is_original_form(form):
    """Sort helper: prefer original 10-Q / 10-K (0) over amended /A (1) on identical filing date."""
    return 1 if form.endswith("/A") else 0


def _extract_discontinued_ops_accessions(us_gaap, as_of_date=None):
    """Identify filing accessions that report non-zero discontinued-operations line items."""
    flagged = set()
    for d_concept in DISCONTINUED_OPS_CONCEPTS:
        c_obj = us_gaap.get(d_concept)
        if not c_obj:
            continue
        for row in c_obj.get("units", {}).get("USD", []):
            filed_s = row.get("filed")
            val = row.get("val")
            accn = str(row.get("accn") or "")
            if not (filed_s and accn) or val is None:
                continue
            if as_of_date is not None and date.fromisoformat(filed_s) > as_of_date:
                continue
            if abs(float(val)) > 0.0:
                flagged.add(accn)
    return flagged


def extract_quarterly_revenues(
    companyfacts,
    as_of_date=None,
    concepts_priority=DEFAULT_REVENUE_CONCEPTS,
    q_duration=(75, 105),
    q_retail_16wk=(106, 118),
    q3_ytd_duration=(255, 290),
    fy_duration=(350, 380),
    recast_flag_threshold_pct=1.0,
):
    """Extract point-in-time as-first-reported quarterly consolidated revenues, YoY growth, and recast flags."""
    us_gaap = companyfacts.get("facts", {}).get("us-gaap", {})
    disc_ops_accns = _extract_discontinued_ops_accessions(us_gaap, as_of_date=as_of_date)
    raw_facts = []

    for rank, concept in enumerate(concepts_priority):
        c_obj = us_gaap.get(concept)
        if not c_obj:
            continue
        usd_rows = c_obj.get("units", {}).get("USD", [])
        for row in usd_rows:
            form = row.get("form", "")
            if form not in VALID_PERIODIC_FORMS:
                continue
            start_s, end_s, filed_s = row.get("start"), row.get("end"), row.get("filed")
            val = row.get("val")
            if not (start_s and end_s and filed_s) or val is None:
                continue
            filed_d = date.fromisoformat(filed_s)
            if as_of_date is not None and filed_d > as_of_date:
                continue
            start_d = date.fromisoformat(start_s)
            end_d = date.fromisoformat(end_s)
            dur = (end_d - start_d).days
            if dur <= 0:
                continue
            raw_facts.append(
                RawSpanFact(
                    concept=concept,
                    concept_rank=rank,
                    start=start_d,
                    end=end_d,
                    duration_days=dur,
                    val=float(val),
                    filed=filed_d,
                    form=form,
                    accn=str(row.get("accn", "")),
                    fp=str(row.get("fp", "")),
                )
            )

    if not raw_facts:
        return []

    by_accn_concept = {}
    for f in raw_facts:
        by_accn_concept.setdefault((f.accn, f.concept), []).append(f)

    earliest_by_span = {}
    for f in sorted(raw_facts, key=lambda x: (x.filed, _is_original_form(x.form), x.concept_rank)):
        key = (f.start, f.end)
        if key not in earliest_by_span:
            earliest_by_span[key] = f

    q_spans = {}
    ytd9_by_start = {}
    fy_spans = []

    for (_, _), f in sorted(earliest_by_span.items(), key=lambda kv: (kv[0][1], kv[1].filed)):
        d = f.duration_days
        if q_duration[0] <= d <= q_duration[1]:
            if f.end not in q_spans or f.filed < q_spans[f.end][0].filed:
                q_spans[f.end] = (f, "standalone_3m")
        elif q_retail_16wk[0] <= d <= q_retail_16wk[1]:
            if f.end not in q_spans or f.filed < q_spans[f.end][0].filed:
                q_spans[f.end] = (f, "retail_16wk")
        elif q3_ytd_duration[0] <= d <= q3_ytd_duration[1]:
            ytd9_by_start.setdefault(f.start, []).append(f)
        elif fy_duration[0] <= d <= fy_duration[1]:
            fy_spans.append(f)

    quarter_records = {}
    for end_d, (f, deriv) in q_spans.items():
        fp_hint = f.fp if f.fp in {"Q1", "Q2", "Q3", "Q4"} else "Q?"
        is_backfilled = (f.filed - f.end).days > 200
        quarter_records[end_d] = QuarterlyRevenueRecord(
            period_start=f.start,
            period_end=f.end,
            duration_days=f.duration_days,
            fiscal_quarter_hint=fp_hint,
            revenue_usd=f.val,
            first_filed_date=f.filed,
            source_form=f.form,
            source_accn=f.accn,
            concept=f.concept,
            derivation=deriv,
            has_discontinued_ops_tag=(f.accn in disc_ops_accns),
            is_backfilled_comparative_only=is_backfilled,
        )

    derived_q4_meta = {}
    for fy in sorted(fy_spans, key=lambda x: (x.end, x.filed, _is_original_form(x.form), x.concept_rank)):
        existing_q = quarter_records.get(fy.end)
        if existing_q is not None and (existing_q.first_filed_date - fy.end).days <= 135:
            if existing_q.derivation != "derived_fy_minus_9m_ytd" or existing_q.first_filed_date <= fy.filed:
                continue
        candidates_9m = ytd9_by_start.get(fy.start, [])
        if not candidates_9m:
            continue
        valid_9m = [
            y for y in candidates_9m if q_duration[0] <= (fy.end - y.end).days <= q_retail_16wk[1]
        ]
        if not valid_9m:
            continue
        valid_9m.sort(key=lambda x: (x.filed, abs(x.concept_rank - fy.concept_rank)))
        y9 = valid_9m[0]
        q4_start = y9.end
        q4_days = (fy.end - y9.end).days
        q4_val = fy.val - y9.val
        if q4_val <= 0:
            continue
        eff_filed = max(fy.filed, y9.filed)
        # Only replace an existing 3M span when the 3M span was a late (>135d) comparative footnote
        # tag filed strictly after the contemporaneous FY - 9M_YTD 10-K (+14d same-cycle grace).
        if existing_q is not None and existing_q.first_filed_date <= eff_filed + timedelta(days=14):
            continue
        quarter_records[fy.end] = QuarterlyRevenueRecord(
            period_start=q4_start,
            period_end=fy.end,
            duration_days=q4_days,
            fiscal_quarter_hint="Q4",
            revenue_usd=q4_val,
            first_filed_date=eff_filed,
            source_form=fy.form,
            source_accn=fy.accn,
            concept=fy.concept,
            derivation="derived_fy_minus_9m_ytd",
            has_discontinued_ops_tag=(fy.accn in disc_ops_accns or y9.accn in disc_ops_accns),
            is_backfilled_comparative_only=((eff_filed - fy.end).days > 200),
        )
        derived_q4_meta[fy.end] = (fy, y9)

    sorted_ends = sorted(quarter_records.keys())
    final_records = []

    for end_d in sorted_ends:
        rec = quarter_records[end_d]
        prior_val = None
        prior_basis = None

        # Always look up the originally reported q-4 revenue strictly filed <= rec.first_filed_date
        hist_candidates = [
            quarter_records[pe]
            for pe in sorted_ends
            if 350 <= (rec.period_end - pe).days <= 378
            and quarter_records[pe].first_filed_date <= rec.first_filed_date
            and quarter_records[pe].revenue_usd > 0
        ]
        orig_prior_val = None
        if hist_candidates:
            hist_candidates.sort(key=lambda r: abs((rec.period_end - r.period_end).days - 365))
            orig_prior_val = hist_candidates[0].revenue_usd

        if rec.derivation in {"standalone_3m", "retail_16wk"}:
            same_accn_facts = by_accn_concept.get((rec.source_accn, rec.concept), [])
            comp_matches = [
                sf
                for sf in same_accn_facts
                if 350 <= (rec.period_end - sf.end).days <= 378
                and abs(sf.duration_days - rec.duration_days) <= 10
                and sf.val > 0
            ]
            if comp_matches:
                comp_matches.sort(key=lambda sf: abs((rec.period_end - sf.end).days - 365))
                prior_val = comp_matches[0].val
                prior_basis = "same_accession_comparative"

        elif rec.derivation == "derived_fy_minus_9m_ytd" and end_d in derived_q4_meta:
            fy_f, y9_f = derived_q4_meta[end_d]
            fy_comps = [
                sf
                for sf in by_accn_concept.get((fy_f.accn, fy_f.concept), [])
                if 350 <= (fy_f.end - sf.end).days <= 378 and fy_duration[0] <= sf.duration_days <= fy_duration[1]
            ]
            y9_comps = [
                sf
                for sf in by_accn_concept.get((y9_f.accn, y9_f.concept), [])
                if 350 <= (y9_f.end - sf.end).days <= 378
                and q3_ytd_duration[0] <= sf.duration_days <= q3_ytd_duration[1]
            ]
            fy_comps.sort(key=lambda sf: abs((fy_f.end - sf.end).days - 365))
            y9_comps.sort(key=lambda sf: abs((y9_f.end - sf.end).days - 365))
            if fy_comps and y9_comps and fy_comps[0].start == y9_comps[0].start:
                cand_q4_prior = fy_comps[0].val - y9_comps[0].val
                if cand_q4_prior > 0:
                    prior_val = cand_q4_prior
                    prior_basis = "same_accession_comparative"

        if prior_val is None and orig_prior_val is not None:
            prior_val = orig_prior_val
            prior_basis = "prior_year_first_reported"

        yoy_pp = None
        if prior_val is not None and prior_val > 0:
            yoy_pp = round(100.0 * (rec.revenue_usd - prior_val) / prior_val, 4)

        orig_yoy_pp = None
        if orig_prior_val is not None and orig_prior_val > 0:
            orig_yoy_pp = round(100.0 * (rec.revenue_usd - orig_prior_val) / orig_prior_val, 4)

        is_recast = False
        recast_wedge = None
        if (
            prior_basis == "same_accession_comparative"
            and prior_val is not None
            and orig_prior_val is not None
            and orig_prior_val > 0
            and yoy_pp is not None
            and orig_yoy_pp is not None
        ):
            pct_shift = 100.0 * abs(prior_val - orig_prior_val) / orig_prior_val
            recast_wedge = round(yoy_pp - orig_yoy_pp, 4)
            if pct_shift > recast_flag_threshold_pct:
                is_recast = True

        final_records.append(
            QuarterlyRevenueRecord(
                period_start=rec.period_start,
                period_end=rec.period_end,
                duration_days=rec.duration_days,
                fiscal_quarter_hint=rec.fiscal_quarter_hint,
                revenue_usd=rec.revenue_usd,
                first_filed_date=rec.first_filed_date,
                source_form=rec.source_form,
                source_accn=rec.source_accn,
                concept=rec.concept,
                derivation=rec.derivation,
                prior_year_revenue_usd=prior_val,
                prior_year_basis=prior_basis,
                yoy_growth_pp=yoy_pp,
                orig_filed_prior_year_usd=orig_prior_val,
                orig_vintage_yoy_growth_pp=orig_yoy_pp,
                is_recast_denominator=is_recast,
                recast_wedge_pp=recast_wedge,
                has_discontinued_ops_tag=rec.has_discontinued_ops_tag,
                is_backfilled_comparative_only=rec.is_backfilled_comparative_only,
            )
        )

    return final_records


def reconcile_first_release_and_xbrl(
    *,
    fiscal_quarter_hint,
    ex99_current_usd,
    ex99_prior_usd,
    ex99_has_explicit_3m_header=True,
    ex99_quarantine_reason=None,
    xbrl_current_usd=None,
    xbrl_prior_usd=None,
    xbrl_yoy_pp=None,
    xbrl_derivation="standalone_3m",
    xbrl_orig_prior_usd=None,
    xbrl_has_discontinued_ops=False,
    require_q4_3m_table=True,
    max_dollar_diff_pct=0.50,
    max_yoy_diff_pp=0.25,
    recast_flag_threshold_pct=1.00,
):
    """Reconcile first-release EX-99 3-month GAAP comparative figures against first-filed XBRL.

    Follows the V2 Data Contract:
      - Both current and prior-year comparative revenue come from the first full results release
        when available and clean, cross-checked against XBRL.
      - Never allows an unaligned Q4 `FY - 9M_YTD` XBRL subtraction with discontinued operations
        to override a clean 3-month Q4 table or slip through unflagged.
      - Flags `is_recast_denominator` and computes `recast_wedge_pp` relative to `xbrl_orig_prior_usd`.
    """
    if ex99_quarantine_reason:
        return FirstReleaseReconciliationResult(
            False, ex99_quarantine_reason, "quarantined", None, None, None, xbrl_orig_prior_usd, False, None, None, None
        )

    has_clean_ex99 = (
        ex99_current_usd is not None
        and ex99_current_usd > 0
        and ex99_prior_usd is not None
        and ex99_prior_usd > 0
    )

    if fiscal_quarter_hint == "Q4" and require_q4_3m_table:
        if has_clean_ex99 and not ex99_has_explicit_3m_header:
            return FirstReleaseReconciliationResult(
                False,
                "q4_table_lacks_explicit_3m_header",
                "quarantined",
                None,
                None,
                None,
                xbrl_orig_prior_usd,
                False,
                None,
                None,
                None,
            )

    def _compute_recast(cur_v, pri_v):
        yoy_v = round(100.0 * (cur_v - pri_v) / pri_v, 4)
        is_rec = False
        wedge_v = None
        orig_yoy = None
        if xbrl_orig_prior_usd is not None and xbrl_orig_prior_usd > 0:
            orig_yoy = round(100.0 * (cur_v - xbrl_orig_prior_usd) / xbrl_orig_prior_usd, 4)
            wedge_v = round(yoy_v - orig_yoy, 4)
            if 100.0 * abs(pri_v - xbrl_orig_prior_usd) / xbrl_orig_prior_usd > recast_flag_threshold_pct:
                is_rec = True
        return yoy_v, is_rec, wedge_v, orig_yoy

    if has_clean_ex99:
        assert ex99_current_usd is not None and ex99_prior_usd is not None
        ex99_yoy, is_rec, wedge_v, orig_yoy_v = _compute_recast(ex99_current_usd, ex99_prior_usd)

        if xbrl_current_usd is not None and xbrl_current_usd > 0:
            d_diff_pct = round(100.0 * abs(ex99_current_usd - xbrl_current_usd) / xbrl_current_usd, 4)
            y_diff_pp = round(abs(ex99_yoy - xbrl_yoy_pp), 4) if xbrl_yoy_pp is not None else None

            if d_diff_pct <= max_dollar_diff_pct and (y_diff_pp is None or y_diff_pp <= max_yoy_diff_pp):
                return FirstReleaseReconciliationResult(
                    True,
                    None,
                    "ex99_reconciled_with_xbrl",
                    ex99_current_usd,
                    ex99_prior_usd,
                    ex99_yoy,
                    xbrl_orig_prior_usd,
                    is_rec,
                    wedge_v,
                    d_diff_pct,
                    y_diff_pp,
                    orig_yoy_v,
                )

            # If Q4 XBRL was derived via FY - 9M_YTD and has discontinued ops (or recast prior year),
            # FY (10-K) and 9M (Q3 10-Q) sit on misaligned bases while EX-99 3M table is same-basis!
            if xbrl_derivation == "derived_fy_minus_9m_ytd" and (xbrl_has_discontinued_ops or is_rec):
                return FirstReleaseReconciliationResult(
                    True,
                    None,
                    "ex99_3m_authoritative_q4_disc_ops",
                    ex99_current_usd,
                    ex99_prior_usd,
                    ex99_yoy,
                    xbrl_orig_prior_usd,
                    True,
                    wedge_v,
                    d_diff_pct,
                    y_diff_pp,
                    orig_yoy_v,
                )

            return FirstReleaseReconciliationResult(
                False,
                f"unreconciled_ex99_vs_xbrl_dollar_{d_diff_pct:.2f}pct_yoy_{(y_diff_pp or 0.0):.2f}pp",
                "quarantined",
                None,
                None,
                None,
                xbrl_orig_prior_usd,
                is_rec,
                wedge_v,
                d_diff_pct,
                y_diff_pp,
                orig_yoy_v,
            )

        return FirstReleaseReconciliationResult(
            True,
            None,
            "ex99_3m_authoritative",
            ex99_current_usd,
            ex99_prior_usd,
            ex99_yoy,
            xbrl_orig_prior_usd,
            is_rec,
            wedge_v,
            None,
            None,
            orig_yoy_v,
        )

    # Fallback when EX-99 table is unavailable: in V2 (`require_q4_3m_table=True`), Q4 requires a
    # separate 3-month comparative table and NEVER falls back to `FY - 9M_YTD` XBRL subtraction.
    if require_q4_3m_table and xbrl_derivation == "derived_fy_minus_9m_ytd":
        q4_reason = (
            "q4_disc_ops_fy_minus_9m_without_ex99_3m_table"
            if xbrl_has_discontinued_ops
            else "q4_requires_separate_3m_table_got_fy_minus_9m"
        )
        return FirstReleaseReconciliationResult(
            False,
            q4_reason,
            "quarantined",
            None,
            None,
            None,
            xbrl_orig_prior_usd,
            False,
            None,
            None,
            None,
            None,
        )

    if (
        xbrl_current_usd is not None
        and xbrl_current_usd > 0
        and xbrl_prior_usd is not None
        and xbrl_prior_usd > 0
    ):
        x_yoy, is_rec, wedge_v, orig_yoy_v = _compute_recast(xbrl_current_usd, xbrl_prior_usd)
        return FirstReleaseReconciliationResult(
            True,
            None,
            "xbrl_same_accession",
            xbrl_current_usd,
            xbrl_prior_usd,
            x_yoy,
            xbrl_orig_prior_usd,
            is_rec,
            wedge_v,
            None,
            None,
            orig_yoy_v,
        )

    return FirstReleaseReconciliationResult(
        False,
        "missing_consolidated_3m_revenue",
        "quarantined",
        None,
        None,
        None,
        xbrl_orig_prior_usd,
        False,
        None,
        None,
        None,
    )
