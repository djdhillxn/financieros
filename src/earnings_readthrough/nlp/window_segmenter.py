"""Exact-Offset 3-Sentence Window Segmenter & Period/Metric Scope Filter.

Splits earnings release `prose_narrative` into sentences while preserving exact untouched
character offsets `(char_start, char_end)` (`prose[char_start:char_end] == center_sentence`),
constructs 3-sentence context windows `(s_{k-1}, s_k, s_{k+1})`, and deterministically excludes:
  1. Legal safe-harbor / PSLRA risk-factor bullets (e.g., TXN hypothetical risk semicolon lists),
  2. Forward outlook & future-quarter guidance sentences (e.g., DAL 'As we move into 2025, we expect'),
  3. YTD / full-year-only summaries lacking current-quarter reference,
  4. Non-sales capital-return, expense, fuel-cost, tax, or EPS-only sentences (e.g., LUV '$750M
     accelerated share repurchase', DAL 'Adjusted fuel price of $2.64 per gallon').
"""

from __future__ import annotations

import re

from earnings_readthrough.attribution_schema import EvidenceWindow
from earnings_readthrough.entity_neuterer import UniverseEntityGazetteer, neuter_release_text

_SENT_BOUNDARY_RE = re.compile(
    r"(?<!\bInc)(?<!\bCorp)(?<!\bCo)(?<!\bLtd)(?<!\bvs)(?<!\bapprox)(?<!\bNo)(?<!\bMr)(?<!\bMs)(?<!\bDr)"
    r"(?<!\bJan)(?<!\bFeb)(?<!\bMar)(?<!\bApr)(?<!\bJun)(?<!\bJul)(?<!\bAug)(?<!\bSep)(?<!\bSept)"
    r"(?<!\bOct)(?<!\bNov)(?<!\bDec)(?<=[a-z0-9%\)\"”’])[\.\!\?]\s+(?=[A-Z•▪◦“\"\(])"
)

_LEGAL_BOILERPLATE_RE = re.compile(
    r"\b(?:forward[- ]looking\s+statements?|safe\s+harbor|private\s+securities\s+litigation|"
    r"differ\s+materially\s+from|risks?\s+and\s+uncertainties|undue\s+reliance|"
    r"obligation\s+to\s+update|adverse\s+resolution\s+of\s+tax\s+audits|"
    r"that\s+differs?\s+from\s+forecasts|form\s+10-[kq]|sec\s+filings?)\b",
    re.IGNORECASE,
)

_FORWARD_OUTLOOK_RE = re.compile(
    r"\b(?:we\s+(?:now\s+)?(?:expect|anticipate|project|forecast|estimate)|"
    r"(?:company|management)\s+(?:now\s+)?(?:expects|anticipates|projects|forecasts|estimates)|"
    r"is\s+expected\s+to\s+be|are\s+expected\s+to\s+be|"
    r"as\s+we\s+(?:move|enter|look|head)\s+into|"
    r"looking\s+(?:ahead|forward)|for\s+the\s+upcoming|"
    r"(?:guidance|outlook)\s+(?:for|is|remains|assumes)|"
    r"expects?\s+[^\n]{0,50}?\bto\s+inflect|"
    r"expected\s+to\s+(?:improve|grow|decline|increase|decrease)\s+through\s+the\s+second\s+half)\b",
    re.IGNORECASE,
)

_OUTLOOK_SECTION_HEADER_RE = re.compile(
    r"^(?:•\s*)?(?:business\s+outlook|financial\s+outlook|financial\s+guidance|"
    r"(?:first|second|third|fourth|next|[1-4]q|q[1-4]|full[- ]year|fy\s*20?\d{2})[^\n]{0,35}(?:outlook|guidance|forecast))\s*:?$",
    re.IGNORECASE,
)

_YTD_OR_FY_ONLY_RE = re.compile(
    r"\b(?:six\s+months\s+ended|nine\s+months\s+ended|first\s+(?:six|nine)\s+months|"
    r"year[- ]to[- ]date|full[- ]year\s+20\d{2}\s+(?:revenue|sales|results))\b",
    re.IGNORECASE,
)

_CURRENT_QUARTER_ANCHOR_RE = re.compile(
    r"\b(?:quarter|quarterly|three\s+months|[1-4]q|q[1-4])\b",
    re.IGNORECASE,
)

_CAPITAL_RETURN_OR_NON_OPERATING_RE = re.compile(
    r"\b(?:share\s+repurchase|repurchas(?:ed|ing)\s+(?:shares|\$|\d)|"
    r"accelerated\s+share\s+repurchase|\basr\b|buyback\s+program|"
    r"quarterly\s+dividend|cash\s+dividend|board\s+of\s+directors\s+authorized|"
    r"conference\s+call\s+and\s+webcast|dial[- ]in\s+number|live\s+webcast)\b",
    re.IGNORECASE,
)

_SALES_REVENUE_SUBJECT_RE = re.compile(
    r"\b(?:revenue[s]?|net\s+sales|total\s+sales|\bsales\b|top[- ]line|bookings|billings|"
    r"orders|shipments|backlog|unit\s+revenue[s]?|trasm|prasm|rasm|comparable\s+sales|"
    r"same[- ]store\s+sales|procedure\s+volume[s]?|\bvolumes?\b|end[- ]market\s+demand|"
    r"end[- ]user\s+demand|customer\s+demand|market\s+demand|travel\s+demand|industry\s+demand|"
    r"market\s+share|share\s+gain[s]?|share\s+loss(?:es)?|dealer\s+inventor(?:y|ies)|"
    r"dealers?\s+reduced\s+(?:their\s+)?inventor(?:y|ies)|channel\s+inventor(?:y|ies))\b",
    re.IGNORECASE,
)

_PURE_EXPENSE_COST_EPS_RE = re.compile(
    r"\b(?:adjusted\s+fuel\s+price|fuel\s+expense|effective\s+tax\s+rate|income\s+tax\s+expense|"
    r"interest\s+expense|operating\s+expense[s]?|cost\s+initiative|minimizing\s+hiring|"
    r"diluted\s+earnings\s+per\s+share|net\s+income\s+per\s+diluted|free\s+cash\s+flow|"
    r"capital\s+expenditures|cash\s+and\s+cash\s+equivalents|total\s+debt)\b",
    re.IGNORECASE,
)

_SEGMENT_SCOPE_RE = re.compile(
    r"\b(?:segment|segments|division|business\s+unit|product\s+line|on[- ]highway|off[- ]highway|"
    r"class\s+8|medium[- ]duty|orthopaedics|medsurg|diagnostics|nutrition|automotive\s+market|"
    r"industrial\s+market|data\s+center\s+segment|client\s+segment|commercial\s+aviation)\b",
    re.IGNORECASE,
)

_ADJUSTED_OR_ORGANIC_BASIS_RE = re.compile(
    r"\b(?:organic|constant[- ]currenc(?:y|ies)|operational\s+basis|adjusted\s+(?:operating\s+)?(?:revenue|net\s+sales)|"
    r"excluding\s+(?:third[- ]party\s+)?refinery)\b",
    re.IGNORECASE,
)


def split_sentences_with_offsets(text: str) -> list[tuple[int, int, str]]:
    """Split text into `(char_start, char_end, verbatim_sentence)` tuples preserving exact indices."""
    if not text:
        return []
    out: list[tuple[int, int, str]] = []
    line_cursor = 0
    for raw_line in text.splitlines(keepends=True):
        stripped = raw_line.strip()
        if not stripped:
            line_cursor += len(raw_line)
            continue
        lead_ws = len(raw_line) - len(raw_line.lstrip())
        content_len = len(raw_line.rstrip()) - lead_ws
        line_start = line_cursor + lead_ws
        line_content = raw_line[lead_ws : lead_ws + content_len]

        last_idx = 0
        for m in _SENT_BOUNDARY_RE.finditer(line_content):
            # Split right after punctuation, skipping inter-sentence whitespace
            punct_end = m.start() + 1
            seg = line_content[last_idx:punct_end].strip()
            if seg:
                rel_off = line_content.find(seg, last_idx)
                s_abs = line_start + rel_off
                e_abs = s_abs + len(seg)
                out.append((s_abs, e_abs, text[s_abs:e_abs]))
            last_idx = m.end()

        tail = line_content[last_idx:].strip()
        if tail:
            rel_off = line_content.find(tail, last_idx)
            s_abs = line_start + rel_off
            e_abs = s_abs + len(tail)
            out.append((s_abs, e_abs, text[s_abs:e_abs]))

        line_cursor += len(raw_line)

    return out


def classify_sentence_scope(
    sentence: str,
    in_outlook_section: bool = False,
) -> tuple[str, str, bool, str | None]:
    """Return `(period_scope, metric_scope, is_eligible_sales_window, exclusion_reason)`."""
    s = sentence.strip()
    if len(s) < 25:
        return "current_quarter", "non_sales", False, "too_short"

    # 1. Legal safe-harbor / risk-factor bullet list check (incl. semicolon-ended risk enumerations)
    if _LEGAL_BOILERPLATE_RE.search(s) or (s.startswith("•") and s.endswith(";") and "forecast" in s.lower()):
        return "legal_boilerplate", "non_sales", False, "legal_safe_harbor_or_risk_bullet"

    # 2. Capital return / share buyback / call dial-in check
    if _CAPITAL_RETURN_OR_NON_OPERATING_RE.search(s) and not re.search(r"\b(?:revenue[s]?|net\s+sales)\s+(?:grew|increased|decreased|declined|rose|was)\b", s, re.IGNORECASE):
        return "current_quarter", "non_sales", False, "capital_return_buyback_or_call_notice"

    # 3. Forward outlook / guidance check
    if in_outlook_section or _FORWARD_OUTLOOK_RE.search(s):
        return "forward_outlook", "consolidated_sales", False, "forward_outlook_or_guidance"

    # 4. YTD / Full-Year-only check
    if _YTD_OR_FY_ONLY_RE.search(s) and not _CURRENT_QUARTER_ANCHOR_RE.search(s):
        return "ytd_or_full_year", "consolidated_sales", False, "ytd_or_full_year_without_current_quarter"

    # 5. Must link to a top-line sales/revenue/demand/volume/share subject (not pure expense/fuel/tax/EPS)
    has_sales_subj = bool(_SALES_REVENUE_SUBJECT_RE.search(s))
    has_pure_exp = bool(_PURE_EXPENSE_COST_EPS_RE.search(s))
    if not has_sales_subj:
        return "current_quarter", "non_sales", False, "no_sales_or_demand_subject"
    if has_pure_exp and not re.search(r"\b(?:revenue[s]?|net\s+sales|unit\s+revenue[s]?|end[- ]market\s+demand|market\s+share)\b", s, re.IGNORECASE):
        return "current_quarter", "non_sales", False, "expense_cost_or_eps_dominated"

    if _ADJUSTED_OR_ORGANIC_BASIS_RE.search(s) and not re.search(r"\breported\s+basis|\bgaap\b", s, re.IGNORECASE):
        m_scope = "adjusted_or_organic_sales"
    elif _SEGMENT_SCOPE_RE.search(s):
        m_scope = "segment_sales"
    else:
        m_scope = "consolidated_sales"

    return "current_quarter", m_scope, True, None


def build_release_evidence_windows(
    prose_narrative: str | None,
    *,
    accession_number: str = "",
    entity_name: str = "",
    ticker: str = "",
    peer_gazetteer: UniverseEntityGazetteer | None = None,
    mask_numbers: bool = True,
    max_chars: int = 24000,
) -> list[EvidenceWindow]:
    """Segment `prose_narrative` into 3-sentence context windows with exact offsets and scope tags."""
    if not prose_narrative:
        return []
    clipped = prose_narrative[:max_chars]
    sents = split_sentences_with_offsets(clipped)
    if not sents:
        return []

    windows: list[EvidenceWindow] = []
    in_outlook_sec = False
    outlook_ttl = 0

    for idx, (c_start, c_end, sent_txt) in enumerate(sents):
        if len(sent_txt) <= 120 and _OUTLOOK_SECTION_HEADER_RE.match(sent_txt.strip()):
            in_outlook_sec = True
            outlook_ttl = 8
            windows.append(
                EvidenceWindow(
                    window_id=f"{accession_number}_w{idx:03d}",
                    center_sent_idx=idx,
                    char_start=c_start,
                    char_end=c_end,
                    window_char_start=c_start,
                    window_char_end=c_end,
                    center_sentence=sent_txt,
                    context_window_text=sent_txt,
                    neutered_window_text="",
                    period_scope="forward_outlook",
                    metric_scope="non_sales",
                    is_eligible_sales_window=False,
                    exclusion_reason="outlook_section_header",
                )
            )
            continue

        if outlook_ttl > 0:
            outlook_ttl -= 1
            if outlook_ttl == 0:
                in_outlook_sec = False

        lo_i = max(0, idx - 1)
        hi_i = min(len(sents) - 1, idx + 1)
        w_start = sents[lo_i][0]
        w_end = sents[hi_i][1]
        ctx_parts = [sents[j][2] for j in range(lo_i, hi_i + 1)]
        ctx_txt = " ".join(ctx_parts)

        p_scope, m_scope, is_elig, excl_reason = classify_sentence_scope(
            sent_txt, in_outlook_section=in_outlook_sec
        )

        neutered_w = (
            neuter_release_text(
                ctx_txt,
                entity_name=entity_name,
                ticker=ticker,
                header_sample=clipped[:1800],
                peer_gazetteer=peer_gazetteer,
                mask_numbers=mask_numbers,
            )
            if is_elig
            else ""
        )

        windows.append(
            EvidenceWindow(
                window_id=f"{accession_number}_w{idx:03d}",
                center_sent_idx=idx,
                char_start=c_start,
                char_end=c_end,
                window_char_start=w_start,
                window_char_end=w_end,
                center_sentence=sent_txt,
                context_window_text=ctx_txt,
                neutered_window_text=neutered_w,
                period_scope=p_scope,
                metric_scope=m_scope,
                is_eligible_sales_window=is_elig,
                exclusion_reason=excl_reason,
            )
        )

    return windows
