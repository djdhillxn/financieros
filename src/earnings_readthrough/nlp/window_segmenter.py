"""Exact-Offset 3-Sentence Window Segmenter & Period/Metric Scope Filter (Hardened Round 3).

Splits earnings release `prose_narrative` into sentences while preserving exact untouched
character offsets `(char_start, char_end)` (`prose[char_start:char_end] == center_sentence`),
unwraps plain-text / PDF mid-sentence soft line wraps without altering source indices, constructs
3-sentence context windows `(s_{k-1}, s_k, s_{k+1})`, and deterministically excludes:
  1. Legal safe-harbor / PSLRA risk-factor bullets (e.g., TXN hypothetical risk semicolon lists),
  2. Forward outlook & future-quarter/full-year guidance sentences (including third-person firm-named
     guidance `'Abbott projects...'`, `'AMD expects...'`, participial `'Forecasting Q3 revenue...'`,
     and noun-led `'revised guidance assumes...'`, while preserving realized comparisons like
     `'revenue exceeded our guidance'`),
  3. YTD, full-year-only, prior-year flashback, and `'About the Company'` boilerplate sentences,
  4. Non-GAAP accounting methodology definitions & reconciliation footnotes,
  5. Pure adjusted-only revenue lines, margin-`% of Net Sales` profit lines, capital-return/buyback
     /fleet-capex/fuel-derivative items, and bare verb-less section headings.
"""

from __future__ import annotations

from datetime import date
import re

from earnings_readthrough.attribution_schema import EvidenceWindow
from earnings_readthrough.entity_neuterer import UniverseEntityGazetteer, neuter_release_text

_SENT_BOUNDARY_RE = re.compile(
    r"(?<!\bInc)(?<!\bCorp)(?<!\bCo)(?<!\bLtd)(?<!\bvs)(?<!\bapprox)(?<!\bNo)(?<!\bMr)(?<!\bMs)(?<!\bDr)"
    r"(?<!\bSt)(?<!\bFt)(?<!\bU\.S)"
    r"(?<!\bJan)(?<!\bFeb)(?<!\bMar)(?<!\bApr)(?<!\bJun)(?<!\bJul)(?<!\bAug)(?<!\bSep)(?<!\bSept)"
    r"(?<!\bOct)(?<!\bNov)(?<!\bDec)(?<=[a-z0-9%\)\"”’])[\.\!\?]\s+(?=[A-Z•▪◦“\"\(])"
)

_LEGAL_BOILERPLATE_RE = re.compile(
    r"\b(?:forward[- ]looking\s+statements?|safe\s+harbor|private\s+securities\s+litigation|"
    r"caution(?:ary)?\s+concerning\s+forward[- ]looking|"
    r"such\s+factors\s+include\s*,\s*but\s+are\s+not\s+limited\s+to|"
    r"could\s+adversely\s+affect\s+the\s+(?:price\s+of\s+or\s+|level\s+of\s+)?demand|"
    r"differ\s+materially\s+from|risks?\s+and\s+uncertainties|undue\s+reliance|"
    r"obligation\s+to\s+update|adverse\s+resolution\s+of\s+tax\s+audits|"
    r"that\s+differs?\s+from\s+forecasts|form\s+10-[kq]|sec\s+filings?)\b",
    re.IGNORECASE,
)

_FORWARD_OUTLOOK_RE = re.compile(
    r"\b(?:(?:we|company|management|airline)\s+(?:now\s+|also\s+|currently\s+|continue[s]?\s+to\s+)?"
    r"(?:expect[s]?|anticipate[s]?|project[s]?|forecast[s]?|estimate[s]?|guide[s]?)|"
    r"(?-i:[A-Z][A-Za-z0-9&\.\-']+(?:\s+[A-Z][A-Za-z0-9&\.\-']+){0,2})\s+"
    r"(?:(?:now|also|currently|continues\s+to)\s+)?(?:expects|projects|forecasts|anticipates|estimates)\b|"
    r"(?:is|are)\s+(?:currently\s+)?(?:expected|projected|forecast|anticipated)\s+to\b|"
    r"as\s+we\s+(?:move|enter|look|head)\s+into|"
    r"looking\s+(?:ahead|forward)|for\s+the\s+upcoming|"
    r"(?:rais(?:ed|es|ing)|lower(?:ed|s|ing)|narrow(?:ed|s|ing)|updat(?:ed|es|ing)|revis(?:ed|es|ing)|"
    r"reaffirm(?:ed|s|ing)|maintain(?:ed|s|ing)|initiat(?:ed|es|ing))\s+(?:its\s+|our\s+|the\s+)?"
    r"[^\n]{0,50}?\b(?:guidance|outlook)\b|"
    r"(?:revised|updated|full[- ]?year|annual)\s+(?:20\d{2}\s+)?(?:[^\n]{0,25}\s+)?guidance\b|"
    r"\bour\s+20\d{2}\s+(?:net\s+)?(?:sales|revenue)\s+guidance\b|"
    r"(?:guidance|outlook)\s+(?:range\s+)?(?:now\s+)?(?:for|is|remains|assumes|includes|reflects|contemplates)\b|"
    r"\bat\s+the\s+mid[- ]?point\s+of\s+(?:our\s+|the\s+)?(?:revenue\s+|sales\s+|guidance\s+)?range\b|"
    r"expects?\s+[^\n]{0,50}?\bto\s+inflect|"
    r"well\s+positioned\s+to\s+deliver\s+[^\n]{0,55}\bin\s+the\s+(?:first|second)\s+half|"
    r"will\s+(?:enable\s+us\s+to\s+respond|deliver\s+better\s+long[- ]term)|"
    r"shipments\s+starting\s+in\s+the\s+(?:first|second|third|fourth)\s+quarter|"
    r"production\s+[^\n]{0,40}\bin\s+the\s+(?:first|second)\s+half\s+of\s+20\d{2}|"
    r"in\s+the\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+quarter\s+and\s+beyond|"
    r"expected\s+to\s+(?:improve|grow|decline|increase|decrease|support)\s+through\s+the\s+second\s+half|"
    r"(?:flat|up|down)\s+to\s+(?:up|down|flat)\s+\d+(?:\.\d+)?\s*(?:%|percent))\b",
    re.IGNORECASE,
)

_FORWARD_IMPERATIVE_START_RE = re.compile(
    r"^(?:[•▪◦‣\-\*]\s*)?[“\"']?(?:expect(?:ing)?|forecast(?:ing)?|project(?:ing)?|guiding)\b",
    re.IGNORECASE,
)

_OUTLOOK_SECTION_HEADER_RE = re.compile(
    r"^(?:[•▪◦]\s*)?(?:business\s+outlook|financial\s+outlook|financial\s+guidance|outlook|guidance|"
    r"(?:first|second|third|fourth|next|[1-4]q|q[1-4]|full[- ]?year|fy\s*20?\d{2}|20\d{2})[^\n]{0,40}"
    r"(?:outlook|guidance|forecast))\s*:?$",
    re.IGNORECASE,
)

_ADJUSTED_SECTION_HEADER_RE = re.compile(
    r"^(?:[•▪◦]\s*)?(?:[^\n]{0,35}\b)?(?:adjusted\s+financial\s+results|non[- ]?gaap\s+financial\s+results)\s*:?$",
    re.IGNORECASE,
)

_SECTION_RESET_HEADER_RE = re.compile(
    r"^(?:[•▪◦]\s*)?(?:revenue\s+(?:environment|results)|consolidated\s+(?:results|sales)|"
    r"segment\s+(?:results|summary|performance)|gaap\s+financial\s+results|"
    r"(?:first|second|third|fourth)\s+quarter\s+(?:highlights|results|net\s+sales))\b",
    re.IGNORECASE,
)

_YTD_OR_FY_ONLY_RE = re.compile(
    r"(?:\b|\d)(?:six\s+months\s+ended|nine\s+months\s+ended|twelve\s+months\s+ended|"
    r"first\s+(?:six|nine)\s+months|first\s+half\s+of\s+20\d{2}|year[- ]to[- ]date|"
    r"(?:for|in|during)\s+(?:the\s+)?full[- ]?year\s+20\d{2}|"
    r"full[- ]?year\s+20\d{2}\s+(?:[a-z\-]+\s+){0,3}(?:revenue|sales|net\s+sales|results)|"
    r"during\s+20\d{2}\s*,\s*the\s+company)\b",
    re.IGNORECASE,
)

_ABOUT_SECTION_HEADER_RE = re.compile(
    r"^(?:[•▪◦]\s*)?About\s+[A-Za-z0-9&,\.\-'’ ]{2,60}:?$",
    re.IGNORECASE,
)

_ABOUT_COMPANY_BOILERPLATE_RE = re.compile(
    r"\b(?:with\s+20\d{2}\s+(?:annual\s+)?(?:sales|revenues?)\b[^\n]{0,100}\bis\s+(?:a|the|one\s+of)|"
    r"Fortune\s+500|Nasdaq-100\s+Index|S&P\s+500(?:\s*|®\s+)index|"
    r"accelerating\s+change\s+in\s+megatrends\s+such\s+as)\b",
    re.IGNORECASE,
)

_NON_GAAP_METHODOLOGY_FOOTNOTE_RE = re.compile(
    r"\b(?:for\s+purposes\s+of\s+calculating\s+(?:organic|constant[- ]currency|operational|adjusted)|"
    r"to\s+measure\s+percentage\s+(?:organic\s+)?sales\s+growth|"
    r"percentage\s+(?:organic\s+)?sales\s+growth\s+(?:in\s+constant\s+currency\s+)?is\s+calculated\s+by|"
    r"(?:organic|operational)\s+(?:net\s+)?sales\s+(?:growth|guidance)\s+excludes\s+the\s+impact\s+of|"
    r"(?:adjusted|non(?:-\s*|\s+)?gaap)\s+(?:operating\s+)?(?:revenue[s]?|net\s+sales|sales)\s+exclude[s]?\b|"
    r"use\s+of\s+non(?:-\s*|\s+)?gaap\s+(?:revenue|net\s+sales|financial)|"
    r"non(?:-\s*|\s+)?gaap\s+revenue\s+is\s+an\s+important\s+component|"
    r"presents\s+this\s+non(?:-\s*|\s+)?gaap\s+financial\s+measure|"
    r"unable\s+to\s+present\s+a\s+quantitative\s+reconciliation|"
    r"has\s+not\s+provided\s+the\s+related\s+gaap\s+financial\s+measure|"
    r"unable\s+to\s+predict\s+with\s+reasonable\s+certainty\s+future|"
    r"refer\s+to\s+page\s+\d+\s+for\s+a\s+reconciliation|"
    r"as\s+described\s+in\s+the\s+reconciliations\s+in\s+note|"
    r"supplement\s+the\s+reporting\s+of\s+our\s+financial\s+information|"
    r"adjusted\s+financial\s+measures\s+should\s+not\s+be\s+considered\s+in\s+isolation|"
    r"measuring\s+sales\s+growth\s+rates\s+on\s+an\s+organic\s+basis[^\n]{0,80}excludes|"
    r"measuring\s+sales\s+growth\s+rates\s+on\s+an\s+organic\s+basis[^\n]{0,80}appropriate\s+way|"
    r"in\s+order\s+to\s+compute\s+results\s+excluding\s+the\s+impact\s+of\s+exchange\s+rates|"
    r"important\s+indicators\s+of\s+our\s+operations\s+because\s+they\s+exclude\s+items)\b|"
    r"^\([a-z0-9]\)\s*operating\s+revenue\s+per\s+available\s+seat\s+mile|"
    r"^\*[A-Za-z\s]+represent[s]?\s+the\s+number\s+of\b|"
    r"(?:summarized\s+below|compared\s+to\s+the\s+prior\s+year\s+period|by\s+business\s+and\s+region)\s*:$",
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
    r"conference\s+call\s+and\s+webcast|dial[- ]in\s+number|live\s+webcast|"
    r"fuel\s+hedged\s+percentages|derivative\s+contracts\s+that\s+are\s+ultimately\s+exercised|"
    r"exercised\s+[^\n]{0,30}options\s+for\s+delivery|designate\s+firm\s+orders\s+or\s+options)\b",
    re.IGNORECASE,
)

_SALES_REVENUE_SUBJECT_RE = re.compile(
    r"\b(?:revenue[s]?|net\s+sales|total\s+sales|\bsales\b|top[- ]line|bookings|billings|"
    r"orders|shipments|backlog|unit\s+revenue[s]?|trasm|prasm|rasm|comparable\s+sales|"
    r"same[- ]store\s+sales|procedure\s+volume[s]?|\bvolumes?\b|end[- ]?markets?|"
    r"end[- ]market\s+demand|end[- ]user\s+demand|customer\s+demand|market\s+demand|"
    r"travel\s+demand|industry\s+demand|demand\s+(?:in|across|from|for)\b|"
    r"market\s+share|share\s+gain[s]?|share\s+loss(?:es)?|dealer\s+inventor(?:y|ies)|"
    r"dealers?\s+reduced\s+(?:their\s+)?inventor(?:y|ies)|channel\s+inventor(?:y|ies))\b",
    re.IGNORECASE,
)

_PURE_EXPENSE_COST_EPS_RE = re.compile(
    r"\b(?:adjusted\s+fuel\s+price|fuel\s+expense|effective\s+tax\s+rate|income\s+tax\s+expense|"
    r"interest\s+expense|operating\s+expense[s]?|cost\s+initiative|minimizing\s+hiring|"
    r"diluted\s+earnings\s+per\s+share|net\s+income\s+per\s+diluted|free\s+cash\s+flow|"
    r"capital\s+expenditures|capital\s+spending|cash\s+and\s+cash\s+equivalents|total\s+debt)\b",
    re.IGNORECASE,
)

_MARGIN_PCT_OF_SALES_RE = re.compile(
    r"\b(?:net\s+income|adjusted\s+ebitda|ebitda|operating\s+income|operating\s+margin|"
    r"adjusted\s+operating\s+margin|gross\s+margin|gross\s+profit)\b[^\n]{0,60}?"
    r"\b(?:\d+(?:\.\d+)?\s*(?:%|percent)\s+of\s+(?:net\s+)?(?:sales|revenues?)|of\s+(?:net\s+)?(?:sales|revenues?))\b",
    re.IGNORECASE,
)

_PURE_ADJUSTED_ONLY_REVENUE_RE = re.compile(
    r"\b(?:adjusted\s+(?:operating\s+)?(?:revenue[s]?|net\s+sales|total\s+unit\s+revenue)|"
    r"non[- ]?gaap\s+(?:operating\s+)?(?:revenue[s]?|net\s+sales))\b",
    re.IGNORECASE,
)

_SEGMENT_SCOPE_RE = re.compile(
    r"\b(?:segment|segments|division|business\s+unit|product\s+line|end[- ]?markets?|"
    r"on[- ]highway|off[- ]highway|class\s+[45678](?:/[5678])?\s+truck|medium[- ]duty|"
    r"construction\s+industries|resource\s+industries|energy\s+&\s+transportation|"
    r"aerial\s+work\s+platforms|materials\s+processing|financial\s+products|"
    r"orthopaedics|neurotechnology|spine|medsurg|diagnostics|rapid\s+diagnostics|"
    r"core\s+laboratory|pediatric\s+nutrition|adult\s+nutrition|nutrition|established\s+pharmaceuticals|"
    r"medical\s+devices|electrophysiology|diabetes\s+care|structural\s+heart|"
    r"automotive\s+market|industrial\s+market|data\s+center\s+segment|client\s+segment|"
    r"gaming\s+segment|embedded\s+segment|commercial\s+aviation)\b",
    re.IGNORECASE,
)

_ADJUSTED_OR_ORGANIC_BASIS_RE = re.compile(
    r"\b(?:organic|constant[- ]currenc(?:y|ies)|operational\s+(?:\d+\s+)?basis|"
    r"adjusted\s+(?:operating\s+)?(?:revenue|net\s+sales)|"
    r"excluding\s+(?:third[- ]party\s+)?refinery)\b",
    re.IGNORECASE,
)

_CHANGE_OR_DRIVER_EVIDENCE_RE = re.compile(
    r"[\$%]|\b\d+(?:\.\d+)?\s*percent\b|"
    r"\b(?:grew|increased|decreased|declined|rose|fell|dropped|improved|weakened|softened|"
    r"driven|due\s+to|led\s+by|reflect(?:s|ed|ing)|offset|gain(?:s|ed)?|loss(?:es)?|lost|switched|displaced)\b",
    re.IGNORECASE,
)

_BULLET_START_RE = re.compile(r"^(?:[•▪◦‣\-\*\u2022]|\([a-z0-9]{1,2}\)|\d{1,2}[\.\)])\s*")

_CONTINUATION_TAIL_WORDS = frozenset(
    {
        "the", "a", "an", "in", "of", "to", "for", "and", "or", "by", "with", "from", "at", "on",
        "as", "into", "across", "between", "through", "during", "including", "excluding", "driven",
        "led", "offset", "was", "were", "is", "are", "that", "which", "north", "south", "east",
        "west", "latin", "central", "outside", "third-party", "non-gaap", "year-over",
        "net", "operating", "total", "president", "officer", "chairman", "delivering", "higher", "lower",
    }
)


def _should_merge_soft_wrapped_lines(prev_txt: str, cur_txt: str, cur_had_blank_before: bool) -> bool:
    """Detect mid-sentence soft line wraps while preserving exact character slice boundaries."""
    if cur_had_blank_before or not prev_txt or not cur_txt:
        return False
    # Standalone bullet glyph ('•') on its own line belongs to the immediately following bullet text
    if prev_txt in {"•", "▪", "◦", "‣", "-", "*"}:
        return True
    if _BULLET_START_RE.match(cur_txt) and len(cur_txt.split()) >= 2:
        return False
    if prev_txt.endswith((".", "!", "?", ":", ";", '."', ".”", ".'", ".’", '!"', '?"')):
        return False
    if _OUTLOOK_SECTION_HEADER_RE.match(prev_txt) or _OUTLOOK_SECTION_HEADER_RE.match(cur_txt):
        return False
    if _ADJUSTED_SECTION_HEADER_RE.match(prev_txt) or _ADJUSTED_SECTION_HEADER_RE.match(cur_txt):
        return False

    prev_words = prev_txt.split()
    last_word = re.sub(r"[^a-z\-]", "", prev_words[-1].lower()) if prev_words else ""
    if last_word in _CONTINUATION_TAIL_WORDS:
        return True
    if cur_txt[0].islower() or cur_txt[0] in "$0123456789(%":
        # Merge if prev_txt already looks like a partial sentence (> 6 words or ends mid-clause)
        if len(prev_words) >= 6 or prev_txt.endswith((",", "—", "–", "-")):
            return True
    return False


def split_sentences_with_offsets(text: str) -> list[tuple[int, int, str]]:
    """Split text into `(char_start, char_end, verbatim_sentence)` tuples preserving exact indices."""
    if not text:
        return []

    raw_line_spans: list[tuple[int, int, bool]] = []
    line_cursor = 0
    saw_blank = True
    for raw_line in text.splitlines(keepends=True):
        stripped = raw_line.strip()
        if not stripped:
            saw_blank = True
            line_cursor += len(raw_line)
            continue
        lead_ws = len(raw_line) - len(raw_line.lstrip())
        content_len = len(raw_line.rstrip()) - lead_ws
        s_i = line_cursor + lead_ws
        e_i = s_i + content_len
        raw_line_spans.append((s_i, e_i, saw_blank))
        saw_blank = False
        line_cursor += len(raw_line)

    if not raw_line_spans:
        return []

    merged_blocks: list[tuple[int, int]] = []
    cur_s, cur_e, _ = raw_line_spans[0]
    for next_s, next_e, had_blank in raw_line_spans[1:]:
        if _should_merge_soft_wrapped_lines(text[cur_s:cur_e], text[next_s:next_e], had_blank):
            cur_e = next_e
        else:
            merged_blocks.append((cur_s, cur_e))
            cur_s, cur_e = next_s, next_e
    merged_blocks.append((cur_s, cur_e))

    out: list[tuple[int, int, str]] = []
    for blk_start, blk_end in merged_blocks:
        blk_content = text[blk_start:blk_end]
        last_idx = 0
        for m in _SENT_BOUNDARY_RE.finditer(blk_content):
            punct_end = m.start() + 1
            seg = blk_content[last_idx:punct_end].strip()
            if seg:
                rel_off = blk_content.find(seg, last_idx)
                s_abs = blk_start + rel_off
                e_abs = s_abs + len(seg)
                out.append((s_abs, e_abs, text[s_abs:e_abs]))
            last_idx = m.end()

        tail = blk_content[last_idx:].strip()
        if tail:
            rel_off = blk_content.find(tail, last_idx)
            s_abs = blk_start + rel_off
            e_abs = s_abs + len(tail)
            out.append((s_abs, e_abs, text[s_abs:e_abs]))

    return out


def _is_future_quarter_only_for_period(sentence: str, period_end: date) -> bool:
    """Detect sentences anchored solely to a future quarter/year relative to `period_end`."""
    years = [int(y) for y in re.findall(r"\b(20[12]\d)\b", sentence)]
    if years and min(years) > period_end.year:
        return True
    q_num = (period_end.month - 1) // 3 + 1
    if q_num == 2:
        if re.search(
            r"\b(?:September\s+quarter|December\s+quarter|(?:third|fourth)[- ]quarter(?:\s+of)?\s+"
            rf"{period_end.year})\b",
            sentence,
            re.IGNORECASE,
        ) and not re.search(r"\b(?:June\s+quarter|second[- ]quarter|2q|q2)\b", sentence, re.IGNORECASE):
            return True
    return False


def _is_historical_prior_year_flashback(sentence: str, period_end: date) -> bool:
    """Detect standalone flashbacks to a prior year (e.g. 'During Q1 2023...' inside a 2024 release)."""
    years = [int(y) for y in re.findall(r"\b(20[12]\d)\b", sentence)]
    if not years:
        return False
    if max(years) < period_end.year and not re.search(
        r"\b(?:compared|versus|vs\.?|prior[- ]year|year[- ]ago|same\s+(?:period|quarter)|"
        r"(?:from|over|than)\s+(?:the\s+)?(?:same\s+|prior\s+|first\s+|second\s+|third\s+|fourth\s+|[1-4]q\s*|q[1-4]\s*)?"
        r"(?:(?:period|quarter)\s+(?:in|of|ended)\s+)?20[12]\d)\b",
        sentence,
        re.IGNORECASE,
    ):
        return True
    return False


def classify_sentence_scope(
    sentence: str,
    in_outlook_section: bool = False,
    *,
    in_adjusted_only_section: bool = False,
    period_end: date | None = None,
) -> tuple[str, str, bool, str | None]:
    """Return `(period_scope, metric_scope, is_eligible_sales_window, exclusion_reason)`."""
    s = " ".join(sentence.strip().split())
    if len(s) < 25:
        return "current_quarter", "non_sales", False, "too_short"

    # 1. Legal safe-harbor / risk-factor bullet list check (incl. semicolon-ended risk enumerations)
    if _LEGAL_BOILERPLATE_RE.search(s) or (s.startswith(("•", "▪", "-")) and s.endswith(";") and "forecast" in s.lower()):
        return "legal_boilerplate", "non_sales", False, "legal_safe_harbor_or_risk_bullet"

    # 2. Non-GAAP accounting methodology definitions & reconciliation footnotes
    if _NON_GAAP_METHODOLOGY_FOOTNOTE_RE.search(s):
        return "current_quarter", "non_sales", False, "non_gaap_methodology_or_reconciliation_footnote"

    # 3. "About the Company" annual revenue boilerplate
    if _ABOUT_COMPANY_BOILERPLATE_RE.search(s):
        return "ytd_or_full_year", "non_sales", False, "about_company_annual_boilerplate"

    # 4. Capital return / share buyback / call dial-in / fleet-option / fuel-derivative check
    if _CAPITAL_RETURN_OR_NON_OPERATING_RE.search(s) and not re.search(
        r"\b(?:revenue[s]?|net\s+sales)\s+(?:grew|increased|decreased|declined|rose|was)\b",
        s,
        re.IGNORECASE,
    ):
        return "current_quarter", "non_sales", False, "capital_return_buyback_or_call_notice"

    # 5. Forward outlook / guidance check
    if in_outlook_section or _FORWARD_IMPERATIVE_START_RE.match(s) or _FORWARD_OUTLOOK_RE.search(s):
        return "forward_outlook", "consolidated_sales", False, "forward_outlook_or_guidance"
    if period_end is not None and _is_future_quarter_only_for_period(s, period_end):
        return "forward_outlook", "consolidated_sales", False, "forward_outlook_or_guidance"

    # 6. YTD / Full-Year-only & historical prior-year flashback checks
    if _YTD_OR_FY_ONLY_RE.search(s) and not _CURRENT_QUARTER_ANCHOR_RE.search(s):
        return "ytd_or_full_year", "consolidated_sales", False, "ytd_or_full_year_without_current_quarter"
    if period_end is not None and _is_historical_prior_year_flashback(s, period_end):
        return "ytd_or_full_year", "consolidated_sales", False, "historical_prior_year_flashback"

    # 7. Reject margin / profit lines where 'sales' appears solely inside '% of Net Sales'
    if _MARGIN_PCT_OF_SALES_RE.search(s):
        stripped_pct_of_sales = re.sub(
            r"\b(?:\d+(?:\.\d+)?\s*(?:%|percent)\s+of\s+(?:net\s+)?(?:sales|revenues?)|of\s+(?:net\s+)?(?:sales|revenues?))\b",
            "",
            s,
            flags=re.IGNORECASE,
        )
        if not re.search(r"\b(?:revenue[s]?|net\s+sales|\bsales\b|demand|market\s+share)\b", stripped_pct_of_sales, re.IGNORECASE):
            return "current_quarter", "non_sales", False, "margin_or_profit_pct_of_sales"

    # 8. Must link to a top-line sales/revenue/demand/volume/share subject (not pure expense/fuel/tax/EPS)
    has_sales_subj = bool(_SALES_REVENUE_SUBJECT_RE.search(s))
    has_pure_exp = bool(_PURE_EXPENSE_COST_EPS_RE.search(s))
    if not has_sales_subj:
        return "current_quarter", "non_sales", False, "no_sales_or_demand_subject"
    if has_pure_exp and not re.search(
        r"\b(?:revenue[s]?|net\s+sales|unit\s+revenue[s]?|end[- ]market\s+demand|market\s+share)\b",
        s,
        re.IGNORECASE,
    ):
        return "current_quarter", "non_sales", False, "expense_cost_or_eps_dominated"

    # 9. Exclude bare verb-less/figure-less section titles ('Consolidated Sales and Revenues', 'Business Unit Revenue and Trends Q2 2024 vs. Q2 2023')
    words = s.split()
    if len(words) <= 13 and not _CHANGE_OR_DRIVER_EVIDENCE_RE.search(s) and not s.endswith("."):
        return "current_quarter", "non_sales", False, "section_or_table_heading"

    # 10. Exclude pure adjusted-only / non-GAAP-only revenue lines while retaining dual-basis or operational driver sentences (Proposal Page 6)
    has_reported_or_dual = bool(re.search(r"\breported\s+basis\b|\bgaap\b", s, re.IGNORECASE))
    if (in_adjusted_only_section or _PURE_ADJUSTED_ONLY_REVENUE_RE.search(s)) and not has_reported_or_dual:
        return "current_quarter", "adjusted_or_organic_sales", False, "adjusted_only_explanation"

    if _ADJUSTED_OR_ORGANIC_BASIS_RE.search(s) and not has_reported_or_dual:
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
    historical_names: tuple[str, ...] = (),
    peer_gazetteer: UniverseEntityGazetteer | None = None,
    mask_numbers: bool = True,
    period_end: date | None = None,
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
    in_adj_sec = False
    adj_ttl = 0
    in_about_sec = False
    about_ttl = 0

    for idx, (c_start, c_end, sent_txt) in enumerate(sents):
        norm_hdr = " ".join(sent_txt.strip().split())
        if len(norm_hdr) <= 120:
            if _ABOUT_SECTION_HEADER_RE.match(norm_hdr):
                in_about_sec = True
                about_ttl = 6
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
                        period_scope="ytd_or_full_year",
                        metric_scope="non_sales",
                        is_eligible_sales_window=False,
                        exclusion_reason="about_company_section_header",
                    )
                )
                continue
            if _OUTLOOK_SECTION_HEADER_RE.match(norm_hdr):
                in_outlook_sec = True
                outlook_ttl = 8
                in_adj_sec = False
                adj_ttl = 0
                in_about_sec = False
                about_ttl = 0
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
            if _ADJUSTED_SECTION_HEADER_RE.match(norm_hdr):
                in_adj_sec = True
                adj_ttl = 10
                in_about_sec = False
                about_ttl = 0
            elif _SECTION_RESET_HEADER_RE.match(norm_hdr):
                in_outlook_sec = False
                outlook_ttl = 0
                in_adj_sec = False
                adj_ttl = 0
                in_about_sec = False
                about_ttl = 0

        if outlook_ttl > 0:
            outlook_ttl -= 1
            if outlook_ttl == 0:
                in_outlook_sec = False
        if adj_ttl > 0:
            adj_ttl -= 1
            if adj_ttl == 0:
                in_adj_sec = False
        if about_ttl > 0:
            about_ttl -= 1
            if about_ttl == 0:
                in_about_sec = False

        lo_i = max(0, idx - 1)
        hi_i = min(len(sents) - 1, idx + 1)
        w_start = sents[lo_i][0]
        w_end = sents[hi_i][1]
        ctx_parts = [sents[j][2] for j in range(lo_i, hi_i + 1)]
        ctx_txt = " ".join(" ".join(p.split()) for p in ctx_parts)

        if in_about_sec:
            p_scope, m_scope, is_elig, excl_reason = (
                "ytd_or_full_year",
                "non_sales",
                False,
                "about_company_section_boilerplate",
            )
        else:
            p_scope, m_scope, is_elig, excl_reason = classify_sentence_scope(
                sent_txt,
                in_outlook_section=in_outlook_sec,
                in_adjusted_only_section=in_adj_sec,
                period_end=period_end,
            )

        neutered_w = (
            neuter_release_text(
                ctx_txt,
                entity_name=entity_name,
                ticker=ticker,
                entity_aliases=historical_names,
                header_sample=clipped[:2000],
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
