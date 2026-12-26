"""Why did sales move? The reasons a press release states, found with word rules.

Three causes: demand (`D`), competition (`C`) and firm-specific (`F`). Everything else is `Other`.
  - Only sentences about this quarter's sales count. Outlook, legal text, other periods, non-GAAP notes,
    buybacks, profit lines and bare headings are skipped.
  - Each hit is a sentence with its two neighbours and its exact character positions in the release.
  - A cause has its own direction, read clause by clause, apart from headline growth. A cause that points
    against the headline (rising demand, falling sales) is kept separately as an offsetting one.
  - "Higher orders" alone is not demand, and "strong growth" or a mission statement is not competition.

The all-peers study uses seven finer causes (`DEACS_CHANNELS`), with their own word rules.

Tone is the share of positive minus negative words (Loughran and McDonald, 2011), where a negation within
three words cancels a hit and non-GAAP appendices are left out.
"""

from dataclasses import asdict, dataclass
from datetime import date
import json
import math
import re

from earnings_readthrough.masking import build_universe_gazetteer, neuter_release_text


# ------------------------------------------------------------------------------------------------------------
# Three causes: demand, competition, firm-specific
# ------------------------------------------------------------------------------------------------------------

CORE_V2_LABELS = ("D_shared_demand", "C_competition", "F_firm_specific")


@dataclass(frozen=True)
class EvidenceWindow:
    window_id: str
    center_sent_idx: int
    char_start: int
    char_end: int
    window_char_start: int
    window_char_end: int
    center_sentence: str
    context_window_text: str
    neutered_window_text: str
    period_scope: str  # "current_quarter" | "ytd_or_full_year" | "forward_outlook" | "legal_boilerplate"
    metric_scope: str  # "consolidated_sales" | "segment_sales" | "adjusted_or_organic_sales" | "non_sales"
    is_eligible_sales_window: bool
    exclusion_reason: str | None = None


@dataclass(frozen=True)
class WindowAttributionScore:
    window_id: str
    char_start: int
    char_end: int
    verbatim_span: str
    metric_scope: str
    D_prob: float
    C_prob: float
    F_prob: float
    D_dir: int  # -1, 0, +1
    C_dir: int
    F_dir: int
    has_channel_inventory: bool = False
    has_fx_or_inorganic: bool = False
    has_supply_constraint: bool = False
    has_intra_sentence_D_offset: bool = False
    has_intra_sentence_C_offset: bool = False
    has_intra_sentence_F_offset: bool = False


@dataclass(frozen=True)
class ReleaseAttributionV2:
    cik: str
    accession_number: str
    # Concordant passing scores in [0, 1] used for `A` and `G` (`s * D`, `s * C`)
    D_score: float
    C_score: float
    F_score: float
    # Raw max passing scores regardless of headline concordance
    D_raw_max: float
    C_raw_max: float
    F_raw_max: float
    # Winning window driver directions (-1, 0, +1)
    D_dir: int
    C_dir: int
    F_dir: int
    # Offsetting & scope metadata
    has_offsetting_driver: int
    offsetting_D_score: float
    offsetting_F_score: float
    has_mixed_segment_scope: int
    has_adjusted_basis_attribution: int
    has_any_driver_evidence: int
    no_driver_evidence_distinct_from_error: int
    document_missing_or_corrupt: int
    total_narrative_sentences: int
    eligible_sales_windows_count: int
    # Diagnostic `Other` sub-flags
    has_channel_inventory: int = 0
    has_fx_or_inorganic: int = 0
    has_supply_constraint: int = 0
    # Verbatim evidence spans & exact character offsets into untouched `prose_narrative`
    D_span_text: str = ""
    D_char_range: tuple = (0, 0)
    C_span_text: str = ""
    C_char_range: tuple = (0, 0)
    F_span_text: str = ""
    F_char_range: tuple = (0, 0)
    offsetting_C_score: float = 0.0
    offsetting_span_text: str = ""
    offsetting_char_range: tuple = (0, 0)

    def to_flat_dict(self, prefix=""):
        raw = asdict(self)
        out = {}
        for k, v in raw.items():
            key = f"{prefix}{k}" if prefix else k
            if isinstance(v, tuple):
                out[f"{key}_start"] = int(v[0])
                out[f"{key}_end"] = int(v[1])
            else:
                out[key] = v
        return out


def aggregate_windows_to_release_v2(
    *,
    cik,
    accession_number,
    all_windows,
    scored_windows,
    thresholds=(0.50, 0.50, 0.50),
    headline_yoy_growth_pp=None,
    document_missing=False,
):
    """Aggregate window-level `D, C, F` probabilities to release level via max passing score,
    separating headline-concordant explanations from offsetting explanations!
    """
    if document_missing:
        return ReleaseAttributionV2(
            cik=cik,
            accession_number=accession_number,
            D_score=0.0,
            C_score=0.0,
            F_score=0.0,
            D_raw_max=0.0,
            C_raw_max=0.0,
            F_raw_max=0.0,
            D_dir=0,
            C_dir=0,
            F_dir=0,
            has_offsetting_driver=0,
            offsetting_D_score=0.0,
            offsetting_F_score=0.0,
            has_mixed_segment_scope=0,
            has_adjusted_basis_attribution=0,
            has_any_driver_evidence=0,
            no_driver_evidence_distinct_from_error=0,
            document_missing_or_corrupt=1,
            total_narrative_sentences=0,
            eligible_sales_windows_count=0,
        )

    tau_d, tau_c, tau_f = thresholds
    headline_sign = 0
    if headline_yoy_growth_pp is not None and abs(headline_yoy_growth_pp) >= 0.05:
        headline_sign = 1 if headline_yoy_growth_pp > 0 else -1

    d_conc, c_conc, f_conc = 0.0, 0.0, 0.0
    d_raw, c_raw, f_raw = 0.0, 0.0, 0.0
    d_dir, c_dir, f_dir = 0, 0, 0
    off_d, off_c, off_f = 0.0, 0.0, 0.0
    has_offset = 0
    d_span, c_span, f_span = "", "", ""
    d_rng, c_rng, f_rng = (0, 0), (0, 0), (0, 0)
    d_fallback_best, c_fallback_best, f_fallback_best = 0.0, 0.0, 0.0
    off_span = ""
    off_rng = (0, 0)
    best_off_prob = 0.0

    seg_dirs = set()
    has_adj_attr = 0
    has_inv, has_fx, has_sup = 0, 0, 0

    def _record_offset_span(prob, span, rng):
        nonlocal best_off_prob, off_span, off_rng
        if prob > best_off_prob:
            best_off_prob = prob
            off_span = span
            off_rng = rng

    for sw in scored_windows:
        if sw.has_channel_inventory:
            has_inv = 1
        if sw.has_fx_or_inorganic:
            has_fx = 1
        if sw.has_supply_constraint:
            has_sup = 1

        # 1. Shared Demand (D)
        if sw.D_prob >= tau_d:
            if sw.metric_scope == "adjusted_or_organic_sales":
                has_adj_attr = 1
            if sw.metric_scope == "segment_sales":
                if sw.D_dir != 0:
                    seg_dirs.add(sw.D_dir)
                if sw.has_intra_sentence_D_offset:
                    seg_dirs.update({-1, 1})
            if sw.D_prob > d_raw:
                d_raw = sw.D_prob
            is_opposing = headline_sign != 0 and sw.D_dir != 0 and sw.D_dir * headline_sign < 0
            if sw.has_intra_sentence_D_offset:
                has_offset = 1
                off_d = max(off_d, sw.D_prob)
                _record_offset_span(sw.D_prob, sw.verbatim_span, (sw.char_start, sw.char_end))
            if is_opposing:
                has_offset = 1
                off_d = max(off_d, sw.D_prob)
                _record_offset_span(sw.D_prob, sw.verbatim_span, (sw.char_start, sw.char_end))
                if d_conc == 0.0 and sw.D_prob > d_fallback_best:
                    d_fallback_best = sw.D_prob
                    d_span = sw.verbatim_span
                    d_rng = (sw.char_start, sw.char_end)
                    d_dir = sw.D_dir
            else:
                if sw.D_prob > d_conc:
                    d_conc = sw.D_prob
                    d_dir = sw.D_dir
                    d_span = sw.verbatim_span
                    d_rng = (sw.char_start, sw.char_end)

        # 2. Competition (C)
        if sw.C_prob >= tau_c:
            if sw.metric_scope == "adjusted_or_organic_sales":
                has_adj_attr = 1
            if sw.metric_scope == "segment_sales":
                if sw.C_dir != 0:
                    seg_dirs.add(sw.C_dir)
                if sw.has_intra_sentence_C_offset:
                    seg_dirs.update({-1, 1})
            if sw.C_prob > c_raw:
                c_raw = sw.C_prob
            is_opposing = headline_sign != 0 and sw.C_dir != 0 and sw.C_dir * headline_sign < 0
            if sw.has_intra_sentence_C_offset:
                has_offset = 1
                off_c = max(off_c, sw.C_prob)
                _record_offset_span(sw.C_prob, sw.verbatim_span, (sw.char_start, sw.char_end))
            if is_opposing:
                has_offset = 1
                off_c = max(off_c, sw.C_prob)
                _record_offset_span(sw.C_prob, sw.verbatim_span, (sw.char_start, sw.char_end))
                if c_conc == 0.0 and sw.C_prob > c_fallback_best:
                    c_fallback_best = sw.C_prob
                    c_span = sw.verbatim_span
                    c_rng = (sw.char_start, sw.char_end)
                    c_dir = sw.C_dir
            else:
                if sw.C_prob > c_conc:
                    c_conc = sw.C_prob
                    c_dir = sw.C_dir
                    c_span = sw.verbatim_span
                    c_rng = (sw.char_start, sw.char_end)

        # 3. Firm-Specific (F)
        if sw.F_prob >= tau_f:
            if sw.metric_scope == "adjusted_or_organic_sales":
                has_adj_attr = 1
            if sw.F_prob > f_raw:
                f_raw = sw.F_prob
            is_opposing = headline_sign != 0 and sw.F_dir != 0 and sw.F_dir * headline_sign < 0
            if sw.has_intra_sentence_F_offset:
                has_offset = 1
                off_f = max(off_f, sw.F_prob)
                _record_offset_span(sw.F_prob, sw.verbatim_span, (sw.char_start, sw.char_end))
            if is_opposing:
                has_offset = 1
                off_f = max(off_f, sw.F_prob)
                _record_offset_span(sw.F_prob, sw.verbatim_span, (sw.char_start, sw.char_end))
                if f_conc == 0.0 and sw.F_prob > f_fallback_best:
                    f_fallback_best = sw.F_prob
                    f_span = sw.verbatim_span
                    f_rng = (sw.char_start, sw.char_end)
                    f_dir = sw.F_dir
            else:
                if sw.F_prob > f_conc:
                    f_conc = sw.F_prob
                    f_dir = sw.F_dir
                    f_span = sw.verbatim_span
                    f_rng = (sw.char_start, sw.char_end)

    has_mixed_seg = int(len(seg_dirs) >= 2 or (d_raw >= tau_d and c_raw >= tau_c))
    any_ev = int(d_raw >= tau_d or c_raw >= tau_c or f_raw >= tau_f)
    elig_cnt = sum(1 for w in all_windows if w.is_eligible_sales_window)
    tot_sents = len(all_windows)
    no_ev_distinct = int(tot_sents > 0 and any_ev == 0)

    return ReleaseAttributionV2(
        cik=cik,
        accession_number=accession_number,
        D_score=round(d_conc, 5),
        C_score=round(c_conc, 5),
        F_score=round(f_conc, 5),
        D_raw_max=round(d_raw, 5),
        C_raw_max=round(c_raw, 5),
        F_raw_max=round(f_raw, 5),
        D_dir=d_dir,
        C_dir=c_dir,
        F_dir=f_dir,
        has_offsetting_driver=has_offset,
        offsetting_D_score=round(off_d, 5),
        offsetting_F_score=round(off_f, 5),
        has_mixed_segment_scope=has_mixed_seg,
        has_adjusted_basis_attribution=has_adj_attr,
        has_any_driver_evidence=any_ev,
        no_driver_evidence_distinct_from_error=no_ev_distinct,
        document_missing_or_corrupt=0,
        total_narrative_sentences=tot_sents,
        eligible_sales_windows_count=elig_cnt,
        has_channel_inventory=has_inv,
        has_fx_or_inorganic=has_fx,
        has_supply_constraint=has_sup,
        D_span_text=d_span,
        D_char_range=d_rng,
        C_span_text=c_span,
        C_char_range=c_rng,
        F_span_text=f_span,
        F_char_range=f_rng,
        offsetting_C_score=round(off_c, 5),
        offsetting_span_text=off_span,
        offsetting_char_range=off_rng,
    )


# ------------------------------------------------------------------------------------------------------------
# Sentences worth reading
# ------------------------------------------------------------------------------------------------------------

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


def _should_merge_soft_wrapped_lines(prev_txt, cur_txt, cur_had_blank_before):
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


def split_sentences_with_offsets(text):
    """Split text into `(char_start, char_end, verbatim_sentence)` tuples preserving exact indices."""
    if not text:
        return []

    raw_line_spans = []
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

    merged_blocks = []
    cur_s, cur_e, _ = raw_line_spans[0]
    for next_s, next_e, had_blank in raw_line_spans[1:]:
        if _should_merge_soft_wrapped_lines(text[cur_s:cur_e], text[next_s:next_e], had_blank):
            cur_e = next_e
        else:
            merged_blocks.append((cur_s, cur_e))
            cur_s, cur_e = next_s, next_e
    merged_blocks.append((cur_s, cur_e))

    out = []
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


def _is_future_quarter_only_for_period(sentence, period_end):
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


def _is_historical_prior_year_flashback(sentence, period_end):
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
    sentence, in_outlook_section=False, *, in_adjusted_only_section=False, period_end=None
):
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
    prose_narrative,
    *,
    accession_number="",
    entity_name="",
    ticker="",
    historical_names=(),
    peer_gazetteer=None,
    mask_numbers=True,
    period_end=None,
    max_chars=24000,
):
    """Segment `prose_narrative` into 3-sentence context windows with exact offsets and scope tags."""
    if not prose_narrative:
        return []
    clipped = prose_narrative[:max_chars]
    sents = split_sentences_with_offsets(clipped)
    if not sents:
        return []

    windows = []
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


# ------------------------------------------------------------------------------------------------------------
# Word rules for the three causes
# ------------------------------------------------------------------------------------------------------------

_WORD_RE = re.compile(r"\b[a-z0-9][a-z0-9\-']*\b")

# Contrast / offsetting clause splitters: splitting before scoring local polarity keeps opposing
# clauses ("Revenue rose on automotive demand, partially offset by a Michigan plant outage") pure!
_CONTRAST_CLAUSE_SPLIT_RE = re.compile(
    r"\b(?:partially\s+offset\s+by|more\s+than\s+offset\s+by|offset\s+in\s+part\s+by|offset\s+by|"
    r"even\s+as|even\s+though|despite|although|whereas|however)\b|"
    r",\s*and\s+(?=(?:end[- ](?:user|market)|customer|market|industry)\s+demand\b)|"
    r"\bwhile\b(?!\s+(?:positive|healthy|favorable|strong|solid|resilient)\s*,)|"
    r",\s*but\b",
    re.IGNORECASE,
)

_OFFSET_MARKER_NEG_RE = re.compile(
    r"^(?:partially\s+offset\s+by|offset\s+in\s+part\s+by|offset\s+by)\b",
    re.IGNORECASE,
)

_ASPIRATIONAL_STRATEGY_RE = re.compile(
    r"\b(?:dedicated|committed|focused|aim(?:ing)?|seek(?:ing)?|striv(?:ing)?|"
    r"positioned|strategy|long[- ]term\s+goal)\s+to\s+"
    r"(?:driv(?:e|ing)|achiev(?:e|ing)|captur(?:e|ing)|gain(?:ing)?|deliver(?:ing)?|expand(?:ing)?)\b",
    re.IGNORECASE,
)

_REALIZED_SALES_VERB_RE = re.compile(
    r"\b(?:grew|increased|decreased|declined|rose|fell|dropped|drove|contributed|reflected|led\s+by|driven\s+by)\b",
    re.IGNORECASE,
)

_NON_EVENT_NEGATION_RE = re.compile(
    r"\bdid\s+not\s+(?:reflect|experience|have|see|incur|suffer)\s+"
    r"(?:any\s+)?(?:noticeable\s+|material\s+|significant\s+|meaningful\s+)?"
    r"[^\.,;]{0,60}?\b(?:disruption[s]?|impact[s]?|outage[s]?|shortage[s]?|headwind[s]?)\b",
    re.IGNORECASE,
)

D_SHARED_DEMAND_RE = re.compile(
    r"\b(?:end[- ]market\s+demand|end[- ]user\s+demand|customer\s+(?:demand|spending|activity)|"
    r"market\s+demand|industry(?:\s+|-wide\s+)demand|broad[- ]based\s+demand|secular\s+demand|"
    r"macroeconomic\s+(?:demand|environment|conditions|headwinds|tailwinds|recovery|slowdown)|"
    r"softening\s+(?:macro(?:economic)?\s+)?environment\s+for\s+[a-z]+\s+equipment|"
    r"construction\s+activit(?:y|ies)|automotive\s+(?:customer\s+demand|production|end[- ]?markets?)|"
    r"industrial\s+(?:end[- ]?markets?|demand|production)|commercial\s+aerospace\s+demand|"
    r"(?:industrial|automotive)\s+and\s+(?:automotive|industrial)\s+(?:end[- ]?markets?\s+)?(?:continued\s+to\s+)?"
    r"(?:decline|declined|grow|grew|weaken|weakened|recover|recovered)|"
    r"all\s+other\s+end[- ]?markets?\s+(?:grew|declined|increased|decreased|improved|weakened)|"
    r"procedure\s+volume[s]?|hospital\s+utilization|travel\s+demand|leisure\s+(?:travel|demand)|"
    r"consumer\s+(?:demand|spending|traffic)|guest\s+traffic|foot\s+traffic|enterprise\s+spending|"
    r"industry[- ]wide\s+(?:domestic\s+)?capacity|"
    r"demand\s+(?:in|across|from)\s+(?:the\s+|our\s+|their\s+)?(?:[a-z0-9\-/&,]+\s+){0,14}"
    r"(?:end[- ]?markets?|global\s+markets?|major\s+markets?|applications?|sector\b)|"
    r"demand\s+(?:environment|trends|from\s+[a-z]+\s+(?:manufacturers|customers)))\b",
    re.IGNORECASE,
)

C_COMPETITION_RE = re.compile(
    r"\b(?:market[- ]share\s+(?:gain[s]?|loss(?:es)?|expansion|growth|erosion|capture|shift[s]?)|"
    r"(?:gained|gaining|took|taking|captured|capturing|won|lost|losing)\s+(?:market\s+)?share|"
    r"share\s+(?:gain[s]?|loss(?:es)?)\s+(?:in|across|against|from)|"
    r"market\s+share\s+(?:in|across|among)\s+(?:[a-z0-9\-]+\s+){1,6}?"
    r"(?:increased|grew|expanded|declined|decreased|fell|improved)|"
    r"customers?\s+(?:switched|switching|migrated|migrating)\s+(?:from|to)|"
    r"displac(?:ed|ing)\s+(?:competing|competitor[s]?|rival[s]?|incumbent[s]?|legacy)|"
    r"competitive\s+(?:displacement|win[s]?|loss(?:es)?|share\s+gain[s]?|pressure[s]?\s+from\s+rivals))\b",
    re.IGNORECASE,
)

F_FIRM_SPECIFIC_RE = re.compile(
    r"\b(?:(?:factory|plant|facility|manufacturing|production)\s+(?:shutdown[s]?|closure[s]?|outage[s]?|fire|disruption[s]?|curtailment)|"
    r"(?:system[s]?|it|service|cyber(?:security)?|crowdstrike[- ]caused)\s+(?:outage[s]?|disruption[s]?|incident[s]?)|"
    r"product\s+recall[s]?|\brecall\s+of\b|labor\s+strike[s]?|work\s+stoppage[s]?|"
    r"fda\s+(?:approval|clearance|warning|clinical\s+hold|hold)|clinical\s+hold|"
    r"integration\s+of\s+(?:acquired|recent)|erp\s+(?:implementation|transition)|"
    r"timing\s+of\s+(?:[a-z\-]+\s+){0,2}(?:product\s+launch(?:es)?|deliveries|shipments|contract\s+awards?)|"
    r"previously\s+delayed\s+by\s+a\s+(?:factory|plant|facility))\b",
    re.IGNORECASE,
)

O_CHANNEL_INVENTORY_RE = re.compile(
    r"\b(?:dealer\s+inventor(?:y|ies)|dealers?\s+(?:reduced|increased|built|lowered)\s+(?:their\s+)?inventor(?:y|ies)|"
    r"channel\s+inventor(?:y|ies)|distributor\s+(?:inventor(?:y|ies)|destocking)|"
    r"customers?\s+(?:continued\s+to\s+)?normalize[d]?\s+(?:their\s+)?inventor(?:y|ies)|"
    r"customer\s+inventory\s+(?:destocking|correction|normalization))\b",
    re.IGNORECASE,
)

O_FX_INORGANIC_RE = re.compile(
    r"\b(?:foreign\s+(?:currency|exchange)\s+(?:translation|impact|headwind|tailwind)|"
    r"currency\s+(?:translation|impacts?)|acquisition\s+of|divestiture[s]?|discontinued\s+operations|"
    r"53rd\s+week|extra\s+fiscal\s+week)\b",
    re.IGNORECASE,
)

O_SUPPLY_CONSTRAINT_RE = re.compile(
    r"\b(?:supply[- ]chain\s+(?:constraint[s]?|bottleneck[s]?|disruption[s]?)|"
    r"component\s+(?:shortage[s]?|availability))\b",
    re.IGNORECASE,
)

_POS_CUES = frozenset(
    {
        "strong", "stronger", "strongest", "robust", "healthy", "resilient", "favorable",
        "tailwind", "tailwinds", "growth", "grew", "growing", "increase", "increased",
        "increasing", "higher", "rose", "rising", "improved", "improving", "improvement",
        "recovery", "rebound", "rebounded", "accelerated", "accelerating", "gain", "gained",
        "gains", "gaining", "took", "taking", "captured", "capturing", "won", "switched",
        "displaced", "displacing", "expanded", "expansion", "constructive", "up", "positive",
    }
)

_NEG_CUES = frozenset(
    {
        "weak", "weaker", "weakness", "soft", "softer", "softness", "slow", "slowed",
        "slowing", "slowdown", "softening", "sluggish", "muted", "challenged", "challenging",
        "unfavorable", "headwind", "headwinds", "decline", "declined", "declining",
        "decrease", "decreased", "decreasing", "lower", "fell", "falling", "dropped",
        "pressure", "pressured", "pressures", "oversupply", "overcapacity", "destocking",
        "loss", "losses", "lost", "losing", "shortage", "shortages", "bottleneck",
        "disruption", "disruptions", "outage", "outages", "recall", "strike", "closure",
        "shutdown", "hold", "delayed", "depressed", "outpacing", "down", "negative", "adverse",
    }
)

_NEGATIONS = frozenset({"no", "not", "without", "neither", "nor", "never", "less", "eased", "abated"})


def _split_into_contrast_clauses(sentence):
    """Split sentence into `(start, end, clause_text, preceded_by_offset_by)` spans."""
    clauses = []
    last_end = 0
    prev_was_offset_by = False
    for m in _CONTRAST_CLAUSE_SPLIT_RE.finditer(sentence):
        if m.start() > last_end:
            clauses.append((last_end, m.start(), sentence[last_end : m.start()], prev_was_offset_by))
        marker_txt = m.group(0).lstrip(", ").strip()
        prev_was_offset_by = bool(_OFFSET_MARKER_NEG_RE.match(marker_txt))
        last_end = m.end()
    if last_end < len(sentence):
        clauses.append((last_end, len(sentence), sentence[last_end:], prev_was_offset_by))
    return clauses if clauses else [(0, len(sentence), sentence, False)]


def _clause_polarity(clause_text, preceded_by_offset_by=False, default_neg=False):
    if _NON_EVENT_NEGATION_RE.search(clause_text):
        return 0
    cleaned_clause = re.sub(
        r"\b(?:lower|higher|better|worse)\s+than\s+(?:our\s+|management['’]?s\s+)?expectations?\b",
        "",
        clause_text,
        flags=re.IGNORECASE,
    )
    pos, neg = 0.0, 0.0
    # Evaluate 6-token negation strictly within comma/semicolon sub-phrases so negation never bleeds across commas
    for sub_phrase in re.split(r"[,;:]", cleaned_clause.lower()):
        tokens = _WORD_RE.findall(sub_phrase)
        for idx, tok in enumerate(tokens):
            negated = any(w in _NEGATIONS for w in tokens[max(0, idx - 6) : idx])
            if tok in _POS_CUES:
                if negated:
                    neg += 1.0
                else:
                    pos += 1.0
            elif tok in _NEG_CUES:
                if negated:
                    pos += 0.25
                else:
                    neg += 1.0

    low = clause_text.lower()
    if "outpacing demand" in low:
        neg += 2.5
    if "switched from competing" in low or "switched to our" in low:
        pos += 2.0
    if "switched to competing" in low or "switched from our" in low:
        neg += 2.0

    if pos == 0.0 and neg == 0.0:
        if preceded_by_offset_by or default_neg:
            return -1
        return 0
    raw_dir = 1 if pos >= neg else -1
    if preceded_by_offset_by and neg > 0:
        return -1
    return raw_dir


def resolve_clause_targeted_polarity(sentence, label):
    """Resolve `(direction, has_intra_sentence_offset)` for `label` (`'D'`, `'C'`, or `'F'`) in `sentence`.

    Shared by both `G_dict` and `MultiLabelDCFWindowHeads` (`S3-03`) so compound sentences like
    Caterpillar Q3 2019 (`'volumes declined as dealers reduced inventories, and end-user demand,
    while positive...'`) always score polarity on the specific clause discussing `label` rather
    than blindly taking `clauses[0]`.
    """
    pat_map = {"D": (D_SHARED_DEMAND_RE, False), "C": (C_COMPETITION_RE, False), "F": (F_FIRM_SPECIFIC_RE, True)}
    pattern, def_neg = pat_map.get(label, (D_SHARED_DEMAND_RE, False))
    clauses = _split_into_contrast_clauses(sentence)

    matched_dirs = []
    for c_start, c_end, c_txt, off_flag in clauses:
        if not pattern.search(c_txt):
            continue
        if _ASPIRATIONAL_STRATEGY_RE.search(c_txt) and not _REALIZED_SALES_VERB_RE.search(c_txt):
            continue
        if _NON_EVENT_NEGATION_RE.search(c_txt):
            continue
        d_c = _clause_polarity(c_txt, preceded_by_offset_by=off_flag, default_neg=def_neg)
        if d_c == 0:
            d_c = _clause_polarity(sentence, preceded_by_offset_by=False, default_neg=def_neg)
        matched_dirs.append(d_c)

    if matched_dirs:
        non_zero = [d for d in matched_dirs if d != 0]
        has_intra_off = (1 in non_zero and -1 in non_zero)
        primary_dir = non_zero[0] if non_zero else 0
        return primary_dir, has_intra_off

    # Fallback when frozen encoder fires on a phrasing without an exact dictionary regex match:
    # if clauses[0] is pure inventory/FX/headline and a secondary contrast clause exists, check secondary clause for D/C
    if len(clauses) >= 2 and label in {"D", "C"}:
        c0_txt = clauses[0][2]
        if O_CHANNEL_INVENTORY_RE.search(c0_txt) or O_FX_INORGANIC_RE.search(c0_txt):
            sec_dirs = [
                _clause_polarity(c_txt, preceded_by_offset_by=off_flag, default_neg=def_neg)
                for _, _, c_txt, off_flag in clauses[1:]
            ]
            nz_sec = [d for d in sec_dirs if d != 0]
            if nz_sec:
                return nz_sec[0], (1 in nz_sec and -1 in nz_sec)

    all_c_dirs = [
        _clause_polarity(c_txt, preceded_by_offset_by=off_flag, default_neg=def_neg)
        for _, _, c_txt, off_flag in clauses
    ]
    nz_all = [d for d in all_c_dirs if d != 0]
    primary_fallback = nz_all[0] if nz_all else _clause_polarity(sentence, default_neg=def_neg)
    return primary_fallback, (1 in nz_all and -1 in nz_all)


def _evaluate_pattern_in_sentence(sentence, pattern, default_neg=False):
    """Return `(confidence_score, direction, has_intra_sentence_offset)` for `pattern` on `sentence`."""
    all_matches = list(pattern.finditer(sentence))
    if not all_matches:
        return 0.0, 0, False

    clauses = _split_into_contrast_clauses(sentence)
    valid_match_count = 0
    clause_dirs = []

    for c_start, c_end, c_txt, off_flag in clauses:
        c_matches = [m for m in all_matches if c_start <= m.start() < c_end]
        if not c_matches:
            continue
        if _ASPIRATIONAL_STRATEGY_RE.search(c_txt) and not _REALIZED_SALES_VERB_RE.search(c_txt):
            continue
        if _NON_EVENT_NEGATION_RE.search(c_txt):
            continue
        valid_match_count += len(c_matches)
        d_c = _clause_polarity(c_txt, preceded_by_offset_by=off_flag, default_neg=default_neg)
        if d_c == 0 and not _NON_EVENT_NEGATION_RE.search(sentence):
            d_c = _clause_polarity(sentence, preceded_by_offset_by=False, default_neg=default_neg)
        clause_dirs.append(d_c)

    if valid_match_count == 0:
        return 0.0, 0, False

    non_zero = [d for d in clause_dirs if d != 0]
    direction = non_zero[0] if non_zero else 0
    has_intra_offset = (1 in non_zero and -1 in non_zero)
    conf = min(0.95, 0.72 + 0.10 * (valid_match_count - 1) + (0.08 if direction != 0 else 0.0))
    return round(conf, 4), direction, has_intra_offset


def score_window_dictionary_v2(window):
    """Score a single eligible `EvidenceWindow` for `(D, C, F)` and `Other` sub-flags."""
    s = window.center_sentence
    d_prob, d_dir, d_intra = _evaluate_pattern_in_sentence(s, D_SHARED_DEMAND_RE, default_neg=False)
    c_prob, c_dir, c_intra = _evaluate_pattern_in_sentence(s, C_COMPETITION_RE, default_neg=False)
    f_prob, f_dir, f_intra = _evaluate_pattern_in_sentence(s, F_FIRM_SPECIFIC_RE, default_neg=True)

    return WindowAttributionScore(
        window_id=window.window_id,
        char_start=window.char_start,
        char_end=window.char_end,
        verbatim_span=s,
        metric_scope=window.metric_scope,
        D_prob=d_prob,
        C_prob=c_prob,
        F_prob=f_prob,
        D_dir=d_dir,
        C_dir=c_dir,
        F_dir=f_dir,
        has_channel_inventory=bool(O_CHANNEL_INVENTORY_RE.search(s)),
        has_fx_or_inorganic=bool(O_FX_INORGANIC_RE.search(s)),
        has_supply_constraint=bool(O_SUPPLY_CONSTRAINT_RE.search(s)),
        has_intra_sentence_D_offset=d_intra,
        has_intra_sentence_C_offset=c_intra,
        has_intra_sentence_F_offset=f_intra,
    )


def extract_release_attribution_dictionary_v2(
    prose_narrative,
    *,
    cik="",
    accession_number="",
    headline_yoy_growth_pp=None,
    entity_name="",
    ticker="",
    historical_names=(),
    peer_gazetteer=None,
    period_end=None,
    thresholds=(0.50, 0.50, 0.50),
):
    """End-to-end deterministic V2 attribution extraction from `prose_narrative`."""
    if not prose_narrative or not prose_narrative.strip():
        return aggregate_windows_to_release_v2(
            cik=cik,
            accession_number=accession_number,
            all_windows=[],
            scored_windows=[],
            thresholds=thresholds,
            headline_yoy_growth_pp=headline_yoy_growth_pp,
            document_missing=True,
        )

    all_windows = build_release_evidence_windows(
        prose_narrative,
        accession_number=accession_number,
        entity_name=entity_name,
        ticker=ticker,
        historical_names=historical_names,
        peer_gazetteer=peer_gazetteer,
        mask_numbers=True,
        period_end=period_end,
    )
    elig_windows = [w for w in all_windows if w.is_eligible_sales_window]
    scored = [score_window_dictionary_v2(w) for w in elig_windows]
    return aggregate_windows_to_release_v2(
        cik=cik,
        accession_number=accession_number,
        all_windows=all_windows,
        scored_windows=scored,
        thresholds=thresholds,
        headline_yoy_growth_pp=headline_yoy_growth_pp,
        document_missing=False,
    )


# ------------------------------------------------------------------------------------------------------------
# Joining the reasons to the forecast rows
# ------------------------------------------------------------------------------------------------------------


def attach_v2_attribution_signals_to_panel(panel_rows, v2_nlp_by_accession):
    """Attach source `D, C, F` (plus isolated `dict_*` flags), tone, sentence count, and spans onto each target row."""
    enriched = []
    for r in panel_rows:
        rc = dict(r)
        acc = str(rc.get("primary_source_8k_accession") or "")
        if not acc and rc.get("announced_peers"):
            acc = str(rc["announced_peers"][0].get("peer_8k_accession") or "")
        sig = v2_nlp_by_accession.get(acc, {})

        prose = sig.get("clean_narrative") or sig.get("prose_narrative")
        src_yoy = float(rc.get("primary_source_yoy_pp") or 0.0)

        d_rel = None
        if "dict_D_score" in sig:
            d_dict = float(sig["dict_D_score"])
            c_dict = float(sig["dict_C_score"])
            f_dict = float(sig["dict_F_score"])
        elif prose:
            pe_raw = str(sig.get("matched_period_end") or rc.get("period_end") or "")[:10]
            pe_d = None
            if len(pe_raw) == 10:
                try:
                    pe_d = date.fromisoformat(pe_raw)
                except ValueError:
                    pe_d = None
            d_rel = extract_release_attribution_dictionary_v2(
                str(prose),
                accession_number=acc,
                headline_yoy_growth_pp=src_yoy,
                period_end=pe_d,
            )
            d_dict, c_dict, f_dict = d_rel.D_score, d_rel.C_score, d_rel.F_score
        else:
            d_dict = float(sig.get("D_score") or 0.0)
            c_dict = float(sig.get("C_score") or 0.0)
            f_dict = float(sig.get("F_score") or 0.0)

        d_sc = float(sig.get("enc_D_score", sig.get("D_score", d_dict)))
        c_sc = float(sig.get("enc_C_score", sig.get("C_score", c_dict)))
        f_sc = float(sig.get("enc_F_score", sig.get("F_score", f_dict)))

        if "lm_net_sentiment" in sig:
            lm_tone = float(sig["lm_net_sentiment"])
        elif prose:
            lm_tone = score_loughran_mcdonald_sentiment(str(prose))["lm_net_sentiment"]
        else:
            lm_tone = 0.0

        doc_missing = int(
            bool(
                sig.get(
                    "enc_document_missing_or_corrupt",
                    sig.get(
                        "document_missing_or_corrupt",
                        d_rel.document_missing_or_corrupt if d_rel is not None else (not bool(sig) and not bool(prose)),
                    ),
                )
            )
        )

        rc["source_D_score"] = round(d_sc, 5)
        rc["source_C_score"] = round(c_sc, 5)
        rc["source_F_score"] = round(f_sc, 5)
        rc["source_dict_D_score"] = round(d_dict, 5)
        rc["source_dict_C_score"] = round(c_dict, 5)
        rc["source_dict_F_score"] = round(f_dict, 5)
        rc["source_dict_has_any_driver_evidence"] = int(
            sig.get(
                "dict_has_any_driver_evidence",
                d_rel.has_any_driver_evidence if d_rel is not None else int((d_dict + c_dict + f_dict) > 0),
            )
        )
        rc["source_dict_has_offsetting_driver"] = int(
            sig.get(
                "dict_has_offsetting_driver",
                d_rel.has_offsetting_driver if d_rel is not None else 0,
            )
        )
        rc["source_has_any_driver_evidence"] = int(
            sig.get(
                "enc_has_any_driver_evidence",
                sig.get(
                    "has_any_driver_evidence",
                    d_rel.has_any_driver_evidence if d_rel is not None else int((d_sc + c_sc + f_sc) > 0),
                ),
            )
        )
        rc["source_has_offsetting_driver"] = int(
            sig.get(
                "enc_has_offsetting_driver",
                sig.get("has_offsetting_driver", d_rel.has_offsetting_driver if d_rel is not None else 0),
            )
        )
        rc["source_has_mixed_segment_scope"] = int(
            sig.get(
                "enc_has_mixed_segment_scope",
                sig.get("has_mixed_segment_scope", d_rel.has_mixed_segment_scope if d_rel is not None else 0),
            )
        )
        rc["primary_source_basis_differs"] = int(
            bool(rc.get("primary_source_basis_differs", 0))
            or bool(sig.get("commentary_basis_differs_from_gaap", 0))
            or bool(
                sig.get(
                    "enc_has_adjusted_basis_attribution",
                    sig.get(
                        "has_adjusted_basis_attribution",
                        d_rel.has_adjusted_basis_attribution if d_rel is not None else 0,
                    ),
                )
            )
        )
        rc["source_document_missing"] = doc_missing
        rc["source_total_sentences"] = int(
            sig.get(
                "enc_total_narrative_sentences",
                sig.get(
                    "total_narrative_sentences",
                    d_rel.total_narrative_sentences if d_rel is not None else (0 if doc_missing else 0),
                ),
            )
        )
        rc["source_lm_net_tone"] = round(lm_tone, 5)
        rc["source_D_span_text"] = str(
            sig.get("enc_D_span_text", sig.get("D_span_text", d_rel.D_span_text if d_rel is not None else ""))
        )
        rc["source_C_span_text"] = str(
            sig.get("enc_C_span_text", sig.get("C_span_text", d_rel.C_span_text if d_rel is not None else ""))
        )
        rc["source_F_span_text"] = str(
            sig.get("enc_F_span_text", sig.get("F_span_text", d_rel.F_span_text if d_rel is not None else ""))
        )
        rc["source_offsetting_span_text"] = str(
            sig.get(
                "enc_offsetting_span_text",
                sig.get("offsetting_span_text", d_rel.offsetting_span_text if d_rel is not None else ""),
            )
        )
        enriched.append(rc)
    return enriched


def _load_v2_nlp_map(drive, r_rows):
    from datetime import date as _date

    enc_json = drive / "nlp_v2" / "v2_window_encoder_predictions.json"
    enc_by_acc = {}
    if enc_json.exists():
        for item in json.loads(enc_json.read_text(encoding="utf-8")):
            enc_by_acc[str(item["accession_number"])] = item

    gaz_pairs = []
    for row in r_rows:
        en = str(row.get("entity_name") or "")
        tk = str(row.get("ticker") or "")
        if en or tk:
            gaz_pairs.append((en, tk))
    peer_gaz = build_universe_gazetteer(gaz_pairs)

    out = {}
    for row in r_rows:
        acc = str(row["accession_number"])
        prose = row.get("clean_narrative") or row.get("prose_narrative") or ""
        raw_yoy = row.get("ex99_table_yoy_pp")
        yoy = (
            float(raw_yoy)
            if (raw_yoy is not None and not (isinstance(raw_yoy, float) and math.isnan(raw_yoy)))
            else 0.0
        )
        hist_names = ()
        raw_hist = row.get("all_historical_names_json")
        if raw_hist and isinstance(raw_hist, str):
            try:
                hist_names = tuple(str(x) for x in json.loads(raw_hist) if x)
            except json.JSONDecodeError:
                hist_names = ()
        pe_raw = str(row.get("matched_period_end") or "")[:10]
        pe_d = None
        if len(pe_raw) == 10:
            try:
                pe_d = _date.fromisoformat(pe_raw)
            except ValueError:
                pe_d = None

        d_rel = extract_release_attribution_dictionary_v2(
            prose,
            cik=str(row.get("cik") or ""),
            accession_number=acc,
            headline_yoy_growth_pp=yoy,
            entity_name=str(row.get("entity_name") or ""),
            ticker=str(row.get("ticker") or ""),
            historical_names=hist_names,
            peer_gazetteer=peer_gaz,
            period_end=pe_d,
        )
        sent = score_loughran_mcdonald_sentiment(prose)
        entry = {
            "clean_narrative": prose,
            "matched_period_end": pe_raw,
            "commentary_basis_differs_from_gaap": int(
                bool(row.get("commentary_basis_differs_from_gaap", False))
            ),
            "lm_net_sentiment": sent["lm_net_sentiment"],
            "dict_D_score": d_rel.D_score,
            "dict_C_score": d_rel.C_score,
            "dict_F_score": d_rel.F_score,
            "dict_D_raw_max": d_rel.D_raw_max,
            "dict_C_raw_max": d_rel.C_raw_max,
            "dict_F_raw_max": d_rel.F_raw_max,
            "D_score": d_rel.D_score,
            "C_score": d_rel.C_score,
            "F_score": d_rel.F_score,
            "D_raw_max": d_rel.D_raw_max,
            "C_raw_max": d_rel.C_raw_max,
            "F_raw_max": d_rel.F_raw_max,
            "has_any_driver_evidence": int(d_rel.has_any_driver_evidence),
            "has_offsetting_driver": int(d_rel.has_offsetting_driver),
            "dict_has_any_driver_evidence": int(d_rel.has_any_driver_evidence),
            "dict_has_offsetting_driver": int(d_rel.has_offsetting_driver),
            "has_mixed_segment_scope": int(d_rel.has_mixed_segment_scope),
            "has_adjusted_basis_attribution": int(d_rel.has_adjusted_basis_attribution),
            "total_narrative_sentences": d_rel.total_narrative_sentences,
            "D_span_text": d_rel.D_span_text,
            "C_span_text": d_rel.C_span_text,
            "F_span_text": d_rel.F_span_text,
            "offsetting_span_text": d_rel.offsetting_span_text,
        }
        if acc in enc_by_acc:
            entry.update(enc_by_acc[acc])
        out[acc] = entry
    return out


# ------------------------------------------------------------------------------------------------------------
# Seven causes, and word rules for them
# ------------------------------------------------------------------------------------------------------------

DEACS_CHANNELS = (
    "c1_shared_end_market_demand",
    "c2_industry_pricing_capacity",
    "c3_competitive_share_shift",
    "c4_supply_chain_input_shock",
    "c5_idiosyncratic_operational",
    "c6_inorganic_accounting_wedge",
    "c7_forward_run_rate_inflection",
)


@dataclass(frozen=True)
class ChannelAttribution:
    channel: str
    direction: int  # -1, 0, +1
    prominence: float  # [0.0, 1.0]
    evidence_quote: str | None = None

    @property
    def signed_score(self):
        return float(self.direction) * float(self.prominence)


@dataclass(frozen=True)
class ReleaseAttributionBundle:
    cik: str
    accession: str
    channels: dict
    organic_vs_gaap_wedge_pp: float | None = None

    def validate_span_faithfulness(self, source_text):
        """Zero out any non-zero channel attribution whose evidence quote is absent in source_text."""
        norm_source = " ".join(source_text.lower().split())
        verified = {}
        for cname, attr in self.channels.items():
            if attr.direction == 0 or attr.prominence == 0.0:
                verified[cname] = ChannelAttribution(cname, 0, 0.0, None)
                continue
            quote_norm = " ".join((attr.evidence_quote or "").lower().split())
            if len(quote_norm) >= 15 and quote_norm in norm_source:
                verified[cname] = attr
            else:
                # Enforce extractive faithfulness: reject unsupported claims
                verified[cname] = ChannelAttribution(cname, 0, 0.0, None)
        return ReleaseAttributionBundle(
            cik=self.cik,
            accession=self.accession,
            channels=verified,
            organic_vs_gaap_wedge_pp=self.organic_vs_gaap_wedge_pp,
        )


_WORD_TOKEN_RE = re.compile(r"\b[a-z0-9][a-z0-9\-']*\b")

CHANNEL_RULE_PATTERNS = {
    "c1_shared_end_market_demand": re.compile(
        r"\b(?:end[- ]market\s+demand|customer\s+(?:demand|spending|adoption)|market\s+demand|"
        r"broad[- ]based\s+demand|travel\s+demand|procedure\s+volume[s]?|foot\s+traffic|"
        r"guest\s+traffic|traffic\s+trends|order\s+momentum|bookings\s+growth|macroeconomic\s+environment|"
        r"consumer\s+spending|enterprise\s+spending|secular\s+demand|industry\s+demand)\b",
        re.IGNORECASE,
    ),
    "c2_industry_pricing_capacity": re.compile(
        r"\b(?:pricing\s+(?:power|environment|pressure|discipline)|unit\s+revenue[s]?|trasm|prasm|rasm|"
        r"average\s+selling\s+price[s]?|\basp[s]?\b|industry\s+capacity|domestic\s+capacity|"
        r"excess\s+capacity|overcapacity|oversupply|inventory\s+(?:correction|destocking|glut)|"
        r"promotional\s+(?:environment|activity|intensity)|discounting|menu\s+price)\b",
        re.IGNORECASE,
    ),
    "c3_competitive_share_shift": re.compile(
        r"\b(?:market\s+share|share\s+gain[s]?|share\s+loss(?:es)?|share\s+shift[s]?|"
        r"gained\s+share|took\s+share|captur(?:ed|ing)\s+share|lost\s+share|"
        r"competitive\s+(?:win[s]?|displacement|pressure[s]?|intensity|headwind[s]?)|"
        r"displac(?:ed|ing)\s+(?:legacy|competitor|incumbent)|customer\s+switching)\b",
        re.IGNORECASE,
    ),
    "c4_supply_chain_input_shock": re.compile(
        r"\b(?:supply[- ]chain|component\s+(?:shortage[s]?|availability|constraint[s]?)|"
        r"supply\s+(?:shortage[s]?|constraint[s]?|bottleneck[s]?)|logistics\s+bottleneck[s]?|"
        r"freight\s+cost[s]?|shipping\s+disruption[s]?|tariff[s]?|raw\s+material\s+cost[s]?|"
        r"commodity\s+inflation|wafer\s+supply|lead\s+time[s]?)\b",
        re.IGNORECASE,
    ),
    "c5_idiosyncratic_operational": re.compile(
        r"\b(?:system[s]?\s+outage|it\s+outage|service\s+outage|cyber(?:security)?\s+incident|"
        r"product\s+recall[s]?|\brecall\s+of\b|labor\s+strike|work\s+stoppage|plant\s+closure|"
        r"facility\s+(?:fire|shutdown|closure)|fda\s+(?:approval|clearance|warning|hold)|"
        r"clinical\s+hold|regulatory\s+approval|distribution\s+strategy)\b",
        re.IGNORECASE,
    ),
    "c6_inorganic_accounting_wedge": re.compile(
        r"\b(?:acquisition[s]?\s+of|recent\s+acquisition[s]?|acquired\s+business(?:es)?|"
        r"divestiture[s]?|divested|business\s+exit|foreign\s+(?:currency|exchange)\s+(?:translation|impact|headwind|tailwind)|"
        r"currency\s+translation|constant\s+currenc(?:y|ies)|53rd\s+week|extra\s+week|"
        r"accounting\s+reclassification)\b",
        re.IGNORECASE,
    ),
    "c7_forward_run_rate_inflection": re.compile(
        r"\b(?:revenue\s+inflection|inflect(?:ed|ing)\s+positively|accelerat(?:ed|ing)\s+(?:growth|momentum|demand)|"
        r"decelerat(?:ed|ing)\s+(?:growth|demand)|exit[- ]rate|entering\s+the\s+(?:first|second|third|fourth)\s+quarter|"
        r"rais(?:ed|es|ing)\s+(?:full[- ]year|quarterly)?\s*(?:revenue|sales|guidance|outlook)|"
        r"lower(?:ed|s|ing)\s+(?:full[- ]year|quarterly)?\s*(?:revenue|sales|guidance|outlook))\b",
        re.IGNORECASE,
    ),
}

POSITIVE_DIRECTION_CUES = frozenset(
    {
        "strong", "stronger", "strongest", "robust", "healthy", "resilient", "favorable",
        "favorably", "tailwind", "tailwinds", "growth", "grew", "growing", "increase",
        "increased", "increasing", "higher", "improved", "improving", "improvement",
        "recovery", "rebound", "accelerated", "accelerating", "gain", "gained", "gains",
        "winning", "wins", "took", "captured", "record", "exceeded", "outperformed",
        "raised", "raises", "raising", "approval", "clearance", "benefit", "benefited",
        "expansion", "expanded", "momentum", "positively", "positive", "up",
    }
)

NEGATIVE_DIRECTION_CUES = frozenset(
    {
        "weak", "weaker", "weakness", "soft", "softer", "softness", "slow", "slowed",
        "slowing", "slowdown", "sluggish", "muted", "challenged", "challenging",
        "unfavorable", "unfavorably", "headwind", "headwinds", "decline", "declined",
        "declining", "decrease", "decreased", "decreasing", "lower", "lowered", "lowering",
        "pressure", "pressured", "pressures", "compressed", "oversupply", "overcapacity",
        "glut", "destocking", "discounting", "promotional", "loss", "losses", "lost",
        "shortage", "shortages", "bottleneck", "bottlenecks", "constraint", "constraints",
        "disruption", "disruptions", "outage", "recall", "strike", "closure", "shutdown",
        "hold", "tariff", "tariffs", "decelerated", "decelerating", "drag", "negatively",
        "negative", "down", "adverse", "adversely", "imbalance",
    }
)

NEGATION_TOKENS = frozenset({"no", "not", "without", "neither", "nor", "less", "eased", "abated"})


def _score_sentence_polarity(sentence):
    """Compute local directional polarity in `[-1.0, +1.0]` with 3-token negation handling."""
    tokens = _WORD_TOKEN_RE.findall(sentence.lower())
    if not tokens:
        return 0.0
    pos_score = 0.0
    neg_score = 0.0
    for idx, tok in enumerate(tokens):
        window_prev = tokens[max(0, idx - 3) : idx]
        negated = any(w in NEGATION_TOKENS for w in window_prev)
        if tok in POSITIVE_DIRECTION_CUES:
            if negated:
                neg_score += 1.0
            else:
                pos_score += 1.0
        elif tok in NEGATIVE_DIRECTION_CUES:
            if negated:
                pos_score += 0.75
            else:
                neg_score += 1.0

    total = pos_score + neg_score
    if total <= 0.0:
        return 0.0
    return (pos_score - neg_score) / (total + 0.5)


def score_dictionary_deacs_channels(prose_text):
    """Return 7 signed DEACS channel scores in `[-1.0, +1.0]` using deterministic phrase rules."""
    if not prose_text:
        return [0.0] * len(DEACS_CHANNELS)

    window = strip_non_gaap_methodology_tail(prose_text)[:18000]
    raw_segments = re.split(r"(?<=[\.\!\?])\s+|\n+", window)

    hit_polarities = {c: [] for c in DEACS_CHANNELS}

    for seg in raw_segments:
        s = seg.strip()
        if len(s) < 25 or len(s) > 500:
            continue
        low = s.lower()
        if "forward-looking statements" in low or "safe harbor" in low or "private securities litigation" in low:
            continue

        sent_pol = None
        for cname in DEACS_CHANNELS:
            pat = CHANNEL_RULE_PATTERNS[cname]
            if pat.search(s):
                if sent_pol is None:
                    sent_pol = _score_sentence_polarity(s)
                # Default mild negative polarity for explicit disruption/shortage channels if neutral verb
                eff_pol = sent_pol
                if abs(eff_pol) < 1e-6 and cname in {"c4_supply_chain_input_shock", "c5_idiosyncratic_operational"}:
                    eff_pol = -0.5
                if abs(eff_pol) >= 0.10:
                    hit_polarities[cname].append(eff_pol)

    scores = []
    for cname in DEACS_CHANNELS:
        pols = hit_polarities[cname]
        if not pols:
            scores.append(0.0)
            continue
        mean_dir = sum(pols) / len(pols)
        prominence = min(1.0, 0.60 * math.pow(len(pols), 0.55))
        signed = max(min(mean_dir * prominence, 1.0), -1.0)
        scores.append(round(signed, 5))

    return scores


def score_dictionary_deacs_map(prose_text):
    """Return dictionary mapping `dict_{channel}_score` -> float in `[-1.0, +1.0]`."""
    vec = score_dictionary_deacs_channels(prose_text)
    return {f"dict_{c}_score": vec[idx] for idx, c in enumerate(DEACS_CHANNELS)}


# ------------------------------------------------------------------------------------------------------------
# Tone
# ------------------------------------------------------------------------------------------------------------

WORD_RE = re.compile(r"\b[a-z]{2,24}\b")
CLAUSE_SPLIT_RE = re.compile(r"[\.\!\?;:\n,]+")

NON_GAAP_APPENDIX_HEADER_RE = re.compile(
    r"(?:^|\n)\s*(?:Non(?:-\s*|\s+)?GAAP\s+Financial\s+(?:Measures|Information)|"
    r"Use\s+of\s+Non(?:-\s*|\s+)?GAAP\s+Financial\s+(?:Measures|Information)|"
    r"About\s+Non(?:-\s*|\s+)?GAAP\s+Financial\s+Measures|"
    r"Supplemental\s+(?:Non(?:-\s*|\s+)?GAAP\s+)?(?:Financial\s+)?Information(?:\s*[\-–—:]\s*Reconciliation)?|"
    r"Reconciliation\s+of\s+(?:GAAP\s+to\s+)?Non(?:-\s*|\s+)?GAAP|"
    r"Non(?:-\s*|\s+)?GAAP\s+Revenue\s+Reconciliation|"
    r"Notes?\s+Regarding\s+Non(?:-\s*|\s+)?GAAP\s+Financial\s+Measures|"
    r"Caution(?:ary)?\s+(?:Note\s+|Statement\s+)?(?:Concerning|Regarding)\s+Forward[- ]Looking\s+Statements)\b",
    re.IGNORECASE,
)

LM_NEGATION_WORDS = frozenset({"no", "not", "none", "neither", "never", "nobody", "without"})

# Pre-2022 Loughran & McDonald (2011, JF) financial domain lexicon
LM_POSITIVE_WORDS = frozenset(
    {
        "able", "accomplish", "accomplished", "accomplishing", "accomplishment", "accomplishments",
        "achieve", "achieved", "achievement", "achievements", "achieving", "advance", "advanced",
        "advancing", "advantage", "advantaged", "advantages", "attain", "attained", "attaining",
        "attainment", "attractive", "beneficial", "benefit", "benefited", "benefiting", "benefits",
        "best", "better", "bolster", "bolstered", "boom", "booming", "boost", "boosted",
        "breakthrough", "collaborative", "confident", "confidently", "constructive", "creative",
        "deliver", "delivered", "delivering", "distinctive", "efficiency", "efficient",
        "efficiently", "empower", "enable", "enabled", "enhance", "enhanced", "enhancement",
        "enhancing", "enjoy", "enjoyed", "exceptional", "exceptionally", "exciting", "exceed",
        "exceeded", "exceeding", "exceeds", "excellence", "excellent", "exclusive", "favorable",
        "favorably", "gain", "gained", "gaining", "gains", "good", "great", "greater", "greatest",
        "helpful", "highest", "improve", "improved", "improvement", "improvements", "improving",
        "impress", "impressed", "impressive", "innovate", "innovation", "innovations", "innovative",
        "leader", "leadership", "leading", "lucrative", "momentum", "opportunities", "opportunity",
        "optimism", "optimistic", "outperform", "outperformed", "outperforming", "pleased",
        "positive", "positively", "premier", "proactive", "proficiencies", "profitability",
        "profitable", "profitably", "progress", "progressed", "progressing", "prosperous",
        "rebound", "rebounded", "rebounding", "receptive", "regain", "regained", "resilient",
        "resilience", "reward", "rewarding", "smooth", "smoothly", "solid", "solve", "solved",
        "spectacular", "stabilize", "stabilized", "stabilizing", "stability", "strength",
        "strengthen", "strengthened", "strengthening", "strengthens", "strengths", "strong",
        "stronger", "strongest", "strongly", "succeed", "succeeded", "succeeding", "success",
        "successes", "successful", "successfully", "superior", "surpass", "surpassed",
        "surpasses", "surpassing", "transparency", "tremendous", "unmatched", "uptick", "upturn",
        "valuable", "win", "winner", "winning", "wins",
    }
)

LM_NEGATIVE_WORDS = frozenset(
    {
        "abandon", "abandoned", "adverse", "adversely", "against", "allegation", "allegations",
        "attrition", "bad", "bankruptcy", "bottleneck", "bottlenecks", "breach", "burden",
        "cancel", "canceled", "cancellation", "cancellations", "challenge", "challenged",
        "challenges", "challenging", "closure", "closures", "complaint", "concession", "conflict",
        "constraints", "contraction", "costly", "crisis", "critical", "curtail", "curtailed",
        "cut", "cutback", "cyberattack", "damage", "damaged", "damages", "decline", "declined",
        "declines", "declining", "decrease", "decreased", "decreases", "decreasing", "default",
        "deficit", "deficits", "delay", "delayed", "delays", "delinquencies", "depressed",
        "deteriorate", "deteriorated", "deteriorating", "deterioration", "difficult", "difficulties",
        "difficulty", "diminish", "diminished", "disappoint", "disappointed", "disappointing",
        "disappointment", "discontinuation", "discontinued", "disruption", "disruptions", "disruptive",
        "downturn", "downturns", "drop", "dropped", "erosion", "exacerbate", "exacerbated", "fail",
        "failed", "failing", "failure", "failures", "fall", "fallen", "falling", "fines", "force",
        "forced", "fraud", "freeze", "frozen", "hamper", "hampered", "hardship", "harm", "harmful",
        "headwind", "headwinds", "hurt", "hurting", "idle", "illiquid", "impair", "impaired",
        "impairment", "impairments", "impede", "inability", "inadequate", "inefficiency",
        "inflationary", "infringement", "injunction", "insolvency", "instability", "insufficient",
        "interruption", "interruptions", "investigation", "lack", "lag", "lagged", "lagging",
        "late", "layoff", "layoffs", "litigation", "lose", "losing", "loss", "losses", "lost",
        "markdown", "markdowns", "miss", "missed", "misstatement", "negative", "negatively",
        "noncompliance", "obsolescence", "obstacle", "obstacles", "outage", "outages", "overcapacity",
        "oversupply", "penalties", "penalty", "poor", "poorly", "postpone", "postponed", "problem",
        "problems", "protracted", "recall", "recalled", "recalls", "recession", "recessionary",
        "restatement", "restructure", "restructured", "restructuring", "setback", "setbacks",
        "severe", "severely", "shortage", "shortages", "shortfall", "shortfalls", "shrink",
        "shrinkage", "shut", "shutdown", "slow", "slowdown", "slowed", "slower", "slowing",
        "sluggish", "slump", "stagnant", "stagnation", "stalled", "strain", "strained", "stress",
        "stressed", "strike", "struggle", "struggling", "subpoena", "suffer", "suffered",
        "suffering", "suspend", "suspended", "suspension", "terminate", "terminated", "termination",
        "threat", "trouble", "unable", "unfavorable", "unfavorably", "unforeseen", "unplanned",
        "unprofitable", "unresolved", "unsuccessful", "volatility", "vulnerable", "warn", "warned",
        "warning", "weak", "weaken", "weakened", "weakening", "weaker", "weakest", "weakness",
        "weaknesses", "worse", "worsen", "worsened", "worsening", "worst", "writeoff", "writedown",
    }
)

LM_UNCERTAINTY_WORDS = frozenset(
    {
        "ambiguity", "ambiguous", "anticipate", "anticipated", "apparent", "apparently", "appear",
        "appeared", "appearing", "appears", "approximate", "approximately", "assume", "assumed",
        "assumptions", "believe", "believed", "caution", "cautious", "cautiously", "conceivable",
        "conditional", "confusion", "contingencies", "contingency", "contingent", "depend",
        "depending", "depends", "doubt", "doubtful", "exposure", "exposures", "fluctuate",
        "fluctuated", "fluctuating", "fluctuation", "fluctuations", "imprecise", "indefinite",
        "indeterminate", "instability", "intangible", "likelihood", "may", "might", "nearly",
        "nonassessable", "occasionally", "pending", "perhaps", "possibilities", "possibility",
        "possible", "possibly", "precaution", "precautionary", "predict", "predictability",
        "predicted", "predicting", "preliminary", "presumably", "presume", "probabilistic",
        "probabilities", "probability", "probable", "probably", "random", "reassess", "reassessed",
        "recalculate", "reconsider", "risk", "riskier", "riskiest", "riskiness", "risks", "risky",
        "roughly", "rumors", "seem", "seemed", "seeming", "seems", "somewhere", "speculate",
        "speculation", "speculative", "sporadic", "sudden", "suddenly", "suggest", "suggested",
        "suggesting", "tentative", "tentatively", "turbulence", "uncertain", "uncertainties",
        "uncertainty", "unclear", "unconfirmed", "undecided", "undefined", "undetermined",
        "unexpected", "unexpectedly", "unfamiliar", "unforecasted", "uninsured", "unpredictability",
        "unpredictable", "unpredicted", "unproven", "unquantifiable", "unsettled", "unspecified",
        "untested", "unusual", "unusually", "vagaries", "vague", "variability", "variable",
        "variance", "varies", "vary", "varying", "volatile", "volatilities", "volatility",
    }
)


def strip_non_gaap_methodology_tail(text, min_offset=120):
    """Trim trailing Non-GAAP accounting methodology / reconciliation appendices from narrative prose."""
    if not text:
        return ""
    for m in NON_GAAP_APPENDIX_HEADER_RE.finditer(text):
        if m.start() < min_offset:
            continue
        return text[: m.start()].rstrip()
    return text


def score_loughran_mcdonald_sentiment(text, *, strip_non_gaap_appendix=True):
    """Compute net positive word share, negativity, and uncertainty proportions (scaled x100)."""
    if not text:
        return {"lm_net_sentiment": 0.0, "lm_neg_pct": 0.0, "lm_unc_pct": 0.0}
    cleaned = strip_non_gaap_methodology_tail(text) if strip_non_gaap_appendix else text
    clipped = cleaned[:20000].lower()

    total_content_words = 0
    pos = 0
    neg = 0
    unc = 0

    for clause in CLAUSE_SPLIT_RE.split(clipped):
        if not clause:
            continue
        toks = WORD_RE.findall(clause)
        for idx, w in enumerate(toks):
            if len(w) >= 3:
                total_content_words += 1
            else:
                continue
            negated_3w = any(prev in LM_NEGATION_WORDS for prev in toks[max(0, idx - 3) : idx])
            if w in LM_POSITIVE_WORDS:
                # Loughran & McDonald (2011, JF Section II.B): simple negation within 3 preceding words cancels Fin-Pos
                if not negated_3w:
                    pos += 1
                else:
                    neg += 1
            elif w in LM_NEGATIVE_WORDS:
                if not negated_3w:
                    neg += 1
            if w in LM_UNCERTAINTY_WORDS:
                unc += 1

    if total_content_words == 0:
        return {"lm_net_sentiment": 0.0, "lm_neg_pct": 0.0, "lm_unc_pct": 0.0}
    denom = float(max(total_content_words, 25))
    return {
        "lm_net_sentiment": round(100.0 * (pos - neg) / denom, 4),
        "lm_neg_pct": round(100.0 * neg / denom, 4),
        "lm_unc_pct": round(100.0 * unc / denom, 4),
    }
