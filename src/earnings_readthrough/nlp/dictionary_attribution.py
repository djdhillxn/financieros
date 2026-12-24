"""Scoped Clause-Aware Deterministic Phrase & Polarity Attribution Extractor (`G_dict` V2).

Operates strictly over eligible current-quarter sales `EvidenceWindow`s from `window_segmenter.py`:
  1. Respects the Page 6 `"DO NOT INFER"` rules:
     - `D_shared_demand`: requires explicit end-market, customer-group, industry-sector, or macro
       demand cue (never triggers on a rise in the firm's own orders/revenue alone!).
     - `C_competition`: requires explicit market-share gain/loss, customer switching, or rival
       displacement (never triggers on generic 'new product', 'strong growth', 'leadership', or
       aspirational mission boilerplate like `'dedicated to driving growth through market share gains'`!).
     - `F_firm_specific`: company-specific plant/system shutdown, outage, strike, recall, FDA/reg
       action, M&A integration transition, launch/delivery timing, or named single contract.
  2. Computes **clause-localized driver polarity** across all matched contrast clauses (`"partially
     offset by"`, `"even as"`, `"despite"`, `"although"`, `"while"`, `"however"`) with 6-token
     intra-clause negation and non-event (`"did not reflect any noticeable ... disruptions"`)
     filtering, capturing both Caterpillar Q3 2019 offsetting demand and Allison Transmission Q2
     2019 intra-sentence `On-Highway` (`+1`) vs. `Off-Highway` (`-1`) coexistence.
"""

from __future__ import annotations

from datetime import date
import re

from earnings_readthrough.attribution_schema import (
    EvidenceWindow,
    ReleaseAttributionV2,
    WindowAttributionScore,
    aggregate_windows_to_release_v2,
)
from earnings_readthrough.entity_neuterer import UniverseEntityGazetteer
from earnings_readthrough.nlp.window_segmenter import build_release_evidence_windows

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


def _split_into_contrast_clauses(sentence: str) -> list[tuple[int, int, str, bool]]:
    """Split sentence into `(start, end, clause_text, preceded_by_offset_by)` spans."""
    clauses: list[tuple[int, int, str, bool]] = []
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


def _clause_polarity(clause_text: str, preceded_by_offset_by: bool = False, default_neg: bool = False) -> int:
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


def resolve_clause_targeted_polarity(
    sentence: str,
    label: str,
) -> tuple[int, bool]:
    """Resolve `(direction, has_intra_sentence_offset)` for `label` (`'D'`, `'C'`, or `'F'`) in `sentence`.

    Shared by both `G_dict` and `MultiLabelDCFWindowHeads` (`S3-03`) so compound sentences like
    Caterpillar Q3 2019 (`'volumes declined as dealers reduced inventories, and end-user demand,
    while positive...'`) always score polarity on the specific clause discussing `label` rather
    than blindly taking `clauses[0]`.
    """
    pat_map = {"D": (D_SHARED_DEMAND_RE, False), "C": (C_COMPETITION_RE, False), "F": (F_FIRM_SPECIFIC_RE, True)}
    pattern, def_neg = pat_map.get(label, (D_SHARED_DEMAND_RE, False))
    clauses = _split_into_contrast_clauses(sentence)

    matched_dirs: list[int] = []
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


def _evaluate_pattern_in_sentence(
    sentence: str,
    pattern: re.Pattern[str],
    default_neg: bool = False,
) -> tuple[float, int, bool]:
    """Return `(confidence_score, direction, has_intra_sentence_offset)` for `pattern` on `sentence`."""
    all_matches = list(pattern.finditer(sentence))
    if not all_matches:
        return 0.0, 0, False

    clauses = _split_into_contrast_clauses(sentence)
    valid_match_count = 0
    clause_dirs: list[int] = []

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


def score_window_dictionary_v2(window: EvidenceWindow) -> WindowAttributionScore:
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
    prose_narrative: str | None,
    *,
    cik: str = "",
    accession_number: str = "",
    headline_yoy_growth_pp: float | None = None,
    entity_name: str = "",
    ticker: str = "",
    historical_names: tuple[str, ...] = (),
    peer_gazetteer: UniverseEntityGazetteer | None = None,
    period_end: date | None = None,
    thresholds: tuple[float, float, float] = (0.50, 0.50, 0.50),
) -> ReleaseAttributionV2:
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
