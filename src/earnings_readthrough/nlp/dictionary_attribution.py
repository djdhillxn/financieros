"""Scoped Clause-Aware Deterministic Phrase & Polarity Attribution Extractor (`G_dict` V2).

Operates strictly over eligible current-quarter sales `EvidenceWindow`s from `window_segmenter.py`:
  1. Respects the Page 6 `"DO NOT INFER"` rules:
     - `D_shared_demand`: requires explicit end-market, customer-group, industry, or macro demand
       cue (never triggers on a rise in the firm's own orders/revenue alone!).
     - `C_competition`: requires explicit market-share gain/loss, customer switching, or rival
       displacement (never triggers on generic 'new product', 'strong growth', or 'leadership'!).
     - `F_firm_specific`: company-specific plant/system shutdown, outage, strike, recall, FDA/reg
       action, M&A integration transition, launch timing, or named single contract.
  2. Computes **clause-localized driver polarity** around contrast markers (`"partially offset by"`,
     `"even as"`, `"despite"`, `"although"`, `"while"`, `"however"`) so Caterpillar Q3 2019
     (`"lower sales due to dealer inventory movements even as end-user demand rose"`) codes
     `end-user demand` as `+1` (offsetting the negative headline move!) rather than `-1`.
"""

from __future__ import annotations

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

D_SHARED_DEMAND_RE = re.compile(
    r"\b(?:end[- ]market\s+demand|end[- ]user\s+demand|customer\s+(?:demand|spending|activity)|"
    r"market\s+demand|industry(?:\s+|-wide\s+)demand|broad[- ]based\s+demand|secular\s+demand|"
    r"macroeconomic\s+(?:demand|environment|conditions|headwinds|tailwinds|recovery|slowdown)|"
    r"construction\s+activity|automotive\s+(?:customer\s+demand|production|end[- ]market)|"
    r"industrial\s+(?:end[- ]market|demand|production)|commercial\s+aerospace\s+demand|"
    r"procedure\s+volume[s]?|hospital\s+utilization|travel\s+demand|leisure\s+(?:travel|demand)|"
    r"consumer\s+(?:demand|spending|traffic)|guest\s+traffic|foot\s+traffic|enterprise\s+spending|"
    r"industry[- ]wide\s+(?:domestic\s+)?capacity|demand\s+(?:environment|trends|from\s+[a-z]+\s+(?:manufacturers|customers)))\b",
    re.IGNORECASE,
)

C_COMPETITION_RE = re.compile(
    r"\b(?:market[- ]share\s+(?:gain[s]?|loss(?:es)?|expansion|growth|erosion|capture|shift[s]?)|"
    r"(?:gained|gaining|took|taking|captured|capturing|won|lost|losing)\s+(?:market\s+)?share|"
    r"share\s+(?:gain[s]?|loss(?:es)?)\s+(?:in|across|against|from)|"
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
    r"timing\s+of\s+(?:product\s+launch(?:es)?|deliveries|shipments|contract\s+awards?)|"
    r"previously\s+delayed\s+by\s+a\s+(?:factory|plant|facility))\b",
    re.IGNORECASE,
)

O_CHANNEL_INVENTORY_RE = re.compile(
    r"\b(?:dealer\s+inventor(?:y|ies)|dealers?\s+(?:reduced|increased|built|lowered)\s+(?:their\s+)?inventor(?:y|ies)|"
    r"channel\s+inventor(?:y|ies)|distributor\s+(?:inventor(?:y|ies)|destocking)|"
    r"customer\s+inventory\s+(?:destocking|correction|normalization))\b",
    re.IGNORECASE,
)

O_FX_INORGANIC_RE = re.compile(
    r"\b(?:foreign\s+(?:currency|exchange)\s+(?:translation|impact|headwind|tailwind)|"
    r"currency\s+translation|acquisition\s+of|divestiture[s]?|discontinued\s+operations|"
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
        "slowing", "slowdown", "sluggish", "muted", "challenged", "challenging",
        "unfavorable", "headwind", "headwinds", "decline", "declined", "declining",
        "decrease", "decreased", "decreasing", "lower", "fell", "falling", "dropped",
        "pressure", "pressured", "pressures", "oversupply", "overcapacity", "destocking",
        "loss", "losses", "lost", "losing", "shortage", "shortages", "bottleneck",
        "disruption", "disruptions", "outage", "outages", "recall", "strike", "closure",
        "shutdown", "hold", "delayed", "depressed", "outpacing", "down", "negative", "adverse",
    }
)

_NEGATIONS = frozenset({"no", "not", "without", "neither", "nor", "less", "eased", "abated"})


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
    cleaned_clause = re.sub(
        r"\b(?:lower|higher|better|worse)\s+than\s+(?:our\s+|management['’]?s\s+)?expectations?\b",
        "",
        clause_text,
        flags=re.IGNORECASE,
    )
    tokens = _WORD_RE.findall(cleaned_clause.lower())
    pos, neg = 0.0, 0.0
    for idx, tok in enumerate(tokens):
        negated = any(w in _NEGATIONS for w in tokens[max(0, idx - 3) : idx])
        if tok in _POS_CUES:
            if negated:
                neg += 1.0
            else:
                pos += 1.0
        elif tok in _NEG_CUES:
            if negated:
                pos += 0.75
            else:
                neg += 1.0

    # Special semantic override: "capacity growth outpacing demand" is negative pricing/demand balance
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
    # If introduced by "partially offset by [neutral/positive-noun disruption]", ensure opposing effect is respected
    if preceded_by_offset_by and neg > 0:
        return -1
    return raw_dir


def _evaluate_pattern_in_sentence(
    sentence: str,
    pattern: re.Pattern[str],
    default_neg: bool = False,
) -> tuple[float, int]:
    """Return `(confidence_score, direction)` in `[0, 1] x {-1, 0, +1}` for `pattern` on `sentence`."""
    matches = list(pattern.finditer(sentence))
    if not matches:
        return 0.0, 0

    clauses = _split_into_contrast_clauses(sentence)
    m0 = matches[0]
    chosen_clause = sentence
    chosen_offset_flag = False
    for c_start, c_end, c_txt, off_flag in clauses:
        if c_start <= m0.start() < c_end:
            chosen_clause = c_txt
            chosen_offset_flag = off_flag
            break

    direction = _clause_polarity(chosen_clause, preceded_by_offset_by=chosen_offset_flag, default_neg=default_neg)
    if direction == 0:
        # Fall back to whole-sentence polarity if the local clause only named the noun ("due to end-market demand")
        direction = _clause_polarity(sentence, preceded_by_offset_by=False, default_neg=default_neg)

    conf = min(0.95, 0.72 + 0.10 * (len(matches) - 1) + (0.08 if direction != 0 else 0.0))
    return round(conf, 4), direction


def score_window_dictionary_v2(window: EvidenceWindow) -> WindowAttributionScore:
    """Score a single eligible `EvidenceWindow` for `(D, C, F)` and `Other` sub-flags."""
    s = window.center_sentence
    d_prob, d_dir = _evaluate_pattern_in_sentence(s, D_SHARED_DEMAND_RE, default_neg=False)
    c_prob, c_dir = _evaluate_pattern_in_sentence(s, C_COMPETITION_RE, default_neg=False)
    f_prob, f_dir = _evaluate_pattern_in_sentence(s, F_FIRM_SPECIFIC_RE, default_neg=True)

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
    )


def extract_release_attribution_dictionary_v2(
    prose_narrative: str | None,
    *,
    cik: str = "",
    accession_number: str = "",
    headline_yoy_growth_pp: float | None = None,
    entity_name: str = "",
    ticker: str = "",
    peer_gazetteer: UniverseEntityGazetteer | None = None,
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
        peer_gazetteer=peer_gazetteer,
        mask_numbers=True,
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
