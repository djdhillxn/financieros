"""Zero-LLM Domain Phrase & Polarity Rule Extractor for DEACS Channels (`M5_dict` Baseline).

Provides a fast, transparent, zero-GPU rule-based attribution benchmark across the exact same
7 DEACS economic channels (`c1..c7`) used by `ChronoBERT`. Feeding `M5_dict` scores into the
identical economic transfer gate isolates:
  1. Whether structured economic channel rules outperform generic sentiment (`M5_dict` vs `M4`/`M3`),
  2. How much value context-sensitive `Qwen2.5-32B -> ChronoBERT-{Y-1}` distillation adds beyond
     deterministic phrase matching (`M5_core` / `M5_full` vs `M5_dict`).
"""

from __future__ import annotations

import math
import re

from earnings_readthrough.deacs_schema import DEACS_CHANNELS
from earnings_readthrough.nlp.sentiment_lm import strip_non_gaap_methodology_tail

_WORD_TOKEN_RE = re.compile(r"\b[a-z0-9][a-z0-9\-']*\b")

CHANNEL_RULE_PATTERNS: dict[str, re.Pattern[str]] = {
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


def _score_sentence_polarity(sentence: str) -> float:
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


def score_dictionary_deacs_channels(prose_text: str | None) -> list[float]:
    """Return 7 signed DEACS channel scores in `[-1.0, +1.0]` using deterministic phrase rules."""
    if not prose_text:
        return [0.0] * len(DEACS_CHANNELS)

    window = strip_non_gaap_methodology_tail(prose_text)[:18000]
    raw_segments = re.split(r"(?<=[\.\!\?])\s+|\n+", window)

    hit_polarities: dict[str, list[float]] = {c: [] for c in DEACS_CHANNELS}

    for seg in raw_segments:
        s = seg.strip()
        if len(s) < 25 or len(s) > 500:
            continue
        low = s.lower()
        if "forward-looking statements" in low or "safe harbor" in low or "private securities litigation" in low:
            continue

        sent_pol: float | None = None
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

    scores: list[float] = []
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


def score_dictionary_deacs_map(prose_text: str | None) -> dict[str, float]:
    """Return dictionary mapping `dict_{channel}_score` -> float in `[-1.0, +1.0]`."""
    vec = score_dictionary_deacs_channels(prose_text)
    return {f"dict_{c}_score": vec[idx] for idx, c in enumerate(DEACS_CHANNELS)}
