"""Loughran-McDonald Financial Sentiment & Uncertainty Baseline Features (`M4` Control).

Provides fast, deterministic financial dictionary tone and uncertainty scoring on press-release
narratives so `M4` rigorously tests whether ordinary corporate sentiment explains cross-firm
spillovers before `M5` introduces structured causal economic attributions.
"""

from __future__ import annotations

import re

WORD_RE = re.compile(r"\b[a-z]{3,24}\b")

# Core high-frequency financial domain lexicon following Loughran & McDonald (2011, JF)
LM_POSITIVE_WORDS = frozenset(
    {
        "able", "achieve", "achieved", "achievement", "achievements", "achieving", "advance",
        "advanced", "advancing", "advantage", "advantaged", "advantages", "beneficial", "benefit",
        "benefited", "benefiting", "benefits", "best", "better", "bolster", "bolstered", "boom",
        "booming", "boost", "boosted", "breakthrough", "collaborative", "confident", "constructive",
        "creative", "deliver", "delivered", "delivering", "distinctive", "efficiency", "efficient",
        "efficiently", "empower", "enable", "enabled", "enhance", "enhanced", "enhancement",
        "enhancing", "enjoy", "enjoyed", "exceptional", "exceptionally", "exciting", "exceed",
        "exceeded", "exceeding", "exceeds", "excellence", "excellent", "exclusive", "favorable",
        "favorably", "gain", "gained", "gaining", "gains", "good", "great", "greater", "greatest",
        "helpful", "highest", "improve", "improved", "improvement", "improvements", "improving",
        "impress", "impressed", "impressive", "innovate", "innovation", "innovations", "innovative",
        "leader", "leadership", "leading", "lucrative", "momentum", "opportunities", "opportunity",
        "optimism", "optimistic", "outperform", "outperformed", "outperforming", "pleased",
        "positive", "positively", "premier", "proactive", "proficiencies", "profitability",
        "profitable", "progress", "progressed", "progressing", "prosperous", "rebound", "rebounded",
        "receptive", "regain", "regained", "resilient", "resilience", "reward", "rewarding",
        "smooth", "smoothly", "solid", "solve", "solved", "spectacular", "stabilize", "stabilized",
        "stability", "strength", "strengthen", "strengthened", "strengthening", "strengths",
        "strong", "stronger", "strongest", "strongly", "succeed", "succeeded", "succeeding",
        "success", "successes", "successful", "successfully", "superior", "surpass", "surpassed",
        "surpassing", "transparency", "tremendous", "unmatched", "upturn", "valuable", "win",
        "winner", "winning", "wins",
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


def score_loughran_mcdonald_sentiment(text: str | None) -> dict[str, float]:
    """Compute net financial sentiment, negativity, and uncertainty proportions (scaled x100)."""
    if not text:
        return {"lm_net_sentiment": 0.0, "lm_neg_pct": 0.0, "lm_unc_pct": 0.0}
    words = WORD_RE.findall(text.lower()[:20000])
    denom = len(words) + 25.0
    pos = sum(1 for w in words if w in LM_POSITIVE_WORDS)
    neg = sum(1 for w in words if w in LM_NEGATIVE_WORDS)
    unc = sum(1 for w in words if w in LM_UNCERTAINTY_WORDS)
    return {
        "lm_net_sentiment": round(100.0 * (pos - neg) / denom, 4),
        "lm_neg_pct": round(100.0 * neg / denom, 4),
        "lm_unc_pct": round(100.0 * unc / denom, 4),
    }
