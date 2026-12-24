"""Pre-2022 Loughran-McDonald Financial Sentiment & Uncertainty Baseline Features (`Model A` Control).

Implements Proposal Page 7 ('Tone is the net positive word share using a pre-2022 Loughran-McDonald list')
and Loughran & McDonald (2011, Journal of Finance, Section II.B):
  1. Strips trailing `'Non-GAAP Financial Measures'` / `'Use of Non-GAAP Financial Information'`
     accounting-definition appendices before scoring tone so boilerplate lists of excluded charges
     (`impairment, litigation, restructuring, amortization, loss`) do not artificially invert the
     sentiment of strong earnings releases (e.g., Stryker & Abbott Q2 2024).
  2. Applies Loughran & McDonald's 3-word simple negation rule (`no, not, none, neither, never,
     nobody, without` within 3 preceding tokens in the same clause) so negated positive words are
     not counted as positive and negated non-event disruptions (`'no disruptions'`) are not counted
     as negative.
"""

from __future__ import annotations

import re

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


def strip_non_gaap_methodology_tail(text: str, min_offset: int = 120) -> str:
    """Trim trailing Non-GAAP accounting methodology / reconciliation appendices from narrative prose."""
    if not text:
        return ""
    for m in NON_GAAP_APPENDIX_HEADER_RE.finditer(text):
        if m.start() < min_offset:
            continue
        return text[: m.start()].rstrip()
    return text


def score_loughran_mcdonald_sentiment(
    text: str | None,
    *,
    strip_non_gaap_appendix: bool = True,
) -> dict[str, float]:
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
