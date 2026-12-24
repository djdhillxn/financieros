"""Strictly Cumulative, Jointly Refitted V2 Revision Ladder (`Z -> P -> O -> N -> N_GBT -> A -> G`).

Implements the decisive experiment from `Learning to Read Across Firms` (Proposal Pages 7-10):
  - `b(target) = g(target, q-1)` frozen before the season; `s = g(source, q) - b(source)`,
    `r = g(target, q) - b(target)`, and final forecast `g_hat = b(target) + r_hat`.
  - Continuous inputs (including `log1p_sentence_count`) are winsorized at training-fold
    percentiles 1 and 99 BEFORE forming derived nonlinear or interaction products (`|s|`,
    `s * cosine`, `s * tone`, `s * D`, `s * C`, `s * length`, `s * has_evidence`), with
    explicit missing/withdrawn indicators + training-median imputation for optional gaps.
  - Enforces explicit quarterly USD sales guidance preference + `withdrawn_prior_guidance`
    and `missing_own_lag_history` flags (removing collinear `has + missing == 1` duplicates).
  - Refits once per calendar quarter at the quarter-end `23:59:59 ET` freeze boundary
    (`min(quarter_end_et(cal_q), earliest_tau_et)`), admitting only earlier-quarter rows
    whose target outcome was revealed on or before the freeze timestamp.
  - Uses a 5.0 pp mean-loss ridge Huber regression with a SINGLE common penalty
    `lambda* in {0.001, 0.01, 0.1, 1.0}` selected on `Model A` validation MAE (`2020-2021`).
  - Includes a fixed-depth-3 Huber Gradient Boosted Tree challenger (`N_GBT`) on exact
    `Model N` features using Friedman (2001, Eq. 34) exact Huber leaf M-estimation in pure
    Python (or consistent 8-leaf depth-3 LightGBM Huber trees when installed).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
import math
import re
import statistics
from typing import Any

from earnings_readthrough.eval.metrics import evaluate_model_ladder, filter_evaluation_slice
from earnings_readthrough.models.linear_huber import RegularizedHuberModel
from earnings_readthrough.nlp.dictionary_attribution import extract_release_attribution_dictionary_v2
from earnings_readthrough.nlp.sentiment_lm import score_loughran_mcdonald_sentiment
from earnings_readthrough.pit_clock import NY_TZ, end_of_day_et

O_FEATURE_NAMES: tuple[str, ...] = (
    "y_lag1_pp",
    "y_lag2_pp",
    "y_lag3_pp",
    "y_lag4_pp",
    "missing_own_lag_history",
    "log_prior_year_rev",
    "days_since_quarter_close",
    "is_q2",
    "is_q3",
    "is_q4",
    "is_sic36",
    "is_sic37",
    "is_sic38",
    "missing_prior_guidance",
    "withdrawn_prior_guidance",
    "prior_guidance_diff_from_b_pp",
    "prior_guidance_width_pp",
)

N_EXTRA_FEATURE_NAMES: tuple[str, ...] = (
    "source_b_pp",
    "source_s_pp",
    "abs_source_s_pp",
    "source_log_prior_rev",
    "source_cosine",
    "source_s_x_cosine",
    "other_early_sic2_count",
    "has_other_early_sic2",
    "other_early_sic2_median_s_pp",
)

A_EXTRA_FEATURE_NAMES: tuple[str, ...] = (
    "D_score",
    "C_score",
    "F_score",
    "has_any_driver_evidence",
    "has_offsetting_driver",
    "commentary_basis_differs",
    "log1p_sentence_count",
    "lm_net_tone",
    "source_s_x_lm_net_tone",
)

G_CAPACITY_EXTRA_NAMES: tuple[str, ...] = (
    "source_s_x_log1p_sentences",
    "source_s_x_has_evidence",
)

N_FEATURE_NAMES: tuple[str, ...] = O_FEATURE_NAMES + N_EXTRA_FEATURE_NAMES
A_FEATURE_NAMES: tuple[str, ...] = N_FEATURE_NAMES + A_EXTRA_FEATURE_NAMES

CONTINUOUS_RAW_KEYS: tuple[str, ...] = (
    "y_lag1_pp",
    "y_lag2_pp",
    "y_lag3_pp",
    "y_lag4_pp",
    "log_prior_year_rev",
    "days_since_quarter_close",
    "prior_guidance_diff_raw",
    "prior_guidance_width_raw",
    "primary_source_b_pp",
    "primary_source_surprise_pp",
    "primary_source_log_prior_rev",
    "other_early_sic2_median_raw",
    "log1p_sentence_count",
    "lm_net_tone",
)

_CAL_QUARTER_RE = re.compile(r"^(\d{4})Q([1-4])$")


def _opt_float(val: Any) -> float | None:
    """Safely parse an optional numeric value without raising TypeError on None or propagating NaN."""
    if val is None or val == "":
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(fv) or math.isinf(fv):
        return None
    return fv


def _resolve_active_usd_guidance(row: dict[str, Any]) -> bool:
    """Enforce Proposal Page 7 explicit quarterly USD sales guidance preference when flagged on `row`."""
    if "has_prior_usd_guidance" in row and row["has_prior_usd_guidance"] is not None:
        return int(row["has_prior_usd_guidance"]) == 1
    return int(row.get("has_prior_guidance", 0) or 0) == 1


def _resolve_fiscal_quarter_tag(row: dict[str, Any]) -> str:
    """Normalize `fiscal_quarter_hint` (`'Q1'..'Q4'`) with safe fallback to `calendar_quarter[-2:]`."""
    raw_fq = str(row.get("fiscal_quarter_hint") or "").strip().upper()
    if raw_fq in {"Q1", "Q2", "Q3", "Q4"}:
        return raw_fq
    if len(raw_fq) >= 2 and raw_fq[-2:] in {"Q1", "Q2", "Q3", "Q4"}:
        return raw_fq[-2:]
    cal_q = str(row.get("calendar_quarter") or "").strip().upper()
    if len(cal_q) >= 2 and cal_q[-2:] in {"Q1", "Q2", "Q3", "Q4"}:
        return cal_q[-2:]
    return "Q1"


def parse_timestamp_or_date_et(raw_val: Any, *, default_end_of_day: bool = False) -> datetime:
    """Parse an ISO-8601 timestamp or `YYYY-MM-DD` date string into a timezone-aware US/Eastern datetime."""
    s = str(raw_val or "").strip()
    if not s:
        raise ValueError("Empty timestamp string.")
    if len(s) == 10 and s[4] == "-" and s[7] == "-":
        d = date.fromisoformat(s)
        if default_end_of_day:
            return end_of_day_et(d)
        return datetime(d.year, d.month, d.day, 0, 0, 0, tzinfo=NY_TZ)
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=NY_TZ)
    return dt.astimezone(NY_TZ)


def calendar_quarter_end_et(cal_q: str) -> datetime | None:
    """Return `23:59:59 ET` on the last calendar day of `YYYYQ[1-4]` (`03-31`, `06-30`, `09-30`, `12-31`)."""
    m = _CAL_QUARTER_RE.match(str(cal_q).strip().upper())
    if not m:
        return None
    yr = int(m.group(1))
    q = int(m.group(2))
    md = {1: (3, 31), 2: (6, 30), 3: (9, 30), 4: (12, 31)}[q]
    return end_of_day_et(date(yr, md[0], md[1]))


def compute_quarter_end_training_cutoff_et(
    cal_q: str,
    cur_rows: list[dict[str, Any]],
) -> tuple[datetime, datetime]:
    """Return `(quarter_freeze_cutoff_et, earliest_tau_et)` for walk-forward quarterly refits (Proposal Pages 4 & 10).

    Freezes training data at `min(quarter_end_et(cal_q), earliest_tau_et)` so the quarterly refit is
    100% determined at `23:59:59 ET` on the quarter's closing day (invariant to intra-quarter reporting
    dates and industry subsetting) while strictly preceding every forecast cutoff `tau` in `cur_rows`.
    """
    taus = [
        parse_timestamp_or_date_et(r["forecast_tau_et"], default_end_of_day=True)
        for r in cur_rows
        if r.get("forecast_tau_et")
    ]
    if not taus:
        q_end = calendar_quarter_end_et(cal_q) or datetime(1970, 1, 1, tzinfo=NY_TZ)
        return q_end, q_end
    earliest_tau_et = min(taus)
    q_end_et = calendar_quarter_end_et(cal_q)
    if q_end_et is not None:
        return min(q_end_et, earliest_tau_et), earliest_tau_et
    return earliest_tau_et, earliest_tau_et


def is_training_row_revealed_by_quarter_freeze(
    hist_row: dict[str, Any],
    cal_q: str,
    quarter_freeze_cutoff_et: datetime,
    earliest_tau_et: datetime,
) -> bool:
    """True iff `hist_row` belongs to an earlier quarter and its target outcome was public by the freeze cutoff."""
    hr_q = str(hist_row.get("calendar_quarter") or "")
    if hr_q and cal_q and hr_q >= cal_q:
        return False
    rev_raw = hist_row.get("target_earliest_reveal_et")
    if not rev_raw:
        return False
    rev_et = parse_timestamp_or_date_et(rev_raw, default_end_of_day=False)
    return (rev_et <= quarter_freeze_cutoff_et) and (rev_et < earliest_tau_et)


def _empirical_quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = min(max(q, 0.0), 1.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


@dataclass
class TrainingFoldPreprocessor:
    """Winsorizes continuous inputs at training `[q_low, q_high]` BEFORE forming products,
    and imputes optional gaps using training-fold medians + binary missing/withdrawn indicators.
    """

    q_low: float = 0.01
    q_high: float = 0.99
    bounds_: dict[str, tuple[float, float]] | None = None
    medians_: dict[str, float] | None = None

    @staticmethod
    def _extract_raw_continuous(row: dict[str, Any]) -> dict[str, float | None]:
        has_g = _resolve_active_usd_guidance(row)
        b_fb = _opt_float(row.get("b_target_pp"))
        if b_fb is None:
            b_fb = _opt_float(row.get("y_lag1_pp")) or 0.0
        g_yoy = _opt_float(row.get("prior_guidance_yoy_pp"))
        g_wid_val = _opt_float(row.get("prior_guidance_width_pp"))
        g_diff = (g_yoy - b_fb) if (has_g and g_yoy is not None) else None
        g_wid = g_wid_val if (has_g and g_wid_val is not None) else None

        oth_cnt = int(row.get("other_early_sic2_count") or 0)
        oth_med_raw = _opt_float(row.get("other_early_sic2_median_surprise_pp"))
        oth_med = oth_med_raw if (oth_cnt > 0 and oth_med_raw is not None) else None

        doc_missing = bool(int(row.get("source_document_missing") or 0))
        raw_sents = row.get("source_total_sentences")
        if doc_missing or raw_sents is None:
            log_sents: float | None = None
        else:
            sc_int = max(int(raw_sents), 0)
            log_sents = math.log1p(sc_int) if sc_int > 0 else None

        log_rev = _opt_float(row.get("log_prior_year_rev"))
        if log_rev is None:
            log_rev = _opt_float(row.get("log_ttm_rev"))

        return {
            "y_lag1_pp": _opt_float(row.get("y_lag1_pp")),
            "y_lag2_pp": _opt_float(row.get("y_lag2_pp")),
            "y_lag3_pp": _opt_float(row.get("y_lag3_pp")),
            "y_lag4_pp": _opt_float(row.get("y_lag4_pp")),
            "log_prior_year_rev": log_rev,
            "days_since_quarter_close": _opt_float(row.get("days_since_quarter_close")),
            "prior_guidance_diff_raw": g_diff,
            "prior_guidance_width_raw": g_wid,
            "primary_source_b_pp": _opt_float(row.get("primary_source_b_pp")),
            "primary_source_surprise_pp": _opt_float(row.get("primary_source_surprise_pp")),
            "primary_source_log_prior_rev": _opt_float(row.get("primary_source_log_prior_rev")),
            "other_early_sic2_median_raw": oth_med,
            "log1p_sentence_count": log_sents,
            "lm_net_tone": _opt_float(row.get("source_lm_net_tone")),
        }

    def fit(self, train_rows: list[dict[str, Any]]) -> TrainingFoldPreprocessor:
        buckets: dict[str, list[float]] = {k: [] for k in CONTINUOUS_RAW_KEYS}
        for r in train_rows:
            raw_m = self._extract_raw_continuous(r)
            for k, val in raw_m.items():
                if val is not None and not math.isnan(val):
                    buckets[k].append(float(val))

        default_medians: dict[str, float] = {
            "log_prior_year_rev": 18.0,
            "primary_source_log_prior_rev": 18.0,
            "days_since_quarter_close": 20.0,
            "log1p_sentence_count": math.log1p(10.0),
        }
        bounds: dict[str, tuple[float, float]] = {}
        meds: dict[str, float] = {}
        for k in CONTINUOUS_RAW_KEYS:
            vals = sorted(buckets[k])
            if not vals:
                bounds[k] = (-100.0, 100.0)
                meds[k] = default_medians.get(k, 0.0)
            else:
                lo = _empirical_quantile(vals, self.q_low)
                hi = _empirical_quantile(vals, self.q_high)
                bounds[k] = (lo, max(hi, lo))
                meds[k] = float(statistics.median(vals))
        self.bounds_ = bounds
        self.medians_ = meds
        return self

    def _cap_and_fill(self, key: str, val: float | None) -> float:
        assert self.bounds_ is not None and self.medians_ is not None
        v = self.medians_[key] if (val is None or math.isnan(val)) else float(val)
        lo, hi = self.bounds_[key]
        return min(max(v, lo), hi)

    def build_model_vectors(
        self,
        row: dict[str, Any],
        *,
        active_interactions: tuple[str, ...] = ("D", "C"),
        override_source_s_pp: float | None = None,
        override_dcf: tuple[float, float, float] | None = None,
    ) -> dict[str, list[float]]:
        """Build strictly nested feature vectors `O subset N subset A subset {G, G_dict, G_capacity}`."""
        raw_m = self._extract_raw_continuous(row)
        if override_source_s_pp is not None:
            raw_m["primary_source_surprise_pp"] = float(override_source_s_pp)

        miss_own_lags = (
            1.0
            if any(raw_m[k] is None for k in ("y_lag2_pp", "y_lag3_pp", "y_lag4_pp"))
            else 0.0
        )
        y1 = self._cap_and_fill("y_lag1_pp", raw_m["y_lag1_pp"])
        y2 = self._cap_and_fill("y_lag2_pp", raw_m["y_lag2_pp"])
        y3 = self._cap_and_fill("y_lag3_pp", raw_m["y_lag3_pp"])
        y4 = self._cap_and_fill("y_lag4_pp", raw_m["y_lag4_pp"])
        log_r_i = self._cap_and_fill("log_prior_year_rev", raw_m["log_prior_year_rev"])
        days_c = self._cap_and_fill("days_since_quarter_close", raw_m["days_since_quarter_close"])

        fq = _resolve_fiscal_quarter_tag(row)
        sic_raw = row.get("sic2")
        sic2 = int(sic_raw) if sic_raw is not None else (int(row.get("sic") or 0) // 100)

        has_g = _resolve_active_usd_guidance(row)
        miss_g = 0.0 if has_g else 1.0
        withdrawn_g = 1.0 if int(row.get("prior_guidance_withdrawn") or 0) == 1 else 0.0
        g_diff = self._cap_and_fill("prior_guidance_diff_raw", raw_m["prior_guidance_diff_raw"])
        g_wid = self._cap_and_fill("prior_guidance_width_raw", raw_m["prior_guidance_width_raw"])

        x_o = [
            y1,
            y2,
            y3,
            y4,
            miss_own_lags,
            log_r_i,
            days_c,
            1.0 if fq == "Q2" else 0.0,
            1.0 if fq == "Q3" else 0.0,
            1.0 if fq == "Q4" else 0.0,
            1.0 if sic2 == 36 else 0.0,
            1.0 if sic2 == 37 else 0.0,
            1.0 if sic2 == 38 else 0.0,
            miss_g,
            withdrawn_g,
            g_diff,
            g_wid,
        ]

        src_b = self._cap_and_fill("primary_source_b_pp", raw_m["primary_source_b_pp"])
        src_s = self._cap_and_fill("primary_source_surprise_pp", raw_m["primary_source_surprise_pp"])
        src_log_r = self._cap_and_fill("primary_source_log_prior_rev", raw_m["primary_source_log_prior_rev"])
        cos_ij = min(max(float(row.get("primary_source_cosine") or 0.0), 0.0), 1.0)
        oth_cnt = float(max(int(row.get("other_early_sic2_count") or 0), 0))
        has_oth = 1.0 if oth_cnt > 0 else 0.0
        oth_med_s = self._cap_and_fill("other_early_sic2_median_raw", raw_m["other_early_sic2_median_raw"])

        # Products formed strictly AFTER capping continuous inputs at training p01/p99!
        x_n = x_o + [
            src_b,
            src_s,
            abs(src_s),
            src_log_r,
            cos_ij,
            src_s * cos_ij,
            math.log1p(oth_cnt),
            has_oth,
            oth_med_s,
        ]

        if override_dcf is not None:
            d_sc, c_sc, f_sc = float(override_dcf[0]), float(override_dcf[1]), float(override_dcf[2])
            has_ev = 1.0 if (d_sc + c_sc + f_sc) > 0.0 else 0.0
            has_ev_dict = has_ev
        else:
            d_sc = min(max(float(row.get("source_D_score") or 0.0), 0.0), 1.0)
            c_sc = min(max(float(row.get("source_C_score") or 0.0), 0.0), 1.0)
            f_sc = min(max(float(row.get("source_F_score") or 0.0), 0.0), 1.0)
            has_ev = (
                1.0
                if int(row.get("source_has_any_driver_evidence", int((d_sc + c_sc + f_sc) > 0)) or 0) > 0
                else 0.0
            )
            d_dict_tmp = min(max(float(row.get("source_dict_D_score", d_sc) or 0.0), 0.0), 1.0)
            c_dict_tmp = min(max(float(row.get("source_dict_C_score", c_sc) or 0.0), 0.0), 1.0)
            f_dict_tmp = min(max(float(row.get("source_dict_F_score", f_sc) or 0.0), 0.0), 1.0)
            has_ev_dict = (
                1.0
                if int(
                    row.get(
                        "source_dict_has_any_driver_evidence",
                        int((d_dict_tmp + c_dict_tmp + f_dict_tmp) > 0),
                    )
                    or 0
                )
                > 0
                else 0.0
            )

        d_dict = min(max(float(row.get("source_dict_D_score", d_sc) or 0.0), 0.0), 1.0)
        c_dict = min(max(float(row.get("source_dict_C_score", c_sc) or 0.0), 0.0), 1.0)
        f_dict = min(max(float(row.get("source_dict_F_score", f_sc) or 0.0), 0.0), 1.0)
        if override_dcf is not None:
            d_dict, c_dict, f_dict = d_sc, c_sc, f_sc

        has_off = 1.0 if int(row.get("source_has_offsetting_driver") or 0) > 0 else 0.0
        # Pure dictionary offsetting flag for A_dict / G_dict (zero FinBERT neural leakage!)
        if "source_dict_has_offsetting_driver" in row and row["source_dict_has_offsetting_driver"] is not None:
            has_off_dict = 1.0 if int(row["source_dict_has_offsetting_driver"]) > 0 else 0.0
        else:
            has_off_dict = has_off

        basis_diff = 1.0 if int(row.get("primary_source_basis_differs") or 0) > 0 else 0.0
        log_sents = self._cap_and_fill("log1p_sentence_count", raw_m["log1p_sentence_count"])
        tone = self._cap_and_fill("lm_net_tone", raw_m["lm_net_tone"])

        x_a = x_n + [
            d_sc,
            c_sc,
            f_sc,
            has_ev,
            has_off,
            basis_diff,
            log_sents,
            tone,
            src_s * tone,
        ]

        x_a_dict = x_n + [
            d_dict,
            c_dict,
            f_dict,
            has_ev_dict,
            has_off_dict,
            basis_diff,
            log_sents,
            tone,
            src_s * tone,
        ]

        g_extra: list[float] = []
        g_dict_extra: list[float] = []
        if "D" in active_interactions:
            g_extra.append(src_s * d_sc)
            g_dict_extra.append(src_s * d_dict)
        if "C" in active_interactions:
            g_extra.append(src_s * c_sc)
            g_dict_extra.append(src_s * c_dict)

        x_g = x_a + g_extra
        x_g_dict = x_a_dict + g_dict_extra
        x_g_cap = x_a + [src_s * log_sents, src_s * has_ev]

        return {
            "o": x_o,
            "n": x_n,
            "a": x_a,
            "a_dict": x_a_dict,
            "g": x_g,
            "g_dict": x_g_dict,
            "g_capacity": x_g_cap,
        }


@dataclass
class _Depth3TreeNode:
    is_leaf: bool
    value: float = 0.0
    feat_idx: int = 0
    threshold: float = 0.0
    left: _Depth3TreeNode | None = None
    right: _Depth3TreeNode | None = None

    def predict_one(self, x_row: list[float]) -> float:
        if self.is_leaf or self.left is None or self.right is None:
            return self.value
        if x_row[self.feat_idx] <= self.threshold:
            return self.left.predict_one(x_row)
        return self.right.predict_one(x_row)


def _friedman_huber_leaf_value(
    leaf_resids: list[float],
    delta: float,
    leaf_l2_reg: float = 1.0,
) -> float:
    """Friedman (2001, Annals of Statistics, Eq. 34) exact M-TreeBoost Huber terminal leaf update.

    Computes the leaf residual median `r_med = median(r_i)` and shifts by the mean clipped
    deviation around `r_med` (shrunk smoothly by `|R| / (|R| + leaf_l2_reg)`):
      `gamma = (m / (m + lambda_leaf)) * (r_med + (1/m) * sum(clip(r_i - r_med, -delta, +delta)))`.
    Recovers exact OLS leaf means in the quadratic core while resisting extreme outliers without
    artificially truncating large clean nonlinear shifts at +/- delta.
    """
    m = len(leaf_resids)
    if m == 0:
        return 0.0
    r_med = float(statistics.median(leaf_resids))
    clipped_shift = sum(min(max(r - r_med, -delta), delta) for r in leaf_resids) / m
    shrink = m / (m + max(leaf_l2_reg, 0.0))
    return shrink * (r_med + clipped_shift)


@dataclass
class PureDepth3HuberGBT:
    """Shallow fixed-depth-3 Huber Gradient Boosted Trees (Challenge 02 Nonlinear Benchmark).

    Uses LightGBM (`objective="huber"`, `max_depth=3`, `num_leaves=8`) consistently across folds
    when installed and `use_lightgbm_if_available=True`, or Friedman (2001, Eq. 34) exact
    Huber leaf M-TreeBoost over 19 empirical quantile split candidates in pure Python.
    """

    n_estimators: int = 50
    learning_rate: float = 0.06
    max_depth: int = 3
    min_leaf_samples: int = 8
    huber_delta: float = 5.0
    leaf_l2_reg: float = 1.0
    use_lightgbm_if_available: bool = True
    base_value_: float = 0.0
    trees_: list[_Depth3TreeNode] | None = None
    _lgbm_model: Any = None

    def fit(self, x_rows: list[list[float]], y_vals: list[float]) -> PureDepth3HuberGBT:
        n = len(y_vals)
        if n == 0:
            self.base_value_ = 0.0
            self.trees_ = []
            return self

        eff_min_child = max(2, min(self.min_leaf_samples, n // 4))
        if self.use_lightgbm_if_available and n >= 2 * max(5, eff_min_child):
            try:
                import lightgbm as lgb  # type: ignore[import-not-found]
                import numpy as np  # type: ignore[import-not-found]

                mdl = lgb.LGBMRegressor(
                    objective="huber",
                    alpha=self.huber_delta,
                    max_depth=self.max_depth,
                    num_leaves=min(2 ** self.max_depth, 8),
                    n_estimators=self.n_estimators,
                    learning_rate=self.learning_rate,
                    min_child_samples=max(5, eff_min_child),
                    reg_lambda=self.leaf_l2_reg,
                    subsample=0.85,
                    subsample_freq=1,
                    colsample_bytree=0.85,
                    random_state=42,
                    verbose=-1,
                )
                mdl.fit(np.asarray(x_rows, dtype=np.float64), np.asarray(y_vals, dtype=np.float64))
                self._lgbm_model = mdl
                return self
            except Exception:
                self._lgbm_model = None

        self._lgbm_model = None
        self.base_value_ = _friedman_huber_leaf_value(list(y_vals), self.huber_delta, leaf_l2_reg=0.0)
        preds = [self.base_value_] * n
        p = len(x_rows[0]) if x_rows else 0
        min_leaf = eff_min_child
        delta = self.huber_delta

        # Precompute up to 19 candidate split thresholds per feature (5th..95th percentiles)
        cand_splits: list[list[float]] = []
        for j in range(p):
            col_sorted = sorted({x_rows[i][j] for i in range(n)})
            if len(col_sorted) <= 19:
                cand_splits.append([(col_sorted[k] + col_sorted[k + 1]) * 0.5 for k in range(len(col_sorted) - 1)])
            else:
                q_cuts = [_empirical_quantile(col_sorted, q / 20.0) for q in range(1, 20)]
                dedup_cuts: list[float] = []
                for c_val in q_cuts:
                    if not dedup_cuts or c_val > dedup_cuts[-1] + 1e-12:
                        dedup_cuts.append(c_val)
                cand_splits.append(dedup_cuts)

        def _build_node(indices: list[int], resids: list[float], grads: list[float], depth: int) -> _Depth3TreeNode:
            m = len(indices)
            leaf_val = _friedman_huber_leaf_value(
                [resids[i] for i in indices], delta=delta, leaf_l2_reg=self.leaf_l2_reg
            )
            if depth >= self.max_depth or m < 2 * min_leaf or p == 0:
                return _Depth3TreeNode(is_leaf=True, value=leaf_val)

            total_g = sum(grads[i] for i in indices)
            base_gain = (total_g * total_g) / m
            best_gain = 0.0
            best_feat = -1
            best_thr = 0.0
            best_left: list[int] = []
            best_right: list[int] = []

            for j in range(p):
                for thr in cand_splits[j]:
                    l_idx = [i for i in indices if x_rows[i][j] <= thr]
                    m_l = len(l_idx)
                    m_r = m - m_l
                    if m_l < min_leaf or m_r < min_leaf:
                        continue
                    g_l = sum(grads[i] for i in l_idx)
                    g_r = total_g - g_l
                    gain = (g_l * g_l) / m_l + (g_r * g_r) / m_r - base_gain
                    if gain > best_gain + 1e-9:
                        best_gain = gain
                        best_feat = j
                        best_thr = thr
                        best_left = l_idx
                        best_right = [i for i in indices if x_rows[i][j] > thr]

            if best_feat < 0:
                return _Depth3TreeNode(is_leaf=True, value=leaf_val)

            return _Depth3TreeNode(
                is_leaf=False,
                feat_idx=best_feat,
                threshold=best_thr,
                left=_build_node(best_left, resids, grads, depth + 1),
                right=_build_node(best_right, resids, grads, depth + 1),
            )

        all_idx = list(range(n))
        trees: list[_Depth3TreeNode] = []
        for _ in range(self.n_estimators):
            resids = [y_vals[i] - preds[i] for i in range(n)]
            grads = [min(max(resids[i], -delta), delta) for i in range(n)]
            tree = _build_node(all_idx, resids, grads, 0)
            trees.append(tree)
            for i in range(n):
                preds[i] += self.learning_rate * tree.predict_one(x_rows[i])
        self.trees_ = trees
        return self

    def predict(self, x_rows: list[list[float]]) -> list[float]:
        if not x_rows:
            return []
        if self._lgbm_model is not None:
            import numpy as np  # type: ignore[import-not-found]

            return self._lgbm_model.predict(np.asarray(x_rows, dtype=np.float64)).tolist()
        trees = self.trees_ or []
        out: list[float] = []
        for row in x_rows:
            val = self.base_value_ + self.learning_rate * sum(t.predict_one(row) for t in trees)
            out.append(val)
        return out


def attach_v2_attribution_signals_to_panel(
    panel_rows: list[dict[str, Any]],
    v2_nlp_by_accession: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Attach source `D, C, F` (plus isolated `dict_*` flags), tone, sentence count, and spans onto each target row."""
    enriched: list[dict[str, Any]] = []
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


@dataclass(frozen=True)
class V2ValidationHyperparams:
    common_l2_penalty: float
    gbt_n_estimators: int
    active_interactions: tuple[str, ...]
    validation_audit: dict[str, Any]


def run_quarterly_revision_ladder(
    enriched_rows: list[dict[str, Any]],
    *,
    common_l2_penalty: float = 0.1,
    huber_delta_pp: float = 5.0,
    winsorize_quantiles: tuple[float, float] = (0.01, 0.99),
    active_interactions: tuple[str, ...] = ("D", "C"),
    gbt_n_estimators: int = 50,
    include_n_gbt: bool = True,
    min_warmup_quarters: int = 4,
    min_train_rows: int = 12,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fit `Z -> P -> O -> N -> N_GBT -> A -> G_capacity -> G_dict -> G` once per calendar quarter."""
    by_q: dict[str, list[dict[str, Any]]] = {}
    for r in enriched_rows:
        by_q.setdefault(str(r["calendar_quarter"]), []).append(r)
    ordered_qs = sorted(by_q.keys())
    warmup_qs = set(ordered_qs[:min_warmup_quarters])

    g_extra_names = tuple(f"source_s_x_{lbl}" for lbl in active_interactions)
    g_feature_names = A_FEATURE_NAMES + g_extra_names
    g_cap_feature_names = A_FEATURE_NAMES + G_CAPACITY_EXTRA_NAMES

    scored_rows: list[dict[str, Any]] = []
    history_pool: list[dict[str, Any]] = []
    last_coefs: dict[str, dict[str, float]] = {}
    fold_history: list[dict[str, Any]] = []

    for cal_q in ordered_qs:
        cur_rows = by_q[cal_q]
        freeze_cutoff_et, earliest_tau_et = compute_quarter_end_training_cutoff_et(cal_q, cur_rows)
        is_warmup = cal_q in warmup_qs

        elig_tr = [
            hr
            for hr in history_pool
            if is_training_row_revealed_by_quarter_freeze(hr, cal_q, freeze_cutoff_et, earliest_tau_et)
        ]

        if (not is_warmup) and len(elig_tr) >= min_train_rows:
            pre = TrainingFoldPreprocessor(
                q_low=winsorize_quantiles[0], q_high=winsorize_quantiles[1]
            ).fit(elig_tr)

            tr_vecs = [pre.build_model_vectors(hr, active_interactions=active_interactions) for hr in elig_tr]
            r_tr = [
                float(
                    hr.get(
                        "r_target_revision_pp",
                        float(hr["y_target_pp"]) - float(hr.get("b_target_pp", hr["y_lag1_pp"])),
                    )
                )
                for hr in elig_tr
            ]
            cur_vecs = [pre.build_model_vectors(cr, active_interactions=active_interactions) for cr in cur_rows]

            def _fit_huber(key: str, fnames: tuple[str, ...]) -> tuple[RegularizedHuberModel, list[float]]:
                mdl = RegularizedHuberModel(
                    l2_penalty=common_l2_penalty,
                    huber_delta=huber_delta_pp,
                    use_mean_loss_and_fixed_delta=True,
                ).fit([v[key] for v in tr_vecs], r_tr, fnames)
                return mdl, mdl.predict([v[key] for v in cur_vecs])

            mdl_o, rev_o = _fit_huber("o", O_FEATURE_NAMES)
            mdl_n, rev_n = _fit_huber("n", N_FEATURE_NAMES)
            mdl_a, rev_a = _fit_huber("a", A_FEATURE_NAMES)
            mdl_a_dict, rev_a_dict = _fit_huber("a_dict", A_FEATURE_NAMES)
            mdl_g_cap, rev_g_cap = _fit_huber("g_capacity", g_cap_feature_names)
            mdl_g_dict, rev_g_dict = _fit_huber("g_dict", g_feature_names)
            mdl_g, rev_g = _fit_huber("g", g_feature_names)

            if include_n_gbt:
                gbt = PureDepth3HuberGBT(
                    n_estimators=gbt_n_estimators, huber_delta=huber_delta_pp
                ).fit([v["n"] for v in tr_vecs], r_tr)
                rev_n_gbt = gbt.predict([v["n"] for v in cur_vecs])
            else:
                rev_n_gbt = rev_n

            last_coefs = {
                "o": mdl_o.coef_dict(),
                "n": mdl_n.coef_dict(),
                "a": mdl_a.coef_dict(),
                "a_dict": mdl_a_dict.coef_dict(),
                "g_capacity": mdl_g_cap.coef_dict(),
                "g_dict": mdl_g_dict.coef_dict(),
                "g": mdl_g.coef_dict(),
            }
            fold_history.append(
                {
                    "quarter": cal_q,
                    "quarter_freeze_cutoff_et": freeze_cutoff_et.isoformat(),
                    "earliest_tau_et": earliest_tau_et.isoformat(),
                    "n_train": len(elig_tr),
                    "g_converged": mdl_g.converged_,
                    "g_iters": mdl_g.n_iter_,
                    "g_coefs": last_coefs["g"],
                    "a_coefs": last_coefs["a"],
                }
            )
        else:
            rev_o = [0.0] * len(cur_rows)
            rev_n = [0.0] * len(cur_rows)
            rev_n_gbt = [0.0] * len(cur_rows)
            rev_a = [0.0] * len(cur_rows)
            rev_a_dict = [0.0] * len(cur_rows)
            rev_g_cap = [0.0] * len(cur_rows)
            rev_g_dict = [0.0] * len(cur_rows)
            rev_g = [0.0] * len(cur_rows)

        for idx, cr in enumerate(cur_rows):
            rc = dict(cr)
            b_val = float(cr.get("b_target_pp", cr["y_lag1_pp"]))
            rc["is_warmup_quarter"] = is_warmup
            rc["pred_z_pp"] = 0.0
            rc["pred_p_pp"] = round(b_val, 4)
            rc["pred_o_pp"] = round(b_val + rev_o[idx], 4)
            rc["pred_n_pp"] = round(b_val + rev_n[idx], 4)
            rc["pred_n_gbt_pp"] = round(b_val + rev_n_gbt[idx], 4)
            rc["pred_a_pp"] = round(b_val + rev_a[idx], 4)
            rc["pred_a_dict_pp"] = round(b_val + rev_a_dict[idx], 4)
            rc["pred_g_capacity_pp"] = round(b_val + rev_g_cap[idx], 4)
            rc["pred_g_dict_pp"] = round(b_val + rev_g_dict[idx], 4)
            rc["pred_g_pp"] = round(b_val + rev_g[idx], 4)
            # Populate V1-compatible aliases so shared figure/casebook exporters work seamlessly
            rc["pred_m1_pp"] = rc["pred_o_pp"]
            rc["pred_m3_pp"] = rc["pred_n_pp"]
            rc["pred_m4_pp"] = rc["pred_a_pp"]
            rc["pred_m5_dict_pp"] = rc["pred_g_dict_pp"]
            rc["pred_m5_pp"] = rc["pred_g_pp"]
            scored_rows.append(rc)

        history_pool.extend(cur_rows)

    diagnostics = {
        "common_l2_penalty": common_l2_penalty,
        "huber_delta_pp": huber_delta_pp,
        "winsorize_quantiles": list(winsorize_quantiles),
        "active_interactions": list(active_interactions),
        "gbt_n_estimators": gbt_n_estimators,
        "quarters_processed": len(ordered_qs),
        "last_fold_coefs": last_coefs,
        "fold_coef_history": fold_history,
    }
    return scored_rows, diagnostics


def tune_v2_common_penalty_and_gbt_on_validation(
    enriched_rows: list[dict[str, Any]],
    *,
    ridge_grid: tuple[float, ...] = (0.001, 0.01, 0.1, 1.0),
    gbt_iter_grid: tuple[int, ...] = (25, 50, 100),
    huber_delta_pp: float = 5.0,
    winsorize_quantiles: tuple[float, float] = (0.01, 0.99),
    active_interactions: tuple[str, ...] = ("D", "C"),
    min_warmup_quarters: int = 4,
    min_train_rows: int = 12,
) -> V2ValidationHyperparams:
    """Select ONE common ridge penalty on `Model A` and `N_GBT` tree count strictly on `train` + `validation`.

    Physically strips out all `historical_test` (`2022-2025`) and `prospective_post_cutoff_holdout` (`2026`)
    rows before running any candidate so held-out data has ZERO influence on model selection.
    """
    dev_rows = [r for r in enriched_rows if str(r.get("split_name")) in {"train", "validation"}]
    assert all(str(r.get("split_name")) in {"train", "validation"} for r in dev_rows)

    val_check = [r for r in dev_rows if str(r.get("split_name")) == "validation"]
    if len(val_check) < 4:
        return V2ValidationHyperparams(
            common_l2_penalty=0.1,
            gbt_n_estimators=50,
            active_interactions=active_interactions,
            validation_audit={"status": "insufficient_validation_rows_used_defaults", "n_val": len(val_check)},
        )

    best_l2 = 0.1
    best_a_mae = float("inf")
    ridge_log: list[dict[str, float]] = []

    # Tie-break toward stronger regularization (larger lambda)
    for cand_l2 in sorted(ridge_grid, reverse=True):
        scored_dev, _ = run_quarterly_revision_ladder(
            dev_rows,
            common_l2_penalty=cand_l2,
            huber_delta_pp=huber_delta_pp,
            winsorize_quantiles=winsorize_quantiles,
            active_interactions=active_interactions,
            include_n_gbt=False,
            min_warmup_quarters=min_warmup_quarters,
            min_train_rows=min_train_rows,
        )
        val_sl = filter_evaluation_slice(scored_dev, ("validation",), require_announced_peer=True)
        if not val_sl:
            continue
        rep = evaluate_model_ladder(val_sl, model_keys=("n", "a"), benchmark_key="n", n_boot=0)
        a_mae = float(rep["models"]["a"]["quarter_equal_mae_pp"])
        ridge_log.append({"common_l2_penalty": cand_l2, "val_model_a_mae_pp": a_mae})
        if a_mae < best_a_mae - 1e-6:
            best_a_mae = a_mae
            best_l2 = cand_l2

    best_iters = 50
    best_gbt_mae = float("inf")
    gbt_log: list[dict[str, float]] = []

    # Tie-break toward shallower/fewer boosting iterations (smaller n_estimators)
    for cand_it in sorted(gbt_iter_grid):
        scored_dev, _ = run_quarterly_revision_ladder(
            dev_rows,
            common_l2_penalty=best_l2,
            huber_delta_pp=huber_delta_pp,
            winsorize_quantiles=winsorize_quantiles,
            active_interactions=active_interactions,
            gbt_n_estimators=cand_it,
            include_n_gbt=True,
            min_warmup_quarters=min_warmup_quarters,
            min_train_rows=min_train_rows,
        )
        val_sl = filter_evaluation_slice(scored_dev, ("validation",), require_announced_peer=True)
        if not val_sl:
            continue
        rep = evaluate_model_ladder(val_sl, model_keys=("n", "n_gbt"), benchmark_key="n", n_boot=0)
        gbt_mae = float(rep["models"]["n_gbt"]["quarter_equal_mae_pp"])
        gbt_log.append({"n_estimators": float(cand_it), "val_n_gbt_mae_pp": gbt_mae})
        if gbt_mae < best_gbt_mae - 1e-6:
            best_gbt_mae = gbt_mae
            best_iters = cand_it

    return V2ValidationHyperparams(
        common_l2_penalty=best_l2,
        gbt_n_estimators=best_iters,
        active_interactions=active_interactions,
        validation_audit={
            "status": "locked_on_validation_model_a_only",
            "dev_rows_used": len(dev_rows),
            "locked_active_interactions": list(active_interactions),
            "selected_common_l2_penalty": best_l2,
            "best_val_model_a_mae_pp": round(best_a_mae, 4),
            "selected_gbt_n_estimators": best_iters,
            "best_val_n_gbt_mae_pp": round(best_gbt_mae, 4),
            "ridge_grid_on_model_a": ridge_log,
            "gbt_iteration_grid_on_model_n": gbt_log,
        },
    )
