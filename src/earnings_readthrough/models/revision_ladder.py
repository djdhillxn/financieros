"""Strictly Cumulative, Jointly Refitted V2 Revision Ladder (`Z -> P -> O -> N -> N_GBT -> A -> G`).

Implements the decisive experiment from `Learning to Read Across Firms` (Proposal Page 7):
  - `b(target) = g(target, q-1)` frozen before the season; `s = g(source, q) - b(source)`,
    `r = g(target, q) - b(target)`, and final forecast `g_hat = b(target) + r_hat`.
  - Continuous financial inputs are winsorized at training-fold percentiles 1 and 99 BEFORE
    forming derived nonlinear or interaction products (`|s|`, `s * cosine`, `s * tone`,
    `s * D`, `s * C`, `s * length`, `s * has_evidence`), with binary flags + training-median
    imputation for optional missing inputs.
  - Fits once per calendar quarter on expanding past completed quarters using a 5.0 pp mean-loss
    ridge Huber regression with a SINGLE common penalty `lambda* in {0.001, 0.01, 0.1, 1.0}`
    selected on `Model A` validation MAE (`2020-2021`), refitting all coefficients freely in
    every model so `Model G` has ZERO extra hyperparameter degrees of freedom over `Model A`.
  - Includes a depth-3 Huber Gradient Boosted Tree challenger (`N_GBT`) on exact `Model N`
    features (using LightGBM when installed, or an exact built-in depth-3 Huber tree ensemble
    on zero-dependency Python machines).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import statistics
from typing import Any

from earnings_readthrough.eval.metrics import evaluate_model_ladder, filter_evaluation_slice
from earnings_readthrough.models.linear_huber import RegularizedHuberModel
from earnings_readthrough.nlp.dictionary_attribution import extract_release_attribution_dictionary_v2
from earnings_readthrough.nlp.sentiment_lm import score_loughran_mcdonald_sentiment

O_FEATURE_NAMES: tuple[str, ...] = (
    "y_lag1_pp",
    "y_lag2_pp",
    "y_lag3_pp",
    "y_lag4_pp",
    "log_prior_year_rev",
    "days_since_quarter_close",
    "is_q2",
    "is_q3",
    "is_q4",
    "is_sic36",
    "is_sic37",
    "is_sic38",
    "has_prior_guidance",
    "missing_prior_guidance",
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
    "lm_net_tone",
)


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
    """Winsorizes continuous financial inputs at training `[q_low, q_high]` BEFORE forming products,
    and imputes optional gaps using training-fold medians + binary availability indicators.
    """

    q_low: float = 0.01
    q_high: float = 0.99
    bounds_: dict[str, tuple[float, float]] | None = None
    medians_: dict[str, float] | None = None

    @staticmethod
    def _extract_raw_continuous(row: dict[str, Any]) -> dict[str, float | None]:
        has_g = int(row.get("has_prior_guidance", 0)) == 1
        b_val = float(row.get("b_target_pp", row.get("y_lag1_pp", 0.0)))
        g_diff = (float(row.get("prior_guidance_yoy_pp", 0.0)) - b_val) if has_g else None
        g_wid = float(row.get("prior_guidance_width_pp", 0.0)) if has_g else None
        oth_cnt = int(row.get("other_early_sic2_count", 0))
        oth_med = float(row.get("other_early_sic2_median_surprise_pp", 0.0)) if oth_cnt > 0 else None
        return {
            "y_lag1_pp": float(row.get("y_lag1_pp", 0.0)),
            "y_lag2_pp": float(row.get("y_lag2_pp", 0.0)),
            "y_lag3_pp": float(row.get("y_lag3_pp", 0.0)),
            "y_lag4_pp": float(row.get("y_lag4_pp", 0.0)),
            "log_prior_year_rev": float(row.get("log_prior_year_rev", row.get("log_ttm_rev", 18.0))),
            "days_since_quarter_close": float(row.get("days_since_quarter_close", 20.0)),
            "prior_guidance_diff_raw": g_diff,
            "prior_guidance_width_raw": g_wid,
            "primary_source_b_pp": float(row.get("primary_source_b_pp", 0.0)),
            "primary_source_surprise_pp": float(row.get("primary_source_surprise_pp", 0.0)),
            "primary_source_log_prior_rev": float(row.get("primary_source_log_prior_rev", 18.0)),
            "other_early_sic2_median_raw": oth_med,
            "lm_net_tone": float(row.get("source_lm_net_tone", 0.0)),
        }

    def fit(self, train_rows: list[dict[str, Any]]) -> TrainingFoldPreprocessor:
        buckets: dict[str, list[float]] = {k: [] for k in CONTINUOUS_RAW_KEYS}
        for r in train_rows:
            raw_m = self._extract_raw_continuous(r)
            for k, val in raw_m.items():
                if val is not None and not math.isnan(val):
                    buckets[k].append(float(val))

        bounds: dict[str, tuple[float, float]] = {}
        meds: dict[str, float] = {}
        for k in CONTINUOUS_RAW_KEYS:
            vals = sorted(buckets[k])
            if not vals:
                bounds[k] = (-100.0, 100.0)
                meds[k] = 0.0
            else:
                lo = _empirical_quantile(vals, self.q_low)
                hi = _empirical_quantile(vals, self.q_high)
                bounds[k] = (lo, max(hi, lo))
                meds[k] = statistics.median(vals)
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

        y1 = self._cap_and_fill("y_lag1_pp", raw_m["y_lag1_pp"])
        y2 = self._cap_and_fill("y_lag2_pp", raw_m["y_lag2_pp"])
        y3 = self._cap_and_fill("y_lag3_pp", raw_m["y_lag3_pp"])
        y4 = self._cap_and_fill("y_lag4_pp", raw_m["y_lag4_pp"])
        log_r_i = self._cap_and_fill("log_prior_year_rev", raw_m["log_prior_year_rev"])
        days_c = self._cap_and_fill("days_since_quarter_close", raw_m["days_since_quarter_close"])

        fq = str(row.get("fiscal_quarter_hint", ""))
        sic2 = int(row.get("sic2", int(row.get("sic", 0)) // 100))
        has_g = 1.0 if int(row.get("has_prior_guidance", 0)) == 1 else 0.0
        miss_g = 1.0 - has_g
        g_diff = self._cap_and_fill("prior_guidance_diff_raw", raw_m["prior_guidance_diff_raw"])
        g_wid = self._cap_and_fill("prior_guidance_width_raw", raw_m["prior_guidance_width_raw"])

        x_o = [
            y1,
            y2,
            y3,
            y4,
            log_r_i,
            days_c,
            1.0 if fq == "Q2" else 0.0,
            1.0 if fq == "Q3" else 0.0,
            1.0 if fq == "Q4" else 0.0,
            1.0 if sic2 == 36 else 0.0,
            1.0 if sic2 == 37 else 0.0,
            1.0 if sic2 == 38 else 0.0,
            has_g,
            miss_g,
            g_diff,
            g_wid,
        ]

        src_b = self._cap_and_fill("primary_source_b_pp", raw_m["primary_source_b_pp"])
        src_s = self._cap_and_fill("primary_source_surprise_pp", raw_m["primary_source_surprise_pp"])
        src_log_r = self._cap_and_fill("primary_source_log_prior_rev", raw_m["primary_source_log_prior_rev"])
        cos_ij = min(max(float(row.get("primary_source_cosine", 0.0)), 0.0), 1.0)
        oth_cnt = float(max(int(row.get("other_early_sic2_count", 0)), 0))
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
        else:
            d_sc = min(max(float(row.get("source_D_score", 0.0)), 0.0), 1.0)
            c_sc = min(max(float(row.get("source_C_score", 0.0)), 0.0), 1.0)
            f_sc = min(max(float(row.get("source_F_score", 0.0)), 0.0), 1.0)

        d_dict = min(max(float(row.get("source_dict_D_score", d_sc)), 0.0), 1.0)
        c_dict = min(max(float(row.get("source_dict_C_score", c_sc)), 0.0), 1.0)
        f_dict = min(max(float(row.get("source_dict_F_score", f_sc)), 0.0), 1.0)

        has_ev = 1.0 if int(row.get("source_has_any_driver_evidence", int((d_sc + c_sc + f_sc) > 0))) > 0 else 0.0
        has_off = 1.0 if int(row.get("source_has_offsetting_driver", 0)) > 0 else 0.0
        basis_diff = 1.0 if int(row.get("primary_source_basis_differs", 0)) > 0 else 0.0
        sent_cnt = max(int(row.get("source_total_sentences", 10)), 0)
        log_sents = math.log1p(sent_cnt)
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
            1.0 if (d_dict + c_dict + f_dict) > 0 else 0.0,
            has_off,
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


@dataclass
class PureDepth3HuberGBT:
    """Shallow fixed-depth-3 Huber Gradient Boosted Trees (uses LightGBM when installed, or
    deterministic quantile-binned pure-Python depth-3 trees on zero-dependency environments).
    """

    n_estimators: int = 50
    learning_rate: float = 0.06
    max_depth: int = 3
    min_leaf_samples: int = 8
    huber_delta: float = 5.0
    base_value_: float = 0.0
    trees_: list[_Depth3TreeNode] | None = None
    _lgbm_model: Any = None

    def fit(self, x_rows: list[list[float]], y_vals: list[float]) -> PureDepth3HuberGBT:
        n = len(y_vals)
        if n == 0:
            self.base_value_ = 0.0
            self.trees_ = []
            return self

        if n >= 30:
            try:
                import lightgbm as lgb  # type: ignore[import-not-found]
                import numpy as np  # type: ignore[import-not-found]

                mdl = lgb.LGBMRegressor(
                    objective="huber",
                    alpha=self.huber_delta,
                    max_depth=3,
                    num_leaves=7,
                    n_estimators=self.n_estimators,
                    learning_rate=self.learning_rate,
                    min_child_samples=max(5, min(self.min_leaf_samples, n // 5)),
                    subsample=0.85,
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
        self.base_value_ = float(statistics.median(y_vals))
        preds = [self.base_value_] * n
        p = len(x_rows[0]) if x_rows else 0
        min_leaf = max(2, min(self.min_leaf_samples, n // 4))

        # Precompute up to 9 candidate split thresholds per feature
        cand_splits: list[list[float]] = []
        for j in range(p):
            col_sorted = sorted({x_rows[i][j] for i in range(n)})
            if len(col_sorted) <= 9:
                cand_splits.append(col_sorted[:-1])
            else:
                cand_splits.append([_empirical_quantile(col_sorted, q / 10.0) for q in range(1, 10)])

        def _build_node(indices: list[int], grads: list[float], depth: int) -> _Depth3TreeNode:
            m = len(indices)
            mean_g = sum(grads[i] for i in indices) / max(m, 1)
            if depth >= self.max_depth or m < 2 * min_leaf or p == 0:
                return _Depth3TreeNode(is_leaf=True, value=mean_g)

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
                return _Depth3TreeNode(is_leaf=True, value=mean_g)

            return _Depth3TreeNode(
                is_leaf=False,
                feat_idx=best_feat,
                threshold=best_thr,
                left=_build_node(best_left, grads, depth + 1),
                right=_build_node(best_right, grads, depth + 1),
            )

        all_idx = list(range(n))
        trees: list[_Depth3TreeNode] = []
        delta = self.huber_delta
        for _ in range(self.n_estimators):
            # Pseudo-residuals of Huber loss: clip(y - f, -delta, +delta)
            grads = [min(max(y_vals[i] - preds[i], -delta), delta) for i in range(n)]
            tree = _build_node(all_idx, grads, 0)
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
    """Attach source `D, C, F`, tone, sentence count, and verbatim evidence spans onto each target row."""
    enriched: list[dict[str, Any]] = []
    for r in panel_rows:
        rc = dict(r)
        acc = str(rc.get("primary_source_8k_accession") or "")
        if not acc and rc.get("announced_peers"):
            acc = str(rc["announced_peers"][0].get("peer_8k_accession") or "")
        sig = v2_nlp_by_accession.get(acc, {})

        # Auto-compute dictionary V2 & LM tone on the fly if raw prose_narrative was passed in sig
        prose = sig.get("clean_narrative") or sig.get("prose_narrative")
        src_yoy = float(rc.get("primary_source_yoy_pp", 0.0))

        d_rel = None
        if "dict_D_score" in sig:
            d_dict = float(sig["dict_D_score"])
            c_dict = float(sig["dict_C_score"])
            f_dict = float(sig["dict_F_score"])
        elif prose:
            from datetime import date as _date

            pe_raw = str(sig.get("matched_period_end") or rc.get("period_end") or "")[:10]
            pe_d = None
            if len(pe_raw) == 10:
                try:
                    pe_d = _date.fromisoformat(pe_raw)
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
            d_dict = float(sig.get("D_score", 0.0))
            c_dict = float(sig.get("C_score", 0.0))
            f_dict = float(sig.get("F_score", 0.0))

        # Primary scores come from frozen encoder (`enc_*`) when present, else explicit `D_score`, else `dict_*`
        d_sc = float(sig.get("enc_D_score", sig.get("D_score", d_dict)))
        c_sc = float(sig.get("enc_C_score", sig.get("C_score", c_dict)))
        f_sc = float(sig.get("enc_F_score", sig.get("F_score", f_dict)))

        if "lm_net_sentiment" in sig:
            lm_tone = float(sig["lm_net_sentiment"])
        elif prose:
            lm_tone = score_loughran_mcdonald_sentiment(str(prose))["lm_net_sentiment"]
        else:
            lm_tone = 0.0

        rc["source_D_score"] = round(d_sc, 5)
        rc["source_C_score"] = round(c_sc, 5)
        rc["source_F_score"] = round(f_sc, 5)
        rc["source_dict_D_score"] = round(d_dict, 5)
        rc["source_dict_C_score"] = round(c_dict, 5)
        rc["source_dict_F_score"] = round(f_dict, 5)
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
        rc["source_total_sentences"] = int(
            sig.get(
                "enc_total_narrative_sentences",
                sig.get("total_narrative_sentences", d_rel.total_narrative_sentences if d_rel is not None else 12),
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
        earliest_tau = min(str(r["forecast_tau_et"])[:10] for r in cur_rows)
        is_warmup = cal_q in warmup_qs

        elig_tr = [
            hr
            for hr in history_pool
            if str(hr["target_earliest_reveal_et"])[:10] < earliest_tau
        ]

        if (not is_warmup) and len(elig_tr) >= min_train_rows:
            pre = TrainingFoldPreprocessor(
                q_low=winsorize_quantiles[0], q_high=winsorize_quantiles[1]
            ).fit(elig_tr)

            tr_vecs = [pre.build_model_vectors(hr, active_interactions=active_interactions) for hr in elig_tr]
            r_tr = [
                float(hr.get("r_target_revision_pp", float(hr["y_target_pp"]) - float(hr.get("b_target_pp", hr["y_lag1_pp"]))))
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
                "g_capacity": mdl_g_cap.coef_dict(),
                "g_dict": mdl_g_dict.coef_dict(),
                "g": mdl_g.coef_dict(),
            }
            fold_history.append(
                {
                    "quarter": cal_q,
                    "n_train": len(elig_tr),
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
            # Also populate V1-compatible aliases so shared figure/casebook exporters work seamlessly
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
            "selected_common_l2_penalty": best_l2,
            "best_val_model_a_mae_pp": round(best_a_mae, 4),
            "selected_gbt_n_estimators": best_iters,
            "best_val_n_gbt_mae_pp": round(best_gbt_mae, 4),
            "ridge_grid_on_model_a": ridge_log,
            "gbt_iteration_grid_on_model_n": gbt_log,
        },
    )
