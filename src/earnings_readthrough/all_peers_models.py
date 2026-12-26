"""Forecasts made from every similar company that has already reported.

Only numbers:
  m0        the company's own history
  m1        m0 + its earlier guidance. It also defines each peer's surprise: (actual - m1) / its usual swing
  m2        m1 + surprises of peers in the same three-digit industry
  m3        m1 + surprises of peers with similar products. This is the one to beat
With the reasons (seven causes, see `evidence`):
  m4        m3 + tone only
  m5_dict   the five terms of m5_core, from word rules
  m5_core   five terms: the organic surprise; that times shared causes; that times competitive or own causes;
            a brake for acquisitions and currency; and the shared impulse itself when several peers agree
  m5_full   nineteen terms, with beats and misses apart
  m5        whichever of m5_core and m5_full did better on the validation years
  m6        m5 with peers re-weighted by how well their explanation matches the target's 10-K paragraphs,
            plus text vectors with industry, tone and boilerplate projected out

Models are refitted each month on results already public.
"""

from dataclasses import dataclass
import math

from earnings_readthrough.evaluation import evaluate_model_ladder, filter_evaluation_slice
from earnings_readthrough.evidence import DEACS_CHANNELS, score_dictionary_deacs_channels
from earnings_readthrough.models import RegularizedHuberModel


# ------------------------------------------------------------------------------------------------------------
# Models that see only numbers
# ------------------------------------------------------------------------------------------------------------

M0_FEATURE_NAMES = (
    "y_lag1_pp",
    "y_lag2_pp",
    "y_lag3_pp",
    "y_lag4_pp",
    "qoq_accel_pp",
    "sigma_i_pp",
    "log_ttm_rev",
    "prior_sic3_median_pp",
    "is_q2",
    "is_q3",
    "is_q4",
)

M1_EXTRA_FEATURE_NAMES = (
    "has_prior_guidance",
    "prior_guidance_diff_from_lag1",
    "prior_guidance_width_active",
)

PEER_NUMERICAL_FEATURE_NAMES = (
    "weighted_peer_srs_scaled",
    "log1p_peer_count_scaled",
    "peer_srs_dispersion_scaled",
)


@dataclass(frozen=True)
class BaselineHyperparams:
    l2_own_history: float
    l2_spillover: float
    half_life_days: float
    validation_audit: dict


def _resolve_fold_month(row):
    tm = row.get("tau_month")
    if tm:
        return str(tm)[:7]
    return str(row["forecast_tau_et"])[:7]


def extract_m0_features(row):
    fq = str(row.get("fiscal_quarter_hint", ""))
    return [
        float(row["y_lag1_pp"]),
        float(row["y_lag2_pp"]),
        float(row["y_lag3_pp"]),
        float(row["y_lag4_pp"]),
        float(row["qoq_accel_pp"]),
        float(row["sigma_i_pp"]),
        float(row["log_ttm_rev"]),
        float(row["prior_sic3_median_pp"]),
        1.0 if fq == "Q2" else 0.0,
        1.0 if fq == "Q3" else 0.0,
        1.0 if fq == "Q4" else 0.0,
    ]


def extract_m1_features(row):
    base = extract_m0_features(row)
    has_g = float(row.get("has_prior_guidance", 0))
    g_diff = has_g * (float(row.get("prior_guidance_yoy_pp", 0.0)) - float(row["y_lag1_pp"]))
    g_width = has_g * float(row.get("prior_guidance_width_pp", 0.0))
    return base + [has_g, g_diff, g_width]


def compute_peer_numerical_spillover_features(
    row, m1_baseline_by_cik_q, mode="tnic", half_life_days=14.0  # "sic3" | "tnic"
):
    """Aggregate recency-decayed standardized peer surprises scaled back into target sigma_i units."""
    sigma_i = float(row["sigma_i_pp"])
    cal_q = str(row["calendar_quarter"])
    decay_k = math.log(2.0) / max(half_life_days, 1.0)

    peers = row.get("announced_peers") or []
    active_weights = []
    active_srs = []

    for p in peers:
        raw_w = float(p["w_tnic"]) if mode == "tnic" else float(p["is_sic3"])
        if raw_w <= 0.0:
            continue
        p_cik = str(p["peer_cik"])
        p_pe = str(p.get("peer_period_end") or "")
        p_yoy = float(p["peer_as_announced_yoy_pp"])

        # Look up peer's own pre-season M1 expectation keyed strictly by (peer_cik, peer_period_end)
        # so cross-month staggered bellwethers (e.g., June-30 -> July-31) resolve their exact M1 expectation!
        if (p_cik, p_pe) in m1_baseline_by_cik_q:
            p_m1_hat, sigma_j = m1_baseline_by_cik_q[(p_cik, p_pe)]
        elif (p_cik, cal_q) in m1_baseline_by_cik_q:
            p_m1_hat, sigma_j = m1_baseline_by_cik_q[(p_cik, cal_q)]
        else:
            p_m1_hat, sigma_j = float(row["prior_sic3_median_pp"]), sigma_i

        srs_j = max(min((p_yoy - p_m1_hat) / max(sigma_j, 1.0), 6.0), -6.0)
        age_d = float(p.get("age_at_tau_days", 0.0))
        eff_w = raw_w * math.exp(-decay_k * age_d)
        active_weights.append(eff_w)
        active_srs.append(srs_j)

    if not active_weights:
        return [0.0, 0.0, 0.0]

    if mode == "sic3":
        denom = sum(active_weights) + 1.0
    else:
        denom = max(sum(active_weights), 1.0)

    weighted_srs = sum(w * s for w, s in zip(active_weights, active_srs)) / denom
    mean_s = sum(active_srs) / len(active_srs)
    disp = (
        math.sqrt(sum((s - mean_s) ** 2 for s in active_srs) / len(active_srs))
        if len(active_srs) >= 2
        else 0.0
    )
    return [
        sigma_i * weighted_srs,
        sigma_i * math.log1p(len(active_weights)),
        sigma_i * disp,
    ]


def run_expanding_window_baselines(
    panel_rows,
    min_warmup_quarters=4,
    l2_own_history=2.0,
    l2_spillover=5.0,
    huber_delta=1.5,
    half_life_days=14.0,
    include_lgbm_challenger=False,
):
    """Generate strictly out-of-sample monthly expanding-window predictions for M0, M1, M2, and M3.

    Enforces temporal causality across monthly folds `m`: when predicting fold `m`, training rows
    consist exclusively of prior forecasts whose target reveal timestamp occurred strictly before
    the earliest forecast timestamp `tau` in fold `m`.
    """
    distinct_cal_qs = sorted({str(r["calendar_quarter"]) for r in panel_rows})
    warmup_cal_qs = set(distinct_cal_qs[:min_warmup_quarters])

    by_fold = {}
    for r in panel_rows:
        by_fold.setdefault(_resolve_fold_month(r), []).append(r)
    ordered_folds = sorted(by_fold.keys())

    # Pass 1: Monthly walk-forward expanding window for M0 and M1
    m1_lookup = {}
    stage1_rows = []
    history_pool = []

    last_m0_coefs = {}
    last_m1_coefs = {}

    for fold_key in ordered_folds:
        cur_rows = by_fold[fold_key]
        earliest_tau_in_fold = min(str(r["forecast_tau_et"])[:10] for r in cur_rows)
        all_warmup = all(str(r["calendar_quarter"]) in warmup_cal_qs for r in cur_rows)

        eligible_train = [
            hr for hr in history_pool if str(hr["target_earliest_reveal_et"])[:10] < earliest_tau_in_fold
        ]

        if not all_warmup and len(eligible_train) >= 16:
            x_m0_tr = [extract_m0_features(r) for r in eligible_train]
            x_m1_tr = [extract_m1_features(r) for r in eligible_train]
            y_tr = [float(r["y_target_pp"]) for r in eligible_train]

            mdl_m0 = RegularizedHuberModel(l2_penalty=l2_own_history, huber_delta=huber_delta).fit(
                x_m0_tr, y_tr, M0_FEATURE_NAMES
            )
            mdl_m1 = RegularizedHuberModel(
                l2_penalty=l2_own_history, huber_delta=huber_delta
            ).fit(x_m1_tr, y_tr, M0_FEATURE_NAMES + M1_EXTRA_FEATURE_NAMES)
            last_m0_coefs = mdl_m0.coef_dict()
            last_m1_coefs = mdl_m1.coef_dict()

            preds_m0 = mdl_m0.predict([extract_m0_features(r) for r in cur_rows])
            preds_m1 = mdl_m1.predict([extract_m1_features(r) for r in cur_rows])

            preds_lgbm = None
            if include_lgbm_challenger and len(eligible_train) >= 200:
                try:
                    import lightgbm as lgb
                    import numpy as np

                    gbm = lgb.LGBMRegressor(
                        objective="huber",
                        alpha=huber_delta,
                        n_estimators=150,
                        learning_rate=0.04,
                        num_leaves=15,
                        min_child_samples=25,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        random_state=42,
                        verbose=-1,
                    )
                    gbm.fit(np.asarray(x_m1_tr), np.asarray(y_tr))
                    preds_lgbm = gbm.predict(
                        np.asarray([extract_m1_features(r) for r in cur_rows])
                    ).tolist()
                except ImportError:
                    preds_lgbm = None
        else:
            preds_m0 = [0.65 * float(r["y_lag1_pp"]) + 0.35 * float(r["prior_sic3_median_pp"]) for r in cur_rows]
            preds_m1 = [
                float(r["prior_guidance_yoy_pp"])
                if int(r.get("has_prior_guidance", 0)) == 1
                else p0
                for r, p0 in zip(cur_rows, preds_m0)
            ]
            preds_lgbm = None

        for idx, r in enumerate(cur_rows):
            rc = dict(r)
            cal_q = str(r["calendar_quarter"])
            rc["pred_m0_pp"] = round(preds_m0[idx], 4)
            rc["pred_m1_pp"] = round(preds_m1[idx], 4)
            if preds_lgbm is not None:
                rc["pred_m1_lgbm_pp"] = round(preds_lgbm[idx], 4)
            rc["is_warmup_quarter"] = cal_q in warmup_cal_qs
            m1_entry = (preds_m1[idx], float(r["sigma_i_pp"]))
            m1_lookup[(str(r["cik"]), str(r["period_end"])[:10])] = m1_entry
            m1_lookup[(str(r["cik"]), cal_q)] = m1_entry
            stage1_rows.append(rc)

        history_pool.extend(cur_rows)

    # Pass 2: Monthly walk-forward expanding window for M2 (SIC-3 spillover) and M3 (OpenTNIC-PIT spillover)
    by_fold_s1 = {}
    for r in stage1_rows:
        by_fold_s1.setdefault(_resolve_fold_month(r), []).append(r)

    final_rows = []
    spill_pool = []
    last_m2_coefs = {}
    last_m3_coefs = {}
    m3_fold_history = []

    for fold_key in ordered_folds:
        cur_rows = by_fold_s1[fold_key]
        earliest_tau_in_fold = min(str(r["forecast_tau_et"])[:10] for r in cur_rows)

        for r in cur_rows:
            cal_q = str(r["calendar_quarter"])
            r["_x_m2"] = compute_peer_numerical_spillover_features(
                r, m1_lookup, mode="sic3", half_life_days=half_life_days
            )
            r["_x_m3"] = compute_peer_numerical_spillover_features(
                r, m1_lookup, mode="tnic", half_life_days=half_life_days
            )
            enriched_peers = []
            for p in r.get("announced_peers") or []:
                pc = dict(p)
                p_cik = str(pc["peer_cik"])
                p_pe = str(pc.get("peer_period_end") or "")
                p_m1, sig_j = m1_lookup.get(
                    (p_cik, p_pe),
                    m1_lookup.get(
                        (p_cik, cal_q), (float(r["prior_sic3_median_pp"]), float(r["sigma_i_pp"]))
                    ),
                )
                srs_raw = (float(pc["peer_as_announced_yoy_pp"]) - p_m1) / max(sig_j, 1.0)
                pc["peer_m1_expectation_pp"] = round(p_m1, 4)
                pc["peer_sigma_pp"] = round(sig_j, 4)
                pc["peer_srs"] = round(max(min(srs_raw, 6.0), -6.0), 4)
                enriched_peers.append(pc)
            r["announced_peers"] = enriched_peers

        elig_spill_tr = [
            hr
            for hr in spill_pool
            if not hr["is_warmup_quarter"]
            and (int(hr.get("num_announced_tnic_peers", 0)) > 0 or int(hr.get("num_announced_sic3_peers", 0)) > 0)
            and str(hr["target_earliest_reveal_et"])[:10] < earliest_tau_in_fold
        ]

        if len(elig_spill_tr) >= 16:
            y_res_tr = [float(hr["y_target_pp"]) - float(hr["pred_m1_pp"]) for hr in elig_spill_tr]
            mdl_m2 = RegularizedHuberModel(l2_penalty=l2_spillover, huber_delta=huber_delta).fit(
                [hr["_x_m2"] for hr in elig_spill_tr], y_res_tr, PEER_NUMERICAL_FEATURE_NAMES
            )
            mdl_m3 = RegularizedHuberModel(l2_penalty=l2_spillover, huber_delta=huber_delta).fit(
                [hr["_x_m3"] for hr in elig_spill_tr], y_res_tr, PEER_NUMERICAL_FEATURE_NAMES
            )
            last_m2_coefs = mdl_m2.coef_dict()
            last_m3_coefs = mdl_m3.coef_dict()
            m3_fold_history.append(
                {"fold": fold_key, "n_train": len(elig_spill_tr), "m3_coefs": last_m3_coefs}
            )

            rev_m2 = mdl_m2.predict([r["_x_m2"] for r in cur_rows])
            rev_m3 = mdl_m3.predict([r["_x_m3"] for r in cur_rows])
        else:
            rev_m2 = [0.0] * len(cur_rows)
            rev_m3 = [0.0] * len(cur_rows)

        for idx, r in enumerate(cur_rows):
            rc = {k: v for k, v in r.items() if not k.startswith("_")}
            dm2 = rev_m2[idx] if int(r["num_announced_sic3_peers"]) > 0 else 0.0
            dm3 = rev_m3[idx] if int(r["num_announced_tnic_peers"]) > 0 else 0.0
            rc["pred_m2_pp"] = round(float(r["pred_m1_pp"]) + dm2, 4)
            rc["pred_m3_pp"] = round(float(r["pred_m1_pp"]) + dm3, 4)
            final_rows.append(rc)

        spill_pool.extend(cur_rows)

    diagnostics = {
        "monthly_folds_processed": len(ordered_folds),
        "distinct_quarters_processed": len(distinct_cal_qs),
        "total_panel_rows": len(final_rows),
        "hyperparams_used": {
            "l2_own_history": l2_own_history,
            "l2_spillover": l2_spillover,
            "half_life_days": half_life_days,
            "huber_delta": huber_delta,
        },
        "last_fold_m0_coefs": last_m0_coefs,
        "last_fold_m1_coefs": last_m1_coefs,
        "last_fold_m2_coefs": last_m2_coefs,
        "last_fold_m3_coefs": last_m3_coefs,
        "m3_fold_coef_history_tail": m3_fold_history[-12:],
    }
    return final_rows, diagnostics


def tune_baseline_hyperparameters_on_validation(
    panel_rows,
    min_warmup_quarters=4,
    huber_delta=1.5,
    l2_own_grid=(0.5, 2.0, 8.0, 25.0),
    l2_spill_grid=(1.0, 5.0, 15.0, 40.0),
    half_life_grid=(7.0, 14.0, 28.0),
):
    """Select `(l2_own_history, l2_spillover, half_life_days)` strictly on `train` + `validation`.

    Physically drops all `historical_test` (`2024`) and `prospective_post_cutoff_holdout` (`2025-2026`)
    rows before evaluating any candidate so holdout data can NEVER influence hyperparameter selection.
    """
    dev_rows = [r for r in panel_rows if str(r.get("split_name")) in {"train", "validation"}]
    assert all(str(r.get("split_name")) in {"train", "validation"} for r in dev_rows)

    val_check = [r for r in dev_rows if str(r.get("split_name")) == "validation"]
    if len(val_check) < 6:
        return BaselineHyperparams(
            l2_own_history=2.0,
            l2_spillover=5.0,
            half_life_days=14.0,
            validation_audit={"status": "insufficient_validation_rows_used_defaults", "n_val": len(val_check)},
        )

    # Step 1: Select l2_own_history minimizing M1 validation MAE (tie-breaking toward larger L2)
    best_l2_own = 2.0
    best_m1_mae = float("inf")
    own_grid_log = []

    for cand_l2_own in sorted(l2_own_grid, reverse=True):
        scored_dev, _ = run_expanding_window_baselines(
            dev_rows,
            min_warmup_quarters=min_warmup_quarters,
            l2_own_history=cand_l2_own,
            l2_spillover=5.0,
            huber_delta=huber_delta,
            half_life_days=14.0,
        )
        val_sl = filter_evaluation_slice(scored_dev, ("validation",), require_announced_peer=False)
        if not val_sl:
            continue
        rep = evaluate_model_ladder(val_sl, model_keys=("m0", "m1"), benchmark_key="m0", n_boot=0)
        m1_mae = float(rep["models"]["m1"]["quarter_equal_mae_pp"])
        own_grid_log.append({"l2_own_history": cand_l2_own, "val_m1_mae_pp": m1_mae})
        if m1_mae < best_m1_mae - 1e-6:
            best_m1_mae = m1_mae
            best_l2_own = cand_l2_own

    # Step 2: Select (l2_spillover, half_life_days) minimizing M3 validation MAE on actionable targets
    best_l2_spill = 5.0
    best_hl = 14.0
    best_m3_mae = float("inf")
    spill_grid_log = []

    for cand_hl in half_life_grid:
        for cand_l2_sp in sorted(l2_spill_grid, reverse=True):
            scored_dev, _ = run_expanding_window_baselines(
                dev_rows,
                min_warmup_quarters=min_warmup_quarters,
                l2_own_history=best_l2_own,
                l2_spillover=cand_l2_sp,
                huber_delta=huber_delta,
                half_life_days=cand_hl,
            )
            val_act = filter_evaluation_slice(scored_dev, ("validation",), require_announced_peer=True)
            if not val_act:
                continue
            rep = evaluate_model_ladder(val_act, model_keys=("m1", "m3"), benchmark_key="m1", n_boot=0)
            m3_mae = float(rep["models"]["m3"]["quarter_equal_mae_pp"])
            spill_grid_log.append(
                {"half_life_days": cand_hl, "l2_spillover": cand_l2_sp, "val_m3_mae_pp": m3_mae}
            )
            if m3_mae < best_m3_mae - 1e-6:
                best_m3_mae = m3_mae
                best_l2_spill = cand_l2_sp
                best_hl = cand_hl

    return BaselineHyperparams(
        l2_own_history=best_l2_own,
        l2_spillover=best_l2_spill,
        half_life_days=best_hl,
        validation_audit={
            "status": "tuned_strictly_on_validation_2022_2023",
            "dev_rows_used": len(dev_rows),
            "best_val_m1_mae_pp": round(best_m1_mae, 4),
            "best_val_m3_mae_pp": round(best_m3_mae, 4),
            "own_history_grid": own_grid_log,
            "spillover_grid": spill_grid_log,
        },
    )


# ------------------------------------------------------------------------------------------------------------
# Matching an explanation to a 10-K paragraph
# ------------------------------------------------------------------------------------------------------------


def compute_segment_routed_weight(lexical_weight, target_item1_para_embs, peer_driver_span_emb, alpha=0.55):
    """Blend lexical 10-K similarity with paragraph-level explanation alignment:
    w_routed = alpha * w_lex + (1 - alpha) * max_m max(0, cos(e_{i,m}^{Item1}, e_{j,t}^{span})).
    """
    # `len`, not truthiness: Parquet hands saved vectors back as NumPy arrays.
    if peer_driver_span_emb is None or len(peer_driver_span_emb) == 0 or len(target_item1_para_embs) == 0:
        return lexical_weight
    best_cos = 0.0
    for p_emb in target_item1_para_embs:
        dot = sum(a * b for a, b in zip(p_emb, peer_driver_span_emb))
        if dot > best_cos:
            best_cos = dot
    return alpha * lexical_weight + (1.0 - alpha) * best_cos


# ------------------------------------------------------------------------------------------------------------
# Removing known nuisances from text vectors
# ------------------------------------------------------------------------------------------------------------


def _orthonormalize_rows(rows, eps=1e-9):
    """Modified Gram-Schmidt orthonormalization of basis row vectors in R^d."""
    basis = []
    for v in rows:
        w = v[:]
        for q in basis:
            dot = sum(w_k * q_k for w_k, q_k in zip(w, q))
            for k in range(len(w)):
                w[k] -= dot * q[k]
        norm = math.sqrt(sum(x * x for x in w))
        if norm > eps:
            inv = 1.0 / norm
            basis.append([x * inv for x in w])
    return basis


@dataclass
class NullSpaceProjector:
    ridge_lambda: float = 5.0
    n_pls_directions: int = 4
    nuisance_basis_: tuple = ()
    pls_directions_: tuple = ()

    def fit(self, embeddings, nuisance_features, spillover_targets=None):
        """Fit orthonormal nuisance basis Q_nuis (and top residual PLS directions) on training fold."""
        n = len(embeddings)
        if n == 0:
            self.nuisance_basis_ = ()
            self.pls_directions_ = ()
            return self
        d = len(embeddings[0])

        # 1. Include corporate boilerplate mean vector as first nuisance direction
        mean_emb = [sum(embeddings[i][k] for i in range(n)) / n for k in range(d)]
        spanning_vecs = [mean_emb]

        # 2. For each nuisance column z_m, compute centered covariance direction Z_m^T H / (Z_m^T Z_m + lambda)
        if nuisance_features and nuisance_features[0]:
            m_cols = len(nuisance_features[0])
            z_means = [sum(nuisance_features[i][c] for i in range(n)) / n for c in range(m_cols)]
            for c in range(m_cols):
                zc = [nuisance_features[i][c] - z_means[c] for i in range(n)]
                denom = sum(v * v for v in zc) + self.ridge_lambda
                if denom <= self.ridge_lambda + 1e-10:
                    continue
                dir_c = [sum(zc[i] * embeddings[i][k] for i in range(n)) / denom for k in range(d)]
                spanning_vecs.append(dir_c)

        basis = _orthonormalize_rows(spanning_vecs)
        self.nuisance_basis_ = tuple(tuple(row) for row in basis)

        # 3. Optionally learn top-K orthogonal PLS directions in the null-space predicting spillover_targets
        if spillover_targets is not None and len(spillover_targets) == n and self.n_pls_directions > 0:
            proj_embs = [self.project_one(e) for e in embeddings]
            y_mean = sum(spillover_targets) / n
            y_res = [y - y_mean for y in spillover_targets]
            pls_basis = []

            cur_h = [row[:] for row in proj_embs]
            for _ in range(self.n_pls_directions):
                # Direction of maximum covariance with residual spillover target
                cov_vec = [sum(y_res[i] * cur_h[i][k] for i in range(n)) for k in range(d)]
                # Re-project to ensure machine-precision orthogonality to both nuisance_basis_ and prior PLS dirs
                for q in list(self.nuisance_basis_) + pls_basis:
                    dot = sum(a * b for a, b in zip(cov_vec, q))
                    for k in range(d):
                        cov_vec[k] -= dot * q[k]
                norm = math.sqrt(sum(x * x for x in cov_vec))
                if norm < 1e-9:
                    break
                u_dir = [x / norm for x in cov_vec]
                pls_basis.append(u_dir)

                # Deflate cur_h and y_res along u_dir
                scores = [sum(cur_h[i][k] * u_dir[k] for k in range(d)) for i in range(n)]
                s_denom = sum(s * s for s in scores) + 1e-9
                y_coef = sum(scores[i] * y_res[i] for i in range(n)) / s_denom
                for i in range(n):
                    si = scores[i]
                    y_res[i] -= y_coef * si
                    for k in range(d):
                        cur_h[i][k] -= si * u_dir[k]

            self.pls_directions_ = tuple(tuple(u) for u in pls_basis)
        else:
            self.pls_directions_ = ()

        return self

    def project_one(self, emb):
        """Project single embedding onto the null space of nuisance_basis_."""
        out = emb[:]
        for q in self.nuisance_basis_:
            dot = sum(a * b for a, b in zip(out, q))
            for k in range(len(out)):
                out[k] -= dot * q[k]
        return out

    def max_nuisance_inner_product(self, projected_emb):
        """Diagnostic check: returns max_q |<q, h_perp>| (should be < 1e-10)."""
        if not self.nuisance_basis_:
            return 0.0
        return max(abs(sum(a * b for a, b in zip(projected_emb, q))) for q in self.nuisance_basis_)

    def extract_nullspace_pls_scores(self, emb):
        """Project emb onto null space and extract low-dimensional orthogonal PLS coordinates."""
        k_dim = self.n_pls_directions
        if not emb or not self.pls_directions_:
            return [0.0] * k_dim
        h_perp = self.project_one(emb)
        coords = [sum(a * b for a, b in zip(h_perp, u)) for u in self.pls_directions_]
        if len(coords) < k_dim:
            coords.extend([0.0] * (k_dim - len(coords)))
        return coords[:k_dim]


# ------------------------------------------------------------------------------------------------------------
# Models that also read the reasons
# ------------------------------------------------------------------------------------------------------------

M4_FEATURE_NAMES = PEER_NUMERICAL_FEATURE_NAMES + (
    "srs_x_lm_net_sent",
    "srs_x_lm_unc",
    "srs_x_student_tone",
    "direct_lm_net_sent",
    "direct_student_tone",
)

# Parsimonious 5-parameter economically constrained transfer gate (shared by M5_dict and M5_core)
M5_CORE_FEATURE_NAMES = (
    "core_clean_srs_base",
    "core_shared_demand_pricing_gate",
    "core_competitive_idiosyncratic_gate",
    "core_inorganic_fx_dampener",
    "core_multi_peer_macro_impulse",
)

# 19 interpretable sign-asymmetric economic spillover parameters for M5_full
M5_FEATURE_NAMES = (
    "clean_srs_base",
    "organic_wedge_adjustment",
    "log1p_peer_count_scaled",
    "peer_srs_dispersion_scaled",
    # Positive-surprise (beat) channel transfer gates: s_+ * |z_c|
    "beat_x_c1_demand",
    "beat_x_c2_pricing",
    "beat_x_c3_comp_share",
    "beat_x_c4_supply_chain",
    "beat_x_c5_idiosyncratic",
    "beat_x_c6_inorganic",
    # Negative-surprise (miss) channel transfer gates: s_- * |z_c|
    "miss_x_c1_demand",
    "miss_x_c2_pricing",
    "miss_x_c3_comp_share",
    "miss_x_c4_supply_chain",
    "miss_x_c5_idiosyncratic",
    "miss_x_c6_inorganic",
    # Multi-peer external-shock corroboration & direct directional impulses (active even when s_j ~ 0)
    "multi_peer_concordance_x_srs",
    "direct_signed_demand_pricing_forward",
    "direct_signed_competitive_share",
)


@dataclass(frozen=True)
class TransferHyperparams:
    l2_m4: float
    l2_m5_dict: float
    l2_m5_core: float
    l2_m5_full: float
    l2_m6: float
    n_nullspace_dims: int
    primary_m5_variant: str  # "m5_core" | "m5_full"
    validation_audit: dict


def extract_embeddings_by_accession(nlp_by_accession):
    """Extract compact unique-accession `release_embedding` lookup table (zero per-edge duplication)."""
    out = {}
    for acc, sig in nlp_by_accession.items():
        emb = sig.get("release_embedding")
        if emb is not None:
            out[str(acc)] = emb
    return out


def attach_nlp_signals_to_panel(
    panel_rows, nlp_by_accession, item1_para_embs_by_accession=None, include_embeddings_in_peer_dicts=True
):
    """Enrich each announced peer record inside panel_rows with sentiment, dictionary & neural DEACS scores."""
    # Cache dictionary rule evaluations per unique 8-K accession so each release is regex-scored at most once
    dict_cache = {}
    for acc, sig in nlp_by_accession.items():
        if "dict_deacs_scores" in sig and isinstance(sig["dict_deacs_scores"], list):
            dict_cache[str(acc)] = [float(x) for x in sig["dict_deacs_scores"]]
        elif f"dict_{DEACS_CHANNELS[0]}_score" in sig:
            dict_cache[str(acc)] = [float(sig.get(f"dict_{c}_score", 0.0)) for c in DEACS_CHANNELS]
        elif sig.get("clean_narrative") or sig.get("prose_narrative"):
            dict_cache[str(acc)] = score_dictionary_deacs_channels(
                str(sig.get("clean_narrative") or sig.get("prose_narrative"))
            )

    enriched_rows = []
    for r in panel_rows:
        rc = dict(r)
        t_acc10 = str(rc.get("latest_10k_accession_pit") or "")
        target_paras = (
            item1_para_embs_by_accession.get(t_acc10, [])
            if item1_para_embs_by_accession is not None
            else []
        )

        new_peers = []
        for p in rc.get("announced_peers") or []:
            pc = dict(p)
            acc8 = str(pc.get("peer_8k_accession") or "")
            sig = nlp_by_accession.get(acc8, {})

            pc["lm_net_sentiment"] = float(sig.get("lm_net_sentiment", 0.0))
            pc["lm_unc_pct"] = float(sig.get("lm_unc_pct", 0.0))
            pc["student_tone"] = float(sig.get("student_tone", 0.0))
            ch_vec = [float(sig.get(f"stu_{c}_score", sig.get(f"{c}_score", 0.0))) for c in DEACS_CHANNELS]
            pc["deacs_scores"] = ch_vec
            pc["dict_deacs_scores"] = dict_cache.get(acc8, [0.0] * len(DEACS_CHANNELS))

            if include_embeddings_in_peer_dicts and sig.get("release_embedding") is not None:
                pc["release_embedding"] = sig.get("release_embedding")
            else:
                pc.pop("release_embedding", None)

            span_emb = sig.get("driver_span_embedding")
            w_lex = float(pc["w_tnic"])
            pc["w_routed"] = (
                round(compute_segment_routed_weight(w_lex, target_paras, span_emb, alpha=0.55), 6)
                if w_lex > 0.0
                else 0.0
            )
            new_peers.append(pc)
        rc["announced_peers"] = new_peers
        enriched_rows.append(rc)
    return enriched_rows


def build_m4_feature_vector(row, half_life_days=14.0):
    sigma_i = float(row["sigma_i_pp"])
    decay_k = math.log(2.0) / max(half_life_days, 1.0)
    peers = [p for p in (row.get("announced_peers") or []) if float(p["w_tnic"]) > 0.0]
    if not peers:
        return [0.0] * len(M4_FEATURE_NAMES)

    weights = [float(p["w_tnic"]) * math.exp(-decay_k * float(p.get("age_at_tau_days", 0.0))) for p in peers]
    denom = max(sum(weights), 1.0)
    srs_list = [float(p["peer_srs"]) for p in peers]

    w_srs = sum(w * s for w, s in zip(weights, srs_list)) / denom
    mean_s = sum(srs_list) / len(srs_list)
    disp = math.sqrt(sum((s - mean_s) ** 2 for s in srs_list) / len(srs_list)) if len(srs_list) >= 2 else 0.0

    srs_lm = sum(w * s * float(p.get("lm_net_sentiment", 0.0)) for w, s, p in zip(weights, srs_list, peers)) / denom
    srs_unc = sum(w * s * float(p.get("lm_unc_pct", 0.0)) for w, s, p in zip(weights, srs_list, peers)) / denom
    srs_tone = sum(w * s * float(p.get("student_tone", 0.0)) for w, s, p in zip(weights, srs_list, peers)) / denom
    dir_lm = sum(w * float(p.get("lm_net_sentiment", 0.0)) for w, p in zip(weights, peers)) / denom
    dir_tone = sum(w * float(p.get("student_tone", 0.0)) for w, p in zip(weights, peers)) / denom

    return [
        sigma_i * w_srs,
        sigma_i * math.log1p(len(peers)),
        sigma_i * disp,
        sigma_i * srs_lm,
        sigma_i * srs_unc,
        sigma_i * srs_tone,
        sigma_i * dir_lm,
        sigma_i * dir_tone,
    ]


def build_m5_core_feature_vector(
    row, half_life_days=14.0, use_routed_weights=False, scores_key="deacs_scores"
):
    """Construct the parsimonious 5-parameter economically constrained attribution vector."""
    sigma_i = float(row["sigma_i_pp"])
    decay_k = math.log(2.0) / max(half_life_days, 1.0)
    w_key = "w_routed" if use_routed_weights else "w_tnic"
    peers = [p for p in (row.get("announced_peers") or []) if float(p.get(w_key, p["w_tnic"])) > 0.0]
    if not peers:
        return [0.0] * len(M5_CORE_FEATURE_NAMES)

    weights = [
        float(p.get(w_key, p["w_tnic"])) * math.exp(-decay_k * float(p.get("age_at_tau_days", 0.0)))
        for p in peers
    ]
    denom = max(sum(weights), 1.0)

    ext_signs = [
        0.5 * (float((p.get(scores_key) or [0.0] * 7)[0]) + float((p.get(scores_key) or [0.0] * 7)[1]))
        for p in peers
    ]

    clean_base_acc = 0.0
    shared_gate_acc = 0.0
    comp_idio_gate_acc = 0.0
    inorganic_damp_acc = 0.0
    macro_impulse_acc = 0.0

    for idx, (w, p) in enumerate(zip(weights, peers)):
        srs = float(p["peer_srs"])
        sig_j = max(float(p.get("peer_sigma_pp", sigma_i)), 1.0)
        wedge_srs = float(p.get("organic_minus_gaap_wedge_pp", 0.0)) / sig_j
        s_clean = max(min(srs + wedge_srs, 6.0), -6.0)

        z = p.get(scores_key) or [0.0] * 7
        acts = [min(abs(float(z[c])), 1.0) for c in range(7)]

        shared_intensity = max(acts[0], acts[1], acts[6])  # c1 demand, c2 pricing/capacity, c7 run-rate
        comp_idio_intensity = max(acts[2], acts[4])  # c3 competitive share, c5 firm-specific operational
        inorganic_intensity = acts[5]  # c6 M&A / FX / accounting wedge

        clean_base_acc += w * s_clean
        shared_gate_acc += w * s_clean * shared_intensity
        comp_idio_gate_acc += w * s_clean * comp_idio_intensity
        # Positive when GAAP beat was driven by inorganic/FX boost -> negative learned beta dampens GAAP beat
        inorganic_damp_acc += w * (srs * inorganic_intensity - wedge_srs)

        concord_term = 0.0
        if len(peers) >= 2:
            others_mean = (sum(ext_signs) - ext_signs[idx]) / (len(peers) - 1)
            concord_term = (ext_signs[idx] * others_mean) * s_clean
        direct_macro = 0.50 * float(z[0]) + 0.30 * float(z[1]) + 0.20 * float(z[6])
        macro_impulse_acc += w * (direct_macro + concord_term)

    return [
        sigma_i * (clean_base_acc / denom),
        sigma_i * (shared_gate_acc / denom),
        sigma_i * (comp_idio_gate_acc / denom),
        sigma_i * (inorganic_damp_acc / denom),
        sigma_i * (macro_impulse_acc / denom),
    ]


def build_m5_feature_vector(row, half_life_days=14.0, use_routed_weights=False, scores_key="deacs_scores"):
    """Construct the 19-feature sign-asymmetric economic attribution transfer vector (`M5_full`)."""
    sigma_i = float(row["sigma_i_pp"])
    decay_k = math.log(2.0) / max(half_life_days, 1.0)
    w_key = "w_routed" if use_routed_weights else "w_tnic"
    peers = [p for p in (row.get("announced_peers") or []) if float(p.get(w_key, p["w_tnic"])) > 0.0]
    if not peers:
        return [0.0] * len(M5_FEATURE_NAMES)

    weights = [
        float(p.get(w_key, p["w_tnic"])) * math.exp(-decay_k * float(p.get("age_at_tau_days", 0.0)))
        for p in peers
    ]
    denom = max(sum(weights), 1.0)

    ext_signs = [
        0.5 * (float((p.get(scores_key) or [0.0] * 7)[0]) + float((p.get(scores_key) or [0.0] * 7)[1]))
        for p in peers
    ]

    clean_srs_acc = 0.0
    org_wedge_acc = 0.0
    beat_ch = [0.0] * 6
    miss_ch = [0.0] * 6
    conc_acc = 0.0
    dir_macro_acc = 0.0
    dir_comp_acc = 0.0
    srs_list = []

    for idx, (w, p) in enumerate(zip(weights, peers)):
        srs = float(p["peer_srs"])
        srs_list.append(srs)
        sig_j = max(float(p.get("peer_sigma_pp", sigma_i)), 1.0)
        wedge_srs = float(p.get("organic_minus_gaap_wedge_pp", 0.0)) / sig_j
        s_clean = max(min(srs + wedge_srs, 6.0), -6.0)
        s_pos = max(s_clean, 0.0)
        s_neg = min(s_clean, 0.0)

        z = p.get(scores_key) or [0.0] * 7
        acts = [min(abs(float(z[c])), 1.0) for c in range(6)]

        clean_srs_acc += w * s_clean
        org_wedge_acc += w * wedge_srs
        for c in range(6):
            beat_ch[c] += w * s_pos * acts[c]
            miss_ch[c] += w * s_neg * acts[c]

        if len(peers) >= 2:
            others_mean = (sum(ext_signs) - ext_signs[idx]) / (len(peers) - 1)
            concordance = ext_signs[idx] * others_mean
            conc_acc += w * concordance * s_clean

        dir_macro_acc += w * (0.45 * float(z[0]) + 0.35 * float(z[1]) + 0.20 * float(z[6]))
        dir_comp_acc += w * float(z[2])

    mean_s = sum(srs_list) / len(srs_list)
    disp = math.sqrt(sum((s - mean_s) ** 2 for s in srs_list) / len(srs_list)) if len(srs_list) >= 2 else 0.0

    raw_feats = [
        clean_srs_acc / denom,
        org_wedge_acc / denom,
        math.log1p(len(peers)),
        disp,
        *(v / denom for v in beat_ch),
        *(v / denom for v in miss_ch),
        conc_acc / denom,
        dir_macro_acc / denom,
        dir_comp_acc / denom,
    ]
    return [sigma_i * x for x in raw_feats]


def _build_peer_nuisance_row(peer, sector):
    srs = float(peer.get("peer_srs", 0.0))
    return [
        1.0 if sector == "airlines_transport" else 0.0,
        1.0 if sector == "enterprise_software" else 0.0,
        1.0 if sector == "medtech_industrials" else 0.0,
        1.0 if sector == "retail_consumer" else 0.0,
        1.0 if sector == "semis_hardware" else 0.0,
        float(peer.get("lm_net_sentiment", 0.0)),
        float(peer.get("lm_unc_pct", 0.0)),
        float(peer.get("student_tone", 0.0)),
        1.0 if srs > 0 else (-1.0 if srs < 0 else 0.0),
    ]


def _resolve_peer_embedding(peer, embeddings_by_accession):
    if embeddings_by_accession is not None:
        acc = str(peer.get("peer_8k_accession") or "")
        if acc in embeddings_by_accession:
            return embeddings_by_accession[acc]
    return peer.get("release_embedding")


def build_m6_nullspace_extra_features(row, projector, half_life_days=14.0, embeddings_by_accession=None):
    """Compute null-space projected ChronoBERT coordinates gated by peer surprise."""
    k_dim = projector.n_pls_directions
    sigma_i = float(row["sigma_i_pp"])
    decay_k = math.log(2.0) / max(half_life_days, 1.0)
    peers = [p for p in (row.get("announced_peers") or []) if float(p.get("w_routed", p["w_tnic"])) > 0.0]
    if not peers or not projector.pls_directions_:
        return [0.0] * k_dim

    weights = [
        float(p.get("w_routed", p["w_tnic"])) * math.exp(-decay_k * float(p.get("age_at_tau_days", 0.0)))
        for p in peers
    ]
    denom = max(sum(weights), 1.0)
    acc = [0.0] * k_dim
    for w, p in zip(weights, peers):
        srs = float(p["peer_srs"])
        coords = projector.extract_nullspace_pls_scores(_resolve_peer_embedding(p, embeddings_by_accession))
        for idx in range(k_dim):
            acc[idx] += w * srs * coords[idx]
    return [sigma_i * (v / denom) for v in acc]


def run_expanding_window_transfer_models(
    baseline_panel_rows,
    l2_m4=6.0,
    l2_m5=8.0,
    l2_m6=10.0,
    *,
    l2_m5_dict=None,
    l2_m5_core=None,
    l2_m5_full=None,
    primary_m5_variant="m5_core",
    huber_delta=1.5,
    half_life_days=14.0,
    n_nullspace_dims=4,
    min_train_rows=12,
    embeddings_by_accession=None,
):
    """Generate strictly out-of-sample monthly expanding-window predictions for M4, M5_dict, M5_core, M5_full, M5, and M6."""
    if primary_m5_variant not in {"m5_core", "m5_full"}:
        raise ValueError(f"primary_m5_variant must be 'm5_core' or 'm5_full'; got {primary_m5_variant}")

    eff_l2_dict = l2_m5_dict if l2_m5_dict is not None else l2_m5
    eff_l2_core = l2_m5_core if l2_m5_core is not None else max(l2_m5 * 0.5, 0.5)
    eff_l2_full = l2_m5_full if l2_m5_full is not None else l2_m5

    by_fold = {}
    for r in baseline_panel_rows:
        by_fold.setdefault(_resolve_fold_month(r), []).append(r)
    ordered_folds = sorted(by_fold.keys())

    output_rows = []
    history_pool = []

    last_m4_coefs = {}
    last_m5_dict_coefs = {}
    last_m5_core_coefs = {}
    last_m5_full_coefs = {}
    last_m6_coefs = {}
    fold_coef_history = []
    max_orth_err = 0.0

    m6_base_names = M5_CORE_FEATURE_NAMES if primary_m5_variant == "m5_core" else M5_FEATURE_NAMES
    m6_names = m6_base_names + tuple(f"nullspace_pls_{k+1}_x_srs" for k in range(n_nullspace_dims))

    for fold_key in ordered_folds:
        cur_rows = by_fold[fold_key]
        earliest_tau_in_fold = min(str(r["forecast_tau_et"])[:10] for r in cur_rows)

        elig_tr = [
            hr
            for hr in history_pool
            if not hr.get("is_warmup_quarter", False)
            and int(hr.get("num_announced_tnic_peers", 0)) > 0
            and str(hr["target_earliest_reveal_et"])[:10] < earliest_tau_in_fold
        ]

        if len(elig_tr) >= min_train_rows:
            projector = NullSpaceProjector(n_pls_directions=n_nullspace_dims)
            if n_nullspace_dims > 0:
                tr_embs = []
                tr_nuis = []
                tr_spill_y = []
                for hr in elig_tr:
                    y_res_norm = (float(hr["y_target_pp"]) - float(hr["pred_m3_pp"])) / max(
                        float(hr["sigma_i_pp"]), 1.0
                    )
                    sec = str(hr.get("sector", ""))
                    for p in hr.get("announced_peers") or []:
                        emb = _resolve_peer_embedding(p, embeddings_by_accession)
                        if emb and float(p.get("w_tnic", 0.0)) > 0.0 and abs(float(p.get("peer_srs", 0.0))) >= 0.25:
                            tr_embs.append(emb)
                            tr_nuis.append(_build_peer_nuisance_row(p, sec))
                            tr_spill_y.append(y_res_norm * (1.0 if float(p["peer_srs"]) >= 0 else -1.0))

                if len(tr_embs) >= min_train_rows:
                    projector.fit(tr_embs, tr_nuis, tr_spill_y)
                    sample_proj = projector.project_one(tr_embs[0])
                    max_orth_err = max(max_orth_err, projector.max_nuisance_inner_product(sample_proj))

            y_res_tr = [float(hr["y_target_pp"]) - float(hr["pred_m1_pp"]) for hr in elig_tr]
            x_m4_tr = [build_m4_feature_vector(hr, half_life_days) for hr in elig_tr]
            x_dict_tr = [
                build_m5_core_feature_vector(hr, half_life_days, False, scores_key="dict_deacs_scores")
                for hr in elig_tr
            ]
            x_core_tr = [
                build_m5_core_feature_vector(hr, half_life_days, False, scores_key="deacs_scores")
                for hr in elig_tr
            ]
            x_full_tr = [
                build_m5_feature_vector(hr, half_life_days, False, scores_key="deacs_scores")
                for hr in elig_tr
            ]

            if primary_m5_variant == "m5_core":
                x_m6_tr = [
                    build_m5_core_feature_vector(hr, half_life_days, True, scores_key="deacs_scores")
                    + build_m6_nullspace_extra_features(hr, projector, half_life_days, embeddings_by_accession)
                    for hr in elig_tr
                ]
            else:
                x_m6_tr = [
                    build_m5_feature_vector(hr, half_life_days, True, scores_key="deacs_scores")
                    + build_m6_nullspace_extra_features(hr, projector, half_life_days, embeddings_by_accession)
                    for hr in elig_tr
                ]

            mdl_m4 = RegularizedHuberModel(l2_penalty=l2_m4, huber_delta=huber_delta).fit(
                x_m4_tr, y_res_tr, M4_FEATURE_NAMES
            )
            mdl_dict = RegularizedHuberModel(l2_penalty=eff_l2_dict, huber_delta=huber_delta).fit(
                x_dict_tr, y_res_tr, M5_CORE_FEATURE_NAMES
            )
            mdl_core = RegularizedHuberModel(l2_penalty=eff_l2_core, huber_delta=huber_delta).fit(
                x_core_tr, y_res_tr, M5_CORE_FEATURE_NAMES
            )
            mdl_full = RegularizedHuberModel(l2_penalty=eff_l2_full, huber_delta=huber_delta).fit(
                x_full_tr, y_res_tr, M5_FEATURE_NAMES
            )
            mdl_m6 = RegularizedHuberModel(l2_penalty=l2_m6, huber_delta=huber_delta).fit(
                x_m6_tr, y_res_tr, m6_names
            )

            last_m4_coefs = mdl_m4.coef_dict()
            last_m5_dict_coefs = mdl_dict.coef_dict()
            last_m5_core_coefs = mdl_core.coef_dict()
            last_m5_full_coefs = mdl_full.coef_dict()
            last_m6_coefs = mdl_m6.coef_dict()

            fold_coef_history.append(
                {
                    "fold": fold_key,
                    "n_train": len(elig_tr),
                    "m5_core_coefs": last_m5_core_coefs,
                    "m5_full_coefs": last_m5_full_coefs,
                }
            )

            rev_m4 = mdl_m4.predict([build_m4_feature_vector(r, half_life_days) for r in cur_rows])
            rev_dict = mdl_dict.predict(
                [
                    build_m5_core_feature_vector(r, half_life_days, False, scores_key="dict_deacs_scores")
                    for r in cur_rows
                ]
            )
            rev_core = mdl_core.predict(
                [
                    build_m5_core_feature_vector(r, half_life_days, False, scores_key="deacs_scores")
                    for r in cur_rows
                ]
            )
            rev_full = mdl_full.predict(
                [build_m5_feature_vector(r, half_life_days, False, scores_key="deacs_scores") for r in cur_rows]
            )

            if primary_m5_variant == "m5_core":
                rev_m6 = mdl_m6.predict(
                    [
                        build_m5_core_feature_vector(r, half_life_days, True, scores_key="deacs_scores")
                        + build_m6_nullspace_extra_features(r, projector, half_life_days, embeddings_by_accession)
                        for r in cur_rows
                    ]
                )
            else:
                rev_m6 = mdl_m6.predict(
                    [
                        build_m5_feature_vector(r, half_life_days, True, scores_key="deacs_scores")
                        + build_m6_nullspace_extra_features(r, projector, half_life_days, embeddings_by_accession)
                        for r in cur_rows
                    ]
                )

            for idx, r in enumerate(cur_rows):
                rc = dict(r)
                has_p = int(r.get("num_announced_tnic_peers", 0)) > 0
                base_m1 = float(r["pred_m1_pp"])
                rc["pred_m4_pp"] = round(base_m1 + (rev_m4[idx] if has_p else 0.0), 4)
                rc["pred_m5_dict_pp"] = round(base_m1 + (rev_dict[idx] if has_p else 0.0), 4)
                rc["pred_m5_core_pp"] = round(base_m1 + (rev_core[idx] if has_p else 0.0), 4)
                rc["pred_m5_full_pp"] = round(base_m1 + (rev_full[idx] if has_p else 0.0), 4)
                rc["pred_m5_pp"] = (
                    rc["pred_m5_core_pp"] if primary_m5_variant == "m5_core" else rc["pred_m5_full_pp"]
                )
                rc["pred_m6_pp"] = round(base_m1 + (rev_m6[idx] if has_p else 0.0), 4)
                output_rows.append(rc)
        else:
            for r in cur_rows:
                rc = dict(r)
                m3 = float(r["pred_m3_pp"])
                rc["pred_m4_pp"] = m3
                rc["pred_m5_dict_pp"] = m3
                rc["pred_m5_core_pp"] = m3
                rc["pred_m5_full_pp"] = m3
                rc["pred_m5_pp"] = m3
                rc["pred_m6_pp"] = m3
                output_rows.append(rc)

        history_pool.extend(cur_rows)

    diagnostics = {
        "primary_m5_variant": primary_m5_variant,
        "monthly_folds_processed": len(ordered_folds),
        "hyperparams_used": {
            "l2_m4": l2_m4,
            "l2_m5_dict": eff_l2_dict,
            "l2_m5_core": eff_l2_core,
            "l2_m5_full": eff_l2_full,
            "l2_m6": l2_m6,
            "n_nullspace_dims": n_nullspace_dims,
            "half_life_days": half_life_days,
        },
        "last_fold_m4_coefs": last_m4_coefs,
        "last_fold_m5_dict_coefs": last_m5_dict_coefs,
        "last_fold_m5_core_coefs": last_m5_core_coefs,
        "last_fold_m5_full_coefs": last_m5_full_coefs,
        "last_fold_m5_coefs": (
            last_m5_core_coefs if primary_m5_variant == "m5_core" else last_m5_full_coefs
        ),
        "last_fold_m6_coefs": last_m6_coefs,
        "fold_coef_history": fold_coef_history,
        "max_nullspace_orthogonality_error": max_orth_err,
    }
    return output_rows, diagnostics


def tune_transfer_hyperparameters_on_validation(
    enriched_panel_rows,
    half_life_days=14.0,
    huber_delta=1.5,
    min_train_rows=12,
    l2_grid=(0.5, 2.0, 8.0, 25.0, 60.0),
    nullspace_dims_grid=(2, 4),
    embeddings_by_accession=None,
):
    """Tune L2 penalties, null-space rank, and `m5_core` vs `m5_full` strictly on `train` + `validation`.

    Physically excludes all `historical_test` (`2024`) and `prospective_post_cutoff_holdout` (`2025-2026`)
    rows before running any candidate configuration so test/holdout splits are evaluated strictly once.
    """
    dev_rows = [r for r in enriched_panel_rows if str(r.get("split_name")) in {"train", "validation"}]
    assert all(str(r.get("split_name")) in {"train", "validation"} for r in dev_rows)

    val_act_check = filter_evaluation_slice(dev_rows, ("validation",), require_announced_peer=True)
    if len(val_act_check) < 4:
        return TransferHyperparams(
            l2_m4=6.0,
            l2_m5_dict=6.0,
            l2_m5_core=4.0,
            l2_m5_full=10.0,
            l2_m6=10.0,
            n_nullspace_dims=4,
            primary_m5_variant="m5_core",
            validation_audit={"status": "insufficient_validation_rows_used_defaults", "n_val": len(val_act_check)},
        )

    best_l2 = {"m4": 6.0, "m5_dict": 6.0, "m5_core": 4.0, "m5_full": 10.0}
    best_mae = {"m4": float("inf"), "m5_dict": float("inf"), "m5_core": float("inf"), "m5_full": float("inf")}
    grid_records = []

    # Sweep L2 grid once in parallel across M4, M5_dict, M5_core, M5_full (with n_nullspace_dims=0 for speed)
    for cand_l2 in sorted(l2_grid, reverse=True):
        scored_dev, _ = run_expanding_window_transfer_models(
            dev_rows,
            l2_m4=cand_l2,
            l2_m5_dict=cand_l2,
            l2_m5_core=cand_l2,
            l2_m5_full=cand_l2,
            l2_m6=cand_l2,
            primary_m5_variant="m5_core",
            huber_delta=huber_delta,
            half_life_days=half_life_days,
            n_nullspace_dims=0,
            min_train_rows=min_train_rows,
            embeddings_by_accession=embeddings_by_accession,
        )
        val_sl = filter_evaluation_slice(scored_dev, ("validation",), require_announced_peer=True)
        rep = evaluate_model_ladder(
            val_sl, model_keys=("m3", "m4", "m5_dict", "m5_core", "m5_full"), benchmark_key="m3", n_boot=0
        )
        rec = {"l2": cand_l2}
        for mk in ("m4", "m5_dict", "m5_core", "m5_full"):
            mae_v = float(rep["models"][mk]["quarter_equal_mae_pp"])
            rec[f"val_{mk}_mae_pp"] = mae_v
            if mae_v < best_mae[mk] - 1e-6:
                best_mae[mk] = mae_v
                best_l2[mk] = cand_l2
        grid_records.append(rec)

    # Parsimony rule: prefer 5-param m5_core unless 19-param m5_full improves Validation MAE by >= 0.01 pp
    primary_variant = "m5_full" if (best_mae["m5_full"] < best_mae["m5_core"] - 0.01) else "m5_core"

    # Sweep (l2_m6, n_nullspace_dims) given selected primary_m5_variant
    best_l2_m6 = 10.0
    best_k_pls = 2
    best_m6_mae = float("inf")
    m6_grid_records = []

    for cand_k in sorted(nullspace_dims_grid):
        for cand_l2_m6 in sorted(l2_grid, reverse=True):
            scored_m6, _ = run_expanding_window_transfer_models(
                dev_rows,
                l2_m4=best_l2["m4"],
                l2_m5_dict=best_l2["m5_dict"],
                l2_m5_core=best_l2["m5_core"],
                l2_m5_full=best_l2["m5_full"],
                l2_m6=cand_l2_m6,
                primary_m5_variant=primary_variant,
                huber_delta=huber_delta,
                half_life_days=half_life_days,
                n_nullspace_dims=cand_k,
                min_train_rows=min_train_rows,
                embeddings_by_accession=embeddings_by_accession,
            )
            val_sl = filter_evaluation_slice(scored_m6, ("validation",), require_announced_peer=True)
            rep_m6 = evaluate_model_ladder(val_sl, model_keys=("m3", "m6"), benchmark_key="m3", n_boot=0)
            m6_mae = float(rep_m6["models"]["m6"]["quarter_equal_mae_pp"])
            m6_grid_records.append({"n_nullspace_dims": cand_k, "l2_m6": cand_l2_m6, "val_m6_mae_pp": m6_mae})
            if m6_mae < best_m6_mae - 1e-6:
                best_m6_mae = m6_mae
                best_l2_m6 = cand_l2_m6
                best_k_pls = cand_k

    return TransferHyperparams(
        l2_m4=best_l2["m4"],
        l2_m5_dict=best_l2["m5_dict"],
        l2_m5_core=best_l2["m5_core"],
        l2_m5_full=best_l2["m5_full"],
        l2_m6=best_l2_m6,
        n_nullspace_dims=best_k_pls,
        primary_m5_variant=primary_variant,
        validation_audit={
            "status": "tuned_strictly_on_validation_2022_2023",
            "dev_rows_used": len(dev_rows),
            "val_actionable_rows": len(val_act_check),
            "selected_primary_m5_variant": primary_variant,
            "best_val_maes_pp": {**{k: round(v, 4) for k, v in best_mae.items()}, "m6": round(best_m6_mae, 4)},
            "l2_grid_results": grid_records,
            "m6_grid_results": m6_grid_records,
        },
    )
