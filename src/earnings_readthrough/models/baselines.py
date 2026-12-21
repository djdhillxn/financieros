"""Strictly Nested Expanding-Window Numerical Baselines (`M0`, `M1`, `M2`, `M3`) & Validation Tuner.

Model hierarchy (evaluated on identical target-quarter observations):
  - M0: Own historical YoY growth lags (t-1..t-4), QoQ acceleration, trailing volatility,
        log trailing 4Q revenue, fiscal quarter indicators, and prior-quarter SIC-3 median growth
        (plus an optional LightGBM nonlinear own-history challenger on Colab).
  - M1: M0 + Target's own prior-quarter management revenue guidance (midpoint implied YoY growth,
        availability mask, and guidance range width).
        Crucially, expanding-window out-of-sample M1 predictions freeze every firm's pre-season
        expectation `y_hat_M1`, defining each announcing peer's standardized surprise:
          `s_tilde_{j,t} = (y_{j,t}^{8-K} - y_hat_M1_{j,t}) / sigma_{j,t_0}`.
  - M2: M1 residual model adding recency-decayed SIC-3 peer numerical surprises.
  - M3: M1 residual model replacing SIC-3 peers with point-in-time 10-K Item 1 (`OpenTNIC-PIT`)
        product-similarity peer surprises. This is the primary numbers-only hurdle.

Phase C Enhancements:
  - Steps walk-forward folds chronologically by monthly forecast-freeze cohort (`tau_month = YYYY-MM`)
    so August off-cycle forecasts train on July reveals and October forecasts train on August reveals.
  - Provides `tune_baseline_hyperparameters_on_validation` which physically strips out `2024` and
    `2025-2026` holdout rows before selecting `(l2_own_history, l2_spillover, half_life_days)`
    strictly on `validation` (`2022-2023`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from earnings_readthrough.eval.metrics import evaluate_model_ladder, filter_evaluation_slice
from earnings_readthrough.models.linear_huber import RegularizedHuberModel

M0_FEATURE_NAMES: tuple[str, ...] = (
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

M1_EXTRA_FEATURE_NAMES: tuple[str, ...] = (
    "has_prior_guidance",
    "prior_guidance_diff_from_lag1",
    "prior_guidance_width_active",
)

PEER_NUMERICAL_FEATURE_NAMES: tuple[str, ...] = (
    "weighted_peer_srs_scaled",
    "log1p_peer_count_scaled",
    "peer_srs_dispersion_scaled",
)


@dataclass(frozen=True)
class BaselineHyperparams:
    l2_own_history: float
    l2_spillover: float
    half_life_days: float
    validation_audit: dict[str, Any]


def _resolve_fold_month(row: dict[str, Any]) -> str:
    tm = row.get("tau_month")
    if tm:
        return str(tm)[:7]
    return str(row["forecast_tau_et"])[:7]


def extract_m0_features(row: dict[str, Any]) -> list[float]:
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


def extract_m1_features(row: dict[str, Any]) -> list[float]:
    base = extract_m0_features(row)
    has_g = float(row.get("has_prior_guidance", 0))
    g_diff = has_g * (float(row.get("prior_guidance_yoy_pp", 0.0)) - float(row["y_lag1_pp"]))
    g_width = has_g * float(row.get("prior_guidance_width_pp", 0.0))
    return base + [has_g, g_diff, g_width]


def compute_peer_numerical_spillover_features(
    row: dict[str, Any],
    m1_baseline_by_cik_q: dict[tuple[str, str], tuple[float, float]],
    mode: str = "tnic",  # "sic3" | "tnic"
    half_life_days: float = 14.0,
) -> list[float]:
    """Aggregate recency-decayed standardized peer surprises scaled back into target sigma_i units."""
    sigma_i = float(row["sigma_i_pp"])
    cal_q = str(row["calendar_quarter"])
    decay_k = math.log(2.0) / max(half_life_days, 1.0)

    peers = row.get("announced_peers") or []
    active_weights: list[float] = []
    active_srs: list[float] = []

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
    panel_rows: list[dict[str, Any]],
    min_warmup_quarters: int = 4,
    l2_own_history: float = 2.0,
    l2_spillover: float = 5.0,
    huber_delta: float = 1.5,
    half_life_days: float = 14.0,
    include_lgbm_challenger: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate strictly out-of-sample monthly expanding-window predictions for M0, M1, M2, and M3.

    Enforces temporal causality across monthly folds `m`: when predicting fold `m`, training rows
    consist exclusively of prior forecasts whose target reveal timestamp occurred strictly before
    the earliest forecast timestamp `tau` in fold `m`.
    """
    distinct_cal_qs = sorted({str(r["calendar_quarter"]) for r in panel_rows})
    warmup_cal_qs = set(distinct_cal_qs[:min_warmup_quarters])

    by_fold: dict[str, list[dict[str, Any]]] = {}
    for r in panel_rows:
        by_fold.setdefault(_resolve_fold_month(r), []).append(r)
    ordered_folds = sorted(by_fold.keys())

    # Pass 1: Monthly walk-forward expanding window for M0 and M1
    m1_lookup: dict[tuple[str, str], tuple[float, float]] = {}
    stage1_rows: list[dict[str, Any]] = []
    history_pool: list[dict[str, Any]] = []

    last_m0_coefs: dict[str, float] = {}
    last_m1_coefs: dict[str, float] = {}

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

            preds_lgbm: list[float] | None = None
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
    by_fold_s1: dict[str, list[dict[str, Any]]] = {}
    for r in stage1_rows:
        by_fold_s1.setdefault(_resolve_fold_month(r), []).append(r)

    final_rows: list[dict[str, Any]] = []
    spill_pool: list[dict[str, Any]] = []
    last_m2_coefs: dict[str, float] = {}
    last_m3_coefs: dict[str, float] = {}
    m3_fold_history: list[dict[str, Any]] = []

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
            enriched_peers: list[dict[str, Any]] = []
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
    panel_rows: list[dict[str, Any]],
    min_warmup_quarters: int = 4,
    huber_delta: float = 1.5,
    l2_own_grid: tuple[float, ...] = (0.5, 2.0, 8.0, 25.0),
    l2_spill_grid: tuple[float, ...] = (1.0, 5.0, 15.0, 40.0),
    half_life_grid: tuple[float, ...] = (7.0, 14.0, 28.0),
) -> BaselineHyperparams:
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
    own_grid_log: list[dict[str, float]] = []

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
    spill_grid_log: list[dict[str, float]] = []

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
