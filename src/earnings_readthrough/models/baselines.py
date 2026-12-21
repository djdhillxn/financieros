"""Strictly Nested Expanding-Window Numerical Baselines (`M0`, `M1`, `M2`, `M3`).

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
"""

from __future__ import annotations

import math
from typing import Any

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
    # Express guidance relative to y_lag1 when active sohas_g=0 cleanly zeroes the interaction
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
        # Equal/decay-normalized average with shrinkage for SIC-3 peers
        denom = sum(active_weights) + 1.0
    else:
        # w_tnic is already shrinkage-normalized across top-K peers; preserve magnitude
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
    """Generate strictly out-of-sample expanding-window predictions for M0, M1, M2, and M3.

    Enforces temporal causality across folds: when predicting quarter `q`, training rows
    consist exclusively of prior quarters `q_prev < q` whose target reveal timestamp occurred
    strictly before the earliest forecast timestamp `tau` in quarter `q`.
    """
    by_q: dict[str, list[dict[str, Any]]] = {}
    for r in panel_rows:
        by_q.setdefault(str(r["calendar_quarter"]), []).append(r)
    ordered_qs = sorted(by_q.keys())

    # Pass 1: Walk-forward expanding window for M0 and M1 (establishing frozen pre-season expectations)
    m1_lookup: dict[tuple[str, str], tuple[float, float]] = {}
    stage1_rows: list[dict[str, Any]] = []
    history_pool: list[dict[str, Any]] = []

    last_m0_coefs: dict[str, float] = {}
    last_m1_coefs: dict[str, float] = {}

    for q_idx, cal_q in enumerate(ordered_qs):
        cur_rows = by_q[cal_q]
        earliest_tau_in_q = min(str(r["forecast_tau_et"])[:10] for r in cur_rows)

        # Strictly filter history_pool so target outcomes were revealed BEFORE earliest_tau_in_q
        eligible_train = [
            hr for hr in history_pool if str(hr["target_earliest_reveal_et"])[:10] < earliest_tau_in_q
        ]

        if q_idx >= min_warmup_quarters and len(eligible_train) >= 20:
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
            # Cold-start burn-in quarters: simple persistence fallback (never scored in val/test)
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
            rc["pred_m0_pp"] = round(preds_m0[idx], 4)
            rc["pred_m1_pp"] = round(preds_m1[idx], 4)
            if preds_lgbm is not None:
                rc["pred_m1_lgbm_pp"] = round(preds_lgbm[idx], 4)
            rc["is_warmup_quarter"] = q_idx < min_warmup_quarters
            m1_entry = (preds_m1[idx], float(r["sigma_i_pp"]))
            m1_lookup[(str(r["cik"]), str(r["period_end"])[:10])] = m1_entry
            m1_lookup[(str(r["cik"]), cal_q)] = m1_entry
            stage1_rows.append(rc)

        history_pool.extend(cur_rows)

    # Pass 2: Walk-forward expanding window for M2 (SIC-3 spillover) and M3 (OpenTNIC-PIT spillover)
    # Predicted as regularized Huber residual revisions on top of frozen M1 (`y - pred_m1_pp`)!
    by_q_s1: dict[str, list[dict[str, Any]]] = {}
    for r in stage1_rows:
        by_q_s1.setdefault(str(r["calendar_quarter"]), []).append(r)

    final_rows: list[dict[str, Any]] = []
    spill_pool: list[dict[str, Any]] = []
    last_m2_coefs: dict[str, float] = {}
    last_m3_coefs: dict[str, float] = {}

    for q_idx, cal_q in enumerate(ordered_qs):
        cur_rows = by_q_s1[cal_q]
        earliest_tau_in_q = min(str(r["forecast_tau_et"])[:10] for r in cur_rows)

        # Attach peer spillover feature vectors to current quarter rows
        for r in cur_rows:
            r["_x_m2"] = compute_peer_numerical_spillover_features(
                r, m1_lookup, mode="sic3", half_life_days=half_life_days
            )
            r["_x_m3"] = compute_peer_numerical_spillover_features(
                r, m1_lookup, mode="tnic", half_life_days=half_life_days
            )
            # Also annotate each peer entry with its standardized surprise s_tilde_j for M4-M6!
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
            and str(hr["target_earliest_reveal_et"])[:10] < earliest_tau_in_q
        ]

        if len(elig_spill_tr) >= 25:
            y_res_tr = [float(hr["y_target_pp"]) - float(hr["pred_m1_pp"]) for hr in elig_spill_tr]
            mdl_m2 = RegularizedHuberModel(l2_penalty=l2_spillover, huber_delta=huber_delta).fit(
                [hr["_x_m2"] for hr in elig_spill_tr], y_res_tr, PEER_NUMERICAL_FEATURE_NAMES
            )
            mdl_m3 = RegularizedHuberModel(l2_penalty=l2_spillover, huber_delta=huber_delta).fit(
                [hr["_x_m3"] for hr in elig_spill_tr], y_res_tr, PEER_NUMERICAL_FEATURE_NAMES
            )
            last_m2_coefs = mdl_m2.coef_dict()
            last_m3_coefs = mdl_m3.coef_dict()

            rev_m2 = mdl_m2.predict([r["_x_m2"] for r in cur_rows])
            rev_m3 = mdl_m3.predict([r["_x_m3"] for r in cur_rows])
        else:
            rev_m2 = [0.0] * len(cur_rows)
            rev_m3 = [0.0] * len(cur_rows)

        for idx, r in enumerate(cur_rows):
            rc = {k: v for k, v in r.items() if not k.startswith("_")}
            # When a target has 0 announced peers at tau, spillover revision is strictly 0.0 (coincides with M1)
            dm2 = rev_m2[idx] if int(r["num_announced_sic3_peers"]) > 0 else 0.0
            dm3 = rev_m3[idx] if int(r["num_announced_tnic_peers"]) > 0 else 0.0
            rc["pred_m2_pp"] = round(float(r["pred_m1_pp"]) + dm2, 4)
            rc["pred_m3_pp"] = round(float(r["pred_m1_pp"]) + dm3, 4)
            final_rows.append(rc)

        spill_pool.extend(cur_rows)

    diagnostics = {
        "quarters_processed": len(ordered_qs),
        "total_panel_rows": len(final_rows),
        "last_fold_m0_coefs": last_m0_coefs,
        "last_fold_m1_coefs": last_m1_coefs,
        "last_fold_m2_coefs": last_m2_coefs,
        "last_fold_m3_coefs": last_m3_coefs,
    }
    return final_rows, diagnostics
