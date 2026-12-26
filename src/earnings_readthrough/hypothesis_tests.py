"""Tests that could prove the first-peer result wrong.

  - Slopes: does a surprise explained by demand carry over more than one explained by competition?
  - Challenge 1: swap the reasons between releases of the same industry and quarter, and refit. The gain
    should go.
  - Challenge 2: can boosted trees, extra terms without a reason, or plain word rules do as well?
  - Challenge 3: leave out one year, one industry, the most used source or recast figures; wait two more
    business days; and split by whether growth and surprise point the same way.
  - Casebook: the largest wins and the largest misses, for either study.
"""

import math
import random
import statistics
import time

from earnings_readthrough.clock import (
    compute_quarter_end_training_cutoff_et, end_of_day_et, is_training_row_revealed_by_quarter_freeze,
    next_edgar_business_day, parse_iso_et,
)
from earnings_readthrough.evaluation import (
    _linear_quantile, bartlett_fixed_b_har_test, circular_block_bootstrap_ci, evaluate_model_ladder,
    evaluate_v2_headline_decision_criteria, ewc_har_mean_test, filter_evaluation_slice, newey_west_mean_se,
)
from earnings_readthrough.gates import classify_v2_empirical_outcome_taxonomy
from earnings_readthrough.models import (
    A_FEATURE_NAMES, RegularizedHuberModel, TrainingFoldPreprocessor, run_quarterly_revision_ladder,
)

try:
    import numpy as _np
except ImportError:
    _np = None


# ------------------------------------------------------------------------------------------------------------
# Does demand news carry over more than competition news?
# ------------------------------------------------------------------------------------------------------------


def _resolve_source_release_key(row):
    """Resolve unique primary source disclosure key so multi-target fan-out never inflates source support."""
    acc = row.get("primary_source_8k_accession")
    if acc:
        return str(acc)
    scik = row.get("primary_source_cik")
    if scik:
        return f"{scik}_{row.get('calendar_quarter', '')}"
    return f"{row.get('cik', '')}_{row.get('calendar_quarter', '')}"


def evaluate_h2_directional_transfer_slopes(
    enriched_rows,
    *,
    common_l2_penalty=0.1,
    huber_delta_pp=5.0,
    winsorize_quantiles=(0.01, 0.99),
    active_interactions=("D", "C"),
    eval_splits=("historical_test",),
    h2_enabled_by_qc=True,
    min_warmup_quarters=4,
    min_train_rows=12,
    min_positive_train_support=5,
    min_eval_quarters=2,
    n_boot=5000,
):
    """Compute matched-quarter counterfactual marginal transfer slopes (`+1 pp` vs `0 pp` peer surprise)
    under median positive `D`-only `(m^+_D, 0, 0)` vs median positive `C`-only `(0, m^+_C, 0)` explanations.
    """
    if (not h2_enabled_by_qc) or ("D" not in active_interactions) or ("C" not in active_interactions):
        return {
            "status": "withheld_by_pre_test_qc_gate_c_contingency",
            "h2_evaluated": False,
            "reason": "QC Gate 3 dropped C before testing or active_interactions excludes C.",
        }

    by_q = {}
    for r in enriched_rows:
        by_q.setdefault(str(r["calendar_quarter"]), []).append(r)
    ordered_qs = sorted(by_q.keys())
    warmup_qs = set(ordered_qs[:min_warmup_quarters])
    eval_set = set(eval_splits)
    g_feature_names = A_FEATURE_NAMES + tuple(f"source_s_x_{lbl}" for lbl in active_interactions)

    history_pool = []
    q_slope_d = []
    q_slope_c = []
    q_slope_neutral = []
    q_slope_diff_dc = []
    quarterly_breakdown = {}

    realized_d_ratios = []
    realized_c_ratios = []
    eval_pos_d_sources = set()
    eval_pos_c_sources = set()

    for cal_q in ordered_qs:
        cur_rows = by_q[cal_q]
        freeze_cutoff_et, earliest_tau_et = compute_quarter_end_training_cutoff_et(cal_q, cur_rows)
        is_warmup = cal_q in warmup_qs

        elig_tr = [
            hr
            for hr in history_pool
            if is_training_row_revealed_by_quarter_freeze(hr, cal_q, freeze_cutoff_et, earliest_tau_et)
        ]

        cur_eval = [
            cr
            for cr in cur_rows
            if (not is_warmup)
            and str(cr.get("split_name")) in eval_set
            and int(cr.get("num_announced_tnic_peers", 0)) >= 1
        ]

        if cur_eval and len(elig_tr) >= min_train_rows:
            # Deduplicate training support by DISTINCT primary source disclosure (immune to target fan-out!)
            pos_d_by_src = {}
            pos_c_by_src = {}
            for hr in elig_tr:
                s_key = _resolve_source_release_key(hr)
                d_hr = float(hr.get("source_D_score", 0.0))
                c_hr = float(hr.get("source_C_score", 0.0))
                if d_hr > 0.0 and s_key not in pos_d_by_src:
                    pos_d_by_src[s_key] = d_hr
                if c_hr > 0.0 and s_key not in pos_c_by_src:
                    pos_c_by_src[s_key] = c_hr

            pos_d_vals = list(pos_d_by_src.values())
            pos_c_vals = list(pos_c_by_src.values())
            if len(pos_d_vals) >= min_positive_train_support and len(pos_c_vals) >= min_positive_train_support:
                med_pos_d = float(statistics.median(pos_d_vals))
                med_pos_c = float(statistics.median(pos_c_vals))

                pre = TrainingFoldPreprocessor(
                    q_low=winsorize_quantiles[0], q_high=winsorize_quantiles[1]
                ).fit(elig_tr)
                tr_g = [pre.build_model_vectors(hr, active_interactions=active_interactions)["g"] for hr in elig_tr]
                r_tr = [
                    float(
                        hr.get(
                            "r_target_revision_pp",
                            float(hr["y_target_pp"]) - float(hr.get("b_target_pp", hr["y_lag1_pp"])),
                        )
                    )
                    for hr in elig_tr
                ]
                mdl_g = RegularizedHuberModel(
                    l2_penalty=common_l2_penalty,
                    huber_delta=huber_delta_pp,
                    use_mean_loss_and_fixed_delta=True,
                ).fit(tr_g, r_tr, g_feature_names)

                # Build counterfactual feature matrices across all matched rows in quarter `cal_q`
                x_d_s1 = [
                    pre.build_model_vectors(
                        cr,
                        active_interactions=active_interactions,
                        override_source_s_pp=1.0,
                        override_dcf=(med_pos_d, 0.0, 0.0),
                    )["g"]
                    for cr in cur_eval
                ]
                x_d_s0 = [
                    pre.build_model_vectors(
                        cr,
                        active_interactions=active_interactions,
                        override_source_s_pp=0.0,
                        override_dcf=(med_pos_d, 0.0, 0.0),
                    )["g"]
                    for cr in cur_eval
                ]
                x_c_s1 = [
                    pre.build_model_vectors(
                        cr,
                        active_interactions=active_interactions,
                        override_source_s_pp=1.0,
                        override_dcf=(0.0, med_pos_c, 0.0),
                    )["g"]
                    for cr in cur_eval
                ]
                x_c_s0 = [
                    pre.build_model_vectors(
                        cr,
                        active_interactions=active_interactions,
                        override_source_s_pp=0.0,
                        override_dcf=(0.0, med_pos_c, 0.0),
                    )["g"]
                    for cr in cur_eval
                ]
                x_0_s1 = [
                    pre.build_model_vectors(
                        cr,
                        active_interactions=active_interactions,
                        override_source_s_pp=1.0,
                        override_dcf=(0.0, 0.0, 0.0),
                    )["g"]
                    for cr in cur_eval
                ]
                x_0_s0 = [
                    pre.build_model_vectors(
                        cr,
                        active_interactions=active_interactions,
                        override_source_s_pp=0.0,
                        override_dcf=(0.0, 0.0, 0.0),
                    )["g"]
                    for cr in cur_eval
                ]

                p_d1, p_d0 = mdl_g.predict(x_d_s1), mdl_g.predict(x_d_s0)
                p_c1, p_c0 = mdl_g.predict(x_c_s1), mdl_g.predict(x_c_s0)
                p_01, p_00 = mdl_g.predict(x_0_s1), mdl_g.predict(x_0_s0)

                sd_q = sum(a - b for a, b in zip(p_d1, p_d0)) / len(cur_eval)
                sc_q = sum(a - b for a, b in zip(p_c1, p_c0)) / len(cur_eval)
                s0_q = sum(a - b for a, b in zip(p_01, p_00)) / len(cur_eval)
                diff_q = sd_q - sc_q

                q_slope_d.append(sd_q)
                q_slope_c.append(sc_q)
                q_slope_neutral.append(s0_q)
                q_slope_diff_dc.append(diff_q)

                quarterly_breakdown[cal_q] = {
                    "n_targets": len(cur_eval),
                    "n_distinct_pos_D_train_sources": len(pos_d_vals),
                    "n_distinct_pos_C_train_sources": len(pos_c_vals),
                    "median_pos_D_train": round(med_pos_d, 4),
                    "median_pos_C_train": round(med_pos_c, 4),
                    "marginal_slope_D_pp_per_1pp": round(sd_q, 4),
                    "marginal_slope_C_pp_per_1pp": round(sc_q, 4),
                    "marginal_slope_neutral_pp_per_1pp": round(s0_q, 4),
                    "slope_gap_D_minus_C": round(diff_q, 4),
                }

                # Empirical realized transfer check on non-trivial surprises (|s| >= 1.0 pp)
                for cr in cur_eval:
                    sk_eval = _resolve_source_release_key(cr)
                    d_v = float(cr.get("source_D_score", 0.0))
                    c_v = float(cr.get("source_C_score", 0.0))
                    if d_v > 0.0:
                        eval_pos_d_sources.add(sk_eval)
                    if c_v > 0.0:
                        eval_pos_c_sources.add(sk_eval)
                    s_val = float(cr.get("primary_source_surprise_pp", 0.0))
                    if abs(s_val) < 1.0:
                        continue
                    r_val = float(
                        cr.get(
                            "r_target_revision_pp",
                            float(cr["y_target_pp"]) - float(cr.get("b_target_pp", cr["y_lag1_pp"])),
                        )
                    )
                    if d_v > 0.0 and c_v == 0.0:
                        realized_d_ratios.append(r_val / s_val)
                    elif c_v > 0.0 and d_v == 0.0:
                        realized_c_ratios.append(r_val / s_val)

        history_pool.extend(cur_rows)

    if len(q_slope_diff_dc) < max(1, int(min_eval_quarters)):
        return {
            "status": (
                "withheld_insufficient_common_support"
                if not q_slope_diff_dc
                else "withheld_insufficient_evaluated_quarters"
            ),
            "h2_evaluated": False,
            "n_quarters_meeting_support": len(q_slope_diff_dc),
            "reason": (
                f"Fewer than {min_positive_train_support} distinct positive D or C training source disclosures "
                f"(or fewer than {min_eval_quarters} qualifying evaluation quarters)."
            ),
        }

    mean_d, se_d, t_d, p_har_d, _ = bartlett_fixed_b_har_test(q_slope_d)
    mean_c, se_c, t_c, p_har_c, _ = bartlett_fixed_b_har_test(q_slope_c)
    mean_0, _, _ = newey_west_mean_se(q_slope_neutral)
    mean_diff, se_diff, t_diff, p_har_diff, har_df = bartlett_fixed_b_har_test(q_slope_diff_dc)
    _, ewc_se_diff, ewc_t_diff, ewc_p_diff, ewc_df = ewc_har_mean_test(q_slope_diff_dc)

    ci_d_lo, ci_d_hi, p_d = circular_block_bootstrap_ci(q_slope_d, block_size=2, n_boot=n_boot, seed=42)
    ci_c_lo, ci_c_hi, p_c = circular_block_bootstrap_ci(q_slope_c, block_size=2, n_boot=n_boot, seed=43)
    ci_diff_lo, ci_diff_hi, p_diff = circular_block_bootstrap_ci(
        q_slope_diff_dc, block_size=2, n_boot=n_boot, seed=44
    )
    ci4_diff_lo, ci4_diff_hi, p4_diff = circular_block_bootstrap_ci(
        q_slope_diff_dc, block_size=4, n_boot=n_boot, seed=45
    )

    h2a_ordering_ok = bool(mean_diff > 0.0 and ci_diff_lo > 0.0)
    h2b_negative_c_ok = bool(mean_c < 0.0 and ci_c_hi < 0.0)

    if h2b_negative_c_ok:
        comp_regime = "genuinely_negative_competitive_transfer"
    elif h2a_ordering_ok:
        comp_regime = "attenuated_or_null_transfer_relative_to_shared_demand"
    else:
        comp_regime = "indistinguishable_on_available_sample"

    return {
        "status": "evaluated",
        "h2_evaluated": True,
        "n_quarters_evaluated": len(q_slope_diff_dc),
        "n_distinct_eval_pos_D_sources": len(eval_pos_d_sources),
        "n_distinct_eval_pos_C_sources": len(eval_pos_c_sources),
        "low_eval_C_source_warning": len(eval_pos_c_sources) < 3,
        "mean_marginal_slope_shared_demand_D": round(mean_d, 4),
        "slope_D_circular_2q_95ci": [round(ci_d_lo, 4), round(ci_d_hi, 4)],
        "slope_D_boot_p_value": round(p_d, 4),
        "slope_D_newey_west_t": round(t_d, 3),
        "slope_D_fixed_b_har_p_value": round(p_har_d, 4),
        "mean_marginal_slope_competition_C": round(mean_c, 4),
        "slope_C_circular_2q_95ci": [round(ci_c_lo, 4), round(ci_c_hi, 4)],
        "slope_C_boot_p_value": round(p_c, 4),
        "slope_C_newey_west_t": round(t_c, 3),
        "slope_C_fixed_b_har_p_value": round(p_har_c, 4),
        "mean_marginal_slope_neutral_no_driver": round(mean_0, 4),
        "h2_slope_gap_D_minus_C": round(mean_diff, 4),
        "h2_slope_gap_circular_2q_95ci": [round(ci_diff_lo, 4), round(ci_diff_hi, 4)],
        "h2_slope_gap_circular_4q_95ci": [round(ci4_diff_lo, 4), round(ci4_diff_hi, 4)],
        "h2_slope_gap_boot_p_value": round(p_diff, 4),
        "h2_slope_gap_4q_boot_p_value": round(p4_diff, 4),
        "h2_slope_gap_newey_west_se": round(se_diff, 4),
        "h2_slope_gap_newey_west_t": round(t_diff, 3),
        "h2_slope_gap_fixed_b_har_p_value": round(p_har_diff, 4),
        "h2_slope_gap_fixed_b_df": round(har_df, 2),
        "h2_slope_gap_ewc_har_se": round(ewc_se_diff, 4),
        "h2_slope_gap_ewc_har_t": round(ewc_t_diff, 3),
        "h2_slope_gap_ewc_har_p_value": round(ewc_p_diff, 4),
        "h2_slope_gap_ewc_har_df": ewc_df,
        "h2_directional_ordering_supported": h2a_ordering_ok,
        "h2a_directional_ordering_supported": h2a_ordering_ok,
        "h2b_negative_competitive_transfer_supported": h2b_negative_c_ok,
        "competitive_transfer_regime": comp_regime,
        "realized_unconditional_ratio_check": {
            "n_pure_D_events_abs_s_ge_1pp": len(realized_d_ratios),
            "median_realized_r_over_s_pure_D": round(float(statistics.median(realized_d_ratios)), 4)
            if realized_d_ratios
            else None,
            "n_pure_C_events_abs_s_ge_1pp": len(realized_c_ratios),
            "median_realized_r_over_s_pure_C": round(float(statistics.median(realized_c_ratios)), 4)
            if realized_c_ratios
            else None,
        },
        "quarterly_slopes": quarterly_breakdown,
    }


# ------------------------------------------------------------------------------------------------------------
# Challenges for the first-peer models
# ------------------------------------------------------------------------------------------------------------


def extract_f5_wins_and_failures_casebook(scored_rows, eval_splits, top_k=20):
    """Extract the top K dated wins AND top K dated failure cases (`Model G vs Model A` in V2, `M5 vs M3` in V1)."""
    sl = filter_evaluation_slice(scored_rows, eval_splits, require_announced_peer=True)
    if not sl:
        return {
            "comparison_mode": "empty",
            "top_wins_g_over_a": [],
            "top_failures_g_worse_than_a": [],
            "top_wins_m5_over_m3": [],
            "top_failures_m5_worse_than_m3": [],
        }

    is_v2 = ("pred_g_pp" in sl[0]) and ("pred_a_pp" in sl[0])
    cases = []

    if is_v2:
        for r in sl:
            y = float(r["y_target_pp"])
            b_t = float(r.get("b_target_pp", r.get("pred_p_pp", r.get("y_lag1_pp", 0.0))))
            p_p = float(r.get("pred_p_pp", b_t))
            p_o = float(r.get("pred_o_pp", r.get("pred_m1_pp", p_p)))
            p_n = float(r.get("pred_n_pp", r.get("pred_m3_pp", p_o)))
            p_ngbt = float(r.get("pred_n_gbt_pp", p_n))
            p_a = float(r["pred_a_pp"])
            p_gcap = float(r.get("pred_g_capacity_pp", p_a))
            p_gdict = float(r.get("pred_g_dict_pp", r.get("pred_m5_dict_pp", p_a)))
            p_g = float(r["pred_g_pp"])

            gain_g_vs_a = abs(y - p_a) - abs(y - p_g)
            gain_g_vs_n = abs(y - p_n) - abs(y - p_g)
            if abs(p_g - p_a) < 1e-4 and abs(p_g - p_n) < 1e-4:
                continue

            sic_v = int(r.get("sic", 0) or 0)
            sic2_v = _resolve_v2_sic2(r)
            peers = r.get("announced_peers") or []
            p0 = peers[0] if peers else {}

            cases.append(
                {
                    "calendar_quarter": str(r["calendar_quarter"]),
                    "sector": str(r.get("sector") or f"sic_{sic2_v}"),
                    "sic": sic_v,
                    "sic2": sic2_v,
                    "target_ticker": str(r.get("ticker", r["cik"])),
                    "target_cik": str(r["cik"]),
                    "forecast_tau_et": str(r["forecast_tau_et"]),
                    "target_reveal_et": str(r["target_earliest_reveal_et"]),
                    "actual_yoy_pp": round(y, 3),
                    "b_target_pp": round(b_t, 3),
                    "pred_p_pp": round(p_p, 3),
                    "pred_o_pp": round(p_o, 3),
                    "pred_n_pp": round(p_n, 3),
                    "pred_n_gbt_pp": round(p_ngbt, 3),
                    "pred_a_pp": round(p_a, 3),
                    "pred_g_capacity_pp": round(p_gcap, 3),
                    "pred_g_dict_pp": round(p_gdict, 3),
                    "pred_g_pp": round(p_g, 3),
                    "g_error_reduction_vs_a_pp": round(gain_g_vs_a, 3),
                    "g_error_reduction_vs_n_pp": round(gain_g_vs_n, 3),
                    "primary_source_ticker": str(
                        r.get("primary_source_ticker") or p0.get("peer_ticker") or r.get("primary_source_cik", "")
                    ),
                    "primary_source_cik": str(r.get("primary_source_cik") or p0.get("peer_cik") or ""),
                    "primary_source_8k_accession": str(
                        r.get("primary_source_8k_accession") or p0.get("peer_8k_accession") or ""
                    ),
                    "primary_source_available_et": str(
                        r.get("primary_source_available_et") or p0.get("peer_available_et") or ""
                    ),
                    "primary_source_cosine": round(float(r.get("primary_source_cosine", p0.get("w_tnic", 0.0))), 4),
                    "primary_source_yoy_pp": round(
                        float(r.get("primary_source_yoy_pp", p0.get("peer_as_announced_yoy_pp", 0.0))), 3
                    ),
                    "primary_source_b_pp": round(
                        float(r.get("primary_source_b_pp", p0.get("peer_m1_expectation_pp", 0.0))), 3
                    ),
                    "primary_source_surprise_pp": round(float(r.get("primary_source_surprise_pp", 0.0)), 3),
                    "primary_source_basis_differs": int(r.get("primary_source_basis_differs", 0)),
                    "is_recast_denominator": int(
                        bool(int(r.get("is_recast_denominator", 0)) or int(r.get("primary_source_is_recast", 0)))
                    ),
                    "source_D_score": round(float(r.get("source_D_score", 0.0)), 4),
                    "source_C_score": round(float(r.get("source_C_score", 0.0)), 4),
                    "source_F_score": round(float(r.get("source_F_score", 0.0)), 4),
                    "source_has_offsetting_driver": int(r.get("source_has_offsetting_driver", 0)),
                    "source_has_mixed_segment_scope": int(r.get("source_has_mixed_segment_scope", 0)),
                    "source_lm_net_tone": round(float(r.get("source_lm_net_tone", 0.0)), 4),
                    "source_D_span_text": str(r.get("source_D_span_text", "")),
                    "source_C_span_text": str(r.get("source_C_span_text", "")),
                    "source_F_span_text": str(r.get("source_F_span_text", "")),
                    "source_offsetting_span_text": str(r.get("source_offsetting_span_text", "")),
                    # Backward-compatible V1 aliases
                    "pred_m1_pp": round(p_o, 3),
                    "pred_m3_pp": round(p_n, 3),
                    "pred_m5_dict_pp": round(p_gdict, 3),
                    "pred_m5_pp": round(p_g, 3),
                    "m5_error_reduction_vs_m3_pp": round(gain_g_vs_n, 3),
                    "peers_summary": [
                        {
                            "peer_ticker": p["peer_ticker"],
                            "alignment_cohort": p.get("alignment_cohort", "strict_aligned"),
                            "w_tnic": p["w_tnic"],
                            "peer_yoy_pp": p["peer_as_announced_yoy_pp"],
                            "peer_srs": p.get("peer_srs"),
                            "deacs_scores": p.get("deacs_scores"),
                        }
                        for p in peers
                        if float(p.get("w_tnic", 0.0)) > 0
                    ],
                }
            )
        cases.sort(key=lambda c: c["g_error_reduction_vs_a_pp"], reverse=True)
        wins_ga = [c for c in cases if c["g_error_reduction_vs_a_pp"] > 0.0][:top_k]
        fails_ga = [c for c in reversed(cases) if c["g_error_reduction_vs_a_pp"] < 0.0][:top_k]
        return {
            "comparison_mode": "v2_g_vs_a",
            "top_wins_g_over_a": wins_ga,
            "top_failures_g_worse_than_a": fails_ga,
            "top_wins_m5_over_m3": wins_ga if wins_ga else cases[:top_k],
            "top_failures_m5_worse_than_m3": fails_ga if fails_ga else list(reversed(cases[-top_k:])),
        }

    if "pred_m5_pp" not in sl[0] or "pred_m3_pp" not in sl[0]:
        return {
            "comparison_mode": "numerical_only",
            "top_wins_g_over_a": [],
            "top_failures_g_worse_than_a": [],
            "top_wins_m5_over_m3": [],
            "top_failures_m5_worse_than_m3": [],
        }

    for r in sl:
        y = float(r["y_target_pp"])
        p1 = float(r["pred_m1_pp"])
        p3 = float(r["pred_m3_pp"])
        p5 = float(r["pred_m5_pp"])
        gain_m5_vs_m3 = abs(y - p3) - abs(y - p5)
        if abs(p5 - p3) < 1e-4:
            continue
        cases.append(
            {
                "calendar_quarter": r["calendar_quarter"],
                "sector": r.get("sector", ""),
                "target_ticker": r["ticker"],
                "target_cik": r["cik"],
                "forecast_tau_et": r["forecast_tau_et"],
                "target_reveal_et": r["target_earliest_reveal_et"],
                "actual_yoy_pp": round(y, 3),
                "pred_m1_pp": round(p1, 3),
                "pred_m3_pp": round(p3, 3),
                "pred_m5_dict_pp": round(float(r.get("pred_m5_dict_pp", p3)), 3),
                "pred_m5_pp": round(p5, 3),
                "m5_error_reduction_vs_m3_pp": round(gain_m5_vs_m3, 3),
                "peers_summary": [
                    {
                        "peer_ticker": p["peer_ticker"],
                        "alignment_cohort": p.get("alignment_cohort", "strict_aligned"),
                        "w_tnic": p["w_tnic"],
                        "peer_yoy_pp": p["peer_as_announced_yoy_pp"],
                        "peer_srs": p.get("peer_srs"),
                        "deacs_scores": p.get("deacs_scores"),
                    }
                    for p in (r.get("announced_peers") or [])
                    if float(p.get("w_tnic", 0.0)) > 0
                ],
            }
        )
    cases.sort(key=lambda c: c["m5_error_reduction_vs_m3_pp"], reverse=True)
    return {
        "comparison_mode": "v1_m5_vs_m3",
        "top_wins_m5_over_m3": cases[:top_k],
        "top_failures_m5_worse_than_m3": list(reversed(cases[-top_k:])),
    }


def _resolve_v2_source_key(row):
    acc = row.get("primary_source_8k_accession")
    if acc:
        return str(acc)
    scik = row.get("primary_source_cik")
    if scik:
        return f"{scik}_{row.get('calendar_quarter', '')}"
    return f"{row.get('cik', '')}_{row.get('calendar_quarter', '')}"


def _resolve_v2_sic2(row):
    if row.get("sic2") is not None:
        return int(row["sic2"])
    if row.get("sic") is not None:
        return int(row["sic"]) // 100
    return 0


def run_v2_challenge1_source_explanation_shuffle(
    enriched_rows,
    eval_splits=("historical_test",),
    *,
    n_permutations=500,
    seed=42,
    common_l2_penalty=0.1,
    huber_delta_pp=5.0,
    winsorize_quantiles=(0.01, 0.99),
    active_interactions=("D", "C"),
    min_warmup_quarters=4,
    min_train_rows=12,
):
    """Challenge 01: Joint `Model A & Model G` Within-`(SIC2, Quarter)` Source-Level Attribution Shuffle.

    - Groups DISTINCT primary source releases strictly by `(sic2, calendar_quarter)` — NEVER merging
      singleton or small cells across different industries or quarters!
    - Reports exact `movable_source_fraction` and `movable_eval_target_fraction`.
    - Permutes `(D_score, C_score, F_score, has_any_driver_evidence, has_offsetting_driver)` jointly
      across distinct primary sources within each `(sic2, quarter)` cell, propagates each source's
      swapped attribution vector to ALL targets sharing that source, and REFITS BOTH `Model A` and
      `Model G` across all walk-forward quarters for `n_permutations` draws.
    """

    t0 = time.monotonic()
    if enriched_rows and "pred_g_pp" in enriched_rows[0] and "pred_a_pp" in enriched_rows[0]:
        actual_scored = enriched_rows
    else:
        actual_scored, _ = run_quarterly_revision_ladder(
            enriched_rows,
            common_l2_penalty=common_l2_penalty,
            huber_delta_pp=huber_delta_pp,
            winsorize_quantiles=winsorize_quantiles,
            active_interactions=active_interactions,
            include_n_gbt=False,
            min_warmup_quarters=min_warmup_quarters,
            min_train_rows=min_train_rows,
        )

    eval_set = set(eval_splits)
    eval_actual = filter_evaluation_slice(actual_scored, eval_splits, require_announced_peer=True)
    if not eval_actual or not active_interactions:
        return {"status": "empty_eval_slice_or_no_active_interactions"}

    actual_rep = evaluate_model_ladder(
        eval_actual, model_keys=("a", "g"), benchmark_key="a", n_boot=1000
    )
    actual_gain_g_vs_a = float(actual_rep["models"]["g"]["paired_mae_gain_vs_a_quarter_mean_pp"])

    # 1. Index distinct primary sources across the entire panel strictly by (sic2, calendar_quarter)
    src_to_uid = {}
    uid_bundles = []
    cell_to_uids = {}
    row_uid = []

    for r in actual_scored:
        skey = _resolve_v2_source_key(r)
        sic2 = _resolve_v2_sic2(r)
        cq = str(r["calendar_quarter"])
        # Partition distinct source IDs strictly within (sic2, cq) so cross-SIC2 mixing is impossible
        scoped_key = f"{sic2}|{cq}|{skey}"
        uid = src_to_uid.get(scoped_key)
        if uid is None:
            uid = len(uid_bundles)
            src_to_uid[scoped_key] = uid
            d_v = min(max(float(r.get("source_D_score", 0.0)), 0.0), 1.0)
            c_v = min(max(float(r.get("source_C_score", 0.0)), 0.0), 1.0)
            f_v = min(max(float(r.get("source_F_score", 0.0)), 0.0), 1.0)
            ev_v = 1.0 if int(r.get("source_has_any_driver_evidence", int((d_v + c_v + f_v) > 0))) > 0 else 0.0
            off_v = 1.0 if int(r.get("source_has_offsetting_driver", 0)) > 0 else 0.0
            uid_bundles.append((d_v, c_v, f_v, ev_v, off_v))
            cell_to_uids.setdefault((sic2, cq), []).append(uid)
        row_uid.append(uid)

    n_sources_total = len(uid_bundles)
    movable_cells = [uids for uids in cell_to_uids.values() if len(uids) >= 2]
    movable_uid_set = {u for grp in movable_cells for u in grp}
    n_movable_sources = len(movable_uid_set)

    in_eval_flags = [
        (not r.get("is_warmup_quarter", False))
        and (str(r.get("split_name")) in eval_set)
        and (int(r.get("num_announced_tnic_peers", 0)) >= 1)
        for r in actual_scored
    ]
    eval_row_indices = [idx for idx, flag in enumerate(in_eval_flags) if flag]
    n_movable_eval_targets = sum(1 for idx in eval_row_indices if row_uid[idx] in movable_uid_set)
    n_eval_quarters = max(int(actual_rep.get("n_quarters", 1)), 1)

    # Cell-size & permutation-space capacity diagnostics (Proposal Page 8: "Small cells limit inference")
    eval_uid_set = {row_uid[idx] for idx in eval_row_indices}
    n_cells_total = len(cell_to_uids)
    n_singleton_cells = sum(1 for uids in cell_to_uids.values() if len(uids) == 1)
    n_cells_ge3 = sum(1 for uids in cell_to_uids.values() if len(uids) >= 3)
    eval_active_cells = [uids for uids in cell_to_uids.values() if any(u in eval_uid_set for u in uids)]
    eval_movable_cells = [uids for uids in eval_active_cells if len(uids) >= 2]
    eval_log10_perms = sum(math.lgamma(len(uids) + 1) / math.log(10.0) for uids in eval_movable_cells)
    eff_distinct_perms_capped = int(round(10.0**eval_log10_perms)) if eval_log10_perms < 9.0 else 1_000_000_000

    # 2. Precompute per-quarter walk-forward fold matrices (`x_a_base` and capped `src_s`) ONCE!
    # In `A_FEATURE_NAMES`: indices 25..29 are (D_score, C_score, F_score, has_ev, has_off),
    # while index 17 (`25 - 8`) is capped `source_s_pp`!
    idx_src_s = A_FEATURE_NAMES.index("source_s_pp")
    idx_d = A_FEATURE_NAMES.index("D_score")  # 25..29 contiguous block of 5 features
    g_feature_names = A_FEATURE_NAMES + tuple(f"source_s_x_{lbl}" for lbl in active_interactions)
    use_d_int = "D" in active_interactions
    use_c_int = "C" in active_interactions

    by_q_idx = {}
    for idx, r in enumerate(actual_scored):
        by_q_idx.setdefault(str(r["calendar_quarter"]), []).append(idx)
    ordered_qs = sorted(by_q_idx.keys())
    warmup_qs = set(ordered_qs[:min_warmup_quarters])

    # Precomputed fold structure: (cal_q, tr_indices, cur_eval_indices, x_a_tr_base, r_tr, s_tr, x_a_cur_base, r_cur_actual, s_cur)
    pre_folds = []
    seen_hist = []

    for cal_q in ordered_qs:
        cur_idxs = by_q_idx[cal_q]
        cur_q_rows = [actual_scored[i] for i in cur_idxs]
        freeze_cutoff_et, earliest_tau_et = compute_quarter_end_training_cutoff_et(cal_q, cur_q_rows)
        is_warmup = cal_q in warmup_qs
        elig_tr = [
            hi
            for hi in seen_hist
            if is_training_row_revealed_by_quarter_freeze(
                actual_scored[hi], cal_q, freeze_cutoff_et, earliest_tau_et
            )
        ]
        cur_eval = [ci for ci in cur_idxs if in_eval_flags[ci]]
        if (not is_warmup) and len(elig_tr) >= min_train_rows and cur_eval:
            pre = TrainingFoldPreprocessor(
                q_low=winsorize_quantiles[0], q_high=winsorize_quantiles[1]
            ).fit([actual_scored[hi] for hi in elig_tr])
            xa_tr = [
                pre.build_model_vectors(actual_scored[hi], active_interactions=active_interactions)["a"]
                for hi in elig_tr
            ]
            xa_cur = [
                pre.build_model_vectors(actual_scored[ci], active_interactions=active_interactions)["a"]
                for ci in cur_eval
            ]
            r_tr = [
                float(
                    actual_scored[hi].get(
                        "r_target_revision_pp",
                        float(actual_scored[hi]["y_target_pp"])
                        - float(actual_scored[hi].get("b_target_pp", actual_scored[hi]["y_lag1_pp"])),
                    )
                )
                for hi in elig_tr
            ]
            r_cur = [
                float(actual_scored[ci]["y_target_pp"])
                - float(actual_scored[ci].get("b_target_pp", actual_scored[ci]["y_lag1_pp"]))
                for ci in cur_eval
            ]
            pre_folds.append(
                {
                    "cal_q": cal_q,
                    "tr_uids": [row_uid[hi] for hi in elig_tr],
                    "cur_uids": [row_uid[ci] for ci in cur_eval],
                    "xa_tr": xa_tr,
                    "xa_cur": xa_cur,
                    "s_tr": [v[idx_src_s] for v in xa_tr],
                    "s_cur": [v[idx_src_s] for v in xa_cur],
                    "r_tr": r_tr,
                    "r_cur": r_cur,
                }
            )
        seen_hist.extend(cur_idxs)

    rng = random.Random(seed)
    null_gains = []

    if _np is not None and pre_folds:
        # Fast NumPy vectorized joint refitting of BOTH Model A and Model G
        base_bundles_np = _np.asarray(uid_bundles, dtype=_np.float64)  # (U, 5)
        p_a = len(A_FEATURE_NAMES)
        p_g = len(g_feature_names)
        pen_a = _np.diag([0.0] + [common_l2_penalty] * p_a)
        pen_g = _np.diag([0.0] + [common_l2_penalty] * p_g)
        eye_a = 1e-10 * _np.eye(p_a + 1)
        eye_g = 1e-10 * _np.eye(p_g + 1)

        np_folds = []
        for fd in pre_folds:
            np_folds.append(
                {
                    "tr_u": _np.asarray(fd["tr_uids"], dtype=_np.int32),
                    "cur_u": _np.asarray(fd["cur_uids"], dtype=_np.int32),
                    "xa_tr": _np.asarray(fd["xa_tr"], dtype=_np.float64),
                    "xa_cur": _np.asarray(fd["xa_cur"], dtype=_np.float64),
                    "s_tr": _np.asarray(fd["s_tr"], dtype=_np.float64),
                    "s_cur": _np.asarray(fd["s_cur"], dtype=_np.float64),
                    "r_tr": _np.asarray(fd["r_tr"], dtype=_np.float64),
                    "r_cur": _np.asarray(fd["r_cur"], dtype=_np.float64),
                }
            )

        def _fit_predict_mean_huber_np(x_tr_m, y_tr_v, x_cur_m, pen_m, eye_m):
            n_tr, p_dim = x_tr_m.shape
            means = x_tr_m.mean(axis=0)
            stds = x_tr_m.std(axis=0)
            stds = _np.where(stds < 1e-8, 1.0, stds)
            xs = (x_tr_m - means) / stds
            design = _np.column_stack([_np.ones(n_tr), xs])
            pen_vec = _np.diag(pen_m)
            beta = _np.zeros(p_dim + 1, dtype=_np.float64)
            beta[0] = float(_np.median(y_tr_v))

            def _obj_v(b_v):
                ar = _np.abs(y_tr_v - design @ b_v)
                el = _np.where(ar <= huber_delta_pp, 0.5 * ar * ar, huber_delta_pp * (ar - 0.5 * huber_delta_pp))
                return float(el.mean() + 0.5 * float(_np.dot(pen_vec * b_v, b_v)))

            cur_l = _obj_v(beta)
            for it in range(1, 50):
                resid = y_tr_v - design @ beta
                psi = _np.clip(resid, -huber_delta_pp, huber_delta_pp)
                grad = -(design.T @ psi) / n_tr + pen_vec * beta
                if float(_np.max(_np.abs(grad))) < 1e-6:
                    break
                in_q = (resid >= -huber_delta_pp) & (resid <= huber_delta_pp)
                acc_ssn = False
                if it >= 2 and int(in_q.sum()) >= 2:
                    hess = ((design.T * in_q.astype(_np.float64)) @ design) / n_tr + pen_m + eye_m
                    step = _np.linalg.solve(hess, -grad)
                    for alpha in (1.0, 0.5, 0.25):
                        cand = beta + alpha * step
                        cl = _obj_v(cand)
                        if cl < cur_l - 1e-12:
                            beta = cand
                            cur_l = cl
                            acc_ssn = True
                            break
                if not acc_ssn:
                    abs_r = _np.abs(resid)
                    w = _np.where(abs_r <= huber_delta_pp, 1.0, huber_delta_pp / _np.maximum(abs_r, 1e-9))
                    xtw = design.T * w
                    lhs = (xtw @ design) / n_tr + pen_m + eye_m
                    rhs = (xtw @ y_tr_v) / n_tr
                    beta_new = _np.linalg.solve(lhs, rhs)
                    if float(_np.max(_np.abs(beta_new - beta))) < 1e-6:
                        beta = beta_new
                        break
                    beta = beta_new
                    cur_l = _obj_v(beta)
            x_cur_s = (x_cur_m - means) / stds
            return beta[0] + x_cur_s @ beta[1:]

        for _ in range(n_permutations):
            perm_map = list(range(n_sources_total))
            for grp in movable_cells:
                shuf = grp[:]
                rng.shuffle(shuf)
                for orig_u, new_u in zip(grp, shuf):
                    perm_map[orig_u] = new_u
            p_arr = _np.asarray(perm_map, dtype=_np.int32)
            shuf_b = base_bundles_np[p_arr]

            q_diffs = []
            for nfd in np_folds:
                xa_tr = nfd["xa_tr"].copy()
                xa_cur = nfd["xa_cur"].copy()
                b_tr = shuf_b[nfd["tr_u"]]
                b_cur = shuf_b[nfd["cur_u"]]
                xa_tr[:, idx_d : idx_d + 5] = b_tr
                xa_cur[:, idx_d : idx_d + 5] = b_cur

                extra_tr = []
                extra_cur = []
                if use_d_int:
                    extra_tr.append(nfd["s_tr"] * b_tr[:, 0])
                    extra_cur.append(nfd["s_cur"] * b_cur[:, 0])
                if use_c_int:
                    extra_tr.append(nfd["s_tr"] * b_tr[:, 1])
                    extra_cur.append(nfd["s_cur"] * b_cur[:, 1])
                xg_tr = _np.column_stack([xa_tr, *extra_tr])
                xg_cur = _np.column_stack([xa_cur, *extra_cur])

                rev_a = _fit_predict_mean_huber_np(xa_tr, nfd["r_tr"], xa_cur, pen_a, eye_a)
                rev_g = _fit_predict_mean_huber_np(xg_tr, nfd["r_tr"], xg_cur, pen_g, eye_g)
                err_a = _np.abs(nfd["r_cur"] - rev_a)
                err_g = _np.abs(nfd["r_cur"] - rev_g)
                q_diffs.append(float((err_a - err_g).mean()))

            null_gains.append(sum(q_diffs) / n_eval_quarters if q_diffs else 0.0)
        backend = "numpy_vectorized_joint_A_and_G"
    else:
        # Zero-dependency pure-Python joint refitting of BOTH Model A and Model G
        for _ in range(n_permutations):
            perm_map = list(range(n_sources_total))
            for grp in movable_cells:
                shuf = grp[:]
                rng.shuffle(shuf)
                for orig_u, new_u in zip(grp, shuf):
                    perm_map[orig_u] = new_u

            q_diffs = []
            for fd in pre_folds:
                xa_tr_p = []
                xg_tr_p = []
                for row_v, s_v, u_orig in zip(fd["xa_tr"], fd["s_tr"], fd["tr_uids"]):
                    b_tup = uid_bundles[perm_map[u_orig]]
                    ra = row_v[:]
                    ra[idx_d : idx_d + 5] = list(b_tup)
                    xa_tr_p.append(ra)
                    rg = ra[:]
                    if use_d_int:
                        rg.append(s_v * b_tup[0])
                    if use_c_int:
                        rg.append(s_v * b_tup[1])
                    xg_tr_p.append(rg)

                xa_cur_p = []
                xg_cur_p = []
                for row_v, s_v, u_orig in zip(fd["xa_cur"], fd["s_cur"], fd["cur_uids"]):
                    b_tup = uid_bundles[perm_map[u_orig]]
                    ra = row_v[:]
                    ra[idx_d : idx_d + 5] = list(b_tup)
                    xa_cur_p.append(ra)
                    rg = ra[:]
                    if use_d_int:
                        rg.append(s_v * b_tup[0])
                    if use_c_int:
                        rg.append(s_v * b_tup[1])
                    xg_cur_p.append(rg)

                mdl_a = RegularizedHuberModel(
                    l2_penalty=common_l2_penalty,
                    huber_delta=huber_delta_pp,
                    max_iter=80,
                    tol=1e-6,
                    use_mean_loss_and_fixed_delta=True,
                ).fit(xa_tr_p, fd["r_tr"], A_FEATURE_NAMES)
                mdl_g = RegularizedHuberModel(
                    l2_penalty=common_l2_penalty,
                    huber_delta=huber_delta_pp,
                    max_iter=80,
                    tol=1e-6,
                    use_mean_loss_and_fixed_delta=True,
                ).fit(xg_tr_p, fd["r_tr"], g_feature_names)

                rev_a = mdl_a.predict(xa_cur_p)
                rev_g = mdl_g.predict(xg_cur_p)
                qd = sum(
                    abs(rc - ra_v) - abs(rc - rg_v)
                    for rc, ra_v, rg_v in zip(fd["r_cur"], rev_a, rev_g)
                ) / len(fd["r_cur"])
                q_diffs.append(qd)

            null_gains.append(sum(q_diffs) / n_eval_quarters if q_diffs else 0.0)
        backend = "python_joint_A_and_G"

    elapsed_s = round(time.monotonic() - t0, 3)
    sorted_null = sorted(null_gains)
    exceed_count = sum(1 for g in sorted_null if g >= actual_gain_g_vs_a)
    fisher_p = (1.0 + exceed_count) / (1.0 + max(len(sorted_null), 1))
    p95 = _linear_quantile(sorted_null, 0.95) if sorted_null else 0.0

    return {
        "challenge": "01_within_sic2_quarter_joint_A_and_G_source_shuffle",
        "cross_sic2_cell_merging_allowed": False,
        "n_permutations": n_permutations,
        "backend": backend,
        "elapsed_seconds": elapsed_s,
        "n_distinct_sources_total": n_sources_total,
        "n_movable_sources": n_movable_sources,
        "movable_source_fraction": round(n_movable_sources / max(n_sources_total, 1), 4),
        "n_eval_targets_total": len(eval_row_indices),
        "n_movable_eval_targets": n_movable_eval_targets,
        "movable_eval_target_fraction": round(n_movable_eval_targets / max(len(eval_row_indices), 1), 4),
        "cell_size_diagnostics": {
            "n_cells_total": n_cells_total,
            "n_singleton_cells": n_singleton_cells,
            "n_movable_cells_ge2": len(movable_cells),
            "n_cells_ge3": n_cells_ge3,
            "eval_active_cells_total": len(eval_active_cells),
            "eval_movable_cells_ge2": len(eval_movable_cells),
            "eval_log10_distinct_permutations": round(eval_log10_perms, 4),
            "effective_distinct_permutations_capped": eff_distinct_perms_capped,
            "permutation_space_sufficient_for_5pct_test": bool(eval_log10_perms >= math.log10(20.0)),
        },
        "actual_g_vs_a_gain_pp": round(actual_gain_g_vs_a, 4),
        "shuffled_null_mean_gain_pp": round(statistics.mean(sorted_null), 4) if sorted_null else 0.0,
        "shuffled_null_std_pp": round(statistics.stdev(sorted_null), 4) if len(sorted_null) >= 2 else 0.0,
        "shuffled_null_95th_pct_pp": round(p95, 4),
        "exceeds_95th_percentile": bool(n_movable_sources >= 2 and n_movable_eval_targets >= 1 and actual_gain_g_vs_a > p95),
        "fisher_randomization_p_value": round(fisher_p, 4),
        "null_gains_sample": [round(g, 4) for g in null_gains[:1000]],
    }


def run_v2_challenge2_nonlinear_and_capacity(scored_rows, eval_splits=("historical_test",), n_boot=2000):
    """Challenge 02: Compare `Model G` against `Model A`, `Model N`, `N_GBT` (depth-3 boosted trees),
    `G_capacity` (matched-DOF interaction control `s * length + s * has_evidence`), and `G_dict`.
    """
    sl = filter_evaluation_slice(scored_rows, eval_splits, require_announced_peer=True)
    if not sl:
        return {"status": "empty_eval_slice"}

    comparisons = {}
    for bmk in ("a", "n", "n_gbt", "g_capacity", "g_dict"):
        if f"pred_{bmk}_pp" not in sl[0] or "pred_g_pp" not in sl[0]:
            continue
        rep = evaluate_model_ladder(sl, model_keys=(bmk, "g"), benchmark_key=bmk, n_boot=n_boot)
        g_d = rep["models"]["g"]
        b_d = rep["models"][bmk]
        comparisons[f"g_vs_{bmk}"] = {
            f"{bmk}_quarter_equal_mae_pp": b_d["quarter_equal_mae_pp"],
            "g_quarter_equal_mae_pp": g_d["quarter_equal_mae_pp"],
            "paired_mae_gain_quarter_mean_pp": g_d[f"paired_mae_gain_vs_{bmk}_quarter_mean_pp"],
            "circular_2q_boot_95ci_pp": g_d["circular_2q_boot_95ci_pp"],
            "circular_4q_boot_95ci_pp": g_d["circular_4q_boot_95ci_pp"],
            "qtz_panel_epa_t_stat": g_d["qtz_panel_epa_t_stat"],
            "three_way_cluster_t_stat": g_d["three_way_cluster_t_stat"],
            "positive_quarters_count": g_d["positive_quarters_count"],
        }

    return {
        "challenge": "02_nonlinear_numerical_and_matched_capacity_controls",
        "n_obs": len(sl),
        "comparisons": comparisons,
    }


def run_v2_challenge3_episode_and_dominance_sensitivities(
    scored_rows,
    eval_splits=("historical_test",),
    *,
    common_l2_penalty=0.1,
    huber_delta_pp=5.0,
    winsorize_quantiles=(0.01, 0.99),
    active_interactions=("D", "C"),
    min_warmup_quarters=4,
    min_train_rows=8,
    n_boot=1000,
):
    """Challenge 03: Episode Dominance, Bellwether Source Concentration, Recast & Lead-Time Sensitivities.

    Evaluates:
      1. `leave_one_year_out` (held-out year drop),
      2. `leave_one_sic2_out` (both eval drop AND true out-of-SIC2 refitted `A` & `G` zero-shot LOSO),
      3. `remove_most_reused_source` (drops most reused `primary_source_cik` overall and top-1 per SIC2),
      4. `exclude_recast_denominators` (drops target or source rows with recast prior-year revenue),
      5. `plus_2_business_days_lead_time` (requires target reveal strictly after `tau + 2 EDGAR business days`, refitted),
      6. `growth_vs_surprise_sign_split` (concordant vs. divergent growth-vs-surprise signs, e.g., Delta Q2 2024).
    """
    from datetime import date as _date

    sl = filter_evaluation_slice(scored_rows, eval_splits, require_announced_peer=True)
    if not sl:
        return {"status": "empty_eval_slice"}
    total_eval_n = len(sl)

    def _score_sub(sub_rows):
        if not sub_rows:
            return {"n_obs": 0, "coverage_retained_fraction": 0.0}
        rep = evaluate_model_ladder(sub_rows, model_keys=("n", "a", "g"), benchmark_key="a", n_boot=n_boot)
        gd = rep["models"]["g"]
        ad = rep["models"]["a"]
        nd = rep["models"]["n"]
        return {
            "n_obs": len(sub_rows),
            "n_quarters": rep["n_quarters"],
            "coverage_retained_fraction": round(len(sub_rows) / max(total_eval_n, 1), 4),
            "n_mae_pp": nd["quarter_equal_mae_pp"],
            "a_mae_pp": ad["quarter_equal_mae_pp"],
            "g_mae_pp": gd["quarter_equal_mae_pp"],
            "g_vs_a_gain_pp": gd["paired_mae_gain_vs_a_quarter_mean_pp"],
            "circular_2q_boot_95ci_pp": gd["circular_2q_boot_95ci_pp"],
            "positive_quarters_count": gd["positive_quarters_count"],
        }

    # 1. Leave-One-Year-Out
    years = sorted({str(r["calendar_quarter"])[:4] for r in sl})
    loyo = {}
    for yr in years:
        rem = [r for r in sl if not str(r["calendar_quarter"]).startswith(yr)]
        loyo[f"drop_{yr}"] = _score_sub(rem)

    # 2. Leave-One-SIC2-Out (eval drop + TRUE out-of-SIC2 refitted A & G)
    sic2_list = sorted({_resolve_v2_sic2(r) for r in sl})
    drop_sic2 = {}
    within_sic2 = {}
    true_loso_sic2 = {}
    eval_set = set(eval_splits)

    for s2 in sic2_list:
        within_sic2[f"sic_{s2}"] = _score_sub([r for r in sl if _resolve_v2_sic2(r) == s2])
        drop_sic2[f"drop_sic_{s2}"] = _score_sub([r for r in sl if _resolve_v2_sic2(r) != s2])

        # True out-of-SIC2 refit: train ONLY on SIC2 != s2, evaluate zero-shot on SIC2 == s2
        by_q_all = {}
        for r in scored_rows:
            by_q_all.setdefault(str(r["calendar_quarter"]), []).append(r)
        o_qs = sorted(by_q_all.keys())
        w_qs = set(o_qs[:min_warmup_quarters])
        other_hist = []
        loso_scored_s2 = []

        g_fnames = A_FEATURE_NAMES + tuple(f"source_s_x_{lbl}" for lbl in active_interactions)
        for cq in o_qs:
            c_rows = by_q_all[cq]
            freeze_cutoff_et, earliest_tau_et = compute_quarter_end_training_cutoff_et(cq, c_rows)
            tr_other = [
                hr
                for hr in other_hist
                if is_training_row_revealed_by_quarter_freeze(hr, cq, freeze_cutoff_et, earliest_tau_et)
            ]
            c_target_s2 = [
                cr
                for cr in c_rows
                if (cq not in w_qs)
                and str(cr.get("split_name")) in eval_set
                and int(cr.get("num_announced_tnic_peers", 0)) >= 1
                and _resolve_v2_sic2(cr) == s2
            ]
            if c_target_s2 and len(tr_other) >= min_train_rows:
                pre = TrainingFoldPreprocessor(
                    q_low=winsorize_quantiles[0], q_high=winsorize_quantiles[1]
                ).fit(tr_other)
                tr_v = [pre.build_model_vectors(hr, active_interactions=active_interactions) for hr in tr_other]
                r_tr = [
                    float(
                        hr.get(
                            "r_target_revision_pp",
                            float(hr["y_target_pp"]) - float(hr.get("b_target_pp", hr["y_lag1_pp"])),
                        )
                    )
                    for hr in tr_other
                ]
                cur_v = [pre.build_model_vectors(cr, active_interactions=active_interactions) for cr in c_target_s2]
                ma = RegularizedHuberModel(
                    l2_penalty=common_l2_penalty,
                    huber_delta=huber_delta_pp,
                    use_mean_loss_and_fixed_delta=True,
                ).fit([v["a"] for v in tr_v], r_tr, A_FEATURE_NAMES)
                mg = RegularizedHuberModel(
                    l2_penalty=common_l2_penalty,
                    huber_delta=huber_delta_pp,
                    use_mean_loss_and_fixed_delta=True,
                ).fit([v["g"] for v in tr_v], r_tr, g_fnames)
                ra_l, rg_l = ma.predict([v["a"] for v in cur_v]), mg.predict([v["g"] for v in cur_v])
                for cr, ra_val, rg_val in zip(c_target_s2, ra_l, rg_l):
                    rc = dict(cr)
                    bv = float(cr.get("b_target_pp", cr["y_lag1_pp"]))
                    rc["pred_a_pp"] = round(bv + ra_val, 4)
                    rc["pred_g_pp"] = round(bv + rg_val, 4)
                    loso_scored_s2.append(rc)
            for cr in c_rows:
                if _resolve_v2_sic2(cr) != s2:
                    other_hist.append(cr)
        true_loso_sic2[f"zero_shot_on_sic_{s2}"] = _score_sub(loso_scored_s2)

    # 3. Remove Most Reused Source Company (overall & top-1 per SIC2)
    src_freq = {}
    src_freq_by_s2 = {}
    for r in sl:
        scik = str(r.get("primary_source_cik") or _resolve_v2_source_key(r))
        s2 = _resolve_v2_sic2(r)
        src_freq[scik] = src_freq.get(scik, 0) + 1
        b_s2 = src_freq_by_s2.setdefault(s2, {})
        b_s2[scik] = b_s2.get(scik, 0) + 1

    top_global_source = max(src_freq.items(), key=lambda kv: (kv[1], kv[0]))[0] if src_freq else ""
    top_per_sic2_sources = {
        max(b.items(), key=lambda kv: (kv[1], kv[0]))[0] for b in src_freq_by_s2.values() if b
    }

    no_top1_global = [
        r for r in sl if str(r.get("primary_source_cik") or _resolve_v2_source_key(r)) != top_global_source
    ]
    no_top1_per_sic2 = [
        r for r in sl if str(r.get("primary_source_cik") or _resolve_v2_source_key(r)) not in top_per_sic2_sources
    ]

    # 4. Exclude Recast / Discontinued-Operations Denominators (eval slice AND full recast-free refit)
    def _is_clean_non_recast(row):
        return (
            int(row.get("is_recast_denominator", 0)) == 0
            and int(row.get("primary_source_is_recast", 0)) == 0
            and int(row.get("has_discontinued_ops_tag", 0)) == 0
            and int(row.get("primary_source_has_discontinued_ops_tag", 0)) == 0
        )

    no_recasts = [r for r in sl if _is_clean_non_recast(r)]
    recast_free_pool = [dict(r) for r in scored_rows if _is_clean_non_recast(r)]
    if recast_free_pool:
        rescored_no_recasts, _ = run_quarterly_revision_ladder(
            recast_free_pool,
            common_l2_penalty=common_l2_penalty,
            huber_delta_pp=huber_delta_pp,
            winsorize_quantiles=winsorize_quantiles,
            active_interactions=active_interactions,
            include_n_gbt=False,
            min_warmup_quarters=min_warmup_quarters,
            min_train_rows=min_train_rows,
        )
        sl_no_recasts_refitted = filter_evaluation_slice(
            rescored_no_recasts, eval_splits, require_announced_peer=True
        )
    else:
        sl_no_recasts_refitted = []

    # 5. +2 Additional EDGAR Business Days Lead-Time Sensitivity (fixed-tau slice AND DST-exact refitted panel)

    plus_2bd_pool = []
    sl_2bd_fixed_tau = []
    for r in scored_rows:
        try:
            tau_d = parse_iso_et(str(r["forecast_tau_et"])).date()
            rev_dt = parse_iso_et(str(r["target_earliest_reveal_et"]))
            tau_plus_2bd = next_edgar_business_day(tau_d, 2)
            tau_plus_2bd_et = end_of_day_et(tau_plus_2bd)
            if rev_dt > tau_plus_2bd_et:
                rc = dict(r)
                rc["forecast_tau_et"] = tau_plus_2bd_et.isoformat()
                pe_raw = str(r.get("period_end") or "")[:10]
                if len(pe_raw) == 10:
                    rc["days_since_quarter_close"] = float((tau_plus_2bd - _date.fromisoformat(pe_raw)).days)
                plus_2bd_pool.append(rc)
        except Exception:
            continue

    for r in sl:
        try:
            tau_d = parse_iso_et(str(r["forecast_tau_et"])).date()
            rev_dt = parse_iso_et(str(r["target_earliest_reveal_et"]))
            if rev_dt > end_of_day_et(next_edgar_business_day(tau_d, 2)):
                sl_2bd_fixed_tau.append(r)
        except Exception:
            continue

    if plus_2bd_pool:
        rescored_2bd, _ = run_quarterly_revision_ladder(
            plus_2bd_pool,
            common_l2_penalty=common_l2_penalty,
            huber_delta_pp=huber_delta_pp,
            winsorize_quantiles=winsorize_quantiles,
            active_interactions=active_interactions,
            include_n_gbt=False,
            min_warmup_quarters=min_warmup_quarters,
            min_train_rows=min_train_rows,
        )
        sl_2bd = filter_evaluation_slice(rescored_2bd, eval_splits, require_announced_peer=True)
    else:
        sl_2bd = []

    # 6. Reported Growth vs. Surprise Sign-Divergence Split (e.g., Delta Q2 2024: +6.93% YoY vs -0.82 pp surprise)
    def _is_sign_divergent(row):
        if "primary_source_sign_mismatch" in row:
            return int(row["primary_source_sign_mismatch"]) == 1
        g_yoy = float(row.get("primary_source_yoy_pp", 0.0))
        s_pp = float(row.get("primary_source_surprise_pp", 0.0))
        return (g_yoy > 0.0 and s_pp < 0.0) or (g_yoy < 0.0 and s_pp > 0.0)

    sign_divergent = [r for r in sl if _is_sign_divergent(r)]
    sign_concordant = [r for r in sl if not _is_sign_divergent(r)]

    return {
        "challenge": "03_episode_dominance_recast_leadtime_and_sign_divergence",
        "baseline_full_eval": _score_sub(sl),
        "leave_one_year_out": loyo,
        "within_sic2": within_sic2,
        "leave_one_sic2_out": drop_sic2,
        "true_out_of_sic2_refitted_loso": true_loso_sic2,
        "remove_most_reused_source": {
            "most_reused_global_source_cik": top_global_source,
            "most_reused_global_source_target_count": src_freq.get(top_global_source, 0),
            "drop_global_top1_source": _score_sub(no_top1_global),
            "drop_top1_source_per_sic2": _score_sub(no_top1_per_sic2),
        },
        "exclude_recast_denominators": _score_sub(no_recasts),
        "exclude_recast_denominators_refitted": _score_sub(sl_no_recasts_refitted),
        "plus_2_business_days_lead_time_fixed_tau_slice": _score_sub(sl_2bd_fixed_tau),
        "plus_2_business_days_lead_time_refitted": _score_sub(sl_2bd),
        "growth_vs_surprise_sign_split": {
            "sign_concordant_growth_and_surprise": _score_sub(sign_concordant),
            "sign_divergent_growth_vs_surprise": _score_sub(sign_divergent),
        },
    }


def run_v2_predetermined_challenges(
    scored_rows,
    eval_splits=("historical_test",),
    *,
    n_permutations=500,
    common_l2_penalty=0.1,
    huber_delta_pp=5.0,
    winsorize_quantiles=(0.01, 0.99),
    active_interactions=("D", "C"),
    h2_enabled_by_qc=True,
    min_warmup_quarters=4,
    min_train_rows=12,
):
    """Run all three V2 Predetermined Challenges (`01`, `02`, `03`), H2 directional slopes, and headline criteria."""

    sl = filter_evaluation_slice(scored_rows, eval_splits, require_announced_peer=True)
    ladder_vs_a = evaluate_model_ladder(
        sl,
        model_keys=("z", "p", "o", "n", "n_gbt", "a", "g_capacity", "g_dict", "g"),
        benchmark_key="a",
        n_boot=5000,
    )
    c1 = run_v2_challenge1_source_explanation_shuffle(
        scored_rows,
        eval_splits=eval_splits,
        n_permutations=n_permutations,
        common_l2_penalty=common_l2_penalty,
        huber_delta_pp=huber_delta_pp,
        winsorize_quantiles=winsorize_quantiles,
        active_interactions=active_interactions,
        min_warmup_quarters=min_warmup_quarters,
        min_train_rows=min_train_rows,
    )
    c2 = run_v2_challenge2_nonlinear_and_capacity(scored_rows, eval_splits=eval_splits)
    c3 = run_v2_challenge3_episode_and_dominance_sensitivities(
        scored_rows,
        eval_splits=eval_splits,
        common_l2_penalty=common_l2_penalty,
        huber_delta_pp=huber_delta_pp,
        winsorize_quantiles=winsorize_quantiles,
        active_interactions=active_interactions,
        min_warmup_quarters=min_warmup_quarters,
        min_train_rows=max(8, min_train_rows // 2),
    )
    h2 = evaluate_h2_directional_transfer_slopes(
        scored_rows,
        common_l2_penalty=common_l2_penalty,
        huber_delta_pp=huber_delta_pp,
        winsorize_quantiles=winsorize_quantiles,
        active_interactions=active_interactions,
        eval_splits=eval_splits,
        h2_enabled_by_qc=h2_enabled_by_qc,
        min_warmup_quarters=min_warmup_quarters,
        min_train_rows=min_train_rows,
    )
    headline = evaluate_v2_headline_decision_criteria(ladder_vs_a, c1)

    m_rep = ladder_vs_a.get("models", {})
    g_m = m_rep.get("g", {})
    a_m = m_rep.get("a", {})
    n_m = m_rep.get("n", {})
    o_m = m_rep.get("o", {})
    ci2_g = g_m.get("circular_2q_boot_95ci_pp", [0.0, 0.0])
    outcome_tax = classify_v2_empirical_outcome_taxonomy(
        g_vs_a_gain_pp=float(g_m.get("paired_mae_gain_vs_a_quarter_mean_pp", 0.0)),
        g_vs_a_ci_low_pp=float(ci2_g[0]) if ci2_g else 0.0,
        g_mae_pp=float(g_m.get("quarter_equal_mae_pp", float("inf"))),
        a_mae_pp=float(a_m.get("quarter_equal_mae_pp", float("inf"))),
        n_mae_pp=float(n_m.get("quarter_equal_mae_pp", float("inf"))),
        o_mae_pp=float(o_m.get("quarter_equal_mae_pp", float("inf"))),
        exceeds_shuffle_95pct=bool(headline.get("criterion_5_exceeds_challenge1_shuffle_95pct", False)),
        h2_report=h2,
    )
    if list(active_interactions) == ["D"]:
        caveats = list(outcome_tax.get("mandatory_reporting_caveats") or [])
        if "competition_channel_dropped_pre_test_shared_demand_transfer_only" not in caveats:
            caveats.append("competition_channel_dropped_pre_test_shared_demand_transfer_only")
        outcome_tax["mandatory_reporting_caveats"] = caveats

    return {
        "ladder_vs_additive_benchmark": ladder_vs_a,
        "headline_decision_criteria": headline,
        "empirical_outcome_taxonomy": outcome_tax,
        "challenge_01_source_explanation_shuffle": c1,
        "challenge_02_nonlinear_and_capacity": c2,
        "challenge_03_episode_and_dominance": c3,
        "h2_directional_transfer_slopes": h2,
    }
