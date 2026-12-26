"""Formal Matched-Quarter `H2` Directional Information Transfer Slope Estimator (Proposal Pages 1 & 7-8).

Tests Hypothesis H2:
  - **Directional Ordering (`H2_ordering`):** Financial surprises accompanied by shared-demand
    explanations (`D`) carry a more positive marginal transfer slope onto peer subsequent revenue
    growth than surprises accompanied by competitive-gain explanations (`C`):
      `Slope_D - Slope_C > 0`
  - **Competitive Sign Regime (`H2_competitive_regime`):** Distinguishes empirically whether
    competitive peer news produces weaker positive transfer (`0 < Slope_C < Slope_D`), near-zero
    transfer, or genuinely negative competitive transfer (`Slope_C < 0`).

Enforces strict common-support checks: if `h2_enabled_by_qc` is `False` (QC Gate 3 dropped `C`
before unsealing test) or positive `C` support is absent, withholds `H2` cleanly rather than
extrapolating unsupported interaction slopes.
"""

from __future__ import annotations

import statistics
from typing import Any

from earnings_readthrough.eval.metrics import (
    bartlett_fixed_b_har_test,
    circular_block_bootstrap_ci,
    ewc_har_mean_test,
    newey_west_mean_se,
)
from earnings_readthrough.models.linear_huber import RegularizedHuberModel
from earnings_readthrough.models.revision_ladder import (
    A_FEATURE_NAMES,
    TrainingFoldPreprocessor,
    compute_quarter_end_training_cutoff_et,
    is_training_row_revealed_by_quarter_freeze,
)


def _resolve_source_release_key(row: dict[str, Any]) -> str:
    """Resolve unique primary source disclosure key so multi-target fan-out never inflates source support."""
    acc = row.get("primary_source_8k_accession")
    if acc:
        return str(acc)
    scik = row.get("primary_source_cik")
    if scik:
        return f"{scik}_{row.get('calendar_quarter', '')}"
    return f"{row.get('cik', '')}_{row.get('calendar_quarter', '')}"


def evaluate_h2_directional_transfer_slopes(
    enriched_rows: list[dict[str, Any]],
    *,
    common_l2_penalty: float = 0.1,
    huber_delta_pp: float = 5.0,
    winsorize_quantiles: tuple[float, float] = (0.01, 0.99),
    active_interactions: tuple[str, ...] = ("D", "C"),
    eval_splits: tuple[str, ...] = ("historical_test",),
    h2_enabled_by_qc: bool = True,
    min_warmup_quarters: int = 4,
    min_train_rows: int = 12,
    min_positive_train_support: int = 5,
    min_eval_quarters: int = 2,
    n_boot: int = 5000,
) -> dict[str, Any]:
    """Compute matched-quarter counterfactual marginal transfer slopes (`+1 pp` vs `0 pp` peer surprise)
    under median positive `D`-only `(m^+_D, 0, 0)` vs median positive `C`-only `(0, m^+_C, 0)` explanations.
    """
    if (not h2_enabled_by_qc) or ("D" not in active_interactions) or ("C" not in active_interactions):
        return {
            "status": "withheld_by_pre_test_qc_gate_c_contingency",
            "h2_evaluated": False,
            "reason": "QC Gate 3 dropped C before testing or active_interactions excludes C.",
        }

    by_q: dict[str, list[dict[str, Any]]] = {}
    for r in enriched_rows:
        by_q.setdefault(str(r["calendar_quarter"]), []).append(r)
    ordered_qs = sorted(by_q.keys())
    warmup_qs = set(ordered_qs[:min_warmup_quarters])
    eval_set = set(eval_splits)
    g_feature_names = A_FEATURE_NAMES + tuple(f"source_s_x_{lbl}" for lbl in active_interactions)

    history_pool: list[dict[str, Any]] = []
    q_slope_d: list[float] = []
    q_slope_c: list[float] = []
    q_slope_neutral: list[float] = []
    q_slope_diff_dc: list[float] = []
    quarterly_breakdown: dict[str, dict[str, Any]] = {}

    realized_d_ratios: list[float] = []
    realized_c_ratios: list[float] = []
    eval_pos_d_sources: set[str] = set()
    eval_pos_c_sources: set[str] = set()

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
            pos_d_by_src: dict[str, float] = {}
            pos_c_by_src: dict[str, float] = {}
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
