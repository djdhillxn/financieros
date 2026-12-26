"""Package a run: tables, figures, a written summary, an interactive page, and one zip to take home.

The interactive page is a single HTML file. It shows each forecast's timeline, the peer and why it was chosen,
the sentences that gave the reason, and how every model moved the forecast.
"""

import csv
from datetime import datetime, timezone
import hashlib
import html
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import zipfile


# ------------------------------------------------------------------------------------------------------------
# Results bundle
# ------------------------------------------------------------------------------------------------------------


def _pick_primary_summary_table(summary_tables):
    """Resolve the primary holdout evaluation table cleanly across V2 and V1 naming variants."""
    preferred_keys = (
        "v2_sealed_historical_test_2022_2025",
        "v2_prospective_2026",
        "prospective_post_cutoff_2025_2026_all_actionable",
        "prospective_post_cutoff_all_actionable",
        "historical_test_2024_all_actionable",
        "historical_test_all_actionable",
        "validation_all_actionable",
    )
    for k in preferred_keys:
        tbl = summary_tables.get(k)
        if isinstance(tbl, dict) and tbl.get("models"):
            return k, tbl
    for k, tbl in summary_tables.items():
        if isinstance(tbl, dict) and tbl.get("models"):
            return k, tbl
    return "", {}


def _build_markdown_summary(
    summary_tables,
    model_diagnostics,
    falsification_report,
    h2_report=None,
    casebook=None,
    cohort_flow_ledger=None,
):
    lines = ["# Learning to Read Across Firms — Empirical Results Summary", ""]
    hp = model_diagnostics.get("hyperparams_used")
    if hp:
        lines.append(f"- **Primary M5 Specification:** `{model_diagnostics.get('primary_m5_variant', 'm5')}`")
        lines.append(f"- **Validation-Locked Hyperparameters:** `{json.dumps(hp)}`")
        lines.append("")
    elif "common_l2_penalty" in model_diagnostics:
        lines.append(
            f"- **V2 Common Ridge Penalty (`Model A` Validation-Locked):** "
            f"`lambda* = {model_diagnostics.get('common_l2_penalty')}`, "
            f"`Huber delta = {model_diagnostics.get('huber_delta_pp', 5.0)} pp`, "
            f"`Active Interactions = {model_diagnostics.get('active_interactions', ['D', 'C'])}`"
        )
        if model_diagnostics.get("sealed_authorization_mode"):
            lines.append(f"- **Pre-Test QC Gate Authorization Mode:** `{model_diagnostics['sealed_authorization_mode']}`")
        lines.append("")

    headline = falsification_report.get("headline_decision_criteria")
    if isinstance(headline, dict) and "headline_h1_supported" in headline:
        lines.append("## Pre-Committed V2 Headline Decision (`H1`: `Model G` vs. `Model A`)")
        lines.append(
            f"- **Overall `H1` Supported:** `{headline.get('headline_h1_supported')}` "
            f"(`Delta(G vs A) = {headline.get('gain_g_vs_a_quarter_mean_pp', 0.0):+.4f} pp`, "
            f"2Q Circular Block 95% CI `{headline.get('circular_2q_boot_95ci_pp')}`, "
            f"Challenge 01 Valid/Passed: `{headline.get('criterion_5_exceeds_challenge1_shuffle_95pct')}`)"
        )
        tax = falsification_report.get("empirical_outcome_taxonomy")
        if isinstance(tax, dict) and tax.get("outcome_regime"):
            lines.append(f"- **Pre-Committed Empirical Outcome Regime:** `{tax['outcome_regime']}`")
            lines.append(f"  - {tax.get('scientific_interpretation', '')}")
            if tax.get("mandatory_reporting_caveats"):
                lines.append(f"  - Mandatory Reporting Caveats: `{tax['mandatory_reporting_caveats']}`")
        lines.append("")

    flow_rows = _extract_cohort_flow_rows(cohort_flow_ledger)
    if flow_rows:
        lines.append("## Cohort Flow & Attrition Table (`SIC 35–38`)")
        lines.append("")
        lines.append("| Stage | Observations | Notes |")
        lines.append("| :--- | :---: | :--- |")
        for fr in flow_rows:
            lines.append(f"| `{fr['stage']}` | {fr['count']} | {fr['notes']} |")
        lines.append("")

    for tname, tbl in summary_tables.items():
        if not isinstance(tbl, dict) or not tbl.get("models"):
            continue
        bmk = tbl.get("benchmark", "m3")
        gain_key = f"paired_mae_gain_vs_{bmk}_quarter_mean_pp"
        lines.append(
            f"## `{tname}` (`N = {tbl.get('n_obs', 0)}`, `Quarters = {tbl.get('n_quarters', 0)}`, "
            f"`Distinct Sources = {tbl.get('n_distinct_primary_sources', 'n/a')}`)"
        )
        lines.append("")
        lines.append(
            f"| Model | Q-Equal MAE (pp) | Gain vs `{bmk.upper()}` (pp) | 2Q Block 95% CI | QTZ EPA t | EWC HAR t | Q-Eq 3-Way Cluster t | Pos Qs |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for mk, md in tbl["models"].items():
            ci2 = md.get("circular_2q_boot_95ci_pp", md.get("block_boot_95ci_pp", [0.0, 0.0]))
            cl3_eq_t = md.get(
                "three_way_cluster_quarter_equal_t_stat",
                md.get("three_way_cluster_t_stat", md.get("two_way_cluster_t_stat", 0.0)),
            )
            ewc_t = md.get("ewc_har_t_stat", md.get("newey_west_t_stat", 0.0))
            lines.append(
                f"| `{mk.upper()}` | {md.get('quarter_equal_mae_pp')} | "
                f"{md.get(gain_key, 0.0):+.4f} | [{ci2[0]:+.3f}, {ci2[1]:+.3f}] | "
                f"{md.get('qtz_panel_epa_t_stat', md.get('two_way_cluster_t_stat', 0.0)):.2f} | "
                f"{ewc_t:.2f} | {cl3_eq_t:.2f} | "
                f"{md.get('positive_quarters_count', 0)}/{tbl.get('n_quarters', 0)} |"
            )
        lines.append("")

    c1 = falsification_report.get("challenge_01_source_explanation_shuffle")
    if isinstance(c1, dict) and "actual_g_vs_a_gain_pp" in c1:
        lines.append("## V2 Predetermined Challenges (`01–03`)")
        cell_diag = c1.get("cell_size_diagnostics") or {}
        lines.append(
            f"- **Challenge 01 (Within-`SIC2 x Quarter` Joint `A & G` Source Shuffle, `{c1.get('n_permutations')}x`):** "
            f"Actual `Delta(G vs A) = {c1.get('actual_g_vs_a_gain_pp'):+.4f} pp` vs. Shuffled 95th Pct "
            f"`{c1.get('shuffled_null_95th_pct_pp'):+.4f} pp` (`p = {c1.get('fisher_randomization_p_value')}`, "
            f"Movable Source Fraction `{c1.get('movable_source_fraction')}`, "
            f"`log10(Distinct Perms) = {cell_diag.get('eval_log10_distinct_permutations', 'n/a')}`)"
        )

    eff_h2 = h2_report or falsification_report.get("h2_directional_transfer_slopes")
    if isinstance(eff_h2, dict) and eff_h2.get("h2_evaluated"):
        lines.append(
            f"- **H2 Directional Transfer Slopes:** Shared Demand `Slope_D = {eff_h2.get('mean_marginal_slope_shared_demand_D'):+.4f}` "
            f"vs. Competition `Slope_C = {eff_h2.get('mean_marginal_slope_competition_C'):+.4f}` "
            f"(`Gap = {eff_h2.get('h2_slope_gap_D_minus_C'):+.4f}`, `H2a Ordering = {eff_h2.get('h2a_directional_ordering_supported')}`, "
            f"`H2b Negative C = {eff_h2.get('h2b_negative_competitive_transfer_supported')}`, Regime: `{eff_h2.get('competitive_transfer_regime')}`)"
        )

    f1 = falsification_report.get("f1_within_quarter_sector_explanation_shuffle")
    if isinstance(f1, dict) and "actual_m5_vs_m3_gain_pp" in f1:
        lines.append("## Stress & Placebo Highlights")
        lines.append(
            f"- **F1 Within-(Quarter, Sector) Shuffle (`{f1.get('n_permutations')}x` in `{f1.get('elapsed_seconds')}s`):** "
            f"Actual gain `{f1.get('actual_m5_vs_m3_gain_pp'):+.4f} pp` vs. Shuffled Null Mean "
            f"`{f1.get('shuffled_null_mean_gain_pp'):+.4f} pp` (Fisher `p = {f1.get('fisher_randomization_p_value')}`)"
        )
    f3 = falsification_report.get("f3_sector_and_regime_stability")
    if isinstance(f3, dict) and f3.get("pooled_true_out_of_sector_loso_gain_vs_m3_pp") is not None:
        lines.append(
            f"- **F3 True Out-of-Sector Re-Fitted LOSO Gain vs. M3:** "
            f"`{f3['pooled_true_out_of_sector_loso_gain_vs_m3_pp']:+.4f} pp`"
        )

    if isinstance(casebook, dict):
        v2_wins = casebook.get("top_wins_g_over_a") or []
        v2_fails = casebook.get("top_failures_g_worse_than_a") or []
        if v2_wins or v2_fails:
            lines.append("")
            lines.append("## Out-of-Sample Case Studies & Mandatory Two Failure Cases (`Model G` vs. `Model A`)")
            if v2_wins:
                lines.append("")
                lines.append("### Representative Conditional Wins (`|e_A| - |e_G| > 0`)")
                for idx_w, cw in enumerate(v2_wins[:2], start=1):
                    quote_w = (
                        cw.get("source_D_span_text")
                        or cw.get("source_C_span_text")
                        or cw.get("source_F_span_text")
                        or "Unattributed numerical peer release"
                    )
                    lines.append(
                        f"{idx_w}. **`{cw.get('primary_source_ticker')}` -> `{cw.get('target_ticker')}` (`{cw.get('calendar_quarter')}`, "
                        f"Cutoff `{str(cw.get('forecast_tau_et', ''))[:10]}`):** "
                        f"Source surprise `s = {cw.get('primary_source_surprise_pp', 0.0):+.2f} pp` "
                        f"(`D={cw.get('source_D_score', 0.0):.2f}, C={cw.get('source_C_score', 0.0):.2f}, F={cw.get('source_F_score', 0.0):.2f}`). "
                        f"Actual `{cw.get('actual_yoy_pp', 0.0):+.2f} pp` | `Model A = {cw.get('pred_a_pp', 0.0):+.2f} pp` vs. "
                        f"`Model G = {cw.get('pred_g_pp', 0.0):+.2f} pp` (**Gain `{cw.get('g_error_reduction_vs_a_pp', 0.0):+.2f} pp`**). "
                        f"Evidence (`{cw.get('primary_source_8k_accession', 'EX-99.1')}`): *\"{quote_w[:220]}\"*"
                    )
            if v2_fails:
                lines.append("")
                lines.append("### Mandatory Failure Cases (`|e_A| - |e_G| < 0`, Proposal Page 10)")
                for idx_f, cf in enumerate(v2_fails[:2], start=1):
                    quote_f = (
                        cf.get("source_D_span_text")
                        or cf.get("source_C_span_text")
                        or cf.get("source_F_span_text")
                        or cf.get("source_offsetting_span_text")
                        or "No explicit driver span"
                    )
                    lines.append(
                        f"{idx_f}. **`{cf.get('primary_source_ticker')}` -> `{cf.get('target_ticker')}` (`{cf.get('calendar_quarter')}`, "
                        f"Cutoff `{str(cf.get('forecast_tau_et', ''))[:10]}`):** "
                        f"Source surprise `s = {cf.get('primary_source_surprise_pp', 0.0):+.2f} pp` "
                        f"(`D={cf.get('source_D_score', 0.0):.2f}, C={cf.get('source_C_score', 0.0):.2f}, F={cf.get('source_F_score', 0.0):.2f}`, "
                        f"`Offsetting={cf.get('source_has_offsetting_driver', 0)}`). "
                        f"Actual `{cf.get('actual_yoy_pp', 0.0):+.2f} pp` | `Model A = {cf.get('pred_a_pp', 0.0):+.2f} pp` vs. "
                        f"`Model G = {cf.get('pred_g_pp', 0.0):+.2f} pp` (**Error Increase `{cf.get('g_error_reduction_vs_a_pp', 0.0):+.2f} pp`**). "
                        f"Evidence (`{cf.get('primary_source_8k_accession', 'EX-99.1')}`): *\"{quote_f[:220]}\"*"
                    )
    lines.append("")
    return "\n".join(lines)


def _render_publication_figures(summary_tables, model_diagnostics, falsification_report, out_p):
    """Render all 5 publication figures when `matplotlib` is installed."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    rendered = []

    # --- Figure 1: Model Hierarchy MAE + Paired Gain Forest Plot with 95% Circular Block-Bootstrap CIs ---
    tbl_name, target_tbl = _pick_primary_summary_table(summary_tables)
    m_dict = target_tbl.get("models", {})
    if m_dict:
        try:
            bmk = target_tbl.get("benchmark", "m3")
            gain_col = f"paired_mae_gain_vs_{bmk}_quarter_mean_pp"
            keys = list(m_dict.keys())
            labels = [k.upper() for k in keys]
            maes = [float(m_dict[k]["quarter_equal_mae_pp"]) for k in keys]

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.6))
            palette = [
                "#64748b"
                if k in {"z", "p", "o", "n", "n_gbt", "m0", "m1", "m2", "m3"}
                else ("#0284c7" if k in {"a", "g_capacity", "g_dict", "m4", "m5_dict"} else "#0f766e")
                for k in keys
            ]
            ax1.bar(labels, maes, color=palette, edgecolor="#0f172a", linewidth=0.6)
            ax1.set_ylabel("Equal-Quarter-Weighted MAE (pp)")
            ax1.set_title(f"Model Ladder MAE ({tbl_name[:34]})")
            ax1.tick_params(axis="x", rotation=30)
            ax1.grid(axis="y", alpha=0.3)

            forest_keys = [k for k in keys if k not in {"z", "m0"} and gain_col in m_dict[k]]
            y_pos = list(range(len(forest_keys)))
            gains = [float(m_dict[k][gain_col]) for k in forest_keys]
            err_lo = [
                max(0.0, float(m_dict[k][gain_col]) - float(m_dict[k].get("block_boot_95ci_pp", [0.0, 0.0])[0]))
                for k in forest_keys
            ]
            err_hi = [
                max(0.0, float(m_dict[k].get("block_boot_95ci_pp", [0.0, 0.0])[1]) - float(m_dict[k][gain_col]))
                for k in forest_keys
            ]
            ax2.axvline(0.0, color="#dc2626", linestyle="--", linewidth=1.1, label=f"{bmk.upper()} Hurdle")
            ax2.errorbar(
                gains,
                y_pos,
                xerr=[err_lo, err_hi],
                fmt="o",
                color="#0f766e",
                ecolor="#334155",
                elinewidth=1.4,
                capsize=4,
            )
            ax2.set_yticks(y_pos)
            ax2.set_yticklabels([k.upper() for k in forest_keys])
            ax2.invert_yaxis()
            ax2.set_xlabel(f"Paired MAE Reduction vs. {bmk.upper()} (pp, >0 beats {bmk.upper()})")
            ax2.set_title("Paired Forecast Gain & 95% 2Q Circular Block-Bootstrap CI")
            ax2.grid(axis="x", alpha=0.3)

            fig.tight_layout()
            f1_path = out_p / "fig1_model_ladder_mae_and_forest.png"
            fig.savefig(f1_path, dpi=180)
            plt.close(fig)
            rendered.append(f1_path)
        except Exception:
            plt.close("all")

    # --- Figure 2: Event-Time Forecast Error Decay (-21d -> -1d before Target Reveal) ---
    ev_curve = falsification_report.get("f5_event_time_trajectory_curve")
    if isinstance(ev_curve, dict) and len(ev_curve) >= 2:
        try:
            ordered_items = []
            for k, v in ev_curve.items():
                if isinstance(v, dict) and k.startswith("tau_") and k.endswith("d"):
                    ordered_items.append((int(k[4:-1]), v))
            ordered_items.sort(key=lambda x: x[0])

            if ordered_items:
                xs = [x[0] for x in ordered_items]
                fig, ax1 = plt.subplots(figsize=(8.0, 4.5))
                for m_col, lbl, clr, ls in (
                    ("m1_mae_pp", "M1 / O (Pre-Season Own/Guidance)", "#64748b", ":"),
                    ("m3_mae_pp", "M3 / N (10-K Peer Numbers Only)", "#1e293b", "--"),
                    ("m5_mae_pp", "M5 / G (Conditional Attribution Gate)", "#0f766e", "-"),
                    ("m6_mae_pp", "M6 (Segment-Routed + Null-Space)", "#0284c7", "-."),
                ):
                    ys = [it[1].get(m_col) for it in ordered_items]
                    if all(y is not None for y in ys):
                        ax1.plot(xs, [float(y) for y in ys], marker="o", label=lbl, color=clr, linestyle=ls, linewidth=1.8)

                ax1.set_xlabel("Decision Clock Offset Prior to Target Earliest Reveal (Calendar Days)")
                ax1.set_ylabel("Equal-Quarter-Weighted MAE (pp)")
                ax1.set_title("Event-Time Forecast Error Decay as Early Peers Announce")
                ax1.grid(True, alpha=0.3)

                ax2 = ax1.twinx()
                cov = [100.0 * float(it[1].get("actionable_fraction", 0.0)) for it in ordered_items]
                ax2.fill_between(xs, 0, cov, color="#94a3b8", alpha=0.16)
                ax2.set_ylabel("Targets with >=1 Announced Peer (%)", color="#475569")
                ax2.set_ylim(0, 105)

                ax1.legend(loc="upper right", fontsize=8.5)
                fig.tight_layout()
                f2_path = out_p / "fig2_event_time_error_decay.png"
                fig.savefig(f2_path, dpi=180)
                plt.close(fig)
                rendered.append(f2_path)
        except Exception:
            plt.close("all")

    # --- Figure 3: Learned Economic Channel Transfer Weights ---
    v2_g_coefs = (model_diagnostics.get("last_fold_coefs") or {}).get("g")
    coefs_core = (
        v2_g_coefs
        or model_diagnostics.get("last_fold_m5_core_coefs")
        or model_diagnostics.get("last_fold_m5_coefs")
        or {}
    )
    if v2_g_coefs:
        focus_keys = (
            "source_s_pp",
            "source_s_x_cosine",
            "source_s_x_lm_net_tone",
            "D_score",
            "C_score",
            "F_score",
            "source_s_x_D",
            "source_s_x_C",
        )
        coef_items = [(k, float(v2_g_coefs[k])) for k in focus_keys if k in v2_g_coefs]
    else:
        coef_items = [(k, float(v)) for k, v in coefs_core.items() if k != "intercept"]

    if coef_items:
        try:
            names = [k.replace("core_", "").replace("_", " ") for k, _ in coef_items]
            vals = [v for _, v in coef_items]
            colors = ["#0f766e" if v >= 0 else "#be123c" for v in vals]

            fig, ax = plt.subplots(figsize=(8.2, 4.4))
            y_idx = list(range(len(names)))
            ax.axvline(0.0, color="#334155", linewidth=1.0)
            ax.barh(y_idx, vals, color=colors, edgecolor="#0f172a", height=0.58)
            ax.set_yticks(y_idx)
            ax.set_yticklabels(names)
            ax.invert_yaxis()
            ax.set_xlabel("Learned Coefficient (+ Shared Demand Amplification | - Competitive Attenuation)")
            ax.set_title("Learned Out-of-Sample Economic Attribution Weights")
            ax.grid(axis="x", alpha=0.3)

            fig.tight_layout()
            f3_path = out_p / "fig3_learned_economic_channel_weights.png"
            fig.savefig(f3_path, dpi=180)
            plt.close(fig)
            rendered.append(f3_path)
        except Exception:
            plt.close("all")

    # --- Figure 4: Within-Industry-Quarter Explanation Shuffle Null Histogram (V2 Challenge 01 or V1 F1) ---
    shuf_rep = falsification_report.get("challenge_01_source_explanation_shuffle") or falsification_report.get(
        "f1_within_quarter_sector_explanation_shuffle"
    )
    if isinstance(shuf_rep, dict) and shuf_rep.get("null_gains_sample"):
        try:
            sample = [float(x) for x in shuf_rep["null_gains_sample"]]
            actual_g = float(
                shuf_rep.get("actual_g_vs_a_gain_pp", shuf_rep.get("actual_m5_vs_m3_gain_pp", 0.0))
            )
            p95 = float(shuf_rep.get("shuffled_null_95th_pct_pp", 0.0))
            p_val = float(shuf_rep.get("fisher_randomization_p_value", 1.0))

            fig, ax = plt.subplots(figsize=(7.6, 4.3))
            ax.hist(
                sample,
                bins=min(32, max(10, len(sample) // 10)),
                color="#cbd5e1",
                edgecolor="#475569",
                alpha=0.85,
                label="Shuffled Source Explanations Null",
            )
            ax.axvline(p95, color="#d97706", linestyle="--", linewidth=1.4, label=f"95th Pct Null ({p95:+.3f} pp)")
            ax.axvline(
                actual_g,
                color="#0f766e",
                linestyle="-",
                linewidth=2.4,
                label=f"Actual Conditional Gain ({actual_g:+.3f} pp, p={p_val:.4f})",
            )
            ax.set_xlabel("Paired MAE Reduction (percentage points)")
            ax.set_ylabel("Permutation Count")
            ax.set_title(f"Within-(Industry, Quarter) Source Explanation Shuffle ({len(sample)}x)")
            ax.legend(loc="best", fontsize=9)
            ax.grid(axis="y", alpha=0.3)

            fig.tight_layout()
            f4_path = out_p / "fig4_shuffle_placebo_null_histogram.png"
            fig.savefig(f4_path, dpi=180)
            plt.close(fig)
            rendered.append(f4_path)
        except Exception:
            plt.close("all")

    # --- Figure 5 (NEW V2): Quarter-by-Quarter Paired Error Differential Bar Chart (`d_q`) ---
    primary_mk = "g" if "g" in m_dict else ("m5" if "m5" in m_dict else None)
    if primary_mk and isinstance(m_dict.get(primary_mk, {}).get("quarterly_paired_gains_pp"), dict):
        q_map = m_dict[primary_mk]["quarterly_paired_gains_pp"]
        if q_map:
            try:
                qs = list(q_map.keys())
                q_vals = [float(q_map[q]) for q in qs]
                bmk = target_tbl.get("benchmark", "a").upper()
                clrs = ["#0f766e" if v >= 0.0 else "#be123c" for v in q_vals]

                fig, ax = plt.subplots(figsize=(9.2, 4.3))
                mean_dq = sum(q_vals) / len(q_vals)
                ax.axhline(0.0, color="#0f172a", linewidth=1.0)
                ax.axhline(0.10, color="#0284c7", linestyle="--", linewidth=1.1, label="+0.10 pp Practical Hurdle")
                ax.axhline(
                    mean_dq,
                    color="#0f766e",
                    linestyle=":",
                    linewidth=1.5,
                    label=f"Q-Equal Mean Delta ({mean_dq:+.3f} pp)",
                )
                ax.bar(qs, q_vals, color=clrs, edgecolor="#0f172a", linewidth=0.6)
                ax.set_ylabel(f"Quarterly Paired MAE Gain ({primary_mk.upper()} vs. {bmk}, pp)")
                ax.set_title(f"Quarter-by-Quarter Out-of-Sample Paired Forecast Gains ({primary_mk.upper()} vs. {bmk})")
                ax.tick_params(axis="x", rotation=35)
                ax.legend(loc="best", fontsize=9)
                ax.grid(axis="y", alpha=0.3)

                fig.tight_layout()
                f5_path = out_p / "fig5_quarterly_paired_gains_bar.png"
                fig.savefig(f5_path, dpi=180)
                plt.close(fig)
                rendered.append(f5_path)
            except Exception:
                plt.close("all")

    return rendered


def _extract_cohort_flow_rows(cohort_flow_ledger):
    """Normalize `cohort_flow_summary` into flat `(stage, count, notes)` rows for CSV & Markdown export."""
    if not isinstance(cohort_flow_ledger, dict):
        return []
    summary = cohort_flow_ledger.get("cohort_flow_summary", cohort_flow_ledger)
    if not isinstance(summary, dict):
        return []
    rows = []
    stage_counts = summary.get("stage_counts") or summary.get("stages")
    if isinstance(stage_counts, dict):
        for stg, cnt in stage_counts.items():
            rows.append({"stage": str(stg), "count": cnt, "notes": "panel_attrition_stage"})
    elif isinstance(stage_counts, list):
        for item in stage_counts:
            if isinstance(item, dict) and "stage" in item:
                rows.append(
                    {
                        "stage": str(item["stage"]),
                        "count": item.get("count", item.get("n", 0)),
                        "notes": str(item.get("description") or item.get("reason") or ""),
                    }
                )
    for k, v in summary.items():
        if k in {"stage_counts", "stages", "graph_diagnostics"}:
            continue
        if isinstance(v, (int, float, str)):
            rows.append({"stage": str(k), "count": v, "notes": "summary_metric"})
    return rows


def _render_standalone_svg_figures(summary_tables, out_p):
    """Always render zero-dependency vector SVG plots (`fig5_quarterly_paired_gains.svg` & `fig1_model_ladder_forest.svg`)."""
    rendered = []
    tbl_name, target_tbl = _pick_primary_summary_table(summary_tables)
    m_dict = target_tbl.get("models", {})
    if not m_dict:
        return rendered

    bmk = str(target_tbl.get("benchmark", "a"))
    primary_mk = "g" if "g" in m_dict else ("m5" if "m5" in m_dict else ("n" if "n" in m_dict else None))

    # 1) Figure 5 SVG: Quarter-by-Quarter Paired Error Differential Bar Chart (Proposal Page 10 mandatory plot)
    if primary_mk and isinstance(m_dict.get(primary_mk, {}).get("quarterly_paired_gains_pp"), dict):
        q_map = m_dict[primary_mk]["quarterly_paired_gains_pp"]
        if q_map:
            qs = list(q_map.keys())
            vals = [float(q_map[q]) for q in qs]
            mean_v = sum(vals) / len(vals)
            max_abs = max(0.25, max(abs(v) for v in vals), abs(mean_v), 0.12) * 1.18
            w, h = 820, 360
            ml, mr, mt, mb = 68, 28, 48, 72
            pw, ph = w - ml - mr, h - mt - mb

            def _y_px(val):
                return mt + (max_abs - val) / (2.0 * max_abs) * ph

            y0 = _y_px(0.0)
            y_hurdle = _y_px(0.10)
            y_mean = _y_px(mean_v)
            step_x = pw / max(len(qs), 1)
            bar_w = max(8.0, min(36.0, step_x * 0.64))

            bars_svg = []
            for idx, (ql, v) in enumerate(zip(qs, vals)):
                cx = ml + (idx + 0.5) * step_x
                bx = cx - 0.5 * bar_w
                yv = _y_px(v)
                top = min(y0, yv)
                bh = max(1.5, abs(yv - y0))
                fill = "#0f766e" if v >= 0.0 else "#be123c"
                bars_svg.append(
                    f'<rect x="{bx:.1f}" y="{top:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" '
                    f'fill="{fill}" stroke="#0f172a" stroke-width="0.7" />'
                )
                bars_svg.append(
                    f'<text x="{cx:.1f}" y="{h - mb + 18:.1f}" font-size="10.5" fill="#334155" '
                    f'text-anchor="end" transform="rotate(-35 {cx:.1f} {h - mb + 18:.1f})">{html.escape(ql)}</text>'
                )

            svg5 = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="-apple-system,Segoe UI,Roboto,Arial,sans-serif">
  <rect width="{w}" height="{h}" fill="#ffffff" />
  <text x="{w / 2:.1f}" y="26" text-anchor="middle" font-size="14" font-weight="600" fill="#0f172a">Quarter-by-Quarter Out-of-Sample Paired MAE Gain ({html.escape(primary_mk.upper())} vs. {html.escape(bmk.upper())}, pp)</text>
  <line x1="{ml}" y1="{mt}" x2="{ml}" y2="{h - mb}" stroke="#94a3b8" stroke-width="1" />
  <line x1="{ml}" y1="{y0:.1f}" x2="{w - mr}" y2="{y0:.1f}" stroke="#0f172a" stroke-width="1.2" />
  <line x1="{ml}" y1="{y_hurdle:.1f}" x2="{w - mr}" y2="{y_hurdle:.1f}" stroke="#0284c7" stroke-width="1.1" stroke-dasharray="5,4" />
  <text x="{w - mr - 4}" y="{y_hurdle - 4:.1f}" text-anchor="end" font-size="10" fill="#0284c7">+0.10 pp Practical Hurdle</text>
  <line x1="{ml}" y1="{y_mean:.1f}" x2="{w - mr}" y2="{y_mean:.1f}" stroke="#0f766e" stroke-width="1.3" stroke-dasharray="2,3" />
  <text x="{ml + 6}" y="{max(mt + 12, y_mean - 5):.1f}" font-size="10.5" font-weight="600" fill="#0f766e">Mean Delta = {mean_v:+.3f} pp</text>
  <text x="{ml - 8}" y="{mt + 6}" text-anchor="end" font-size="10" fill="#475569">{max_abs:+.2f}</text>
  <text x="{ml - 8}" y="{y0 + 4:.1f}" text-anchor="end" font-size="10" fill="#0f172a">0.00</text>
  <text x="{ml - 8}" y="{h - mb}" text-anchor="end" font-size="10" fill="#475569">{-max_abs:+.2f}</text>
  {"".join(bars_svg)}
</svg>
"""
            p5 = out_p / "fig5_quarterly_paired_gains.svg"
            p5.write_text(svg5, encoding="utf-8")
            rendered.append(p5)

    # 2) Figure 1 SVG: Cumulative Model Ladder MAE & 2Q Block-Bootstrap 95% CI Forest Plot
    gain_col = f"paired_mae_gain_vs_{bmk}_quarter_mean_pp"
    f_keys = [k for k in m_dict.keys() if k not in {"z", "m0"} and gain_col in m_dict[k]]
    if f_keys:
        w1, h1 = 760, max(240, 76 + 32 * len(f_keys))
        ml1, mr1, mt1, mb1 = 120, 44, 46, 36
        pw1 = w1 - ml1 - mr1
        all_pts = [0.0, 0.10]
        for k in f_keys:
            gv = float(m_dict[k][gain_col])
            ci = m_dict[k].get("circular_2q_boot_95ci_pp", m_dict[k].get("block_boot_95ci_pp", [gv, gv]))
            all_pts.extend([gv, float(ci[0]), float(ci[1])])
        span = max(0.25, max(abs(x) for x in all_pts)) * 1.18

        def _x_px(val):
            return ml1 + (val + span) / (2.0 * span) * pw1

        x0 = _x_px(0.0)
        rows_svg = []
        for idx, k in enumerate(f_keys):
            cy = mt1 + 20 + idx * 30
            gv = float(m_dict[k][gain_col])
            mae_v = float(m_dict[k].get("quarter_equal_mae_pp", 0.0))
            ci = m_dict[k].get("circular_2q_boot_95ci_pp", m_dict[k].get("block_boot_95ci_pp", [gv, gv]))
            x_lo, x_hi, x_pt = _x_px(float(ci[0])), _x_px(float(ci[1])), _x_px(gv)
            rows_svg.append(
                f'<text x="{ml1 - 10}" y="{cy + 4}" text-anchor="end" font-size="11" font-weight="600" fill="#0f172a">'
                f'{html.escape(k.upper())} ({mae_v:.2f})</text>'
                f'<line x1="{x_lo:.1f}" y1="{cy}" x2="{x_hi:.1f}" y2="{cy}" stroke="#334155" stroke-width="1.8" />'
                f'<circle cx="{x_pt:.1f}" cy="{cy}" r="4.2" fill="#0f766e" stroke="#0f172a" stroke-width="0.8" />'
            )
        svg1 = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w1}" height="{h1}" viewBox="0 0 {w1} {h1}" font-family="-apple-system,Segoe UI,Roboto,Arial,sans-serif">
  <rect width="{w1}" height="{h1}" fill="#ffffff" />
  <text x="{w1 / 2:.1f}" y="25" text-anchor="middle" font-size="13.5" font-weight="600" fill="#0f172a">Model Ladder MAE (pp) &amp; Paired Gain vs. {html.escape(bmk.upper())} ({html.escape(tbl_name[:36])})</text>
  <line x1="{x0:.1f}" y1="{mt1}" x2="{x0:.1f}" y2="{h1 - mb1}" stroke="#dc2626" stroke-width="1.2" stroke-dasharray="4,3" />
  {"".join(rows_svg)}
  <text x="{ml1}" y="{h1 - 12}" font-size="10" fill="#475569">{-span:+.2f} pp</text>
  <text x="{x0:.1f}" y="{h1 - 12}" text-anchor="middle" font-size="10" fill="#dc2626">0.00 pp ({html.escape(bmk.upper())})</text>
  <text x="{w1 - mr1}" y="{h1 - 12}" text-anchor="end" font-size="10" fill="#475569">{span:+.2f} pp</text>
</svg>
"""
        p1 = out_p / "fig1_model_ladder_forest.svg"
        p1.write_text(svg1, encoding="utf-8")
        rendered.append(p1)

    return rendered


def build_reproducibility_manifest(model_diagnostics, *, pre_test_qc_decision=None, config_path=None):
    """Capture git revision, Python/OS runtime, installed library versions, and config/QC SHA-256 digests."""
    repo_root = Path(__file__).resolve().parents[2]
    git_sha = "unknown"
    git_branch = "unknown"
    git_dirty = None
    try:
        git_sha = (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root, stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
        git_branch = (
            subprocess.check_output(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_root, stderr=subprocess.DEVNULL
            )
            .decode("utf-8")
            .strip()
        )
        status_out = (
            subprocess.check_output(["git", "status", "--porcelain"], cwd=repo_root, stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
        git_dirty = bool(status_out)
    except Exception:
        pass

    cfg_p = Path(config_path) if config_path else (repo_root / "configs" / "protocol_v2.toml")
    cfg_sha = None
    if cfg_p.exists():
        cfg_sha = hashlib.sha256(cfg_p.read_bytes()).hexdigest()

    pkg_versions = {}
    for pkg in (
        "numpy",
        "pandas",
        "pyarrow",
        "scipy",
        "scikit-learn",
        "lightgbm",
        "torch",
        "transformers",
        "vllm",
        "matplotlib",
    ):
        try:
            pkg_versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pkg_versions[pkg] = None

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_id": model_diagnostics.get("protocol_id", "earnings_readthrough_v2"),
        "protocol_config_path": str(cfg_p.name) if cfg_p else None,
        "protocol_config_sha256": cfg_sha,
        "pre_test_qc_decision_sha256": (pre_test_qc_decision or {}).get("decision_sha256"),
        "sealed_authorization_mode": model_diagnostics.get("sealed_authorization_mode"),
        "source_control": {
            "git_commit_sha": git_sha,
            "git_branch": git_branch,
            "git_dirty_working_tree": git_dirty,
        },
        "environment": {
            "python_version": sys.version.split()[0],
            "platform_system": platform.system(),
            "platform_release": platform.release(),
            "platform_machine": platform.machine(),
            "packages": pkg_versions,
        },
        "nlp_temporal_provenance": {
            "track_a_frozen_encoder": "yiyanghkust/finbert-pretrain",
            "track_a_pinned_revision": "5b0dae1",
            "track_a_checkpoint_date": "2021-09-15",
            "test_window_start": "2022-01-01",
            "zero_test_time_llm_dependency": True,
        },
        "public_data_reproduction_commands": [
            "PYTHONPATH=src python3 -m earnings_readthrough.cli --config configs/protocol_v2.toml ingest-panel",
            "PYTHONPATH=src python3 -m earnings_readthrough.cli --config configs/protocol_v2.toml fetch-filings",
            "PYTHONPATH=src python3 -m earnings_readthrough.cli --config configs/protocol_v2.toml export-v2-annotations",
            "PYTHONPATH=src python3 -m earnings_readthrough.cli --config configs/protocol_v2.toml train-v2-window-encoder",
            "PYTHONPATH=src python3 -m earnings_readthrough.cli --config configs/protocol_v2.toml evaluate-v2-qc-gates",
            "PYTHONPATH=src python3 -m earnings_readthrough.cli --config configs/protocol_v2.toml --permutations 500 run-v2-sealed-eval",
        ],
    }


def export_results_bundle(
    scored_rows,
    summary_tables,
    model_diagnostics,
    falsification_report,
    casebook,
    out_dir,
    bundle_zip_name="results_bundle.zip",
    *,
    cohort_flow_ledger=None,
    pre_test_qc_decision=None,
    h2_directional_slopes=None,
    include_interactive_inspector=True,
    config_path=None,
):
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    files_to_zip = []

    def _write_json(fname, payload):
        fp = out_p / fname
        fp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        files_to_zip.append(fp)

    _write_json("summary_tables.json", summary_tables)
    _write_json("learned_coefficients.json", model_diagnostics)
    _write_json("falsification_stress_tests.json", falsification_report)
    _write_json("wins_and_failures_casebook.json", casebook)
    _write_json(
        "reproducibility_manifest.json",
        build_reproducibility_manifest(
            model_diagnostics,
            pre_test_qc_decision=pre_test_qc_decision,
            config_path=config_path,
        ),
    )

    if cohort_flow_ledger is not None:
        _write_json("cohort_flow_summary.json", cohort_flow_ledger)
        flow_rows = _extract_cohort_flow_rows(cohort_flow_ledger)
        if flow_rows:
            flow_csv = out_p / "cohort_flow_table.csv"
            with flow_csv.open("w", newline="", encoding="utf-8") as cf_f:
                cf_w = csv.DictWriter(cf_f, fieldnames=["stage", "count", "notes"])
                cf_w.writeheader()
                for fr in flow_rows:
                    cf_w.writerow(fr)
            files_to_zip.append(flow_csv)
    if pre_test_qc_decision is not None:
        _write_json("pre_test_qc_decision.json", pre_test_qc_decision)
    if h2_directional_slopes is not None:
        _write_json("h2_directional_slopes.json", h2_directional_slopes)

    ann_guide_src = Path(__file__).resolve().parents[2] / "docs" / "ANNOTATION_GUIDE_V2.md"
    if ann_guide_src.exists():
        ann_guide_dst = out_p / "ANNOTATION_GUIDE_V2.md"
        if ann_guide_src.resolve() != ann_guide_dst.resolve():
            shutil.copyfile(ann_guide_src, ann_guide_dst)
        files_to_zip.append(ann_guide_dst)

    md_path = out_p / "RESULTS_SUMMARY.md"
    md_path.write_text(
        _build_markdown_summary(
            summary_tables,
            model_diagnostics,
            falsification_report,
            h2_directional_slopes,
            casebook=casebook,
            cohort_flow_ledger=cohort_flow_ledger,
        ),
        encoding="utf-8",
    )
    files_to_zip.append(md_path)

    # Complete row-level predictions & SEC filing evidence-pointers CSV (Proposal Page 10 Paper Package)
    csv_path = out_p / "panel_predictions.csv"
    scalar_cols = [
        "row_id",
        "clock_mode",
        "calendar_quarter",
        "tau_month",
        "split_name",
        "sector",
        "sic",
        "sic2",
        "cik",
        "ticker",
        "period_end",
        "days_since_quarter_close",
        "actual_days_until_target_reports",
        "graph_as_of_date",
        "latest_10k_accession_pit",
        "tnic_hhi",
        "primary_source_available_et",
        "forecast_tau_et",
        "target_earliest_reveal_et",
        "num_announced_tnic_peers",
        "num_strict_aligned_peers",
        "num_staggered_peers",
        "other_early_sic2_count",
        "other_early_sic2_median_surprise_pp",
        "b_target_pp",
        "y_target_pp",
        "orig_vintage_y_target_pp",
        "r_target_revision_pp",
        "is_recast_denominator",
        "recast_wedge_pp",
        "has_discontinued_ops_tag",
        "sigma_i_pp",
        "primary_source_cik",
        "primary_source_ticker",
        "primary_source_8k_accession",
        "primary_source_ex99_sha256",
        "primary_source_cosine",
        "primary_source_shared_terms",
        "primary_source_b_pp",
        "primary_source_yoy_pp",
        "primary_source_surprise_pp",
        "primary_source_sign_mismatch",
        "primary_source_basis_differs",
        "primary_source_is_recast",
        "source_D_score",
        "source_C_score",
        "source_F_score",
        "source_has_any_driver_evidence",
        "source_has_offsetting_driver",
        "source_has_mixed_segment_scope",
        "source_lm_net_tone",
        "source_D_span_text",
        "source_C_span_text",
        "source_F_span_text",
        "source_offsetting_span_text",
        "pred_z_pp",
        "pred_p_pp",
        "pred_o_pp",
        "pred_n_pp",
        "pred_n_gbt_pp",
        "pred_a_dict_pp",
        "pred_a_pp",
        "pred_g_capacity_pp",
        "pred_g_dict_pp",
        "pred_g_pp",
        "pred_m0_pp",
        "pred_m1_pp",
        "pred_m2_pp",
        "pred_m3_pp",
        "pred_m4_pp",
        "pred_m5_dict_pp",
        "pred_m5_core_pp",
        "pred_m5_full_pp",
        "pred_m5_pp",
        "pred_m6_pp",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=scalar_cols, extrasaction="ignore")
        writer.writeheader()
        for r in scored_rows:
            if not r.get("is_warmup_quarter", False):
                writer.writerow(r)
    files_to_zip.append(csv_path)

    if include_interactive_inspector and scored_rows:
        html_path = export_interactive_forecast_inspector(
            scored_rows,
            out_p / "interactive_readthrough_inspector.html",
            summary_metadata={"protocol_id": model_diagnostics.get("protocol_id", "readthrough_v2")},
        )
        files_to_zip.append(html_path)

    svg_paths = _render_standalone_svg_figures(summary_tables, out_p)
    files_to_zip.extend(svg_paths)
    fig_paths = _render_publication_figures(summary_tables, model_diagnostics, falsification_report, out_p)
    files_to_zip.extend(fig_paths)

    zip_path = out_p / bundle_zip_name
    seen_names = set()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in files_to_zip:
            if fp.name not in seen_names:
                seen_names.add(fp.name)
                zf.write(fp, arcname=fp.name)
    return zip_path


# ------------------------------------------------------------------------------------------------------------
# Interactive page
# ------------------------------------------------------------------------------------------------------------


def _prepare_inspector_events(scored_rows, max_events=400):
    actionable = [
        r
        for r in scored_rows
        if (not r.get("is_warmup_quarter", False)) and int(r.get("num_announced_tnic_peers", 0)) >= 1
    ]
    if not actionable:
        actionable = list(scored_rows)

    events = []
    for idx, r in enumerate(actionable[:max_events]):
        y_act = float(r.get("y_target_pp", 0.0))
        b_t = float(r.get("b_target_pp", r.get("y_lag1_pp", r.get("pred_p_pp", r.get("pred_m1_pp", 0.0)))))
        p_p = float(r.get("pred_p_pp", b_t))
        p_o = float(r.get("pred_o_pp", r.get("pred_m1_pp", p_p)))
        p_n = float(r.get("pred_n_pp", r.get("pred_m3_pp", p_o)))
        p_ngbt = float(r.get("pred_n_gbt_pp", p_n))

        has_language = ("pred_g_pp" in r and "pred_a_pp" in r) or ("pred_m5_pp" in r and "pred_m4_pp" in r)
        if has_language:
            p_a = float(r.get("pred_a_pp", r.get("pred_m4_pp", p_n)))
            p_adict = float(r.get("pred_a_dict_pp", p_a))
            p_gcap = float(r.get("pred_g_capacity_pp", p_a))
            p_gdict = float(r.get("pred_g_dict_pp", r.get("pred_m5_dict_pp", p_a)))
            p_g = float(r.get("pred_g_pp", r.get("pred_m5_pp", p_a)))
            gain_g_vs_a = abs(y_act - p_a) - abs(y_act - p_g)
            gain_g_vs_n = abs(y_act - p_n) - abs(y_act - p_g)
        else:
            p_a = p_adict = p_gcap = p_gdict = p_g = None
            gain_g_vs_a = 0.0
            gain_g_vs_n = abs(y_act - p_o) - abs(y_act - p_n)

        peers = r.get("announced_peers") or []
        p0 = peers[0] if peers else {}
        src_tkr = str(r.get("primary_source_ticker") or p0.get("peer_ticker") or r.get("primary_source_cik", "PEER"))
        src_cik = str(r.get("primary_source_cik") or p0.get("peer_cik") or "")
        src_yoy = float(r.get("primary_source_yoy_pp", p0.get("peer_as_announced_yoy_pp", 0.0)))
        src_b = float(r.get("primary_source_b_pp", p0.get("peer_m1_expectation_pp", 0.0)))
        src_s = float(r.get("primary_source_surprise_pp", src_yoy - src_b))
        src_cos = float(r.get("primary_source_cosine", p0.get("w_tnic", 0.0)))
        shared_terms = str(r.get("primary_source_shared_terms") or p0.get("shared_top_terms") or "")

        d_sc = float(r.get("source_D_score", 0.0))
        c_sc = float(r.get("source_C_score", 0.0))
        f_sc = float(r.get("source_F_score", 0.0))
        if d_sc == 0.0 and c_sc == 0.0 and f_sc == 0.0 and p0.get("deacs_scores"):
            ds = list(p0["deacs_scores"])
            d_sc = abs(float(ds[0])) if len(ds) > 0 else 0.0
            c_sc = abs(float(ds[2])) if len(ds) > 2 else 0.0
            f_sc = abs(float(ds[5])) if len(ds) > 5 else 0.0

        sic_val = int(r.get("sic", 0) or 0)
        sic2_val = int(r.get("sic2", sic_val // 100 if sic_val else 0))

        events.append(
            {
                "id": str(r.get("row_id") or f"ev_{idx}"),
                "quarter": str(r.get("calendar_quarter", "")),
                "split": str(r.get("split_name", "")),
                "sector": str(r.get("sector", f"sic_{sic2_val}")),
                "sic": sic_val,
                "sic2": sic2_val,
                "target_ticker": str(r.get("ticker", r.get("cik", "TGT"))),
                "target_cik": str(r.get("cik", "")),
                "period_end": str(r.get("period_end", ""))[:10],
                "source_avail_et": str(
                    r.get("primary_source_available_et") or p0.get("peer_available_et") or ""
                ),
                "forecast_tau_et": str(r.get("forecast_tau_et", "")),
                "target_reveal_et": str(r.get("target_earliest_reveal_et", "")),
                "source_ticker": src_tkr,
                "source_cik": src_cik,
                "source_accn": str(r.get("primary_source_8k_accession") or p0.get("peer_8k_accession") or ""),
                "source_cosine": round(src_cos, 4),
                "shared_terms": shared_terms,
                "source_yoy_pp": round(src_yoy, 2),
                "source_b_pp": round(src_b, 2),
                "source_s_pp": round(src_s, 2),
                "sign_divergent": bool((src_yoy > 0 and src_s < 0) or (src_yoy < 0 and src_s > 0)),
                "basis_differs": bool(int(r.get("primary_source_basis_differs", 0)) > 0),
                "mixed_segment_scope": bool(int(r.get("source_has_mixed_segment_scope", 0)) > 0),
                "is_recast": bool(int(r.get("is_recast_denominator", 0)) or int(r.get("primary_source_is_recast", 0))),
                "other_sic2_count": int(r.get("other_early_sic2_count", 0)),
                "D_score": round(d_sc, 3),
                "C_score": round(c_sc, 3),
                "F_score": round(f_sc, 3),
                "has_offsetting": bool(int(r.get("source_has_offsetting_driver", 0)) > 0),
                "lm_tone": round(float(r.get("source_lm_net_tone", 0.0)), 3),
                "D_span": str(r.get("source_D_span_text", "")),
                "C_span": str(r.get("source_C_span_text", "")),
                "F_span": str(r.get("source_F_span_text", "")),
                "offsetting_span": str(r.get("source_offsetting_span_text", "")),
                "has_language": has_language,
                "actual_pp": round(y_act, 2),
                "b_target_pp": round(b_t, 2),
                "pred_P": round(p_p, 2),
                "pred_O": round(p_o, 2),
                "pred_N": round(p_n, 2),
                "pred_N_GBT": round(p_ngbt, 2),
                "pred_A_dict": round(p_adict, 2) if p_adict is not None else None,
                "pred_A": round(p_a, 2) if p_a is not None else None,
                "pred_G_capacity": round(p_gcap, 2) if p_gcap is not None else None,
                "pred_G_dict": round(p_gdict, 2) if p_gdict is not None else None,
                "pred_G": round(p_g, 2) if p_g is not None else None,
                "gain_G_vs_A": round(gain_g_vs_a, 3),
                "gain_G_vs_N": round(gain_g_vs_n, 3),
            }
        )

    events.sort(key=lambda e: (e["quarter"], -abs(e["gain_G_vs_A"])), reverse=True)
    return events


def _safe_script_json(payload):
    """Serialize JSON safely for inline `<script>` embedding (escapes `</`, U+2028, and U+2029)."""
    return (
        json.dumps(payload)
        .replace("</", "<\\/")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def export_interactive_forecast_inspector(
    scored_rows,
    out_html_path,
    *,
    title="Learning to Read Across Firms — Interactive Point-in-Time Forecast Inspector",
    summary_metadata=None,
    max_events=400,
):
    """Render standalone single-file HTML inspector with zero external network dependencies."""
    events = _prepare_inspector_events(scored_rows, max_events=max_events)
    meta = summary_metadata or {}
    safe_title = html.escape(title)
    events_json = _safe_script_json(events)
    meta_json = _safe_script_json(meta)

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{safe_title}</title>
<style>
  :root {{
    --bg: #f8fafc;
    --panel: #ffffff;
    --ink: #0f172a;
    --muted: #475569;
    --border: #e2e8f0;
    --teal: #0f766e;
    --teal-soft: #ccfbf1;
    --amber: #b45309;
    --amber-soft: #fef3c7;
    --crimson: #be123c;
    --crimson-soft: #ffe4e6;
    --blue: #0369a1;
    --blue-soft: #e0f2fe;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    background: var(--bg);
    color: var(--ink);
  }}
  header {{
    background: #0f172a;
    color: #f8fafc;
    padding: 16px 24px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
  }}
  header h1 {{ margin: 0; font-size: 18px; font-weight: 650; }}
  header .sub {{ font-size: 12.5px; color: #cbd5e1; margin-top: 3px; }}
  .kpi-strip {{ display: flex; gap: 14px; flex-wrap: wrap; }}
  .kpi-pill {{
    background: #1e293b;
    border: 1px solid #334155;
    padding: 6px 12px;
    border-radius: 8px;
    font-size: 12px;
  }}
  .kpi-pill strong {{ color: #5eead4; font-size: 13.5px; }}
  .layout {{
    display: grid;
    grid-template-columns: 350px 1fr;
    min-height: calc(100vh - 68px);
  }}
  @media (max-width: 960px) {{
    .layout {{ grid-template-columns: 1fr; }}
  }}
  .sidebar {{
    background: var(--panel);
    border-right: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    max-height: calc(100vh - 68px);
  }}
  .filters {{
    padding: 12px;
    border-bottom: 1px solid var(--border);
    display: grid;
    gap: 8px;
  }}
  .filters input, .filters select {{
    width: 100%;
    padding: 7px 9px;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    font-size: 12.5px;
  }}
  .filter-row {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }}
  .event-list {{ overflow-y: auto; flex: 1; }}
  .event-item {{
    padding: 11px 14px;
    border-bottom: 1px solid var(--border);
    cursor: pointer;
    transition: background 0.12s;
  }}
  .event-item:hover {{ background: #f1f5f9; }}
  .event-item.active {{ background: #f0fdfa; border-left: 4px solid var(--teal); }}
  .ev-top {{ display: flex; justify-content: space-between; font-weight: 600; font-size: 13px; }}
  .ev-sub {{ font-size: 11.5px; color: var(--muted); margin-top: 4px; display: flex; gap: 6px; flex-wrap: wrap; }}
  .badge {{
    display: inline-block;
    padding: 2px 7px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
  }}
  .b-d {{ background: var(--teal-soft); color: var(--teal); }}
  .b-c {{ background: var(--crimson-soft); color: var(--crimson); }}
  .b-f {{ background: #e2e8f0; color: #334155; }}
  .b-warn {{ background: var(--amber-soft); color: var(--amber); }}
  .b-pos {{ color: var(--teal); font-weight: 700; }}
  .b-neg {{ color: var(--crimson); font-weight: 700; }}
  .main {{ padding: 20px 24px; overflow-y: auto; display: grid; gap: 18px; align-content: start; }}
  .card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 18px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
  }}
  .card h2 {{ margin: 0 0 12px 0; font-size: 14.5px; color: #0f172a; }}
  .clock-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
  }}
  @media (max-width: 780px) {{ .clock-grid {{ grid-template-columns: 1fr 1fr; }} }}
  .clock-step {{
    background: #f8fafc;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
  }}
  .clock-step .lbl {{ font-size: 11px; text-transform: uppercase; color: var(--muted); font-weight: 600; }}
  .clock-step .val {{ font-size: 13px; font-weight: 650; margin-top: 4px; font-family: ui-monospace, monospace; }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  @media (max-width: 900px) {{ .two-col {{ grid-template-columns: 1fr; }} }}
  .kv-table {{ width: 100%; border-collapse: collapse; font-size: 12.8px; }}
  .kv-table td {{ padding: 6px 4px; border-bottom: 1px solid #f1f5f9; }}
  .kv-table td:last-child {{ text-align: right; font-weight: 600; font-family: ui-monospace, monospace; }}
  .quote-box {{
    padding: 10px 12px;
    border-radius: 8px;
    font-size: 12.8px;
    line-height: 1.48;
    margin-bottom: 9px;
    border-left: 4px solid #94a3b8;
    background: #f8fafc;
  }}
  .quote-d {{ border-left-color: var(--teal); background: #f0fdfa; }}
  .quote-c {{ border-left-color: var(--crimson); background: #fff1f2; }}
  .quote-f {{ border-left-color: #475569; background: #f8fafc; }}
  .quote-off {{ border-left-color: var(--amber); background: #fffbeb; }}
  .wf-row {{
    display: grid;
    grid-template-columns: 155px 1fr 86px 86px;
    align-items: center;
    gap: 10px;
    padding: 6px 0;
    border-bottom: 1px solid #f1f5f9;
    font-size: 12.5px;
  }}
  .wf-track {{
    position: relative;
    height: 18px;
    background: #f1f5f9;
    border-radius: 4px;
    overflow: hidden;
  }}
  .wf-bar {{
    position: absolute;
    top: 2px;
    bottom: 2px;
    border-radius: 3px;
  }}
  .wf-zero {{
    position: absolute;
    top: 0;
    bottom: 0;
    width: 1.5px;
    background: #475569;
  }}
</style>
</head>
<body>
<header>
  <div>
    <h1>{safe_title}</h1>
    <div class="sub">Reconstructs each earnings season strictly at forecast cutoff &tau; (zero future information)</div>
  </div>
  <div class="kpi-strip" id="kpiStrip"></div>
</header>
<div class="layout">
  <aside class="sidebar">
    <div class="filters">
      <input type="text" id="searchBox" placeholder="Filter by target/source ticker or quarter..." />
      <div class="filter-row">
        <select id="regimeFilter">
          <option value="all">All Regimes</option>
          <option value="D">Shared Demand (D &gt; 0)</option>
          <option value="C">Competition (C &gt; 0)</option>
          <option value="F">Firm-Specific (F &gt; 0)</option>
          <option value="offset">Offsetting Drivers</option>
          <option value="divergent">Growth vs Surprise Sign Split</option>
        </select>
        <select id="sicFilter">
          <option value="all">All Industries</option>
        </select>
      </div>
    </div>
    <div class="event-list" id="eventList"></div>
  </aside>
  <main class="main" id="detailPane"></main>
</div>

<script>
const EVENTS = {events_json};
const META = {meta_json};

function esc(s) {{
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}}

function fmtPP(v) {{
  const n = Number(v || 0);
  return (n >= 0 ? "+" : "") + n.toFixed(2) + " pp";
}}

function computeQuarterEqualGain(evList) {{
  if (!evList.length) return 0;
  const byQ = new Map();
  evList.forEach(e => {{
    const q = e.quarter || "ALL";
    if (!byQ.has(q)) byQ.set(q, []);
    byQ.get(q).push(Number(e.gain_G_vs_A || 0));
  }});
  let qSum = 0;
  byQ.forEach(arr => {{
    qSum += arr.reduce((a, b) => a + b, 0) / arr.length;
  }});
  return qSum / byQ.size;
}}

function initFilters() {{
  const sicSet = Array.from(new Set(EVENTS.map(e => e.sector || ("SIC " + e.sic2)))).sort();
  const sel = document.getElementById("sicFilter");
  sicSet.forEach(s => {{
    const opt = document.createElement("option");
    opt.value = s;
    opt.textContent = s;
    sel.appendChild(opt);
  }});

  const strip = document.getElementById("kpiStrip");
  const nEv = EVENTS.length;
  const hasLangAny = EVENTS.some(e => e.has_language);
  const qEqGain = computeQuarterEqualGain(EVENTS);
  const pooledGain = nEv ? (EVENTS.reduce((a, e) => a + e.gain_G_vs_A, 0) / nEv) : 0;
  strip.innerHTML = `
    <div class="kpi-pill">Events: <strong>${{nEv}}</strong></div>
    ${{hasLangAny
      ? `<div class="kpi-pill">Q-Equal &Delta;(G vs A): <strong>${{fmtPP(qEqGain)}}</strong></div>
         <div class="kpi-pill">Pooled &Delta;(G vs A): <strong>${{fmtPP(pooledGain)}}</strong></div>`
      : `<div class="kpi-pill">Mode: <strong>Numerical &amp; Extraction Only (Gate 3)</strong></div>`}}
    ${{META.protocol_id ? `<div class="kpi-pill">Protocol: <strong>${{esc(META.protocol_id)}}</strong></div>` : ""}}
  `;
}}

let filteredEvents = EVENTS.slice();
let activeId = EVENTS.length ? EVENTS[0].id : null;

function applyFilters() {{
  const q = document.getElementById("searchBox").value.trim().toLowerCase();
  const reg = document.getElementById("regimeFilter").value;
  const sic = document.getElementById("sicFilter").value;

  filteredEvents = EVENTS.filter(e => {{
    if (q && !(
      e.target_ticker.toLowerCase().includes(q) ||
      e.source_ticker.toLowerCase().includes(q) ||
      e.quarter.toLowerCase().includes(q) ||
      e.target_cik.includes(q)
    )) return false;
    if (sic !== "all" && (e.sector || ("SIC " + e.sic2)) !== sic) return false;
    if (reg === "D" && !(e.D_score > 0)) return false;
    if (reg === "C" && !(e.C_score > 0)) return false;
    if (reg === "F" && !(e.F_score > 0)) return false;
    if (reg === "offset" && !e.has_offsetting) return false;
    if (reg === "divergent" && !e.sign_divergent) return false;
    return true;
  }});

  if (!filteredEvents.some(e => e.id === activeId)) {{
    activeId = filteredEvents.length ? filteredEvents[0].id : null;
  }}
  renderList();
  renderDetail();
}}

function renderList() {{
  const container = document.getElementById("eventList");
  if (!filteredEvents.length) {{
    container.innerHTML = '<div style="padding:18px;color:#64748b;font-size:13px;">No matching company-quarter events.</div>';
    return;
  }}
  container.innerHTML = filteredEvents.map((e, idx) => {{
    const metricVal = e.has_language ? e.gain_G_vs_A : e.gain_G_vs_N;
    const gainCls = metricVal >= 0 ? "b-pos" : "b-neg";
    return `
      <div class="event-item ${{e.id === activeId ? 'active' : ''}}" data-event-idx="${{idx}}" data-event-id="${{esc(e.id)}}">
        <div class="ev-top">
          <span>${{esc(e.source_ticker)}} &rarr; ${{esc(e.target_ticker)}} (${{esc(e.quarter)}})</span>
          <span class="${{gainCls}}">${{metricVal >= 0 ? '+' : ''}}${{metricVal.toFixed(2)}} pp</span>
        </div>
        <div class="ev-sub">
          <span>s = ${{fmtPP(e.source_s_pp)}}</span>
          ${{e.D_score > 0 ? `<span class="badge b-d">D ${{e.D_score.toFixed(2)}}</span>` : ''}}
          ${{e.C_score > 0 ? `<span class="badge b-c">C ${{e.C_score.toFixed(2)}}</span>` : ''}}
          ${{e.F_score > 0 ? `<span class="badge b-f">F ${{e.F_score.toFixed(2)}}</span>` : ''}}
          ${{e.has_offsetting ? `<span class="badge b-warn">Offsetting</span>` : ''}}
          ${{e.basis_differs ? `<span class="badge b-warn">Adj Basis</span>` : ''}}
        </div>
      </div>`;
  }}).join("");
}}

function selectEvent(id) {{
  activeId = id;
  renderList();
  renderDetail();
}}

function renderDetail() {{
  const pane = document.getElementById("detailPane");
  const ev = filteredEvents.find(e => e.id === activeId);
  if (!ev) {{
    pane.innerHTML = '<div class="card">Select a historical company-quarter event from the left panel.</div>';
    return;
  }}

  const models = [
    ["Actual Disclosed Growth (g)", ev.actual_pp, "#0f172a", true],
    ["P — Persistence (b = g_{{q-1}})", ev.pred_P, "#94a3b8", false],
    ["O — Own Firm + USD Guidance", ev.pred_O, "#64748b", false],
    ["N — Numerical Peers (Linear)", ev.pred_N, "#475569", false],
    ["N_GBT — Depth-3 Huber Trees", ev.pred_N_GBT, "#334155", false]
  ];
  if (ev.has_language) {{
    if (ev.pred_A_dict !== null && ev.pred_A_dict !== undefined) {{
      models.push(["A_dict — Phrase-Rule Additive", ev.pred_A_dict, "#38bdf8", false]);
    }}
    models.push(["A — Additive Language + Tone", ev.pred_A, "#0284c7", false]);
    if (ev.pred_G_capacity !== null && ev.pred_G_capacity !== undefined) {{
      models.push(["G_capacity — Matched-DOF Control", ev.pred_G_capacity, "#6366f1", false]);
    }}
    models.push(["G_dict — Phrase-Rule Conditional", ev.pred_G_dict, "#0d9488", false]);
    models.push(["G — Conditional Language (s*D, s*C)", ev.pred_G, "#0f766e", false]);
  }}
  const maxAbs = Math.max(10, ...models.map(m => Math.abs(m[1]))) * 1.15;

  const wfHtml = models.map(([label, val, color, isActual]) => {{
    const zeroPct = 50;
    const widthPct = Math.min(49, (Math.abs(val) / maxAbs) * 50);
    const leftPct = val >= 0 ? zeroPct : (zeroPct - widthPct);
    const err = Math.abs(ev.actual_pp - val);
    return `
      <div class="wf-row" style="${{isActual ? 'font-weight:700;background:#f8fafc;' : ''}}">
        <div>${{esc(label)}}</div>
        <div class="wf-track">
          <div class="wf-zero" style="left:50%"></div>
          <div class="wf-bar" style="left:${{leftPct}}%;width:${{widthPct}}%;background:${{color}};"></div>
        </div>
        <div style="text-align:right;font-family:ui-monospace,monospace;">${{fmtPP(val)}}</div>
        <div style="text-align:right;font-family:ui-monospace,monospace;color:#475569;">
          ${{isActual ? 'Target' : ('|e|=' + err.toFixed(2))}}
        </div>
      </div>`;
  }}).join("");

  let quotesHtml = "";
  if (ev.D_span) quotesHtml += `<div class="quote-box quote-d"><strong>Shared Demand Evidence (D = ${{ev.D_score}}):</strong><br/>"${{esc(ev.D_span)}}"</div>`;
  if (ev.C_span) quotesHtml += `<div class="quote-box quote-c"><strong>Competitive Attribution Evidence (C = ${{ev.C_score}}):</strong><br/>"${{esc(ev.C_span)}}"</div>`;
  if (ev.F_span) quotesHtml += `<div class="quote-box quote-f"><strong>Firm-Specific Evidence (F = ${{ev.F_score}}):</strong><br/>"${{esc(ev.F_span)}}"</div>`;
  if (ev.offsetting_span) quotesHtml += `<div class="quote-box quote-off"><strong>Offsetting Secondary Clause Detected:</strong><br/>"${{esc(ev.offsetting_span)}}"</div>`;
  if (!quotesHtml) quotesHtml = `<div class="quote-box">No explicit current-quarter top-line driver window passed scope thresholds (scored as unattributed/neutral numerical surprise).</div>`;

  pane.innerHTML = `
    <div class="card">
      <h2>1. Point-in-Time Event Clock &amp; Timing Guarantee — ${{esc(ev.source_ticker)}} &rarr; ${{esc(ev.target_ticker)}} (${{esc(ev.quarter)}}, Split: ${{esc(ev.split)}})</h2>
      <div class="clock-grid">
        <div class="clock-step">
          <div class="lbl">1. Quarter Close (10-K Frozen)</div>
          <div class="val">${{esc(ev.period_end)}}</div>
        </div>
        <div class="clock-step">
          <div class="lbl">2. Source 8-K Disseminated</div>
          <div class="val">${{esc(ev.source_avail_et ? ev.source_avail_et.slice(0, 19) : 'Pre-Cutoff')}}</div>
        </div>
        <div class="clock-step">
          <div class="lbl">3. Forecast Cutoff (&tau;)</div>
          <div class="val">${{esc(ev.forecast_tau_et.slice(0, 19))}}</div>
        </div>
        <div class="clock-step">
          <div class="lbl">4. Target Earliest Reveal</div>
          <div class="val">${{esc(ev.target_reveal_et.slice(0, 19))}}</div>
        </div>
      </div>
    </div>

    <div class="two-col">
      <div class="card">
        <h2>2. Peer Relationship &amp; Three-Quantity Accounting Separation</h2>
        <table class="kv-table">
          <tr><td>Target Company</td><td>${{esc(ev.target_ticker)}} (CIK ${{esc(ev.target_cik)}}, SIC ${{ev.sic}})</td></tr>
          <tr><td>Primary Early Reporter (j*)</td><td>${{esc(ev.source_ticker)}} (CIK ${{esc(ev.source_cik)}})</td></tr>
          <tr><td>Frozen 10-K Item 1 Cosine (w_ij*)</td><td>${{ev.source_cosine.toFixed(4)}}</td></tr>
          <tr><td>Shared Item 1 Product Terms</td><td>${{esc(ev.shared_terms || 'Same SIC2 peer network')}}</td></tr>
          <tr><td>1. Source Reported YoY Growth (g_j*)</td><td>${{fmtPP(ev.source_yoy_pp)}}</td></tr>
          <tr><td>2. Source Pre-Season Baseline (b_j*)</td><td>${{fmtPP(ev.source_b_pp)}}</td></tr>
          <tr><td>3. Source Growth Surprise (s_j* = g_j* - b_j*)</td><td>${{fmtPP(ev.source_s_pp)}} ${{ev.sign_divergent ? '<span class="badge b-warn">Sign Divergent</span>' : ''}}</td></tr>
          <tr><td>Other Early SIC2 Reporters by &tau;</td><td>${{ev.other_sic2_count}}</td></tr>
          <tr><td>Commentary vs. GAAP Basis</td><td>${{ev.basis_differs ? '<span class="badge b-warn">Adjusted/Organic Commentary</span>' : 'GAAP Aligned'}}</td></tr>
          <tr><td>Denominator Recast Flag</td><td>${{ev.is_recast ? '<span class="badge b-warn">Recast Flagged</span>' : 'Clean First-Filed'}}</td></tr>
        </table>
      </div>

      <div class="card">
        <h2>3. Scoped Sentence-Window Attribution (${{esc(ev.source_accn || 'EX-99.1')}})</h2>
        <div style="margin-bottom:10px;display:flex;gap:8px;flex-wrap:wrap;">
          <span class="badge b-d">D (Shared Demand): ${{ev.D_score.toFixed(2)}}</span>
          <span class="badge b-c">C (Competition): ${{ev.C_score.toFixed(2)}}</span>
          <span class="badge b-f">F (Firm-Specific): ${{ev.F_score.toFixed(2)}}</span>
          <span class="badge b-f">LM Net Tone: ${{ev.lm_tone.toFixed(2)}}</span>
          ${{ev.mixed_segment_scope ? '<span class="badge b-warn">Multi-Segment Scope</span>' : ''}}
        </div>
        ${{quotesHtml}}
      </div>
    </div>

    <div class="card">
      <h2>4. Cumulative Forecast Revision Ladder (Target Baseline b_i = ${{fmtPP(ev.b_target_pp)}} | ${{ev.has_language ? ('Conditional Gain &Delta;(G vs A) = ' + fmtPP(ev.gain_G_vs_A)) : ('Numerical Peer Gain &Delta;(N vs O) = ' + fmtPP(ev.gain_G_vs_N))}})</h2>
      ${{wfHtml}}
    </div>
  `;
}}

document.getElementById("eventList").addEventListener("click", (evt) => {{
  const item = evt.target.closest(".event-item");
  if (!item) return;
  const idx = Number(item.getAttribute("data-event-idx"));
  if (!Number.isNaN(idx) && filteredEvents[idx]) {{
    selectEvent(filteredEvents[idx].id);
  }}
}});
document.getElementById("searchBox").addEventListener("input", applyFilters);
document.getElementById("regimeFilter").addEventListener("change", applyFilters);
document.getElementById("sicFilter").addEventListener("change", applyFilters);

initFilters();
applyFilters();
</script>
</body>
</html>
"""
    out_p = Path(out_html_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(html_doc, encoding="utf-8")
    return out_p
