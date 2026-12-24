"""Compact Colab-to-Mac Results Packager (`< 15 MB` `results_bundle.zip`, V1 + V2).

Packages all evaluation tables, validation hyperparameter logs, learned coefficient trajectories,
stress/placebo/challenge reports, win/failure casebooks, optional V2 Cohort Flow Attrition Ledger,
signed Pre-Test QC Gate Decision, H2 Directional Transfer Slopes, standalone zero-server HTML
Interactive Forecast Inspector (`interactive_readthrough_inspector.html`), `RESULTS_SUMMARY.md`,
and all 5 publication figures (including Figure 5: Quarter-by-Quarter Paired Error Differential bar
chart) into a single lightweight archive.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any
import zipfile

from earnings_readthrough.eval.interactive_inspector import export_interactive_forecast_inspector


def _pick_primary_summary_table(summary_tables: dict[str, Any]) -> tuple[str, dict[str, Any]]:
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
    summary_tables: dict[str, Any],
    model_diagnostics: dict[str, Any],
    falsification_report: dict[str, Any],
    h2_report: dict[str, Any] | None = None,
) -> str:
    lines: list[str] = ["# Learning to Read Across Firms — Empirical Results Summary", ""]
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
        lines.append("")

    headline = falsification_report.get("headline_decision_criteria")
    if isinstance(headline, dict) and "headline_h1_supported" in headline:
        lines.append("## Pre-Committed V2 Headline Decision (`H1`: `Model G` vs. `Model A`)")
        lines.append(
            f"- **Overall `H1` Supported:** `{headline.get('headline_h1_supported')}` "
            f"(`Delta(G vs A) = {headline.get('gain_g_vs_a_quarter_mean_pp', 0.0):+.4f} pp`, "
            f"2Q Circular Block 95% CI `{headline.get('circular_2q_boot_95ci_pp')}`)"
        )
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
            f"| Model | Q-Equal MAE (pp) | Gain vs `{bmk.upper()}` (pp) | 2Q Block 95% CI | QTZ EPA t | 3-Way Cluster t | Pos Qs |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for mk, md in tbl["models"].items():
            ci2 = md.get("circular_2q_boot_95ci_pp", md.get("block_boot_95ci_pp", [0.0, 0.0]))
            lines.append(
                f"| `{mk.upper()}` | {md.get('quarter_equal_mae_pp')} | "
                f"{md.get(gain_key, 0.0):+.4f} | [{ci2[0]:+.3f}, {ci2[1]:+.3f}] | "
                f"{md.get('qtz_panel_epa_t_stat', md.get('two_way_cluster_t_stat', 0.0)):.2f} | "
                f"{md.get('three_way_cluster_t_stat', md.get('two_way_cluster_t_stat', 0.0)):.2f} | "
                f"{md.get('positive_quarters_count', 0)}/{tbl.get('n_quarters', 0)} |"
            )
        lines.append("")

    c1 = falsification_report.get("challenge_01_source_explanation_shuffle")
    if isinstance(c1, dict) and "actual_g_vs_a_gain_pp" in c1:
        lines.append("## V2 Predetermined Challenges (`01–03`)")
        lines.append(
            f"- **Challenge 01 (Within-`SIC2 x Quarter` Joint `A & G` Source Shuffle, `{c1.get('n_permutations')}x`):** "
            f"Actual `Delta(G vs A) = {c1.get('actual_g_vs_a_gain_pp'):+.4f} pp` vs. Shuffled 95th Pct "
            f"`{c1.get('shuffled_null_95th_pct_pp'):+.4f} pp` (`p = {c1.get('fisher_randomization_p_value')}`, "
            f"Movable Source Fraction `{c1.get('movable_source_fraction')}`)"
        )

    eff_h2 = h2_report or falsification_report.get("h2_directional_transfer_slopes")
    if isinstance(eff_h2, dict) and eff_h2.get("h2_evaluated"):
        lines.append(
            f"- **H2 Directional Transfer Slopes:** Shared Demand `Slope_D = {eff_h2.get('mean_marginal_slope_shared_demand_D'):+.4f}` "
            f"vs. Competition `Slope_C = {eff_h2.get('mean_marginal_slope_competition_C'):+.4f}` "
            f"(`Gap = {eff_h2.get('h2_slope_gap_D_minus_C'):+.4f}`, Regime: `{eff_h2.get('competitive_transfer_regime')}`)"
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
    lines.append("")
    return "\n".join(lines)


def _render_publication_figures(
    summary_tables: dict[str, Any],
    model_diagnostics: dict[str, Any],
    falsification_report: dict[str, Any],
    out_p: Path,
) -> list[Path]:
    """Render all 5 publication figures when `matplotlib` is installed."""
    try:
        import matplotlib  # type: ignore[import-not-found]

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore[import-not-found]
    except ImportError:
        return []

    rendered: list[Path] = []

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
            ordered_items: list[tuple[int, dict[str, Any]]] = []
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
                ax.axhline(0.0, color="#0f172a", linewidth=1.0)
                ax.axhline(0.10, color="#0284c7", linestyle="--", linewidth=1.1, label="+0.10 pp Practical Hurdle")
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


def export_results_bundle(
    scored_rows: list[dict[str, Any]],
    summary_tables: dict[str, Any],
    model_diagnostics: dict[str, Any],
    falsification_report: dict[str, Any],
    casebook: dict[str, Any],
    out_dir: str | Path,
    bundle_zip_name: str = "results_bundle.zip",
    *,
    cohort_flow_ledger: dict[str, Any] | None = None,
    pre_test_qc_decision: dict[str, Any] | None = None,
    h2_directional_slopes: dict[str, Any] | None = None,
    include_interactive_inspector: bool = True,
) -> Path:
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    files_to_zip: list[Path] = []

    def _write_json(fname: str, payload: Any) -> None:
        fp = out_p / fname
        fp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        files_to_zip.append(fp)

    _write_json("summary_tables.json", summary_tables)
    _write_json("learned_coefficients.json", model_diagnostics)
    _write_json("falsification_stress_tests.json", falsification_report)
    _write_json("wins_and_failures_casebook.json", casebook)

    if cohort_flow_ledger is not None:
        _write_json("cohort_flow_summary.json", cohort_flow_ledger)
    if pre_test_qc_decision is not None:
        _write_json("pre_test_qc_decision.json", pre_test_qc_decision)
    if h2_directional_slopes is not None:
        _write_json("h2_directional_slopes.json", h2_directional_slopes)

    md_path = out_p / "RESULTS_SUMMARY.md"
    md_path.write_text(
        _build_markdown_summary(summary_tables, model_diagnostics, falsification_report, h2_directional_slopes),
        encoding="utf-8",
    )
    files_to_zip.append(md_path)

    # Compact row-level predictions CSV (supports both V2 P->G and V1 M0->M6 columns)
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
        "graph_as_of_date",
        "tnic_hhi",
        "forecast_tau_et",
        "target_earliest_reveal_et",
        "num_announced_tnic_peers",
        "num_strict_aligned_peers",
        "num_staggered_peers",
        "primary_source_cik",
        "primary_source_surprise_pp",
        "source_D_score",
        "source_C_score",
        "source_F_score",
        "sigma_i_pp",
        "y_target_pp",
        "pred_z_pp",
        "pred_p_pp",
        "pred_o_pp",
        "pred_n_pp",
        "pred_n_gbt_pp",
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

    fig_paths = _render_publication_figures(summary_tables, model_diagnostics, falsification_report, out_p)
    files_to_zip.extend(fig_paths)

    zip_path = out_p / bundle_zip_name
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in files_to_zip:
            zf.write(fp, arcname=fp.name)
    return zip_path
