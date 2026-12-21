"""Compact Colab-to-Mac Results Packager (`< 15 MB` `results_bundle.zip`).

Packages all evaluation tables, validation hyperparameter logs, learned coefficient trajectories,
6 stress/placebo/look-ahead falsification reports, win/failure casebooks, an executive Markdown
summary (`RESULTS_SUMMARY.md`), and all 4 publication figures into a single lightweight archive
on Google Drive ready to bring back to `/Users/dhillo/Garage/financieros/results/`.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any
import zipfile


def _pick_primary_summary_table(summary_tables: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Resolve the primary holdout evaluation table cleanly across naming variants."""
    preferred_keys = (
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
) -> str:
    lines: list[str] = ["# Cross-Company Earnings Intelligence — Empirical Results Summary", ""]
    hp = model_diagnostics.get("hyperparams_used")
    if hp:
        lines.append(f"- **Primary M5 Specification:** `{model_diagnostics.get('primary_m5_variant', 'm5')}`")
        lines.append(f"- **Validation-Locked Hyperparameters:** `{json.dumps(hp)}`")
        lines.append("")

    for tname, tbl in summary_tables.items():
        if not isinstance(tbl, dict) or not tbl.get("models"):
            continue
        bmk = tbl.get("benchmark", "m3")
        gain_key = f"paired_mae_gain_vs_{bmk}_quarter_mean_pp"
        lines.append(f"## `{tname}` (`N = {tbl.get('n_obs', 0)}`, `Quarters = {tbl.get('n_quarters', 0)}`)")
        lines.append("")
        lines.append(f"| Model | Q-Equal MAE (pp) | Gain vs `{bmk.upper()}` (pp) | 2-Way Cluster t | Rank IC | Rev Hit Rate |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for mk, md in tbl["models"].items():
            lines.append(
                f"| `{mk.upper()}` | {md.get('quarter_equal_mae_pp')} | "
                f"{md.get(gain_key, 0.0):+.4f} | {md.get('two_way_cluster_t_stat', 0.0):.2f} | "
                f"{md.get('mean_quarterly_rank_ic', 0.0):.4f} | "
                f"{md.get('directional_revision_hit_rate', 0.5):.4f} |"
            )
        lines.append("")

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
    """Render all 4 publication figures when `matplotlib` is installed (Colab)."""
    try:
        import matplotlib  # type: ignore[import-not-found]

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore[import-not-found]
    except ImportError:
        return []

    rendered: list[Path] = []

    # --- Figure 1: Model Hierarchy MAE + Paired Gain Forest Plot with 95% Block-Bootstrap CIs ---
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
                "#64748b" if k in {"m0", "m1", "m2", "m3"} else ("#0284c7" if k in {"m4", "m5_dict"} else "#0f766e")
                for k in keys
            ]
            ax1.bar(labels, maes, color=palette, edgecolor="#0f172a", linewidth=0.6)
            ax1.set_ylabel("Equal-Quarter-Weighted MAE (pp)")
            ax1.set_title(f"Model Ladder MAE ({tbl_name[:34]})")
            ax1.tick_params(axis="x", rotation=30)
            ax1.grid(axis="y", alpha=0.3)

            forest_keys = [k for k in keys if k not in {"m0"} and gain_col in m_dict[k]]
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
            ax2.set_title("Paired Forecast Gain & 95% Quarter-Block Bootstrap CI")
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
            ordered_items.sort(key=lambda x: x[0])  # -21, -14, -10, -7, -3, -1

            if ordered_items:
                xs = [x[0] for x in ordered_items]
                fig, ax1 = plt.subplots(figsize=(8.0, 4.5))
                for m_col, lbl, clr, ls in (
                    ("m1_mae_pp", "M1 (Pre-Season Own/Guidance)", "#64748b", ":"),
                    ("m3_mae_pp", "M3 (10-K Peer Numbers Only)", "#1e293b", "--"),
                    ("m5_mae_pp", "M5 (De-Biased Economic Gate)", "#0f766e", "-"),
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
                ax2.fill_between(xs, 0, cov, color="#94a3b8", alpha=0.16, label="Targets with >=1 Announced Peer (%)")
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

    # --- Figure 3: Learned Economic Channel Transfer Weights & Fold Stability ---
    coefs_core = model_diagnostics.get("last_fold_m5_core_coefs") or model_diagnostics.get("last_fold_m5_coefs") or {}
    coef_items = [(k, float(v)) for k, v in coefs_core.items() if k != "intercept"]
    if coef_items:
        try:
            names = [k.replace("core_", "").replace("_", " ") for k, _ in coef_items]
            vals = [v for _, v in coef_items]
            colors = ["#0f766e" if v >= 0 else "#be123c" for v in vals]

            # Compute min-max range across fold_coef_history if available
            hist = model_diagnostics.get("fold_coef_history") or []
            xerr: list[list[float]] | None = None
            if len(hist) >= 3:
                lo_e, hi_e = [], []
                for k, v in coef_items:
                    h_vals = [
                        float(h.get("m5_core_coefs", {}).get(k, v))
                        for h in hist[-12:]
                        if k in h.get("m5_core_coefs", {})
                    ]
                    if h_vals:
                        lo_e.append(max(0.0, v - min(h_vals)))
                        hi_e.append(max(0.0, max(h_vals) - v))
                    else:
                        lo_e.append(0.0)
                        hi_e.append(0.0)
                xerr = [lo_e, hi_e]

            fig, ax = plt.subplots(figsize=(8.2, 4.4))
            y_idx = list(range(len(names)))
            ax.axvline(0.0, color="#334155", linewidth=1.0)
            ax.barh(y_idx, vals, xerr=xerr, color=colors, edgecolor="#0f172a", height=0.58, capsize=3)
            ax.set_yticks(y_idx)
            ax.set_yticklabels(names)
            ax.invert_yaxis()
            ax.set_xlabel("Learned Transfer Slope (+ Contagion Amplification | - Rivalry / Inorganic Dampening)")
            ax.set_title("Learned Economic Attribution Gate Elasticities (Out-of-Sample Expanding Window)")
            ax.grid(axis="x", alpha=0.3)

            fig.tight_layout()
            f3_path = out_p / "fig3_learned_economic_channel_weights.png"
            fig.savefig(f3_path, dpi=180)
            plt.close(fig)
            rendered.append(f3_path)
        except Exception:
            plt.close("all")

    # --- Figure 4: 1,000x Within-Industry-Quarter Explanation Shuffle Null Histogram ---
    f1_rep = falsification_report.get("f1_within_quarter_sector_explanation_shuffle")
    if isinstance(f1_rep, dict) and f1_rep.get("null_gains_sample"):
        try:
            sample = [float(x) for x in f1_rep["null_gains_sample"]]
            actual_g = float(f1_rep["actual_m5_vs_m3_gain_pp"])
            p95 = float(f1_rep.get("shuffled_null_95th_pct_pp", 0.0))
            p_val = float(f1_rep.get("fisher_randomization_p_value", 1.0))

            fig, ax = plt.subplots(figsize=(7.6, 4.3))
            ax.hist(sample, bins=min(32, max(10, len(sample) // 10)), color="#cbd5e1", edgecolor="#475569", alpha=0.85, label="Shuffled Explanations Null")
            ax.axvline(p95, color="#d97706", linestyle="--", linewidth=1.4, label=f"95th Pct Null ({p95:+.3f} pp)")
            ax.axvline(actual_g, color="#0f766e", linestyle="-", linewidth=2.4, label=f"Actual M5 Gain ({actual_g:+.3f} pp, p={p_val:.4f})")
            ax.set_xlabel("Paired MAE Reduction vs. M3 (percentage points)")
            ax.set_ylabel("Permutation Count")
            ax.set_title(f"Within-(Quarter, Sector) Explanation Shuffle Falsification ({len(sample)}x)")
            ax.legend(loc="best", fontsize=9)
            ax.grid(axis="y", alpha=0.3)

            fig.tight_layout()
            f4_path = out_p / "fig4_shuffle_placebo_null_histogram.png"
            fig.savefig(f4_path, dpi=180)
            plt.close(fig)
            rendered.append(f4_path)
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

    md_path = out_p / "RESULTS_SUMMARY.md"
    md_path.write_text(
        _build_markdown_summary(summary_tables, model_diagnostics, falsification_report),
        encoding="utf-8",
    )
    files_to_zip.append(md_path)

    # Compact row-level predictions CSV (scalar columns only, < 5 MB)
    csv_path = out_p / "panel_predictions.csv"
    scalar_cols = [
        "row_id",
        "clock_mode",
        "calendar_quarter",
        "tau_month",
        "split_name",
        "sector",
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
        "sigma_i_pp",
        "y_target_pp",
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

    fig_paths = _render_publication_figures(summary_tables, model_diagnostics, falsification_report, out_p)
    files_to_zip.extend(fig_paths)

    zip_path = out_p / bundle_zip_name
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in files_to_zip:
            zf.write(fp, arcname=fp.name)
    return zip_path
