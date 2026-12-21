"""Compact Colab-to-Mac Results Packager (`< 15 MB` `results_bundle.zip`).

Packages all evaluation tables, quarterly paired errors, learned coefficients, placebo
null distributions, win/failure casebooks, and publication figures into a single lightweight
archive on Google Drive so Dheeraj can bring it straight back to `/Users/dhillo/Garage/financieros/results/`
on his MacBook without moving hundreds of megabytes of raw filings.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any
import zipfile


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

    # Write compact row-level predictions CSV (excluding nested peer lists to keep file < 4 MB)
    csv_path = out_p / "panel_predictions.csv"
    scalar_cols = [
        "calendar_quarter",
        "split_name",
        "sector",
        "cik",
        "ticker",
        "period_end",
        "forecast_tau_et",
        "target_earliest_reveal_et",
        "num_announced_tnic_peers",
        "sigma_i_pp",
        "y_target_pp",
        "pred_m0_pp",
        "pred_m1_pp",
        "pred_m2_pp",
        "pred_m3_pp",
        "pred_m4_pp",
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

    # Render publication-style diagnostic plots if matplotlib is installed (Colab)
    try:
        import matplotlib.pyplot as plt  # type: ignore[import-not-found]

        # Figure 1: Model Ladder MAE on Prospective Post-Cutoff Holdout (or Historical Test)
        target_tbl = (
            summary_tables.get("prospective_post_cutoff_all_actionable")
            or summary_tables.get("historical_test_all_actionable")
            or {}
        )
        m_dict = target_tbl.get("models", {})
        if m_dict:
            labels = [k.upper() for k in m_dict.keys()]
            maes = [float(m_dict[k]["quarter_equal_mae_pp"]) for k in m_dict.keys()]
            fig, ax = plt.subplots(figsize=(7.5, 4.2))
            ax.bar(labels, maes, color=["#64748b", "#475569", "#334155", "#1e293b", "#0284c7", "#0f766e", "#047857"][: len(labels)])
            ax.set_ylabel("Equal-Quarter-Weighted MAE (percentage points)")
            ax.set_title("Out-of-Sample Revenue Growth Forecast Error Across Model Hierarchy")
            ax.grid(axis="y", alpha=0.3)
            fig.tight_layout()
            fig1_p = out_p / "fig1_model_ladder_mae.png"
            fig.savefig(fig1_p, dpi=180)
            plt.close(fig)
            files_to_zip.append(fig1_p)
    except ImportError:
        pass

    zip_path = out_p / bundle_zip_name
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in files_to_zip:
            zf.write(fp, arcname=fp.name)
    return zip_path
