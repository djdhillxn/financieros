"""Command-line entrypoint for staged Google Colab + Google Drive execution.

Running each GPU stage (`run-teacher`, `run-student`, `run-full-eval`) as its own CLI
invocation inside Colab guarantees 100% CUDA VRAM release between vLLM and PyTorch
ChronoBERT training without requiring notebook kernel restarts.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from earnings_readthrough.config import load_protocol
from earnings_readthrough.edgar_client import DEFAULT_USER_AGENT
from earnings_readthrough.eval.bundle_exporter import export_results_bundle
from earnings_readthrough.eval.metrics import evaluate_model_ladder, filter_evaluation_slice
from earnings_readthrough.eval.stress_tests import (
    extract_f5_wins_and_failures_casebook,
    run_f1_explanation_shuffle_placebo,
    run_f2_wrong_sector_peer_placebo,
    run_f3_sector_and_regime_stability,
    run_f4_peer_arrival_progression,
)
from earnings_readthrough.graph.segment_router import cache_item1_paragraph_embeddings_colab
from earnings_readthrough.ingest.async_filings import (
    fetch_8k_releases_async,
    fetch_10k_item1_corpus_async,
)
from earnings_readthrough.ingest.bulk_panel import run_bulk_panel_build
from earnings_readthrough.ingest.panel_assembler import assemble_point_in_time_panel
from earnings_readthrough.models.baselines import run_expanding_window_baselines
from earnings_readthrough.models.transfer import (
    attach_nlp_signals_to_panel,
    run_expanding_window_transfer_models,
)
from earnings_readthrough.nlp.sentiment_lm import score_loughran_mcdonald_sentiment
from earnings_readthrough.nlp.student_chronobert import train_and_infer_rolling_chronobert_colab
from earnings_readthrough.nlp.teacher_vllm import (
    export_blind_human_audit_csv,
    run_teacher_annotation_colab,
)


def _default_config_path() -> Path:
    return Path(__file__).resolve().parents[1] / "configs" / "protocol_v1.toml"


def cmd_ingest_panel(args: argparse.Namespace) -> None:
    cfg = load_protocol(args.config)
    run_bulk_panel_build(
        cfg=cfg,
        scratch_dir=args.scratch_dir or cfg.storage.colab_scratch_dir,
        drive_dir=args.drive_dir or cfg.storage.colab_drive_dir,
        start_year=args.start_year,
        user_agent=args.user_agent,
    )


def cmd_fetch_filings(args: argparse.Namespace) -> None:
    cfg = load_protocol(args.config)
    drive = Path(args.drive_dir or cfg.storage.colab_drive_dir)
    m10k = drive / "panel" / "manifest_10k.parquet"
    m8k = drive / "panel" / "manifest_8k.parquet"

    asyncio.run(
        fetch_10k_item1_corpus_async(
            manifest_10k_parquet=m10k,
            drive_dir=drive,
            rate_per_sec=cfg.storage.sec_rate_limit_req_per_sec,
            checkpoint_every=cfg.storage.checkpoint_every_n_filings,
            user_agent=args.user_agent,
        )
    )
    asyncio.run(
        fetch_8k_releases_async(
            manifest_8k_parquet=m8k,
            drive_dir=drive,
            rate_per_sec=cfg.storage.sec_rate_limit_req_per_sec,
            checkpoint_every=cfg.storage.checkpoint_every_n_filings,
            user_agent=args.user_agent,
        )
    )


def cmd_run_baselines(args: argparse.Namespace) -> None:
    import pandas as pd

    cfg = load_protocol(args.config)
    drive = Path(args.drive_dir or cfg.storage.colab_drive_dir)
    u_rows = pd.read_parquet(drive / "panel" / "universe_quarters.parquet").to_dict("records")
    r_rows = pd.read_parquet(drive / "panel" / "releases_8k_parsed.parquet").to_dict("records")
    i1_rows = pd.read_parquet(drive / "panel" / "item1_10k_corpus.parquet").to_dict("records")

    assembled = assemble_point_in_time_panel(
        universe_rows=u_rows,
        release_rows=r_rows,
        item1_rows=i1_rows,
        cfg=cfg,
        clock_mode="pre_target_3d",
        tau_offset_days=-3,
    )
    scored_b, diag_b = run_expanding_window_baselines(
        assembled,
        huber_delta=cfg.models.huber_delta,
        half_life_days=cfg.models.decay_half_life_days,
        include_lgbm_challenger=True,
    )

    out_panel_json = drive / "panel" / "baseline_panel_m0_m3.json"
    out_panel_json.write_text(json.dumps(scored_b), encoding="utf-8")

    # Export compact Run-1 CPU baseline summary zip (< 2 MB) to bring back to MacBook
    tables = {
        split: evaluate_model_ladder(
            filter_evaluation_slice(scored_b, (split,), require_announced_peer=True),
            model_keys=("m0", "m1", "m2", "m3"),
            benchmark_key="m1",
        )
        for split in ("validation", "historical_test", "prospective_post_cutoff_holdout")
    }
    zip_p = export_results_bundle(
        scored_rows=scored_b,
        summary_tables=tables,
        model_diagnostics=diag_b,
        falsification_report={"note": "Run 1 CPU baseline check complete"},
        casebook={},
        out_dir=drive / "results_run1_baselines",
        bundle_zip_name="run1_baseline_bundle.zip",
    )
    print("[baselines] Saved Run-1 baseline bundle ->", zip_p)
    print(json.dumps(tables, indent=2))


def cmd_run_teacher(args: argparse.Namespace) -> None:
    import pandas as pd

    cfg = load_protocol(args.config)
    drive = Path(args.drive_dir or cfg.storage.colab_drive_dir)
    rel_pq = drive / "panel" / "releases_8k_parsed.parquet"

    # Export 250-row blind human-review CSV once
    blind_csv = drive / "nlp" / "blind_human_audit_250.csv"
    if not blind_csv.exists():
        rel_rows = pd.read_parquet(rel_pq).to_dict("records")
        export_blind_human_audit_csv(rel_rows, blind_csv, sample_size=250)
        print("[teacher] Exported blind human-audit CSV ->", blind_csv)

    run_teacher_annotation_colab(
        releases_parquet=rel_pq,
        drive_dir=drive,
        model_name=args.teacher_model or cfg.models.frozen_teacher_model,
        max_model_len=cfg.models.vllm_max_model_len,
        gpu_memory_utilization=cfg.models.vllm_gpu_memory_utilization,
        neuter_entities=True,
        output_tag="neutered",
    )


def cmd_run_student(args: argparse.Namespace) -> None:
    cfg = load_protocol(args.config)
    drive = Path(args.drive_dir or cfg.storage.colab_drive_dir)
    rel_pq = drive / "panel" / "releases_8k_parsed.parquet"
    tch_pq = drive / "nlp" / "teacher_annotations_neutered.parquet"
    i1_pq = drive / "panel" / "item1_10k_corpus.parquet"

    train_and_infer_rolling_chronobert_colab(
        releases_parquet=rel_pq,
        teacher_parquet=tch_pq,
        drive_dir=drive,
        chronobert_template=cfg.models.chronobert_repo_template,
        eval_start_year=max(2018, args.start_year + 2),
        max_length=min(cfg.models.chronobert_max_length, 3072),
        use_neutered_input=True,
        output_tag="masked",
    )
    cache_item1_paragraph_embeddings_colab(
        item1_parquet=i1_pq,
        out_cache_parquet=drive / "nlp" / "item1_paragraph_embeddings.parquet",
        chronobert_template=cfg.models.chronobert_repo_template,
    )


def cmd_run_full_eval(args: argparse.Namespace) -> None:
    import pandas as pd

    cfg = load_protocol(args.config)
    drive = Path(args.drive_dir or cfg.storage.colab_drive_dir)

    base_rows: list[dict[str, Any]] = json.loads(
        (drive / "panel" / "baseline_panel_m0_m3.json").read_text(encoding="utf-8")
    )
    df_rel = pd.read_parquet(
        drive / "panel" / "releases_8k_parsed.parquet",
        columns=["accession_number", "clean_narrative"],
    )
    df_stu = pd.read_parquet(drive / "nlp" / "student_predictions_masked.parquet")

    nlp_map: dict[str, dict[str, Any]] = {}
    for row in df_rel.to_dict("records"):
        acc = str(row["accession_number"])
        nlp_map[acc] = score_loughran_mcdonald_sentiment(row.get("clean_narrative"))
    for row in df_stu.to_dict("records"):
        acc = str(row["accession_number"])
        nlp_map.setdefault(acc, {}).update(row)

    para_path = drive / "nlp" / "item1_paragraph_embeddings.parquet"
    para_map: dict[str, list[list[float]]] = {}
    if para_path.exists():
        for row in pd.read_parquet(para_path).to_dict("records"):
            para_map[str(row["accession_number"])] = row["paragraph_embeddings"]

    enriched = attach_nlp_signals_to_panel(base_rows, nlp_map, para_map)
    scored_all, diag_t = run_expanding_window_transfer_models(
        enriched,
        huber_delta=cfg.models.huber_delta,
        half_life_days=cfg.models.decay_half_life_days,
    )

    summary_tables = {
        "validation_all_actionable": evaluate_model_ladder(
            filter_evaluation_slice(scored_all, ("validation",), True, 0.0)
        ),
        "historical_test_2024_all_actionable": evaluate_model_ladder(
            filter_evaluation_slice(scored_all, ("historical_test",), True, 0.0)
        ),
        "prospective_post_cutoff_2025_2026_all_actionable": evaluate_model_ladder(
            filter_evaluation_slice(scored_all, ("prospective_post_cutoff_holdout",), True, 0.0)
        ),
        "prospective_post_cutoff_material_shocks_1sigma": evaluate_model_ladder(
            filter_evaluation_slice(scored_all, ("prospective_post_cutoff_holdout",), True, 1.0)
        ),
    }

    holdout_splits = ("historical_test", "prospective_post_cutoff_holdout")
    falsification = {
        "f1_within_quarter_sector_explanation_shuffle": run_f1_explanation_shuffle_placebo(
            enriched, holdout_splits, n_permutations=args.permutations
        ),
        "f2_wrong_sector_peer_rewiring": run_f2_wrong_sector_peer_placebo(enriched, holdout_splits),
        "f3_sector_and_regime_stability": run_f3_sector_and_regime_stability(scored_all, holdout_splits),
        "f4_peer_count_arrival_progression": run_f4_peer_arrival_progression(scored_all, holdout_splits),
    }

    # Event-time arrival curve across tau in {-21, -14, -10, -7, -3, -1} days
    u_rows = pd.read_parquet(drive / "panel" / "universe_quarters.parquet").to_dict("records")
    r_rows = pd.read_parquet(drive / "panel" / "releases_8k_parsed.parquet").to_dict("records")
    i1_rows = pd.read_parquet(drive / "panel" / "item1_10k_corpus.parquet").to_dict("records")
    event_time_curve: dict[str, Any] = {}
    for tau_off in (-21, -14, -10, -7, -3, -1):
        p_tau = assemble_point_in_time_panel(
            u_rows, r_rows, i1_rows, cfg, clock_mode="pre_target_3d", tau_offset_days=tau_off
        )
        b_tau, _ = run_expanding_window_baselines(
            p_tau, huber_delta=cfg.models.huber_delta, half_life_days=cfg.models.decay_half_life_days
        )
        e_tau = attach_nlp_signals_to_panel(b_tau, nlp_map, para_map)
        s_tau, _ = run_expanding_window_transfer_models(
            e_tau, huber_delta=cfg.models.huber_delta, half_life_days=cfg.models.decay_half_life_days
        )
        # Score across ALL targets in holdout_splits so coverage expansion is visible over time
        sl_tau = filter_evaluation_slice(s_tau, holdout_splits, require_announced_peer=False)
        rep_tau = evaluate_model_ladder(sl_tau, model_keys=("m1", "m3", "m5", "m6"), benchmark_key="m1", n_boot=400)
        act_frac = (
            sum(1 for r in sl_tau if int(r.get("num_announced_tnic_peers", 0)) > 0) / len(sl_tau)
            if sl_tau
            else 0.0
        )
        event_time_curve[f"tau_{tau_off}d"] = {
            "n_targets": len(sl_tau),
            "actionable_fraction": round(act_frac, 4),
            "m1_mae_pp": rep_tau.get("models", {}).get("m1", {}).get("quarter_equal_mae_pp"),
            "m3_mae_pp": rep_tau.get("models", {}).get("m3", {}).get("quarter_equal_mae_pp"),
            "m5_mae_pp": rep_tau.get("models", {}).get("m5", {}).get("quarter_equal_mae_pp"),
            "m6_mae_pp": rep_tau.get("models", {}).get("m6", {}).get("quarter_equal_mae_pp"),
        }
    falsification["f5_event_time_trajectory_curve"] = event_time_curve

    casebook = extract_f5_wins_and_failures_casebook(scored_all, holdout_splits, top_k=25)
    zip_path = export_results_bundle(
        scored_rows=scored_all,
        summary_tables=summary_tables,
        model_diagnostics=diag_t,
        falsification_report=falsification,
        casebook=casebook,
        out_dir=drive / "results_final",
        bundle_zip_name="results_bundle.zip",
    )
    print("[eval] Exported compact Mac-ready results bundle ->", zip_path)
    print(json.dumps(summary_tables["prospective_post_cutoff_2025_2026_all_actionable"], indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Colab + Google Drive Pipeline Orchestrator")
    p.add_argument("--config", type=str, default=str(_default_config_path()))
    p.add_argument("--drive-dir", type=str, default=None)
    p.add_argument("--scratch-dir", type=str, default=None)
    p.add_argument("--start-year", type=int, default=2016)
    p.add_argument("--user-agent", type=str, default=DEFAULT_USER_AGENT)
    p.add_argument("--teacher-model", type=str, default=None)
    p.add_argument("--permutations", type=int, default=1000)

    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest-panel")
    sub.add_parser("fetch-filings")
    sub.add_parser("run-baselines")
    sub.add_parser("run-teacher")
    sub.add_parser("run-student")
    sub.add_parser("run-full-eval")
    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    dispatch = {
        "ingest-panel": cmd_ingest_panel,
        "fetch-filings": cmd_fetch_filings,
        "run-baselines": cmd_run_baselines,
        "run-teacher": cmd_run_teacher,
        "run-student": cmd_run_student,
        "run-full-eval": cmd_run_full_eval,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
