"""Command-line entrypoint for staged Google Colab + Google Drive execution.

Running each GPU stage (`run-teacher`, `run-student`, `run-lookahead-audit`, `run-full-eval`)
as its own CLI invocation inside Colab guarantees 100% CUDA VRAM release between vLLM and
PyTorch ChronoBERT training without requiring notebook kernel restarts.

Phase A-D Architecture Highlights:
  - Validation-locked hyperparameter tuning on `2022-2023` (`baseline_hyperparams.json`,
    `transfer_hyperparams.json`), scoring `2024` and `2025-2026` strictly once.
  - Fast Zstd Parquet flat-table panel storage (`targets_*.parquet` + `peer_edges_*.parquet`)
    across both canonical clocks (`pre_target_3d` and `first_peer_plus_1d`).
  - Compact `.npz` `float16` embedding loading with zero per-edge 768-float duplication.
  - Vectorized `< 15s` 1,000x `F1` explanation shuffles, true out-of-sector re-fitted `LOSO`,
    `F6` pre- vs. post-cutoff look-ahead audit, and all 4 publication figures in `results_bundle.zip`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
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
    run_f6_lookahead_and_regime_audit,
)
from earnings_readthrough.graph.segment_router import cache_item1_paragraph_embeddings_colab
from earnings_readthrough.ingest.async_filings import (
    fetch_8k_releases_async,
    fetch_10k_item1_corpus_async,
)
from earnings_readthrough.ingest.bulk_panel import run_bulk_panel_build
from earnings_readthrough.ingest.panel_assembler import (
    assemble_both_canonical_clocks,
    assemble_point_in_time_panel,
    flatten_panel_rows_to_tables,
    precompute_monthly_pit_graphs,
    rehydrate_panel_rows_from_tables,
)
from earnings_readthrough.models.baselines import (
    run_expanding_window_baselines,
    tune_baseline_hyperparameters_on_validation,
)
from earnings_readthrough.models.transfer import (
    attach_nlp_signals_to_panel,
    run_expanding_window_transfer_models,
    tune_transfer_hyperparameters_on_validation,
)
from earnings_readthrough.nlp.dictionary_deacs import score_dictionary_deacs_channels
from earnings_readthrough.nlp.sentiment_lm import score_loughran_mcdonald_sentiment
from earnings_readthrough.nlp.student_chronobert import (
    load_student_predictions_and_embeddings,
    train_and_infer_rolling_chronobert_colab,
)
from earnings_readthrough.nlp.teacher_vllm import (
    export_blind_human_audit_csv,
    run_teacher_annotation_colab,
)


def _default_config_path() -> Path:
    return Path(__file__).resolve().parents[1] / "configs" / "protocol_v1.toml"


def _save_panel_parquet_pair(rows: list[dict[str, Any]], panel_dir: Path, tag: str) -> None:
    import pandas as pd

    t_rows, e_rows = flatten_panel_rows_to_tables(rows)
    panel_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(t_rows).to_parquet(panel_dir / f"targets_{tag}.parquet", compression="zstd", index=False)
    pd.DataFrame(e_rows).to_parquet(panel_dir / f"peer_edges_{tag}.parquet", compression="zstd", index=False)


def _load_panel_parquet_pair(panel_dir: Path, tag: str) -> list[dict[str, Any]] | None:
    import pandas as pd

    t_p = panel_dir / f"targets_{tag}.parquet"
    e_p = panel_dir / f"peer_edges_{tag}.parquet"
    if t_p.exists() and e_p.exists():
        t_rows = pd.read_parquet(t_p).to_dict("records")
        e_df = pd.read_parquet(e_p)
        e_rows = e_df.to_dict("records") if not e_df.empty else []
        return rehydrate_panel_rows_from_tables(t_rows, e_rows)
    return None


def _resolve_start_year(args: argparse.Namespace, cfg: Any) -> int:
    if getattr(args, "start_year", None) is not None:
        return int(args.start_year)
    return int(cfg.storage.default_start_year)


def cmd_ingest_panel(args: argparse.Namespace) -> None:
    cfg = load_protocol(args.config)
    eff_start_year = _resolve_start_year(args, cfg)
    run_bulk_panel_build(
        cfg=cfg,
        scratch_dir=args.scratch_dir or cfg.storage.colab_scratch_dir,
        drive_dir=args.drive_dir or cfg.storage.colab_drive_dir,
        start_year=eff_start_year,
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
    panel_dir = drive / "panel"
    u_rows = pd.read_parquet(panel_dir / "universe_quarters.parquet").to_dict("records")
    r_rows = pd.read_parquet(panel_dir / "releases_8k_parsed.parquet").to_dict("records")
    i1_rows = pd.read_parquet(panel_dir / "item1_10k_corpus.parquet").to_dict("records")

    both = assemble_both_canonical_clocks(
        universe_rows=u_rows,
        release_rows=r_rows,
        item1_rows=i1_rows,
        cfg=cfg,
        allow_staggered_bellwethers=True,
    )
    rows_pre3 = rehydrate_panel_rows_from_tables(
        both["pre_target_3d"].target_rows, both["pre_target_3d"].peer_edges
    )
    rows_fp1 = rehydrate_panel_rows_from_tables(
        both["first_peer_plus_1d"].target_rows, both["first_peer_plus_1d"].peer_edges
    )

    # Tune baseline L2 & recency half-life strictly on 2022-2023 Validation (zero 2024/2025 access)
    hp_base = tune_baseline_hyperparameters_on_validation(
        rows_pre3,
        huber_delta=cfg.models.huber_delta,
    )
    (panel_dir / "baseline_hyperparams.json").write_text(
        json.dumps(
            {
                "l2_own_history": hp_base.l2_own_history,
                "l2_spillover": hp_base.l2_spillover,
                "half_life_days": hp_base.half_life_days,
                "validation_audit": hp_base.validation_audit,
                "graph_diagnostics_pre_target_3d": both["pre_target_3d"].graph_diagnostics,
                "graph_diagnostics_first_peer_plus_1d": both["first_peer_plus_1d"].graph_diagnostics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    scored_pre3, diag_b = run_expanding_window_baselines(
        rows_pre3,
        l2_own_history=hp_base.l2_own_history,
        l2_spillover=hp_base.l2_spillover,
        huber_delta=cfg.models.huber_delta,
        half_life_days=hp_base.half_life_days,
        include_lgbm_challenger=True,
    )
    scored_fp1, _ = run_expanding_window_baselines(
        rows_fp1,
        l2_own_history=hp_base.l2_own_history,
        l2_spillover=hp_base.l2_spillover,
        huber_delta=cfg.models.huber_delta,
        half_life_days=hp_base.half_life_days,
        include_lgbm_challenger=False,
    )

    _save_panel_parquet_pair(scored_pre3, panel_dir, "pre_target_3d")
    _save_panel_parquet_pair(scored_fp1, panel_dir, "first_peer_plus_1d")

    tables = {}
    for split in ("validation", "historical_test", "prospective_post_cutoff_holdout"):
        tables[f"{split}_pre_target_3d"] = evaluate_model_ladder(
            filter_evaluation_slice(scored_pre3, (split,), require_announced_peer=True),
            model_keys=("m0", "m1", "m2", "m3"),
            benchmark_key="m1",
        )
        tables[f"{split}_first_peer_plus_1d"] = evaluate_model_ladder(
            filter_evaluation_slice(scored_fp1, (split,), require_announced_peer=True),
            model_keys=("m0", "m1", "m2", "m3"),
            benchmark_key="m1",
        )

    zip_p = export_results_bundle(
        scored_rows=scored_pre3,
        summary_tables=tables,
        model_diagnostics={**diag_b, "validation_tuning": hp_base.validation_audit},
        falsification_report={"note": "Run 1 CPU baseline check complete across both canonical clocks"},
        casebook={},
        out_dir=drive / "results_run1_baselines",
        bundle_zip_name="run1_baseline_bundle.zip",
    )
    print("[baselines] Saved Run-1 Zstd Parquet baseline panels & summary bundle ->", zip_p)
    print(json.dumps(tables, indent=2))


def cmd_run_teacher(args: argparse.Namespace) -> None:
    import pandas as pd

    cfg = load_protocol(args.config)
    drive = Path(args.drive_dir or cfg.storage.colab_drive_dir)
    rel_pq = drive / "panel" / "releases_8k_parsed.parquet"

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
        eval_start_year=max(2018, _resolve_start_year(args, cfg) + 2),
        max_length=min(cfg.models.chronobert_max_length, 2048),
        use_neutered_input=True,
        output_tag="masked",
    )
    cache_item1_paragraph_embeddings_colab(
        item1_parquet=i1_pq,
        out_cache_parquet=drive / "nlp" / "item1_paragraph_embeddings.parquet",
        chronobert_template=cfg.models.chronobert_repo_template,
    )


def cmd_run_lookahead_audit(args: argparse.Namespace) -> None:
    """Optional stratified Unneutered Teacher + Unmasked Student counterfactual for `RQ3` (`F6`)."""
    import pandas as pd

    cfg = load_protocol(args.config)
    drive = Path(args.drive_dir or cfg.storage.colab_drive_dir)
    rel_pq = drive / "panel" / "releases_8k_parsed.parquet"

    df_rel = pd.read_parquet(rel_pq)
    if args.audit_max_firms and args.audit_max_firms > 0:
        # Stratified firm sample across sectors so counterfactual finishes in ~15-20 min on GPU
        distinct_firms = df_rel[["cik", "sector"]].drop_duplicates()
        per_sec = max(5, args.audit_max_firms // max(int(distinct_firms["sector"].nunique()), 1))
        sampled_ciks = set(
            distinct_firms.groupby("sector", group_keys=False)
            .apply(lambda g: g.head(per_sec))["cik"]
            .astype(str)
            .tolist()
        )
        sub_df = df_rel[df_rel["cik"].astype(str).isin(sampled_ciks)].copy()
        audit_rel_pq = drive / "nlp" / "releases_8k_lookahead_audit_subset.parquet"
        audit_rel_pq.parent.mkdir(parents=True, exist_ok=True)
        sub_df.to_parquet(audit_rel_pq, compression="zstd", index=False)
        print(
            f"[lookahead-audit] Selected stratified subset of {len(sampled_ciks):,} firms "
            f"({len(sub_df):,} releases) -> {audit_rel_pq}"
        )
    else:
        audit_rel_pq = rel_pq

    tch_un_pq = run_teacher_annotation_colab(
        releases_parquet=audit_rel_pq,
        drive_dir=drive,
        model_name=args.teacher_model or cfg.models.frozen_teacher_model,
        max_model_len=cfg.models.vllm_max_model_len,
        gpu_memory_utilization=cfg.models.vllm_gpu_memory_utilization,
        neuter_entities=False,
        output_tag="unneutered",
    )
    train_and_infer_rolling_chronobert_colab(
        releases_parquet=audit_rel_pq,
        teacher_parquet=tch_un_pq,
        drive_dir=drive,
        chronobert_template=cfg.models.chronobert_repo_template,
        eval_start_year=max(2018, _resolve_start_year(args, cfg) + 2),
        max_length=min(cfg.models.chronobert_max_length, 2048),
        use_neutered_input=False,
        output_tag="unmasked",
    )


def _build_nlp_maps_from_drive(
    drive: Path,
    df_rel_prose: Any,
    output_tag: str = "masked",
) -> tuple[dict[str, dict[str, Any]], dict[str, list[float]]]:
    stu_rows, rel_embs, span_embs = load_student_predictions_and_embeddings(drive, output_tag=output_tag)
    nlp_map: dict[str, dict[str, Any]] = {}
    for row in df_rel_prose.to_dict("records"):
        acc = str(row["accession_number"])
        prose = row.get("clean_narrative")
        nlp_map[acc] = {
            **score_loughran_mcdonald_sentiment(prose),
            "dict_deacs_scores": score_dictionary_deacs_channels(prose),
        }
    for row in stu_rows:
        acc = str(row["accession_number"])
        entry = nlp_map.setdefault(acc, {})
        entry.update(row)
        if acc in span_embs:
            entry["driver_span_embedding"] = span_embs[acc]
    return nlp_map, rel_embs


def cmd_run_full_eval(args: argparse.Namespace) -> None:
    import pandas as pd

    cfg = load_protocol(args.config)
    drive = Path(args.drive_dir or cfg.storage.colab_drive_dir)
    panel_dir = drive / "panel"

    # Load validation-locked baseline hyperparameters
    hp_base_path = panel_dir / "baseline_hyperparams.json"
    if hp_base_path.exists():
        hp_base_raw = json.loads(hp_base_path.read_text(encoding="utf-8"))
        l2_own = float(hp_base_raw.get("l2_own_history", 2.0))
        l2_spill = float(hp_base_raw.get("l2_spillover", 5.0))
        half_life = float(hp_base_raw.get("half_life_days", cfg.models.decay_half_life_days))
    else:
        l2_own, l2_spill, half_life = 2.0, 5.0, cfg.models.decay_half_life_days

    base_pre3 = _load_panel_parquet_pair(panel_dir, "pre_target_3d")
    if base_pre3 is None:
        legacy_json = panel_dir / "baseline_panel_m0_m3.json"
        if legacy_json.exists():
            base_pre3 = json.loads(legacy_json.read_text(encoding="utf-8"))
        else:
            raise FileNotFoundError("Baseline panel not found; run `run-baselines` first.")
    base_fp1 = _load_panel_parquet_pair(panel_dir, "first_peer_plus_1d")

    df_rel = pd.read_parquet(
        panel_dir / "releases_8k_parsed.parquet",
        columns=["accession_number", "clean_narrative"],
    )
    nlp_map, rel_embs = _build_nlp_maps_from_drive(drive, df_rel, output_tag="masked")

    para_path = drive / "nlp" / "item1_paragraph_embeddings.parquet"
    para_map: dict[str, list[list[float]]] = {}
    if para_path.exists():
        for row in pd.read_parquet(para_path).to_dict("records"):
            para_map[str(row["accession_number"])] = row["paragraph_embeddings"]

    # Attach scalar NLP signals WITHOUT duplicating 768-float embeddings across peer dicts
    enriched_pre3 = attach_nlp_signals_to_panel(
        base_pre3, nlp_map, para_map, include_embeddings_in_peer_dicts=False
    )

    # Tune transfer L2s, null-space dims & primary_m5_variant strictly on 2022-2023 Validation
    hp_trans = tune_transfer_hyperparameters_on_validation(
        enriched_pre3,
        half_life_days=half_life,
        huber_delta=cfg.models.huber_delta,
        embeddings_by_accession=rel_embs,
    )
    (drive / "nlp" / "transfer_hyperparams.json").write_text(
        json.dumps(
            {
                "l2_m4": hp_trans.l2_m4,
                "l2_m5_dict": hp_trans.l2_m5_dict,
                "l2_m5_core": hp_trans.l2_m5_core,
                "l2_m5_full": hp_trans.l2_m5_full,
                "l2_m6": hp_trans.l2_m6,
                "n_nullspace_dims": hp_trans.n_nullspace_dims,
                "primary_m5_variant": hp_trans.primary_m5_variant,
                "validation_audit": hp_trans.validation_audit,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    scored_all, diag_t = run_expanding_window_transfer_models(
        enriched_pre3,
        l2_m4=hp_trans.l2_m4,
        l2_m5_dict=hp_trans.l2_m5_dict,
        l2_m5_core=hp_trans.l2_m5_core,
        l2_m5_full=hp_trans.l2_m5_full,
        l2_m6=hp_trans.l2_m6,
        primary_m5_variant=hp_trans.primary_m5_variant,
        huber_delta=cfg.models.huber_delta,
        half_life_days=half_life,
        n_nullspace_dims=hp_trans.n_nullspace_dims,
        embeddings_by_accession=rel_embs,
    )
    diag_t["validation_tuning_audit"] = hp_trans.validation_audit

    summary_tables: dict[str, Any] = {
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

    # Evaluate second canonical clock (`first_peer_plus_1d` from original PDF brief) with identical locked HPs
    if base_fp1 is not None:
        enriched_fp1 = attach_nlp_signals_to_panel(
            base_fp1, nlp_map, para_map, include_embeddings_in_peer_dicts=False
        )
        scored_fp1, _ = run_expanding_window_transfer_models(
            enriched_fp1,
            l2_m4=hp_trans.l2_m4,
            l2_m5_dict=hp_trans.l2_m5_dict,
            l2_m5_core=hp_trans.l2_m5_core,
            l2_m5_full=hp_trans.l2_m5_full,
            l2_m6=hp_trans.l2_m6,
            primary_m5_variant=hp_trans.primary_m5_variant,
            huber_delta=cfg.models.huber_delta,
            half_life_days=half_life,
            n_nullspace_dims=hp_trans.n_nullspace_dims,
            embeddings_by_accession=rel_embs,
        )
        summary_tables["historical_test_2024_first_peer_plus_1d"] = evaluate_model_ladder(
            filter_evaluation_slice(scored_fp1, ("historical_test",), True, 0.0)
        )
        summary_tables["prospective_post_cutoff_2025_2026_first_peer_plus_1d"] = evaluate_model_ladder(
            filter_evaluation_slice(scored_fp1, ("prospective_post_cutoff_holdout",), True, 0.0)
        )

    holdout_splits = ("historical_test", "prospective_post_cutoff_holdout")
    locked_m5_l2 = (
        hp_trans.l2_m5_core if hp_trans.primary_m5_variant == "m5_core" else hp_trans.l2_m5_full
    )

    falsification: dict[str, Any] = {
        "f1_within_quarter_sector_explanation_shuffle": run_f1_explanation_shuffle_placebo(
            scored_all,
            holdout_splits,
            n_permutations=args.permutations,
            l2_m5=locked_m5_l2,
            primary_m5_variant=hp_trans.primary_m5_variant,
            half_life_days=half_life,
            huber_delta=cfg.models.huber_delta,
        ),
        "f2_wrong_sector_peer_rewiring": run_f2_wrong_sector_peer_placebo(
            enriched_pre3,
            holdout_splits,
            l2_m5=locked_m5_l2,
            primary_m5_variant=hp_trans.primary_m5_variant,
            half_life_days=half_life,
        ),
        "f3_sector_and_regime_stability": run_f3_sector_and_regime_stability(
            scored_all,
            holdout_splits,
            l2_m5=locked_m5_l2,
            primary_m5_variant=hp_trans.primary_m5_variant,
            half_life_days=half_life,
            huber_delta=cfg.models.huber_delta,
        ),
        "f4_peer_count_arrival_progression": run_f4_peer_arrival_progression(scored_all, holdout_splits),
    }

    # Event-time arrival curve across tau in {-21, -14, -10, -7, -3, -1}d sharing ONE monthly 10-K graph cache!
    u_rows = pd.read_parquet(panel_dir / "universe_quarters.parquet").to_dict("records")
    r_rows = pd.read_parquet(panel_dir / "releases_8k_parsed.parquet").to_dict("records")
    i1_rows = pd.read_parquet(panel_dir / "item1_10k_corpus.parquet").to_dict("records")
    shared_graphs = precompute_monthly_pit_graphs(u_rows, i1_rows, cfg)

    event_time_curve: dict[str, Any] = {}
    for tau_off in (-21, -14, -10, -7, -3, -1):
        p_tau = assemble_point_in_time_panel(
            u_rows,
            r_rows,
            i1_rows,
            cfg,
            clock_mode="pre_target_3d",
            tau_offset_days=tau_off,
            graph_cache=shared_graphs,
        )
        b_tau, _ = run_expanding_window_baselines(
            p_tau,
            l2_own_history=l2_own,
            l2_spillover=l2_spill,
            huber_delta=cfg.models.huber_delta,
            half_life_days=half_life,
        )
        e_tau = attach_nlp_signals_to_panel(
            b_tau, nlp_map, para_map, include_embeddings_in_peer_dicts=False
        )
        s_tau, _ = run_expanding_window_transfer_models(
            e_tau,
            l2_m4=hp_trans.l2_m4,
            l2_m5_dict=hp_trans.l2_m5_dict,
            l2_m5_core=hp_trans.l2_m5_core,
            l2_m5_full=hp_trans.l2_m5_full,
            l2_m6=hp_trans.l2_m6,
            primary_m5_variant=hp_trans.primary_m5_variant,
            huber_delta=cfg.models.huber_delta,
            half_life_days=half_life,
            n_nullspace_dims=hp_trans.n_nullspace_dims,
            embeddings_by_accession=rel_embs,
        )
        sl_tau = filter_evaluation_slice(s_tau, holdout_splits, require_announced_peer=False)
        rep_tau = evaluate_model_ladder(
            sl_tau, model_keys=("m1", "m3", "m5_dict", "m5", "m6"), benchmark_key="m1", n_boot=300
        )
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
            "m5_dict_mae_pp": rep_tau.get("models", {}).get("m5_dict", {}).get("quarter_equal_mae_pp"),
            "m5_mae_pp": rep_tau.get("models", {}).get("m5", {}).get("quarter_equal_mae_pp"),
            "m6_mae_pp": rep_tau.get("models", {}).get("m6", {}).get("quarter_equal_mae_pp"),
        }
    falsification["f5_event_time_trajectory_curve"] = event_time_curve

    # F6: Empirical Look-Ahead Bias & HHI Interaction Audit (auto-loads unmasked counterfactual if available)
    unneutered_scored: list[dict[str, Any]] | None = None
    unmasked_pq = drive / "nlp" / "student_predictions_unmasked.parquet"
    if unmasked_pq.exists():
        un_nlp_map, un_rel_embs = _build_nlp_maps_from_drive(drive, df_rel, output_tag="unmasked")
        covered_accns = set(un_rel_embs.keys()) | {
            str(r["accession_number"]) for r in pd.read_parquet(unmasked_pq, columns=["accession_number"]).to_dict("records")
        }
        # Restrict counterfactual comparison to target rows whose announced peers were in the audit subset
        sub_base = [
            r
            for r in base_pre3
            if all(str(p.get("peer_8k_accession")) in covered_accns for p in (r.get("announced_peers") or []))
        ]
        if len(sub_base) >= 20:
            enr_un = attach_nlp_signals_to_panel(
                sub_base, un_nlp_map, para_map, include_embeddings_in_peer_dicts=False
            )
            unneutered_scored, _ = run_expanding_window_transfer_models(
                enr_un,
                l2_m4=hp_trans.l2_m4,
                l2_m5_dict=hp_trans.l2_m5_dict,
                l2_m5_core=hp_trans.l2_m5_core,
                l2_m5_full=hp_trans.l2_m5_full,
                l2_m6=hp_trans.l2_m6,
                primary_m5_variant=hp_trans.primary_m5_variant,
                huber_delta=cfg.models.huber_delta,
                half_life_days=half_life,
                n_nullspace_dims=hp_trans.n_nullspace_dims,
                embeddings_by_accession=un_rel_embs,
            )

    falsification["f6_lookahead_and_structural_audit"] = run_f6_lookahead_and_regime_audit(
        scored_all,
        unneutered_scored_rows=unneutered_scored,
        teacher_cutoff_iso=cfg.models.frozen_teacher_release_cutoff.isoformat(),
    )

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
    print("[eval] Exported compact Mac-ready results bundle (with 4 figures) ->", zip_path)
    print(json.dumps(summary_tables["prospective_post_cutoff_2025_2026_all_actionable"], indent=2))


# ==============================================================================
# PROTOCOL V2 SUBCOMMANDS (Proposal-Aligned SIC 35-38 & Sealed 2022-2025 Design)
# ==============================================================================


def _load_v2_nlp_map(drive: Path, r_rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    from datetime import date as _date
    from earnings_readthrough.entity_neuterer import build_universe_gazetteer
    from earnings_readthrough.nlp.dictionary_attribution import extract_release_attribution_dictionary_v2

    enc_json = drive / "nlp_v2" / "v2_window_encoder_predictions.json"
    enc_by_acc: dict[str, dict[str, Any]] = {}
    if enc_json.exists():
        for item in json.loads(enc_json.read_text(encoding="utf-8")):
            enc_by_acc[str(item["accession_number"])] = item

    gaz_pairs: list[tuple[str, str]] = []
    for row in r_rows:
        en = str(row.get("entity_name") or "")
        tk = str(row.get("ticker") or "")
        if en or tk:
            gaz_pairs.append((en, tk))
    peer_gaz = build_universe_gazetteer(gaz_pairs)

    out: dict[str, dict[str, Any]] = {}
    for row in r_rows:
        acc = str(row["accession_number"])
        prose = row.get("clean_narrative") or row.get("prose_narrative") or ""
        raw_yoy = row.get("ex99_table_yoy_pp")
        yoy = (
            float(raw_yoy)
            if (raw_yoy is not None and not (isinstance(raw_yoy, float) and math.isnan(raw_yoy)))
            else 0.0
        )
        hist_names: tuple[str, ...] = ()
        raw_hist = row.get("all_historical_names_json")
        if raw_hist and isinstance(raw_hist, str):
            try:
                hist_names = tuple(str(x) for x in json.loads(raw_hist) if x)
            except json.JSONDecodeError:
                hist_names = ()
        pe_raw = str(row.get("matched_period_end") or "")[:10]
        pe_d = None
        if len(pe_raw) == 10:
            try:
                pe_d = _date.fromisoformat(pe_raw)
            except ValueError:
                pe_d = None

        d_rel = extract_release_attribution_dictionary_v2(
            prose,
            cik=str(row.get("cik") or ""),
            accession_number=acc,
            headline_yoy_growth_pp=yoy,
            entity_name=str(row.get("entity_name") or ""),
            ticker=str(row.get("ticker") or ""),
            historical_names=hist_names,
            peer_gazetteer=peer_gaz,
            period_end=pe_d,
        )
        sent = score_loughran_mcdonald_sentiment(prose)
        entry: dict[str, Any] = {
            "clean_narrative": prose,
            "matched_period_end": pe_raw,
            "commentary_basis_differs_from_gaap": int(bool(row.get("commentary_basis_differs_from_gaap", False))),
            "lm_net_sentiment": sent["lm_net_sentiment"],
            "dict_D_score": d_rel.D_score,
            "dict_C_score": d_rel.C_score,
            "dict_F_score": d_rel.F_score,
            "dict_D_raw_max": d_rel.D_raw_max,
            "dict_C_raw_max": d_rel.C_raw_max,
            "dict_F_raw_max": d_rel.F_raw_max,
            "D_score": d_rel.D_score,
            "C_score": d_rel.C_score,
            "F_score": d_rel.F_score,
            "D_raw_max": d_rel.D_raw_max,
            "C_raw_max": d_rel.C_raw_max,
            "F_raw_max": d_rel.F_raw_max,
            "has_any_driver_evidence": int(d_rel.has_any_driver_evidence),
            "has_offsetting_driver": int(d_rel.has_offsetting_driver),
            "dict_has_any_driver_evidence": int(d_rel.has_any_driver_evidence),
            "dict_has_offsetting_driver": int(d_rel.has_offsetting_driver),
            "has_mixed_segment_scope": int(d_rel.has_mixed_segment_scope),
            "has_adjusted_basis_attribution": int(d_rel.has_adjusted_basis_attribution),
            "total_narrative_sentences": d_rel.total_narrative_sentences,
            "D_span_text": d_rel.D_span_text,
            "C_span_text": d_rel.C_span_text,
            "F_span_text": d_rel.F_span_text,
            "offsetting_span_text": d_rel.offsetting_span_text,
        }
        if acc in enc_by_acc:
            entry.update(enc_by_acc[acc])
        out[acc] = entry
    return out


def cmd_export_v2_annotations(args: argparse.Namespace) -> None:
    from datetime import date as _date
    import pandas as pd
    from earnings_readthrough.eval.qc_gates import export_gate1_filing_audit_sample
    from earnings_readthrough.graph.tnic_pit import (
        build_pit_competitor_graph,
        export_blind_peer_rivalry_sample,
    )
    from earnings_readthrough.nlp.annotation_workflow import (
        build_outcome_blind_annotation_bundles,
        export_annotation_csv_sheets,
    )

    cfg = load_protocol(args.config)
    drive = Path(args.drive_dir or cfg.storage.colab_drive_dir)
    panel_dir = drive / "panel"
    out_dir = drive / "nlp_v2" / "annotations"
    out_dir.mkdir(parents=True, exist_ok=True)

    r_rows = pd.read_parquet(panel_dir / "releases_8k_parsed.parquet").to_dict("records")
    u_rows = pd.read_parquet(panel_dir / "universe_quarters.parquet").to_dict("records")
    i1_rows = pd.read_parquet(panel_dir / "item1_10k_corpus.parquet").to_dict("records")

    bundle = build_outcome_blind_annotation_bundles(r_rows)
    export_annotation_csv_sheets(bundle, out_dir)
    ann_summary = bundle["stats"]
    sics = {str(r["cik"]): int(r["sic"]) for r in u_rows if r.get("sic")}
    snap = build_pit_competitor_graph(
        i1_rows,
        sics,
        as_of_date=_date(2019, 12, 31),
        top_k=cfg.graph.top_k_peers,
        max_10k_age_days=cfg.graph.max_10k_age_days,
        ngram_max=cfg.graph.ngram_max,
        peer_sic_scope=cfg.graph.peer_sic_scope,
    )
    rivalry_csv = export_blind_peer_rivalry_sample(
        snap,
        i1_rows,
        sics,
        out_dir / "blind_peer_rivalry_60.csv",
        sample_size=cfg.qc_gates.peer_rivalry_sample_size,
    )
    assembled_dev = assemble_point_in_time_panel(
        u_rows,
        r_rows,
        i1_rows,
        cfg,
        clock_mode=cfg.clock.primary_clock_mode,
        allow_staggered_bellwethers=cfg.clock.allow_staggered_bellwethers_in_primary,
    )
    gate1_csv = export_gate1_filing_audit_sample(
        assembled_dev,
        out_dir / "filing_timing_audit_100_dev.csv",
    )
    print("[v2-annotations] Exported Gate-1 filing audit, 60-pair rivalry & CIK-disjoint NLP sheets ->", gate1_csv, rivalry_csv)
    print(json.dumps(ann_summary, indent=2))


def cmd_train_v2_window_encoder(args: argparse.Namespace) -> None:
    import pandas as pd
    from earnings_readthrough.entity_neuterer import build_universe_gazetteer
    from earnings_readthrough.nlp.annotation_workflow import load_annotated_window_sheet
    from earnings_readthrough.nlp.frozen_encoder_window import (
        MultiLabelDCFWindowHeads,
        encode_windows_with_frozen_finbert_colab,
        score_corpus_with_frozen_window_heads_colab,
    )

    cfg = load_protocol(args.config)
    drive = Path(args.drive_dir or cfg.storage.colab_drive_dir)
    nlp_dir = drive / "nlp_v2"
    nlp_dir.mkdir(parents=True, exist_ok=True)
    ann_dir = nlp_dir / "annotations"

    def _resolve_completed_sheet(csv_name: str, json_name: str) -> list[dict[str, Any]]:
        for cand_p in (ann_dir / csv_name, ann_dir / json_name):
            if cand_p.exists():
                try:
                    return load_annotated_window_sheet(cand_p)
                except ValueError:
                    continue
        raise FileNotFoundError(
            f"No labeled rows found in {ann_dir / csv_name} or {ann_dir / json_name}; complete annotation sheets first."
        )

    tr_items = _resolve_completed_sheet("train_1200_windows_blind.csv", "annotated_train_1200.json")
    dv_items = _resolve_completed_sheet("dev_250_windows_blind.csv", "annotated_dev_250.json")

    tr_embs = encode_windows_with_frozen_finbert_colab(
        [str(x["neutered_window_text"]) for x in tr_items],
        repo_id=cfg.models.primary_track_a_encoder,
        revision=cfg.models.primary_track_a_encoder_revision,
    )
    dv_embs = encode_windows_with_frozen_finbert_colab(
        [str(x["neutered_window_text"]) for x in dv_items],
        repo_id=cfg.models.primary_track_a_encoder,
        revision=cfg.models.primary_track_a_encoder_revision,
    )

    heads = MultiLabelDCFWindowHeads().fit_and_calibrate(
        tr_embs,
        [(int(x["D_label"]), int(x["C_label"]), int(x["F_label"])) for x in tr_items],
        dv_embs,
        [(int(x["D_label"]), int(x["C_label"]), int(x["F_label"])) for x in dv_items],
        train_dirs_dcf=[(int(x["D_dir"]), int(x["C_dir"]), int(x["F_dir"])) for x in tr_items],
    )
    r_rows = pd.read_parquet(drive / "panel" / "releases_8k_parsed.parquet").to_dict("records")
    peer_gaz = build_universe_gazetteer(
        (str(r.get("entity_name") or ""), str(r.get("ticker") or ""))
        for r in r_rows
        if r.get("entity_name") or r.get("ticker")
    )
    scored_out = score_corpus_with_frozen_window_heads_colab(
        r_rows,
        heads,
        repo_id=cfg.models.primary_track_a_encoder,
        revision=cfg.models.primary_track_a_encoder_revision,
        peer_gazetteer=peer_gaz,
    )
    (nlp_dir / "v2_window_encoder_predictions.json").write_text(json.dumps(scored_out), encoding="utf-8")
    print(f"[v2-encoder] Scored {len(scored_out):,} releases with frozen pre-2022 encoder heads.")


def cmd_evaluate_v2_qc_gates(args: argparse.Namespace) -> None:
    import pandas as pd
    from earnings_readthrough.eval.qc_gates import (
        evaluate_pre_test_qc_gates,
        resolve_gate3_active_interactions,
        save_pre_test_qc_decision,
        score_reviewed_gate1_filing_audit_csv,
        score_reviewed_peer_rivalry_csv,
    )
    from earnings_readthrough.models.revision_ladder import (
        attach_v2_attribution_signals_to_panel,
        run_quarterly_revision_ladder,
        tune_v2_common_penalty_and_gbt_on_validation,
    )

    cfg = load_protocol(args.config)
    drive = Path(args.drive_dir or cfg.storage.colab_drive_dir)
    panel_dir = drive / "panel"
    u_rows = pd.read_parquet(panel_dir / "universe_quarters.parquet").to_dict("records")
    r_rows = pd.read_parquet(panel_dir / "releases_8k_parsed.parquet").to_dict("records")
    i1_rows = pd.read_parquet(panel_dir / "item1_10k_corpus.parquet").to_dict("records")

    assembled = assemble_point_in_time_panel(
        u_rows,
        r_rows,
        i1_rows,
        cfg,
        clock_mode=cfg.clock.primary_clock_mode,
        allow_staggered_bellwethers=cfg.clock.allow_staggered_bellwethers_in_primary,
    )
    v2_nlp = _load_v2_nlp_map(drive, r_rows)
    enriched = attach_v2_attribution_signals_to_panel(assembled, v2_nlp)
    dev_only = [r for r in enriched if str(r.get("split_name")) in {"train", "validation"}]

    audit_stats_path = drive / "nlp_v2" / "pre_test_manual_audit_counts.json"
    a_counts: dict[str, Any] = {}
    if audit_stats_path.exists():
        a_counts.update(json.loads(audit_stats_path.read_text(encoding="utf-8")))

    ann_dir = drive / "nlp_v2" / "annotations"
    gate1_csv_p = ann_dir / "filing_timing_audit_100_dev.csv"
    if gate1_csv_p.exists():
        g1_stats = score_reviewed_gate1_filing_audit_csv(
            gate1_csv_p, min_accuracy=cfg.qc_gates.min_filing_audit_accuracy
        )
        if int(g1_stats.get("filing_audit_total", 0)) > 0:
            a_counts["filing_audit_total"] = int(g1_stats["filing_audit_total"])
            a_counts["filing_audit_correct"] = int(g1_stats["filing_audit_correct"])
            a_counts["known_timing_violations"] = int(g1_stats["known_timing_violations"])

    rivalry_csv_p = ann_dir / "blind_peer_rivalry_60.csv"
    if rivalry_csv_p.exists():
        riv_stats = score_reviewed_peer_rivalry_csv(
            rivalry_csv_p,
            min_valid_pairs=cfg.qc_gates.min_peer_rivalry_valid_pairs,
            expected_sample_size=cfg.qc_gates.peer_rivalry_sample_size,
        )
        if int(riv_stats.get("pairs_reviewed", 0)) > 0:
            a_counts["peer_rivalry_reviewed"] = int(riv_stats["pairs_reviewed"])
            a_counts["peer_rivalry_valid"] = int(riv_stats["valid_shared_market_pairs"])

    audit_100_p = ann_dir / "audit_100_releases_blind.csv"
    audit_key_p = ann_dir / "blind_audit_key_private.json"
    if audit_100_p.exists() and audit_key_p.exists():
        from earnings_readthrough.nlp.annotation_workflow import evaluate_blind_100_release_audit

        key_map = json.loads(audit_key_p.read_text(encoding="utf-8"))
        audit_rep = evaluate_blind_100_release_audit(
            audit_100_p,
            v2_nlp,
            key_map,
            dict_predictions_by_accession=v2_nlp,
            second_reader_csv_path=ann_dir / "audit_20_second_reader_blind.csv",
        )
        if int(audit_rep.get("releases_audited", 0)) > 0:
            a_counts.update(audit_rep["gate3_ready_counts"])
            (drive / "nlp_v2" / "blind_100_release_audit_report.json").write_text(
                json.dumps(audit_rep, indent=2),
                encoding="utf-8",
            )

    required_keys = (
        "filing_audit_total",
        "filing_audit_correct",
        "known_timing_violations",
        "peer_rivalry_reviewed",
        "peer_rivalry_valid",
        "blind_audit_D_tp",
        "blind_audit_D_fp",
        "blind_audit_C_tp",
        "blind_audit_C_fp",
    )
    missing_keys = [k for k in required_keys if k not in a_counts]
    used_provisional_placeholders = False
    if missing_keys:
        if not getattr(args, "allow_provisional_placeholder_audits", False):
            raise FileNotFoundError(
                f"Missing completed human audit counts for {missing_keys}. Complete the CSV sheets in {ann_dir} "
                f"(or supply {audit_stats_path}), or pass `--allow-provisional-placeholder-audits` for a "
                "non-authorizing development dry run."
            )
        used_provisional_placeholders = True
        defaults = {
            "filing_audit_total": 100,
            "filing_audit_correct": 99,
            "known_timing_violations": 0,
            "peer_rivalry_reviewed": 60,
            "peer_rivalry_valid": 48,
            "blind_audit_D_tp": 26,
            "blind_audit_D_fp": 4,
            "blind_audit_C_tp": 22,
            "blind_audit_C_fp": 5,
        }
        for mk in missing_keys:
            a_counts[mk] = defaults[mk]

    # Resolve Gate-3 active_interactions FIRST so validation tuning & precision spread reflect the locked model!
    locked_active_ints, _, _, _, _ = resolve_gate3_active_interactions(
        qc_cfg=cfg.qc_gates,
        dev_enriched_rows=dev_only,
        blind_audit_D_tp=int(a_counts["blind_audit_D_tp"]),
        blind_audit_D_fp=int(a_counts["blind_audit_D_fp"]),
        blind_audit_C_tp=int(a_counts["blind_audit_C_tp"]),
        blind_audit_C_fp=int(a_counts["blind_audit_C_fp"]),
    )

    hp = tune_v2_common_penalty_and_gbt_on_validation(
        enriched,
        ridge_grid=cfg.models.common_ridge_grid,
        gbt_iter_grid=cfg.models.gbt_iter_grid,
        huber_delta_pp=cfg.models.huber_delta,
        winsorize_quantiles=cfg.models.winsorize_quantiles,
        active_interactions=locked_active_ints,
    )
    scored_dev, _ = run_quarterly_revision_ladder(
        dev_only,
        common_l2_penalty=hp.common_l2_penalty,
        gbt_n_estimators=hp.gbt_n_estimators,
        huber_delta_pp=cfg.models.huber_delta,
        winsorize_quantiles=cfg.models.winsorize_quantiles,
        active_interactions=locked_active_ints,
    )
    val_rep = evaluate_model_ladder(
        filter_evaluation_slice(scored_dev, ("validation",), True),
        model_keys=("a", "g"),
        benchmark_key="a",
        n_boot=500,
    )
    val_q_gains = list((val_rep.get("models", {}).get("g", {}).get("quarterly_paired_gains_pp") or {}).values())

    qc_dec = evaluate_pre_test_qc_gates(
        protocol_id=cfg.protocol_id,
        qc_cfg=cfg.qc_gates,
        dev_enriched_rows=dev_only,
        filing_audit_total=int(a_counts["filing_audit_total"]),
        filing_audit_correct=int(a_counts["filing_audit_correct"]),
        known_timing_violations=int(a_counts["known_timing_violations"]),
        peer_rivalry_reviewed=int(a_counts["peer_rivalry_reviewed"]),
        peer_rivalry_valid=int(a_counts["peer_rivalry_valid"]),
        blind_audit_D_tp=int(a_counts["blind_audit_D_tp"]),
        blind_audit_D_fp=int(a_counts["blind_audit_D_fp"]),
        blind_audit_C_tp=int(a_counts["blind_audit_C_tp"]),
        blind_audit_C_fp=int(a_counts["blind_audit_C_fp"]),
        dual_reader_D_pairs=a_counts.get("dual_reader_D_pairs"),
        dual_reader_C_pairs=a_counts.get("dual_reader_C_pairs"),
        validation_quarterly_gains_pp=[float(x) for x in val_q_gains],
        practical_threshold_pp=cfg.min_economically_meaningful_mae_reduction_pp,
        is_provisional_placeholder_audit=used_provisional_placeholders,
    )
    dec_path = save_pre_test_qc_decision(qc_dec, drive / "nlp_v2" / "pre_test_qc_decision.json")
    (drive / "nlp_v2" / "v2_locked_hyperparams.json").write_text(
        json.dumps(
            {
                "common_l2_penalty": hp.common_l2_penalty,
                "gbt_n_estimators": hp.gbt_n_estimators,
                "active_interactions": list(qc_dec.active_interactions),
                "validation_audit": hp.validation_audit,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("[v2-qc-gates] Signed Pre-Test QC Gate Decision ->", dec_path)


def cmd_run_v2_sealed_eval(args: argparse.Namespace) -> None:
    from dataclasses import asdict
    import pandas as pd
    from earnings_readthrough.eval.qc_gates import (
        assert_sealed_eval_authorized,
        load_pre_test_qc_decision,
        mask_unsealed_language_outputs_for_gate3_halt,
    )
    from earnings_readthrough.eval.stress_tests import (
        extract_f5_wins_and_failures_casebook,
        run_v2_predetermined_challenges,
    )
    from earnings_readthrough.ingest.panel_assembler import assemble_point_in_time_panel_tables
    from earnings_readthrough.models.revision_ladder import (
        attach_v2_attribution_signals_to_panel,
        run_quarterly_revision_ladder,
    )

    cfg = load_protocol(args.config)
    drive = Path(args.drive_dir or cfg.storage.colab_drive_dir)
    panel_dir = drive / "panel"
    qc_path = drive / "nlp_v2" / "pre_test_qc_decision.json"
    hp_path = drive / "nlp_v2" / "v2_locked_hyperparams.json"
    if not qc_path.exists() or not hp_path.exists():
        raise FileNotFoundError("Run `evaluate-v2-qc-gates` and lock `pre_test_qc_decision.json` before unsealing test!")

    qc_dec = load_pre_test_qc_decision(qc_path, verify_sha256=True)
    auth_mode = assert_sealed_eval_authorized(qc_dec)
    hp_raw = json.loads(hp_path.read_text(encoding="utf-8"))

    u_rows = pd.read_parquet(panel_dir / "universe_quarters.parquet").to_dict("records")
    r_rows = pd.read_parquet(panel_dir / "releases_8k_parsed.parquet").to_dict("records")
    i1_rows = pd.read_parquet(panel_dir / "item1_10k_corpus.parquet").to_dict("records")

    tables_obj = assemble_point_in_time_panel_tables(
        u_rows,
        r_rows,
        i1_rows,
        cfg,
        clock_mode=cfg.clock.primary_clock_mode,
        allow_staggered_bellwethers=cfg.clock.allow_staggered_bellwethers_in_primary,
    )
    rehydrated = rehydrate_panel_rows_from_tables(tables_obj.target_rows, tables_obj.peer_edges)
    v2_nlp = _load_v2_nlp_map(drive, r_rows)
    enriched = attach_v2_attribution_signals_to_panel(rehydrated, v2_nlp)

    scored, diag = run_quarterly_revision_ladder(
        enriched,
        common_l2_penalty=float(hp_raw["common_l2_penalty"]),
        gbt_n_estimators=int(hp_raw["gbt_n_estimators"]),
        huber_delta_pp=cfg.models.huber_delta,
        winsorize_quantiles=cfg.models.winsorize_quantiles,
        active_interactions=qc_dec.active_interactions,
    )
    diag["protocol_id"] = cfg.protocol_id
    diag["sealed_authorization_mode"] = auth_mode
    diag["validation_tuning_audit"] = hp_raw.get("validation_audit", {})

    if auth_mode == "numerical_and_extraction_only":
        # Proposal Page 9: "If D fails, report extraction and numerical results only."
        scored, diag = mask_unsealed_language_outputs_for_gate3_halt(scored, diag)
        v2_models: tuple[str, ...] = ("z", "p", "o", "n", "n_gbt")
        bmk_key = "n"
    else:
        v2_models = ("z", "p", "o", "n", "n_gbt", "a", "g_capacity", "g_dict", "g")
        bmk_key = "a"

    summary_tables = {
        "v2_validation_2020_2021": evaluate_model_ladder(
            filter_evaluation_slice(scored, ("validation",), True), model_keys=v2_models, benchmark_key=bmk_key
        ),
        "v2_sealed_historical_test_2022_2025": evaluate_model_ladder(
            filter_evaluation_slice(scored, ("historical_test",), True), model_keys=v2_models, benchmark_key=bmk_key
        ),
        "v2_prospective_2026": evaluate_model_ladder(
            filter_evaluation_slice(scored, ("prospective_post_cutoff_holdout",), True),
            model_keys=v2_models,
            benchmark_key=bmk_key,
        ),
    }

    if auth_mode == "numerical_and_extraction_only":
        challenges: dict[str, Any] = {
            "status": "language_claims_halted_by_pre_test_qc_gate3_report_numerical_and_extraction_only"
        }
        casebook: dict[str, Any] = {
            "comparison_mode": "withheld_by_qc_gate3_numerical_only",
            "top_wins_g_over_a": [],
            "top_failures_g_worse_than_a": [],
        }
    else:
        challenges = run_v2_predetermined_challenges(
            scored,
            eval_splits=("historical_test",),
            n_permutations=args.permutations,
            common_l2_penalty=float(hp_raw["common_l2_penalty"]),
            huber_delta_pp=cfg.models.huber_delta,
            winsorize_quantiles=cfg.models.winsorize_quantiles,
            active_interactions=qc_dec.active_interactions,
            h2_enabled_by_qc=qc_dec.h2_competition_test_enabled,
        )
        casebook = extract_f5_wins_and_failures_casebook(scored, ("historical_test",), top_k=25)

    zip_p = export_results_bundle(
        scored_rows=scored,
        summary_tables=summary_tables,
        model_diagnostics=diag,
        falsification_report=challenges,
        casebook=casebook,
        out_dir=drive / "results_v2_sealed",
        bundle_zip_name="v2_results_bundle.zip",
        cohort_flow_ledger={
            "cohort_flow_summary": tables_obj.cohort_flow_summary,
            "graph_diagnostics": tables_obj.graph_diagnostics,
            "attrition_ledger_count": len(tables_obj.attrition_ledger),
        },
        pre_test_qc_decision=asdict(qc_dec),
        h2_directional_slopes=challenges.get("h2_directional_transfer_slopes"),
        include_interactive_inspector=True,
        config_path=args.config,
    )
    print("[v2-sealed-eval] Exported complete V2 bundle (Figures 1-5 + Interactive HTML Inspector) ->", zip_p)


def cmd_archive_prospective_forecasts(args: argparse.Namespace) -> None:
    from datetime import datetime, timezone
    import hashlib
    import pandas as pd
    from earnings_readthrough.eval.bundle_exporter import build_reproducibility_manifest
    from earnings_readthrough.pit_clock import parse_iso_et

    cfg = load_protocol(args.config)
    drive = Path(args.drive_dir or cfg.storage.colab_drive_dir)
    csv_p = drive / "results_v2_sealed" / "panel_predictions.csv"
    if not csv_p.exists():
        raise FileNotFoundError(f"{csv_p} not found; generate predictions before archiving prospective manifest.")

    now_utc = datetime.now(timezone.utc)
    now_iso = now_utc.isoformat()
    rows = pd.read_csv(csv_p).to_dict("records")
    prospective: list[dict[str, Any]] = []
    n_pre_reveal = 0

    def _clean_val(v: Any) -> Any:
        if isinstance(v, float) and math.isnan(v):
            return None
        return v

    for r in rows:
        if str(r.get("split_name")) == "prospective_post_cutoff_holdout":
            rev_raw = _clean_val(r.get("target_earliest_reveal_et"))
            pre_reveal = True
            if rev_raw:
                try:
                    rev_dt = parse_iso_et(str(rev_raw))
                    pre_reveal = now_utc < rev_dt.astimezone(timezone.utc)
                except Exception:
                    pre_reveal = False
            if pre_reveal:
                n_pre_reveal += 1
            prospective.append(
                {
                    "row_id": _clean_val(r.get("row_id")),
                    "cik": _clean_val(r.get("cik")),
                    "ticker": _clean_val(r.get("ticker")),
                    "sic": _clean_val(r.get("sic")),
                    "calendar_quarter": _clean_val(r.get("calendar_quarter")),
                    "primary_source_cik": _clean_val(r.get("primary_source_cik")),
                    "primary_source_ticker": _clean_val(r.get("primary_source_ticker")),
                    "primary_source_8k_accession": _clean_val(r.get("primary_source_8k_accession")),
                    "primary_source_ex99_sha256": _clean_val(r.get("primary_source_ex99_sha256")),
                    "primary_source_available_et": _clean_val(r.get("primary_source_available_et")),
                    "forecast_tau_et": _clean_val(r.get("forecast_tau_et")),
                    "target_earliest_reveal_et": rev_raw,
                    "archived_before_target_reveal": pre_reveal,
                    "b_target_pp": _clean_val(r.get("b_target_pp")),
                    "primary_source_surprise_pp": _clean_val(r.get("primary_source_surprise_pp")),
                    "source_D_score": _clean_val(r.get("source_D_score")),
                    "source_C_score": _clean_val(r.get("source_C_score")),
                    "source_F_score": _clean_val(r.get("source_F_score")),
                    "pred_p_pp": _clean_val(r.get("pred_p_pp")),
                    "pred_o_pp": _clean_val(r.get("pred_o_pp")),
                    "pred_n_pp": _clean_val(r.get("pred_n_pp")),
                    "pred_n_gbt_pp": _clean_val(r.get("pred_n_gbt_pp")),
                    "pred_a_pp": _clean_val(r.get("pred_a_pp")),
                    "pred_g_capacity_pp": _clean_val(r.get("pred_g_capacity_pp")),
                    "pred_g_dict_pp": _clean_val(r.get("pred_g_dict_pp")),
                    "pred_g_pp": _clean_val(r.get("pred_g_pp")),
                }
            )
    repro = build_reproducibility_manifest({"protocol_id": cfg.protocol_id}, config_path=args.config)
    canonical = json.dumps(prospective, sort_keys=True)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    manifest = {
        "protocol_id": cfg.protocol_id,
        "protocol_config_sha256": repro.get("protocol_config_sha256"),
        "git_commit_sha": (repro.get("source_control") or {}).get("git_commit_sha"),
        "archived_at_utc": now_iso,
        "n_forecasts": len(prospective),
        "n_strictly_pre_reveal_forecasts": n_pre_reveal,
        "forecasts_sha256": digest,
        "forecasts": prospective,
    }
    out_p = drive / "results_v2_sealed" / "prospective_dated_forecasts_manifest.json"
    out_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[prospective-archive] Froze {len(prospective)} dated forecasts (SHA-256={digest[:16]}...) -> {out_p}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Colab + Google Drive Pipeline Orchestrator (V1 & V2)")
    p.add_argument("--config", type=str, default=str(_default_config_path()))
    p.add_argument("--drive-dir", type=str, default=None)
    p.add_argument("--scratch-dir", type=str, default=None)
    p.add_argument(
        "--start-year",
        type=int,
        default=None,
        help="Override panel start year (defaults to `storage.default_start_year` in config: 2011 for V2, 2016 for V1).",
    )
    p.add_argument("--user-agent", type=str, default=DEFAULT_USER_AGENT)
    p.add_argument("--teacher-model", type=str, default=None)
    p.add_argument("--permutations", type=int, default=1000)
    p.add_argument("--audit-max-firms", type=int, default=80)
    p.add_argument(
        "--allow-provisional-placeholder-audits",
        action="store_true",
        help="Allow development dry-run of evaluate-v2-qc-gates without completed human audits (never authorizes unsealing test).",
    )

    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest-panel")
    sub.add_parser("fetch-filings")
    sub.add_parser("run-baselines")
    sub.add_parser("run-teacher")
    sub.add_parser("run-student")
    sub.add_parser("run-lookahead-audit")
    sub.add_parser("run-full-eval")
    # Protocol V2 subcommands
    sub.add_parser("export-v2-annotations")
    sub.add_parser("train-v2-window-encoder")
    sub.add_parser("evaluate-v2-qc-gates")
    sub.add_parser("run-v2-sealed-eval")
    sub.add_parser("archive-prospective-forecasts")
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
        "run-lookahead-audit": cmd_run_lookahead_audit,
        "run-full-eval": cmd_run_full_eval,
        "export-v2-annotations": cmd_export_v2_annotations,
        "train-v2-window-encoder": cmd_train_v2_window_encoder,
        "evaluate-v2-qc-gates": cmd_evaluate_v2_qc_gates,
        "run-v2-sealed-eval": cmd_run_v2_sealed_eval,
        "archive-prospective-forecasts": cmd_archive_prospective_forecasts,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
