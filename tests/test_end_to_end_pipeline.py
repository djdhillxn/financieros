"""End-to-end local integration & unit tests across all ingestion, graph, model, and placebo modules.

Runs in < 0.2s in zero-dependency Python 3.11+ on MacBook while exercising the exact code paths
used by Google Colab (`item1_parser`, `bulk_panel`, `tnic_pit`, `panel_assembler`, `baselines`,
`nullspace`, `transfer`, `sentiment_lm`, `teacher_vllm`, `metrics`, `stress_tests`, `bundle_exporter`).
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
import random
import tempfile
import unittest
import zipfile

from earnings_readthrough.config import load_protocol
from earnings_readthrough.eval.bundle_exporter import export_results_bundle
from earnings_readthrough.eval.metrics import (
    compute_directional_revision_metrics,
    evaluate_model_ladder,
    filter_evaluation_slice,
)
from earnings_readthrough.eval.stress_tests import (
    extract_f5_wins_and_failures_casebook,
    run_f1_explanation_shuffle_placebo,
    run_f2_wrong_sector_peer_placebo,
    run_f3_sector_and_regime_stability,
    run_f4_peer_arrival_progression,
    run_f6_lookahead_and_regime_audit,
)
from earnings_readthrough.graph.tnic_pit import (
    build_pit_competitor_graph,
    compute_tnic_similarity_hhi,
)
from earnings_readthrough.ingest.bulk_panel import merge_submission_filings
from earnings_readthrough.ingest.item1_parser import (
    extract_10k_item1_from_html,
    split_item1_into_paragraphs,
)
from earnings_readthrough.ingest.panel_assembler import (
    assemble_both_canonical_clocks,
    assemble_point_in_time_panel,
    assemble_point_in_time_panel_tables,
    flatten_panel_rows_to_tables,
    monthly_pit_graph_cutoff,
    rehydrate_panel_rows_from_tables,
)
from earnings_readthrough.models.baselines import (
    run_expanding_window_baselines,
    tune_baseline_hyperparameters_on_validation,
)
from earnings_readthrough.models.nullspace import NullSpaceProjector
from earnings_readthrough.models.transfer import (
    attach_nlp_signals_to_panel,
    extract_embeddings_by_accession,
    run_expanding_window_transfer_models,
    tune_transfer_hyperparameters_on_validation,
)
from earnings_readthrough.nlp.dictionary_deacs import score_dictionary_deacs_channels
from earnings_readthrough.nlp.sentiment_lm import score_loughran_mcdonald_sentiment
from earnings_readthrough.nlp.student_chronobert import (
    build_length_sorted_batch_indices,
    compute_calibrated_channel_scores,
    compute_per_channel_class_weights,
)
from earnings_readthrough.nlp.teacher_vllm import (
    build_deacs_guided_json_schema,
    parse_and_verify_teacher_json,
    prepare_teacher_input_text,
)


class EndToEndPipelineTests(unittest.TestCase):
    def test_item1_extractor_skips_toc_and_splits_paragraphs(self) -> None:
        body_prose = " ".join(
            ["We design semiconductor microprocessors, GPUs, and data-center accelerators for cloud servers."]
            * 35
        )
        html_10k = f"""
        <html><body>
        <p>TABLE OF CONTENTS</p>
        <p>Item 1. Business ...... 3</p>
        <p>Item 1A. Risk Factors ...... 14</p>
        <div>PART I</div>
        <div>Item 1. Business</div>
        <p>{body_prose}</p>
        <div>Item 1A. Risk Factors</div>
        <p>Semiconductor demand is cyclical.</p>
        </body></html>
        """
        extracted = extract_10k_item1_from_html(html_10k, min_chars=800)
        self.assertIsNotNone(extracted)
        assert extracted is not None
        self.assertIn("microprocessors", extracted)
        self.assertNotIn("Semiconductor demand is cyclical", extracted)

        paras = split_item1_into_paragraphs(extracted, min_words=20)
        self.assertGreaterEqual(len(paras), 1)

    def test_merge_submission_filings_includes_overflow_pages(self) -> None:
        main_sub = {
            "filings": {
                "recent": {
                    "form": ["8-K"],
                    "accessionNumber": ["0001-24-000010"],
                    "filingDate": ["2024-07-11"],
                    "acceptanceDateTime": ["2024-07-11T10:30:00.000Z"],
                    "reportDate": ["2024-07-11"],
                    "primaryDocument": ["d8k.htm"],
                    "items": [["2.02", "9.01"]],
                }
            }
        }
        overflow = [
            {
                "form": ["10-K"],
                "accessionNumber": ["0001-17-000002"],
                "filingDate": ["2017-02-15"],
                "acceptanceDateTime": ["2017-02-15T21:00:00.000Z"],
                "reportDate": ["2016-12-31"],
                "primaryDocument": ["d10k.htm"],
                "items": [[]],
            }
        ]
        merged = merge_submission_filings(main_sub, overflow, min_filing_year=2015)
        self.assertEqual([m["accessionNumber"] for m in merged], ["0001-17-000002", "0001-24-000010"])

    def test_pit_competitor_graph_links_true_product_rivals_without_future_leakage(self) -> None:
        airline_txt = ("passenger airline flights aircraft cabin airport loyalty aviation fuel cargo " * 25)
        chip_txt = ("semiconductor wafer silicon transistor microprocessor foundry analog circuit " * 25)
        item1_rows = [
            {"cik": "0001", "filing_date": "2024-02-10", "item1_text": airline_txt + "transatlantic hub"},
            {"cik": "0002", "filing_date": "2024-02-15", "item1_text": airline_txt + "international hub"},
            {"cik": "0003", "filing_date": "2024-02-12", "item1_text": chip_txt + "automotive analog"},
            {"cik": "0004", "filing_date": "2024-02-18", "item1_text": chip_txt + "industrial analog"},
            # Future 2025 10-K must be ignored when as_of_date = 2024-06-30!
            {"cik": "0005", "filing_date": "2025-02-20", "item1_text": airline_txt + "future airline"},
        ]
        sics = {"0001": 4512, "0002": 4512, "0003": 3674, "0004": 3674, "0005": 4512}
        snap = build_pit_competitor_graph(item1_rows, sics, as_of_date=date(2024, 6, 30), top_k=3)
        self.assertEqual(snap.active_firms, 4)
        self.assertNotIn("0005", snap.peers_by_target)
        peers_1 = [e.peer_cik for e in snap.peers_by_target["0001"]]
        self.assertIn("0002", peers_1)
        self.assertNotIn("0003", peers_1)

    def test_nullspace_projector_achieves_machine_orthogonality(self) -> None:
        rng = random.Random(7)
        embs = [[rng.gauss(0, 1) for _ in range(16)] for _ in range(45)]
        nuis = [[1.0 if i % 2 == 0 else 0.0, rng.uniform(-1, 1)] for i in range(45)]
        targets = [0.5 * embs[i][3] - 0.4 * embs[i][7] + rng.gauss(0, 0.05) for i in range(45)]

        proj = NullSpaceProjector(n_pls_directions=3).fit(embs, nuis, targets)
        for e in embs[:10]:
            h_perp = proj.project_one(e)
            self.assertLess(proj.max_nuisance_inner_product(h_perp), 1e-10)
        coords = proj.extract_nullspace_pls_scores(embs[0])
        self.assertEqual(len(coords), 3)

    def test_teacher_quote_verification_and_sentiment_and_calibration(self) -> None:
        src = "Peak summer travel demand remains strong across hubs, while market share shift among road warriors accelerated."
        prep = prepare_teacher_input_text(src, entity_name="United Airlines, Inc.", ticker="UAL")
        raw_llm = """```json
        {
          "channels": {
            "c1_shared_end_market_demand": {"direction": 1, "prominence": 0.85, "evidence_quote": "Peak summer travel demand remains strong"},
            "c3_competitive_share_shift": {"direction": 1, "prominence": 0.9, "evidence_quote": "Fabricated quote not in document"}
          }
        }
        ```"""
        verified = parse_and_verify_teacher_json(raw_llm, prep, cik="0002", accession="acc2")
        self.assertTrue(verified["teacher_json_valid"])
        self.assertEqual(verified["c1_shared_end_market_demand_dir"], 1)
        self.assertEqual(verified["c3_competitive_share_shift_dir"], 0)
        self.assertEqual(verified["rejected_unfaithful_spans"], 1)

        sent = score_loughran_mcdonald_sentiment("Strong growth and exceptional momentum offset minor headwinds.")
        self.assertGreater(sent["lm_net_sentiment"], 0.0)

        cal_scores = compute_calibrated_channel_scores([[0.05, 0.80, 0.15], [0.10, 0.10, 0.80]], [0.9, 0.8])
        self.assertEqual(cal_scores[0], 0.0)  # Abstained (1 - 0.80 = 0.20 < 0.35)
        self.assertGreater(cal_scores[1], 0.5)

    def test_full_synthetic_pipeline_m5_beats_m3_on_directional_spillovers(self) -> None:
        """Simulate 14 quarters across 2 product clusters where half of peer shocks are shared demand (+)
        and half are competitive share capture (-); verify M5 beats M3 and beats shuffled explanations!
        """
        root = Path(__file__).resolve().parents[1]
        cfg = load_protocol(root / "configs" / "protocol_v1.toml")
        rng = random.Random(2026)

        # Two rival pairs: Airlines (0001 -> 0002) and Semis (0003 -> 0004)
        firms = [
            ("0001", "AIR1", 4512, "airlines_transport", "passenger airline aircraft aviation cabin carrier " * 25),
            ("0002", "AIR2", 4512, "airlines_transport", "passenger airline aircraft aviation cabin carrier " * 25),
            ("0003", "CHP1", 3674, "semis_hardware", "semiconductor silicon wafer chip transistor foundry " * 25),
            ("0004", "CHP2", 3674, "semis_hardware", "semiconductor silicon wafer chip transistor foundry " * 25),
        ]
        item1_rows = [
            {"cik": cik, "filing_date": "2019-02-01", "item1_text": txt} for cik, _, _, _, txt in firms
        ]

        # Generate 32 quarterly periods from 2017Q1 through 2024Q4 (spanning train, validation, historical_test)
        q_ends = [
            date(yr, m, 30 if m in (6, 9) else (31 if m in (3, 12) else 28))
            for yr in range(2017, 2025)
            for m in (3, 6, 9, 12)
        ]

        universe_rows = []
        release_rows = []
        nlp_map = {}

        for q_idx, pe in enumerate(q_ends):
            split_name = cfg.splits.assign_split(pe)
            for pair_idx in (0, 1):
                early = firms[pair_idx * 2]
                late = firms[pair_idx * 2 + 1]

                # Alternate between shared-demand shock (+0.75 transfer) and competitive share-steal (-0.75 transfer)
                is_competitive = ((q_idx + pair_idx) % 2 == 1)
                peer_shock = rng.choice([-8.0, -5.0, 5.0, 8.0])
                base_growth = 5.0
                early_yoy = base_growth + peer_shock
                transfer_mult = -0.75 if is_competitive else 0.75
                late_yoy = base_growth + transfer_mult * peer_shock + rng.gauss(0, 0.4)

                for is_late, f_info, yoy_val in ((False, early, early_yoy), (True, late, late_yoy)):
                    cik, tkr, sic, sec, _ = f_info
                    lag_days = 24 if is_late else 12
                    f_dt = pe + timedelta(days=lag_days)
                    accn = f"{cik}-{pe.isoformat()}"
                    universe_rows.append(
                        {
                            "cik": cik,
                            "ticker": tkr,
                            "entity_name": tkr,
                            "sic": sic,
                            "sector": sec,
                            "period_start": (pe - timedelta(days=90)).isoformat(),
                            "period_end": pe.isoformat(),
                            "duration_days": 90,
                            "fiscal_quarter_hint": f"Q{(pe.month - 1)//3 + 1}",
                            "split_name": split_name,
                            "trailing_4q_revenue_usd_pit": 2_000_000_000.0,
                            "xbrl_revenue_usd": 500_000_000.0,
                            "xbrl_prior_year_usd": 470_000_000.0,
                            "xbrl_yoy_growth_pp": yoy_val,
                            "xbrl_first_filed_date": f_dt.isoformat(),
                            "xbrl_source_form": "10-Q",
                            "xbrl_source_accn": accn,
                            "xbrl_concept": "Revenues",
                            "xbrl_derivation": "standalone_3m",
                            "eight_k_accession": accn,
                            "eight_k_filing_date": f_dt.isoformat(),
                            "eight_k_acceptance_et": f"{f_dt.isoformat()}T08:00:00-04:00",
                            "eight_k_report_date": f_dt.isoformat(),
                            "eight_k_primary_doc": "8k.htm",
                            "prelim_8k_date": None,
                            "ten_qk_filing_date": f_dt.isoformat(),
                            "ten_qk_acceptance_et": f"{f_dt.isoformat()}T17:00:00-04:00",
                            "latest_10k_accession_pit": f"10k-{cik}",
                            "latest_10k_filing_date_pit": "2019-02-01",
                        }
                    )
                    release_rows.append(
                        {
                            "accession_number": accn,
                            "filing_date": f_dt.isoformat(),
                            "item202_issue_date": f_dt.isoformat(),
                            "ex99_dateline_date": f_dt.isoformat(),
                            "ex99_table_revenue_usd": 500_000_000.0,
                            "ex99_table_yoy_pp": yoy_val,
                            "organic_or_cc_growth_pp": None,
                            "guidance_midpoint": None,
                            "guidance_low": None,
                            "guidance_high": None,
                            "guidance_unit": None,
                        }
                    )
                    s_dir = 1.0 if peer_shock > 0 else -1.0
                    deacs = [0.0] * 7
                    if is_competitive:
                        deacs[2] = 0.9 * s_dir  # c3 competitive share shift
                    else:
                        deacs[0] = 0.9 * s_dir  # c1 shared market demand
                    nlp_map[accn] = {
                        "lm_net_sentiment": 0.5 * s_dir,
                        "lm_unc_pct": 0.2,
                        "student_tone": 0.5 * s_dir,
                        **{f"stu_{c}_score": deacs[idx] for idx, c in enumerate(cfg.deacs_channels)},
                        "release_embedding": [deacs[0], deacs[2], rng.gauss(0, 0.1), rng.gauss(0, 0.1)],
                        "driver_span_embedding": [1.0, 0.0, 0.0, 0.0],
                    }

        panel = assemble_point_in_time_panel(universe_rows, release_rows, item1_rows, cfg)
        self.assertGreater(len(panel), 20)

        base_scored, _ = run_expanding_window_baselines(panel, min_warmup_quarters=3, l2_spillover=1.0)
        enriched = attach_nlp_signals_to_panel(base_scored, nlp_map)
        all_scored, diag = run_expanding_window_transfer_models(
            enriched, l2_m4=1.0, l2_m5=0.5, l2_m6=1.0, n_nullspace_dims=2
        )

        eval_sl = filter_evaluation_slice(all_scored, ("validation", "historical_test"), require_announced_peer=True)
        rep = evaluate_model_ladder(eval_sl, benchmark_key="m3", n_boot=300)
        m3_mae = rep["models"]["m3"]["quarter_equal_mae_pp"]
        m5_mae = rep["models"]["m5"]["quarter_equal_mae_pp"]
        # Because half of shocks are positive contagion and half are negative competitive theft,
        # explanation-blind M3 cancels out near ~3.5-4.0 pp MAE while explanation-aware M5 drops MAE sharply!
        self.assertLess(m5_mae, m3_mae - 1.0)

        f1 = run_f1_explanation_shuffle_placebo(
            enriched, ("validation", "historical_test"), n_permutations=25, l2_m5=0.5
        )
        self.assertGreater(f1["actual_m5_vs_m3_gain_pp"], f1["shuffled_null_mean_gain_pp"])
        _ = run_f2_wrong_sector_peer_placebo(enriched, ("validation", "historical_test"), l2_m5=0.5)
        _ = run_f4_peer_arrival_progression(all_scored, ("validation", "historical_test"))
        cb = extract_f5_wins_and_failures_casebook(all_scored, ("validation", "historical_test"), top_k=5)
        self.assertGreater(len(cb["top_wins_m5_over_m3"]), 0)

        with tempfile.TemporaryDirectory() as tmpd:
            zpath = export_results_bundle(all_scored, {"historical_test_all_actionable": rep}, diag, f1, cb, tmpd)
            self.assertTrue(zpath.exists())
            with zipfile.ZipFile(zpath, "r") as zf:
                self.assertIn("summary_tables.json", zf.namelist())
                self.assertIn("panel_predictions.csv", zf.namelist())

        # Verify embedding-free peer edge mode produces identical M4/M5/M6 predictions with zero embedding bloat
        emb_lookup = extract_embeddings_by_accession(nlp_map)
        lean_enriched = attach_nlp_signals_to_panel(
            base_scored, nlp_map, include_embeddings_in_peer_dicts=False
        )
        for r in lean_enriched:
            for p in r["announced_peers"]:
                self.assertNotIn("release_embedding", p)
        lean_scored, _ = run_expanding_window_transfer_models(
            lean_enriched,
            l2_m4=1.0,
            l2_m5=0.5,
            l2_m6=1.0,
            n_nullspace_dims=2,
            embeddings_by_accession=emb_lookup,
        )
        self.assertEqual(
            [r["pred_m6_pp"] for r in all_scored],
            [r["pred_m6_pp"] for r in lean_scored],
        )

    def test_phase_b_monthly_pit_graph_blocks_august_10k_from_july31_target_and_hhi(self) -> None:
        """Certify July-31 off-cycle targets never see August/September 10-Ks in the same cal_q,
        52/53-week off-end dates clamp strictly <= period_end, and TNIC HHI is monotone.
        """
        root = Path(__file__).resolve().parents[1]
        cfg = load_protocol(root / "configs" / "protocol_v1.toml")

        # 1) 52/53-week off-end cutoff clamping invariants (always <= period_end)
        self.assertEqual(monthly_pit_graph_cutoff(date(2024, 7, 31)), date(2024, 7, 31))
        self.assertEqual(monthly_pit_graph_cutoff(date(2024, 6, 28)), date(2024, 6, 25))
        self.assertEqual(monthly_pit_graph_cutoff(date(2024, 8, 3)), date(2024, 7, 31))
        self.assertEqual(monthly_pit_graph_cutoff(date(2025, 1, 3)), date(2024, 12, 31))

        # 2) HHI concentration monotonicity: 0 rivals (1.0) > 1 rival > 5 rivals
        hhi_0 = compute_tnic_similarity_hhi([])
        hhi_1 = compute_tnic_similarity_hhi([0.6])
        hhi_5 = compute_tnic_similarity_hhi([0.6, 0.6, 0.6, 0.6, 0.6])
        self.assertEqual(hhi_0, 1.0)
        self.assertGreater(hhi_0, hhi_1)
        self.assertGreater(hhi_1, hhi_5)

        # 3) Build an off-cycle July-31 target ("0010"), a Sept-30 target ("0020"), an existing
        #    June-30/July-31 peer ("0011"), and a newly filing rival ("0099") whose FIRST 10-K is
        #    filed on 2024-08-15 (AFTER July 31, BEFORE Sept 30!).
        sw_txt = "enterprise cloud observability software SaaS telemetry kubernetes monitoring " * 25
        other_txt = "passenger airline aircraft aviation cabin carrier airport flights fuel " * 25
        item1_rows = [
            {"cik": "0010", "filing_date": "2024-03-01", "item1_text": sw_txt},
            {"cik": "0011", "filing_date": "2024-03-01", "item1_text": sw_txt},
            {"cik": "0020", "filing_date": "2024-03-01", "item1_text": sw_txt},
            {"cik": "0030", "filing_date": "2024-03-01", "item1_text": other_txt},
            # Rival 0099 files its 10-K on August 15, 2024!
            {"cik": "0099", "filing_date": "2024-08-15", "item1_text": sw_txt},
        ]

        def _make_firm_history(cik: str, tkr: str, sic: int, sec: str, q_month_ends: list[date], lag_d: int):
            u_out, r_out = [], []
            for idx, pe in enumerate(q_month_ends):
                f_dt = pe + timedelta(days=lag_d)
                accn = f"{cik}-{pe.isoformat()}"
                yoy = 10.0 + idx
                u_out.append(
                    {
                        "cik": cik,
                        "ticker": tkr,
                        "entity_name": tkr,
                        "sic": sic,
                        "sector": sec,
                        "period_start": (pe - timedelta(days=90)).isoformat(),
                        "period_end": pe.isoformat(),
                        "duration_days": 90,
                        "fiscal_quarter_hint": "Q2",
                        "split_name": cfg.splits.assign_split(pe),
                        "trailing_4q_revenue_usd_pit": 1_500_000_000.0,
                        "xbrl_revenue_usd": 400_000_000.0,
                        "xbrl_prior_year_usd": 360_000_000.0,
                        "xbrl_yoy_growth_pp": yoy,
                        "xbrl_first_filed_date": f_dt.isoformat(),
                        "xbrl_source_form": "10-Q",
                        "xbrl_source_accn": accn,
                        "xbrl_concept": "Revenues",
                        "xbrl_derivation": "standalone_3m",
                        "eight_k_accession": accn,
                        "eight_k_filing_date": f_dt.isoformat(),
                        "eight_k_acceptance_et": f"{f_dt.isoformat()}T08:00:00-04:00",
                        "eight_k_report_date": f_dt.isoformat(),
                        "eight_k_primary_doc": "8k.htm",
                        "prelim_8k_date": None,
                        "ten_qk_filing_date": f_dt.isoformat(),
                        "ten_qk_acceptance_et": f"{f_dt.isoformat()}T17:00:00-04:00",
                        "latest_10k_accession_pit": f"10k-{cik}",
                        "latest_10k_filing_date_pit": "2024-03-01",
                    }
                )
                r_out.append(
                    {
                        "accession_number": accn,
                        "filing_date": f_dt.isoformat(),
                        "item202_issue_date": f_dt.isoformat(),
                        "ex99_dateline_date": f_dt.isoformat(),
                        "ex99_table_revenue_usd": 400_000_000.0,
                        "ex99_table_yoy_pp": yoy,
                        "organic_or_cc_growth_pp": None,
                        "guidance_midpoint": None,
                        "guidance_low": None,
                        "guidance_high": None,
                        "guidance_unit": None,
                    }
                )
            return u_out, r_out

        jul_q_ends = [
            date(2023, 4, 30),
            date(2023, 7, 31),
            date(2023, 10, 31),
            date(2024, 1, 31),
            date(2024, 4, 30),
            date(2024, 7, 31),
        ]
        sep_q_ends = [
            date(2023, 6, 30),
            date(2023, 9, 30),
            date(2023, 12, 31),
            date(2024, 3, 31),
            date(2024, 6, 30),
            date(2024, 9, 30),
        ]

        u_all, r_all = [], []
        # 0010 (July-31 target, reports +28d = Aug 28); 0099 (July-31 & Sept-30 peer, reports +18d = Aug 18 & Oct 18, DIFFERENT SIC 3577 so ONLY linkable via 10-K TNIC!)
        for u_part, r_part in (
            _make_firm_history("0010", "CRM1", 7372, "enterprise_software", jul_q_ends, lag_d=28),
            _make_firm_history("0011", "MSFT1", 7372, "enterprise_software", sep_q_ends, lag_d=25),
            _make_firm_history("0020", "NOW1", 7372, "enterprise_software", sep_q_ends, lag_d=26),
            _make_firm_history("0099", "NEW1", 3577, "semis_hardware", [date(2024, 7, 31), date(2024, 9, 30)], lag_d=18),
        ):
            u_all.extend(u_part)
            r_all.extend(r_part)

        # Test A: Staggered bellwethers ENABLED -> June-30 MSFT1 (2024-06-30, reported July 25) pairs with July-31 CRM1 (2024-07-31, reported Aug 28),
        #         WHILE Aug-15 10-K filer NEW1 ("0099") is BLOCKED from July-31 CRM1's TNIC graph (as_of=2024-07-31)
        #         yet INCLUDED in Sept-30 NOW1's TNIC graph (as_of=2024-09-30)!
        clocks = assemble_both_canonical_clocks(u_all, r_all, item1_rows, cfg, allow_staggered_bellwethers=True)
        p_pre3 = clocks["pre_target_3d"]
        p_fp1 = clocks["first_peer_plus_1d"]

        crm_jul = [
            r for r in rehydrate_panel_rows_from_tables(p_pre3.target_rows, p_pre3.peer_edges)
            if r["cik"] == "0010" and r["period_end"] == "2024-07-31"
        ][0]
        self.assertEqual(crm_jul["graph_as_of_date"], "2024-07-31")
        crm_peer_ciks = {p["peer_cik"] for p in crm_jul["announced_peers"]}
        self.assertNotIn("0099", crm_peer_ciks)  # Aug-15 10-K strictly blocked!
        self.assertIn("0011", crm_peer_ciks)  # June-30 staggered bellwether paired across cal_q!
        staggered_edge = [p for p in crm_jul["announced_peers"] if p["peer_cik"] == "0011"][0]
        self.assertEqual(staggered_edge["alignment_cohort"], "staggered_bellwether")
        self.assertEqual(staggered_edge["peer_period_end"], "2024-06-30")

        now_sep = [
            r for r in rehydrate_panel_rows_from_tables(p_pre3.target_rows, p_pre3.peer_edges)
            if r["cik"] == "0020" and r["period_end"] == "2024-09-30"
        ][0]
        self.assertEqual(now_sep["graph_as_of_date"], "2024-09-30")
        now_peer_ciks = {p["peer_cik"] for p in now_sep["announced_peers"]}
        self.assertIn("0099", now_peer_ciks)  # Sept-30 target legitimately sees Aug-15 10-K!

        # Test B: Staggered bellwethers DISABLED -> June-30 MSFT1 no longer pairs with July-31 CRM1
        strict_only = assemble_point_in_time_panel_tables(
            u_all, r_all, item1_rows, cfg, allow_staggered_bellwethers=False
        )
        self.assertEqual(strict_only.graph_diagnostics["staggered_bellwether_edges_count"], 0)

        # Test C: Under first_peer_plus_1d, 100% of rows satisfy forecast_tau_et < target_earliest_reveal_et
        #         and first-in-cluster reporters remain in target_rows to populate m1_lookup!
        self.assertEqual(len(p_fp1.target_rows), len(p_pre3.target_rows))
        for tr in p_fp1.target_rows:
            self.assertLess(tr["forecast_tau_et"][:10], tr["target_earliest_reveal_et"][:10])

        # Test D: Cross-month staggered peer resolves exact (peer_cik, "2024-06-30") M1 expectation in baselines.py
        rehydrated = rehydrate_panel_rows_from_tables(p_pre3.target_rows, p_pre3.peer_edges)
        scored_b, _ = run_expanding_window_baselines(rehydrated, min_warmup_quarters=1)
        msft_jun_row = [r for r in scored_b if r["cik"] == "0011" and r["period_end"] == "2024-06-30"][0]
        crm_jul_scored = [r for r in scored_b if r["cik"] == "0010" and r["period_end"] == "2024-07-31"][0]
        msft_edge_in_crm = [p for p in crm_jul_scored["announced_peers"] if p["peer_cik"] == "0011"][0]
        self.assertAlmostEqual(
            msft_edge_in_crm["peer_m1_expectation_pp"], msft_jun_row["pred_m1_pp"], places=4
        )

        # Test E: Lossless round-trip flatten <-> rehydrate with zero nested lists in flat tables
        t_flat, e_flat = flatten_panel_rows_to_tables(scored_b)
        for tr in t_flat:
            self.assertNotIn("announced_peers", tr)
        for ed in e_flat:
            self.assertNotIn("release_embedding", ed)
        roundtrip = rehydrate_panel_rows_from_tables(t_flat, e_flat)
        self.assertEqual(len(roundtrip), len(scored_b))
        self.assertEqual(roundtrip[0]["row_id"], scored_b[0]["row_id"])

    def test_phase_c_dictionary_deacs_student_class_weights_and_length_bucketing(self) -> None:
        # 1) Zero-LLM dictionary rule baseline detects signed channels & handles negation
        prose = (
            "Broad-based end-market demand and customer spending accelerated strongly across regions. "
            "However, component shortages in our supply chain created a temporary headwind. "
            "We did not gain market share in legacy hardware."
        )
        d_scores = score_dictionary_deacs_channels(prose)
        self.assertEqual(len(d_scores), 7)
        self.assertGreater(d_scores[0], 0.25)  # c1 shared demand > 0
        self.assertLess(d_scores[3], -0.20)  # c4 supply chain < 0
        self.assertLessEqual(d_scores[2], 0.0)  # negated "did not gain market share" <= 0

        # 2) Per-channel smoothed inverse-frequency class weights boost rare classes without exploding
        # Channel 0 balanced; Channel 2 (c3) 92% zero (label=1), 4% neg (0), 4% pos (2)
        labels = []
        for i in range(100):
            c0 = i % 3
            c2 = 0 if i < 4 else (2 if i < 8 else 1)
            labels.append([c0, 1, c2, 1, 1, 1, 1])
        ch_w = compute_per_channel_class_weights(labels, num_channels=7)
        self.assertEqual(len(ch_w), 7)
        self.assertAlmostEqual(sum(ch_w[2]) / 3.0, 1.0, places=3)
        self.assertGreater(ch_w[2][0], ch_w[2][1] * 2.0)  # rare -1 weighted > 2x majority 0
        self.assertGreater(ch_w[2][2], ch_w[2][1] * 2.0)  # rare +1 weighted > 2x majority 0

        # 3) Length-bucketed mini-batching covers 100% of indices without duplicates and cuts padding spread
        rng = random.Random(99)
        lengths = [rng.choice([400, 450, 900, 950, 1900, 2000]) for _ in range(96)]
        batches_shuf = build_length_sorted_batch_indices(lengths, batch_size=8, shuffle=True, seed=11)
        flat_ids = [i for b in batches_shuf for i in b]
        self.assertEqual(sorted(flat_ids), list(range(96)))
        avg_within_spread = sum(max(lengths[i] for i in b) - min(lengths[i] for i in b) for b in batches_shuf) / len(
            batches_shuf
        )
        naive_batches = [list(range(s, s + 8)) for s in range(0, 96, 8)]
        naive_spread = sum(max(lengths[i] for i in b) - min(lengths[i] for i in b) for b in naive_batches) / len(
            naive_batches
        )
        self.assertLess(avg_within_spread, naive_spread * 0.5)

        batches_eval = build_length_sorted_batch_indices(lengths, batch_size=8, shuffle=False)
        eval_lens = [lengths[i] for b in batches_eval for i in b]
        self.assertEqual(eval_lens, sorted(eval_lens, reverse=True))

        # 4) Guided JSON schema covers all 7 DEACS channels
        schema = build_deacs_guided_json_schema()
        self.assertEqual(len(schema["properties"]["channels"]["properties"]), 7)

    def test_phase_c_validation_locked_tuning_holdout_immunity_and_9_model_hierarchy_signs(self) -> None:
        """Prove validation tuning is 100% immune to 2024/2025 holdout mutations, verify the 9-model
        ladder (M0 -> M5_dict -> M5_core -> M5_full -> M6), and check learned economic signs (+/-/damp).
        """
        import copy

        root = Path(__file__).resolve().parents[1]
        cfg = load_protocol(root / "configs" / "protocol_v1.toml")
        rng = random.Random(2027)

        firms = [
            ("0001", "AIR1", 4512, "airlines_transport", "passenger airline aircraft aviation cabin carrier " * 25),
            ("0002", "AIR2", 4512, "airlines_transport", "passenger airline aircraft aviation cabin carrier " * 25),
            ("0003", "CHP1", 3674, "semis_hardware", "semiconductor silicon wafer chip transistor foundry " * 25),
            ("0004", "CHP2", 3674, "semis_hardware", "semiconductor silicon wafer chip transistor foundry " * 25),
        ]
        item1_rows = [{"cik": cik, "filing_date": "2016-02-01", "item1_text": txt} for cik, _, _, _, txt in firms]

        q_ends = [
            date(yr, m, 30 if m in (6, 9) else 31)
            for yr in range(2017, 2026)
            for m in (3, 6, 9, 12)
            if not (yr == 2025 and m == 12)
        ]

        universe_rows, release_rows, nlp_map = [], [], {}
        for q_idx, pe in enumerate(q_ends):
            split_name = cfg.splits.assign_split(pe)
            for pair_idx in (0, 1):
                early = firms[pair_idx * 2]
                late = firms[pair_idx * 2 + 1]
                # Cycle across 3 economic regimes: 0=shared demand (+0.8), 1=competitive share (-0.8), 2=inorganic M&A (0.0)
                regime = (q_idx + pair_idx) % 3
                peer_shock = rng.choice([-9.0, -6.0, 6.0, 9.0])
                base_g = 5.0
                early_yoy = base_g + peer_shock
                if regime == 0:
                    late_yoy = base_g + 0.80 * peer_shock + rng.gauss(0, 0.3)
                elif regime == 1:
                    late_yoy = base_g - 0.80 * peer_shock + rng.gauss(0, 0.3)
                else:
                    late_yoy = base_g + 0.0 * peer_shock + rng.gauss(0, 0.3)

                for is_late, f_info, yoy_val in ((False, early, early_yoy), (True, late, late_yoy)):
                    cik, tkr, sic, sec, _ = f_info
                    f_dt = pe + timedelta(days=24 if is_late else 11)
                    accn = f"{cik}-{pe.isoformat()}"
                    universe_rows.append(
                        {
                            "cik": cik,
                            "ticker": tkr,
                            "entity_name": tkr,
                            "sic": sic,
                            "sector": sec,
                            "period_start": (pe - timedelta(days=90)).isoformat(),
                            "period_end": pe.isoformat(),
                            "duration_days": 90,
                            "fiscal_quarter_hint": f"Q{(pe.month - 1)//3 + 1}",
                            "split_name": split_name,
                            "trailing_4q_revenue_usd_pit": 2_000_000_000.0,
                            "xbrl_revenue_usd": 500_000_000.0,
                            "xbrl_prior_year_usd": 470_000_000.0,
                            "xbrl_yoy_growth_pp": yoy_val,
                            "xbrl_first_filed_date": f_dt.isoformat(),
                            "xbrl_source_form": "10-Q",
                            "xbrl_source_accn": accn,
                            "xbrl_concept": "Revenues",
                            "xbrl_derivation": "standalone_3m",
                            "eight_k_accession": accn,
                            "eight_k_filing_date": f_dt.isoformat(),
                            "eight_k_acceptance_et": f"{f_dt.isoformat()}T08:00:00-04:00",
                            "eight_k_report_date": f_dt.isoformat(),
                            "eight_k_primary_doc": "8k.htm",
                            "prelim_8k_date": None,
                            "ten_qk_filing_date": f_dt.isoformat(),
                            "ten_qk_acceptance_et": f"{f_dt.isoformat()}T17:00:00-04:00",
                            "latest_10k_accession_pit": f"10k-{cik}",
                            "latest_10k_filing_date_pit": "2016-02-01",
                        }
                    )
                    release_rows.append(
                        {
                            "accession_number": accn,
                            "filing_date": f_dt.isoformat(),
                            "item202_issue_date": f_dt.isoformat(),
                            "ex99_dateline_date": f_dt.isoformat(),
                            "ex99_table_revenue_usd": 500_000_000.0,
                            "ex99_table_yoy_pp": yoy_val,
                            "organic_or_cc_growth_pp": None,
                            "guidance_midpoint": None,
                            "guidance_low": None,
                            "guidance_high": None,
                            "guidance_unit": None,
                        }
                    )
                    s_dir = 1.0 if peer_shock > 0 else -1.0
                    deacs = [0.0] * 7
                    if regime == 0:
                        deacs[0] = 0.9 * s_dir
                        prose = (
                            "End-market demand and customer spending increased strongly across markets."
                            if s_dir > 0
                            else "End-market demand and customer spending declined amid macro weakness."
                        )
                    elif regime == 1:
                        deacs[2] = 0.9 * s_dir
                        # Give phrase rules explicit market-share keywords on half of rivalry cases, subtle prose on the other half
                        if q_idx % 2 == 0:
                            prose = (
                                "We gained market share and captured competitive wins from rivals."
                                if s_dir > 0
                                else "We lost market share due to intense competitive pressure."
                            )
                        else:
                            prose = "Customer platform migrations favored our architecture over alternatives."
                    else:
                        deacs[5] = 0.9 * s_dir
                        prose = (
                            "GAAP revenue benefited from the recent acquisition of a subsidiary."
                            if s_dir > 0
                            else "GAAP revenue declined due to a business divestiture and currency translation."
                        )

                    nlp_map[accn] = {
                        "clean_narrative": prose,
                        "lm_net_sentiment": 0.4 * s_dir,
                        "lm_unc_pct": 0.2,
                        "student_tone": 0.4 * s_dir,
                        **{f"stu_{c}_score": deacs[idx] for idx, c in enumerate(cfg.deacs_channels)},
                        "release_embedding": [deacs[0], deacs[2], deacs[5], rng.gauss(0, 0.05)],
                        "driver_span_embedding": [1.0, 0.0, 0.0, 0.0],
                    }

        panel = assemble_point_in_time_panel(universe_rows, release_rows, item1_rows, cfg)

        # 1) Strict Holdout Immunity Proof: mutating 2024 & 2025 holdout y_target_pp to +99,999.0
        #    cannot change a single digit of validation-tuned hyperparameters!
        hp_base = tune_baseline_hyperparameters_on_validation(
            panel, min_warmup_quarters=3, l2_own_grid=(0.5, 2.0), l2_spill_grid=(1.0, 10.0), half_life_grid=(14.0,)
        )
        poisoned_panel = copy.deepcopy(panel)
        for r in poisoned_panel:
            if r["split_name"] in ("historical_test", "prospective_post_cutoff_holdout"):
                r["y_target_pp"] = 99999.0
        hp_base_poisoned = tune_baseline_hyperparameters_on_validation(
            poisoned_panel,
            min_warmup_quarters=3,
            l2_own_grid=(0.5, 2.0),
            l2_spill_grid=(1.0, 10.0),
            half_life_grid=(14.0,),
        )
        self.assertEqual(hp_base, hp_base_poisoned)

        base_scored, _ = run_expanding_window_baselines(
            panel,
            min_warmup_quarters=3,
            l2_own_history=hp_base.l2_own_history,
            l2_spillover=hp_base.l2_spillover,
            half_life_days=hp_base.half_life_days,
        )
        enriched = attach_nlp_signals_to_panel(base_scored, nlp_map)

        hp_trans = tune_transfer_hyperparameters_on_validation(
            enriched,
            half_life_days=hp_base.half_life_days,
            l2_grid=(0.5, 4.0, 20.0),
            nullspace_dims_grid=(2,),
        )
        poisoned_enriched = copy.deepcopy(enriched)
        for r in poisoned_enriched:
            if r["split_name"] in ("historical_test", "prospective_post_cutoff_holdout"):
                r["y_target_pp"] = -88888.0
        hp_trans_poisoned = tune_transfer_hyperparameters_on_validation(
            poisoned_enriched,
            half_life_days=hp_base.half_life_days,
            l2_grid=(0.5, 4.0, 20.0),
            nullspace_dims_grid=(2,),
        )
        self.assertEqual(hp_trans, hp_trans_poisoned)

        # 2) Run locked single-shot out-of-sample evaluation on 2024 + 2025 holdout splits
        scored_all, diag = run_expanding_window_transfer_models(
            enriched,
            l2_m4=hp_trans.l2_m4,
            l2_m5_dict=hp_trans.l2_m5_dict,
            l2_m5_core=hp_trans.l2_m5_core,
            l2_m5_full=hp_trans.l2_m5_full,
            l2_m6=hp_trans.l2_m6,
            primary_m5_variant=hp_trans.primary_m5_variant,
            half_life_days=hp_base.half_life_days,
            n_nullspace_dims=hp_trans.n_nullspace_dims,
        )
        holdout_sl = filter_evaluation_slice(
            scored_all, ("historical_test", "prospective_post_cutoff_holdout"), require_announced_peer=True
        )
        rep = evaluate_model_ladder(holdout_sl, benchmark_key="m3", n_boot=200)
        for mk in ("m0", "m1", "m2", "m3", "m4", "m5_dict", "m5_core", "m5_full", "m5", "m6"):
            self.assertIn(mk, rep["models"])

        mae_m3 = rep["models"]["m3"]["quarter_equal_mae_pp"]
        mae_dict = rep["models"]["m5_dict"]["quarter_equal_mae_pp"]
        mae_core = rep["models"]["m5_core"]["quarter_equal_mae_pp"]
        self.assertLess(mae_dict, mae_m3)  # Zero-LLM phrase rules beat explanation-blind M3
        self.assertLess(mae_core, mae_dict)  # Neural DEACS gate beats zero-LLM phrase rules

        # 3) Verify learned M5_core coefficients satisfy economic sign predictions
        core_coefs = diag["last_fold_m5_core_coefs"]
        self.assertGreater(core_coefs["core_shared_demand_pricing_gate"], 0.0)
        self.assertLess(core_coefs["core_competitive_idiosyncratic_gate"], 0.0)
        self.assertGreater(len(diag["fold_coef_history"]), 5)

    def test_phase_d_true_loso_lookahead_audit_fast_shuffles_and_colab_bundle_integrity(self) -> None:
        """End-to-end Phase D test verifying true out-of-sector refitted LOSO generalization,
        fast F1 shuffles, F6 memorization-wedge decomposition, directional hit rates, RESULTS_SUMMARY.md,
        colab_cli.py subcommands, and colab_pipeline.ipynb JSON schema validity.
        """
        import copy
        import json
        import sys

        root = Path(__file__).resolve().parents[1]
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from scripts.colab_cli import build_parser

        # 1) Validate colab_pipeline.ipynb JSON & colab_cli.py subcommands
        nb_obj = json.loads((root / "notebooks" / "colab_pipeline.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(nb_obj["nbformat"], 4)
        self.assertGreaterEqual(len(nb_obj["cells"]), 8)

        cli_p = build_parser()
        for cmd in (
            ["ingest-panel"],
            ["fetch-filings"],
            ["run-baselines"],
            ["run-teacher"],
            ["run-student"],
            ["--audit-max-firms", "40", "run-lookahead-audit"],
            ["--permutations", "1000", "run-full-eval"],
        ):
            parsed_args = cli_p.parse_args(cmd)
            self.assertEqual(parsed_args.command, cmd[-1])

        # 2) Simulate 3 sectors (Airlines, Semis, Software) across 2018-2025 (train -> val -> 2024 test -> 2025 post-cutoff)
        cfg = load_protocol(root / "configs" / "protocol_v1.toml")
        rng = random.Random(2028)
        sector_clusters = [
            (
                "airlines_transport",
                4512,
                "passenger airline aircraft aviation cabin carrier flights " * 25,
                ("0101", "AIRA"),
                ("0102", "AIRB"),
            ),
            (
                "semis_hardware",
                3674,
                "semiconductor silicon wafer chip transistor analog foundry " * 25,
                ("0201", "SMIA"),
                ("0202", "SMIB"),
            ),
            (
                "enterprise_software",
                7372,
                "enterprise cloud SaaS observability platform subscription workflow " * 25,
                ("0301", "SWFA"),
                ("0302", "SWFB"),
            ),
        ]
        item1_rows = []
        for _, _, txt, (c1, _), (c2, _) in sector_clusters:
            item1_rows.append({"cik": c1, "filing_date": "2017-02-01", "item1_text": txt})
            item1_rows.append({"cik": c2, "filing_date": "2017-02-01", "item1_text": txt})

        q_ends = [
            date(yr, m, 30 if m in (6, 9) else 31)
            for yr in range(2018, 2026)
            for m in (3, 6, 9, 12)
            if not (yr == 2025 and m == 12)
        ]

        u_rows, r_rows, nlp_map = [], [], {}
        for q_idx, pe in enumerate(q_ends):
            split_name = cfg.splits.assign_split(pe)
            for s_idx, (sec_name, sic_code, _, early_f, late_f) in enumerate(sector_clusters):
                is_rivalry = ((q_idx + s_idx) % 2 == 1)
                shock = rng.choice([-8.0, -6.0, 6.0, 8.0])
                early_yoy = 5.0 + shock
                late_yoy = 5.0 + (-0.75 if is_rivalry else 0.75) * shock + rng.gauss(0, 0.35)

                for is_late, (cik, tkr), yoy_v in ((False, early_f, early_yoy), (True, late_f, late_yoy)):
                    f_dt = pe + timedelta(days=25 if is_late else 11)
                    accn = f"{cik}-{pe.isoformat()}"
                    u_rows.append(
                        {
                            "cik": cik,
                            "ticker": tkr,
                            "entity_name": tkr,
                            "sic": sic_code,
                            "sector": sec_name,
                            "period_start": (pe - timedelta(days=90)).isoformat(),
                            "period_end": pe.isoformat(),
                            "duration_days": 90,
                            "fiscal_quarter_hint": f"Q{(pe.month - 1)//3 + 1}",
                            "split_name": split_name,
                            "trailing_4q_revenue_usd_pit": 2_000_000_000.0,
                            "xbrl_revenue_usd": 500_000_000.0,
                            "xbrl_prior_year_usd": 470_000_000.0,
                            "xbrl_yoy_growth_pp": yoy_v,
                            "xbrl_first_filed_date": f_dt.isoformat(),
                            "xbrl_source_form": "10-Q",
                            "xbrl_source_accn": accn,
                            "xbrl_concept": "Revenues",
                            "xbrl_derivation": "standalone_3m",
                            "eight_k_accession": accn,
                            "eight_k_filing_date": f_dt.isoformat(),
                            "eight_k_acceptance_et": f"{f_dt.isoformat()}T08:00:00-04:00",
                            "eight_k_report_date": f_dt.isoformat(),
                            "eight_k_primary_doc": "8k.htm",
                            "prelim_8k_date": None,
                            "ten_qk_filing_date": f_dt.isoformat(),
                            "ten_qk_acceptance_et": f"{f_dt.isoformat()}T17:00:00-04:00",
                            "latest_10k_accession_pit": f"10k-{cik}",
                            "latest_10k_filing_date_pit": "2017-02-01",
                        }
                    )
                    r_rows.append(
                        {
                            "accession_number": accn,
                            "filing_date": f_dt.isoformat(),
                            "item202_issue_date": f_dt.isoformat(),
                            "ex99_dateline_date": f_dt.isoformat(),
                            "ex99_table_revenue_usd": 500_000_000.0,
                            "ex99_table_yoy_pp": yoy_v,
                            "organic_or_cc_growth_pp": None,
                            "guidance_midpoint": None,
                            "guidance_low": None,
                            "guidance_high": None,
                            "guidance_unit": None,
                        }
                    )
                    s_dir = 1.0 if shock > 0 else -1.0
                    deacs = [0.0] * 7
                    if is_rivalry:
                        deacs[2] = 0.9 * s_dir
                    else:
                        deacs[0] = 0.9 * s_dir
                    nlp_map[accn] = {
                        "lm_net_sentiment": 0.3 * s_dir,
                        "lm_unc_pct": 0.15,
                        "student_tone": 0.3 * s_dir,
                        **{f"stu_{c}_score": deacs[idx] for idx, c in enumerate(cfg.deacs_channels)},
                        "release_embedding": [deacs[0], deacs[2], rng.gauss(0, 0.05), rng.gauss(0, 0.05)],
                    }

        panel = assemble_point_in_time_panel(u_rows, r_rows, item1_rows, cfg)
        base_scored, _ = run_expanding_window_baselines(panel, min_warmup_quarters=3, l2_spillover=2.0)
        enriched = attach_nlp_signals_to_panel(base_scored, nlp_map, include_embeddings_in_peer_dicts=False)
        emb_lookup = extract_embeddings_by_accession(nlp_map)
        scored_all, diag_t = run_expanding_window_transfer_models(
            enriched,
            l2_m5_core=1.0,
            l2_m5_full=2.0,
            primary_m5_variant="m5_core",
            n_nullspace_dims=2,
            embeddings_by_accession=emb_lookup,
        )

        holdout_splits = ("historical_test", "prospective_post_cutoff_holdout")
        holdout_sl = filter_evaluation_slice(scored_all, holdout_splits, require_announced_peer=True)

        # 3) Directional revision hit rate check: M1 baseline == 0.50, M5 > 0.75
        _, m1_sign_score, _ = compute_directional_revision_metrics(holdout_sl, "pred_m1_pp")
        m5_hit_rate, _, _ = compute_directional_revision_metrics(holdout_sl, "pred_m5_pp")
        self.assertEqual(m1_sign_score, 0.5)
        self.assertGreater(m5_hit_rate, 0.75)

        # 4) True Out-of-Sector Re-Fitted LOSO: training ONLY on Airlines + Semis predicts Software zero-shot!
        f3 = run_f3_sector_and_regime_stability(
            scored_all, holdout_splits, l2_m5=1.0, primary_m5_variant="m5_core"
        )
        sw_loso = f3["true_out_of_sector_refitted_loso"]["enterprise_software"]
        self.assertGreater(sw_loso["out_of_sector_gain_vs_m3_pp"], 1.0)
        self.assertGreater(f3["pooled_true_out_of_sector_loso_gain_vs_m3_pp"], 1.0)

        # 5) Fast F1 shuffle benchmark (60 permutations in pure Python)
        f1 = run_f1_explanation_shuffle_placebo(
            scored_all, holdout_splits, n_permutations=60, l2_m5=1.0, primary_m5_variant="m5_core"
        )
        self.assertEqual(len(f1["null_gains_sample"]), 60)
        self.assertLess(f1["fisher_randomization_p_value"], 0.05)
        self.assertLess(f1["elapsed_seconds"], 6.0)

        # 6) F6 Look-Ahead & Memorization Audit: inject artificial pre-cutoff leak into unneutered track
        fake_unneutered = copy.deepcopy(scored_all)
        for r in fake_unneutered:
            pe_s = str(r["period_end"])[:10]
            if "2022-01-01" <= pe_s <= "2024-09-17":
                # Simulate pretraining recall reducing error artificially by 50% pre-cutoff only
                r["pred_m5_pp"] = 0.5 * float(r["pred_m5_pp"]) + 0.5 * float(r["y_target_pp"])
        f6 = run_f6_lookahead_and_regime_audit(
            scored_all, unneutered_scored_rows=fake_unneutered, teacher_cutoff_iso="2024-09-17", n_boot=200
        )
        self.assertGreater(f6["strict_post_cutoff_2025_2026"]["m5_gain_vs_m3_pp"], 1.0)
        cf_audit = f6["neutered_vs_unneutered_counterfactual"]
        self.assertGreater(cf_audit["unneutered_minus_neutered_gain_pre_cutoff_pp"], 0.15)
        self.assertAlmostEqual(cf_audit["unneutered_minus_neutered_gain_post_cutoff_pp"], 0.0, places=4)
        self.assertGreater(cf_audit["memorization_inflation_decay_pp"], 0.15)

        # 7) Export bundle and check RESULTS_SUMMARY.md + expanded prediction columns
        rep_post = evaluate_model_ladder(
            filter_evaluation_slice(scored_all, ("prospective_post_cutoff_holdout",), True), n_boot=100
        )
        with tempfile.TemporaryDirectory() as tmpd:
            zpath = export_results_bundle(
                scored_all,
                {"prospective_post_cutoff_2025_2026_all_actionable": rep_post},
                diag_t,
                {
                    "f1_within_quarter_sector_explanation_shuffle": f1,
                    "f3_sector_and_regime_stability": f3,
                    "f6_lookahead_and_structural_audit": f6,
                },
                extract_f5_wins_and_failures_casebook(scored_all, holdout_splits, top_k=5),
                tmpd,
            )
            with zipfile.ZipFile(zpath, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("RESULTS_SUMMARY.md", names)
                self.assertIn("panel_predictions.csv", names)
                csv_head = zf.read("panel_predictions.csv").decode("utf-8").splitlines()[0]
                self.assertIn("pred_m5_dict_pp", csv_head)
                self.assertIn("pred_m5_core_pp", csv_head)
                self.assertIn("tnic_hhi", csv_head)


if __name__ == "__main__":
    unittest.main()
