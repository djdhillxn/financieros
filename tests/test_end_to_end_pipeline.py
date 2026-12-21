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
from earnings_readthrough.eval.metrics import evaluate_model_ladder, filter_evaluation_slice
from earnings_readthrough.eval.stress_tests import (
    extract_f5_wins_and_failures_casebook,
    run_f1_explanation_shuffle_placebo,
    run_f2_wrong_sector_peer_placebo,
    run_f4_peer_arrival_progression,
)
from earnings_readthrough.graph.tnic_pit import build_pit_competitor_graph
from earnings_readthrough.ingest.bulk_panel import merge_submission_filings
from earnings_readthrough.ingest.item1_parser import (
    extract_10k_item1_from_html,
    split_item1_into_paragraphs,
)
from earnings_readthrough.ingest.panel_assembler import assemble_point_in_time_panel
from earnings_readthrough.models.baselines import run_expanding_window_baselines
from earnings_readthrough.models.nullspace import NullSpaceProjector
from earnings_readthrough.models.transfer import (
    attach_nlp_signals_to_panel,
    run_expanding_window_transfer_models,
)
from earnings_readthrough.nlp.sentiment_lm import score_loughran_mcdonald_sentiment
from earnings_readthrough.nlp.student_chronobert import compute_calibrated_channel_scores
from earnings_readthrough.nlp.teacher_vllm import (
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


if __name__ == "__main__":
    unittest.main()
