"""Statistics, gates, challenges and reports."""

import copy
import csv
from datetime import date, timedelta
import json
import math
from pathlib import Path
import random
import tempfile
import unittest
import zipfile

from earnings_readthrough import cli
from earnings_readthrough.all_peers_models import (
    attach_nlp_signals_to_panel, extract_embeddings_by_accession, run_expanding_window_baselines,
    run_expanding_window_transfer_models,
)
from earnings_readthrough.all_peers_tests import (
    run_f1_explanation_shuffle_placebo, run_f3_sector_and_regime_stability, run_f6_lookahead_and_regime_audit,
)
from earnings_readthrough.annotation import (
    compute_cohens_kappa_binary, export_gate1_filing_audit_sample, score_reviewed_gate1_filing_audit_csv,
    score_reviewed_peer_rivalry_csv,
)
from earnings_readthrough.cli import build_parser
from earnings_readthrough.config import QCGatesConfig, load_protocol
from earnings_readthrough.evaluation import (
    _linear_quantile, circular_block_bootstrap_ci, compute_directional_revision_metrics,
    evaluate_model_ladder, evaluate_v2_headline_decision_criteria, ewc_har_mean_test, filter_evaluation_slice,
    qu_timmermann_zhu_panel_epa_test, student_t_two_sided_p, three_way_clustered_mean_se,
)
from earnings_readthrough.gates import (
    assert_sealed_eval_authorized, audit_panel_point_in_time_invariants,
    classify_v2_empirical_outcome_taxonomy, evaluate_pre_test_qc_gates, load_pre_test_qc_decision,
    mask_unsealed_language_outputs_for_gate3_halt, save_pre_test_qc_decision,
)
from earnings_readthrough.hypothesis_tests import (
    evaluate_h2_directional_transfer_slopes, extract_f5_wins_and_failures_casebook,
    run_v2_challenge1_source_explanation_shuffle, run_v2_challenge3_episode_and_dominance_sensitivities,
    run_v2_predetermined_challenges,
)
from earnings_readthrough.models import run_quarterly_revision_ladder
from earnings_readthrough.panel import assemble_point_in_time_panel
from earnings_readthrough.report import export_interactive_forecast_inspector, export_results_bundle

from fake_sec import made_up_rows, rows_with_shared_sources

REPO_ROOT = Path(__file__).resolve().parents[1]


class StatisticsTests(unittest.TestCase):
    def test_small_sample_tests_reject_as_often_as_they_should(self):
        """Checks the Student t distribution, a panel test that ignores fixed company effects, and a 5% error rate over
        16 correlated quarters.
        """
        # 1. Exact Student-t quantiles across small & moderate degrees of freedom
        self.assertAlmostEqual(student_t_two_sided_p(12.7062047, 1.0), 0.05, places=5)
        self.assertAlmostEqual(student_t_two_sided_p(3.1824463, 3.0), 0.05, places=5)
        self.assertAlmostEqual(student_t_two_sided_p(2.3060041, 8.0), 0.05, places=5)
        self.assertAlmostEqual(student_t_two_sided_p(2.1314495, 15.0), 0.05, places=5)

        # 2. QTZ Conditional Panel EPA must be 100% invariant to balanced-panel firm fixed effects (sum_i mu_i = 0)
        rng = random.Random(101)
        q_count, n_firms = 16, 20
        base_diffs, het_diffs, firms, qids = [], [], [], []
        for q in range(q_count):
            fq = 0.25 + rng.gauss(0.0, 0.20)
            qid = f"202{q // 4}Q{(q % 4) + 1}"
            for i in range(n_firms):
                mu_i = 8.0 if (i % 2 == 0) else -8.0
                eps = rng.gauss(0.0, 0.50)
                base_diffs.append(fq + eps)
                het_diffs.append(fq + eps + mu_i)
                firms.append(f"F{i:03d}")
                qids.append(qid)

        m0, se0, t0, p0 = qu_timmermann_zhu_panel_epa_test(base_diffs, firms, qids, max_lag=2)
        m1, se1, t1, p1 = qu_timmermann_zhu_panel_epa_test(het_diffs, firms, qids, max_lag=2)
        self.assertAlmostEqual(m0, m1, places=10)
        self.assertAlmostEqual(se0, se1, places=10)
        self.assertAlmostEqual(t0, t1, places=10)
        self.assertAlmostEqual(p0, p1, places=10)

        # 3. EWC Fixed-b HAR calibrated 5% Type-I error at Q = 16 under AR(1) serial correlation
        rej = 0
        n_trials = 400
        mc_rng = random.Random(77)
        for _ in range(n_trials):
            prev = mc_rng.gauss(0.0, 1.0)
            s_q = []
            for _q in range(16):
                cur = 0.35 * prev + math.sqrt(1.0 - 0.35**2) * mc_rng.gauss(0.0, 1.0)
                prev = cur
                s_q.append(cur)
            _, _, _, p_ewc, df_b = ewc_har_mean_test(s_q)
            self.assertEqual(df_b, 3)
            if p_ewc < 0.05:
                rej += 1
        emp_size = rej / n_trials
        self.assertGreaterEqual(emp_size, 0.02)
        self.assertLessEqual(emp_size, 0.09)

    def test_quarters_count_equally_in_gains_and_standard_errors(self):
        """Averaging all rows together gives -0.02 here; averaging quarters gives +0.25."""
        # Mirror symmetry of Type-7 linear quantiles
        sym = [-10.0, -4.0, -1.0, 0.0, 1.0, 4.0, 10.0]
        self.assertAlmostEqual(_linear_quantile(sym, 0.025), -_linear_quantile(sym, 0.975), places=12)

        # Unbalanced panel: first 8Q have N_q=10 (+0.60 pp), last 8Q have N_q=80 (-0.10 pp)
        # True equal-quarter Delta = +0.2500 pp, whereas pooled mean = -0.0222 pp!
        rows = []
        for q in range(16):
            nq = 10 if q < 8 else 80
            gain_q = 0.60 if q < 8 else -0.10
            qid = f"202{q // 4}Q{(q % 4) + 1}"
            for i in range(nq):
                g_val = gain_q + (0.04 if i % 2 == 0 else -0.04)
                rows.append(
                    {
                        "cik": f"C{i:03d}",
                        "primary_source_cik": f"S{i % 6:02d}",
                        "calendar_quarter": qid,
                        "y_target_pp": 5.0,
                        "pred_a_pp": 5.0 - 2.0,
                        "pred_g_pp": 5.0 - (2.0 - g_val),
                        "sigma_i_pp": 2.0,
                    }
                )
        diffs = [abs(r["y_target_pp"] - r["pred_a_pp"]) - abs(r["y_target_pp"] - r["pred_g_pp"]) for r in rows]
        tids = [r["cik"] for r in rows]
        sids = [r["primary_source_cik"] for r in rows]
        qids = [r["calendar_quarter"] for r in rows]

        pooled_m, _, _ = three_way_clustered_mean_se(diffs, tids, sids, qids)
        self.assertLess(pooled_m, 0.0)

        eq_weights = [1.0 / (16.0 * (10 if int(r["calendar_quarter"][3]) < 2 else 80)) for r in rows]
        eq_m, eq_se, eq_t = three_way_clustered_mean_se(diffs, tids, sids, qids, weights=eq_weights)
        self.assertAlmostEqual(eq_m, 0.25, places=6)
        self.assertGreater(eq_se, 0.0)
        self.assertGreater(eq_t, 2.0)

        rep = evaluate_model_ladder(rows, model_keys=("a", "g"), benchmark_key="a", n_boot=200)
        gm = rep["models"]["g"]
        self.assertAlmostEqual(gm["paired_mae_gain_vs_a_quarter_mean_pp"], 0.25, places=4)
        self.assertGreater(gm["three_way_cluster_quarter_equal_t_stat"], 2.0)
        self.assertLess(gm["three_way_cluster_quarter_equal_p_value"], 0.10)
        self.assertIn("ewc_har_t_stat", gm)
        self.assertIn("qtz_variance_decomposition", gm)


class GateTests(unittest.TestCase):
    def test_review_sheets_timing_scan_checksum_and_the_lock(self):
        """Test rows never reach a review sheet, an edited decision file is refused, and placeholder audits or one
        timing leak keep the test years closed.
        """
        qc_cfg = QCGatesConfig(
            min_targets_per_quarter=2,
            min_unique_sources_per_quarter=2,
            min_positive_estimation_sources_per_driver=2,
        )
        self.assertAlmostEqual(qc_cfg.min_valid_peer_rivalry_fraction, 0.75, places=6)
        self.assertTrue(callable(score_reviewed_peer_rivalry_csv))

        dev_rows = []
        for idx, cq in enumerate(("2020Q1", "2020Q2", "2020Q3", "2020Q4")):
            for k in range(3):
                dev_rows.append(
                    {
                        "row_id": f"D_{cq}_{k}",
                        "cik": f"{k + 1:010d}",
                        "ticker": f"TK{k}",
                        "split_name": "validation",
                        "calendar_quarter": cq,
                        "period_end": f"2020-0{(idx + 1) * 2}-28",
                        "fiscal_quarter_hint": f"Q{idx + 1}",
                        "primary_source_cik": f"SRC_{k}",
                        "primary_source_ticker": f"SR{k}",
                        "primary_source_8k_accession": f"ACC_{cq}_{k}",
                        "primary_source_available_et": f"2020-0{(idx + 1) * 2 + 1}-10T16:00:00-04:00" if idx < 3 else "2021-01-10T16:00:00-05:00",
                        "forecast_tau_et": f"2020-0{(idx + 1) * 2 + 1}-11T23:59:59-04:00" if idx < 3 else "2021-01-11T23:59:59-05:00",
                        "target_earliest_reveal_et": f"2020-0{(idx + 1) * 2 + 1}-20T08:00:00-04:00" if idx < 3 else "2021-01-20T08:00:00-05:00",
                        "num_announced_tnic_peers": 1,
                        "b_target_pp": 4.0,
                        "y_target_pp": 6.0,
                        "is_recast_denominator": 1 if k == 2 else 0,
                        "source_D_score": 0.85,
                        "source_C_score": 0.80,
                    }
                )
        # Add a sealed historical_test row to ensure export_gate1_filing_audit_sample NEVER leaks test rows
        all_rows = dev_rows + [
            {
                "row_id": "SEALED_2023Q1",
                "cik": "9999999999",
                "ticker": "SEAL",
                "split_name": "historical_test",
                "calendar_quarter": "2023Q1",
                "period_end": "2023-03-31",
                "forecast_tau_et": "2023-04-15T23:59:59-04:00",
                "target_earliest_reveal_et": "2023-04-25T08:00:00-04:00",
                "b_target_pp": 3.0,
                "y_target_pp": 5.0,
            }
        ]

        with tempfile.TemporaryDirectory() as tmpd:
            tmp_p = Path(tmpd)
            g1_csv = export_gate1_filing_audit_sample(all_rows, tmp_p / "g1.csv", random_sample_size=6, max_edge_cases=4)
            with g1_csv.open("r", newline="", encoding="utf-8") as f:
                g1_rows = list(csv.DictReader(f))
            self.assertTrue(all(r["ticker"] != "SEAL" for r in g1_rows))
            self.assertTrue(any(r["audit_stratum"] != "random_dev_100" for r in g1_rows))
            for r in g1_rows:
                r["human_tuple_correct_0_1"] = "1"
                r["human_timing_violation_0_1"] = "0"
            with g1_csv.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(g1_rows[0].keys()))
                writer.writeheader()
                writer.writerows(g1_rows)
            g1_scored = score_reviewed_gate1_filing_audit_csv(g1_csv)
            self.assertTrue(g1_scored["passed"])

            # Empty validation_quarterly_gains_pp MUST be labeled exploratory_wide_uncertainty (never "powered"!)
            dec_empty_gains = evaluate_pre_test_qc_gates(
                protocol_id="earnings_readthrough_v2",
                qc_cfg=qc_cfg,
                dev_enriched_rows=dev_rows,
                filing_audit_total=g1_scored["filing_audit_total"],
                filing_audit_correct=g1_scored["filing_audit_correct"],
                known_timing_violations=0,
                peer_rivalry_reviewed=60,
                peer_rivalry_valid=48,
                blind_audit_D_tp=24,
                blind_audit_D_fp=3,
                blind_audit_C_tp=22,
                blind_audit_C_fp=4,
                validation_quarterly_gains_pp=[],
            )
            self.assertEqual(dec_empty_gains.precision_regime_label, "exploratory_wide_uncertainty")
            self.assertEqual(assert_sealed_eval_authorized(dec_empty_gains), "language_and_numerical_authorized")

            # Tampering with saved JSON must raise ValueError on load_pre_test_qc_decision
            saved_p = save_pre_test_qc_decision(dec_empty_gains, tmp_p / "qc_signed.json")
            reloaded = load_pre_test_qc_decision(saved_p)
            self.assertEqual(reloaded.decision_sha256, dec_empty_gains.decision_sha256)
            tampered_obj = json.loads(saved_p.read_text(encoding="utf-8"))
            tampered_obj["active_interactions"] = ["D"]
            saved_p.write_text(json.dumps(tampered_obj), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_pre_test_qc_decision(saved_p)

        # Provisional placeholder audit MUST hard-block assert_sealed_eval_authorized
        dec_prov = evaluate_pre_test_qc_gates(
            protocol_id="earnings_readthrough_v2",
            qc_cfg=qc_cfg,
            dev_enriched_rows=dev_rows,
            filing_audit_total=100,
            filing_audit_correct=99,
            known_timing_violations=0,
            peer_rivalry_reviewed=60,
            peer_rivalry_valid=48,
            blind_audit_D_tp=24,
            blind_audit_D_fp=3,
            blind_audit_C_tp=22,
            blind_audit_C_fp=4,
            is_provisional_placeholder_audit=True,
        )
        self.assertFalse(dec_prov.sealed_test_authorized)
        with self.assertRaises(PermissionError):
            assert_sealed_eval_authorized(dec_prov)

        # Automated PIT timing scanner catches 1 look-ahead leak even when human known_timing_violations == 0
        leaked_rows = copy.deepcopy(dev_rows)
        leaked_rows[0]["target_earliest_reveal_et"] = "2020-03-11T08:00:00-04:00"  # <= tau 2020-03-11T23:59:59!
        pit_rep = audit_panel_point_in_time_invariants(leaked_rows)
        self.assertEqual(pit_rep["timing_violations_found"], 1)
        dec_leaked = evaluate_pre_test_qc_gates(
            protocol_id="earnings_readthrough_v2",
            qc_cfg=qc_cfg,
            dev_enriched_rows=leaked_rows,
            filing_audit_total=100,
            filing_audit_correct=100,
            known_timing_violations=0,
            peer_rivalry_reviewed=60,
            peer_rivalry_valid=48,
            blind_audit_D_tp=24,
            blind_audit_D_fp=3,
            blind_audit_C_tp=22,
            blind_audit_C_fp=4,
        )
        self.assertFalse(dec_leaked.gate1_filing_accuracy["passed"])
        with self.assertRaises(PermissionError):
            assert_sealed_eval_authorized(dec_leaked)

        # Gate 3 D failure (while Gates 1 & 2 pass) authorizes numerical_and_extraction_only
        dec_d_fail = evaluate_pre_test_qc_gates(
            protocol_id="earnings_readthrough_v2",
            qc_cfg=qc_cfg,
            dev_enriched_rows=dev_rows,
            filing_audit_total=100,
            filing_audit_correct=99,
            known_timing_violations=0,
            peer_rivalry_reviewed=60,
            peer_rivalry_valid=48,
            blind_audit_D_tp=8,
            blind_audit_D_fp=10,
            blind_audit_C_tp=5,
            blind_audit_C_fp=10,
        )
        self.assertEqual(dec_d_fail.active_interactions, ())
        self.assertEqual(assert_sealed_eval_authorized(dec_d_fail), "numerical_and_extraction_only")

        # Proposal Page 9 outcome taxonomy regimes & caveats
        tax_pos = classify_v2_empirical_outcome_taxonomy(
            g_vs_a_gain_pp=0.18,
            g_vs_a_ci_low_pp=0.04,
            g_mae_pp=4.10,
            a_mae_pp=4.28,
            n_mae_pp=4.35,
            o_mae_pp=4.60,
            exceeds_shuffle_95pct=True,
            h2_report={"competitive_transfer_regime": "attenuated_or_null_transfer_relative_to_shared_demand"},
        )
        self.assertEqual(tax_pos["outcome_regime"], "positive_conditional_transfer_headline")
        self.assertIn("do_not_reframe_weak_competition_effect_as_customer_theft", tax_pos["mandatory_reporting_caveats"])

        tax_num = classify_v2_empirical_outcome_taxonomy(
            g_vs_a_gain_pp=0.01,
            g_vs_a_ci_low_pp=-0.08,
            g_mae_pp=4.34,
            a_mae_pp=4.35,
            n_mae_pp=4.35,
            o_mae_pp=4.62,
            exceeds_shuffle_95pct=False,
        )
        self.assertEqual(tax_num["outcome_regime"], "numerical_peer_transfer_only_text_unproven")

    def test_competition_is_dropped_when_only_it_fails(self):
        rows = made_up_rows(seed=99)
        qc_cfg = QCGatesConfig(
            min_positive_estimation_sources_per_driver=10,
            min_targets_per_quarter=8,
            min_unique_sources_per_quarter=4,
        )
        self.assertEqual(compute_cohens_kappa_binary([1, 0, 1, 0], [1, 0, 1, 0]), 1.0)

        qc_dec = evaluate_pre_test_qc_gates(
            protocol_id="earnings_readthrough_v2",
            qc_cfg=qc_cfg,
            dev_enriched_rows=rows,
            filing_audit_total=100,
            filing_audit_correct=99,
            known_timing_violations=0,
            peer_rivalry_reviewed=60,
            peer_rivalry_valid=48,
            blind_audit_D_tp=24,
            blind_audit_D_fp=3,
            blind_audit_C_tp=9,   # Fails >= 20 TP -> triggers automatic drop-C contingency!
            blind_audit_C_fp=7,
            validation_quarterly_gains_pp=[0.20, 0.25, 0.18, 0.22],
        )
        self.assertTrue(qc_dec.all_mandatory_gates_passed_for_language_test)
        self.assertEqual(qc_dec.active_interactions, ("D",))
        self.assertFalse(qc_dec.h2_competition_test_enabled)

        with tempfile.TemporaryDirectory() as tmpd:
            dec_p = save_pre_test_qc_decision(qc_dec, Path(tmpd) / "qc.json")
            reloaded = load_pre_test_qc_decision(dec_p)
            self.assertEqual(reloaded.active_interactions, ("D",))
            self.assertEqual(reloaded.decision_sha256, qc_dec.decision_sha256)

        h2_w = evaluate_h2_directional_transfer_slopes(
            rows, active_interactions=qc_dec.active_interactions, h2_enabled_by_qc=qc_dec.h2_competition_test_enabled
        )
        self.assertFalse(h2_w["h2_evaluated"])

        # Circular block bootstrap & QTZ Panel EPA sanity checks
        ci_lo, ci_hi, p_v = circular_block_bootstrap_ci([0.2, 0.3, 0.25, 0.28, 0.22, 0.26], block_size=2, n_boot=1000)
        self.assertGreater(ci_lo, 0.15)
        self.assertLess(p_v, 0.01)
        m_epa, se_epa, t_epa, p_epa = qu_timmermann_zhu_panel_epa_test(
            [0.3, 0.25, 0.28, 0.22, 0.35, 0.31, 0.29, 0.27],
            ["F1", "F2", "F1", "F2", "F1", "F2", "F1", "F2"],
            ["Q1", "Q1", "Q2", "Q2", "Q3", "Q3", "Q4", "Q4"],
        )
        self.assertGreater(m_epa, 0.2)
        self.assertGreater(t_epa, 2.0)
        self.assertLess(p_epa, 0.05)

    def test_no_headline_without_a_valid_shuffle(self):
        """A shuffle that is missing, or that had nothing to move, cannot support the headline."""
        fake_ladder = {
            "models": {
                "n": {"quarter_equal_mae_pp": 3.40},
                "a": {"quarter_equal_mae_pp": 3.20},
                "n_gbt": {"quarter_equal_mae_pp": 3.30},
                "g": {
                    "quarter_equal_mae_pp": 2.75,
                    "paired_mae_gain_vs_a_quarter_mean_pp": 0.45,
                    "circular_2q_boot_95ci_pp": [0.22, 0.68],
                },
            }
        }
        # 1. Missing Challenge 01 report MUST NOT pass headline H1
        dec_missing = evaluate_v2_headline_decision_criteria(fake_ladder, None)
        self.assertFalse(dec_missing["headline_h1_supported"])
        self.assertFalse(dec_missing["challenge1_shuffle_valid_and_movable"])

        # 2. Unmovable singleton-only Challenge 01 report MUST NOT pass headline H1
        dec_unmov = evaluate_v2_headline_decision_criteria(
            fake_ladder,
            {"shuffled_null_95th_pct_pp": 0.0, "n_movable_sources": 0, "n_movable_eval_targets": 0},
        )
        self.assertFalse(dec_unmov["headline_h1_supported"])

        # 3. Valid movable Challenge 01 report that G beats passes headline H1
        dec_ok = evaluate_v2_headline_decision_criteria(
            fake_ladder,
            {"shuffled_null_95th_pct_pp": 0.09, "n_movable_sources": 12, "n_movable_eval_targets": 20},
        )
        self.assertTrue(dec_ok["headline_h1_supported"])

        # 4. Dropped-C ("D",) taxonomy caveat check
        panel = rows_with_shared_sources(seed=11)
        scored, _ = run_quarterly_revision_ladder(
            panel, common_l2_penalty=0.1, active_interactions=("D",), include_n_gbt=False
        )
        suite_d_only = run_v2_predetermined_challenges(
            scored,
            eval_splits=("historical_test",),
            n_permutations=10,
            common_l2_penalty=0.1,
            active_interactions=("D",),
            h2_enabled_by_qc=False,
        )
        self.assertIn("empirical_outcome_taxonomy", suite_d_only)
        self.assertIn(
            "competition_channel_dropped_pre_test_shared_demand_transfer_only",
            suite_d_only["empirical_outcome_taxonomy"]["mandatory_reporting_caveats"],
        )


class ChallengeTests(unittest.TestCase):
    def test_a_shuffle_that_moves_nothing_changes_nothing(self):
        """With one source per industry and quarter, every shuffle must reproduce the real result."""
        # Singleton source per (sic2, quarter) cell => every permutation is an identity permutation,
        # so Challenge 01 refits must match RegularizedHuberModel actual_g_vs_a_gain_pp even at lambda=0.001!
        rng = random.Random(314)
        rows = []
        for idx, (cq, sp, tau_d, rev_d) in enumerate(
            [
                ("2018Q1", "train", "2018-04-15", "2018-05-01"),
                ("2018Q2", "train", "2018-07-15", "2018-08-01"),
                ("2018Q3", "train", "2018-10-15", "2018-11-01"),
                ("2018Q4", "train", "2019-01-15", "2019-02-01"),
                ("2019Q1", "train", "2019-04-15", "2019-05-01"),
                ("2019Q2", "train", "2019-07-15", "2019-08-01"),
                ("2022Q1", "historical_test", "2022-04-15", "2022-05-01"),
                ("2022Q2", "historical_test", "2022-07-15", "2022-08-01"),
            ]
        ):
            for s2 in (35, 36):
                s_val = 4.0 if (idx + s2) % 2 == 0 else -4.0
                d_sc = 0.85 if s2 == 35 else 0.0
                c_sc = 0.80 if s2 == 36 else 0.0
                for t_i in range(2):
                    b_v = 3.0 + t_i
                    r_v = 0.4 * s_val * d_sc - 0.3 * s_val * c_sc + rng.gauss(0.0, 0.4)
                    rows.append(
                        {
                            "row_id": f"{cq}_{s2}_{t_i}",
                            "cik": f"{s2 * 10 + t_i:010d}",
                            "sic": s2 * 100 + 11,
                            "sic2": s2,
                            "calendar_quarter": cq,
                            "period_end": f"{cq[:4]}-06-30",
                            "split_name": sp,
                            "forecast_tau_et": f"{tau_d}T23:59:59-04:00",
                            "target_earliest_reveal_et": f"{rev_d}T08:00:00-04:00",
                            "num_announced_tnic_peers": 1,
                            "b_target_pp": b_v,
                            "y_lag1_pp": b_v,
                            "y_target_pp": b_v + r_v,
                            "r_target_revision_pp": r_v,
                            "primary_source_cik": f"SINGLE_SRC_{s2}",
                            "primary_source_8k_accession": f"SINGLE_ACC_{s2}_{cq}",
                            "primary_source_surprise_pp": s_val,
                            "primary_source_cosine": 0.45,
                            "source_D_score": d_sc,
                            "source_C_score": c_sc,
                        }
                    )

        rep = run_v2_challenge1_source_explanation_shuffle(
            rows,
            eval_splits=("historical_test",),
            n_permutations=3,
            common_l2_penalty=0.001,
        )
        self.assertEqual(rep["n_movable_sources"], 0)
        self.assertAlmostEqual(rep["actual_g_vs_a_gain_pp"], rep["shuffled_null_mean_gain_pp"], places=3)

    def test_slopes_count_releases_and_not_targets(self):
        """One release that reaches eight targets is still one piece of evidence. A weaker slope for competition is not
        the same as a negative one.
        """
        # 1. Target fan-out trap: 1 C source release fanned out to 8 targets across only 2 quarters
        #    -> 16 target rows with C > 0, YET only 2 distinct C source disclosures (< 5 required)!
        fanout_rows = rows_with_shared_sources(seed=55, n_c_sources_per_q=0, targets_per_source=4)
        # Turn just TWO distinct sources in 2018Q1 & 2018Q2 into C sources (8 target rows total, 2 distinct releases)
        seen_c_accns = set()
        for r in fanout_rows:
            if r["calendar_quarter"] in {"2018Q1", "2018Q2"} and r["sic2"] == 35 and "0001-35-" in r["primary_source_8k_accession"]:
                if r["primary_source_8k_accession"].endswith("-0"):
                    r["source_D_score"] = 0.0
                    r["source_C_score"] = 0.90
                    seen_c_accns.add(r["primary_source_8k_accession"])
        self.assertEqual(len(seen_c_accns), 2)
        c_target_rows = sum(1 for r in fanout_rows if r["split_name"] == "train" and r["source_C_score"] > 0)
        self.assertEqual(c_target_rows, 8)  # Would have fooled row-count >= 5!

        h2_fanout = evaluate_h2_directional_transfer_slopes(
            fanout_rows, min_positive_train_support=5, n_boot=200
        )
        self.assertFalse(h2_fanout["h2_evaluated"])
        self.assertEqual(h2_fanout["status"], "withheld_insufficient_common_support")

        # 2. Attenuated positive competition (+0.05) vs strong shared demand (+0.65): H2a True, H2b False
        att_rows = rows_with_shared_sources(seed=88, c_slope=-0.08)  # Net C slope ~ +0.15 - 0.08*0.86 > 0
        h2_att = evaluate_h2_directional_transfer_slopes(att_rows, n_boot=400)
        self.assertTrue(h2_att["h2_evaluated"])
        self.assertTrue(h2_att["h2a_directional_ordering_supported"])
        self.assertFalse(h2_att["h2b_negative_competitive_transfer_supported"])
        self.assertEqual(
            h2_att["competitive_transfer_regime"],
            "attenuated_or_null_transfer_relative_to_shared_demand",
        )

        # 3. Genuinely negative competition (-0.75): BOTH H2a and H2b True
        neg_rows = rows_with_shared_sources(seed=89, c_slope=-0.85)
        h2_neg = evaluate_h2_directional_transfer_slopes(neg_rows, n_boot=400)
        self.assertTrue(h2_neg["h2a_directional_ordering_supported"])
        self.assertTrue(h2_neg["h2b_negative_competitive_transfer_supported"])
        self.assertEqual(h2_neg["competitive_transfer_regime"], "genuinely_negative_competitive_transfer")

    def test_shuffle_capacity_and_refits_on_cleaner_or_later_data(self):
        # Singleton-only panel must report 0 movable cells and exceeds_95th_percentile == False
        sing_rows = rows_with_shared_sources(seed=33, singleton_cells_only=True)
        c1_sing = run_v2_challenge1_source_explanation_shuffle(
            sing_rows, ("historical_test",), n_permutations=8
        )
        self.assertEqual(c1_sing["n_movable_sources"], 0)
        self.assertFalse(c1_sing["exceeds_95th_percentile"])
        self.assertFalse(c1_sing["cell_size_diagnostics"]["permutation_space_sufficient_for_5pct_test"])

        # Rich panel Challenge 01 & Challenge 03
        panel = rows_with_shared_sources(seed=44)
        scored, _ = run_quarterly_revision_ladder(panel, common_l2_penalty=0.1, include_n_gbt=False)
        c1 = run_v2_challenge1_source_explanation_shuffle(scored, ("historical_test",), n_permutations=12)
        self.assertTrue(c1["cell_size_diagnostics"]["permutation_space_sufficient_for_5pct_test"])
        self.assertGreater(c1["cell_size_diagnostics"]["eval_log10_distinct_permutations"], 3.0)

        c3 = run_v2_challenge3_episode_and_dominance_sensitivities(scored, ("historical_test",), n_boot=200)
        self.assertIn("exclude_recast_denominators_refitted", c3)
        self.assertIn("plus_2_business_days_lead_time_fixed_tau_slice", c3)
        self.assertIn("plus_2_business_days_lead_time_refitted", c3)
        self.assertGreater(c3["exclude_recast_denominators_refitted"]["g_vs_a_gain_pp"], 0.4)
        self.assertGreater(c3["plus_2_business_days_lead_time_refitted"]["g_vs_a_gain_pp"], 0.4)

    def test_all_peers_checks_commands_and_bundle(self):
        """Learning on other industries, fast shuffles, the memory check, the command line, the notebook and the zip."""
        root = Path(__file__).resolve().parents[1]

        # 1) The notebook is valid and the command line knows every command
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


class ReportTests(unittest.TestCase):
    def test_failures_are_shown_and_locked_results_are_masked(self):
        """If the language gate stops the test, no language result may appear anywhere in the bundle."""
        panel = rows_with_shared_sources(seed=2026)
        scored, diag = run_quarterly_revision_ladder(panel, common_l2_penalty=0.1, gbt_n_estimators=25)
        cb = extract_f5_wins_and_failures_casebook(scored, ("historical_test",), top_k=10)
        self.assertEqual(cb["comparison_mode"], "v2_g_vs_a")
        self.assertGreaterEqual(len(cb["top_wins_g_over_a"]), 2)
        self.assertGreaterEqual(len(cb["top_failures_g_worse_than_a"]), 2)
        self.assertGreater(cb["top_wins_g_over_a"][0]["g_error_reduction_vs_a_pp"], 0.0)
        self.assertLess(cb["top_failures_g_worse_than_a"][0]["g_error_reduction_vs_a_pp"], 0.0)
        self.assertTrue(cb["top_wins_g_over_a"][0]["primary_source_8k_accession"])

        # Gate-3 halt masking check: zero unsealed language predictions or coefficients leak into bundle
        masked_rows, masked_diag = mask_unsealed_language_outputs_for_gate3_halt(scored, diag)
        for mr in masked_rows:
            for forbidden in ("pred_a_pp", "pred_a_dict_pp", "pred_g_capacity_pp", "pred_g_dict_pp", "pred_g_pp", "pred_m5_pp"):
                self.assertNotIn(forbidden, mr)
        self.assertEqual(masked_diag["last_fold_coefs"], {"o": diag["last_fold_coefs"]["o"], "n": diag["last_fold_coefs"]["n"]})

        with tempfile.TemporaryDirectory() as tmpd:
            num_rep = evaluate_model_ladder(
                filter_evaluation_slice(masked_rows, ("historical_test",), True),
                model_keys=("z", "p", "o", "n", "n_gbt"),
                benchmark_key="n",
                n_boot=100,
            )
            zp = export_results_bundle(
                scored_rows=masked_rows,
                summary_tables={"v2_sealed_historical_test_2022_2025": num_rep},
                model_diagnostics={**masked_diag, "sealed_authorization_mode": "numerical_and_extraction_only"},
                falsification_report={"status": "halted_by_gate3"},
                casebook={"comparison_mode": "withheld_by_qc_gate3_numerical_only"},
                out_dir=Path(tmpd),
            )
            self.assertTrue(zp.exists())
            with (Path(tmpd) / "panel_predictions.csv").open("r", encoding="utf-8") as f:
                r0 = next(csv.DictReader(f))
                self.assertEqual(r0["pred_a_pp"], "")
                self.assertEqual(r0["pred_g_pp"], "")
                self.assertNotEqual(r0["pred_n_pp"], "")
            html_txt = (Path(tmpd) / "interactive_readthrough_inspector.html").read_text(encoding="utf-8")
            self.assertIn("Numerical &amp; Extraction Only (Gate 3)", html_txt)

    def test_the_page_escapes_text_and_shows_every_model(self):
        panel = rows_with_shared_sources(seed=71)
        scored, _ = run_quarterly_revision_ladder(panel, common_l2_penalty=0.1, gbt_n_estimators=25)
        scored[-1] = dict(scored[-1])
        scored[-1]["row_id"] = "EV_'single\"double</script>\u2028\u2029"
        scored[-1]["source_D_span_text"] = "Demand rose \"sharply\" across O'Hare & </script>\u2028regions."

        with tempfile.TemporaryDirectory() as tmpd:
            out_html = export_interactive_forecast_inspector(scored, Path(tmpd) / "insp.html")
            txt = out_html.read_text(encoding="utf-8")
            self.assertNotIn("onclick=", txt)
            self.assertNotIn("\u2028", txt)
            self.assertNotIn("\u2029", txt)
            self.assertIn("data-event-idx=", txt)
            self.assertIn("Q-Equal &Delta;(G vs A):", txt)
            self.assertIn("A_dict — Phrase-Rule Additive", txt)
            self.assertIn("G_capacity — Matched-DOF Control", txt)
            self.assertIn("Adjusted/Organic Commentary", txt)
            self.assertIn("Multi-Segment Scope", txt)

    def test_the_bundle_is_complete_and_start_years_come_from_the_settings(self):
        panel = rows_with_shared_sources(seed=2026)
        scored, diag = run_quarterly_revision_ladder(panel, common_l2_penalty=0.1, gbt_n_estimators=25)
        sl = filter_evaluation_slice(scored, ("historical_test",), True)
        rep = evaluate_model_ladder(
            sl,
            model_keys=("z", "p", "o", "n", "n_gbt", "a", "g_capacity", "g_dict", "g"),
            benchmark_key="a",
            n_boot=200,
        )
        suite = run_v2_predetermined_challenges(scored, ("historical_test",), n_permutations=10)
        cb = extract_f5_wins_and_failures_casebook(scored, ("historical_test",), top_k=5)

        with tempfile.TemporaryDirectory() as tmpd:
            zpath = export_results_bundle(
                scored_rows=scored,
                summary_tables={"v2_sealed_historical_test_2022_2025": rep},
                model_diagnostics={**diag, "protocol_id": "earnings_readthrough_v2"},
                falsification_report=suite,
                casebook=cb,
                out_dir=Path(tmpd) / "pkg",
                bundle_zip_name="v2_results_bundle.zip",
                cohort_flow_ledger={
                    "cohort_flow_summary": {
                        "stage_counts": {
                            "01_sic35_38_universe_quarters": 500,
                            "99_eligible_scored": len(sl),
                        }
                    }
                },
                pre_test_qc_decision={"decision_sha256": "abc123sha"},
                h2_directional_slopes=suite["h2_directional_transfer_slopes"],
                config_path=REPO_ROOT / "configs" / "protocol_v2.toml",
            )
            with zipfile.ZipFile(zpath, "r") as zf:
                names = set(zf.namelist())
                for expected in (
                    "RESULTS_SUMMARY.md",
                    "ANNOTATION_GUIDE_V2.md",
                    "reproducibility_manifest.json",
                    "cohort_flow_table.csv",
                    "panel_predictions.csv",
                    "fig5_quarterly_paired_gains.svg",
                    "fig1_model_ladder_forest.svg",
                    "interactive_readthrough_inspector.html",
                    "wins_and_failures_casebook.json",
                    "h2_directional_slopes.json",
                ):
                    self.assertIn(expected, names)

                md_txt = zf.read("RESULTS_SUMMARY.md").decode("utf-8")
                self.assertIn("Mandatory Failure Cases", md_txt)
                self.assertIn("Cohort Flow & Attrition Table", md_txt)
                self.assertIn("Pre-Committed Empirical Outcome Regime", md_txt)

                repro = json.loads(zf.read("reproducibility_manifest.json").decode("utf-8"))
                self.assertEqual(repro["nlp_temporal_provenance"]["track_a_pinned_revision"], "5b0dae1")
                self.assertTrue(repro["protocol_config_sha256"])

                pred_header = zf.read("panel_predictions.csv").decode("utf-8").splitlines()[0].split(",")
                for col in (
                    "b_target_pp",
                    "r_target_revision_pp",
                    "primary_source_ticker",
                    "primary_source_8k_accession",
                    "primary_source_ex99_sha256",
                    "source_D_span_text",
                    "pred_a_dict_pp",
                ):
                    self.assertIn(col, pred_header)

        # S5-09: Verify CLI `--start-year` dynamic config resolution & valid Colab V2 notebook JSON
        parser = cli.build_parser()
        args_v2 = parser.parse_args(["--config", str(REPO_ROOT / "configs" / "protocol_v2.toml"), "ingest-panel"])
        cfg_v2 = load_protocol(REPO_ROOT / "configs" / "protocol_v2.toml")
        self.assertIsNone(args_v2.start_year)
        self.assertEqual(cli._resolve_start_year(args_v2, cfg_v2), 2011)

        args_v1 = parser.parse_args(["--config", str(REPO_ROOT / "configs" / "protocol_v1.toml"), "ingest-panel"])
        cfg_v1 = load_protocol(REPO_ROOT / "configs" / "protocol_v1.toml")
        self.assertEqual(cli._resolve_start_year(args_v1, cfg_v1), 2016)

        nb_json = json.loads((REPO_ROOT / "notebooks" / "colab_pipeline.ipynb").read_text(encoding="utf-8"))
        nb_src = "\n".join("".join(c.get("source", [])) for c in nb_json["cells"])
        self.assertIn("PROTOCOL_CONFIG = 'configs/protocol_v2.toml'", nb_src)
        self.assertIn("train-v2-window-encoder", nb_src)
        self.assertIn("archive-prospective-forecasts", nb_src)


if __name__ == "__main__":
    unittest.main()
