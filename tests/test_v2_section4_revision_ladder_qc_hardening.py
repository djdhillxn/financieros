"""Round 4 (Section 4) Regression Suite: Cumulative Revision Ladder, Huber/GBT Optimization, Quarter-End Freeze & Pre-Test QC Gates.

Verifies every item `S4-01` through `S4-11` from the Round 4 surgical hardening plan:
  1. `S4-06`: `RegularizedHuberModel` KKT optimality across `lambda in {0.001, 0.01, 0.1, 1.0}`,
     even-`n` `statistics.median` parity, 1D Huber M-estimation when `p == 0`, non-uniform
     `sample_weights` replication invariance, and Challenge 01 solver parity.
  2. `S4-02`: Friedman (2001, Eq. 34) exact Huber leaf M-estimation in `PureDepth3HuberGBT`
     recovering large `[-16, +18] pp` nonlinear shifts under heavy `+60 pp` outliers.
  3. `S4-03`: Quarter-end `23:59:59 ET` walk-forward refit freeze (`min(quarter_end_et, earliest_tau_et)`),
     blocking delinquent post-quarter-close prior reveals and guaranteeing industry-subset invariance.
  4. `S4-04`: Explicit quarterly USD sales guidance preference (`has_prior_usd_guidance`),
     `withdrawn_prior_guidance` and `missing_own_lag_history` flags, crash-free `None`/`NaN` lag
     imputation, and `fiscal_quarter_hint` normalization.
  5. `S4-07` & `S4-10`: Zero-neural isolation of `A_dict` and `G_dict` from `enc_has_offsetting_driver`,
     pre-product `[p01, p99]` capping of `log1p_sentence_count` in `G_capacity`, and `source_document_missing`
     handling (`0` fabricated sentences on missing docs).
  6. `S4-01`, `S4-05`, `S4-08`, `S4-09` & `S4-11`: `QCGatesConfig.min_valid_peer_rivalry_fraction`,
     re-exported `score_reviewed_peer_rivalry_csv`, Gate-1 CSV export & scoring, automated point-in-time
     timing invariant scanner, Gate-4 scored-target filtering & empty-validation precision guard,
     SHA-256 tamper rejection, `assert_sealed_eval_authorized` blocking provisional/failed gates,
     and Proposal Page 9 empirical outcome taxonomy.
"""

from __future__ import annotations

import copy
import csv
import json
import math
from pathlib import Path
import random
import tempfile
from typing import Any
import unittest

from earnings_readthrough.config import QCGatesConfig
from earnings_readthrough.eval.qc_gates import (
    assert_sealed_eval_authorized,
    audit_panel_point_in_time_invariants,
    classify_v2_empirical_outcome_taxonomy,
    evaluate_pre_test_qc_gates,
    export_gate1_filing_audit_sample,
    load_pre_test_qc_decision,
    save_pre_test_qc_decision,
    score_reviewed_gate1_filing_audit_csv,
    score_reviewed_peer_rivalry_csv,
)
from earnings_readthrough.eval.stress_tests import run_v2_challenge1_source_explanation_shuffle
from earnings_readthrough.models.linear_huber import RegularizedHuberModel
from earnings_readthrough.models.revision_ladder import (
    O_FEATURE_NAMES,
    PureDepth3HuberGBT,
    TrainingFoldPreprocessor,
    attach_v2_attribution_signals_to_panel,
    compute_quarter_end_training_cutoff_et,
    run_quarterly_revision_ladder,
)


class TestV2Section4RevisionLadderQCHardening(unittest.TestCase):
    def test_s4_06_regularized_huber_kkt_optimality_intercept_m_estimate_and_weighted_invariance(self) -> None:
        rng = random.Random(20261224)
        n = 40  # Even sample size tests statistics.median parity
        x_rows: list[list[float]] = []
        y_vals: list[float] = []
        for i in range(n):
            s = rng.gauss(0.0, 5.5)
            cos = rng.uniform(0.08, 0.55)
            tone = rng.gauss(0.4, 1.1)
            d = 0.85 if (i % 2 == 0) else 0.0
            c = 0.80 if (i % 5 == 0) else 0.0
            x_rows.append([s, abs(s), cos, s * cos, tone, s * tone, d, c, s * d, s * c])
            y = 1.1 + 0.25 * s + 0.45 * (s * d) - 0.40 * (s * c) + rng.gauss(0.0, 2.0)
            if i % 10 == 0:
                y += 35.0
            y_vals.append(y)

        for lam in (0.001, 0.01, 0.1, 1.0):
            mdl = RegularizedHuberModel(
                l2_penalty=lam,
                huber_delta=5.0,
                use_mean_loss_and_fixed_delta=True,
            ).fit(x_rows, y_vals)
            self.assertTrue(mdl.converged_, f"Failed to converge at lambda={lam}")
            self.assertLess(mdl.max_grad_inf_, 1e-5, f"Non-zero KKT gradient at lambda={lam}")
            self.assertLessEqual(mdl.n_iter_, 15, f"Expected fast Semi-Smooth Newton convergence at lambda={lam}")
            self.assertGreater(mdl.objective_loss_, 0.0)

        # 1D intercept-only fit (p == 0) must compute the robust 5.0 pp Huber M-estimate, NOT the OLS mean (~51.8)
        y_1d = [1.8, 2.0, 2.1, 1.9, 2.2, 2.0, 1.95, 2.05, 2.0, 500.0]
        m_1d = RegularizedHuberModel(
            l2_penalty=0.1,
            huber_delta=5.0,
            use_mean_loss_and_fixed_delta=True,
        ).fit([[] for _ in y_1d], y_1d)
        self.assertLess(m_1d.intercept_, 4.0)
        self.assertGreater(m_1d.intercept_, 1.8)

        # Non-uniform sample_weights invariance: duplicating first 8 rows == giving first 8 rows sample_weight=2.0
        x_dup = x_rows[:8] + x_rows
        y_dup = y_vals[:8] + y_vals
        w_weighted = [2.0 if i < 8 else 1.0 for i in range(n)]
        m_dup = RegularizedHuberModel(
            l2_penalty=0.1,
            huber_delta=5.0,
            use_mean_loss_and_fixed_delta=True,
        ).fit(x_dup, y_dup)
        m_w = RegularizedHuberModel(
            l2_penalty=0.1,
            huber_delta=5.0,
            use_mean_loss_and_fixed_delta=True,
        ).fit(x_rows, y_vals, sample_weights=w_weighted)
        self.assertAlmostEqual(m_dup.intercept_, m_w.intercept_, places=5)
        for c1, c2 in zip(m_dup.coef_, m_w.coef_):
            self.assertAlmostEqual(c1, c2, places=5)

    def test_s4_02_friedman_huber_gbt_leaf_m_estimator_recovers_large_nonlinear_shifts_under_outliers(self) -> None:
        rng = random.Random(101)
        x_tr = [[rng.uniform(-20.0, 20.0), rng.gauss(0.0, 1.0)] for _ in range(160)]
        y_tr = [
            (18.0 if x[0] > 5.0 else (-16.0 if x[0] < -5.0 else 0.5 * x[0]))
            + (60.0 if i % 20 == 0 else rng.gauss(0.0, 1.0))
            for i, x in enumerate(x_tr)
        ]
        x_te = [[rng.uniform(-20.0, 20.0), rng.gauss(0.0, 1.0)] for _ in range(120)]
        y_te_clean = [(18.0 if x[0] > 5.0 else (-16.0 if x[0] < -5.0 else 0.5 * x[0])) for x in x_te]

        gbt = PureDepth3HuberGBT(
            n_estimators=30,
            learning_rate=0.08,
            huber_delta=5.0,
            use_lightgbm_if_available=False,
        ).fit(x_tr, y_tr)
        preds = gbt.predict(x_te)
        mae = sum(abs(a - b) for a, b in zip(y_te_clean, preds)) / len(y_te_clean)
        self.assertLess(mae, 2.2)
        self.assertGreater(max(preds), 14.0)
        self.assertLess(min(preds), -12.5)

    def test_s4_03_quarter_end_walk_forward_freeze_blocks_late_reveals_and_guarantees_subset_invariance(self) -> None:
        rng = random.Random(77)
        base_rows: list[dict[str, Any]] = []
        q_specs = [
            ("2018Q1", "train", "2018-04-16", "2018-05-02"),
            ("2018Q2", "train", "2018-07-16", "2018-08-02"),
            ("2018Q3", "train", "2018-10-16", "2018-11-02"),
            ("2018Q4", "train", "2019-01-16", "2019-02-04"),
            ("2019Q1", "train", "2019-04-16", "2019-05-03"),
            ("2019Q2", "train", "2019-07-20", "2019-08-05"),
            ("2019Q3", "train", "2019-10-18", "2019-11-05"),
        ]
        for cq, sp, tau_d, rev_d in q_specs:
            for s2 in (35, 36):
                for k in range(3):
                    s_val = rng.uniform(-5.0, 5.0)
                    b_val = rng.uniform(1.0, 7.0)
                    r_val = 0.30 * s_val + rng.gauss(0.0, 0.5)
                    base_rows.append(
                        {
                            "row_id": f"{s2}_{k}_{cq}",
                            "cik": f"{s2 * 10 + k:010d}",
                            "ticker": f"T{s2}{k}",
                            "sic": s2 * 100 + 10,
                            "sic2": s2,
                            "calendar_quarter": cq,
                            "period_end": f"{cq[:4]}-06-30",
                            "split_name": sp,
                            "forecast_tau_et": (
                                "2019-07-11T23:59:59-04:00"
                                if (cq == "2019Q2" and s2 == 36)
                                else f"{tau_d}T23:59:59-04:00"
                            ),
                            "target_earliest_reveal_et": f"{rev_d}T08:00:00-04:00",
                            "num_announced_tnic_peers": 1,
                            "b_target_pp": b_val,
                            "y_lag1_pp": b_val,
                            "y_target_pp": b_val + r_val,
                            "r_target_revision_pp": r_val,
                            "primary_source_cik": f"SRC_{s2}",
                            "primary_source_8k_accession": f"ACC_{s2}_{cq}",
                            "primary_source_surprise_pp": s_val,
                            "primary_source_cosine": 0.40,
                            "source_D_score": 0.80,
                            "source_C_score": 0.0,
                        }
                    )

        # Inject a delinquent 2019Q1 filer whose result did NOT reveal until July 8, 2019
        # (AFTER 2019Q2 quarter-end 2019-06-30T23:59:59 ET, even though BEFORE 2019Q2's July 11/20 peer taus!)
        delinquent_idx = next(i for i, r in enumerate(base_rows) if r["calendar_quarter"] == "2019Q1")
        base_rows[delinquent_idx]["target_earliest_reveal_et"] = "2019-07-08T16:30:00-04:00"

        freeze_et, _ = compute_quarter_end_training_cutoff_et(
            "2019Q2", [r for r in base_rows if r["calendar_quarter"] == "2019Q2"]
        )
        self.assertEqual(freeze_et.isoformat()[:19], "2019-06-30T23:59:59")

        scored_clean, _ = run_quarterly_revision_ladder(base_rows, include_n_gbt=False)
        poisoned = copy.deepcopy(base_rows)
        poisoned[delinquent_idx]["y_target_pp"] = 99999.0
        poisoned[delinquent_idx]["r_target_revision_pp"] = 99999.0
        scored_poisoned, _ = run_quarterly_revision_ladder(poisoned, include_n_gbt=False)

        # 2019Q2 predictions MUST be 100% immune to the July 8 delinquent 2019Q1 outcome!
        q2_clean = [r["pred_g_pp"] for r in scored_clean if r["calendar_quarter"] == "2019Q2"]
        q2_pois = [r["pred_g_pp"] for r in scored_poisoned if r["calendar_quarter"] == "2019Q2"]
        self.assertEqual(q2_clean, q2_pois)

        # Industry-subset invariance: removing SIC 36 rows from 2019Q2 (changing earliest_tau from July 11 to July 20)
        # must leave 2019Q2 SIC 35 predictions 100% unchanged because the freeze is anchored at 2019-06-30!
        subset_no_q2_sic36 = [
            r for r in base_rows if not (r["calendar_quarter"] == "2019Q2" and r["sic2"] == 36)
        ]
        scored_sub, _ = run_quarterly_revision_ladder(subset_no_q2_sic36, include_n_gbt=False)
        sic35_full = [
            r["pred_g_pp"] for r in scored_clean if r["calendar_quarter"] == "2019Q2" and r["sic2"] == 35
        ]
        sic35_sub = [
            r["pred_g_pp"] for r in scored_sub if r["calendar_quarter"] == "2019Q2" and r["sic2"] == 35
        ]
        self.assertEqual(sic35_full, sic35_sub)

    def test_s4_04_explicit_usd_guidance_withdrawn_flag_missing_lags_and_fiscal_quarter_fallback(self) -> None:
        self.assertNotIn("has_prior_guidance", O_FEATURE_NAMES)
        self.assertIn("missing_prior_guidance", O_FEATURE_NAMES)
        self.assertIn("withdrawn_prior_guidance", O_FEATURE_NAMES)
        self.assertIn("missing_own_lag_history", O_FEATURE_NAMES)

        idx_miss_lag = O_FEATURE_NAMES.index("missing_own_lag_history")
        idx_q3 = O_FEATURE_NAMES.index("is_q3")
        idx_miss_g = O_FEATURE_NAMES.index("missing_prior_guidance")
        idx_withdrawn_g = O_FEATURE_NAMES.index("withdrawn_prior_guidance")
        idx_g_diff = O_FEATURE_NAMES.index("prior_guidance_diff_from_b_pp")

        train_rows = [
            {
                "y_lag1_pp": 4.0,
                "y_lag2_pp": 3.0,
                "y_lag3_pp": 2.0,
                "y_lag4_pp": 5.0,
                "b_target_pp": 4.0,
                "has_prior_guidance": 1,
                "has_prior_usd_guidance": 1,
                "prior_guidance_yoy_pp": 7.0,
                "prior_guidance_width_pp": 2.0,
            },
            {
                "y_lag1_pp": 6.0,
                "y_lag2_pp": 5.0,
                "y_lag3_pp": 4.0,
                "y_lag4_pp": 3.0,
                "b_target_pp": 6.0,
                "has_prior_guidance": 1,
                "has_prior_usd_guidance": 1,
                "prior_guidance_yoy_pp": 8.0,
                "prior_guidance_width_pp": 1.5,
            },
        ]
        pre = TrainingFoldPreprocessor().fit(train_rows)

        # Row with percentage-only organic guidance (has_prior_guidance=1, has_prior_usd_guidance=0) + None lag + withdrawn=1
        pct_only_row = {
            "calendar_quarter": "2024Q3",
            "fiscal_quarter_hint": "",
            "y_lag1_pp": 5.0,
            "y_lag2_pp": None,
            "y_lag3_pp": float("nan"),
            "y_lag4_pp": 4.0,
            "b_target_pp": 5.0,
            "has_prior_guidance": 1,
            "has_prior_usd_guidance": 0,
            "prior_guidance_withdrawn": 1,
            "prior_guidance_yoy_pp": 45.0,
            "prior_guidance_width_pp": 5.0,
        }
        v_pct = pre.build_model_vectors(pct_only_row)["o"]
        self.assertEqual(v_pct[idx_miss_lag], 1.0)
        self.assertEqual(v_pct[idx_q3], 1.0)
        self.assertEqual(v_pct[idx_miss_g], 1.0)  # Percentage-only guidance excluded per Proposal Page 7!
        self.assertEqual(v_pct[idx_withdrawn_g], 1.0)
        self.assertAlmostEqual(v_pct[idx_g_diff], 2.5, places=5)  # Median of training USD diffs [3.0, 2.0] = 2.5

        # Explicit USD guidance row uses its exact (prior_guidance_yoy_pp - b_target_pp)
        usd_row = {
            "calendar_quarter": "2024Q2",
            "fiscal_quarter_hint": "2024Q2",
            "y_lag1_pp": 5.0,
            "y_lag2_pp": 4.0,
            "y_lag3_pp": 3.0,
            "y_lag4_pp": 2.0,
            "b_target_pp": 5.0,
            "has_prior_guidance": 1,
            "has_prior_usd_guidance": 1,
            "prior_guidance_withdrawn": 0,
            "prior_guidance_yoy_pp": 7.8,
            "prior_guidance_width_pp": 1.8,
        }
        v_usd = pre.build_model_vectors(usd_row)["o"]
        self.assertEqual(v_usd[idx_miss_lag], 0.0)
        self.assertEqual(v_usd[idx_miss_g], 0.0)
        self.assertEqual(v_usd[idx_withdrawn_g], 0.0)
        self.assertAlmostEqual(v_usd[idx_g_diff], 2.8, places=5)

    def test_s4_07_and_s4_10_zero_neural_g_dict_isolation_and_sentence_count_winsorization(self) -> None:
        base_panel = [
            {
                "row_id": "R1",
                "cik": "0001",
                "calendar_quarter": "2024Q2",
                "b_target_pp": 4.0,
                "y_lag1_pp": 4.0,
                "y_target_pp": 6.0,
                "primary_source_8k_accession": "acc-1",
                "primary_source_surprise_pp": 3.0,
            },
            {
                "row_id": "R_MISSING",
                "cik": "0002",
                "calendar_quarter": "2024Q2",
                "b_target_pp": 4.0,
                "y_lag1_pp": 4.0,
                "y_target_pp": 5.0,
                "primary_source_8k_accession": "acc-missing",
                "primary_source_surprise_pp": 2.0,
            },
        ]
        nlp_v1 = {
            "acc-1": {
                "dict_D_score": 0.60,
                "dict_C_score": 0.0,
                "dict_F_score": 0.0,
                "dict_has_any_driver_evidence": 1,
                "dict_has_offsetting_driver": 0,
                "enc_D_score": 0.15,
                "enc_C_score": 0.85,
                "enc_F_score": 0.0,
                "enc_has_any_driver_evidence": 1,
                "enc_has_offsetting_driver": 0,
                "total_narrative_sentences": 18,
                "lm_net_sentiment": 0.5,
            }
        }
        nlp_v2 = copy.deepcopy(nlp_v1)
        # Mutate neural FinBERT outputs ONLY: A_dict and G_dict must stay 100% invariant!
        nlp_v2["acc-1"]["enc_D_score"] = 0.99
        nlp_v2["acc-1"]["enc_C_score"] = 0.0
        nlp_v2["acc-1"]["enc_has_offsetting_driver"] = 1

        enr1 = attach_v2_attribution_signals_to_panel(base_panel, nlp_v1)
        enr2 = attach_v2_attribution_signals_to_panel(base_panel, nlp_v2)

        # Missing document must record source_document_missing=1 and 0 sentences (not fabricated 12!)
        self.assertEqual(enr1[1]["source_document_missing"], 1)
        self.assertEqual(enr1[1]["source_total_sentences"], 0)

        pre = TrainingFoldPreprocessor(q_low=0.05, q_high=0.95).fit(
            [{"source_total_sentences": k, "primary_source_surprise_pp": 2.0} for k in range(5, 35)]
        )
        vec1 = pre.build_model_vectors(enr1[0])
        vec2 = pre.build_model_vectors(enr2[0])
        self.assertEqual(vec1["a_dict"], vec2["a_dict"])
        self.assertEqual(vec1["g_dict"], vec2["g_dict"])
        self.assertNotEqual(vec1["a"], vec2["a"])

        # Pre-product capping of log1p_sentence_count before forming s * log1p_sentences in G_capacity
        _, hi_log_sents = pre.bounds_["log1p_sentence_count"]
        vec_giant = pre.build_model_vectors(
            {"primary_source_surprise_pp": 2.0, "source_total_sentences": 999999, "source_D_score": 0.5}
        )
        self.assertAlmostEqual(vec_giant["g_capacity"][-2], 2.0 * hi_log_sents, places=6)

    def test_s4_01_05_08_09_11_qc_gates_csv_scorers_pit_scanner_sha256_tamper_and_sealed_lock(self) -> None:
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

    def test_s4_06_challenge1_identity_permutation_solver_parity_at_small_lambda(self) -> None:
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


if __name__ == "__main__":
    unittest.main()
