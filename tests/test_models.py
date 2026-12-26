"""Regression, trees, and the models of both studies on made-up rows with a known answer."""

import copy
from datetime import date, timedelta
from pathlib import Path
import random
import tempfile
import unittest
import zipfile

from earnings_readthrough.all_peers_models import (
    NullSpaceProjector, attach_nlp_signals_to_panel, extract_embeddings_by_accession,
    run_expanding_window_baselines, run_expanding_window_transfer_models,
    tune_baseline_hyperparameters_on_validation, tune_transfer_hyperparameters_on_validation,
)
from earnings_readthrough.all_peers_tests import (
    run_f1_explanation_shuffle_placebo, run_f2_wrong_sector_peer_placebo, run_f4_peer_arrival_progression,
)
from earnings_readthrough.clock import compute_quarter_end_training_cutoff_et
from earnings_readthrough.config import load_protocol
from earnings_readthrough.evaluation import evaluate_model_ladder, filter_evaluation_slice
from earnings_readthrough.evidence import attach_v2_attribution_signals_to_panel
from earnings_readthrough.hypothesis_tests import (
    extract_f5_wins_and_failures_casebook, run_v2_predetermined_challenges,
)
from earnings_readthrough.models import (
    O_FEATURE_NAMES, PureDepth3HuberGBT, RegularizedHuberModel, TrainingFoldPreprocessor,
    run_quarterly_revision_ladder, tune_v2_common_penalty_and_gbt_on_validation,
)
from earnings_readthrough.panel import assemble_point_in_time_panel
from earnings_readthrough.report import export_interactive_forecast_inspector, export_results_bundle

from fake_sec import made_up_rows


class FirstPeerModelTests(unittest.TestCase):
    def test_huber_regression_reaches_its_optimum(self):
        """Also with no inputs, where the answer is the robust centre and not the mean, and with weights, which must act
        like repeated rows.
        """
        rng = random.Random(20261224)
        n = 40  # Even sample size tests statistics.median parity
        x_rows = []
        y_vals = []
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

    def test_trees_find_large_jumps_despite_outliers(self):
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

    def test_results_revealed_after_quarter_end_are_not_learned_from(self):
        """Leaving out one industry must not change the other's forecasts either."""
        rng = random.Random(77)
        base_rows = []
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

    def test_dollar_guidance_withdrawn_guidance_and_missing_history(self):
        """Percentage-only guidance does not count as guidance."""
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

    def test_the_word_rule_model_ignores_the_text_model(self):
        """A missing document has zero sentences, and sentence counts are capped before they are multiplied."""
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

    def test_the_conditional_model_wins_when_reasons_matter(self):
        """On made-up rows. Tuning must not react to changed test results."""
        # 1) Pre-product winsorization check
        tr = [{"primary_source_surprise_pp": float(x)} for x in range(-10, 11)]
        pre = TrainingFoldPreprocessor(q_low=0.05, q_high=0.95).fit(tr)
        _, hi_s = pre.bounds_["primary_source_surprise_pp"]
        v_ext = pre.build_model_vectors({"primary_source_surprise_pp": 999.0, "source_D_score": 0.8})
        self.assertAlmostEqual(v_ext["g"][-2], hi_s * 0.8, places=6)

        # 2) Validation-only common lambda* & GBT tree tuning is 100% immune to test outcome corruption
        rows = made_up_rows()
        hp = tune_v2_common_penalty_and_gbt_on_validation(rows, gbt_iter_grid=(25,))
        poisoned = copy.deepcopy(rows)
        for r in poisoned:
            if r["split_name"] == "historical_test":
                r["y_target_pp"] = 99999.0
                r["r_target_revision_pp"] = 99999.0
        hp_poisoned = tune_v2_common_penalty_and_gbt_on_validation(poisoned, gbt_iter_grid=(25,))
        self.assertEqual(hp.common_l2_penalty, hp_poisoned.common_l2_penalty)
        self.assertEqual(hp.gbt_n_estimators, hp_poisoned.gbt_n_estimators)

        # 3) Conditional G beats A, N, N_GBT, and G_capacity under identical common_l2_penalty
        scored, diag = run_quarterly_revision_ladder(
            rows, common_l2_penalty=0.1, gbt_n_estimators=25
        )
        test_sl = filter_evaluation_slice(scored, ("historical_test",), require_announced_peer=True)
        rep = evaluate_model_ladder(
            test_sl,
            model_keys=("p", "o", "n", "n_gbt", "a", "g_capacity", "g_dict", "g"),
            benchmark_key="a",
            n_boot=500,
        )
        m = rep["models"]
        self.assertLess(m["g"]["quarter_equal_mae_pp"], m["a"]["quarter_equal_mae_pp"] - 1.0)
        self.assertLess(m["g"]["quarter_equal_mae_pp"], m["n"]["quarter_equal_mae_pp"] - 1.0)
        self.assertLess(m["g"]["quarter_equal_mae_pp"], m["n_gbt"]["quarter_equal_mae_pp"] - 1.0)
        self.assertLess(m["g"]["quarter_equal_mae_pp"], m["g_capacity"]["quarter_equal_mae_pp"] - 1.0)
        self.assertGreater(m["g"]["circular_2q_boot_95ci_pp"][0], 0.5)
        self.assertGreater(m["g"]["qtz_panel_epa_t_stat"], 2.0)

        # 4) Predetermined Challenges 01-03 + H2 slopes + Bundle & HTML Inspector
        suite = run_v2_predetermined_challenges(
            scored,
            eval_splits=("historical_test",),
            n_permutations=10,
            common_l2_penalty=0.1,
        )
        self.assertTrue(suite["headline_decision_criteria"]["headline_h1_supported"])
        self.assertEqual(suite["challenge_01_source_explanation_shuffle"]["movable_source_fraction"], 1.0)
        self.assertTrue(suite["challenge_01_source_explanation_shuffle"]["exceeds_95th_percentile"])
        self.assertTrue(suite["h2_directional_transfer_slopes"]["h2_directional_ordering_supported"])
        self.assertGreater(
            suite["challenge_03_episode_and_dominance"]["true_out_of_sic2_refitted_loso"]["zero_shot_on_sic_36"][
                "g_vs_a_gain_pp"
            ],
            0.5,
        )

        with tempfile.TemporaryDirectory() as tmpd:
            html_p = export_interactive_forecast_inspector(scored, Path(tmpd) / "inspector.html")
            self.assertTrue(html_p.exists())
            self.assertIn("Cumulative Forecast Revision Ladder", html_p.read_text(encoding="utf-8"))

            zpath = export_results_bundle(
                scored_rows=scored,
                summary_tables={"v2_sealed_historical_test_2022_2025": rep},
                model_diagnostics=diag,
                falsification_report=suite,
                casebook={},
                out_dir=Path(tmpd) / "bundle",
                h2_directional_slopes=suite["h2_directional_transfer_slopes"],
                include_interactive_inspector=True,
            )
            with zipfile.ZipFile(zpath, "r") as zf:
                znames = set(zf.namelist())
                self.assertIn("interactive_readthrough_inspector.html", znames)
                self.assertIn("h2_directional_slopes.json", znames)
                self.assertIn("RESULTS_SUMMARY.md", znames)


class AllPeersModelTests(unittest.TestCase):
    def test_projection_removes_nuisance_directions_exactly(self):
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

    def test_reasons_beat_numbers_and_shuffled_reasons(self):
        """Half of the peers' shocks are shared demand (+) and half are market share taken from others (-)."""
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

    def test_tuning_never_sees_the_test_years_and_signs_are_right(self):
        """Changing the 2024 and 2025 results must not change the tuning."""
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


if __name__ == "__main__":
    unittest.main()
