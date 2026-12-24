"""Protocol V2 Econometric & NLP Tests: Scoped Attribution, Revision Ladder, QC Gates, Challenges 01-03 & Inspector.

Covers Phases 4, 5, 6, and 7 of the V2 Master Plan in zero-dependency Python 3.11+:
  1. Exact `[char_start:char_end]` 3-sentence segmentation blocking safe-harbor risk bullets (`TXN`),
     share buybacks (`LUV`), and forward outlook / fuel expenses (`DAL`).
  2. Caterpillar Q3 2019 clause-localized offsetting-driver polarity (`has_offsetting_driver == 1`,
     `D_score == 0.0` on negative headline surprise) and strict Page 6 `"DO NOT INFER"` boundaries.
  3. Disjoint-issuer (`CIK`-disjoint) outcome-blind annotation bundles and frozen multi-label `(D, C, F)`
     logistic heads + F1 threshold calibration.
  4. Training-fold p01/p99 pre-product winsorization and validation-only common-penalty `lambda*`
     holdout mutation immunity.
  5. Conditional `Model G` (`A + s*D + s*C`) beating `Model A`, `Model N`, `N_GBT` (depth-3 Huber trees),
     and `G_capacity` (`A + s*length + s*has_evidence`) under identical ridge penalty `lambda*`.
  6. Pre-Test QC Gate 3 automatic `drop C -> ("D",)` contingency and `H2` withholding before test.
  7. 2Q & 4Q circular block bootstrap, Qu-Timmermann-Zhu Panel EPA, 3-way clustered SEs, Challenge 01
     within-`(SIC2, Quarter)` joint `A & G` source shuffle (zero cross-industry merging), Challenge 03
     true out-of-SIC2 refitted LOSO, matched-quarter `H2` slopes, Figure 5 bundle export, and standalone
     zero-server `interactive_readthrough_inspector.html`.
"""

from __future__ import annotations

import copy
from pathlib import Path
import random
import tempfile
import unittest
import zipfile

from earnings_readthrough.config import QCGatesConfig
from earnings_readthrough.eval.bundle_exporter import export_results_bundle
from earnings_readthrough.eval.h2_slopes import evaluate_h2_directional_transfer_slopes
from earnings_readthrough.eval.interactive_inspector import export_interactive_forecast_inspector
from earnings_readthrough.eval.metrics import (
    circular_block_bootstrap_ci,
    evaluate_model_ladder,
    filter_evaluation_slice,
    qu_timmermann_zhu_panel_epa_test,
)
from earnings_readthrough.eval.qc_gates import (
    compute_cohens_kappa_binary,
    evaluate_pre_test_qc_gates,
    load_pre_test_qc_decision,
    save_pre_test_qc_decision,
)
from earnings_readthrough.eval.stress_tests import (
    run_v2_challenge1_source_explanation_shuffle,
    run_v2_predetermined_challenges,
)
from earnings_readthrough.models.revision_ladder import (
    TrainingFoldPreprocessor,
    run_quarterly_revision_ladder,
    tune_v2_common_penalty_and_gbt_on_validation,
)
from earnings_readthrough.nlp.annotation_workflow import (
    build_outcome_blind_annotation_bundles,
    export_annotation_csv_sheets,
)
from earnings_readthrough.nlp.dictionary_attribution import extract_release_attribution_dictionary_v2
from earnings_readthrough.nlp.frozen_encoder_window import MultiLabelDCFWindowHeads
from earnings_readthrough.nlp.window_segmenter import build_release_evidence_windows


class V2AdditiveVsConditionalTests(unittest.TestCase):
    def test_exact_offset_window_segmenter_blocks_outlook_buybacks_fuel_and_safe_harbor(self) -> None:
        prose = (
            "Second quarter revenue increased 14% driven by strong construction activity and customer demand across North America. "
            "During the quarter, we executed a $750 million accelerated share repurchase program and paid dividends. "
            "Adjusted fuel price of $2.64 per gallon included a 5 cent refinery benefit. "
            "As we move into 2025, we expect third quarter revenue growth of 8% to 10%. "
            "• Market demand that differs from forecasts;"
        )
        wins = build_release_evidence_windows(prose, accession_number="acc-scope", ticker="TEST")
        self.assertEqual(len(wins), 5)
        for w in wins:
            self.assertEqual(prose[w.char_start : w.char_end], w.center_sentence)

        # Only sentence 0 is an eligible current-quarter top-line sales window!
        self.assertTrue(wins[0].is_eligible_sales_window)
        self.assertFalse(wins[1].is_eligible_sales_window)  # Buyback / ASR blocked
        self.assertFalse(wins[2].is_eligible_sales_window)  # Fuel expense blocked
        self.assertFalse(wins[3].is_eligible_sales_window)  # Forward guidance blocked
        self.assertFalse(wins[4].is_eligible_sales_window)  # Risk bullet blocked

    def test_caterpillar_offsetting_driver_polarity_and_do_not_infer_boundaries(self) -> None:
        # 1) Exact Caterpillar Q3 2019 CEO Jim Umpleby structure (-5.57% headline sales decline)
        cat_prose = (
            "Third-quarter 2019 sales and revenues were $12.8 billion, down 6% from the third quarter of 2018. "
            "Our volumes declined as dealers reduced their inventories, and end-user demand, while positive, "
            "was lower than our expectations."
        )
        cat_attr = extract_release_attribution_dictionary_v2(
            cat_prose, cik="0000018230", accession_number="cat-19q3", headline_yoy_growth_pp=-5.57
        )
        self.assertEqual(cat_attr.D_score, 0.0)  # Positive demand MUST NOT amplify negative surprise!
        self.assertEqual(cat_attr.has_offsetting_driver, 1)
        self.assertGreater(cat_attr.offsetting_D_score, 0.70)
        self.assertEqual(cat_attr.has_channel_inventory, 1)

        # 2) Proposal Page 6 "DO NOT INFER" boundaries:
        #    - Own sales/orders rising alone without end-market demand cue != D
        #    - Generic "new product launch drove strong growth" without market-share/displacement != C
        no_infer_prose = (
            "Quarterly net sales rose 12% and backlog increased sequentially. "
            "Our new product portfolio delivered strong growth and industry-leading margins."
        )
        ni_attr = extract_release_attribution_dictionary_v2(
            no_infer_prose, accession_number="no-infer", headline_yoy_growth_pp=12.0
        )
        self.assertEqual(ni_attr.D_score, 0.0)
        self.assertEqual(ni_attr.C_score, 0.0)
        self.assertEqual(ni_attr.no_driver_evidence_distinct_from_error, 1)
        self.assertEqual(ni_attr.document_missing_or_corrupt, 0)

    def test_disjoint_issuer_outcome_blind_annotation_and_frozen_logistic_heads(self) -> None:
        releases = []
        for idx, (cik, yr) in enumerate(
            [
                ("0001", 2014),
                ("0002", 2015),
                ("0003", 2016),
                ("0004", 2016),
                ("0005", 2017),
                ("0006", 2019),
            ]
        ):
            releases.append(
                {
                    "cik": cik,
                    "ticker": f"TK{idx}",
                    "entity_name": f"Firm {idx} Corp",
                    "accession_number": f"acc-{cik}-{yr}",
                    "matched_period_end": f"{yr}-06-30",
                    "clean_narrative": (
                        "Quarterly revenue grew 11% due to stronger end-market demand across industrial customers. "
                        "We gained market share by displacing competing legacy systems."
                    ),
                }
            )
        bundle = build_outcome_blind_annotation_bundles(
            releases, train_window_budget=10, dev_window_budget=4, audit_release_budget=2
        )
        tr_ciks = {w["cik"] for w in bundle["train_windows"]}
        dv_ciks = {w["cik"] for w in bundle["dev_windows"]}
        au_ciks = {r["cik"] for r in bundle["audit_releases"]}
        self.assertFalse(tr_ciks & dv_ciks)
        self.assertFalse(tr_ciks & au_ciks)
        self.assertFalse(dv_ciks & au_ciks)

        with tempfile.TemporaryDirectory() as tmpd:
            paths = export_annotation_csv_sheets(bundle, tmpd)
            self.assertTrue(paths["train_windows"].exists())
            self.assertTrue(paths["audit_releases"].exists())

        # Fit frozen-encoder multi-label logistic heads + threshold calibration in pure Python
        rng = random.Random(17)
        tr_embs, tr_lbls = [], []
        dv_embs, dv_lbls = [], []
        for split_i in range(90):
            d_y = 1 if split_i % 3 == 0 else 0
            c_y = 1 if split_i % 3 == 1 else 0
            f_y = 1 if split_i % 3 == 2 else 0
            vec = [
                1.8 * d_y + rng.gauss(0, 0.3),
                1.8 * c_y + rng.gauss(0, 0.3),
                1.8 * f_y + rng.gauss(0, 0.3),
                rng.gauss(0, 0.5),
            ]
            if split_i < 60:
                tr_embs.append(vec)
                tr_lbls.append((d_y, c_y, f_y))
            else:
                dv_embs.append(vec)
                dv_lbls.append((d_y, c_y, f_y))

        heads = MultiLabelDCFWindowHeads(l2_penalty=0.1).fit_and_calibrate(tr_embs, tr_lbls, dv_embs, dv_lbls)
        assert heads.dev_metrics_ is not None
        self.assertGreater(heads.dev_metrics_["D"]["f1"], 0.85)
        self.assertGreater(heads.dev_metrics_["C"]["f1"], 0.85)

    def _build_synthetic_v2_panel(self, seed: int = 314) -> list[dict]:
        rng = random.Random(seed)
        rows = []
        quarters = [
            ("2017Q1", "train", "2017-04-18", "2017-05-06"),
            ("2017Q2", "train", "2017-07-18", "2017-08-06"),
            ("2017Q3", "train", "2017-10-18", "2017-11-06"),
            ("2017Q4", "train", "2018-01-18", "2018-02-06"),
            ("2018Q1", "train", "2018-04-18", "2018-05-06"),
            ("2018Q2", "train", "2018-07-18", "2018-08-06"),
            ("2018Q3", "train", "2018-10-18", "2018-11-06"),
            ("2018Q4", "train", "2019-01-18", "2019-02-06"),
            ("2020Q1", "validation", "2020-04-18", "2020-05-06"),
            ("2020Q2", "validation", "2020-07-18", "2020-08-06"),
            ("2020Q3", "validation", "2020-10-18", "2020-11-06"),
            ("2020Q4", "validation", "2021-01-18", "2021-02-06"),
            ("2022Q1", "historical_test", "2022-04-18", "2022-05-06"),
            ("2022Q2", "historical_test", "2022-07-18", "2022-08-06"),
            ("2022Q3", "historical_test", "2022-10-18", "2022-11-06"),
            ("2022Q4", "historical_test", "2023-01-18", "2023-02-06"),
        ]
        for cq, sp, tau_d, rev_d in quarters:
            for s2 in (35, 36):
                for src_k in range(4):
                    regime = "D" if (src_k % 2 == 0) else "C"
                    s = rng.uniform(-7.5, 7.5)
                    d_sc = 0.90 if regime == "D" else 0.0
                    c_sc = 0.90 if regime == "C" else 0.0
                    for t_sub in range(2):
                        tid = s2 * 100 + src_k * 2 + t_sub
                        b_iq = rng.uniform(-3.0, 11.0)
                        rev = (
                            -0.22 * b_iq
                            + 0.15 * s
                            + 0.65 * s * d_sc
                            - 0.75 * s * c_sc
                            + rng.gauss(0.0, 0.25)
                        )
                        rows.append(
                            {
                                "row_id": f"{tid}_{cq}",
                                "cik": f"{tid:010d}",
                                "ticker": f"T{tid}",
                                "sic": s2 * 100 + 31,
                                "sic2": s2,
                                "sector": f"sic_{s2}",
                                "period_end": f"{cq[:4]}-06-30",
                                "calendar_quarter": cq,
                                "fiscal_quarter_hint": f"Q{cq[-1]}",
                                "split_name": sp,
                                "forecast_tau_et": f"{tau_d}T23:59:59-04:00",
                                "target_earliest_reveal_et": f"{rev_d}T08:00:00-04:00",
                                "num_announced_tnic_peers": 1,
                                "sigma_i_pp": 3.0,
                                "b_target_pp": b_iq,
                                "y_lag1_pp": b_iq,
                                "y_lag2_pp": b_iq * 0.5,
                                "y_lag3_pp": 2.0,
                                "y_lag4_pp": 3.0,
                                "log_prior_year_rev": 20.5,
                                "days_since_quarter_close": 18.0,
                                "y_target_pp": b_iq + rev,
                                "r_target_revision_pp": rev,
                                "is_recast_denominator": 1 if (src_k == 3 and t_sub == 1) else 0,
                                "primary_source_cik": f"SRC_{s2}_{src_k}",
                                "primary_source_ticker": f"S{s2}{src_k}",
                                "primary_source_8k_accession": f"ACC_{s2}_{cq}_{src_k}",
                                "primary_source_b_pp": 3.0,
                                "primary_source_surprise_pp": s,
                                "primary_source_yoy_pp": 3.0 + s,
                                "primary_source_log_prior_rev": 21.0,
                                "primary_source_cosine": 0.48,
                                "other_early_sic2_count": 3,
                                "other_early_sic2_median_surprise_pp": 0.0,
                                "source_D_score": d_sc,
                                "source_C_score": c_sc,
                                "source_F_score": 0.0,
                                "source_dict_D_score": d_sc,
                                "source_dict_C_score": c_sc,
                                "source_dict_F_score": 0.0,
                                "source_has_any_driver_evidence": 1,
                                "source_has_offsetting_driver": 0,
                                "primary_source_basis_differs": 0,
                                "source_total_sentences": 12,
                                "source_lm_net_tone": 0.12 if s > 0 else -0.12,
                                "source_D_span_text": "End-market demand rose." if d_sc > 0 else "",
                                "source_C_span_text": "Customers switched from rivals." if c_sc > 0 else "",
                            }
                        )
        return rows

    def test_pre_product_winsorization_holdout_immunity_and_conditional_g_beats_all_benchmarks(self) -> None:
        # 1) Pre-product winsorization check
        tr = [{"primary_source_surprise_pp": float(x)} for x in range(-10, 11)]
        pre = TrainingFoldPreprocessor(q_low=0.05, q_high=0.95).fit(tr)
        _, hi_s = pre.bounds_["primary_source_surprise_pp"]
        v_ext = pre.build_model_vectors({"primary_source_surprise_pp": 999.0, "source_D_score": 0.8})
        self.assertAlmostEqual(v_ext["g"][-2], hi_s * 0.8, places=6)

        # 2) Validation-only common lambda* & GBT tree tuning is 100% immune to test outcome corruption
        rows = self._build_synthetic_v2_panel()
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

    def test_pre_test_qc_gate3_automatic_c_drop_contingency_and_singleton_sic2_isolation(self) -> None:
        rows = self._build_synthetic_v2_panel(seed=99)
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


if __name__ == "__main__":
    unittest.main()
