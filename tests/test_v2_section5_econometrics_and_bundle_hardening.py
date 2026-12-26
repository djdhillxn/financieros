"""Round 5 (Section 5) Regression Tests: Econometric Inference, Challenges 01-03, H2 Slopes, Inspector & Paper Package.

Covers `S5-01` through `S5-09`:
  1. `S5-01`: Exact `student_t_two_sided_p`, Lazarus-Lewis-Stock-Watson (2018) Equal-Weighted Cosine (`EWC`) HAR,
     and Qu-Timmermann-Zhu (2024) Conditional Panel EPA invariance to firm fixed effects (`sum_i mu_i = 0`)
     without double-counting or normal over-rejection.
  2. `S5-02`: Equal-quarter-weighted (`w_{i,q} = 1 / (Q N_q)`) 2-way & 3-way `(Target, Source, Quarter)`
     clustered SEs testing Proposal Page 8's exact `Delta` estimand + symmetric `_linear_quantile`.
  3. `S5-03`: Closing the missing/unmovable Challenge 01 loophole in `evaluate_v2_headline_decision_criteria`
     and wiring `empirical_outcome_taxonomy` into `run_v2_predetermined_challenges`.
  4. `S5-04`: Distinct primary-source disclosure deduplication in `evaluate_h2_directional_transfer_slopes`
     (immune to target fan-out) and separate `H2a` ordering vs. `H2b` negative-competition tests.
  5. `S5-05`: V2 `Model G vs Model A` casebook ranking, 2 detailed failure cases in `RESULTS_SUMMARY.md`,
     and complete bundle masking when QC Gate 3 halts language claims (`numerical_and_extraction_only`).
  6. `S5-06`: Challenge 01 permutation-space capacity diagnostics and Challenge 03 EDT `-04:00` `+2bd`
     lead-time & recast-free refit sensitivities.
  7. `S5-07`: Interactive HTML Inspector quote/U+2028/XSS hardening (zero inline `onclick`) and full V2
     waterfall (`A_dict`, `G_capacity`, `basis_differs`, `mixed_segment_scope`, Equal-Quarter `Delta`).
  8. `S5-08` & `S5-09`: Proposal Page 10 Paper Package completeness (`panel_predictions.csv`,
     `cohort_flow_table.csv`, `ANNOTATION_GUIDE_V2.md`, `reproducibility_manifest.json`, zero-dependency
     vector SVGs) and `colab_cli.py` dynamic `default_start_year = 2011` + `colab_pipeline.ipynb` validity.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import math
from pathlib import Path
import random
import tempfile
import unittest
import zipfile

from earnings_readthrough.config import load_protocol
from earnings_readthrough.eval.bundle_exporter import export_results_bundle
from earnings_readthrough.eval.h2_slopes import evaluate_h2_directional_transfer_slopes
from earnings_readthrough.eval.interactive_inspector import export_interactive_forecast_inspector
from earnings_readthrough.eval.metrics import (
    _linear_quantile,
    evaluate_model_ladder,
    evaluate_v2_headline_decision_criteria,
    ewc_har_mean_test,
    filter_evaluation_slice,
    qu_timmermann_zhu_panel_epa_test,
    student_t_two_sided_p,
    three_way_clustered_mean_se,
)
from earnings_readthrough.eval.qc_gates import mask_unsealed_language_outputs_for_gate3_halt
from earnings_readthrough.eval.stress_tests import (
    extract_f5_wins_and_failures_casebook,
    run_v2_challenge1_source_explanation_shuffle,
    run_v2_challenge3_episode_and_dominance_sensitivities,
    run_v2_predetermined_challenges,
)
from earnings_readthrough.models.revision_ladder import run_quarterly_revision_ladder


REPO_ROOT = Path(__file__).resolve().parents[1]


def _build_rich_v2_panel(
    *,
    seed: int = 2026,
    c_slope: float = -0.65,
    n_c_sources_per_q: int = 2,
    targets_per_source: int = 2,
    singleton_cells_only: bool = False,
) -> list[dict]:
    rng = random.Random(seed)
    rows: list[dict] = []
    quarters = [
        ("2017Q1", "train", "2017-03-31", "2017-04-17", "2017-05-05"),
        ("2017Q2", "train", "2017-06-30", "2017-07-17", "2017-08-05"),
        ("2017Q3", "train", "2017-09-30", "2017-10-17", "2017-11-05"),
        ("2017Q4", "train", "2017-12-31", "2018-01-17", "2018-02-05"),
        ("2018Q1", "train", "2018-03-31", "2018-04-17", "2018-05-05"),
        ("2018Q2", "train", "2018-06-30", "2018-07-17", "2018-08-05"),
        ("2018Q3", "train", "2018-09-30", "2018-10-17", "2018-11-05"),
        ("2018Q4", "train", "2018-12-31", "2019-01-17", "2019-02-05"),
        ("2020Q1", "validation", "2020-03-31", "2020-04-17", "2020-05-05"),
        ("2020Q2", "validation", "2020-06-30", "2020-07-17", "2020-08-05"),
        ("2020Q3", "validation", "2020-09-30", "2020-10-17", "2020-11-05"),
        ("2020Q4", "validation", "2020-12-31", "2021-01-17", "2021-02-05"),
        ("2022Q1", "historical_test", "2022-03-31", "2022-04-18", "2022-05-09"),
        ("2022Q2", "historical_test", "2022-06-30", "2022-07-18", "2022-08-09"),
        ("2022Q3", "historical_test", "2022-09-30", "2022-10-18", "2022-11-09"),
        ("2022Q4", "historical_test", "2022-12-31", "2023-01-18", "2023-02-09"),
    ]
    for cq, sp, pe_d, tau_d, rev_d in quarters:
        is_edt = cq[-2:] in {"Q1", "Q2", "Q3"}
        tz_suf = "-04:00" if is_edt else "-05:00"
        for s2 in (35, 36):
            n_src = 1 if singleton_cells_only else (2 + n_c_sources_per_q)
            for src_k in range(n_src):
                is_d = src_k < (1 if singleton_cells_only else 2)
                s = rng.uniform(-7.0, 7.0)
                if abs(s) < 1.5:
                    s = 3.5 if s >= 0 else -3.5
                d_sc = 0.88 if is_d else 0.0
                c_sc = 0.0 if is_d else 0.86
                for t_sub in range(targets_per_source):
                    tid = s2 * 1000 + src_k * 10 + t_sub
                    b_iq = rng.uniform(-2.0, 9.0)
                    noise = rng.gauss(0.0, 0.25)
                    # Inject two realistic unexpected counter-regime shocks in historical_test to generate failure cases
                    if sp == "historical_test" and s2 == 36 and src_k == 0 and t_sub == 1 and cq in {"2022Q2", "2022Q4"}:
                        noise = -1.6 * s
                    rev = -0.20 * b_iq + 0.15 * s + 0.65 * s * d_sc + c_slope * s * c_sc + noise
                    rows.append(
                        {
                            "row_id": f"{tid}_{cq}",
                            "clock_mode": "first_peer_plus_1bd",
                            "cik": f"{tid:010d}",
                            "ticker": f"T{tid}",
                            "sic": s2 * 100 + 31,
                            "sic2": s2,
                            "sector": f"sic_{s2}",
                            "period_end": pe_d,
                            "calendar_quarter": cq,
                            "tau_month": tau_d[:7],
                            "fiscal_quarter_hint": f"Q{cq[-1]}",
                            "split_name": sp,
                            "graph_as_of_date": pe_d,
                            "latest_10k_accession_pit": f"0000{tid}-21-000001",
                            "tnic_hhi": 0.25,
                            "primary_source_available_et": f"{tau_d[:8]}15T16:10:00{tz_suf}",
                            "forecast_tau_et": f"{tau_d}T23:59:59{tz_suf}",
                            "target_earliest_reveal_et": f"{rev_d}T08:00:00{tz_suf}",
                            "num_announced_tnic_peers": 1,
                            "num_strict_aligned_peers": 1,
                            "num_staggered_peers": 0,
                            "sigma_i_pp": 3.0,
                            "b_target_pp": round(b_iq, 4),
                            "y_lag1_pp": round(b_iq, 4),
                            "y_lag2_pp": round(0.5 * b_iq, 4),
                            "y_lag3_pp": 2.0,
                            "y_lag4_pp": 3.0,
                            "log_prior_year_rev": 20.4,
                            "days_since_quarter_close": 18.0,
                            "actual_days_until_target_reports": 21,
                            "y_target_pp": round(b_iq + rev, 4),
                            "orig_vintage_y_target_pp": round(b_iq + rev, 4),
                            "r_target_revision_pp": round(rev, 4),
                            "is_recast_denominator": 1 if (src_k == n_src - 1 and t_sub == 1 and not singleton_cells_only) else 0,
                            "recast_wedge_pp": 0.0,
                            "has_discontinued_ops_tag": 0,
                            "primary_source_cik": f"SRC_{s2}_{src_k}",
                            "primary_source_ticker": f"S{s2}{src_k}",
                            "primary_source_8k_accession": f"0001-{s2}-{cq}-{src_k}",
                            "primary_source_ex99_sha256": f"sha256_{s2}_{cq}_{src_k}",
                            "primary_source_b_pp": 3.0,
                            "primary_source_surprise_pp": round(s, 4),
                            "primary_source_yoy_pp": round(3.0 + s, 4),
                            "primary_source_log_prior_rev": 21.0,
                            "primary_source_cosine": 0.45,
                            "primary_source_shared_terms": "hydraulic_pumps;industrial_valves",
                            "primary_source_sign_mismatch": int((3.0 + s > 0 and s < 0) or (3.0 + s < 0 and s > 0)),
                            "primary_source_basis_differs": 1 if src_k == 0 else 0,
                            "primary_source_is_recast": 0,
                            "other_early_sic2_count": 2,
                            "other_early_sic2_median_surprise_pp": 0.0,
                            "source_D_score": d_sc,
                            "source_C_score": c_sc,
                            "source_F_score": 0.0,
                            "source_dict_D_score": d_sc,
                            "source_dict_C_score": c_sc,
                            "source_dict_F_score": 0.0,
                            "source_has_any_driver_evidence": 1,
                            "source_has_offsetting_driver": 0,
                            "source_has_mixed_segment_scope": 1 if t_sub == 0 else 0,
                            "source_total_sentences": 14,
                            "source_lm_net_tone": 0.14 if s > 0 else -0.14,
                            "source_D_span_text": "Construction demand strengthened across North America." if d_sc > 0 else "",
                            "source_C_span_text": "Customers switched from competing manufacturers." if c_sc > 0 else "",
                            "source_F_span_text": "",
                            "source_offsetting_span_text": "",
                        }
                    )
    return rows


class Section5EconometricsAndBundleHardeningTests(unittest.TestCase):
    def test_s5_01_student_t_ewc_har_and_qtz_firm_heterogeneity_invariance(self) -> None:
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

    def test_s5_02_equal_quarter_weighted_three_way_clustered_se_and_linear_quantiles(self) -> None:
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

    def test_s5_03_headline_decision_blocks_missing_or_unmovable_challenge01_and_classifies_taxonomy(self) -> None:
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
        panel = _build_rich_v2_panel(seed=11)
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

    def test_s5_04_h2_slopes_distinct_source_deduplication_and_h2a_h2b_separation(self) -> None:
        # 1. Target fan-out trap: 1 C source release fanned out to 8 targets across only 2 quarters
        #    -> 16 target rows with C > 0, YET only 2 distinct C source disclosures (< 5 required)!
        fanout_rows = _build_rich_v2_panel(seed=55, n_c_sources_per_q=0, targets_per_source=4)
        # Turn just TWO distinct sources in 2018Q1 & 2018Q2 into C sources (8 target rows total, 2 distinct releases)
        seen_c_accns: set[str] = set()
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
        att_rows = _build_rich_v2_panel(seed=88, c_slope=-0.08)  # Net C slope ~ +0.15 - 0.08*0.86 > 0
        h2_att = evaluate_h2_directional_transfer_slopes(att_rows, n_boot=400)
        self.assertTrue(h2_att["h2_evaluated"])
        self.assertTrue(h2_att["h2a_directional_ordering_supported"])
        self.assertFalse(h2_att["h2b_negative_competitive_transfer_supported"])
        self.assertEqual(
            h2_att["competitive_transfer_regime"],
            "attenuated_or_null_transfer_relative_to_shared_demand",
        )

        # 3. Genuinely negative competition (-0.75): BOTH H2a and H2b True
        neg_rows = _build_rich_v2_panel(seed=89, c_slope=-0.85)
        h2_neg = evaluate_h2_directional_transfer_slopes(neg_rows, n_boot=400)
        self.assertTrue(h2_neg["h2a_directional_ordering_supported"])
        self.assertTrue(h2_neg["h2b_negative_competitive_transfer_supported"])
        self.assertEqual(h2_neg["competitive_transfer_regime"], "genuinely_negative_competitive_transfer")

    def test_s5_05_v2_casebook_g_vs_a_failure_cases_and_gate3_bundle_masking(self) -> None:
        panel = _build_rich_v2_panel(seed=2026)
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

    def test_s5_06_challenge01_permutation_entropy_and_challenge03_edt_2bd_and_recast_refit(self) -> None:
        # Singleton-only panel must report 0 movable cells and exceeds_95th_percentile == False
        sing_rows = _build_rich_v2_panel(seed=33, singleton_cells_only=True)
        c1_sing = run_v2_challenge1_source_explanation_shuffle(
            sing_rows, ("historical_test",), n_permutations=8
        )
        self.assertEqual(c1_sing["n_movable_sources"], 0)
        self.assertFalse(c1_sing["exceeds_95th_percentile"])
        self.assertFalse(c1_sing["cell_size_diagnostics"]["permutation_space_sufficient_for_5pct_test"])

        # Rich panel Challenge 01 & Challenge 03
        panel = _build_rich_v2_panel(seed=44)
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

    def test_s5_07_interactive_inspector_quote_escaping_and_full_v2_waterfall(self) -> None:
        panel = _build_rich_v2_panel(seed=71)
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

    def test_s5_08_and_s5_09_paper_package_completeness_and_cli_start_year_resolution(self) -> None:
        panel = _build_rich_v2_panel(seed=2026)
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
        spec = importlib.util.spec_from_file_location("colab_cli_mod", REPO_ROOT / "scripts" / "colab_cli.py")
        assert spec and spec.loader
        cli_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli_mod)

        parser = cli_mod.build_parser()
        args_v2 = parser.parse_args(["--config", str(REPO_ROOT / "configs" / "protocol_v2.toml"), "ingest-panel"])
        cfg_v2 = load_protocol(REPO_ROOT / "configs" / "protocol_v2.toml")
        self.assertIsNone(args_v2.start_year)
        self.assertEqual(cli_mod._resolve_start_year(args_v2, cfg_v2), 2011)

        args_v1 = parser.parse_args(["--config", str(REPO_ROOT / "configs" / "protocol_v1.toml"), "ingest-panel"])
        cfg_v1 = load_protocol(REPO_ROOT / "configs" / "protocol_v1.toml")
        self.assertEqual(cli_mod._resolve_start_year(args_v1, cfg_v1), 2016)

        nb_json = json.loads((REPO_ROOT / "notebooks" / "colab_pipeline.ipynb").read_text(encoding="utf-8"))
        nb_src = "\n".join("".join(c.get("source", [])) for c in nb_json["cells"])
        self.assertIn("PROTOCOL_CONFIG = 'configs/protocol_v2.toml'", nb_src)
        self.assertIn("train-v2-window-encoder", nb_src)
        self.assertIn("archive-prospective-forecasts", nb_src)


if __name__ == "__main__":
    unittest.main()
