"""Run both studies start to finish on the made-up SEC and check that they find what was planted there.

Takes about two minutes. It needs the data libraries (`pip install -e ".[core]"`) and is skipped
without them. The last test of each study compares its headline numbers with the ones recorded here: if a
change is meant to move them, update the numbers in the same commit and say why.
"""

import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

try:
    import aiohttp  # noqa: F401
    import pandas as pd
    import pyarrow  # noqa: F401
except ImportError:
    pd = None

from fake_sec import FakeSec, run_all_peers_study, run_first_peer_study


@unittest.skipIf(pd is None, "needs the data libraries")
class TestFirstPeerStudy(unittest.TestCase):
    """Forecast right after the first similar company reports; three causes; gates before the sealed test."""

    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.sec = FakeSec(Path(folder.name) / "sec")
        cls.drive = Path(folder.name) / "drive"
        with contextlib.redirect_stdout(io.StringIO()):
            results = run_first_peer_study(cls.sec, cls.drive)
        cls.forecasts = pd.read_csv(results / "panel_predictions.csv", dtype={"cik": str})
        cls.models = json.loads((results / "summary_tables.json").read_text())["v2_sealed_historical_test_2022_2025"][
            "models"
        ]
        cls.challenges = json.loads((results / "falsification_stress_tests.json").read_text())
        cls.slopes = json.loads((results / "h2_directional_slopes.json").read_text())

    def source_truth(self):
        """Pair each forecast with what its source release truly said."""
        for row in self.forecasts.to_dict("records"):
            yield row, self.sec.releases[row["primary_source_8k_accession"]]

    def test_growth_is_read_exactly_from_tables_and_never_invented(self):
        parsed = pd.read_parquet(self.drive / "panel" / "releases_8k_parsed.parquet")
        self.assertGreater(len(parsed), 2000)
        for row in parsed.to_dict("records"):
            truth = self.sec.releases[row["accession_number"]]
            if truth["has_table"]:
                self.assertAlmostEqual(row["ex99_table_yoy_pp"], truth["growth"], places=2)
            else:
                self.assertTrue(pd.isna(row["ex99_table_yoy_pp"]))

    def test_the_source_is_a_firm_that_sells_the_same_product(self):
        product = {firm["cik"]: firm["product"] for firm in self.sec.firms}
        for row, truth in self.source_truth():
            self.assertEqual(product[row["cik"].zfill(10)], truth["product"])

    def test_every_forecast_is_made_after_its_source_and_before_its_target(self):
        for row in self.forecasts.to_dict("records"):
            self.assertLessEqual(row["primary_source_available_et"], row["forecast_tau_et"])
            self.assertLess(row["forecast_tau_et"], row["target_earliest_reveal_et"])

    def test_no_cause_is_credited_that_the_release_did_not_state(self):
        stated = 0
        for row, truth in self.source_truth():
            for score, cause in (("source_D_score", "demand"), ("source_C_score", "competition"), ("source_F_score", "own")):
                if row[score] > 0:
                    self.assertEqual(truth["cause"], cause)
                    stated += 1
        self.assertGreater(stated, 500)

    def test_the_review_sheets_never_name_the_company(self):
        names = [firm["name"].split()[0].lower() for firm in self.sec.firms]
        for path in (self.drive / "nlp_v2" / "annotations").glob("*_blind.csv"):
            with path.open(encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    text = " ".join(row.values()).lower()
                    self.assertFalse([name for name in names if name in text], path.name)

    def test_reading_the_reason_beats_reading_only_the_number(self):
        self.assertGreater(self.models["g"]["paired_mae_gain_vs_a_quarter_mean_pp"], 0.5)
        shuffle = self.challenges["challenge_01_source_explanation_shuffle"]
        self.assertTrue(shuffle["exceeds_95th_percentile"])
        self.assertLess(shuffle["shuffled_null_mean_gain_pp"], 0.5 * shuffle["actual_g_vs_a_gain_pp"])

    def test_demand_carries_over_and_competition_reverses(self):
        self.assertGreater(self.slopes["mean_marginal_slope_shared_demand_D"], 0.2)
        self.assertLess(self.slopes["mean_marginal_slope_competition_C"], -0.1)
        self.assertLess(abs(self.slopes["mean_marginal_slope_neutral_no_driver"]), 0.1)

    @unittest.expectedFailure  # Known bug, planned for the data phase: the later 10-Q is used in its place.
    def test_a_source_release_without_a_table_is_never_scored(self):
        for _row, truth in self.source_truth():
            self.assertTrue(truth["has_table"])

    @unittest.expectedFailure  # Known bug, planned for the text phase: the number leads straight to the company.
    def test_the_review_sheets_never_show_a_filing_number(self):
        for path in (self.drive / "nlp_v2" / "annotations").glob("*_blind.csv"):
            text = path.read_text(encoding="utf-8")
            self.assertFalse([number for number in self.sec.releases if number in text], path.name)

    def test_the_headline_numbers_have_not_moved(self):
        # The tree model `n_gbt` is left out: it uses LightGBM where that is installed, so its number varies.
        recorded = {"z": 9.911, "p": 5.090, "o": 5.001, "n": 5.018, "a": 4.989, "g_dict": 4.096, "g": 3.930}
        self.assertEqual(len(self.forecasts), 1692)
        for model, error in recorded.items():
            self.assertAlmostEqual(self.models[model]["quarter_equal_mae_pp"], error, places=2, msg=model)


@unittest.skipIf(pd is None, "needs the data libraries")
class TestAllPeersStudy(unittest.TestCase):
    """Forecast three days before a company reports, using every similar company so far; seven causes."""

    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        sec = FakeSec(Path(folder.name) / "sec", groups_per_industry=1, first_year=2018)
        with contextlib.redirect_stdout(io.StringIO()):
            results = run_all_peers_study(sec, Path(folder.name) / "drive")
        cls.tables = json.loads((results / "summary_tables.json").read_text())
        cls.checks = json.loads((results / "falsification_stress_tests.json").read_text())

    def test_more_reports_make_the_numbers_more_useful(self):
        progress = self.checks["f4_peer_count_arrival_progression"]
        gain = {name: row["m1_mae_pp"] - row["m3_mae_pp"] for name, row in progress.items()}
        self.assertEqual(gain["0_peers"], 0)
        self.assertGreater(gain["3plus_peers"], gain["1_peer"] + 0.5)

    def test_the_reason_matters_most_when_only_one_company_has_reported(self):
        progress = self.checks["f4_peer_count_arrival_progression"]
        gain = {name: row["m3_mae_pp"] - row["m5_mae_pp"] for name, row in progress.items()}
        self.assertGreater(gain["1_peer"], 0.5)
        self.assertGreater(gain["1_peer"], gain["3plus_peers"])

    def test_the_gain_disappears_with_shuffled_reasons_or_the_wrong_industry(self):
        shuffle = self.checks["f1_within_quarter_sector_explanation_shuffle"]
        self.assertGreater(shuffle["actual_m5_vs_m3_gain_pp"], shuffle["shuffled_null_95th_pct_pp"])
        self.assertLess(self.checks["f2_wrong_sector_peer_rewiring"]["wrong_sector_m5_gain_over_m1_pp"], 0.1)

    def test_the_headline_numbers_have_not_moved(self):
        recorded = {"m0": 6.367, "m1": 6.367, "m2": 3.938, "m3": 4.155, "m4": 4.281, "m5_dict": 4.185}
        recorded |= {"m5_core": 4.274, "m5_full": 3.348, "m5": 3.348, "m6": 3.152}
        models = self.tables["prospective_post_cutoff_2025_2026_all_actionable"]["models"]
        self.assertEqual(sorted(models), sorted(recorded))
        for model, error in recorded.items():
            self.assertAlmostEqual(models[model]["quarter_equal_mae_pp"], error, places=2, msg=model)


if __name__ == "__main__":
    unittest.main()
