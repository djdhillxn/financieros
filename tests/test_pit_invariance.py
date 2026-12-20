"""Unit tests certifying point-in-time invariance, restatement immunity, and clock safety."""

from __future__ import annotations

import copy
from datetime import date
from pathlib import Path
import unittest

from earnings_readthrough.config import load_protocol
from earnings_readthrough.deacs_schema import ChannelAttribution, ReleaseAttributionBundle
from earnings_readthrough.ex99_parser import (
    extract_ex99_dateline_date,
    extract_forward_revenue_guidance,
    extract_item202_issue_date,
    extract_table_3m_revenue,
    neuter_narrative_text,
    parse_html_document,
)
from earnings_readthrough.pit_clock import (
    EarningsReleaseTimestamps,
    end_of_day_et,
    evaluate_peer_target_clock,
    parse_edgar_acceptance_et,
    resolve_target_earliest_reveal,
)
from earnings_readthrough.xbrl_engine import extract_quarterly_revenues


def _sample_companyfacts() -> dict:
    """Synthetic SEC companyfacts mirroring live DAL/AMD structures (including Q4 FY - 9M YTD)."""
    return {
        "cik": 27904,
        "entityName": "Example Airlines Inc.",
        "facts": {
            "us-gaap": {
                "RevenueFromContractWithCustomerExcludingAssessedTax": {
                    "units": {
                        "USD": [
                            # Q2 2023 original
                            {
                                "start": "2023-04-01",
                                "end": "2023-06-30",
                                "val": 15000000000,
                                "accn": "0001-23-000002",
                                "fy": 2023,
                                "fp": "Q2",
                                "form": "10-Q",
                                "filed": "2023-07-13",
                            },
                            # Q2 2024 original 10-Q (with comparative Q2 2023 slightly reclassified to 15,100M)
                            {
                                "start": "2023-04-01",
                                "end": "2023-06-30",
                                "val": 15100000000,
                                "accn": "0001-24-000002",
                                "fy": 2024,
                                "fp": "Q2",
                                "form": "10-Q",
                                "filed": "2024-07-11",
                            },
                            {
                                "start": "2024-04-01",
                                "end": "2024-06-30",
                                "val": 16610000000,
                                "accn": "0001-24-000002",
                                "fy": 2024,
                                "fp": "Q2",
                                "form": "10-Q",
                                "filed": "2024-07-11",
                            },
                            # Q3 2024 9M YTD (plus comparative Q3 2023 9M YTD)
                            {
                                "start": "2023-01-01",
                                "end": "2023-09-30",
                                "val": 42000000000,
                                "accn": "0001-24-000003",
                                "fy": 2024,
                                "fp": "Q3",
                                "form": "10-Q",
                                "filed": "2024-10-10",
                            },
                            {
                                "start": "2024-01-01",
                                "end": "2024-09-30",
                                "val": 46000000000,
                                "accn": "0001-24-000003",
                                "fy": 2024,
                                "fp": "Q3",
                                "form": "10-Q",
                                "filed": "2024-10-10",
                            },
                            # FY 2024 10-K (no standalone Q4 3M fact!)
                            {
                                "start": "2023-01-01",
                                "end": "2023-12-31",
                                "val": 56000000000,
                                "accn": "0001-25-000001",
                                "fy": 2024,
                                "fp": "FY",
                                "form": "10-K",
                                "filed": "2025-02-11",
                            },
                            {
                                "start": "2024-01-01",
                                "end": "2024-12-31",
                                "val": 61400000000,
                                "accn": "0001-25-000001",
                                "fy": 2024,
                                "fp": "FY",
                                "form": "10-K",
                                "filed": "2025-02-11",
                            },
                        ]
                    }
                }
            }
        },
    }


class PointInTimeInvarianceTests(unittest.TestCase):
    def test_protocol_config_loads_and_forbids_sec_frame(self) -> None:
        root = Path(__file__).resolve().parents[1]
        cfg = load_protocol(root / "configs" / "protocol_v1.toml")
        self.assertEqual(cfg.protocol_id, "earnings_readthrough_v1")
        self.assertFalse(cfg.xbrl.use_sec_frame_tag)
        self.assertEqual(cfg.universe.classify_core_sector(4512), "airlines_transport")
        self.assertIsNone(cfg.universe.classify_core_sector(6021))  # Bank excluded
        self.assertEqual(cfg.splits.assign_split(date(2025, 6, 30)), "prospective_post_cutoff_holdout")

    def test_time_travel_mutation_invariance_and_restatement_immunity(self) -> None:
        base_cf = _sample_companyfacts()
        cutoff = date(2024, 7, 12)
        baseline = extract_quarterly_revenues(base_cf, as_of_date=cutoff)

        # Mutate future: inject a +999% discontinued-ops restatement of Q2 2024 filed in July 2025
        # WITH the deceptive SEC "frame": "CY2024Q2" tag, plus future 2025 Q2 revenue.
        mutated_cf = copy.deepcopy(base_cf)
        usd_list = mutated_cf["facts"]["us-gaap"][
            "RevenueFromContractWithCustomerExcludingAssessedTax"
        ]["units"]["USD"]
        usd_list.append(
            {
                "start": "2024-04-01",
                "end": "2024-06-30",
                "val": 99999000000,
                "accn": "0001-25-000099",
                "fy": 2025,
                "fp": "Q2",
                "form": "10-Q",
                "filed": "2025-07-10",
                "frame": "CY2024Q2",
            }
        )

        # 1) Strictly identical as_of_date=2024-07-12 output (Time-Travel Invariance)
        after_mutation_pit = extract_quarterly_revenues(mutated_cf, as_of_date=cutoff)
        self.assertEqual(baseline, after_mutation_pit)

        # 2) Even with no as_of_date (scoring target actuals later), argmin(filed) ignores the 2025 restatement!
        full_series = extract_quarterly_revenues(mutated_cf, as_of_date=None)
        q2_24 = [r for r in full_series if r.period_end == date(2024, 6, 30)][0]
        self.assertEqual(q2_24.revenue_usd, 16_610_000_000.0)
        # Same-accession comparative (16,610 / 15,100 - 1 = +10.0%) preferred over unadjusted 2023 filing
        self.assertEqual(q2_24.prior_year_basis, "same_accession_comparative")
        self.assertAlmostEqual(q2_24.yoy_growth_pp or 0.0, 10.0, places=3)

    def test_q4_derived_from_fy_minus_9m_ytd(self) -> None:
        cf = _sample_companyfacts()
        recs = extract_quarterly_revenues(cf)
        q4_24 = [r for r in recs if r.period_end == date(2024, 12, 31)][0]
        self.assertEqual(q4_24.derivation, "derived_fy_minus_9m_ytd")
        # Q4 2024 = 61,400M - 46,000M = 15,400M; Comparative Q4 2023 = 56,000M - 42,000M = 14,000M (+10.0%)
        self.assertEqual(q4_24.revenue_usd, 15_400_000_000.0)
        self.assertEqual(q4_24.prior_year_revenue_usd, 14_000_000_000.0)
        self.assertAlmostEqual(q4_24.yoy_growth_pp or 0.0, 10.0, places=3)

    def test_utc_after_hours_acceptance_maps_to_same_us_eastern_day(self) -> None:
        # 2024-07-18T00:30:00.000Z is 8:30 PM EDT on July 17, 2024
        dt_et = parse_edgar_acceptance_et("2024-07-18T00:30:00.000Z")
        self.assertEqual(dt_et.date(), date(2024, 7, 17))
        self.assertEqual(dt_et.hour, 20)

    def test_asymmetric_clock_blocks_early_wire_target_leakage(self) -> None:
        peer = EarningsReleaseTimestamps(
            cik="0000027904",
            ticker="DAL",
            period_end=date(2024, 6, 30),
            eight_k_accession="0001",
            eight_k_filing_date=date(2024, 7, 11),
            eight_k_acceptance_et=parse_edgar_acceptance_et("2024-07-11T10:30:11.000Z"),
        )
        # Target filed 8-K late on July 17, BUT its Exhibit 99.1 wire dateline says July 12!
        early_wire_target = EarningsReleaseTimestamps(
            cik="0000100517",
            ticker="UAL",
            period_end=date(2024, 6, 30),
            eight_k_accession="0002",
            eight_k_filing_date=date(2024, 7, 17),
            eight_k_acceptance_et=parse_edgar_acceptance_et("2024-07-17T20:00:08.000Z"),
            ex99_dateline_date=date(2024, 7, 12),
        )
        rev = resolve_target_earliest_reveal(early_wire_target)
        self.assertEqual(rev.binding_source, "ex99_dateline_00et")
        self.assertEqual(rev.earliest_reveal_et.date(), date(2024, 7, 12))

        res = evaluate_peer_target_clock(
            peer,
            early_wire_target,
            forecast_tau_et=end_of_day_et(date(2024, 7, 12)),
        )
        self.assertFalse(res.eligible)

        # Clean target announcing July 17 passes at tau = July 12 23:59:59 ET
        clean_target = EarningsReleaseTimestamps(
            cik="0000100517",
            ticker="UAL",
            period_end=date(2024, 6, 30),
            eight_k_accession="0002",
            eight_k_filing_date=date(2024, 7, 17),
            eight_k_acceptance_et=parse_edgar_acceptance_et("2024-07-17T20:00:08.000Z"),
            eight_k_report_date=date(2024, 7, 17),
            ex99_dateline_date=date(2024, 7, 17),
        )
        clean_res = evaluate_peer_target_clock(
            peer,
            clean_target,
            forecast_tau_et=end_of_day_et(date(2024, 7, 12)),
        )
        self.assertTrue(clean_res.eligible)
        self.assertEqual(clean_res.alignment_cohort, "strict_aligned")

    def test_ex99_parser_tables_datelines_guidance_and_span_verification(self) -> None:
        raw_8k = """
        <html><body>
        <ix:header><ix:hidden>2024-06-30</ix:hidden></ix:header>
        <p>Item 2.02 Results of Operations and Financial Condition.</p>
        <p>On July 17, 2024, Acme Corp. issued a press release announcing second-quarter 2024 financial results.</p>
        </body></html>
        """
        t8k, _ = parse_html_document(raw_8k)
        self.assertEqual(extract_item202_issue_date(t8k, date(2024, 6, 30)), date(2024, 7, 17))

        raw_ex99 = """
        <html><body>
        <p>CHICAGO, July 17, 2024 /PRNewswire/ -- Acme Corp. reported strong enterprise demand, while taking market share from legacy rivals. For Q3, Acme expects revenue to be approximately $6.7 billion, plus or minus $300 million.</p>
        <table>
          <tr><th>(In millions)</th><th colspan="2">Three Months Ended June 30,</th><th colspan="2">Six Months Ended June 30,</th></tr>
          <tr><th></th><th>2024</th><th>2023</th><th>2024</th><th>2023</th></tr>
          <tr><td>Total operating revenue</td><td>$</td><td>14,986</td><td>$</td><td>14,178</td><td>27,525</td><td>25,607</td></tr>
          <tr><td>Operating income</td><td>1,900</td><td>1,500</td><td>3,000</td><td>2,400</td></tr>
        </table>
        </body></html>
        """
        tex, tbls = parse_html_document(raw_ex99)
        self.assertEqual(extract_ex99_dateline_date(tex, date(2024, 6, 30)), date(2024, 7, 17))

        trev = extract_table_3m_revenue(tbls, date(2024, 6, 30))
        self.assertIsNotNone(trev)
        assert trev is not None
        self.assertEqual(trev.current_3m_revenue_usd, 14_986_000_000.0)
        self.assertEqual(trev.prior_year_3m_revenue_usd, 14_178_000_000.0)
        self.assertAlmostEqual(trev.yoy_growth_pp or 0.0, 5.6989, places=3)

        guide = extract_forward_revenue_guidance(tex)
        self.assertIsNotNone(guide)
        assert guide is not None
        self.assertEqual(guide.midpoint, 6_700_000_000.0)

        neutered = neuter_narrative_text(tex, entity_aliases=("Acme Corp.", "Acme"))
        self.assertNotIn("Acme", neutered)
        self.assertNotIn("2024", neutered)
        self.assertIn("[FIRM]", neutered)

        # Span faithfulness rejects hallucinated quotes and retains verbatim quotes
        bundle = ReleaseAttributionBundle(
            cik="0001",
            accession="acc1",
            channels={
                "c1_shared_end_market_demand": ChannelAttribution(
                    "c1_shared_end_market_demand", 1, 0.8, "reported strong enterprise demand"
                ),
                "c3_competitive_share_shift": ChannelAttribution(
                    "c3_competitive_share_shift", 1, 0.9, "hallucinated quote never in release"
                ),
            },
        ).validate_span_faithfulness(tex)
        self.assertEqual(bundle.channels["c1_shared_end_market_demand"].direction, 1)
        self.assertEqual(bundle.channels["c3_competitive_share_shift"].direction, 0)


if __name__ == "__main__":
    unittest.main()
