"""Unit tests certifying point-in-time invariance, restatement immunity, and clock safety."""

from __future__ import annotations

import copy
from datetime import date
from pathlib import Path
import unittest

from earnings_readthrough.config import load_protocol
from earnings_readthrough.deacs_schema import ChannelAttribution, ReleaseAttributionBundle
from earnings_readthrough.entity_neuterer import build_universe_gazetteer, neuter_release_text
from earnings_readthrough.ex99_parser import (
    extract_ex99_dateline_date,
    extract_forward_revenue_guidance,
    extract_item202_issue_date,
    extract_organic_or_cc_growth_pp,
    extract_table_3m_revenue,
    neuter_narrative_text,
    parse_html_document,
    parse_html_document_structured,
)
from earnings_readthrough.ingest.async_filings import _resolve_8k_period_end_anchor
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

    def test_phase_a_entity_neuterer_brands_apostrophes_tickers_execs_cities_and_peers(self) -> None:
        gaz = build_universe_gazetteer(
            [
                ("MICROSOFT CORP", "MSFT"),
                ("DELTA AIR LINES, INC.", "DAL"),
                ("CHIPOTLE MEXICAN GRILL INC", "CMG"),
            ]
        )
        # 1) United Airlines masks "United" & "United Airlines" while keeping "United States" intact
        ual_txt = (
            "CHICAGO, July 17, 2024 -- United Airlines (UAL) reported strong demand across the United States "
            "after a CrowdStrike outage impacted rival Delta Air Lines, said CEO Scott Kirby. "
            "Contact media.relations@united.com or visit ir.united.com."
        )
        n_ual = neuter_release_text(
            ual_txt,
            entity_name="United Airlines Holdings, Inc.",
            ticker="UAL",
            peer_gazetteer=gaz,
            mask_numbers=True,
        )
        self.assertIn("United States", n_ual)
        self.assertNotIn("United Airlines", n_ual)
        self.assertNotIn("UAL", n_ual)
        self.assertNotIn("Delta", n_ual)
        self.assertNotIn("CrowdStrike", n_ual)
        self.assertNotIn("Scott Kirby", n_ual)
        self.assertNotIn("CHICAGO", n_ual)
        self.assertNotIn("united.com", n_ual)
        self.assertIn("[OTHER_FIRM]", n_ual)
        self.assertIn("[EXEC]", n_ual)
        self.assertIn("[CITY]", n_ual)

        # 2) Ambiguous English-word tickers ("ON", "NOW") never corrupt lowercase/uppercase prose words
        on_txt = (
            "SCOTTSDALE, Ariz., – July 29, 2024 – onsemi (the “Company”) (Nasdaq: ON) reported results "
            "on a GAAP basis. We now expect demand to stabilize on improved inventory."
        )
        n_on = neuter_release_text(on_txt, entity_name="ON SEMICONDUCTOR CORP", ticker="ON")
        self.assertNotIn("onsemi", n_on.lower())
        self.assertNotIn("Nasdaq: ON", n_on)
        self.assertIn("on a GAAP basis", n_on)
        self.assertIn("We now expect", n_on)

        # 3) SEC apostrophe-stripped names ("MCDONALDS CORP") match "McDonald's" and "McDonald’s"
        mcd_txt = "McDonald's and McDonald’s reported global results."
        n_mcd = neuter_release_text(mcd_txt, entity_name="MCDONALDS CORP", ticker="MCD")
        self.assertNotIn("McDonald", n_mcd)

    def test_phase_a_prose_vs_table_separation_keeps_bullet_tables_strips_accounting_grids(self) -> None:
        raw_html = """
        <html><body>
          <table><tr><td>•</td><td>Revenue grew 20% year-over-year driven by enterprise cloud adoption and strong renewal rates.</td></tr></table>
          <p>Management highlighted broad end-market demand recovery across North America and Europe throughout the quarter.</p>
          <table>
            <tr><th>(In millions)</th><th>2024</th><th>2023</th></tr>
            <tr><td>Revenue</td><td>1,735.2</td><td>2,094.4</td></tr>
            <tr><td>Cost of revenue</td><td>951.2</td><td>1,101.0</td></tr>
            <tr><td>Gross profit</td><td>784.0</td><td>993.4</td></tr>
            <tr><td>Operating income</td><td>388.5</td><td>674.1</td></tr>
          </table>
        </body></html>
        """
        doc = parse_html_document_structured(raw_html)
        self.assertIn("enterprise cloud adoption", doc.prose_narrative)
        self.assertNotIn("2,094.4", doc.prose_narrative)
        self.assertEqual(len(doc.tables), 2)

    def test_phase_a_guidance_commas_multiline_tables_and_full_year_rejection(self) -> None:
        # 1) Multi-line Q3 bullet followed immediately by Full-Year bullet (Datadog/HubSpot layout)
        ddog_txt = (
            "•Third Quarter 2024 Outlook:\n"
            "◦Revenue between $660 million and $664 million.\n"
            "•Full Year 2024 Outlook:\n"
            "◦Revenue between $2.62 billion and $2.63 billion.\n"
        )
        g_ddog = extract_forward_revenue_guidance(ddog_txt, reference_quarterly_revenue_usd=645_300_000.0)
        self.assertIsNotNone(g_ddog)
        assert g_ddog is not None
        self.assertEqual(g_ddog.midpoint, 662_000_000.0)

        # 2) Release with ONLY Full-Year revenue guidance must return None (zero false-positive leakage!)
        fy_only_txt = (
            "•Full Year 2024 Outlook:\n"
            "◦Total revenue is expected to be in the range of $2,570.0 million to $2,580.0 million.\n"
        )
        self.assertIsNone(
            extract_forward_revenue_guidance(fy_only_txt, reference_quarterly_revenue_usd=637_200_000.0)
        )

        # 3) HTML guidance tables with commas ($1,700 to $1,800 million) and YoY % (Up 2% - 4%)
        on_tbl = [
            ["Total GAAP", "Special Items", "Non-GAAP"],
            ["Revenue", "$1,700 to $1,800 million", "-", "$1,700 to $1,800 million"],
            ["Gross Margin", "44.3% to 46.3%", "0.1%", "44.4% to 46.4%"],
        ]
        g_on = extract_forward_revenue_guidance(
            "",
            tables=[on_tbl],
            table_captions=["The following table outlines projected third quarter 2024 GAAP and non-GAAP outlook:"],
            reference_quarterly_revenue_usd=1_735_200_000.0,
        )
        self.assertIsNotNone(g_on)
        assert g_on is not None
        self.assertEqual(g_on.midpoint, 1_750_000_000.0)

        dal_tbl = [["3Q24 Forecast"], ["Total Revenue YoY", "Up 2% - 4%"], ["Operating Margin", "11% - 13%"]]
        g_dal = extract_forward_revenue_guidance("", tables=[dal_tbl], table_captions=[""])
        self.assertIsNotNone(g_dal)
        assert g_dal is not None
        self.assertEqual(g_dal.unit, "pct")
        self.assertEqual(g_dal.midpoint, 3.0)

    def test_phase_a_organic_and_constant_currency_patterns_and_q4_year_fallback(self) -> None:
        self.assertEqual(
            extract_organic_or_cc_growth_pp(
                "Revenue was $64.7 billion and increased 15% (up 16% in constant currency)."
            )[0],
            16.0,
        )
        self.assertEqual(
            extract_organic_or_cc_growth_pp(
                "Total revenues of $2,627 million in Q2 2024, representing 22% year-over-year growth, 22.5% in constant currency."
            )[0],
            22.5,
        )
        self.assertEqual(
            extract_organic_or_cc_growth_pp(
                "Net sales of $4.120 billion during the second quarter, growing 14.5 percent on a reported basis, "
                "16.1 percent on an operational basis, and 14.7 percent on an organic basis."
            )[0],
            14.7,
        )
        # Disqualify full-year organic guidance and systemwide sales
        self.assertIsNone(
            extract_organic_or_cc_growth_pp(
                "We now expect full year 2024 organic net sales growth to be in the range of 9.0% to 10.0%."
            )[0]
        )

        # Q4 table year fallback when approximate filing-derived anchor lands in Jan 2025 on a 2024|2023 Q4 table
        q4_tbl = [
            ["(In millions)", "Three Months Ended December 31,", "Year Ended December 31,"],
            ["", "2023", "2024", "2023", "2024"],
            ["Total revenues", "14,000", "15,400", "56,000", "61,400"],
            ["Operating income", "1,400", "1,800", "5,100", "6,200"],
        ]
        trev_q4 = extract_table_3m_revenue([q4_tbl], date(2025, 1, 8))
        self.assertIsNotNone(trev_q4)
        assert trev_q4 is not None
        self.assertEqual(trev_q4.current_3m_revenue_usd, 15_400_000_000.0)
        self.assertEqual(trev_q4.prior_year_3m_revenue_usd, 14_000_000_000.0)

        # _resolve_8k_period_end_anchor honors exact matched_period_end and shifts Feb filings into prior year
        self.assertEqual(
            _resolve_8k_period_end_anchor({"matched_period_end": "2024-12-31"}, date(2025, 2, 14)),
            date(2024, 12, 31),
        )
        self.assertEqual(
            _resolve_8k_period_end_anchor({}, date(2025, 2, 14)).year,
            2024,
        )


if __name__ == "__main__":
    unittest.main()
