"""Dates, revenue figures, the universe and the forecast rows. Many cases come from real filings."""

import copy
from datetime import date, datetime, timedelta
import json
from pathlib import Path
import unittest

from earnings_readthrough.all_peers_models import run_expanding_window_baselines
from earnings_readthrough.clock import (
    NY_TZ, EarningsReleaseTimestamps, compute_forecast_cutoff_from_peer_et,
    compute_peer_dissemination_date_et, count_edgar_business_days_between, end_of_day_et,
    evaluate_peer_target_clock, is_edgar_business_day, next_edgar_business_day, parse_edgar_acceptance_et,
    resolve_target_earliest_reveal,
)
from earnings_readthrough.config import load_protocol
from earnings_readthrough.edgar import _resolve_8k_period_end_anchor
from earnings_readthrough.evidence import ChannelAttribution, ReleaseAttributionBundle
from earnings_readthrough.filings import (
    extract_10k_cover_page_sic, extract_ex99_dateline_date, extract_item202_issue_date, parse_html_document,
    parse_html_document_structured, rank_candidate_earnings_exhibits,
)
from earnings_readthrough.masking import neuter_release_text
from earnings_readthrough.panel import (
    CandidateAttritionRow, assemble_both_canonical_clocks, assemble_point_in_time_panel_tables,
    canonical_calendar_quarter_cutoff, flatten_panel_rows_to_tables, invalidate_retroactive_target_leak,
    monthly_pit_graph_cutoff, rehydrate_panel_rows_from_tables, summarize_cohort_flow_table,
)
from earnings_readthrough.peers import anonymize_item1_company_identifiers, compute_tnic_similarity_hhi
from earnings_readthrough.revenue import (
    _collapse_row_numbers, extract_forward_revenue_guidance, extract_guidance_withdrawal_flag,
    extract_organic_or_cc_growth_pp, extract_quarterly_revenues, extract_table_3m_revenue,
    neuter_narrative_text, parse_complete_8k_release, reconcile_first_release_and_xbrl,
)
from earnings_readthrough.universe import (
    all_entity_names_for_cik, build_firm_quarters_for_cik, deduplicate_corporate_family_rows,
    extract_terminal_deregistration_date, has_foreign_private_issuer_filings, merge_submission_filings,
    resolve_entity_name_at_date,
)


def _sample_companyfacts():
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


class ClockTests(unittest.TestCase):
    def test_an_evening_filing_keeps_its_us_date(self):
        """00:30 UTC on July 18 is still 8:30 pm on July 17 in New York."""
        # 2024-07-18T00:30:00.000Z is 8:30 PM EDT on July 17, 2024
        dt_et = parse_edgar_acceptance_et("2024-07-18T00:30:00.000Z")
        self.assertEqual(dt_et.date(), date(2024, 7, 17))
        self.assertEqual(dt_et.hour, 20)

    def test_late_or_holiday_filings_move_to_the_next_business_day(self):
        """A filing accepted at 18:05 ET on a Thursday counts from Friday, so its forecast is dated Monday night."""
        # July 4, 2024 (Thursday) is Independence Day -> non-business day
        self.assertFalse(is_edgar_business_day(date(2024, 7, 4)))
        self.assertEqual(next_edgar_business_day(date(2024, 7, 3), 1), date(2024, 7, 5))

        # Peer filing accepted after 17:30 ET on Thursday July 11, 2024 (e.g., 18:05 ET):
        # Effective EDGAR dissemination date rolls to Friday July 12 -> Forecast cutoff tau = Monday July 15 23:59:59 ET!
        ev_after_1730 = EarningsReleaseTimestamps(
            cik="0001",
            ticker="PEER",
            period_end=date(2024, 6, 30),
            eight_k_accession="acc-1",
            eight_k_filing_date=date(2024, 7, 12),
            eight_k_acceptance_et=datetime(2024, 7, 11, 18, 5, 0, tzinfo=NY_TZ),
        )
        self.assertEqual(compute_peer_dissemination_date_et(ev_after_1730), date(2024, 7, 12))
        tau = compute_forecast_cutoff_from_peer_et(ev_after_1730, business_days_after=1)
        self.assertEqual(tau.date(), date(2024, 7, 15))
        self.assertEqual((tau.hour, tau.minute, tau.second), (23, 59, 59))

    def test_an_early_press_release_ends_the_targets_silence(self):
        """The 8-K arrived on July 17, but the release itself is dated July 12, so no forecast fits in between."""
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

    def test_deal_dates_and_holiday_weekends_do_not_confuse_the_release_date(self):
        """A merger date in the text is not the release date. Over Thanksgiving a filing may come four business days
        after its release; nine is too many.
        """
        # Non-wire press release mentioning an intra-quarter M&A date at char ~700 must NOT grab M&A date
        non_wire_txt = (
            "QUARTERLY FINANCIAL RESULTS FOR THREE MONTHS ENDED JUNE 30, 2024\n"
            + ("Industrial equipment demand across North America remained resilient during the quarter. " * 7)
            + "Following our acquisition completed on April 12, 2024, aftermarket parts volume grew 8%."
        )
        self.assertIsNone(extract_ex99_dateline_date(non_wire_txt, period_end=date(2024, 6, 30)))

        # Wire issued Wednesday Nov 27, 2024 (day before Thanksgiving Nov 28); 8-K filed Wednesday Dec 4, 2024:
        # Calendar lag = 7 days (>6d!), but EDGAR business-day lag = Fri Nov 29 (1), Mon Dec 2 (2), Tue Dec 3 (3), Wed Dec 4 (4) = 4 bdays (<= 5 bdays -> legal!)
        self.assertEqual(count_edgar_business_days_between(date(2024, 11, 27), date(2024, 12, 4)), 4)
        ev_holiday_ok = EarningsReleaseTimestamps(
            cik="0001",
            ticker="HOL",
            period_end=date(2024, 9, 30),
            eight_k_accession="acc-hol",
            eight_k_filing_date=date(2024, 12, 4),
            eight_k_acceptance_et=datetime(2024, 12, 4, 16, 0, tzinfo=NY_TZ),
            ex99_dateline_date=date(2024, 11, 27),
        )
        res_ok = resolve_target_earliest_reveal(ev_holiday_ok)
        self.assertFalse(res_ok.has_conflict_warning)

        # Genuinely stale 9-business-day wire lag MUST still flag conflict
        ev_stale = EarningsReleaseTimestamps(
            cik="0001",
            ticker="BAD",
            period_end=date(2024, 6, 30),
            eight_k_accession="acc-bad",
            eight_k_filing_date=date(2024, 7, 25),
            eight_k_acceptance_et=datetime(2024, 7, 25, 16, 0, tzinfo=NY_TZ),
            ex99_dateline_date=date(2024, 7, 12),
        )
        self.assertTrue(resolve_target_earliest_reveal(ev_stale).has_conflict_warning)


class RevenueTests(unittest.TestCase):
    def test_later_restatements_never_change_what_was_known(self):
        """A restatement of +999% filed a year later, with the SEC's misleading `frame` label, changes nothing."""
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

    def test_fourth_quarter_is_full_year_minus_nine_months(self):
        cf = _sample_companyfacts()
        recs = extract_quarterly_revenues(cf)
        q4_24 = [r for r in recs if r.period_end == date(2024, 12, 31)][0]
        self.assertEqual(q4_24.derivation, "derived_fy_minus_9m_ytd")
        # Q4 2024 = 61,400M - 46,000M = 15,400M; Comparative Q4 2023 = 56,000M - 42,000M = 14,000M (+10.0%)
        self.assertEqual(q4_24.revenue_usd, 15_400_000_000.0)
        self.assertEqual(q4_24.prior_year_revenue_usd, 14_000_000_000.0)
        self.assertAlmostEqual(q4_24.yoy_growth_pp or 0.0, 10.0, places=3)

    def test_a_late_fourth_quarter_figure_does_not_replace_the_original(self):
        """Chipotle (2017) and Yum (2018) added a three-month figure a year later. The first filing must stand."""
        # Reproduce CMG Q4 2017 / YUM Q4 2018:
        # Year 2017 10-K (filed 2018-02-09) reports FY 2017 = $4,476M; Q3 2017 10-Q (filed 2017-10-25)
        # reports 9M 2017 = $3,366M -> contemporaneous Q4 2017 = $1,110M, first_filed_date = 2018-02-09.
        # Year 2018 10-K (filed 2019-02-08, 404d late!) adds a restated 3M comparative footnote tag = $1,103M.
        cf = {
            "facts": {
                "us-gaap": {
                    "Revenues": {
                        "units": {
                            "USD": [
                                {
                                    "start": "2017-01-01",
                                    "end": "2017-09-30",
                                    "val": 3_366_000_000.0,
                                    "filed": "2017-10-25",
                                    "form": "10-Q",
                                    "accn": "0001-17-q3",
                                    "fp": "Q3",
                                },
                                {
                                    "start": "2017-01-01",
                                    "end": "2017-12-31",
                                    "val": 4_476_000_000.0,
                                    "filed": "2018-02-09",
                                    "form": "10-K",
                                    "accn": "0001-18-10k",
                                    "fp": "FY",
                                },
                                {
                                    "start": "2017-10-01",
                                    "end": "2017-12-31",
                                    "val": 1_103_000_000.0,
                                    "filed": "2019-02-08",
                                    "form": "10-K",
                                    "accn": "0001-19-10k",
                                    "fp": "Q4",
                                },
                                # Backfilled pre-IPO comparative quarter (>200d lag with NO prior FY-9M)
                                {
                                    "start": "2016-10-01",
                                    "end": "2016-12-31",
                                    "val": 1_000_000_000.0,
                                    "filed": "2018-02-09",
                                    "form": "10-K",
                                    "accn": "0001-18-10k",
                                    "fp": "Q4",
                                },
                            ]
                        }
                    }
                }
            }
        }
        recs = extract_quarterly_revenues(cf)
        by_end = {r.period_end: r for r in recs}
        q4_17 = by_end[date(2017, 12, 31)]
        self.assertEqual(q4_17.derivation, "derived_fy_minus_9m_ytd")
        self.assertEqual(q4_17.first_filed_date, date(2018, 2, 9))
        self.assertEqual(q4_17.revenue_usd, 1_110_000_000.0)
        self.assertFalse(q4_17.is_backfilled_comparative_only)

        q4_16 = by_end[date(2016, 12, 31)]
        self.assertTrue(q4_16.is_backfilled_comparative_only)

    def test_fourth_quarter_needs_its_own_three_month_table(self):
        """Full year minus nine months is not enough on its own, even when nothing was discontinued."""
        res_no_tbl = reconcile_first_release_and_xbrl(
            fiscal_quarter_hint="Q4",
            ex99_current_usd=None,
            ex99_prior_usd=None,
            xbrl_current_usd=950_000_000.0,
            xbrl_prior_usd=900_000_000.0,
            xbrl_yoy_pp=5.5556,
            xbrl_derivation="derived_fy_minus_9m_ytd",
            xbrl_has_discontinued_ops=False,
            require_q4_3m_table=True,
        )
        self.assertFalse(res_no_tbl.valid)
        self.assertEqual(res_no_tbl.quarantine_reason, "q4_requires_separate_3m_table_got_fy_minus_9m")

    def test_a_recast_prior_year_is_flagged(self):
        """Terex, third quarter of 2019: the restated base moves growth by 9.84 points."""
        # Reproduce Terex Q3 2018 ($1,228.5M originally filed) -> Q3 2019 ($1,024.6M vs $1,098.8M recast base)
        cf = {
            "facts": {
                "us-gaap": {
                    "RevenueFromContractWithCustomerExcludingAssessedTax": {
                        "units": {
                            "USD": [
                                {
                                    "start": "2018-07-01",
                                    "end": "2018-09-30",
                                    "val": 1_228_500_000.0,
                                    "filed": "2018-11-02",
                                    "form": "10-Q",
                                    "accn": "0000097216-18-000150",
                                    "fp": "Q3",
                                },
                                {
                                    "start": "2018-07-01",
                                    "end": "2018-09-30",
                                    "val": 1_098_800_000.0,
                                    "filed": "2019-11-01",
                                    "form": "10-Q",
                                    "accn": "0000097216-19-000225",
                                    "fp": "Q3",
                                },
                                {
                                    "start": "2019-07-01",
                                    "end": "2019-09-30",
                                    "val": 1_024_600_000.0,
                                    "filed": "2019-11-01",
                                    "form": "10-Q",
                                    "accn": "0000097216-19-000225",
                                    "fp": "Q3",
                                },
                            ]
                        }
                    },
                    "IncomeLossFromDiscontinuedOperationsNetOfTax": {
                        "units": {
                            "USD": [
                                {
                                    "start": "2019-07-01",
                                    "end": "2019-09-30",
                                    "val": -15_000_000.0,
                                    "filed": "2019-11-01",
                                    "form": "10-Q",
                                    "accn": "0000097216-19-000225",
                                    "fp": "Q3",
                                }
                            ]
                        }
                    },
                }
            }
        }
        recs = extract_quarterly_revenues(cf)
        q3_19 = [r for r in recs if r.period_end == date(2019, 9, 30)][0]
        self.assertAlmostEqual(q3_19.yoy_growth_pp or 0.0, -6.7528, places=3)
        self.assertAlmostEqual(q3_19.orig_vintage_yoy_growth_pp or 0.0, -16.5975, places=3)
        self.assertTrue(q3_19.is_recast_denominator)
        self.assertAlmostEqual(q3_19.recast_wedge_pp or 0.0, 9.8447, places=3)
        self.assertTrue(q3_19.has_discontinued_ops_tag)

        # Q4 derived FY - 9M_YTD with discontinued operations and NO EX-99 3M table must be quarantined
        q4_unaligned = reconcile_first_release_and_xbrl(
            fiscal_quarter_hint="Q4",
            ex99_current_usd=None,
            ex99_prior_usd=None,
            ex99_has_explicit_3m_header=False,
            xbrl_current_usd=900_000_000.0,
            xbrl_prior_usd=850_000_000.0,
            xbrl_yoy_pp=5.8824,
            xbrl_derivation="derived_fy_minus_9m_ytd",
            xbrl_has_discontinued_ops=True,
            require_q4_3m_table=True,
        )
        self.assertFalse(q4_unaligned.valid)

    def test_press_release_tables_dates_guidance_and_quotes(self):
        """Also checks that a quote which is not in the release is thrown out."""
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

    def test_table_headers_units_brackets_and_currencies(self):
        """Headers like `2Q24 | 1Q24 | 2Q23`, title rows with a year in them, amounts in billions, negatives split
        over two cells, and tables in another currency or with no unit.
        """
        # 1) 2Q24 | $ Change | % Change | 1Q24 | 2Q23 -> MUST pick YoY (2Q24 vs 2Q23), NOT QoQ or % Change!
        html_seq_yoy = """
        <html><body>
        <p>Condensed Consolidated Statements of Operations (Amounts in thousands)</p>
        <table>
          <tr><th></th><th>2Q24</th><th>$ Change</th><th>% Change</th><th>1Q24</th><th>2Q23</th></tr>
          <tr><td>Net sales</td><td>550,000</td><td>25,000</td><td>4.8</td><td>525,000</td><td>500,000</td></tr>
          <tr><td>Cost of sales</td><td>300,000</td><td>10,000</td><td>3.4</td><td>290,000</td><td>280,000</td></tr>
          <tr><td>Operating income</td><td>(35,800</td><td>)</td><td>-10.0</td><td>40,000</td><td>45,000</td></tr>
          <tr><td>Net income</td><td>25,000</td><td>2,000</td><td>8.0</td><td>23,000</td><td>30,000</td></tr>
        </table>
        </body></html>
        """
        doc1 = parse_html_document_structured(html_seq_yoy)
        trev1 = extract_table_3m_revenue(
            doc1.tables, date(2024, 6, 30), full_text=doc1.full_text, table_captions=doc1.table_captions
        )
        self.assertIsNotNone(trev1)
        assert trev1 is not None
        self.assertIsNone(trev1.quarantine_reason)
        self.assertEqual(trev1.unit_multiplier, 1_000.0)
        self.assertEqual(trev1.current_3m_revenue_usd, 550_000_000.0)
        self.assertEqual(trev1.prior_year_3m_revenue_usd, 500_000_000.0)
        self.assertAlmostEqual(trev1.yoy_growth_pp or 0.0, 10.0, places=3)

        # Workiva split-parenthesis negative stitch check
        collapsed = _collapse_row_numbers(["Operating loss", "(1,226", ")", "410"])
        self.assertEqual(collapsed, [(1, -1226.0), (3, 410.0)])

        # 2) Ascending 2-digit shorthand: 2Q23 | 2Q24
        tbl_asc = [
            ["(In millions)", "2Q23", "2Q24"],
            ["Total revenues", "400.0", "460.0"],
            ["Gross profit", "180.0", "210.0"],
            ["Operating income", "60.0", "85.0"],
        ]
        trev_asc = extract_table_3m_revenue([tbl_asc], date(2024, 6, 30))
        assert trev_asc is not None
        self.assertEqual(trev_asc.current_3m_revenue_usd, 460_000_000.0)
        self.assertEqual(trev_asc.prior_year_3m_revenue_usd, 400_000_000.0)
        self.assertAlmostEqual(trev_asc.yoy_growth_pp or 0.0, 15.0, places=3)

        # 3) Single-cell spanning title row with "2024" above 3M+6M columns must NOT shift into 6M column!
        tbl_title_span = [
            ["Second Quarter 2024 Condensed Statements of Operations (In millions)"],
            ["", "Three Months Ended June 30,", "", "Six Months Ended June 30,", ""],
            ["", "2024", "2023", "2024", "2023"],
            ["Total revenue", "300", "250", "590", "490"],
            ["Operating income", "45", "35", "88", "68"],
        ]
        trev_span = extract_table_3m_revenue([tbl_title_span], date(2024, 6, 30))
        assert trev_span is not None
        self.assertEqual(trev_span.current_3m_revenue_usd, 300_000_000.0)
        self.assertEqual(trev_span.prior_year_3m_revenue_usd, 250_000_000.0)

        # 4) < $10B "In billions" table with bare integer footnote reference cell "1"
        tbl_billions = [
            ["(In billions)", "Three Months Ended June 30, 2024", "Three Months Ended June 30, 2023"],
            ["Total sales and revenues", "1", "4.40", "4.00"],
            ["Operating income", "", "0.85", "0.72"],
            ["Net income", "", "0.64", "0.55"],
        ]
        trev_bil = extract_table_3m_revenue([tbl_billions], date(2024, 6, 30))
        assert trev_bil is not None
        self.assertIsNone(trev_bil.quarantine_reason)
        self.assertAlmostEqual(trev_bil.current_3m_revenue_usd, 4_400_000_000.0, places=1)
        self.assertAlmostEqual(trev_bil.prior_year_3m_revenue_usd or 0.0, 4_000_000_000.0, places=1)

        # 5) Non-USD currency and ambiguous unitless table quarantines
        tbl_cad = [
            ["(In millions of Canadian dollars)", "Three Months Ended June 30, 2024", "Three Months Ended June 30, 2023"],
            ["Revenue", "520", "480"],
            ["Operating income", "70", "60"],
            ["Net income", "50", "42"],
        ]
        trev_cad = extract_table_3m_revenue([tbl_cad], date(2024, 6, 30))
        assert trev_cad is not None
        self.assertEqual(trev_cad.quarantine_reason, "non_usd_currency_table")

        tbl_unitless = [
            ["Statements of Operations", "Three Months Ended June 30, 2024", "Three Months Ended June 30, 2023"],
            ["Revenue", "520", "480"],
            ["Operating income", "70", "60"],
            ["Net income", "50", "42"],
        ]
        trev_no_unit = extract_table_3m_revenue([tbl_unitless], date(2024, 6, 30), full_text="")
        assert trev_no_unit is not None
        self.assertEqual(trev_no_unit.quarantine_reason, "ambiguous_table_units")

    def test_text_keeps_bullet_tables_and_drops_accounting_grids(self):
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

    def test_next_quarter_guidance_is_never_a_full_year_range(self):
        """Covers bullets in a row, amounts with commas, percentage ranges and guidance given in a table."""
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

    def test_organic_growth_wording_and_fourth_quarter_headers(self):
        """Full-year organic growth and systemwide sales are not this quarter's organic growth."""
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

    def test_call_notices_and_safe_harbor_text_are_skipped(self):
        """When a filing has several exhibits, the results win over the notice that announces the call."""
        idx_json = {
            "directory": {
                "item": [
                    {"name": "d8k.htm", "type": "8-K"},
                    {"name": "ex99_1_call_notice.htm", "type": "EX-99.1"},
                    {"name": "ex99_2_financial_release.htm", "type": "EX-99.2"},
                ]
            }
        }
        ranked = rank_candidate_earnings_exhibits(idx_json, "d8k.htm")
        # Financial release exhibit is ranked ahead of call notice exhibit automatically
        self.assertEqual(ranked[:2], ["ex99_2_financial_release.htm", "ex99_1_call_notice.htm"])

        call_html = """<html><body><p>Terex Corporation schedules third quarter 2019 earnings release and conference call for October 30, 2019.</p></body></html>"""
        parsed_call = parse_complete_8k_release(call_html, period_end=date(2019, 9, 30))
        self.assertEqual(parsed_call.release_kind, "call_notice_or_schedule")

        lead_body = (
            "Second-quarter revenue decreased 16% from the same quarter a year ago due to weaker industrial "
            "end-market demand across factory automation and motor-drive customers, while personal electronics "
            "revenue grew sequentially. "
        ) * 5
        txn_html = f"""
        <html><body>
        <p>{lead_body}</p>
        <p>Notice regarding forward-looking statements</p>
        <p>This release includes forward-looking statements intended to qualify for the safe harbor from liability, which are subject to risks and uncertainties:</p>
        <p>• Market demand that differs from forecasts;</p>
        <p>• Factory shutdowns, labor strikes or component shortages in our supply chain;</p>
        </body></html>
        """
        parsed_txn = parse_complete_8k_release(txn_html, period_end=date(2024, 6, 30), ticker="TXN")
        self.assertNotIn("differs from forecasts", parsed_txn.prose_narrative or "")
        self.assertNotIn("Factory shutdowns", parsed_txn.prose_narrative or "")


class UniverseAndPanelTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_protocol(Path(__file__).resolve().parents[1] / "configs" / "protocol_v2.toml")

    def test_all_peers_settings_load_and_forbid_the_frame_label(self):
        root = Path(__file__).resolve().parents[1]
        cfg = load_protocol(root / "configs" / "protocol_v1.toml")
        self.assertEqual(cfg.protocol_id, "earnings_readthrough_v1")
        self.assertFalse(cfg.xbrl.use_sec_frame_tag)
        self.assertEqual(cfg.universe.classify_core_sector(4512), "airlines_transport")
        self.assertIsNone(cfg.universe.classify_core_sector(6021))  # Bank excluded
        self.assertEqual(cfg.splits.assign_split(date(2025, 6, 30)), "prospective_post_cutoff_holdout")

    def test_which_companies_the_first_peer_study_accepts(self):
        """Industries 35 to 38, fiscal years that end around December 31, and US companies only."""
        self.assertEqual(self.cfg.protocol_id, "earnings_readthrough_v2")
        self.assertEqual(self.cfg.clock.primary_clock_mode, "first_peer_plus_1bd")
        # Full 2-digit SIC 35-38 coverage (including Terex 3537, Caterpillar 3531, Allison 3714, Abbott 3841)
        for sic_ok, expected_sec in (
            (3531, "sic_35_machinery"),
            (3537, "sic_35_machinery"),
            (3674, "sic_36_electronics"),
            (3714, "sic_37_transport_equip"),
            (3841, "sic_38_instruments"),
        ):
            self.assertTrue(self.cfg.universe.is_eligible_sic(sic_ok))
            self.assertEqual(self.cfg.universe.classify_core_sector(sic_ok), expected_sec)
        self.assertFalse(self.cfg.universe.is_eligible_sic(4512))  # Airlines excluded from primary SIC 35-38
        self.assertFalse(self.cfg.universe.is_eligible_sic(6021))  # Financials excluded

        self.assertTrue(self.cfg.universe.is_eligible_fiscal_year_end("1231"))
        self.assertTrue(self.cfg.universe.is_eligible_fiscal_year_end("1229"))  # 52/53-week year-end near Dec 31
        self.assertFalse(self.cfg.universe.is_eligible_fiscal_year_end("0630"))  # June FYE excluded in primary

        fpi_sub = {"filings": {"recent": {"form": ["20-F", "6-K", "6-K"]}}}
        dom_sub = {"filings": {"recent": {"form": ["10-K", "10-Q", "8-K"]}}}
        self.assertTrue(has_foreign_private_issuer_filings(fpi_sub))
        self.assertFalse(has_foreign_private_issuer_filings(dom_sub))

    def test_subsidiaries_are_dropped_and_every_row_is_accounted_for(self):
        """Candidates must always equal the rows kept plus the rows dropped for each reason."""
        q_rows = [
            {
                "cik": "0000018230",
                "ticker": "CAT",
                "entity_name": "CATERPILLAR INC",
                "sic": 3531,
                "period_end": "2019-09-30",
                "xbrl_revenue_usd": 12_758_000_000.0,
                "eight_k_acceptance_et": "2019-10-23T06:30:00-04:00",
            },
            {
                "cik": "0000999999",
                "ticker": "CIK0000999999",
                "entity_name": "CATERPILLAR FINANCIAL HOLDINGS LLC",
                "sic": 3531,
                "period_end": "2019-09-30",
                "xbrl_revenue_usd": 12_758_000_000.0,
                "eight_k_acceptance_et": "2019-10-23T06:30:00-04:00",
            },
            {
                "cik": "0000097216",
                "ticker": "TEX",
                "entity_name": "TEREX CORP",
                "sic": 3537,
                "period_end": "2019-09-30",
                "xbrl_revenue_usd": 1_024_600_000.0,
                "eight_k_acceptance_et": "2019-10-30T16:15:00-04:00",
            },
        ]
        kept, dropped = deduplicate_corporate_family_rows(q_rows)
        self.assertEqual([r["ticker"] for r in kept], ["CAT", "TEX"])
        self.assertEqual(len(dropped), 1)
        self.assertEqual(dropped[0]["duplicate_of_cik"], "0000018230")

        ledger_rows = [
            CandidateAttritionRow(
                target_cik="0000097216",
                ticker="TEX",
                sic=3537,
                sic2=35,
                sector="sic_35_machinery",
                calendar_quarter="2019Q3",
                period_end="2019-09-30",
                split_name="train",
                eligible=True,
                exclusion_stage="99_eligible_scored",
                exclusion_reason="eligible",
                primary_source_cik="0000018230",
                is_recast_denominator=True,
            ),
            CandidateAttritionRow(
                target_cik="0000999999",
                ticker="CIK0000999999",
                sic=3531,
                sic2=35,
                sector="sic_35_machinery",
                calendar_quarter="2019Q3",
                period_end="2019-09-30",
                split_name="train",
                eligible=False,
                exclusion_stage="02_corporate_family_deduplication",
                exclusion_reason="duplicate_of_0000018230",
            ),
        ]
        inv = invalidate_retroactive_target_leak(
            ledger_rows[0],
            newly_surfaced_reveal_et=datetime(2019, 10, 24, 8, 0, tzinfo=NY_TZ),
            cutoff_et=datetime(2019, 10, 24, 23, 59, 59, tzinfo=NY_TZ),
        )
        self.assertFalse(inv.eligible)
        self.assertEqual(inv.exclusion_stage, "08_retroactive_leak_invalidation")

        summary = summarize_cohort_flow_table(ledger_rows)
        self.assertTrue(summary["conservation_verified"])
        self.assertEqual(summary["initial_candidates"], 2)
        self.assertEqual(summary["total_eligible_scored"], 1)
        self.assertEqual(summary["total_excluded"], 1)

    def test_companies_that_share_a_first_word_stay_apart(self):
        """Applied Materials is not Applied Optoelectronics, while true subsidiaries are still found."""
        rows = [
            {
                "cik": "0000006951",
                "ticker": "AMAT",
                "entity_name": "APPLIED MATERIALS INC /DE",
                "sic": 3674,
                "period_end": "2024-06-30",
                "xbrl_revenue_usd": 6_778_000_000.0,
                "eight_k_acceptance_et": "2024-07-18T16:05:00-04:00",
            },
            {
                "cik": "0001158114",
                "ticker": "AAOI",
                "entity_name": "APPLIED OPTOELECTRONICS, INC.",
                "sic": 3674,
                "period_end": "2024-06-30",
                "xbrl_revenue_usd": 43_300_000.0,
                "eight_k_acceptance_et": "2024-07-18T16:05:00-04:00",
            },
            {
                "cik": "0000002488",
                "ticker": "AMD",
                "entity_name": "ADVANCED MICRO DEVICES INC",
                "sic": 3674,
                "period_end": "2024-06-30",
                "xbrl_revenue_usd": 5_835_000_000.0,
                "eight_k_acceptance_et": "2024-07-30T23:59:59-04:00",
            },
            {
                "cik": "0000927003",
                "ticker": "AEIS",
                "entity_name": "ADVANCED ENERGY INDUSTRIES INC",
                "sic": 3674,
                "period_end": "2024-06-30",
                "xbrl_revenue_usd": 364_700_000.0,
                "eight_k_acceptance_et": "2024-07-30T23:59:59-04:00",
            },
        ]
        kept, dropped = deduplicate_corporate_family_rows(rows)
        self.assertEqual(len(kept), 4)
        self.assertEqual(len(dropped), 0)

    def test_former_names_apply_to_their_own_dates(self):
        sub = {
            "name": "ALLISON TRANSMISSION HOLDINGS INC",
            "formerNames": [
                {"name": "CLUTCH HOLDINGS CORP", "from": "2007-06-22T00:00:00.000Z", "to": "2011-05-15T00:00:00.000Z"},
                {"name": "ALLISON TRANSMISSION INC", "from": "2011-05-16T00:00:00.000Z", "to": "2015-12-31T00:00:00.000Z"},
            ],
        }
        self.assertEqual(resolve_entity_name_at_date(sub, date(2010, 12, 31)), "CLUTCH HOLDINGS CORP")
        self.assertEqual(resolve_entity_name_at_date(sub, date(2014, 6, 30)), "ALLISON TRANSMISSION INC")
        self.assertEqual(resolve_entity_name_at_date(sub, date(2024, 6, 30)), "ALLISON TRANSMISSION HOLDINGS INC")

        hist_names = tuple(all_entity_names_for_cik(sub))
        neutered_8k = neuter_release_text(
            "Clutch Holdings Corp and Allison Transmission delivered stronger commercial vehicle transmissions.",
            entity_name="ALLISON TRANSMISSION HOLDINGS INC",
            ticker="ALSN",
            entity_aliases=hist_names,
            mask_numbers=False,
        )
        self.assertNotIn("Clutch Holdings", neutered_8k)
        self.assertNotIn("Allison Transmission", neutered_8k)

        anon_10k = anonymize_item1_company_identifiers(
            "Clutch Holdings Corp (now Allison Transmission Holdings Inc.) designs automatic transmissions.",
            entity_name="ALLISON TRANSMISSION HOLDINGS INC",
            ticker="ALSN",
            historical_names=hist_names,
        )
        self.assertNotIn("Clutch Holdings", anon_10k)
        self.assertNotIn("Allison Transmission", anon_10k)

    def test_overflow_pages_of_frequent_filers_are_read(self):
        """Large filers keep their older filings in extra files inside the SEC archive."""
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

    def test_filings_from_2011_and_preliminary_results_are_kept(self):
        """Results can also come early under Items 7.01 and 8.01."""
        cf = {
            "facts": {
                "us-gaap": {
                    "Revenues": {
                        "units": {
                            "USD": [
                                {
                                    "start": start_s,
                                    "end": end_s,
                                    "val": 60_000_000.0,
                                    "filed": filed_s,
                                    "form": "10-Q",
                                    "accn": f"acc-{end_s}",
                                    "fp": fp,
                                }
                                for (start_s, end_s, filed_s, fp) in [
                                    ("2010-01-01", "2010-03-31", "2010-05-01", "Q1"),
                                    ("2010-04-01", "2010-06-30", "2010-08-01", "Q2"),
                                    ("2010-07-01", "2010-09-30", "2010-11-01", "Q3"),
                                    ("2010-10-01", "2010-12-31", "2011-02-15", "Q4"),
                                    ("2011-01-01", "2011-03-31", "2011-05-02", "Q1"),
                                    ("2011-04-01", "2011-06-30", "2011-08-02", "Q2"),
                                ]
                            ]
                        }
                    }
                }
            }
        }
        filings = [
            {
                "form": "10-K",
                "accessionNumber": "acc-2010-12-31",
                "filingDate": "2011-02-15",
                "acceptanceDateTime": "2011-02-15T16:00:00Z",
                "reportDate": "2010-12-31",
                "primaryDocument": "10k.htm",
                "items": [],
            },
            {
                "form": "8-K",
                "accessionNumber": "acc-2011q1-701-prelim",
                "filingDate": "2011-04-12",
                "acceptanceDateTime": "2011-04-12T12:00:00Z",
                "reportDate": "2011-04-12",
                "primaryDocument": "8k_prelim.htm",
                "items": ["7.01"],
            },
            {
                "form": "8-K",
                "accessionNumber": "acc-2011q1-202",
                "filingDate": "2011-04-28",
                "acceptanceDateTime": "2011-04-28T12:00:00Z",
                "reportDate": "2011-03-31",
                "primaryDocument": "8k_er.htm",
                "items": ["2.02"],
            },
        ]
        sub = {"name": "INDUSTRIAL TEST CORP", "sic": "3531", "fiscalYearEnd": "1231", "tickers": ["ITC"]}
        q_rows, _, m_8k = build_firm_quarters_for_cik("0000123456", sub, filings, cf, self.cfg, start_year=2011)
        self.assertGreaterEqual(len(q_rows), 1)
        self.assertEqual(q_rows[0].period_end, "2011-03-31")
        queued_accns = {e.accession_number for e in m_8k}
        self.assertIn("acc-2011q1-701-prelim", queued_accns)
        self.assertIn("acc-2011q1-202", queued_accns)

    def test_the_first_peer_is_never_replaced(self):
        """If its release cannot be read the target is dropped. Moving the target's own report date must not move the
        forecast.
        """
        txt = "hydraulic excavator wheel loader construction machinery earthmoving " * 25
        item1_rows = [
            {"cik": "0001", "filing_date": "2024-02-10", "item1_text": txt},
            {"cik": "0002", "filing_date": "2024-02-10", "item1_text": txt},
            {"cik": "0003", "filing_date": "2024-02-10", "item1_text": txt},
        ]

        def _mk_u(cik, tkr, pe, fdate, yoy):
            accn = f"{cik}-{pe}"
            pri_usd = round(500_000_000.0 / (1.0 + yoy / 100.0), 2)
            return {
                "cik": cik,
                "ticker": tkr,
                "entity_name": tkr,
                "sic": 3531,
                "sector": "sic_35_machinery",
                "period_start": "2024-04-01" if pe.endswith("06-30") else "2024-01-01",
                "period_end": pe,
                "duration_days": 90,
                "fiscal_quarter_hint": "Q2" if "-06-" in pe else ("Q3" if "-09-" in pe else ("Q4" if "-12-" in pe else "Q1")),
                "split_name": "historical_test",
                "trailing_4q_revenue_usd_pit": 2_000_000_000.0,
                "xbrl_revenue_usd": 500_000_000.0,
                "xbrl_prior_year_usd": pri_usd,
                "xbrl_yoy_growth_pp": yoy,
                "xbrl_first_filed_date": fdate,
                "xbrl_source_form": "10-Q",
                "xbrl_source_accn": accn,
                "xbrl_concept": "Revenues",
                "xbrl_derivation": "standalone_3m",
                "eight_k_accession": accn,
                "eight_k_filing_date": fdate,
                "eight_k_acceptance_et": f"{fdate}T08:00:00-04:00",
                "eight_k_report_date": fdate,
                "eight_k_primary_doc": "8k.htm",
                "prelim_8k_date": None,
                "ten_qk_filing_date": fdate,
                "ten_qk_acceptance_et": f"{fdate}T16:00:00-04:00",
                "latest_10k_accession_pit": f"10k-{cik}",
                "latest_10k_filing_date_pit": "2024-02-10",
            }

        # 4 prior quarters (2023Q2..2024Q1) + 2024Q2 event so baseline b_{i,q} and R_{i,q-4} are frozen at quarter close
        hist_quarters = [
            ("2023-06-30", "2023-07-15", "2023-07-18", "2023-07-28"),
            ("2023-09-30", "2023-10-16", "2023-10-19", "2023-10-27"),
            ("2023-12-31", "2024-01-25", "2024-01-29", "2024-02-08"),
            ("2024-03-31", "2024-04-15", "2024-04-18", "2024-04-28"),
        ]
        u_rows = []
        for pe_h, d1, d2, d3 in hist_quarters:
            u_rows.extend([
                _mk_u("0001", "P1", pe_h, d1, 5.0),
                _mk_u("0002", "P2", pe_h, d2, 4.0),
                _mk_u("0003", "TGT", pe_h, d3, 6.0),
            ])
        u_rows.extend([
            _mk_u("0001", "P1", "2024-06-30", "2024-07-15", 9.0),   # Primary peer reports July 15
            _mk_u("0002", "P2", "2024-06-30", "2024-07-18", 7.0),   # Secondary peer reports July 18
            _mk_u("0003", "TGT", "2024-06-30", "2024-07-29", 11.0),  # Target reports July 29
        ])
        r_rows_ok = [
            {
                "accession_number": r["eight_k_accession"],
                "filing_date": r["eight_k_filing_date"],
                "item202_issue_date": r["eight_k_filing_date"],
                "ex99_dateline_date": r["eight_k_filing_date"],
                "ex99_table_revenue_usd": 500_000_000.0,
                "ex99_table_yoy_pp": r["xbrl_yoy_growth_pp"],
                "release_kind": "full_results_release",
            }
            for r in u_rows
        ]

        res_a = assemble_point_in_time_panel_tables(
            u_rows, r_rows_ok, item1_rows, self.cfg, clock_mode="first_peer_plus_1bd"
        )
        tgt_q2_a = [r for r in res_a.target_rows if r["cik"] == "0003" and r["period_end"] == "2024-06-30"][0]
        self.assertEqual(tgt_q2_a["primary_source_cik"], "0001")
        # July 15, 2024 (Mon) + 1 EDGAR business day = Tuesday July 16, 2024 23:59:59 ET
        self.assertEqual(tgt_q2_a["forecast_tau_et"][:10], "2024-07-16")

        # 1) Mutate Target 0003's future reveal date from July 29 -> August 12: `forecast_tau_et` MUST be invariant!
        u_mut = copy.deepcopy(u_rows)
        u_mut[-1]["eight_k_filing_date"] = "2024-08-12"
        u_mut[-1]["eight_k_acceptance_et"] = "2024-08-12T08:00:00-04:00"
        u_mut[-1]["eight_k_report_date"] = "2024-08-12"
        u_mut[-1]["ten_qk_filing_date"] = "2024-08-12"
        u_mut[-1]["ten_qk_acceptance_et"] = "2024-08-12T16:00:00-04:00"
        r_mut = copy.deepcopy(r_rows_ok)
        for rm in r_mut:
            if rm["accession_number"] == "0003-2024-06-30":
                rm["filing_date"] = "2024-08-12"
                rm["item202_issue_date"] = "2024-08-12"
                rm["ex99_dateline_date"] = "2024-08-12"
        res_b = assemble_point_in_time_panel_tables(
            u_mut, r_mut, item1_rows, self.cfg, clock_mode="first_peer_plus_1bd"
        )
        tgt_q2_b = [r for r in res_b.target_rows if r["cik"] == "0003" and r["period_end"] == "2024-06-30"][0]
        self.assertEqual(tgt_q2_a["forecast_tau_et"], tgt_q2_b["forecast_tau_et"])
        self.assertEqual(tgt_q2_a["primary_source_cik"], tgt_q2_b["primary_source_cik"])

        # 2) Corrupt Primary Peer 0001's extraction (`ex99_quarantine_reason` set): Target 0003 MUST be
        #    excluded in `attrition_ledger` rather than silently substituting later Peer 0002 ex-post!
        r_rows_corrupt = copy.deepcopy(r_rows_ok)
        for rr in r_rows_corrupt:
            if rr["accession_number"] == "0001-2024-06-30":
                rr["ex99_quarantine_reason"] = "corrupt_primary_peer_table"
                rr["ex99_table_revenue_usd"] = None
                rr["ex99_table_yoy_pp"] = None
        for ur in u_rows:
            if ur["eight_k_accession"] == "0001-2024-06-30":
                ur["xbrl_yoy_growth_pp"] = None

        res_corrupt = assemble_point_in_time_panel_tables(
            u_rows, r_rows_corrupt, item1_rows, self.cfg, clock_mode="first_peer_plus_1bd"
        )
        tgt_q2_corrupt = [
            r for r in res_corrupt.target_rows if r["cik"] == "0003" and r["period_end"] == "2024-06-30"
        ]
        # Target 0003 must NOT have Peer 0002 substituted as an actionable primary peer!
        if tgt_q2_corrupt:
            self.assertEqual(tgt_q2_corrupt[0]["num_announced_tnic_peers"], 0)
        att_summary = summarize_cohort_flow_table(res_corrupt.attrition_ledger)
        self.assertTrue(att_summary["conservation_verified"])

    def test_panel_rules_for_gaps_amendments_guidance_and_delistings(self):
        """The quarter before must be known by quarter end, with no silent step back to an older one. A late amendment
        cannot stand in for this quarter. Withdrawn guidance is noticed. Moving to another exchange is not a delisting.
        """
        # 1) Cover-page SIC & terminal deregistration vs NYSE->Nasdaq Form 25
        cover_html = """<html><body><p>STANDARD INDUSTRIAL CLASSIFICATION: CONSTRUCTION MACHINERY &amp; EQUIP [3531]</p></body></html>"""
        self.assertEqual(extract_10k_cover_page_sic(cover_html), 3531)

        sub_exchange_move = {
            "filings": {
                "recent": {
                    "form": ["25-NSE", "10-Q", "10-K"],
                    "filingDate": ["2019-05-10", "2020-05-05", "2021-02-20"],
                }
            }
        }
        self.assertIsNone(extract_terminal_deregistration_date(sub_exchange_move))

        sub_real_delist = {
            "filings": {
                "recent": {
                    "form": ["10-K", "10-Q", "15-12B"],
                    "filingDate": ["2023-02-20", "2023-08-04", "2024-01-15"],
                }
            }
        }
        self.assertEqual(extract_terminal_deregistration_date(sub_real_delist), date(2024, 1, 15))

        # 2) 52/53-week quarter-end cutoff check (`2024-07-02` -> `2024-06-30`; `2024-06-29` -> `2024-06-29`, V1 `monthly_pit_graph_cutoff` preserved)
        self.assertEqual(canonical_calendar_quarter_cutoff(date(2024, 7, 2)), date(2024, 6, 30))
        self.assertEqual(canonical_calendar_quarter_cutoff(date(2024, 6, 29)), date(2024, 6, 29))
        self.assertEqual(monthly_pit_graph_cutoff(date(2024, 6, 28)), date(2024, 6, 25))

        # 3) Reported period-end hint & guidance withdrawal detection
        q4_19_html = """
        <html><body>
        <p>Company Reports Fourth Quarter 2019 Financial Results; Withdraws 2020 Financial Guidance Due to COVID-19</p>
        <p>Due to macroeconomic uncertainty, the Company is withdrawing its full-year and quarterly financial guidance.</p>
        <table>
          <tr><th>(In millions)</th><th>Three Months Ended December 31, 2019</th><th>Three Months Ended December 31, 2018</th></tr>
          <tr><td>Total revenue</td><td>600</td><td>550</td></tr>
          <tr><td>Operating income</td><td>80</td><td>70</td></tr>
          <tr><td>Net income</td><td>55</td><td>48</td></tr>
        </table>
        </body></html>
        """
        parsed_q4 = parse_complete_8k_release(q4_19_html, period_end=date(2020, 3, 31))
        self.assertEqual(parsed_q4.reported_period_end_hint, date(2019, 12, 31))
        self.assertTrue(parsed_q4.guidance_withdrawn)
        self.assertFalse(
            extract_guidance_withdrawal_flag(
                "The Company undertakes no obligation to update or withdraw any forward-looking statements or guidance."
            )
        )

        # 4) End-to-end panel assembly testing:
        #    - Stage 02 duplicate logged in CohortFlowLedger
        #    - Delayed q-1 (> t_0) excluded with `adjacent_q_minus_1_unavailable_at_quarter_close` (NO silent q-2 fallback!)
        #    - Screen-resolved q-1 USD guidance (skipping call notice) + mid-quarter interim withdrawal
        #    - Delayed q-1 8-K blocked from hijacking quarter q
        #    - Direct-10-Q early industry reporter counted in `other_early_sic2_count`
        #    - `primary_source_is_recast` exported & Stage 01 pre-panel counts conserved
        txt = "hydraulic excavator wheel loader construction machinery earthmoving crane " * 25
        item1_rows = [
            {"cik": "0001", "filing_date": "2024-02-10", "item1_text": txt + "backhoe"},
            {"cik": "0002", "filing_date": "2024-02-10", "item1_text": txt + "trencher"},
            {"cik": "0003", "filing_date": "2024-02-10", "item1_text": txt + "grader"},
            {"cik": "0004", "filing_date": "2024-02-10", "item1_text": txt + "forklift"},
        ]

        def _mk_row(
            cik,
            tkr,
            ename,
            pe,
            fdate,
            yoy,
            *,
            orig_pri=None,
            has_8k=True,
            cand_8ks=None,
            interim_8ks=None,
            state_inc="DE",
        ):
            accn = f"{cik}-{pe}"
            pri_usd = round(500_000_000.0 / (1.0 + yoy / 100.0), 2)
            return {
                "cik": cik,
                "ticker": tkr,
                "entity_name": ename,
                "sic": 3531,
                "sector": "sic_35_machinery",
                "period_start": "2024-04-01",
                "period_end": pe,
                "duration_days": 90,
                "fiscal_quarter_hint": "Q2" if "-06-" in pe else ("Q3" if "-09-" in pe else ("Q4" if "-12-" in pe else "Q1")),
                "split_name": "historical_test",
                "trailing_4q_revenue_usd_pit": 2_000_000_000.0,
                "xbrl_revenue_usd": 500_000_000.0,
                "xbrl_prior_year_usd": pri_usd,
                "xbrl_orig_prior_year_usd": orig_pri if orig_pri is not None else pri_usd,
                "xbrl_yoy_growth_pp": yoy,
                "xbrl_first_filed_date": fdate,
                "xbrl_source_form": "10-Q",
                "xbrl_source_accn": accn,
                "xbrl_concept": "Revenues",
                "xbrl_derivation": "standalone_3m",
                "xbrl_has_discontinued_ops": orig_pri is not None,
                "state_of_incorporation": state_inc,
                "is_us_incorporated": (state_inc == "DE"),
                "eight_k_accession": accn if has_8k else None,
                "eight_k_filing_date": fdate if has_8k else None,
                "eight_k_acceptance_et": f"{fdate}T08:00:00-04:00" if has_8k else None,
                "eight_k_report_date": fdate if has_8k else None,
                "eight_k_primary_doc": "8k.htm" if has_8k else None,
                "prelim_8k_date": None,
                "ten_qk_filing_date": fdate,
                "ten_qk_acceptance_et": f"{fdate}T16:00:00-04:00",
                "latest_10k_accession_pit": f"10k-{cik}",
                "latest_10k_filing_date_pit": "2024-02-10",
                "candidate_8k_accessions_json": json.dumps(cand_8ks or ([accn] if has_8k else [])),
                "interim_guidance_8k_accessions_json": json.dumps(interim_8ks or []),
            }

        hist_qs = [
            ("2023-06-30", "2023-07-15", "2023-07-16", "2023-07-25", "2023-07-26"),
            ("2023-09-30", "2023-10-16", "2023-10-17", "2023-10-26", "2023-10-27"),
            ("2023-12-31", "2024-01-25", "2024-01-26", "2024-02-08", "2024-02-09"),
            ("2024-03-31", "2024-04-15", "2024-04-16", "2024-04-26", "2024-07-05"),  # 0004 delayed q-1 past 2024-06-30!
        ]
        u_rows = []
        r_rows = []
        for pe_h, d1, d2, d3, d4 in hist_qs:
            r1 = _mk_row("0001", "SRC", "SOURCE MACHINERY CORP", pe_h, d1, 5.0)
            r2 = _mk_row("0002", "Q10", "DIRECT TENQ EQUIP INC", pe_h, d2, 4.0, has_8k=False)
            # For 0003 in 2024-03-31, make eight_k_accession a call notice while second candidate has real USD guidance!
            if pe_h == "2024-03-31":
                r3 = _mk_row(
                    "0003",
                    "TGT",
                    "TARGET INDUSTRIAL PLC",
                    pe_h,
                    "2024-04-20",
                    6.0,
                    cand_8ks=["0003-call-notice", "0003-2024-03-31-real"],
                    state_inc="L2",
                )
                r3["eight_k_accession"] = "0003-call-notice"
            else:
                r3 = _mk_row("0003", "TGT", "TARGET INDUSTRIAL PLC", pe_h, d3, 6.0, state_inc="L2")
            r4 = _mk_row("0004", "LATE", "LATE FILER CORP", pe_h, d4, 3.0)
            u_rows.extend([r1, r2, r3, r4])

            for rr in (r1, r3, r4):
                if rr["eight_k_accession"] == "0003-call-notice":
                    r_rows.append(
                        {
                            "accession_number": "0003-call-notice",
                            "filing_date": "2024-04-20",
                            "release_kind": "call_notice_or_schedule",
                        }
                    )
                    r_rows.append(
                        {
                            "accession_number": "0003-2024-03-31-real",
                            "filing_date": "2024-04-26",
                            "item202_issue_date": "2024-04-26",
                            "ex99_dateline_date": "2024-04-26",
                            "reported_period_end_hint": "2024-03-31",
                            "ex99_table_revenue_usd": 500_000_000.0,
                            "ex99_table_yoy_pp": 6.0,
                            "release_kind": "full_results_release",
                            "guidance_unit": "USD",
                            "guidance_low": 510_000_000.0,
                            "guidance_high": 530_000_000.0,
                            "guidance_midpoint": 520_000_000.0,
                        }
                    )
                else:
                    r_rows.append(
                        {
                            "accession_number": rr["eight_k_accession"],
                            "filing_date": rr["eight_k_filing_date"],
                            "item202_issue_date": rr["eight_k_filing_date"],
                            "ex99_dateline_date": rr["eight_k_filing_date"],
                            "reported_period_end_hint": pe_h,
                            "ex99_table_revenue_usd": 500_000_000.0,
                            "ex99_table_yoy_pp": rr["xbrl_yoy_growth_pp"],
                            "release_kind": "full_results_release",
                        }
                    )

        # Q2 2024:
        # - 0001 (SRC) reports July 15 with recast denominator (orig_pri = $520M vs recast pri ~$458.7M -> is_recast=1)
        # - 0001 ALSO has a corporate-family subsidiary duplicate 0099 -> must go to Stage 02 in CohortFlowLedger!
        # - 0002 (Q10) files direct 10-Q on July 16 (no 8-K!) -> must count in `other_early_sic2_count`!
        # - 0003 (TGT) reports July 29 (also has a stale 2024-03-31 8-K/A filed July 5 in its candidate list -> must NOT hijack Q2!)
        # - 0004 (LATE) had q-1 filed July 5 (> June 30) -> must drop in Stage 04 `adjacent_q_minus_1_unavailable_at_quarter_close`!
        q2_src = _mk_row("0001", "SRC", "SOURCE MACHINERY CORP", "2024-06-30", "2024-07-15", 9.0, orig_pri=520_000_000.0)
        q2_dup = _mk_row("0099", "CIK99", "SOURCE MACHINERY HOLDINGS LLC", "2024-06-30", "2024-07-15", 9.0)
        q2_10q = _mk_row("0002", "Q10", "DIRECT TENQ EQUIP INC", "2024-06-30", "2024-07-16", 7.0, has_8k=False)
        q2_tgt = _mk_row(
            "0003",
            "TGT",
            "TARGET INDUSTRIAL PLC",
            "2024-06-30",
            "2024-07-29",
            11.0,
            cand_8ks=["0003-q1-8ka-july5", "0003-2024-06-30"],
            state_inc="L2",
        )
        q2_late = _mk_row("0004", "LATE", "LATE FILER CORP", "2024-06-30", "2024-07-30", 8.0)
        u_rows.extend([q2_src, q2_dup, q2_10q, q2_tgt, q2_late])

        r_rows.extend(
            [
                {
                    "accession_number": "0001-2024-06-30",
                    "filing_date": "2024-07-15",
                    "item202_issue_date": "2024-07-15",
                    "ex99_dateline_date": "2024-07-15",
                    "reported_period_end_hint": "2024-06-30",
                    "ex99_table_revenue_usd": 500_000_000.0,
                    "ex99_table_yoy_pp": 9.0,
                    "release_kind": "full_results_release",
                },
                {
                    "accession_number": "0003-q1-8ka-july5",
                    "form": "8-K/A",
                    "filing_date": "2024-07-05",
                    "reported_period_end_hint": "2024-03-31",
                    "ex99_table_revenue_usd": 500_000_000.0,
                    "ex99_table_yoy_pp": 6.0,
                    "release_kind": "full_results_release",
                },
                {
                    "accession_number": "0003-2024-06-30",
                    "filing_date": "2024-07-29",
                    "item202_issue_date": "2024-07-29",
                    "ex99_dateline_date": "2024-07-29",
                    "reported_period_end_hint": "2024-06-30",
                    "ex99_table_revenue_usd": 500_000_000.0,
                    "ex99_table_yoy_pp": 11.0,
                    "release_kind": "full_results_release",
                },
                {
                    "accession_number": "0004-2024-06-30",
                    "filing_date": "2024-07-30",
                    "item202_issue_date": "2024-07-30",
                    "ex99_dateline_date": "2024-07-30",
                    "reported_period_end_hint": "2024-06-30",
                    "ex99_table_revenue_usd": 500_000_000.0,
                    "ex99_table_yoy_pp": 8.0,
                    "release_kind": "full_results_release",
                },
            ]
        )

        panel = assemble_point_in_time_panel_tables(
            u_rows,
            r_rows,
            item1_rows,
            self.cfg,
            clock_mode="first_peer_plus_1bd",
            stage01_pre_panel_drops={"quarter_below_min_trailing_4q_revenue_pit": 5},
        )
        self.assertTrue(panel.cohort_flow_summary["conservation_verified"])
        self.assertEqual(panel.cohort_flow_summary["initial_candidates"], len(u_rows) + 5)

        exclusions = panel.cohort_flow_summary["exclusions_by_stage_and_reason"]
        self.assertEqual(exclusions.get("02_corporate_family_deduplication:duplicate_of_0001"), 1)
        self.assertEqual(
            exclusions.get("04_prior_history_and_baseline_b:adjacent_q_minus_1_unavailable_at_quarter_close"),
            1,
        )

        tgt_rows_0003 = [r for r in panel.target_rows if r["cik"] == "0003" and r["period_end"] == "2024-06-30"]
        self.assertEqual(len(tgt_rows_0003), 1)
        t3 = tgt_rows_0003[0]
        # Stale Q1 8-K/A on July 5 did NOT falsely invalidate Target 0003's Q2 silence!
        self.assertEqual(t3["has_prior_guidance"], 1)
        self.assertEqual(t3["has_prior_usd_guidance"], 1)
        self.assertEqual(t3["prior_guidance_withdrawn"], 0)
        self.assertAlmostEqual(t3["prior_guidance_yoy_pp"], 4.0, places=3)
        self.assertEqual(t3["other_early_sic2_count"], 1)  # Direct-10-Q peer 0002 counted!
        self.assertEqual(t3["primary_source_is_recast"], 1)  # Exported for Challenge 03!
        self.assertEqual(t3["state_of_incorporation"], "L2")
        self.assertEqual(t3["is_us_incorporated"], 0)

        # Now add an interim mid-quarter 8-K on 2024-05-15 withdrawing 0003's guidance <= t_0 (2024-06-30):
        u_withdrawn = copy.deepcopy(u_rows)
        for ur in u_withdrawn:
            if ur["cik"] == "0003" and ur["period_end"] == "2024-06-30":
                ur["interim_guidance_8k_accessions_json"] = json.dumps(["0003-may15-withdraw"])
        r_withdrawn = copy.deepcopy(r_rows) + [
            {
                "accession_number": "0003-may15-withdraw",
                "filing_date": "2024-05-15",
                "release_kind": "other_or_non_results",
                "guidance_withdrawn": True,
            }
        ]
        panel_w = assemble_point_in_time_panel_tables(
            u_withdrawn, r_withdrawn, item1_rows, self.cfg, clock_mode="first_peer_plus_1bd"
        )
        t3_w = [r for r in panel_w.target_rows if r["cik"] == "0003" and r["period_end"] == "2024-06-30"][0]
        self.assertEqual(t3_w["prior_guidance_withdrawn"], 1)
        self.assertEqual(t3_w["has_prior_guidance"], 0)
        self.assertEqual(t3_w["prior_guidance_yoy_pp"], 0.0)

    def test_a_july_target_never_sees_an_august_10k(self):
        """A September target may. Also: quarter ends of 52-week years never round up, fewer rivals mean higher
        concentration, and flat tables can be turned back into rows without loss.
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

        def _make_firm_history(cik, tkr, sic, sec, q_month_ends, lag_d):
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


if __name__ == "__main__":
    unittest.main()
