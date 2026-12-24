"""Round 1 (Section 1) Deep Data, Vintage, Clock & Panel Assembly Hardening Regression Tests.

Verifies all 12 Section-1 defects (`S1-01` through `S1-12`) and the 3 approved design contracts:
  - S1-01: Late comparative Q4 3-month footnote tags (>135d lag, e.g. CMG/YUM) never overwrite
           contemporaneous Year-Y `FY - 9M_YTD` records or shift `first_filed_date` forward +1 year.
  - S1-02: 2011-2012 filings retained; Item 7.01/8.01 post-quarter 8-Ks queued; delayed `q-1` 8-Ks
           and `8-K/A` amendments blocked from hijacking quarter `q`.
  - S1-03: Strict Q4 separate 3-month table requirement; `xbrl_has_discontinued_ops`, `state_of_incorporation`
           (`is_us_incorporated`), and `primary_source_is_recast` wired end-to-end into Challenge 03.
  - S1-04: Strict adjacent-quarter (`q-1`) contiguity at quarter-close `t_0` (no silent fallback to `q-2`).
  - S1-05: 2-digit shorthand headers (`2Q24|1Q24|2Q23`, `2Q23|2Q24`), single-cell title-row immunity,
           caption-only units, `< $10B` "in billions" tables with footnote digits, Workiva split-parens,
           `% Change` / `$ Change` column exclusion, and non-USD / unitless quarantines.
  - S1-06: Generic first-word corporate roots (`Applied Materials` vs `Applied Optoelectronics`) never collide,
           while true corporate-family duplicates flow into Stage 02 of `CohortFlowLedger`.
  - S1-07: Screen-resolved `q-1` guidance (skipping call notices), interim mid-quarter guidance updates,
           and explicit COVID-style `guidance_withdrawn` detection.
  - S1-08: Point-in-time `formerNames` resolution and historical brand-name de-identification.
  - S1-09: Tight non-wire dateline fallback, 4-EDGAR-business-day holiday-weekend wire lag tolerance,
           and `primary_source_uncertain_timestamp` quarantine without ex-post peer replacement.
  - S1-10..12: 52/53-week quarter-end graph cutoff alignment, direct-10-Q early industry controls,
           terminal deregistration vs NYSE-to-Nasdaq Form 25 distinction, 10-K cover-page SIC extraction,
           and Stage-01 top-of-funnel `CohortFlowLedger` conservation.
"""

from __future__ import annotations

import copy
from datetime import date, datetime
import json
from pathlib import Path
import unittest

from earnings_readthrough.config import load_protocol
from earnings_readthrough.entity_neuterer import neuter_release_text
from earnings_readthrough.ex99_parser import (
    _collapse_row_numbers,
    extract_ex99_dateline_date,
    extract_guidance_withdrawal_flag,
    extract_reported_period_end_hint,
    extract_table_3m_revenue,
    parse_complete_8k_release,
    parse_html_document_structured,
)
from earnings_readthrough.graph.tnic_pit import anonymize_item1_company_identifiers
from earnings_readthrough.ingest.attrition_ledger import summarize_cohort_flow_table
from earnings_readthrough.ingest.bulk_panel import (
    all_entity_names_for_cik,
    build_firm_quarters_for_cik,
    deduplicate_corporate_family_rows,
    extract_terminal_deregistration_date,
    resolve_entity_name_at_date,
)
from earnings_readthrough.ingest.item1_parser import extract_10k_cover_page_sic
from earnings_readthrough.ingest.panel_assembler import (
    assemble_point_in_time_panel_tables,
    canonical_calendar_quarter_cutoff,
    monthly_pit_graph_cutoff,
)
from earnings_readthrough.pit_clock import (
    NY_TZ,
    EarningsReleaseTimestamps,
    count_edgar_business_days_between,
    resolve_target_earliest_reveal,
)
from earnings_readthrough.xbrl_engine import (
    extract_quarterly_revenues,
    reconcile_first_release_and_xbrl,
)


class V2Section1DataHardeningTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(__file__).resolve().parents[1]
        self.cfg = load_protocol(self.root / "configs" / "protocol_v2.toml")

    def test_s1_01_late_comparative_q4_3m_footnote_does_not_overwrite_contemporaneous_10k(self) -> None:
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

    def test_s1_03_strict_q4_separate_3m_table_rule_even_without_disc_ops(self) -> None:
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

    def test_s1_05_ex99_table_shorthand_2digit_captions_billions_split_parens_and_non_usd(self) -> None:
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

    def test_s1_06_generic_first_word_firms_never_collide_while_true_family_dups_preserved(self) -> None:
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

    def test_s1_08_former_names_pit_resolution_and_historical_deidentification(self) -> None:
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

    def test_s1_09_dateline_ma_guard_and_holiday_weekend_4_business_day_wire_lag(self) -> None:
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

    def test_s1_02_04_07_10_11_12_panel_assembly_contiguity_hijacks_guidance_dereg_and_recast(self) -> None:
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
            cik: str,
            tkr: str,
            ename: str,
            pe: str,
            fdate: str,
            yoy: float,
            *,
            orig_pri: float | None = None,
            has_8k: bool = True,
            cand_8ks: list[str] | None = None,
            interim_8ks: list[str] | None = None,
            state_inc: str = "DE",
        ) -> dict:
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
        u_rows: list[dict] = []
        r_rows: list[dict] = []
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

    def test_s1_02_build_firm_quarters_2011_and_item_701_manifest_inclusion(self) -> None:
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


if __name__ == "__main__":
    unittest.main()
