"""Protocol V2 Regression Tests: Cohort Attrition, Dual-Vintage Accounting, EDGAR Business Clock & Peer Triggering.

Covers Phases 1, 2, and 3 of the V2 Master Plan in zero-dependency Python 3.11+:
  1. Full 2-digit SIC 35-38 cohort screening, calendar FYE filter, and foreign private issuer exclusion.
  2. Corporate-family deduplication and exact `CohortFlowLedger` population-at-risk conservation.
  3. U.S. Federal / SEC EDGAR holiday calendar and post-`17:30 ET` dissemination business-day roll.
  4. Terex Q3 2019 `9.84 pp` discontinued-operations recast denominator tracking and Q4 `FY - 9M_YTD`
     reconciliation guard.
  5. Multi-exhibit conference-call-notice skipping and `TXN` `"Notice regarding forward-looking statements"`
     safe-harbor stripping.
  6. 18-month (`548`-day) 10-K freshness cap, issuer/ticker anonymization, unigram+bigram TF-IDF,
     within-SIC2 peer locking, and 60-pair blind rivalry export.
  7. `first_peer_plus_1bd` real-time trigger panel: zero ex-post primary peer substitution on failed
     extraction, and strict invariance of forecast cutoff `tau` to future target reveal mutations.
"""

from __future__ import annotations

import copy
from datetime import date, datetime
from pathlib import Path
import tempfile
import unittest

from earnings_readthrough.config import load_protocol
from earnings_readthrough.ex99_parser import (
    parse_complete_8k_release,
    rank_candidate_earnings_exhibits,
)
from earnings_readthrough.graph.tnic_pit import (
    anonymize_item1_company_identifiers,
    build_pit_competitor_graph,
    export_blind_peer_rivalry_sample,
)
from earnings_readthrough.ingest.attrition_ledger import (
    CandidateAttritionRow,
    invalidate_retroactive_target_leak,
    summarize_cohort_flow_table,
)
from earnings_readthrough.ingest.bulk_panel import (
    deduplicate_corporate_family_rows,
    has_foreign_private_issuer_filings,
)
from earnings_readthrough.ingest.panel_assembler import assemble_point_in_time_panel_tables
from earnings_readthrough.pit_clock import (
    NY_TZ,
    EarningsReleaseTimestamps,
    compute_forecast_cutoff_from_peer_et,
    compute_peer_dissemination_date_et,
    is_edgar_business_day,
    next_edgar_business_day,
)
from earnings_readthrough.xbrl_engine import (
    extract_quarterly_revenues,
    reconcile_first_release_and_xbrl,
)


class V2AccountingAndClockTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(__file__).resolve().parents[1]
        self.cfg = load_protocol(self.root / "configs" / "protocol_v2.toml")

    def test_protocol_v2_sic35_38_universe_fye_and_foreign_issuer_filters(self) -> None:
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

    def test_corporate_family_deduplication_and_attrition_ledger_conservation(self) -> None:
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

    def test_edgar_holiday_calendar_and_post_1730_et_dissemination_roll(self) -> None:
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

    def test_terex_recast_denominator_9p84pp_wedge_and_q4_discontinued_ops_guard(self) -> None:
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

    def test_multi_exhibit_call_notice_skipping_and_txn_safe_harbor_stripping(self) -> None:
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

    def test_18month_10k_staleness_cap_anonymized_bigrams_and_blind_rivalry_export(self) -> None:
        cleaned = anonymize_item1_company_identifiers(
            "Caterpillar Inc. (CAT) manufactures hydraulic excavators and aerial work platforms.",
            entity_name="Caterpillar Inc.",
            ticker="CAT",
        )
        self.assertNotIn("Caterpillar", cleaned)
        self.assertIn("hydraulic excavators", cleaned)

        mach_txt = ("hydraulic excavator bulldozer wheel loader earthmoving construction machinery " * 25)
        stale_date = "2022-02-01"  # > 548 days before 2024-06-30!
        fresh_date = "2024-02-15"
        item1_rows = [
            {"cik": "0001", "filing_date": fresh_date, "item1_text": mach_txt + "mining dump truck"},
            {"cik": "0002", "filing_date": fresh_date, "item1_text": mach_txt + "backhoe trencher"},
            {"cik": "0003", "filing_date": stale_date, "item1_text": mach_txt + "stale crawler crane"},
        ]
        sics = {"0001": 3531, "0002": 3537, "0003": 3531}
        snap = build_pit_competitor_graph(
            item1_rows,
            sics,
            as_of_date=date(2024, 6, 30),
            top_k=5,
            max_10k_age_days=548,
            ngram_max=2,
            peer_sic_scope="same_sic2",
        )
        self.assertEqual(snap.active_firms, 2)
        self.assertNotIn("0003", snap.peers_by_target)
        self.assertEqual(snap.peers_by_target["0001"][0].peer_cik, "0002")

        with tempfile.TemporaryDirectory() as tmpd:
            csv_p = export_blind_peer_rivalry_sample(
                snap, item1_rows, sics, Path(tmpd) / "rivalry.csv", sample_size=10
            )
            self.assertTrue(csv_p.exists())
            self.assertIn("shared_top_product_terms", csv_p.read_text(encoding="utf-8"))

    def test_first_peer_plus_1bd_no_expost_replacement_and_future_target_reveal_invariance(self) -> None:
        txt = "hydraulic excavator wheel loader construction machinery earthmoving " * 25
        item1_rows = [
            {"cik": "0001", "filing_date": "2024-02-10", "item1_text": txt},
            {"cik": "0002", "filing_date": "2024-02-10", "item1_text": txt},
            {"cik": "0003", "filing_date": "2024-02-10", "item1_text": txt},
        ]

        def _mk_u(cik: str, tkr: str, pe: str, fdate: str, yoy: float) -> dict:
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


if __name__ == "__main__":
    unittest.main()
