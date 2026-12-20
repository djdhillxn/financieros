"""Phase 0 Live Empirical SEC EDGAR Feasibility, Clock, and Reconciliation Audit.

Audits 20 U.S. firms across all 5 core sectors over 3 benchmark earnings seasons:
  - 2024Q2 (Historical Test window; includes the DAL -> UAL -> AAL/LUV case)
  - 2024Q4 (Tests the 15-35 day Q4 Form 8-K vs. Form 10-K gap & FY - 9M_YTD XBRL derivation)
  - 2025Q2 (Strictly Post-Cutoff Prospective Holdout window: after ChronoBERT-20241231
            and Llama-3.1-70B July-2024 pretraining cutoffs)

Saves auditable JSON manifests and SHA-256 document hashes under `data_manifests/`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
import statistics

from earnings_readthrough.config import load_protocol
from earnings_readthrough.edgar_client import PoliteEdgarClient
from earnings_readthrough.ex99_parser import (
    extract_driver_evidence_snippets,
    extract_ex99_dateline_date,
    extract_forward_revenue_guidance,
    extract_item202_issue_date,
    extract_organic_or_cc_growth_pp,
    extract_table_3m_revenue,
    parse_html_document,
    select_earnings_exhibit_filename,
)
from earnings_readthrough.pit_clock import (
    EarningsReleaseTimestamps,
    evaluate_peer_target_clock,
    parse_edgar_acceptance_et,
    resolve_target_earliest_reveal,
)
from earnings_readthrough.xbrl_engine import QuarterlyRevenueRecord, extract_quarterly_revenues

PHASE0_COHORT: tuple[tuple[str, str, str], ...] = (
    # Airlines & Transport (SIC 4512)
    ("airlines_transport", "DAL", "0000027904"),
    ("airlines_transport", "UAL", "0000100517"),
    ("airlines_transport", "AAL", "0000006201"),
    ("airlines_transport", "LUV", "0000092380"),
    # Semiconductors & Hardware (SIC 3674)
    ("semis_hardware", "TXN", "0000097476"),
    ("semis_hardware", "INTC", "0000050863"),
    ("semis_hardware", "AMD", "0000002488"),
    ("semis_hardware", "ON", "0001097864"),
    # Enterprise Software (SIC 7372)
    ("enterprise_software", "NOW", "0001373715"),
    ("enterprise_software", "MSFT", "0000789019"),
    ("enterprise_software", "DDOG", "0001561550"),
    ("enterprise_software", "HUBS", "0001404655"),
    # Retail & Restaurants (SIC 5812)
    ("retail_consumer", "CMG", "0001058090"),
    ("retail_consumer", "MCD", "0000063908"),
    ("retail_consumer", "YUM", "0001041061"),
    ("retail_consumer", "WEN", "0000030697"),
    # MedTech & Industrials (SIC 3841 / 3842)
    ("medtech_industrials", "ABT", "0000001800"),
    ("medtech_industrials", "ISRG", "0001035267"),
    ("medtech_industrials", "BSX", "0000885725"),
    ("medtech_industrials", "SYK", "0000310764"),
)

AUDIT_QUARTER_WINDOWS: dict[str, tuple[date, date]] = {
    "2024Q2": (date(2024, 6, 15), date(2024, 7, 7)),
    "2024Q4": (date(2024, 12, 20), date(2025, 1, 7)),
    "2025Q2": (date(2025, 6, 15), date(2025, 7, 7)),
}


@dataclass
class FirmQuarterAuditRow:
    sector: str
    ticker: str
    cik: str
    entity_name: str
    sic: int | None
    quarter_label: str
    split_name: str
    period_end: str
    xbrl_derivation: str
    xbrl_concept: str
    xbrl_revenue_usd: float
    xbrl_prior_year_usd: float | None
    xbrl_yoy_growth_pp: float | None
    xbrl_first_filed_date: str
    eight_k_accession: str | None
    eight_k_filing_date: str | None
    eight_k_acceptance_et: str | None
    eight_k_report_date: str | None
    item202_issue_date: str | None
    ex99_filename: str | None
    ex99_sha256: str | None
    ex99_dateline_date: str | None
    earliest_reveal_et: str | None
    earliest_reveal_source: str | None
    wire_to_8k_lag_days: int | None
    eight_k_to_xbrl_lag_days: int | None
    ex99_table_revenue_usd: float | None
    ex99_table_yoy_pp: float | None
    table_vs_xbrl_diff_pct: float | None
    organic_or_cc_growth_pp: float | None
    has_forward_guidance: bool
    forward_guidance_summary: str | None
    driver_channels_detected: list[str]
    sample_driver_quotes: dict[str, str]


def _find_period_filings(
    submissions: dict,
    period_end: date,
) -> tuple[dict | None, date | None, dict | None]:
    """Find the earliest post-period Item 2.02 8-K (and any earlier prelim 2.02) + matching 10-Q/10-K."""
    recent = submissions.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    n = len(forms)

    item202_candidates: list[dict] = []
    periodic_candidates: list[dict] = []

    for i in range(n):
        form = forms[i]
        fdate = date.fromisoformat(recent["filingDate"][i])
        if not (period_end + timedelta(days=2) <= fdate <= period_end + timedelta(days=75)):
            continue
        rdate_s = recent["reportDate"][i]
        rdate = date.fromisoformat(rdate_s) if rdate_s else None
        items_raw = recent["items"][i]
        items_list = items_raw if isinstance(items_raw, list) else [str(items_raw)]

        entry = {
            "form": form,
            "accessionNumber": recent["accessionNumber"][i],
            "filingDate": fdate,
            "acceptanceDateTime": recent["acceptanceDateTime"][i],
            "reportDate": rdate,
            "primaryDocument": recent["primaryDocument"][i],
            "items": items_list,
        }
        if form == "8-K" and any("2.02" in str(it) for it in items_list):
            item202_candidates.append(entry)
        elif form in {"10-Q", "10-K"}:
            if rdate is not None and abs((rdate - period_end).days) <= 5:
                periodic_candidates.append(entry)

    item202_candidates.sort(key=lambda x: x["acceptanceDateTime"] or x["filingDate"].isoformat())
    periodic_candidates.sort(key=lambda x: x["acceptanceDateTime"] or x["filingDate"].isoformat())

    prelim_date: date | None = None
    main_8k: dict | None = None
    if len(item202_candidates) == 1:
        main_8k = item202_candidates[0]
    elif len(item202_candidates) >= 2:
        # Check if first 8-K was an early pre-announcement (<=18 days after q-end and >=6 days before full release)
        first_c, second_c = item202_candidates[0], item202_candidates[1]
        if (first_c["filingDate"] - period_end).days <= 18 and (
            second_c["filingDate"] - first_c["filingDate"]
        ).days >= 6:
            prelim_date = first_c["filingDate"]
            main_8k = second_c
        else:
            main_8k = first_c

    main_10qk = periodic_candidates[0] if periodic_candidates else None
    return main_8k, prelim_date, main_10qk


def run_audit() -> None:
    root = Path(__file__).resolve().parents[1]
    cfg = load_protocol(root / "configs" / "protocol_v1.toml")
    client = PoliteEdgarClient(
        cache_dir=root / cfg.storage.local_cache_dir,
        max_req_per_sec=cfg.storage.sec_rate_limit_req_per_sec,
        max_cache_mb=cfg.storage.max_local_cache_mb,
    )
    manifest_dir = root / "data_manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)

    audit_rows: list[FirmQuarterAuditRow] = []
    ts_by_sector_q: dict[tuple[str, str], list[tuple[FirmQuarterAuditRow, EarningsReleaseTimestamps]]] = {}

    for sector, ticker, cik in PHASE0_COHORT:
        sub = client.get_submissions(cik)
        cf = client.get_companyfacts(cik)
        entity_name = str(sub.get("name", ticker))
        sic_raw = sub.get("sic")
        sic_int = int(sic_raw) if (sic_raw and str(sic_raw).isdigit()) else None

        q_revs = extract_quarterly_revenues(
            cf,
            concepts_priority=cfg.xbrl.revenue_concepts_priority,
            q_duration=cfg.xbrl.q_standalone_duration_days,
            q_retail_16wk=cfg.xbrl.q_retail_16wk_duration_days,
            q3_ytd_duration=cfg.xbrl.q3_ytd_duration_days,
            fy_duration=cfg.xbrl.fy_duration_days,
        )

        for q_label, (win_lo, win_hi) in AUDIT_QUARTER_WINDOWS.items():
            matches: list[QuarterlyRevenueRecord] = [
                r for r in q_revs if win_lo <= r.period_end <= win_hi
            ]
            if not matches:
                print(f"[WARN] No XBRL quarter in {q_label} for {ticker} ({cik})")
                continue
            xrec = matches[0]
            main_8k, prelim_date, main_10qk = _find_period_filings(sub, xrec.period_end)

            item202_dt: date | None = None
            ex99_fname: str | None = None
            ex99_sha: str | None = None
            ex99_dateline: date | None = None
            tbl_rev_usd: float | None = None
            tbl_yoy_pp: float | None = None
            tbl_diff_pct: float | None = None
            org_pp: float | None = None
            has_guide = False
            guide_sum: str | None = None
            driver_channels: list[str] = []
            sample_quotes: dict[str, str] = {}

            eight_k_acc_et = None
            eight_k_fdate = None
            eight_k_rdate = None
            eight_k_accn = None

            if main_8k is not None:
                eight_k_accn = main_8k["accessionNumber"]
                eight_k_fdate = main_8k["filingDate"]
                eight_k_rdate = main_8k["reportDate"]
                eight_k_acc_et = parse_edgar_acceptance_et(
                    main_8k["acceptanceDateTime"], eight_k_fdate
                )

                # Fetch primary 8-K doc for Item 2.02 issue date
                if main_8k["primaryDocument"]:
                    raw_8k = client.get_filing_document(
                        cik, eight_k_accn, main_8k["primaryDocument"]
                    )
                    txt_8k, _ = parse_html_document(raw_8k)
                    item202_dt = extract_item202_issue_date(txt_8k, xrec.period_end)

                # Fetch index.json to locate Exhibit 99.1 earnings press release
                idx_json = client.get_filing_index_json(cik, eight_k_accn)
                ex99_fname = select_earnings_exhibit_filename(
                    idx_json, main_8k["primaryDocument"]
                )
                if ex99_fname:
                    raw_ex99 = client.get_filing_document(cik, eight_k_accn, ex99_fname)
                    ex99_sha = hashlib.sha256(raw_ex99.encode("utf-8")).hexdigest()
                    txt_ex99, tbls_ex99 = parse_html_document(raw_ex99)
                    ex99_dateline = extract_ex99_dateline_date(txt_ex99, xrec.period_end)

                    trev = extract_table_3m_revenue(tbls_ex99, xrec.period_end, full_text=txt_ex99)
                    if trev is not None:
                        tbl_rev_usd = trev.current_3m_revenue_usd
                        tbl_yoy_pp = trev.yoy_growth_pp
                        if xrec.revenue_usd > 0:
                            tbl_diff_pct = round(
                                100.0 * abs(tbl_rev_usd - xrec.revenue_usd) / xrec.revenue_usd,
                                4,
                            )

                    org_pp, _ = extract_organic_or_cc_growth_pp(txt_ex99)
                    g_ext = extract_forward_revenue_guidance(txt_ex99)
                    if g_ext is not None:
                        has_guide = True
                        guide_sum = f"{g_ext.basis}: [{g_ext.low}, {g_ext.high}] {g_ext.unit}"

                    snippets = extract_driver_evidence_snippets(txt_ex99, max_per_channel=1)
                    driver_channels = sorted(snippets.keys())
                    sample_quotes = {k: v[0][:240] for k, v in snippets.items()}

            ten_qk_fdate = main_10qk["filingDate"] if main_10qk else xrec.first_filed_date
            ten_qk_acc_et = (
                parse_edgar_acceptance_et(main_10qk["acceptanceDateTime"], ten_qk_fdate)
                if main_10qk
                else None
            )

            ev_ts = EarningsReleaseTimestamps(
                cik=cik,
                ticker=ticker,
                period_end=xrec.period_end,
                eight_k_accession=eight_k_accn,
                eight_k_filing_date=eight_k_fdate,
                eight_k_acceptance_et=eight_k_acc_et,
                eight_k_report_date=eight_k_rdate,
                item202_issue_date=item202_dt,
                ex99_dateline_date=ex99_dateline,
                prelim_8k_date=prelim_date,
                ten_qk_filing_date=ten_qk_fdate,
                ten_qk_acceptance_et=ten_qk_acc_et,
            )
            reveal_res = resolve_target_earliest_reveal(ev_ts)
            lag_8k_to_xbrl = (
                (xrec.first_filed_date - eight_k_fdate).days if eight_k_fdate is not None else None
            )

            row = FirmQuarterAuditRow(
                sector=sector,
                ticker=ticker,
                cik=cik,
                entity_name=entity_name,
                sic=sic_int,
                quarter_label=q_label,
                split_name=cfg.splits.assign_split(xrec.period_end),
                period_end=xrec.period_end.isoformat(),
                xbrl_derivation=xrec.derivation,
                xbrl_concept=xrec.concept,
                xbrl_revenue_usd=xrec.revenue_usd,
                xbrl_prior_year_usd=xrec.prior_year_revenue_usd,
                xbrl_yoy_growth_pp=xrec.yoy_growth_pp,
                xbrl_first_filed_date=xrec.first_filed_date.isoformat(),
                eight_k_accession=eight_k_accn,
                eight_k_filing_date=eight_k_fdate.isoformat() if eight_k_fdate else None,
                eight_k_acceptance_et=eight_k_acc_et.isoformat() if eight_k_acc_et else None,
                eight_k_report_date=eight_k_rdate.isoformat() if eight_k_rdate else None,
                item202_issue_date=item202_dt.isoformat() if item202_dt else None,
                ex99_filename=ex99_fname,
                ex99_sha256=ex99_sha,
                ex99_dateline_date=ex99_dateline.isoformat() if ex99_dateline else None,
                earliest_reveal_et=reveal_res.earliest_reveal_et.isoformat(),
                earliest_reveal_source=reveal_res.binding_source,
                wire_to_8k_lag_days=reveal_res.wire_to_edgar_lag_days,
                eight_k_to_xbrl_lag_days=lag_8k_to_xbrl,
                ex99_table_revenue_usd=tbl_rev_usd,
                ex99_table_yoy_pp=tbl_yoy_pp,
                table_vs_xbrl_diff_pct=tbl_diff_pct,
                organic_or_cc_growth_pp=org_pp,
                has_forward_guidance=has_guide,
                forward_guidance_summary=guide_sum,
                driver_channels_detected=driver_channels,
                sample_driver_quotes=sample_quotes,
            )
            audit_rows.append(row)
            ts_by_sector_q.setdefault((sector, q_label), []).append((row, ev_ts))

    # Evaluate all ordered intra-sector (peer j -> target i) candidate pairs
    certified_pairs: list[dict] = []
    rejected_reasons: dict[str, int] = {}

    for (sector, q_label), entries in sorted(ts_by_sector_q.items()):
        for row_j, ts_j in entries:
            if ts_j.eight_k_acceptance_et is None:
                continue
            for row_i, ts_i in entries:
                if row_j.cik == row_i.cik:
                    continue
                res = evaluate_peer_target_clock(
                    peer=ts_j,
                    target=ts_i,
                    strict_period_max_days=cfg.clock.strict_period_end_alignment_max_days,
                    staggered_window_days=cfg.clock.staggered_bellwether_period_diff_days,
                    safety_buffer_days=cfg.clock.target_safety_buffer_days,
                    min_lead_days=cfg.clock.min_peer_lead_days,
                    max_lead_days=cfg.clock.max_peer_lead_days,
                )
                if res.eligible:
                    certified_pairs.append(
                        {
                            "sector": sector,
                            "quarter_label": q_label,
                            "split_name": row_i.split_name,
                            "peer_ticker": row_j.ticker,
                            "peer_cik": row_j.cik,
                            "peer_8k_acceptance_et": res.peer_available_et.isoformat()
                            if res.peer_available_et
                            else None,
                            "peer_yoy_growth_pp": row_j.ex99_table_yoy_pp
                            if row_j.ex99_table_yoy_pp is not None
                            else row_j.xbrl_yoy_growth_pp,
                            "peer_driver_channels": row_j.driver_channels_detected,
                            "forecast_freeze_tau_et": res.forecast_freeze_et.isoformat()
                            if res.forecast_freeze_et
                            else None,
                            "target_ticker": row_i.ticker,
                            "target_cik": row_i.cik,
                            "target_earliest_reveal_et": res.target_earliest_reveal_et.isoformat()
                            if res.target_earliest_reveal_et
                            else None,
                            "target_yoy_growth_pp": row_i.xbrl_yoy_growth_pp,
                            "lead_calendar_days": res.lead_calendar_days,
                            "alignment_cohort": res.alignment_cohort,
                        }
                    )
                else:
                    bucket = res.reason.split("_")[0] if "lead" not in res.reason else res.reason.rsplit("_", 1)[0]
                    rejected_reasons[bucket] = rejected_reasons.get(bucket, 0) + 1

    # Aggregate Phase 0 feasibility metrics
    with_8k = [r for r in audit_rows if r.eight_k_accession is not None]
    with_ex99 = [r for r in with_8k if r.ex99_filename is not None]
    with_tbl = [r for r in with_ex99 if r.table_vs_xbrl_diff_pct is not None]
    exact_reconciled = [r for r in with_tbl if (r.table_vs_xbrl_diff_pct or 0.0) <= 0.5]
    q4_lags = [
        r.eight_k_to_xbrl_lag_days
        for r in audit_rows
        if r.quarter_label == "2024Q4" and r.eight_k_to_xbrl_lag_days is not None
    ]
    q2_lags = [
        r.eight_k_to_xbrl_lag_days
        for r in audit_rows
        if r.quarter_label in {"2024Q2", "2025Q2"} and r.eight_k_to_xbrl_lag_days is not None
    ]
    wire_lags = [r.wire_to_8k_lag_days for r in with_8k if r.wire_to_8k_lag_days is not None]

    cache_mb = round(client.current_cache_bytes() / (1024 * 1024), 2)
    summary = {
        "protocol_id": cfg.protocol_id,
        "firms_audited": len(PHASE0_COHORT),
        "sectors_audited": 5,
        "firm_quarters_audited": len(audit_rows),
        "item202_8k_coverage_count": len(with_8k),
        "ex99_press_release_coverage_count": len(with_ex99),
        "ex99_table_parsed_count": len(with_tbl),
        "ex99_table_within_0p5pct_of_xbrl_count": len(exact_reconciled),
        "ex99_table_reconciliation_rate": round(
            len(exact_reconciled) / len(with_tbl), 4
        )
        if with_tbl
        else 0.0,
        "median_q2_8k_to_10q_lag_days": statistics.median(q2_lags) if q2_lags else None,
        "max_q2_8k_to_10q_lag_days": max(q2_lags) if q2_lags else None,
        "median_q4_8k_to_10k_lag_days": statistics.median(q4_lags) if q4_lags else None,
        "max_q4_8k_to_10k_lag_days": max(q4_lags) if q4_lags else None,
        "wire_dateline_to_8k_lag_days_distribution": {
            "min": min(wire_lags) if wire_lags else None,
            "median": statistics.median(wire_lags) if wire_lags else None,
            "max": max(wire_lags) if wire_lags else None,
        },
        "certified_actionable_peer_target_pairs": len(certified_pairs),
        "certified_pairs_by_sector": {
            s: sum(1 for p in certified_pairs if p["sector"] == s)
            for s in sorted({s for s, _, _ in PHASE0_COHORT})
        },
        "certified_pairs_by_quarter": {
            q: sum(1 for p in certified_pairs if p["quarter_label"] == q)
            for q in AUDIT_QUARTER_WINDOWS
        },
        "local_cache_used_mb": cache_mb,
    }

    (manifest_dir / "phase0_firm_quarters.json").write_text(
        json.dumps([asdict(r) for r in audit_rows], indent=2), encoding="utf-8"
    )
    (manifest_dir / "phase0_certified_pairs.json").write_text(
        json.dumps(certified_pairs, indent=2), encoding="utf-8"
    )
    (manifest_dir / "phase0_summary_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run_audit()
