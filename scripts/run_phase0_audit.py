"""Phase 0 Live Empirical SEC EDGAR Feasibility, Clock, Neutering, and Reconciliation Audit.

Audits 20 U.S. firms across all 5 core sectors over 3 benchmark earnings seasons:
  - 2024Q2 (Historical Test window; includes the DAL -> UAL -> AAL/LUV case)
  - 2024Q4 (Tests the 15-37 day Q4 Form 8-K vs. Form 10-K gap & FY - 9M_YTD XBRL derivation)
  - 2025Q2 (Strictly Post-Cutoff Prospective Holdout window: after ChronoBERT-20241231
            and Qwen2.5-32B Sept-2024 pretraining cutoffs)

Uses the unified `match_post_period_8k_and_periodic` and `parse_complete_8k_release` pipeline
and saves auditable JSON manifests and SHA-256 document hashes under `data_manifests/`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
import json
from pathlib import Path
import re
import statistics

from earnings_readthrough.config import load_protocol
from earnings_readthrough.edgar_client import PoliteEdgarClient
from earnings_readthrough.entity_neuterer import (
    build_universe_gazetteer,
    extract_self_aliases_and_patterns,
)
from earnings_readthrough.ex99_parser import (
    parse_complete_8k_release,
    parse_html_document,
    select_earnings_exhibit_filename,
)
from earnings_readthrough.ingest.bulk_panel import (
    match_post_period_8k_and_periodic,
    merge_submission_filings,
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
    self_brand_leaked_in_neutered: bool = False
    prose_table_bloat_line_ratio: float | None = None


def _compute_table_line_bloat_ratio(text: str | None) -> float:
    """Fraction of lines dominated by >= 3 standalone numbers (measures accounting table bloat)."""
    if not text:
        return 0.0
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return 0.0
    num_heavy = 0
    for ln in lines:
        num_toks = re.findall(r"\b\d[\d,]*(?:\.\d+)?\b", ln)
        alpha_toks = re.findall(r"\b[A-Za-z]{3,}\b", ln)
        if len(num_toks) >= 4 and len(num_toks) >= len(alpha_toks):
            num_heavy += 1
    return round(num_heavy / len(lines), 4)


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

    # Pre-load submissions once to build the cross-cohort peer gazetteer
    submissions_by_cik: dict[str, dict] = {}
    cohort_entities: list[tuple[str, str]] = []
    for _, ticker, cik in PHASE0_COHORT:
        sub = client.get_submissions(cik)
        submissions_by_cik[cik] = sub
        cohort_entities.append((str(sub.get("name", ticker)), ticker))
    peer_gazetteer = build_universe_gazetteer(cohort_entities)

    audit_rows: list[FirmQuarterAuditRow] = []
    ts_by_sector_q: dict[tuple[str, str], list[tuple[FirmQuarterAuditRow, EarningsReleaseTimestamps]]] = {}
    raw_bloat_ratios: list[float] = []
    prose_bloat_ratios: list[float] = []

    for sector, ticker, cik in PHASE0_COHORT:
        sub = submissions_by_cik[cik]
        cf = client.get_companyfacts(cik)
        entity_name = str(sub.get("name", ticker))
        sic_raw = sub.get("sic")
        sic_int = int(sic_raw) if (sic_raw and str(sic_raw).isdigit()) else None
        merged_filings = merge_submission_filings(sub, [], min_filing_year=2023)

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
            main_8k, prelim_date, main_10qk = match_post_period_8k_and_periodic(
                merged_filings, xrec.period_end
            )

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
            brand_leaked = False
            prose_bloat: float | None = None

            eight_k_acc_et = None
            eight_k_fdate: date | None = None
            eight_k_rdate: date | None = None
            eight_k_accn = None

            if main_8k is not None:
                eight_k_accn = main_8k["accessionNumber"]
                eight_k_fdate = date.fromisoformat(main_8k["filingDate"])
                eight_k_rdate = (
                    date.fromisoformat(main_8k["reportDate"]) if main_8k.get("reportDate") else None
                )
                eight_k_acc_et = parse_edgar_acceptance_et(
                    main_8k["acceptanceDateTime"], eight_k_fdate
                )

                raw_8k = (
                    client.get_filing_document(cik, eight_k_accn, main_8k["primaryDocument"])
                    if main_8k.get("primaryDocument")
                    else None
                )
                idx_json = client.get_filing_index_json(cik, eight_k_accn)
                ex99_fname = select_earnings_exhibit_filename(
                    idx_json, str(main_8k.get("primaryDocument") or "")
                )
                raw_ex99 = (
                    client.get_filing_document(cik, eight_k_accn, ex99_fname)
                    if ex99_fname
                    else None
                )

                parsed = parse_complete_8k_release(
                    raw_ex99,
                    period_end=xrec.period_end,
                    raw_8k_html=raw_8k,
                    entity_name=entity_name,
                    ticker=ticker,
                    peer_gazetteer=peer_gazetteer,
                    reference_quarterly_revenue_usd=xrec.revenue_usd,
                )
                item202_dt = parsed.item202_issue_date
                ex99_sha = parsed.ex99_sha256
                ex99_dateline = parsed.ex99_dateline_date

                if raw_ex99:
                    raw_full_txt, _ = parse_html_document(raw_ex99)
                    raw_bloat_ratios.append(_compute_table_line_bloat_ratio(raw_full_txt[:24000]))
                    prose_bloat = _compute_table_line_bloat_ratio(parsed.prose_narrative)
                    prose_bloat_ratios.append(prose_bloat)

                if parsed.table_revenue is not None:
                    tbl_rev_usd = parsed.table_revenue.current_3m_revenue_usd
                    tbl_yoy_pp = parsed.table_revenue.yoy_growth_pp
                    if xrec.revenue_usd > 0:
                        tbl_diff_pct = round(
                            100.0 * abs(tbl_rev_usd - xrec.revenue_usd) / xrec.revenue_usd,
                            4,
                        )

                org_pp = parsed.organic_or_cc_growth_pp
                if parsed.guidance is not None:
                    g_ext = parsed.guidance
                    has_guide = True
                    guide_sum = f"{g_ext.basis}: [{g_ext.low}, {g_ext.high}] {g_ext.unit}"

                driver_channels = sorted(parsed.driver_snippets.keys())
                sample_quotes = {k: v[0][:240] for k, v in parsed.driver_snippets.items() if v}

                if parsed.neutered_narrative:
                    # Verify none of the issuer's self-brand patterns survived neutering
                    # (evaluated after removing protected phrases like 'United States')
                    check_txt = parsed.neutered_narrative
                    for keep in ("United States", "United Kingdom", "North American", "Latin American", "South American"):
                        check_txt = re.sub(re.escape(keep), "", check_txt, flags=re.IGNORECASE)
                    pats, _ = extract_self_aliases_and_patterns(
                        entity_name=entity_name,
                        ticker=ticker,
                        header_sample=parsed.prose_narrative or "",
                    )
                    brand_leaked = any(bool(p.search(check_txt)) for p in pats)

            ten_qk_fdate = (
                date.fromisoformat(main_10qk["filingDate"]) if main_10qk else xrec.first_filed_date
            )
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
                self_brand_leaked_in_neutered=brand_leaked,
                prose_table_bloat_line_ratio=prose_bloat,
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
        "ex99_table_reconciliation_rate": round(len(exact_reconciled) / len(with_tbl), 4)
        if with_tbl
        else 0.0,
        "forward_next_quarter_guidance_count": sum(1 for r in with_ex99 if r.has_forward_guidance),
        "organic_or_constant_currency_count": sum(
            1 for r in with_ex99 if r.organic_or_cc_growth_pp is not None
        ),
        "self_brand_leak_count_in_neutered": sum(
            1 for r in with_ex99 if r.self_brand_leaked_in_neutered
        ),
        "mean_raw_table_bloat_line_ratio": round(statistics.mean(raw_bloat_ratios), 4)
        if raw_bloat_ratios
        else 0.0,
        "mean_prose_table_bloat_line_ratio": round(statistics.mean(prose_bloat_ratios), 4)
        if prose_bloat_ratios
        else 0.0,
        "max_prose_table_bloat_line_ratio": round(max(prose_bloat_ratios), 4)
        if prose_bloat_ratios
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
