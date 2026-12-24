"""Bulk SEC EDGAR Universe & Quarterly Panel Index Builder (`submissions.zip` + `companyfacts.zip`).

Designed to run on Google Colab's fast local NVMe scratch disk (`/content/work/`), streaming
directly through SEC's two official bulk archives (~2.8 GB combined):
  - `https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip`
  - `https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip`

Crucial engineering details:
  1. Retains all delisted, merged, and bankrupt domestic issuers (zero survivorship bias).
  2. Merges overflow pagination files (`CIK##########-submissions-001.json`) inside
     `submissions.zip` so large frequent filers do not lose their 2016-2020 history.
  3. Evaluates trailing 4-quarter revenue >= $100M strictly point-in-time (`filed <= period_end`)
     so companies are neither included nor excluded based on future growth.
  4. Saves compact Parquet tables (`universe_quarters.parquet`, `target_10k_manifest.parquet`,
     `target_8k_manifest.parquet`) atomically to Google Drive.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, timedelta
import json
from pathlib import Path
import shutil
from typing import Any
import urllib.request
import zipfile

from earnings_readthrough.config import ProtocolConfig
from earnings_readthrough.edgar_client import DEFAULT_USER_AGENT
from earnings_readthrough.entity_neuterer import _strip_legal_suffixes
from earnings_readthrough.pit_clock import parse_edgar_acceptance_et
from earnings_readthrough.xbrl_engine import QuarterlyRevenueRecord, extract_quarterly_revenues

FOREIGN_PRIVATE_ISSUER_FORMS = frozenset({"20-F", "20-F/A", "40-F", "40-F/A", "6-K", "6-K/A"})
EARNINGS_OR_PRELIM_8K_ITEMS = ("2.02", "7.01", "8.01")

SEC_SUBMISSIONS_ZIP_URL = "https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip"
SEC_COMPANYFACTS_ZIP_URL = "https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip"


@dataclass(frozen=True)
class FilingIndexEntry:
    cik: str
    ticker: str
    entity_name: str
    sic: int
    sector: str
    form: str
    accession_number: str
    filing_date: str
    acceptance_et: str
    report_date: str | None
    primary_document: str
    items: str
    matched_period_end: str | None = None


@dataclass(frozen=True)
class FirmQuarterIndexRow:
    cik: str
    ticker: str
    entity_name: str
    sic: int
    sector: str
    period_start: str
    period_end: str
    duration_days: int
    fiscal_quarter_hint: str
    split_name: str
    trailing_4q_revenue_usd_pit: float
    xbrl_revenue_usd: float
    xbrl_prior_year_usd: float | None
    xbrl_yoy_growth_pp: float | None
    xbrl_first_filed_date: str
    xbrl_source_form: str
    xbrl_source_accn: str
    xbrl_concept: str
    xbrl_derivation: str
    eight_k_accession: str | None
    eight_k_filing_date: str | None
    eight_k_acceptance_et: str | None
    eight_k_report_date: str | None
    eight_k_primary_doc: str | None
    prelim_8k_date: str | None
    ten_qk_filing_date: str
    ten_qk_acceptance_et: str | None
    latest_10k_accession_pit: str | None
    latest_10k_filing_date_pit: str | None
    candidate_8k_accessions_json: str = "[]"
    xbrl_orig_prior_year_usd: float | None = None
    xbrl_is_recast_denominator: bool = False
    xbrl_recast_wedge_pp: float | None = None


def download_bulk_zip_if_needed(
    url: str,
    dest_path: str | Path,
    user_agent: str = DEFAULT_USER_AGENT,
) -> Path:
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100_000_000:
        print(f"[bulk] Using existing {dest.name} ({dest.stat().st_size / 1e9:.2f} GB)")
        return dest

    tmp_path = dest.with_suffix(".part")
    print(f"[bulk] Downloading {url} -> {dest} ...")
    req = urllib.request.Request(url, headers={"User-Agent": user_agent, "Accept": "*/*"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp_path.open("wb") as out_f:
        shutil.copyfileobj(resp, out_f, length=4 * 1024 * 1024)
    tmp_path.replace(dest)
    print(f"[bulk] Finished {dest.name} ({dest.stat().st_size / 1e9:.2f} GB)")
    return dest


def has_foreign_private_issuer_filings(
    main_sub: dict[str, Any],
    overflow_jsons: list[dict[str, Any]] | None = None,
) -> bool:
    """Detect foreign private issuers filing 20-F, 40-F, or 6-K rather than domestic 10-K/10-Q/8-K."""
    blocks = [main_sub.get("filings", {}).get("recent", {})] + (overflow_jsons or [])
    has_10k = False
    has_foreign = False
    for blk in blocks:
        for form in blk.get("form", []):
            if form in {"10-K", "10-K/A"}:
                has_10k = True
            elif form in FOREIGN_PRIVATE_ISSUER_FORMS:
                has_foreign = True
    return has_foreign and not has_10k


def merge_submission_filings(
    main_sub: dict[str, Any],
    overflow_jsons: list[dict[str, Any]],
    min_filing_year: int = 2011,
) -> list[dict[str, Any]]:
    """Combine `filings.recent` with any `-submissions-001.json` overflow blocks."""
    blocks = [main_sub.get("filings", {}).get("recent", {})] + overflow_jsons
    merged: list[dict[str, Any]] = []
    seen_accns: set[str] = set()

    for blk in blocks:
        forms = blk.get("form", [])
        f_dates = blk.get("filingDate", [])
        accns = blk.get("accessionNumber", [])
        accepts = blk.get("acceptanceDateTime", [])
        r_dates = blk.get("reportDate", [])
        p_docs = blk.get("primaryDocument", [])
        items_col = blk.get("items", [])

        for i, form in enumerate(forms):
            if form not in {"8-K", "8-K/A", "10-Q", "10-K", "10-Q/A", "10-K/A"}:
                continue
            fdate_s = f_dates[i] if i < len(f_dates) else ""
            if not fdate_s or int(fdate_s[:4]) < min_filing_year:
                continue
            accn = accns[i]
            if accn in seen_accns:
                continue
            seen_accns.add(accn)
            raw_items = items_col[i] if i < len(items_col) else []
            items_list = raw_items if isinstance(raw_items, list) else [str(raw_items)]
            merged.append(
                {
                    "form": form,
                    "accessionNumber": accn,
                    "filingDate": fdate_s,
                    "acceptanceDateTime": accepts[i] if i < len(accepts) else "",
                    "reportDate": r_dates[i] if i < len(r_dates) else "",
                    "primaryDocument": p_docs[i] if i < len(p_docs) else "",
                    "items": items_list,
                }
            )

    merged.sort(key=lambda r: (r["filingDate"], r["acceptanceDateTime"] or ""))
    return merged


def list_post_period_candidate_8ks(
    filings: list[dict[str, Any]],
    period_end: date,
    max_lag_days: int = 75,
    upper_bound_date: date | None = None,
    include_reg_fd_and_other_items: bool = True,
) -> list[dict[str, Any]]:
    """Return all chronological post-quarter 8-Ks carrying Item 2.02 (or 7.01/8.01 pre-announcements)."""
    win_lo = period_end + timedelta(days=1)
    win_hi = period_end + timedelta(days=max_lag_days)
    if upper_bound_date is not None and upper_bound_date < win_hi:
        win_hi = upper_bound_date

    allowed_items = EARNINGS_OR_PRELIM_8K_ITEMS if include_reg_fd_and_other_items else ("2.02",)
    cands: list[dict[str, Any]] = []
    for fl in filings:
        fdate = _as_date(fl.get("filingDate"))
        if fdate is None or not (win_lo <= fdate <= win_hi):
            continue
        form = str(fl.get("form") or "")
        if form not in {"8-K", "8-K/A"}:
            continue
        items_raw = fl.get("items") or []
        items_list = items_raw if isinstance(items_raw, list) else [str(items_raw)]
        if any(any(code in str(it) for code in allowed_items) for it in items_list):
            cands.append(fl)

    cands.sort(key=lambda x: (str(x.get("filingDate") or ""), str(x.get("acceptanceDateTime") or "")))
    return cands


def deduplicate_corporate_family_rows(
    quarter_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Exclude parent-subsidiary or dual-registrant duplicate filings of one consolidated result.

    Detects co-reporting corporate-family duplicates sharing the same `(period_end, sic2)` and either:
      1. Identical `eight_k_acceptance_et` timestamp and normalized corporate root prefix, OR
      2. Identical normalized corporate family root and `xbrl_revenue_usd` within `0.01%`.
    Retains the canonical registrant (preferring active ticker, then lower numeric CIK) and returns
    `(kept_rows, dropped_duplicate_rows)` for the Cohort Flow Attrition Ledger.
    """
    ordered = sorted(
        quarter_rows,
        key=lambda r: (
            str(r.get("period_end", "")),
            0 if not str(r.get("ticker", "")).startswith("CIK") else 1,
            int(str(r.get("cik", "0")) or 0),
        ),
    )
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    seen_by_pe_sic2: dict[tuple[str, int], list[tuple[str, float, str | None, str]]] = {}

    for row in ordered:
        pe = str(row.get("period_end", ""))[:10]
        sic2 = int(row.get("sic", 0)) // 100
        ename_root = _strip_legal_suffixes(str(row.get("entity_name", ""))).lower().split()
        root_key = " ".join(ename_root[:2]) if len(ename_root) >= 2 else (ename_root[0] if ename_root else "")
        rev = float(row.get("xbrl_revenue_usd") or 0.0)
        acc_et = str(row.get("eight_k_acceptance_et") or "") or None
        cik = str(row.get("cik", ""))

        bucket = seen_by_pe_sic2.setdefault((pe, sic2), [])
        is_dup = False
        parent_cik = None
        for prev_root, prev_rev, prev_acc_et, prev_cik in bucket:
            if prev_cik == cik:
                continue
            same_root = bool(root_key and prev_root and (root_key == prev_root or root_key.split()[0] == prev_root.split()[0]))
            same_rev = (rev > 0 and prev_rev > 0 and abs(rev - prev_rev) / prev_rev <= 0.0001)
            same_acc_ts = bool(acc_et and prev_acc_et and acc_et == prev_acc_et)
            if same_root and (same_rev or same_acc_ts):
                is_dup = True
                parent_cik = prev_cik
                break

        if is_dup:
            dup_copy = dict(row)
            dup_copy["duplicate_of_cik"] = parent_cik
            dropped.append(dup_copy)
        else:
            kept.append(row)
            bucket.append((root_key, rev, acc_et, cik))

    return kept, dropped


def _as_date(val: Any) -> date | None:
    if val is None or val == "":
        return None
    if isinstance(val, date):
        return val
    return date.fromisoformat(str(val)[:10])


def match_post_period_8k_and_periodic(
    filings: list[dict[str, Any]],
    period_end: date,
    max_lag_days: int = 75,
    upper_bound_date: date | None = None,
) -> tuple[dict[str, Any] | None, date | None, dict[str, Any] | None]:
    """Unified post-quarter Item 2.02 8-K (with pre-announcement detection) and 10-Q/10-K matcher.

    Detects early preliminary Item 2.02 pre-announcements (filed <= 18 days post-period_end and
    >= 6 days prior to the full quarterly release, e.g., J.P. Morgan Healthcare Conference
    preliminary releases) so the full earnings release is paired while the pre-announcement date
    is preserved for target earliest-reveal leak prevention.
    """
    win_lo = period_end + timedelta(days=2)
    win_hi = period_end + timedelta(days=max_lag_days)
    if upper_bound_date is not None and upper_bound_date < win_hi:
        win_hi = upper_bound_date

    item202_candidates: list[dict[str, Any]] = []
    periodic_candidates: list[dict[str, Any]] = []

    for fl in filings:
        fdate = _as_date(fl.get("filingDate"))
        if fdate is None or not (win_lo <= fdate <= win_hi):
            continue
        form = str(fl.get("form") or "")
        items_raw = fl.get("items") or []
        items_list = items_raw if isinstance(items_raw, list) else [str(items_raw)]
        rdate = _as_date(fl.get("reportDate"))

        if form == "8-K" and any("2.02" in str(it) for it in items_list):
            item202_candidates.append(fl)
        elif form in {"10-Q", "10-K"} and rdate is not None and abs((rdate - period_end).days) <= 5:
            periodic_candidates.append(fl)

    item202_candidates.sort(key=lambda x: (str(x.get("acceptanceDateTime") or ""), str(x.get("filingDate") or "")))
    periodic_candidates.sort(key=lambda x: (str(x.get("acceptanceDateTime") or ""), str(x.get("filingDate") or "")))

    prelim_dt: date | None = None
    main_8k: dict[str, Any] | None = None
    if len(item202_candidates) == 1:
        main_8k = item202_candidates[0]
    elif len(item202_candidates) >= 2:
        c0, c1 = item202_candidates[0], item202_candidates[1]
        d0, d1 = _as_date(c0["filingDate"]), _as_date(c1["filingDate"])
        assert d0 is not None and d1 is not None
        if (d0 - period_end).days <= 18 and (d1 - d0).days >= 6:
            prelim_dt = d0
            main_8k = c1
        else:
            main_8k = c0

    main_periodic = periodic_candidates[0] if periodic_candidates else None
    return main_8k, prelim_dt, main_periodic


def build_firm_quarters_for_cik(
    cik10: str,
    main_sub: dict[str, Any],
    filings: list[dict[str, Any]],
    companyfacts: dict[str, Any],
    cfg: ProtocolConfig,
    start_year: int = 2016,
) -> tuple[list[FirmQuarterIndexRow], list[FilingIndexEntry], list[FilingIndexEntry]]:
    """Construct point-in-time firm-quarter panel rows and required 10-K / 8-K download manifests."""
    # Exclude foreign 20-F/6-K filers and non-calendar fiscal-year filers when configured
    if cfg.universe.exclude_foreign_private_issuers and has_foreign_private_issuer_filings(main_sub):
        return [], [], []
    if not cfg.universe.is_eligible_fiscal_year_end(main_sub.get("fiscalYearEnd")):
        return [], [], []
    sic_raw = main_sub.get("sic")
    sic_int = int(sic_raw) if (sic_raw and str(sic_raw).isdigit()) else None
    if not cfg.universe.is_eligible_sic(sic_int):
        return [], [], []
    assert sic_int is not None

    sector = cfg.universe.classify_core_sector(sic_int) or f"sic_{sic_int // 100:02d}"
    tickers = main_sub.get("tickers") or []
    ticker = str(tickers[0]) if tickers else f"CIK{int(cik10)}"
    entity_name = str(main_sub.get("name") or ticker)

    q_revs: list[QuarterlyRevenueRecord] = extract_quarterly_revenues(
        companyfacts,
        concepts_priority=cfg.xbrl.revenue_concepts_priority,
        q_duration=cfg.xbrl.q_standalone_duration_days,
        q_retail_16wk=cfg.xbrl.q_retail_16wk_duration_days,
        q3_ytd_duration=cfg.xbrl.q3_ytd_duration_days,
        fy_duration=cfg.xbrl.fy_duration_days,
    )
    if len(q_revs) < 5:
        return [], [], []

    # Pre-bucket filings by type
    item202_8ks: list[dict[str, Any]] = []
    ten_ks: list[dict[str, Any]] = []
    periodic_by_accn: dict[str, dict[str, Any]] = {}

    for fl in filings:
        form = fl["form"]
        if form in {"10-Q", "10-K", "10-Q/A", "10-K/A"}:
            periodic_by_accn[fl["accessionNumber"]] = fl
        if form == "10-K" and fl["primaryDocument"]:
            ten_ks.append(fl)
        elif form == "8-K" and any("2.02" in str(it) for it in fl["items"]):
            item202_8ks.append(fl)

    panel_rows: list[FirmQuarterIndexRow] = []
    needed_10ks: dict[str, FilingIndexEntry] = {}
    needed_8ks: dict[str, FilingIndexEntry] = {}

    for qrec in q_revs:
        if qrec.period_end.year < start_year:
            continue
        if not cfg.universe.is_calendar_quarter_end(
            qrec.period_end, tolerance_days=cfg.clock.strict_period_end_alignment_max_days
        ):
            continue
        split_name = cfg.splits.assign_split(qrec.period_end)
        nlp_split_name = cfg.splits.assign_nlp_split(qrec.period_end)
        if split_name == "out_of_window" and nlp_split_name == "outside_nlp_annotation":
            continue

        # Strictly point-in-time trailing 4-quarter revenue check as of qrec.period_end:
        # Only sum prior quarters whose 10-Q/10-K was ALREADY filed on or before qrec.period_end!
        prior_known_qs = [
            prev
            for prev in q_revs
            if prev.period_end < qrec.period_end and prev.first_filed_date <= qrec.period_end
        ]
        if len(prior_known_qs) < 4:
            continue
        ttm_rev = sum(r.revenue_usd for r in prior_known_qs[-4:])
        if ttm_rev < cfg.universe.min_trailing_4q_revenue_usd:
            continue

        # Match the most recent Form 10-K filed strictly on or before qrec.period_end (pre-season cutoff t_0)
        pit_10ks = [
            tk for tk in ten_ks if date.fromisoformat(tk["filingDate"]) <= qrec.period_end
        ]
        latest_10k = pit_10ks[-1] if pit_10ks else None
        if latest_10k is not None:
            acc10 = latest_10k["accessionNumber"]
            if acc10 not in needed_10ks:
                fdate10 = date.fromisoformat(latest_10k["filingDate"])
                needed_10ks[acc10] = FilingIndexEntry(
                    cik=cik10,
                    ticker=ticker,
                    entity_name=entity_name,
                    sic=sic_int,
                    sector=sector,
                    form="10-K",
                    accession_number=acc10,
                    filing_date=latest_10k["filingDate"],
                    acceptance_et=parse_edgar_acceptance_et(
                        latest_10k["acceptanceDateTime"], fdate10
                    ).isoformat(),
                    report_date=latest_10k["reportDate"] or None,
                    primary_document=latest_10k["primaryDocument"],
                    items="",
                )

        # Match post-quarter Item 2.02 8-K (and queue ALL post-quarter 2.02/7.01/8.01 8-Ks for content screening!)
        main_8k, prelim_dt, _ = match_post_period_8k_and_periodic(item202_8ks, qrec.period_end)
        cand_8ks = list_post_period_candidate_8ks(filings, qrec.period_end)
        for c8 in cand_8ks:
            c8_acc = c8["accessionNumber"]
            if c8_acc not in needed_8ks and any("2.02" in str(it) for it in c8["items"]):
                c8_fdt = date.fromisoformat(c8["filingDate"])
                needed_8ks[c8_acc] = FilingIndexEntry(
                    cik=cik10,
                    ticker=ticker,
                    entity_name=entity_name,
                    sic=sic_int,
                    sector=sector,
                    form=str(c8["form"]),
                    accession_number=c8_acc,
                    filing_date=c8["filingDate"],
                    acceptance_et=parse_edgar_acceptance_et(
                        c8["acceptanceDateTime"], c8_fdt
                    ).isoformat(),
                    report_date=c8["reportDate"] or None,
                    primary_document=c8["primaryDocument"],
                    items=",".join(str(x) for x in c8["items"]),
                    matched_period_end=qrec.period_end.isoformat(),
                )

        eight_k_acc_et_str: str | None = None
        if main_8k is not None:
            acc8 = main_8k["accessionNumber"]
            fdate8 = date.fromisoformat(main_8k["filingDate"])
            eight_k_acc_et_str = parse_edgar_acceptance_et(
                main_8k["acceptanceDateTime"], fdate8
            ).isoformat()
            if acc8 not in needed_8ks:
                needed_8ks[acc8] = FilingIndexEntry(
                    cik=cik10,
                    ticker=ticker,
                    entity_name=entity_name,
                    sic=sic_int,
                    sector=sector,
                    form="8-K",
                    accession_number=acc8,
                    filing_date=main_8k["filingDate"],
                    acceptance_et=eight_k_acc_et_str,
                    report_date=main_8k["reportDate"] or None,
                    primary_document=main_8k["primaryDocument"],
                    items=",".join(str(x) for x in main_8k["items"]),
                    matched_period_end=qrec.period_end.isoformat(),
                )

        # Also include prior-quarter (t-1) 8-K in manifest so M1 can extract prior management guidance!
        prev_q_end = prior_known_qs[-1].period_end
        p8, _, _ = match_post_period_8k_and_periodic(
            item202_8ks, prev_q_end, upper_bound_date=qrec.period_end
        )
        if p8 is not None:
            p_acc = p8["accessionNumber"]
            if p_acc not in needed_8ks:
                pf_dt = date.fromisoformat(p8["filingDate"])
                needed_8ks[p_acc] = FilingIndexEntry(
                    cik=cik10,
                    ticker=ticker,
                    entity_name=entity_name,
                    sic=sic_int,
                    sector=sector,
                    form="8-K",
                    accession_number=p_acc,
                    filing_date=p8["filingDate"],
                    acceptance_et=parse_edgar_acceptance_et(
                        p8["acceptanceDateTime"], pf_dt
                    ).isoformat(),
                    report_date=p8["reportDate"] or None,
                    primary_document=p8["primaryDocument"],
                    items=",".join(str(x) for x in p8["items"]),
                    matched_period_end=prev_q_end.isoformat(),
                )

        per_fl = periodic_by_accn.get(qrec.source_accn)
        ten_qk_acc_et = (
            parse_edgar_acceptance_et(
                per_fl["acceptanceDateTime"], qrec.first_filed_date
            ).isoformat()
            if per_fl is not None
            else None
        )

        panel_rows.append(
            FirmQuarterIndexRow(
                cik=cik10,
                ticker=ticker,
                entity_name=entity_name,
                sic=sic_int,
                sector=sector,
                period_start=qrec.period_start.isoformat(),
                period_end=qrec.period_end.isoformat(),
                duration_days=qrec.duration_days,
                fiscal_quarter_hint=qrec.fiscal_quarter_hint,
                split_name=split_name,
                trailing_4q_revenue_usd_pit=ttm_rev,
                xbrl_revenue_usd=qrec.revenue_usd,
                xbrl_prior_year_usd=qrec.prior_year_revenue_usd,
                xbrl_yoy_growth_pp=qrec.yoy_growth_pp,
                xbrl_first_filed_date=qrec.first_filed_date.isoformat(),
                xbrl_source_form=qrec.source_form,
                xbrl_source_accn=qrec.source_accn,
                xbrl_concept=qrec.concept,
                xbrl_derivation=qrec.derivation,
                eight_k_accession=main_8k["accessionNumber"] if main_8k else None,
                eight_k_filing_date=main_8k["filingDate"] if main_8k else None,
                eight_k_acceptance_et=eight_k_acc_et_str,
                eight_k_report_date=(main_8k["reportDate"] or None) if main_8k else None,
                eight_k_primary_doc=main_8k["primaryDocument"] if main_8k else None,
                prelim_8k_date=prelim_dt.isoformat() if prelim_dt else None,
                ten_qk_filing_date=qrec.first_filed_date.isoformat(),
                ten_qk_acceptance_et=ten_qk_acc_et,
                latest_10k_accession_pit=latest_10k["accessionNumber"] if latest_10k else None,
                latest_10k_filing_date_pit=latest_10k["filingDate"] if latest_10k else None,
                candidate_8k_accessions_json=json.dumps([c["accessionNumber"] for c in cand_8ks]),
                xbrl_orig_prior_year_usd=getattr(qrec, "orig_filed_prior_year_usd", None),
                xbrl_is_recast_denominator=bool(getattr(qrec, "is_recast_denominator", False)),
                xbrl_recast_wedge_pp=getattr(qrec, "recast_wedge_pp", None),
            )
        )

    return panel_rows, list(needed_10ks.values()), list(needed_8ks.values())


def run_bulk_panel_build(
    cfg: ProtocolConfig,
    scratch_dir: str | Path,
    drive_dir: str | Path,
    start_year: int | None = None,
    user_agent: str = DEFAULT_USER_AGENT,
) -> dict[str, Any]:
    """Stream SEC bulk zips on Colab local scratch and save consolidated Parquet manifests to Drive."""
    import pandas as pd

    eff_start_year = start_year if start_year is not None else cfg.storage.default_start_year
    scratch = Path(scratch_dir)
    drive = Path(drive_dir) / "panel"
    scratch.mkdir(parents=True, exist_ok=True)
    drive.mkdir(parents=True, exist_ok=True)

    out_q_path = drive / "universe_quarters.parquet"
    out_10k_path = drive / "manifest_10k.parquet"
    out_8k_path = drive / "manifest_8k.parquet"

    sub_zip_path = download_bulk_zip_if_needed(
        SEC_SUBMISSIONS_ZIP_URL, scratch / "submissions.zip", user_agent=user_agent
    )
    cf_zip_path = download_bulk_zip_if_needed(
        SEC_COMPANYFACTS_ZIP_URL, scratch / "companyfacts.zip", user_agent=user_agent
    )

    all_quarters: list[dict[str, Any]] = []
    all_10ks: dict[str, dict[str, Any]] = {}
    all_8ks: dict[str, dict[str, Any]] = {}

    with zipfile.ZipFile(sub_zip_path, "r") as z_sub, zipfile.ZipFile(cf_zip_path, "r") as z_cf:
        sub_names = set(z_sub.namelist())
        cf_names = set(z_cf.namelist())

        # Primary company JSONs have exact format "CIK##########.json" (length 18)
        primary_ciks = sorted(
            name[3:13]
            for name in sub_names
            if name.startswith("CIK") and name.endswith(".json") and len(name) == 18
        )
        print(f"[bulk] Scanning {len(primary_ciks):,} total SEC registrants in submissions.zip ...")

        eligible_firms = 0
        for cik10 in primary_ciks:
            cf_member = f"CIK{cik10}.json"
            if cf_member not in cf_names:
                continue

            main_sub = json.loads(z_sub.read(f"CIK{cik10}.json"))
            sic_raw = main_sub.get("sic")
            sic_int = int(sic_raw) if (sic_raw and str(sic_raw).isdigit()) else None
            if not cfg.universe.is_eligible_sic(sic_int):
                continue

            overflow_files = main_sub.get("filings", {}).get("files", [])
            overflow_jsons: list[dict[str, Any]] = []
            for of in overflow_files:
                of_name = of.get("name", "")
                if of_name in sub_names:
                    overflow_jsons.append(json.loads(z_sub.read(of_name)))

            merged_filings = merge_submission_filings(
                main_sub, overflow_jsons, min_filing_year=max(2013, eff_start_year - 2)
            )
            cf_json = json.loads(z_cf.read(cf_member))

            q_rows, m_10k, m_8k = build_firm_quarters_for_cik(
                cik10=cik10,
                main_sub=main_sub,
                filings=merged_filings,
                companyfacts=cf_json,
                cfg=cfg,
                start_year=eff_start_year,
            )
            if not q_rows:
                continue
            eligible_firms += 1
            for r in q_rows:
                all_quarters.append(asdict(r))
            for k10 in m_10k:
                all_10ks[k10.accession_number] = asdict(k10)
            for k8 in m_8k:
                all_8ks[k8.accession_number] = asdict(k8)

    corporate_family_duplicates_dropped = 0
    if cfg.universe.deduplicate_corporate_families and all_quarters:
        all_quarters, dropped_dups = deduplicate_corporate_family_rows(all_quarters)
        corporate_family_duplicates_dropped = len(dropped_dups)

    df_q = pd.DataFrame(all_quarters)
    df_10k = pd.DataFrame(list(all_10ks.values()))
    df_8k = pd.DataFrame(list(all_8ks.values()))

    df_q.to_parquet(out_q_path, compression="zstd", index=False)
    df_10k.to_parquet(out_10k_path, compression="zstd", index=False)
    df_8k.to_parquet(out_8k_path, compression="zstd", index=False)

    summary = {
        "start_year": eff_start_year,
        "universe_mode": cfg.universe.mode,
        "distinct_eligible_firms": int(df_q["cik"].nunique()) if not df_q.empty else 0,
        "firm_quarters_total": len(df_q),
        "corporate_family_duplicates_dropped": corporate_family_duplicates_dropped,
        "firm_quarters_with_item202_8k": int(df_q["eight_k_accession"].notna().sum()) if not df_q.empty else 0,
        "unique_10k_filings_to_fetch": len(df_10k),
        "unique_8k_filings_to_fetch": len(df_8k),
        "sectors_breakdown": df_q["sector"].value_counts().to_dict() if not df_q.empty else {},
        "splits_breakdown": df_q["split_name"].value_counts().to_dict() if not df_q.empty else {},
    }
    (drive / "bulk_panel_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[bulk] Saved panel manifests to Drive:", json.dumps(summary, indent=2))
    return summary
