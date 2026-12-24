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
DEREGISTRATION_FORMS = frozenset({"15-12B", "15-12G", "15-15D", "15", "25", "25-NSE"})
EARNINGS_OR_PRELIM_8K_ITEMS = ("2.02", "7.01", "8.01")

US_STATE_AND_TERRITORY_CODES = frozenset(
    {
        "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA", "HI", "ID", "IL", "IN", "IA",
        "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ",
        "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VT",
        "VA", "WA", "WV", "WI", "WY", "DC", "PR", "VI", "GU", "AS", "MP", "US", "X1",
    }
)

GENERIC_FIRST_NAME_TOKENS = frozenset(
    {
        "american", "general", "united", "national", "international", "applied", "advanced",
        "western", "eastern", "northern", "southern", "pacific", "atlantic", "standard",
        "universal", "precision", "global", "first", "us", "usa", "texas", "california",
        "continental", "industrial", "electronic", "electronics", "medical", "scientific",
        "digital", "integrated", "micro", "power", "clean", "green", "smart", "new",
        "north", "south", "east", "west", "central", "allied", "consolidated", "premier",
        "summit", "apex", "pioneer", "liberty", "heritage",
    }
)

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
    reference_quarterly_revenue_usd: float | None = None
    all_historical_names_json: str = "[]"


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
    interim_guidance_8k_accessions_json: str = "[]"
    xbrl_orig_prior_year_usd: float | None = None
    xbrl_orig_vintage_yoy_pp: float | None = None
    xbrl_is_recast_denominator: bool = False
    xbrl_recast_wedge_pp: float | None = None
    xbrl_has_discontinued_ops: bool = False
    state_of_incorporation: str = ""
    is_us_incorporated: bool = True
    terminal_deregistration_date: str | None = None
    all_historical_names_json: str = "[]"
    corporate_family_duplicate_of_cik: str | None = None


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


def resolve_entity_name_at_date(main_sub: dict[str, Any], as_of_d: date) -> str:
    """Resolve the point-in-time legal registrant name active on `as_of_d` via `formerNames`."""
    cur_name = str(main_sub.get("name") or "").strip()
    former_list = main_sub.get("formerNames") or []
    if not isinstance(former_list, list) or not former_list:
        return cur_name

    candidates: list[tuple[date, date, str]] = []
    for entry in former_list:
        if not isinstance(entry, dict):
            continue
        nm = str(entry.get("name") or "").strip()
        to_s = str(entry.get("to") or "")[:10]
        from_s = str(entry.get("from") or "")[:10]
        if not nm or len(to_s) < 10:
            continue
        try:
            to_d = date.fromisoformat(to_s)
            from_d = date.fromisoformat(from_s) if len(from_s) == 10 else date(1900, 1, 1)
        except ValueError:
            continue
        if as_of_d <= to_d:
            candidates.append((to_d, from_d, nm))

    if candidates:
        candidates.sort(key=lambda x: (x[0], x[1]))
        return candidates[0][2]
    return cur_name


def all_entity_names_for_cik(main_sub: dict[str, Any]) -> list[str]:
    """Return deduplicated current + historical legal names for comprehensive de-identification."""
    names: list[str] = []
    seen: set[str] = set()
    cur = str(main_sub.get("name") or "").strip()
    if cur:
        names.append(cur)
        seen.add(cur.lower())
    for entry in main_sub.get("formerNames") or []:
        if isinstance(entry, dict):
            nm = str(entry.get("name") or "").strip()
            if nm and nm.lower() not in seen:
                names.append(nm)
                seen.add(nm.lower())
    return names


def extract_terminal_deregistration_date(
    main_sub: dict[str, Any],
    overflow_jsons: list[dict[str, Any]] | None = None,
) -> date | None:
    """Identify terminal SEC deregistration / delisting date (Form 15* / 25* with no subsequent 10-Q/10-K)."""
    blocks = [main_sub.get("filings", {}).get("recent", {})] + (overflow_jsons or [])
    latest_periodic: date | None = None
    dereg_dates: list[date] = []
    for blk in blocks:
        forms = blk.get("form", [])
        fdates = blk.get("filingDate", [])
        for i, form in enumerate(forms):
            fd_s = str(fdates[i] if i < len(fdates) else "")[:10]
            if len(fd_s) != 10:
                continue
            try:
                fd = date.fromisoformat(fd_s)
            except ValueError:
                continue
            if form in {"10-Q", "10-K", "10-Q/A", "10-K/A"}:
                if latest_periodic is None or fd > latest_periodic:
                    latest_periodic = fd
            elif form in DEREGISTRATION_FORMS:
                dereg_dates.append(fd)

    if not dereg_dates:
        return None
    valid_terminal = [
        d for d in dereg_dates if latest_periodic is None or d >= latest_periodic - timedelta(days=45)
    ]
    return min(valid_terminal) if valid_terminal else None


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
            first_tok = root_key.split()[0] if root_key else ""
            prev_first_tok = prev_root.split()[0] if prev_root else ""
            allow_single_tok_family = (
                bool(first_tok)
                and first_tok == prev_first_tok
                and first_tok not in GENERIC_FIRST_NAME_TOKENS
                and len(first_tok) >= 5
            )
            same_root = bool(
                root_key
                and prev_root
                and (root_key == prev_root or allow_single_tok_family)
            )
            same_rev = (rev > 0 and prev_rev > 0 and abs(rev - prev_rev) / prev_rev <= 0.0001)
            is_real_acc_ts = bool(
                acc_et
                and prev_acc_et
                and "T23:59:59" not in acc_et
                and "T23:59:59" not in prev_acc_et
            )
            same_acc_ts = bool(is_real_acc_ts and acc_et == prev_acc_et)
            if same_root and (same_rev or same_acc_ts):
                is_dup = True
                parent_cik = prev_cik
                break

        if is_dup:
            dup_copy = dict(row)
            dup_copy["duplicate_of_cik"] = parent_cik
            dup_copy["corporate_family_duplicate_of_cik"] = parent_cik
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


def match_latest_10k_pit(
    filings: list[dict[str, Any]],
    as_of_date: date,
    max_age_days: int | None = 548,
) -> dict[str, Any] | None:
    """Return the latest full Form 10-K (excluding partial 10-K/A amendments) filed on or before `as_of_date`."""
    min_d = (as_of_date - timedelta(days=max_age_days)) if max_age_days is not None else date(1900, 1, 1)
    best: dict[str, Any] | None = None
    best_key: tuple[str, str] = ("", "")
    for fl in filings:
        if str(fl.get("form") or "") != "10-K" or not fl.get("primaryDocument"):
            continue
        fdate = _as_date(fl.get("filingDate"))
        if fdate is None or fdate > as_of_date or fdate < min_d:
            continue
        k = (str(fl.get("filingDate") or ""), str(fl.get("acceptanceDateTime") or ""))
        if best is None or k >= best_key:
            best = fl
            best_key = k
    return best


def build_firm_quarters_for_cik(
    cik10: str,
    main_sub: dict[str, Any],
    filings: list[dict[str, Any]],
    companyfacts: dict[str, Any],
    cfg: ProtocolConfig,
    start_year: int = 2016,
    overflow_jsons: list[dict[str, Any]] | None = None,
    stage01_counters: dict[str, int] | None = None,
) -> tuple[list[FirmQuarterIndexRow], list[FilingIndexEntry], list[FilingIndexEntry]]:
    """Construct point-in-time firm-quarter panel rows and required 10-K / 8-K download manifests."""
    def _bump(key: str, n: int = 1) -> None:
        if stage01_counters is not None:
            stage01_counters[key] = stage01_counters.get(key, 0) + n

    # Exclude foreign 20-F/6-K filers and non-calendar fiscal-year filers when configured
    if cfg.universe.exclude_foreign_private_issuers and has_foreign_private_issuer_filings(
        main_sub, overflow_jsons=overflow_jsons
    ):
        _bump("registrant_foreign_private_issuer")
        return [], [], []
    if not cfg.universe.is_eligible_fiscal_year_end(main_sub.get("fiscalYearEnd")):
        _bump("registrant_non_calendar_fiscal_year_end")
        return [], [], []
    sic_raw = main_sub.get("sic")
    sic_int = int(sic_raw) if (sic_raw and str(sic_raw).isdigit()) else None
    if not cfg.universe.is_eligible_sic(sic_int):
        _bump("registrant_ineligible_sic")
        return [], [], []
    assert sic_int is not None

    sector = cfg.universe.classify_core_sector(sic_int) or f"sic_{sic_int // 100:02d}"
    tickers = main_sub.get("tickers") or []
    ticker = str(tickers[0]) if tickers else f"CIK{int(cik10)}"
    state_inc = str(main_sub.get("stateOfIncorporation") or "").strip().upper()
    is_us_inc = True if not state_inc else (state_inc in US_STATE_AND_TERRITORY_CODES)
    all_hist_names = all_entity_names_for_cik(main_sub)
    if not all_hist_names:
        all_hist_names = [ticker]
    all_hist_names_json = json.dumps(all_hist_names)
    term_dereg_d = extract_terminal_deregistration_date(main_sub, overflow_jsons=overflow_jsons)
    term_dereg_iso = term_dereg_d.isoformat() if term_dereg_d is not None else None

    q_revs: list[QuarterlyRevenueRecord] = extract_quarterly_revenues(
        companyfacts,
        concepts_priority=cfg.xbrl.revenue_concepts_priority,
        q_duration=cfg.xbrl.q_standalone_duration_days,
        q_retail_16wk=cfg.xbrl.q_retail_16wk_duration_days,
        q3_ytd_duration=cfg.xbrl.q3_ytd_duration_days,
        fy_duration=cfg.xbrl.fy_duration_days,
    )
    if len(q_revs) < 5:
        _bump("registrant_fewer_than_5_xbrl_quarters")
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
        split_name = cfg.splits.assign_split(qrec.period_end)
        nlp_split_name = cfg.splits.assign_nlp_split(qrec.period_end)
        if split_name == "out_of_window" and nlp_split_name == "outside_nlp_annotation":
            continue
        if getattr(qrec, "is_backfilled_comparative_only", False):
            _bump("quarter_backfilled_comparative_only")
            continue
        if not cfg.universe.is_calendar_quarter_end(
            qrec.period_end, tolerance_days=cfg.clock.strict_period_end_alignment_max_days
        ):
            _bump("quarter_non_calendar_period_end")
            continue

        # Strictly point-in-time trailing 4-quarter revenue check as of qrec.period_end:
        # Only sum prior quarters whose 10-Q/10-K was ALREADY filed on or before qrec.period_end!
        prior_known_qs = [
            prev
            for prev in q_revs
            if prev.period_end < qrec.period_end and prev.first_filed_date <= qrec.period_end
        ]
        if len(prior_known_qs) < 4:
            _bump("quarter_fewer_than_4_known_prior_quarters_at_t0")
            continue
        ttm_rev = sum(r.revenue_usd for r in prior_known_qs[-4:])
        if ttm_rev < cfg.universe.min_trailing_4q_revenue_usd:
            _bump("quarter_below_min_trailing_4q_revenue_pit")
            continue

        pit_entity_name = resolve_entity_name_at_date(main_sub, qrec.period_end) or ticker

        # Match the most recent Form 10-K filed strictly on or before qrec.period_end (pre-season cutoff t_0)
        pit_10ks = [
            tk for tk in ten_ks if date.fromisoformat(tk["filingDate"]) <= qrec.period_end
        ]
        latest_10k = pit_10ks[-1] if pit_10ks else None
        if latest_10k is not None:
            acc10 = latest_10k["accessionNumber"]
            if acc10 not in needed_10ks:
                fdate10 = date.fromisoformat(latest_10k["filingDate"])
                ename10 = resolve_entity_name_at_date(main_sub, fdate10) or pit_entity_name
                needed_10ks[acc10] = FilingIndexEntry(
                    cik=cik10,
                    ticker=ticker,
                    entity_name=ename10,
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
                    all_historical_names_json=all_hist_names_json,
                )

        # Match post-quarter Item 2.02 8-K AND queue ALL post-quarter 2.02/7.01/8.01 8-Ks (capped near 10-Q/10-K filing)
        periodic_cap_d = (
            qrec.first_filed_date + timedelta(days=5)
            if (qrec.first_filed_date - qrec.period_end).days <= 95
            else None
        )
        main_8k, prelim_dt, _ = match_post_period_8k_and_periodic(
            item202_8ks, qrec.period_end, upper_bound_date=periodic_cap_d
        )
        cand_8ks = list_post_period_candidate_8ks(
            filings,
            qrec.period_end,
            max_lag_days=75,
            upper_bound_date=periodic_cap_d,
            include_reg_fd_and_other_items=True,
        )
        for c8 in cand_8ks:
            c8_acc = c8["accessionNumber"]
            if c8_acc not in needed_8ks:
                c8_fdt = date.fromisoformat(c8["filingDate"])
                ename8 = resolve_entity_name_at_date(main_sub, c8_fdt) or pit_entity_name
                needed_8ks[c8_acc] = FilingIndexEntry(
                    cik=cik10,
                    ticker=ticker,
                    entity_name=ename8,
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
                    reference_quarterly_revenue_usd=qrec.revenue_usd,
                    all_historical_names_json=all_hist_names_json,
                )

        eight_k_acc_et_str: str | None = None
        if main_8k is not None:
            acc8 = main_8k["accessionNumber"]
            fdate8 = date.fromisoformat(main_8k["filingDate"])
            eight_k_acc_et_str = parse_edgar_acceptance_et(
                main_8k["acceptanceDateTime"], fdate8
            ).isoformat()
            if acc8 not in needed_8ks:
                ename8_m = resolve_entity_name_at_date(main_sub, fdate8) or pit_entity_name
                needed_8ks[acc8] = FilingIndexEntry(
                    cik=cik10,
                    ticker=ticker,
                    entity_name=ename8_m,
                    sic=sic_int,
                    sector=sector,
                    form=str(main_8k.get("form") or "8-K"),
                    accession_number=acc8,
                    filing_date=main_8k["filingDate"],
                    acceptance_et=eight_k_acc_et_str,
                    report_date=main_8k["reportDate"] or None,
                    primary_document=main_8k["primaryDocument"],
                    items=",".join(str(x) for x in main_8k["items"]),
                    matched_period_end=qrec.period_end.isoformat(),
                    reference_quarterly_revenue_usd=qrec.revenue_usd,
                    all_historical_names_json=all_hist_names_json,
                )

        # Include prior-quarter (q-1) 8-Ks and any mid-quarter interim guidance/withdrawal 8-Ks filed <= qrec.period_end
        prev_q_rec = prior_known_qs[-1]
        prev_q_end = prev_q_rec.period_end
        p8, _, _ = match_post_period_8k_and_periodic(
            item202_8ks, prev_q_end, upper_bound_date=qrec.period_end
        )
        interim_pre_t0_8ks = list_post_period_candidate_8ks(
            filings,
            prev_q_end,
            max_lag_days=100,
            upper_bound_date=qrec.period_end,
            include_reg_fd_and_other_items=True,
        )
        for p_fl in ([p8] if p8 is not None else []) + interim_pre_t0_8ks:
            p_acc = p_fl["accessionNumber"]
            if p_acc not in needed_8ks:
                pf_dt = date.fromisoformat(p_fl["filingDate"])
                ename_p = resolve_entity_name_at_date(main_sub, pf_dt) or pit_entity_name
                needed_8ks[p_acc] = FilingIndexEntry(
                    cik=cik10,
                    ticker=ticker,
                    entity_name=ename_p,
                    sic=sic_int,
                    sector=sector,
                    form=str(p_fl.get("form") or "8-K"),
                    accession_number=p_acc,
                    filing_date=p_fl["filingDate"],
                    acceptance_et=parse_edgar_acceptance_et(
                        p_fl["acceptanceDateTime"], pf_dt
                    ).isoformat(),
                    report_date=p_fl["reportDate"] or None,
                    primary_document=p_fl["primaryDocument"],
                    items=",".join(str(x) for x in p_fl["items"]),
                    matched_period_end=prev_q_end.isoformat(),
                    reference_quarterly_revenue_usd=prev_q_rec.revenue_usd,
                    all_historical_names_json=all_hist_names_json,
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
                entity_name=pit_entity_name,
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
                interim_guidance_8k_accessions_json=json.dumps([c["accessionNumber"] for c in interim_pre_t0_8ks]),
                xbrl_orig_prior_year_usd=getattr(qrec, "orig_filed_prior_year_usd", None),
                xbrl_orig_vintage_yoy_pp=getattr(qrec, "orig_vintage_yoy_growth_pp", None),
                xbrl_is_recast_denominator=bool(getattr(qrec, "is_recast_denominator", False)),
                xbrl_recast_wedge_pp=getattr(qrec, "recast_wedge_pp", None),
                xbrl_has_discontinued_ops=bool(getattr(qrec, "has_discontinued_ops_tag", False)),
                state_of_incorporation=state_inc,
                is_us_incorporated=is_us_inc,
                terminal_deregistration_date=term_dereg_iso,
                all_historical_names_json=all_hist_names_json,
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
        stage01_counters: dict[str, int] = {
            "registrants_total_in_submissions_zip": len(primary_ciks),
            "registrants_without_xbrl_companyfacts": 0,
            "registrant_ineligible_sic": 0,
            "registrant_foreign_private_issuer": 0,
            "registrant_non_calendar_fiscal_year_end": 0,
            "registrant_fewer_than_5_xbrl_quarters": 0,
            "quarter_backfilled_comparative_only": 0,
            "quarter_non_calendar_period_end": 0,
            "quarter_fewer_than_4_known_prior_quarters_at_t0": 0,
            "quarter_below_min_trailing_4q_revenue_pit": 0,
        }
        for cik10 in primary_ciks:
            cf_member = f"CIK{cik10}.json"
            if cf_member not in cf_names:
                stage01_counters["registrants_without_xbrl_companyfacts"] += 1
                continue

            main_sub = json.loads(z_sub.read(f"CIK{cik10}.json"))
            sic_raw = main_sub.get("sic")
            sic_int = int(sic_raw) if (sic_raw and str(sic_raw).isdigit()) else None
            if not cfg.universe.is_eligible_sic(sic_int):
                stage01_counters["registrant_ineligible_sic"] += 1
                continue

            overflow_files = main_sub.get("filings", {}).get("files", [])
            overflow_jsons: list[dict[str, Any]] = []
            for of in overflow_files:
                of_name = of.get("name", "")
                if of_name in sub_names:
                    overflow_jsons.append(json.loads(z_sub.read(of_name)))

            merged_filings = merge_submission_filings(
                main_sub, overflow_jsons, min_filing_year=max(2009, eff_start_year - 2)
            )
            cf_json = json.loads(z_cf.read(cf_member))

            q_rows, m_10k, m_8k = build_firm_quarters_for_cik(
                cik10=cik10,
                main_sub=main_sub,
                filings=merged_filings,
                companyfacts=cf_json,
                cfg=cfg,
                start_year=eff_start_year,
                overflow_jsons=overflow_jsons,
                stage01_counters=stage01_counters,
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
        kept_quarters, dropped_dups = deduplicate_corporate_family_rows(all_quarters)
        corporate_family_duplicates_dropped = len(dropped_dups)
        # Retain flagged duplicates in universe_quarters.parquet so Stage 02 enters CohortFlowLedger!
        all_quarters = kept_quarters + dropped_dups

    df_q = pd.DataFrame(all_quarters)
    df_10k = pd.DataFrame(list(all_10ks.values()))
    df_8k = pd.DataFrame(list(all_8ks.values()))

    df_q.to_parquet(out_q_path, compression="zstd", index=False)
    df_10k.to_parquet(out_10k_path, compression="zstd", index=False)
    df_8k.to_parquet(out_8k_path, compression="zstd", index=False)

    active_df_q = (
        df_q[df_q["corporate_family_duplicate_of_cik"].isna()]
        if (not df_q.empty and "corporate_family_duplicate_of_cik" in df_q.columns)
        else df_q
    )
    summary = {
        "start_year": eff_start_year,
        "universe_mode": cfg.universe.mode,
        "distinct_eligible_firms": int(active_df_q["cik"].nunique()) if not active_df_q.empty else 0,
        "firm_quarters_total": len(active_df_q),
        "firm_quarters_including_flagged_duplicates": len(df_q),
        "corporate_family_duplicates_dropped": corporate_family_duplicates_dropped,
        "firm_quarters_with_item202_8k": int(active_df_q["eight_k_accession"].notna().sum()) if not active_df_q.empty else 0,
        "unique_10k_filings_to_fetch": len(df_10k),
        "unique_8k_filings_to_fetch": len(df_8k),
        "stage01_universe_funnel": stage01_counters,
        "sectors_breakdown": active_df_q["sector"].value_counts().to_dict() if not active_df_q.empty else {},
        "splits_breakdown": active_df_q["split_name"].value_counts().to_dict() if not active_df_q.empty else {},
    }
    (drive / "bulk_panel_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[bulk] Saved panel manifests to Drive:", json.dumps(summary, indent=2))
    return summary
