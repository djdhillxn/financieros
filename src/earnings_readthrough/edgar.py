"""Download from SEC EDGAR: single files, the two bulk archives, and thousands of filings with checkpoints.

Requests are rate limited, identify themselves as the SEC asks, and back off when the SEC says so. Filings are
parsed as they arrive and saved in Parquet shards. A rerun skips what is done or permanently missing and tries
temporary failures again.
"""

import asyncio
from datetime import date, timedelta
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil
import time
import urllib.request

from earnings_readthrough.filings import (
    extract_10k_cover_page_sic_from_text, extract_10k_item1_with_meta_from_text,
    parse_10k_html_prose_without_grids, parse_html_document, rank_candidate_earnings_exhibits,
)
from earnings_readthrough.masking import build_universe_gazetteer
from earnings_readthrough.revenue import parse_complete_8k_release


# ------------------------------------------------------------------------------------------------------------
# One request at a time
# ------------------------------------------------------------------------------------------------------------

DEFAULT_USER_AGENT = "UWMadisonQuantResearch dheeraj.research@wisc.edu"


class DiskBudgetExceededError(RuntimeError):
    """Raised before writing cache data if local cache directory exceeds max_cache_mb."""


class PoliteEdgarClient:

    def __init__(self, cache_dir, user_agent=DEFAULT_USER_AGENT, max_req_per_sec=7.0, max_cache_mb=45.0):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.user_agent = user_agent
        self.min_interval = 1.0 / max(max_req_per_sec, 0.5)
        self.max_cache_bytes = int(max_cache_mb * 1024 * 1024)
        self._last_req_ts = 0.0

    def current_cache_bytes(self):
        return sum(p.stat().st_size for p in self.cache_dir.rglob("*") if p.is_file())

    def _cache_path(self, url):
        digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:24]
        tail = url.rstrip("/").split("/")[-1][:40].replace("?", "_")
        return self.cache_dir / f"{tail}_{digest}.gz"

    def fetch_bytes(self, url, timeout=25.0):
        cpath = self._cache_path(url)
        if cpath.exists():
            with gzip.open(cpath, "rb") as f:
                return f.read()

        elapsed = time.monotonic() - self._last_req_ts
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)

        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": self.user_agent,
                "Accept-Encoding": "gzip, deflate",
                "Accept": "*/*",
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            encoding = (resp.headers.get("Content-Encoding") or "").lower()
        self._last_req_ts = time.monotonic()

        if encoding == "gzip" or raw[:2] == b"\x1f\x8b":
            data = gzip.decompress(raw)
        else:
            data = raw

        compressed = gzip.compress(data, compresslevel=6)
        used = self.current_cache_bytes()
        if used + len(compressed) > self.max_cache_bytes:
            raise DiskBudgetExceededError(
                f"Cache limit ({self.max_cache_bytes / 1e6:.1f} MB) reached at {used / 1e6:.1f} MB."
            )
        cpath.write_bytes(compressed)
        return data

    def fetch_json(self, url):
        return json.loads(self.fetch_bytes(url).decode("utf-8"))

    def fetch_text(self, url):
        return self.fetch_bytes(url).decode("utf-8", errors="ignore")

    def get_submissions(self, cik):
        cik10 = cik.lstrip("0").zfill(10)
        return self.fetch_json(f"https://data.sec.gov/submissions/CIK{cik10}.json")

    def get_companyfacts(self, cik):
        cik10 = cik.lstrip("0").zfill(10)
        return self.fetch_json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik10}.json")

    def get_filing_index_json(self, cik, accession_number):
        cik_int = str(int(cik))
        accn_nodash = accession_number.replace("-", "")
        return self.fetch_json(
            f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{accn_nodash}/index.json"
        )

    def get_filing_document(self, cik, accession_number, filename):
        cik_int = str(int(cik))
        accn_nodash = accession_number.replace("-", "")
        return self.fetch_text(
            f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{accn_nodash}/{filename}"
        )


# ------------------------------------------------------------------------------------------------------------
# Bulk archives
# ------------------------------------------------------------------------------------------------------------

SEC_SUBMISSIONS_ZIP_URL = "https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip"
SEC_COMPANYFACTS_ZIP_URL = "https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip"


def download_bulk_zip_if_needed(url, dest_path, user_agent=DEFAULT_USER_AGENT):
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


# ------------------------------------------------------------------------------------------------------------
# Many filings at once, with checkpoints
# ------------------------------------------------------------------------------------------------------------


class AsyncRateLimiter:
    """Strict global token-bucket limiter ensuring <= rate_per_sec requests across tasks."""

    def __init__(self, rate_per_sec=8.0):
        self.interval = 1.0 / max(rate_per_sec, 0.5)
        self._lock = asyncio.Lock()
        self._next_allowed = 0.0

    async def acquire(self):
        async with self._lock:
            now = time.monotonic()
            if now < self._next_allowed:
                await asyncio.sleep(self._next_allowed - now)
                now = time.monotonic()
            self._next_allowed = now + self.interval


async def _fetch_url_text(session, url, limiter, max_retries=4):
    """Fetch URL with polite rate limiting; returns `(body_text_or_none, fetch_status)`."""
    last_status = "http_transient_error"
    for attempt in range(max_retries):
        await limiter.acquire()
        try:
            async with session.get(url) as resp:
                if resp.status == 200:
                    raw = await resp.read()
                    return raw.decode("utf-8", errors="ignore"), "ok"
                if resp.status == 404:
                    return None, "http_404"
                if resp.status in {403, 429}:
                    # SEC fair-access rate-limit cool-down
                    await asyncio.sleep(5.0 * (2**attempt))
                    last_status = "http_transient_error"
                    continue
                if resp.status in {500, 502, 503, 504}:
                    await asyncio.sleep(2.0 * (2**attempt))
                    last_status = "http_transient_error"
                    continue
                return None, f"http_{resp.status}"
        except Exception:
            last_status = "http_transient_error"
            await asyncio.sleep(1.5 * (2**attempt))
    return None, last_status


def _load_completed_accessions(shard_dir):
    """Load non-transiently completed accession numbers so failed HTTP rows retry on resume."""
    import pandas as pd

    shard_dir.mkdir(parents=True, exist_ok=True)
    shards = sorted(shard_dir.glob("shard_*.parquet"))
    done = set()
    retried = set()

    for sp in shards:
        df_s = pd.read_parquet(sp)
        has_status = "fetch_status" in df_s.columns
        for row in df_s.itertuples(index=False):
            accn = str(getattr(row, "accession_number"))
            status = str(getattr(row, "fetch_status")) if has_status else "ok"
            if status == "http_transient_error":
                if accn not in done:
                    retried.add(accn)
            else:
                done.add(accn)
                retried.discard(accn)

    if retried:
        print(f"[checkpoint] Queuing {len(retried):,} prior transient-error accessions for clean retry.")
    next_idx = len(shards)
    return done, next_idx


def _consolidate_shards(shard_dir, out_parquet):
    import pandas as pd

    shards = sorted(shard_dir.glob("shard_*.parquet"))
    if not shards:
        return 0
    dfs = [pd.read_parquet(sp) for sp in shards]
    full = pd.concat(dfs, ignore_index=True)
    if "fetch_status" in full.columns:
        # Prefer successful fetches over earlier transient failures when deduplicating
        full["_ok_rank"] = (full["fetch_status"] != "http_transient_error").astype(int)
        full = full.sort_values("_ok_rank", kind="mergesort").drop(columns=["_ok_rank"])
    full = full.drop_duplicates(subset=["accession_number"], keep="last")
    tmp = out_parquet.with_suffix(".tmp.parquet")
    full.to_parquet(tmp, compression="zstd", index=False)
    tmp.replace(out_parquet)
    return len(full)


def _resolve_8k_period_end_anchor(row, fdate):
    """Resolve exact XBRL `matched_period_end` when present, with Q4-safe fallback."""
    m_pe = row.get("matched_period_end")
    if m_pe is not None and m_pe != "" and not (isinstance(m_pe, float) and math.isnan(m_pe)):
        return date.fromisoformat(str(m_pe)[:10])

    # Fallback for older manifests lacking `matched_period_end`: if filed in Jan/Feb/early-Mar,
    # subtract 50 days so Feb 1-19 Q4 earnings releases naturally anchor to prior calendar year!
    if fdate.month in {1, 2} or (fdate.month == 3 and fdate.day <= 15):
        return fdate - timedelta(days=50)
    return fdate - timedelta(days=35)


async def fetch_10k_item1_corpus_async(
    manifest_10k_parquet,
    drive_dir,
    rate_per_sec=8.0,
    checkpoint_every=400,
    concurrency=10,
    user_agent=DEFAULT_USER_AGENT,
):
    """Download 10-K filings, extract Item 1 Business text on the fly, and checkpoint to Drive."""
    import aiohttp
    import pandas as pd

    drive = Path(drive_dir)
    shard_dir = drive / "checkpoints" / "item1_10k_shards"
    out_path = drive / "panel" / "item1_10k_corpus.parquet"

    df_m = pd.read_parquet(manifest_10k_parquet)
    done_accns, shard_idx = _load_completed_accessions(shard_dir)
    pending = [row for row in df_m.to_dict("records") if str(row["accession_number"]) not in done_accns]
    print(f"[10-K] Completed: {len(done_accns):,} | Remaining: {len(pending):,}")

    if not pending and out_path.exists():
        return out_path

    limiter = AsyncRateLimiter(rate_per_sec=rate_per_sec)
    sem = asyncio.Semaphore(concurrency)
    headers = {"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"}
    timeout = aiohttp.ClientTimeout(total=45)

    async with aiohttp.ClientSession(headers=headers, timeout=timeout) as session:

        async def process_one(row):
            async with sem:
                cik_int = str(int(row["cik"]))
                accn = str(row["accession_number"])
                accn_nodash = accn.replace("-", "")
                pdoc = str(row["primary_document"])
                url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{accn_nodash}/{pdoc}"
                raw_html, status = await _fetch_url_text(session, url, limiter)
                item1_txt = None
                item1_method = "none"
                cover_sic = None
                if raw_html:
                    grid_free_10k = parse_10k_html_prose_without_grids(raw_html)
                    item1_txt, item1_method = extract_10k_item1_with_meta_from_text(grid_free_10k)
                    if item1_txt is None:
                        full_10k_txt, _ = parse_html_document(raw_html)
                        item1_txt, item1_method = extract_10k_item1_with_meta_from_text(full_10k_txt)
                        cover_sic = extract_10k_cover_page_sic_from_text(full_10k_txt)
                    else:
                        cover_sic = extract_10k_cover_page_sic_from_text(grid_free_10k)
                hdr_sic = int(row.get("sic") or 0)
                return {
                    "cik": str(row["cik"]),
                    "ticker": str(row["ticker"]),
                    "entity_name": str(row.get("entity_name") or ""),
                    "all_historical_names_json": str(row.get("all_historical_names_json") or "[]"),
                    "header_sic": hdr_sic,
                    "cover_page_sic": cover_sic,
                    "sic_2digit_drift": bool(
                        cover_sic is not None and hdr_sic > 0 and (cover_sic // 100) != (hdr_sic // 100)
                    ),
                    "sector": str(row["sector"]),
                    "accession_number": accn,
                    "filing_date": str(row["filing_date"]),
                    "acceptance_et": str(row["acceptance_et"]),
                    "fetch_status": status,
                    "item1_extraction_method": item1_method,
                    "item1_text": item1_txt,
                    "item1_char_len": len(item1_txt) if item1_txt else 0,
                }

        for start in range(0, len(pending), checkpoint_every):
            chunk = pending[start : start + checkpoint_every]
            results = await asyncio.gather(*(process_one(r) for r in chunk))
            shard_file = shard_dir / f"shard_{shard_idx:05d}.parquet"
            pd.DataFrame(results).to_parquet(shard_file, compression="zstd", index=False)
            shard_idx += 1
            print(f"[10-K] Checkpointed shard {shard_idx} ({start + len(chunk):,}/{len(pending):,})")

    total = _consolidate_shards(shard_dir, out_path)
    print(f"[10-K] Consolidated {total:,} 10-K Item 1 records -> {out_path}")
    return out_path


async def fetch_8k_releases_async(
    manifest_8k_parquet,
    drive_dir,
    rate_per_sec=8.0,
    checkpoint_every=500,
    concurrency=10,
    user_agent=DEFAULT_USER_AGENT,
):
    """Download Form 8-K + EX-99.1 releases, extract tables/guidance/narratives, and checkpoint to Drive."""
    import aiohttp
    import pandas as pd

    drive = Path(drive_dir)
    shard_dir = drive / "checkpoints" / "releases_8k_shards"
    out_path = drive / "panel" / "releases_8k_parsed.parquet"

    df_m = pd.read_parquet(manifest_8k_parquet)
    all_records = df_m.to_dict("records")

    def _iter_gazetteer_pairs(records):
        pairs = []
        for r in records:
            tkr = str(r.get("ticker") or "")
            ename = str(r.get("entity_name") or "")
            if ename or tkr:
                pairs.append((ename, tkr))
            raw_hist = r.get("all_historical_names_json")
            if raw_hist and isinstance(raw_hist, str):
                try:
                    for h_nm in json.loads(raw_hist):
                        if h_nm and str(h_nm) != ename:
                            pairs.append((str(h_nm), ""))
                except json.JSONDecodeError:
                    pass
        return pairs

    peer_gazetteer = build_universe_gazetteer(_iter_gazetteer_pairs(all_records))

    done_accns, shard_idx = _load_completed_accessions(shard_dir)
    pending = [row for row in all_records if str(row["accession_number"]) not in done_accns]
    print(
        f"[8-K] Completed: {len(done_accns):,} | Remaining: {len(pending):,} | "
        f"Gazetteer peer aliases: {peer_gazetteer.alias_count:,}"
    )

    if not pending and out_path.exists():
        return out_path

    limiter = AsyncRateLimiter(rate_per_sec=rate_per_sec)
    sem = asyncio.Semaphore(concurrency)
    headers = {"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"}
    timeout = aiohttp.ClientTimeout(total=40)

    async with aiohttp.ClientSession(headers=headers, timeout=timeout) as session:

        async def process_one(row):
            async with sem:
                cik_int = str(int(row["cik"]))
                accn = str(row["accession_number"])
                accn_nodash = accn.replace("-", "")
                pdoc = str(row["primary_document"] or "")
                fdate = date.fromisoformat(str(row["filing_date"]))
                anchor_pe = _resolve_8k_period_end_anchor(row, fdate)
                raw_ref_rev = row.get("reference_quarterly_revenue_usd")
                ref_q_rev = (
                    float(raw_ref_rev)
                    if raw_ref_rev is not None and not (isinstance(raw_ref_rev, float) and math.isnan(raw_ref_rev))
                    else None
                )
                hist_aliases = ()
                raw_hist = row.get("all_historical_names_json")
                if raw_hist and isinstance(raw_hist, str):
                    try:
                        hist_aliases = tuple(str(x) for x in json.loads(raw_hist) if x)
                    except json.JSONDecodeError:
                        hist_aliases = ()

                base_url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{accn_nodash}"
                raw_8k = None
                if pdoc:
                    raw_8k, _ = await _fetch_url_text(session, f"{base_url}/{pdoc}", limiter)

                idx_txt, idx_status = await _fetch_url_text(session, f"{base_url}/index.json", limiter)
                ranked_exhibits = []
                if idx_status == "http_transient_error":
                    fetch_status = "http_transient_error"
                elif idx_txt is None:
                    fetch_status = idx_status
                else:
                    try:
                        ranked_exhibits = rank_candidate_earnings_exhibits(json.loads(idx_txt), pdoc)
                        fetch_status = "ok" if (ranked_exhibits or raw_8k) else "no_ex99_in_index"
                    except json.JSONDecodeError:
                        fetch_status = "bad_index_json"

                ex99_fname = None
                parsed = None
                fallback_parsed = None

                # Screen top candidate EX-99 exhibits in order so a call notice / cover sheet in EX-99.1
                # automatically falls through to EX-99.2 if EX-99.2 holds the actual 3-month GAAP tables!
                for cand_fname in ranked_exhibits[:3]:
                    raw_cand, ex_status = await _fetch_url_text(session, f"{base_url}/{cand_fname}", limiter)
                    if ex_status == "http_transient_error":
                        fetch_status = "http_transient_error"
                        break
                    if raw_cand is None:
                        continue
                    cand_parsed = parse_complete_8k_release(
                        raw_cand,
                        period_end=anchor_pe,
                        raw_8k_html=raw_8k,
                        entity_name=str(row.get("entity_name") or ""),
                        ticker=str(row.get("ticker") or ""),
                        entity_aliases=hist_aliases,
                        peer_gazetteer=peer_gazetteer,
                        reference_quarterly_revenue_usd=ref_q_rev,
                    )
                    if cand_parsed.release_kind == "full_results_release":
                        ex99_fname = cand_fname
                        parsed = cand_parsed
                        break
                    if fallback_parsed is None:
                        fallback_parsed = (cand_fname, cand_parsed)

                if parsed is None:
                    if fallback_parsed is not None:
                        ex99_fname, parsed = fallback_parsed
                    else:
                        # Last-resort check: some filers embed the release directly inside primary_document 8-K
                        parsed = parse_complete_8k_release(
                            raw_8k,
                            period_end=anchor_pe,
                            raw_8k_html=raw_8k,
                            entity_name=str(row.get("entity_name") or ""),
                            ticker=str(row.get("ticker") or ""),
                            entity_aliases=hist_aliases,
                            peer_gazetteer=peer_gazetteer,
                            reference_quarterly_revenue_usd=ref_q_rev,
                        )
                        if parsed.release_kind == "full_results_release":
                            ex99_fname = pdoc or None
                            fetch_status = "ok"

                trev = parsed.table_revenue
                g_ext = parsed.guidance

                return {
                    "cik": str(row["cik"]),
                    "ticker": str(row["ticker"]),
                    "entity_name": str(row["entity_name"]),
                    "sector": str(row["sector"]),
                    "form": str(row.get("form") or "8-K"),
                    "items": str(row.get("items") or ""),
                    "accession_number": accn,
                    "matched_period_end": anchor_pe.isoformat(),
                    "reported_period_end_hint": (
                        parsed.reported_period_end_hint.isoformat() if parsed.reported_period_end_hint else None
                    ),
                    "filing_date": str(row["filing_date"]),
                    "acceptance_et": str(row["acceptance_et"]),
                    "report_date": row.get("report_date"),
                    "fetch_status": fetch_status,
                    "release_kind": parsed.release_kind,
                    "commentary_basis_differs_from_gaap": parsed.commentary_basis_differs_from_gaap,
                    "item202_issue_date": parsed.item202_issue_date.isoformat() if parsed.item202_issue_date else None,
                    "ex99_filename": ex99_fname,
                    "ex99_sha256": parsed.ex99_sha256,
                    "ex99_dateline_date": parsed.ex99_dateline_date.isoformat() if parsed.ex99_dateline_date else None,
                    "ex99_table_revenue_usd": trev.current_3m_revenue_usd if trev else None,
                    "ex99_table_prior_usd": trev.prior_year_3m_revenue_usd if trev else None,
                    "ex99_table_yoy_pp": trev.yoy_growth_pp if trev else None,
                    "ex99_has_explicit_3m_header": trev.has_explicit_3m_header if trev else False,
                    "ex99_quarantine_reason": trev.quarantine_reason if trev else None,
                    "organic_or_cc_growth_pp": parsed.organic_or_cc_growth_pp,
                    "guidance_withdrawn": parsed.guidance_withdrawn,
                    "guidance_basis": g_ext.basis if g_ext else None,
                    "guidance_low": g_ext.low if g_ext else None,
                    "guidance_high": g_ext.high if g_ext else None,
                    "guidance_midpoint": g_ext.midpoint if g_ext else None,
                    "guidance_unit": g_ext.unit if g_ext else None,
                    "seed_channels_json": json.dumps(parsed.driver_snippets),
                    "clean_narrative": parsed.prose_narrative,
                    "neutered_narrative": parsed.neutered_narrative,
                }

        for start in range(0, len(pending), checkpoint_every):
            chunk = pending[start : start + checkpoint_every]
            results = await asyncio.gather(*(process_one(r) for r in chunk))
            shard_file = shard_dir / f"shard_{shard_idx:05d}.parquet"
            pd.DataFrame(results).to_parquet(shard_file, compression="zstd", index=False)
            shard_idx += 1
            print(f"[8-K] Checkpointed shard {shard_idx} ({start + len(chunk):,}/{len(pending):,})")

    total = _consolidate_shards(shard_dir, out_path)
    print(f"[8-K] Consolidated {total:,} parsed 8-K releases -> {out_path}")
    return out_path
