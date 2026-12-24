"""Checkpointed Async SEC EDGAR Downloader & On-the-Fly Parser (`10-K Item 1` + `8-K EX-99.1`).

Engineered specifically for Google Colab + Google Drive:
  - Enforces a strict token-bucket rate limit (default 8.0 req/sec) with polite SEC User-Agent
    and exponential cool-down backoff on HTTP 403/429/5xx responses.
  - Parses HTML in memory immediately upon download via `parse_complete_8k_release` (extracting
    10-K Item 1 prose or 8-K 3-month revenue tables, datelines, organic/CC bridges, forward
    next-quarter guidance, table-stripped prose narratives, and universe-neutered text),
    discarding bulky raw HTML styling tags so 30,000 filings compress into ~320 MB total.
  - Tracks `fetch_status` in Zstd Parquet checkpoint shards (`shard_00000.parquet`, ...):
    permanent states (`"ok"`, `"no_ex99_in_index"`, `"http_404"`) are skipped on resume, whereas
    `"http_transient_error"` rows are automatically retried so network blips never poison shards.
"""

from __future__ import annotations

import asyncio
from datetime import date, timedelta
import json
import math
from pathlib import Path
import time
from typing import Any

from earnings_readthrough.edgar_client import DEFAULT_USER_AGENT
from earnings_readthrough.entity_neuterer import build_universe_gazetteer
from earnings_readthrough.ex99_parser import (
    ParsedReleaseBundle,
    parse_complete_8k_release,
    parse_html_document,
    rank_candidate_earnings_exhibits,
)
from earnings_readthrough.ingest.item1_parser import (
    extract_10k_cover_page_sic_from_text,
    extract_10k_item1_with_meta_from_text,
    parse_10k_html_prose_without_grids,
)


class AsyncRateLimiter:
    """Strict global token-bucket limiter ensuring <= rate_per_sec requests across tasks."""

    def __init__(self, rate_per_sec: float = 8.0) -> None:
        self.interval = 1.0 / max(rate_per_sec, 0.5)
        self._lock = asyncio.Lock()
        self._next_allowed = 0.0

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            if now < self._next_allowed:
                await asyncio.sleep(self._next_allowed - now)
                now = time.monotonic()
            self._next_allowed = now + self.interval


async def _fetch_url_text(
    session: Any,
    url: str,
    limiter: AsyncRateLimiter,
    max_retries: int = 4,
) -> tuple[str | None, str]:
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


def _load_completed_accessions(shard_dir: Path) -> tuple[set[str], int]:
    """Load non-transiently completed accession numbers so failed HTTP rows retry on resume."""
    import pandas as pd

    shard_dir.mkdir(parents=True, exist_ok=True)
    shards = sorted(shard_dir.glob("shard_*.parquet"))
    done: set[str] = set()
    retried: set[str] = set()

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


def _consolidate_shards(shard_dir: Path, out_parquet: Path) -> int:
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


def _resolve_8k_period_end_anchor(row: dict[str, Any], fdate: date) -> date:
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
    manifest_10k_parquet: str | Path,
    drive_dir: str | Path,
    rate_per_sec: float = 8.0,
    checkpoint_every: int = 400,
    concurrency: int = 10,
    user_agent: str = DEFAULT_USER_AGENT,
) -> Path:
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

        async def process_one(row: dict[str, Any]) -> dict[str, Any]:
            async with sem:
                cik_int = str(int(row["cik"]))
                accn = str(row["accession_number"])
                accn_nodash = accn.replace("-", "")
                pdoc = str(row["primary_document"])
                url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{accn_nodash}/{pdoc}"
                raw_html, status = await _fetch_url_text(session, url, limiter)
                item1_txt: str | None = None
                item1_method = "none"
                cover_sic: int | None = None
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
    manifest_8k_parquet: str | Path,
    drive_dir: str | Path,
    rate_per_sec: float = 8.0,
    checkpoint_every: int = 500,
    concurrency: int = 10,
    user_agent: str = DEFAULT_USER_AGENT,
) -> Path:
    """Download Form 8-K + EX-99.1 releases, extract tables/guidance/narratives, and checkpoint to Drive."""
    import aiohttp
    import pandas as pd

    drive = Path(drive_dir)
    shard_dir = drive / "checkpoints" / "releases_8k_shards"
    out_path = drive / "panel" / "releases_8k_parsed.parquet"

    df_m = pd.read_parquet(manifest_8k_parquet)
    all_records = df_m.to_dict("records")

    def _iter_gazetteer_pairs(records: list[dict[str, Any]]) -> list[tuple[str, str]]:
        pairs: list[tuple[str, str]] = []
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

        async def process_one(row: dict[str, Any]) -> dict[str, Any]:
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
                hist_aliases: tuple[str, ...] = ()
                raw_hist = row.get("all_historical_names_json")
                if raw_hist and isinstance(raw_hist, str):
                    try:
                        hist_aliases = tuple(str(x) for x in json.loads(raw_hist) if x)
                    except json.JSONDecodeError:
                        hist_aliases = ()

                base_url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{accn_nodash}"
                raw_8k: str | None = None
                if pdoc:
                    raw_8k, _ = await _fetch_url_text(session, f"{base_url}/{pdoc}", limiter)

                idx_txt, idx_status = await _fetch_url_text(session, f"{base_url}/index.json", limiter)
                ranked_exhibits: list[str] = []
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

                ex99_fname: str | None = None
                parsed: ParsedReleaseBundle | None = None
                fallback_parsed: tuple[str | None, ParsedReleaseBundle] | None = None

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
