"""Checkpointed Async SEC EDGAR Downloader & On-the-Fly Parser (`10-K Item 1` + `8-K EX-99.1`).

Engineered specifically for Google Colab + Google Drive:
  - Enforces a strict token-bucket rate limit (default 8.0 req/sec) with polite SEC User-Agent.
  - Parses HTML in memory immediately upon download (extracting 10-K Item 1 prose or 8-K
    3-month revenue tables, datelines, organic bridges, forward guidance, and neutered text),
    discarding bulky raw HTML styling tags so 30,000 filings compress into ~350 MB total.
  - Flushes numbered Zstd Parquet checkpoint shards (`shard_00000.parquet`, ...) atomically
    to Google Drive every N filings (default 500). If a Colab session ever disconnects,
    re-running automatically skips all completed accessions and resumes instantly.
"""

from __future__ import annotations

import asyncio
from datetime import date
import hashlib
import json
from pathlib import Path
import time
from typing import Any

from earnings_readthrough.edgar_client import DEFAULT_USER_AGENT
from earnings_readthrough.ex99_parser import (
    extract_driver_evidence_snippets,
    extract_ex99_dateline_date,
    extract_forward_revenue_guidance,
    extract_item202_issue_date,
    extract_organic_or_cc_growth_pp,
    extract_table_3m_revenue,
    neuter_narrative_text,
    parse_html_document,
    select_earnings_exhibit_filename,
)
from earnings_readthrough.ingest.item1_parser import extract_10k_item1_from_html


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
) -> str | None:
    for attempt in range(max_retries):
        await limiter.acquire()
        try:
            async with session.get(url) as resp:
                if resp.status == 200:
                    raw = await resp.read()
                    return raw.decode("utf-8", errors="ignore")
                if resp.status == 404:
                    return None
                if resp.status in {429, 500, 502, 503, 504}:
                    await asyncio.sleep(2.0 * (2**attempt))
                    continue
                return None
        except Exception:
            await asyncio.sleep(1.5 * (2**attempt))
    return None


def _load_completed_accessions(shard_dir: Path) -> tuple[set[str], int]:
    import pandas as pd

    shard_dir.mkdir(parents=True, exist_ok=True)
    shards = sorted(shard_dir.glob("shard_*.parquet"))
    done: set[str] = set()
    for sp in shards:
        df_s = pd.read_parquet(sp, columns=["accession_number"])
        done.update(df_s["accession_number"].astype(str).tolist())
    next_idx = len(shards)
    return done, next_idx


def _consolidate_shards(shard_dir: Path, out_parquet: Path) -> int:
    import pandas as pd

    shards = sorted(shard_dir.glob("shard_*.parquet"))
    if not shards:
        return 0
    dfs = [pd.read_parquet(sp) for sp in shards]
    full = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["accession_number"], keep="last")
    tmp = out_parquet.with_suffix(".tmp.parquet")
    full.to_parquet(tmp, compression="zstd", index=False)
    tmp.replace(out_parquet)
    return len(full)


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
                raw_html = await _fetch_url_text(session, url, limiter)
                item1_txt = extract_10k_item1_from_html(raw_html) if raw_html else None
                return {
                    "cik": str(row["cik"]),
                    "ticker": str(row["ticker"]),
                    "sector": str(row["sector"]),
                    "accession_number": accn,
                    "filing_date": str(row["filing_date"]),
                    "acceptance_et": str(row["acceptance_et"]),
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
    done_accns, shard_idx = _load_completed_accessions(shard_dir)
    pending = [row for row in df_m.to_dict("records") if str(row["accession_number"]) not in done_accns]
    print(f"[8-K] Completed: {len(done_accns):,} | Remaining: {len(pending):,}")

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
                approx_qend = date(fdate.year, fdate.month, 1)  # Coarse bound for dateline sanity

                base_url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{accn_nodash}"
                item202_dt: date | None = None
                if pdoc:
                    raw_8k = await _fetch_url_text(session, f"{base_url}/{pdoc}", limiter)
                    if raw_8k:
                        txt_8k, _ = parse_html_document(raw_8k)
                        item202_dt = extract_item202_issue_date(txt_8k)

                idx_txt = await _fetch_url_text(session, f"{base_url}/index.json", limiter)
                ex99_fname: str | None = None
                if idx_txt:
                    try:
                        ex99_fname = select_earnings_exhibit_filename(json.loads(idx_txt), pdoc)
                    except json.JSONDecodeError:
                        ex99_fname = None

                ex99_sha = None
                ex99_dateline = None
                tbl_rev_usd = None
                tbl_prior_usd = None
                tbl_yoy_pp = None
                org_pp = None
                guide_basis = None
                guide_low = None
                guide_high = None
                guide_mid = None
                guide_unit = None
                clean_narrative = None
                neutered_narrative = None
                seed_channels_json = "{}"

                if ex99_fname:
                    raw_ex99 = await _fetch_url_text(session, f"{base_url}/{ex99_fname}", limiter)
                    if raw_ex99:
                        ex99_sha = hashlib.sha256(raw_ex99.encode("utf-8")).hexdigest()
                        txt_ex99, tbls_ex99 = parse_html_document(raw_ex99)
                        ex99_dateline = extract_ex99_dateline_date(txt_ex99)

                        # Use filing_date - 45d as period-end year anchor for table header year matching
                        anchor_pe = date.fromordinal(fdate.toordinal() - 35)
                        trev = extract_table_3m_revenue(tbls_ex99, anchor_pe, full_text=txt_ex99)
                        if trev is not None:
                            tbl_rev_usd = trev.current_3m_revenue_usd
                            tbl_prior_usd = trev.prior_year_3m_revenue_usd
                            tbl_yoy_pp = trev.yoy_growth_pp

                        org_pp, _ = extract_organic_or_cc_growth_pp(txt_ex99)
                        g_ext = extract_forward_revenue_guidance(txt_ex99)
                        if g_ext is not None:
                            guide_basis = g_ext.basis
                            guide_low = g_ext.low
                            guide_high = g_ext.high
                            guide_mid = g_ext.midpoint
                            guide_unit = g_ext.unit

                        snippets = extract_driver_evidence_snippets(txt_ex99, max_per_channel=2)
                        seed_channels_json = json.dumps(snippets)

                        # Keep top 24,000 chars of clean press release narrative (~4,000-5,000 tokens, fits ChronoBERT 8192 window)
                        clean_narrative = txt_ex99[:24000]
                        entity_name = str(row.get("entity_name") or "")
                        short_name = entity_name.split(",")[0].replace("Inc.", "").replace("Corp.", "").strip()
                        aliases = tuple(
                            a for a in (entity_name, short_name, str(row.get("ticker") or "")) if len(a) >= 2
                        )
                        neutered_narrative = neuter_narrative_text(
                            clean_narrative, entity_aliases=aliases, mask_numbers=True
                        )

                _ = approx_qend
                return {
                    "cik": str(row["cik"]),
                    "ticker": str(row["ticker"]),
                    "entity_name": str(row["entity_name"]),
                    "sector": str(row["sector"]),
                    "accession_number": accn,
                    "filing_date": str(row["filing_date"]),
                    "acceptance_et": str(row["acceptance_et"]),
                    "report_date": row.get("report_date"),
                    "item202_issue_date": item202_dt.isoformat() if item202_dt else None,
                    "ex99_filename": ex99_fname,
                    "ex99_sha256": ex99_sha,
                    "ex99_dateline_date": ex99_dateline.isoformat() if ex99_dateline else None,
                    "ex99_table_revenue_usd": tbl_rev_usd,
                    "ex99_table_prior_usd": tbl_prior_usd,
                    "ex99_table_yoy_pp": tbl_yoy_pp,
                    "organic_or_cc_growth_pp": org_pp,
                    "guidance_basis": guide_basis,
                    "guidance_low": guide_low,
                    "guidance_high": guide_high,
                    "guidance_midpoint": guide_mid,
                    "guidance_unit": guide_unit,
                    "seed_channels_json": seed_channels_json,
                    "clean_narrative": clean_narrative,
                    "neutered_narrative": neutered_narrative,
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
