"""Polite, gzip-cached SEC EDGAR REST client with strict local disk-budget guard."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import time
from typing import Any
import urllib.request

DEFAULT_USER_AGENT = "UWMadisonQuantResearch dheeraj.research@wisc.edu"


class DiskBudgetExceededError(RuntimeError):
    """Raised before writing cache data if local cache directory exceeds max_cache_mb."""


class PoliteEdgarClient:
    def __init__(
        self,
        cache_dir: str | Path,
        user_agent: str = DEFAULT_USER_AGENT,
        max_req_per_sec: float = 7.0,
        max_cache_mb: float = 45.0,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.user_agent = user_agent
        self.min_interval = 1.0 / max(max_req_per_sec, 0.5)
        self.max_cache_bytes = int(max_cache_mb * 1024 * 1024)
        self._last_req_ts = 0.0

    def current_cache_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.cache_dir.rglob("*") if p.is_file())

    def _cache_path(self, url: str) -> Path:
        digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:24]
        tail = url.rstrip("/").split("/")[-1][:40].replace("?", "_")
        return self.cache_dir / f"{tail}_{digest}.gz"

    def fetch_bytes(self, url: str, timeout: float = 25.0) -> bytes:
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

    def fetch_json(self, url: str) -> dict[str, Any]:
        return json.loads(self.fetch_bytes(url).decode("utf-8"))

    def fetch_text(self, url: str) -> str:
        return self.fetch_bytes(url).decode("utf-8", errors="ignore")

    def get_submissions(self, cik: str) -> dict[str, Any]:
        cik10 = cik.lstrip("0").zfill(10)
        return self.fetch_json(f"https://data.sec.gov/submissions/CIK{cik10}.json")

    def get_companyfacts(self, cik: str) -> dict[str, Any]:
        cik10 = cik.lstrip("0").zfill(10)
        return self.fetch_json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik10}.json")

    def get_filing_index_json(self, cik: str, accession_number: str) -> dict[str, Any]:
        cik_int = str(int(cik))
        accn_nodash = accession_number.replace("-", "")
        return self.fetch_json(
            f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{accn_nodash}/index.json"
        )

    def get_filing_document(self, cik: str, accession_number: str, filename: str) -> str:
        cik_int = str(int(cik))
        accn_nodash = accession_number.replace("-", "")
        return self.fetch_text(
            f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{accn_nodash}/{filename}"
        )
