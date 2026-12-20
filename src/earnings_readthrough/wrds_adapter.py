"""Optional WRDS integration interfaces (Compustat GVKEY-CIK, I/B/E/S, CRSP).

The primary pipeline operates end-to-end on the 100% free public SEC + KL3M + ChronoBERT
stack. When UW-Madison WRDS credentials are available, implement concrete loaders against
these protocols to cross-validate OpenTNIC-PIT against official Hoberg-Phillips TNIC-3,
benchmark M1 surprises against I/B/E/S sell-side consensus, and run CRSP delisting-adjusted
market-assimilation tests (Module E).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Protocol


@dataclass(frozen=True)
class WRDSConnectionConfig:
    username: str
    host: str = "wrds-pgdata.wharton.upenn.edu"
    port: int = 9737
    dbname: str = "wrds"


class HistoricalCIKLinkProvider(Protocol):
    """Point-in-time mapping between SEC CIK and Compustat GVKEY / CRSP PERMNO."""

    def resolve_gvkey(self, cik: str, as_of: date) -> str | None: ...
    def resolve_permno(self, cik: str, as_of: date) -> int | None: ...


class ConsensusRevenueProvider(Protocol):
    """Point-in-time I/B/E/S consensus quarterly revenue forecast frozen prior to tau."""

    def get_consensus_revenue_usd(self, cik: str, period_end: date, as_of: date) -> float | None: ...
