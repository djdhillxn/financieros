"""7-Channel Decomposed Economic Attribution & Credibility Schema (DEACS)."""

from __future__ import annotations

from dataclasses import dataclass

DEACS_CHANNELS: tuple[str, ...] = (
    "c1_shared_end_market_demand",
    "c2_industry_pricing_capacity",
    "c3_competitive_share_shift",
    "c4_supply_chain_input_shock",
    "c5_idiosyncratic_operational",
    "c6_inorganic_accounting_wedge",
    "c7_forward_run_rate_inflection",
)


@dataclass(frozen=True)
class ChannelAttribution:
    channel: str
    direction: int  # -1, 0, +1
    prominence: float  # [0.0, 1.0]
    evidence_quote: str | None = None

    @property
    def signed_score(self) -> float:
        return float(self.direction) * float(self.prominence)


@dataclass(frozen=True)
class ReleaseAttributionBundle:
    cik: str
    accession: str
    channels: dict[str, ChannelAttribution]
    organic_vs_gaap_wedge_pp: float | None = None

    def validate_span_faithfulness(self, source_text: str) -> ReleaseAttributionBundle:
        """Zero out any non-zero channel attribution whose evidence quote is absent in source_text."""
        norm_source = " ".join(source_text.lower().split())
        verified: dict[str, ChannelAttribution] = {}
        for cname, attr in self.channels.items():
            if attr.direction == 0 or attr.prominence == 0.0:
                verified[cname] = ChannelAttribution(cname, 0, 0.0, None)
                continue
            quote_norm = " ".join((attr.evidence_quote or "").lower().split())
            if len(quote_norm) >= 15 and quote_norm in norm_source:
                verified[cname] = attr
            else:
                # Enforce extractive faithfulness: reject unsupported claims
                verified[cname] = ChannelAttribution(cname, 0, 0.0, None)
        return ReleaseAttributionBundle(
            cik=self.cik,
            accession=self.accession,
            channels=verified,
            organic_vs_gaap_wedge_pp=self.organic_vs_gaap_wedge_pp,
        )
