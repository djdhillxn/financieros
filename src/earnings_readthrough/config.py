"""Typed loader for pre-registered experimental protocol configurations."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
import tomllib


@dataclass(frozen=True)
class StorageConfig:
    local_cache_dir: str
    max_local_cache_mb: float
    sec_rate_limit_req_per_sec: float


@dataclass(frozen=True)
class UniverseConfig:
    mode: str
    currency: str
    min_trailing_4q_revenue_usd: float
    exclude_sic_ranges: tuple[tuple[int, int], ...]
    retain_delisted_and_acquired: bool
    core_sectors: dict[str, tuple[int, ...]]

    def classify_core_sector(self, sic: int | None) -> str | None:
        if sic is None:
            return None
        for lo, hi in self.exclude_sic_ranges:
            if lo <= sic <= hi:
                return None
        for sector_name, sics in self.core_sectors.items():
            if sic in sics:
                return sector_name
        return None

    def is_eligible_sic(self, sic: int | None) -> bool:
        if sic is None:
            return False
        for lo, hi in self.exclude_sic_ranges:
            if lo <= sic <= hi:
                return False
        if self.mode == "core_5_sectors":
            return self.classify_core_sector(sic) is not None
        return True


@dataclass(frozen=True)
class ClockConfig:
    peer_availability_rule: str
    target_unannounced_rule: str
    target_safety_buffer_days: int
    strict_period_end_alignment_max_days: int
    staggered_bellwether_period_diff_days: tuple[int, int]
    min_peer_lead_days: int
    max_peer_lead_days: int


@dataclass(frozen=True)
class XBRLConfig:
    revenue_concepts_priority: tuple[str, ...]
    q_standalone_duration_days: tuple[int, int]
    q_retail_16wk_duration_days: tuple[int, int]
    q3_ytd_duration_days: tuple[int, int]
    fy_duration_days: tuple[int, int]
    use_sec_frame_tag: bool
    selection_rule: str


@dataclass(frozen=True)
class SplitsConfig:
    train: tuple[date, date]
    validation: tuple[date, date]
    historical_test: tuple[date, date]
    prospective_post_cutoff_holdout: tuple[date, date]

    def assign_split(self, period_end: date) -> str:
        for name, (lo, hi) in (
            ("train", self.train),
            ("validation", self.validation),
            ("historical_test", self.historical_test),
            ("prospective_post_cutoff_holdout", self.prospective_post_cutoff_holdout),
        ):
            if lo <= period_end <= hi:
                return name
        return "out_of_window"


@dataclass(frozen=True)
class ProtocolConfig:
    protocol_id: str
    frozen_date: date
    primary_outcome: str
    primary_comparison: str
    min_economically_meaningful_mae_reduction_pp: float
    storage: StorageConfig
    universe: UniverseConfig
    clock: ClockConfig
    xbrl: XBRLConfig
    splits: SplitsConfig
    deacs_channels: tuple[str, ...]


def _parse_date_pair(raw: list[str]) -> tuple[date, date]:
    return (date.fromisoformat(raw[0]), date.fromisoformat(raw[1]))


def load_protocol(path: str | Path) -> ProtocolConfig:
    p = Path(path)
    with p.open("rb") as f:
        raw = tomllib.load(f)

    if raw["xbrl"].get("use_sec_frame_tag", False):
        raise ValueError("use_sec_frame_tag must be False to prevent restatement leakage.")

    storage = StorageConfig(
        local_cache_dir=raw["storage"]["local_cache_dir"],
        max_local_cache_mb=float(raw["storage"]["max_local_cache_mb"]),
        sec_rate_limit_req_per_sec=float(raw["storage"]["sec_rate_limit_req_per_sec"]),
    )
    universe = UniverseConfig(
        mode=raw["universe"]["mode"],
        currency=raw["universe"]["currency"],
        min_trailing_4q_revenue_usd=float(raw["universe"]["min_trailing_4q_revenue_usd"]),
        exclude_sic_ranges=tuple((int(a), int(b)) for a, b in raw["universe"]["exclude_sic_ranges"]),
        retain_delisted_and_acquired=bool(raw["universe"]["retain_delisted_and_acquired"]),
        core_sectors={
            k: tuple(int(v) for v in vals)
            for k, vals in raw["universe"].get("core_sectors", {}).items()
        },
    )
    clock = ClockConfig(
        peer_availability_rule=raw["clock"]["peer_availability_rule"],
        target_unannounced_rule=raw["clock"]["target_unannounced_rule"],
        target_safety_buffer_days=int(raw["clock"]["target_safety_buffer_days"]),
        strict_period_end_alignment_max_days=int(raw["clock"]["strict_period_end_alignment_max_days"]),
        staggered_bellwether_period_diff_days=(
            int(raw["clock"]["staggered_bellwether_period_diff_days"][0]),
            int(raw["clock"]["staggered_bellwether_period_diff_days"][1]),
        ),
        min_peer_lead_days=int(raw["clock"]["min_peer_lead_days"]),
        max_peer_lead_days=int(raw["clock"]["max_peer_lead_days"]),
    )
    xbrl = XBRLConfig(
        revenue_concepts_priority=tuple(raw["xbrl"]["revenue_concepts_priority"]),
        q_standalone_duration_days=(
            int(raw["xbrl"]["q_standalone_duration_days"][0]),
            int(raw["xbrl"]["q_standalone_duration_days"][1]),
        ),
        q_retail_16wk_duration_days=(
            int(raw["xbrl"]["q_retail_16wk_duration_days"][0]),
            int(raw["xbrl"]["q_retail_16wk_duration_days"][1]),
        ),
        q3_ytd_duration_days=(
            int(raw["xbrl"]["q3_ytd_duration_days"][0]),
            int(raw["xbrl"]["q3_ytd_duration_days"][1]),
        ),
        fy_duration_days=(
            int(raw["xbrl"]["fy_duration_days"][0]),
            int(raw["xbrl"]["fy_duration_days"][1]),
        ),
        use_sec_frame_tag=bool(raw["xbrl"]["use_sec_frame_tag"]),
        selection_rule=raw["xbrl"]["selection_rule"],
    )
    splits = SplitsConfig(
        train=_parse_date_pair(raw["splits"]["train"]),
        validation=_parse_date_pair(raw["splits"]["validation"]),
        historical_test=_parse_date_pair(raw["splits"]["historical_test"]),
        prospective_post_cutoff_holdout=_parse_date_pair(raw["splits"]["prospective_post_cutoff_holdout"]),
    )
    return ProtocolConfig(
        protocol_id=raw["meta"]["protocol_id"],
        frozen_date=date.fromisoformat(raw["meta"]["frozen_date"]),
        primary_outcome=raw["meta"]["primary_outcome"],
        primary_comparison=raw["meta"]["primary_comparison"],
        min_economically_meaningful_mae_reduction_pp=float(
            raw["meta"]["min_economically_meaningful_mae_reduction_pp"]
        ),
        storage=storage,
        universe=universe,
        clock=clock,
        xbrl=xbrl,
        splits=splits,
        deacs_channels=tuple(raw["deacs_schema"]["channels"]),
    )
