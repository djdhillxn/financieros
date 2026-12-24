"""Typed loader for pre-registered experimental protocol configurations (v1 & v2)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
import tomllib

SIC2_INDUSTRIAL_NAMES: dict[int, str] = {
    35: "sic_35_machinery",
    36: "sic_36_electronics",
    37: "sic_37_transport_equip",
    38: "sic_38_instruments",
}

CALENDAR_FYE_MMDD_ALLOWED: frozenset[str] = frozenset(
    {
        "1225", "1226", "1227", "1228", "1229", "1230", "1231",
        "0101", "0102", "0103", "0104", "0105", "0106", "0107",
    }
)


@dataclass(frozen=True)
class StorageConfig:
    local_cache_dir: str
    max_local_cache_mb: float
    sec_rate_limit_req_per_sec: float
    colab_scratch_dir: str = "/content/work/earnings_readthrough"
    colab_drive_dir: str = "/content/drive/MyDrive/earnings_readthrough"
    checkpoint_every_n_filings: int = 500
    default_start_year: int = 2016


@dataclass(frozen=True)
class GraphConfig:
    max_10k_age_days: int = 548
    ngram_max: int = 2
    anonymize_names_and_tickers: bool = True
    peer_sic_scope: str = "same_sic2"  # "same_sic2" | "unconstrained_tnic"
    top_k_peers: int = 5
    min_raw_cosine: float = 0.0
    min_shared_terms: int = 0
    tightened_min_raw_cosine: float = 0.08
    tightened_min_shared_terms: int = 2


@dataclass(frozen=True)
class QCGatesConfig:
    min_filing_audit_accuracy: float = 0.98
    min_peer_rivalry_valid_pairs: int = 45
    peer_rivalry_sample_size: int = 60
    min_blind_audit_true_positives: int = 20
    min_blind_audit_precision: float = 0.75
    min_targets_per_quarter: int = 30
    min_unique_sources_per_quarter: int = 10
    min_quarter_coverage_fraction: float = 0.75
    min_positive_estimation_sources_per_driver: int = 50

    @property
    def min_valid_peer_rivalry_fraction(self) -> float:
        return self.min_peer_rivalry_valid_pairs / max(self.peer_rivalry_sample_size, 1)


@dataclass(frozen=True)
class ModelsConfig:
    top_k_peers: int
    surprise_volatility_floor_pp: float
    huber_delta: float
    decay_half_life_days: float
    chronobert_repo_template: str
    chronobert_max_length: int
    frozen_teacher_model: str
    frozen_teacher_fallback_model: str
    frozen_teacher_release_cutoff: date
    vllm_max_model_len: int
    vllm_gpu_memory_utilization: float
    use_fixed_huber_delta_pp: bool = False
    winsorize_quantiles: tuple[float, float] = (0.01, 0.99)
    common_ridge_grid: tuple[float, ...] = (0.001, 0.01, 0.1, 1.0)
    gbt_iter_grid: tuple[int, ...] = (25, 50, 100)
    primary_track_a_encoder: str = "yiyanghkust/finbert-pretrain"
    primary_track_a_encoder_revision: str = "5b0dae1"
    secondary_track_a_chronobert: str = "manelalab/chrono-bert-v1-20201231"


@dataclass(frozen=True)
class UniverseConfig:
    mode: str
    currency: str
    min_trailing_4q_revenue_usd: float
    exclude_sic_ranges: tuple[tuple[int, int], ...]
    retain_delisted_and_acquired: bool
    core_sectors: dict[str, tuple[int, ...]]
    primary_sic2_groups: tuple[int, ...] = (35, 36, 37, 38)
    require_calendar_fiscal_year_end: bool = False
    exclude_foreign_private_issuers: bool = True
    deduplicate_corporate_families: bool = True

    def classify_core_sector(self, sic: int | None) -> str | None:
        if sic is None:
            return None
        for lo, hi in self.exclude_sic_ranges:
            if lo <= sic <= hi:
                return None
        if self.mode == "industrial_sic35_38_primary":
            sic2 = sic // 100
            if sic2 in self.primary_sic2_groups:
                return SIC2_INDUSTRIAL_NAMES.get(sic2, f"sic_{sic2:02d}")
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
        if self.mode in {"core_5_sectors", "industrial_sic35_38_primary"}:
            return self.classify_core_sector(sic) is not None
        return True

    def is_eligible_fiscal_year_end(self, fye_mmdd: str | None) -> bool:
        if not self.require_calendar_fiscal_year_end:
            return True
        if not fye_mmdd:
            return True
        norm = str(fye_mmdd).strip().replace("-", "")[:4].zfill(4)
        return norm in CALENDAR_FYE_MMDD_ALLOWED

    def is_calendar_quarter_end(self, period_end: date, tolerance_days: int = 7) -> bool:
        if not self.require_calendar_fiscal_year_end:
            return True
        candidates = (
            date(period_end.year - 1, 12, 31),
            date(period_end.year, 3, 31),
            date(period_end.year, 6, 30),
            date(period_end.year, 9, 30),
            date(period_end.year, 12, 31),
            date(period_end.year + 1, 3, 31),
        )
        return any(abs((period_end - c).days) <= tolerance_days for c in candidates)


@dataclass(frozen=True)
class ClockConfig:
    peer_availability_rule: str
    target_unannounced_rule: str
    target_safety_buffer_days: int
    strict_period_end_alignment_max_days: int
    staggered_bellwether_period_diff_days: tuple[int, int]
    min_peer_lead_days: int
    max_peer_lead_days: int
    primary_clock_mode: str = "pre_target_3d"
    edgar_dissemination_cutoff_hour_et: int = 17
    edgar_dissemination_cutoff_minute_et: int = 30
    forecast_cutoff_business_days_after_first_peer: int = 1
    allow_staggered_bellwethers_in_primary: bool = True


@dataclass(frozen=True)
class XBRLConfig:
    revenue_concepts_priority: tuple[str, ...]
    q_standalone_duration_days: tuple[int, int]
    q_retail_16wk_duration_days: tuple[int, int]
    q3_ytd_duration_days: tuple[int, int]
    fy_duration_days: tuple[int, int]
    use_sec_frame_tag: bool
    selection_rule: str
    reconciliation_max_dollar_diff_pct: float = 0.50
    reconciliation_max_yoy_diff_pp: float = 0.25
    recast_flag_threshold_pct: float = 1.00
    require_q4_standalone_3m_table: bool = False


@dataclass(frozen=True)
class SplitsConfig:
    train: tuple[date, date]
    validation: tuple[date, date]
    historical_test: tuple[date, date]
    prospective_post_cutoff_holdout: tuple[date, date]
    nlp_train: tuple[date, date] = (date(2013, 1, 1), date(2016, 12, 31))
    nlp_threshold_dev: tuple[date, date] = (date(2017, 1, 1), date(2017, 12, 31))
    nlp_blind_audit: tuple[date, date] = (date(2018, 1, 1), date(2019, 12, 31))
    track_b_post_cutoff: tuple[date, date] = (date(2025, 1, 1), date(2026, 12, 31))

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

    def assign_nlp_split(self, period_end: date) -> str:
        for name, (lo, hi) in (
            ("nlp_train", self.nlp_train),
            ("nlp_threshold_dev", self.nlp_threshold_dev),
            ("nlp_blind_audit", self.nlp_blind_audit),
        ):
            if lo <= period_end <= hi:
                return name
        return "outside_nlp_annotation"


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
    models: ModelsConfig
    deacs_channels: tuple[str, ...]
    graph: GraphConfig = GraphConfig()
    qc_gates: QCGatesConfig = QCGatesConfig()
    secondary_comparison: str = "G_vs_N_paired_quarter_equal_mae"
    core_v2_labels: tuple[str, ...] = ("D_shared_demand", "C_competition", "F_firm_specific")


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
        colab_scratch_dir=str(raw["storage"].get("colab_scratch_dir", "/content/work/earnings_readthrough")),
        colab_drive_dir=str(raw["storage"].get("colab_drive_dir", "/content/drive/MyDrive/earnings_readthrough")),
        checkpoint_every_n_filings=int(raw["storage"].get("checkpoint_every_n_filings", 500)),
        default_start_year=int(raw["storage"].get("default_start_year", 2016)),
    )
    u_raw = raw["universe"]
    universe = UniverseConfig(
        mode=u_raw["mode"],
        currency=u_raw["currency"],
        min_trailing_4q_revenue_usd=float(u_raw["min_trailing_4q_revenue_usd"]),
        exclude_sic_ranges=tuple((int(a), int(b)) for a, b in u_raw["exclude_sic_ranges"]),
        retain_delisted_and_acquired=bool(u_raw["retain_delisted_and_acquired"]),
        core_sectors={
            k: tuple(int(v) for v in vals)
            for k, vals in u_raw.get("core_sectors", {}).items()
        },
        primary_sic2_groups=tuple(int(x) for x in u_raw.get("primary_sic2_groups", [35, 36, 37, 38])),
        require_calendar_fiscal_year_end=bool(u_raw.get("require_calendar_fiscal_year_end", False)),
        exclude_foreign_private_issuers=bool(u_raw.get("exclude_foreign_private_issuers", True)),
        deduplicate_corporate_families=bool(u_raw.get("deduplicate_corporate_families", True)),
    )
    c_raw = raw["clock"]
    clock = ClockConfig(
        peer_availability_rule=c_raw["peer_availability_rule"],
        target_unannounced_rule=c_raw["target_unannounced_rule"],
        target_safety_buffer_days=int(c_raw["target_safety_buffer_days"]),
        strict_period_end_alignment_max_days=int(c_raw["strict_period_end_alignment_max_days"]),
        staggered_bellwether_period_diff_days=(
            int(c_raw["staggered_bellwether_period_diff_days"][0]),
            int(c_raw["staggered_bellwether_period_diff_days"][1]),
        ),
        min_peer_lead_days=int(c_raw["min_peer_lead_days"]),
        max_peer_lead_days=int(c_raw["max_peer_lead_days"]),
        primary_clock_mode=str(c_raw.get("primary_clock_mode", "pre_target_3d")),
        edgar_dissemination_cutoff_hour_et=int(c_raw.get("edgar_dissemination_cutoff_hour_et", 17)),
        edgar_dissemination_cutoff_minute_et=int(c_raw.get("edgar_dissemination_cutoff_minute_et", 30)),
        forecast_cutoff_business_days_after_first_peer=int(
            c_raw.get("forecast_cutoff_business_days_after_first_peer", 1)
        ),
        allow_staggered_bellwethers_in_primary=bool(c_raw.get("allow_staggered_bellwethers_in_primary", True)),
    )
    x_raw = raw["xbrl"]
    xbrl = XBRLConfig(
        revenue_concepts_priority=tuple(x_raw["revenue_concepts_priority"]),
        q_standalone_duration_days=(
            int(x_raw["q_standalone_duration_days"][0]),
            int(x_raw["q_standalone_duration_days"][1]),
        ),
        q_retail_16wk_duration_days=(
            int(x_raw["q_retail_16wk_duration_days"][0]),
            int(x_raw["q_retail_16wk_duration_days"][1]),
        ),
        q3_ytd_duration_days=(
            int(x_raw["q3_ytd_duration_days"][0]),
            int(x_raw["q3_ytd_duration_days"][1]),
        ),
        fy_duration_days=(
            int(x_raw["fy_duration_days"][0]),
            int(x_raw["fy_duration_days"][1]),
        ),
        use_sec_frame_tag=bool(x_raw["use_sec_frame_tag"]),
        selection_rule=x_raw["selection_rule"],
        reconciliation_max_dollar_diff_pct=float(x_raw.get("reconciliation_max_dollar_diff_pct", 0.50)),
        reconciliation_max_yoy_diff_pp=float(x_raw.get("reconciliation_max_yoy_diff_pp", 0.25)),
        recast_flag_threshold_pct=float(x_raw.get("recast_flag_threshold_pct", 1.00)),
        require_q4_standalone_3m_table=bool(x_raw.get("require_q4_standalone_3m_table", False)),
    )
    s_raw = raw["splits"]
    splits = SplitsConfig(
        train=_parse_date_pair(s_raw["train"]),
        validation=_parse_date_pair(s_raw["validation"]),
        historical_test=_parse_date_pair(s_raw["historical_test"]),
        prospective_post_cutoff_holdout=_parse_date_pair(s_raw["prospective_post_cutoff_holdout"]),
        nlp_train=_parse_date_pair(s_raw.get("nlp_train", ["2013-01-01", "2016-12-31"])),
        nlp_threshold_dev=_parse_date_pair(s_raw.get("nlp_threshold_dev", ["2017-01-01", "2017-12-31"])),
        nlp_blind_audit=_parse_date_pair(s_raw.get("nlp_blind_audit", ["2018-01-01", "2019-12-31"])),
        track_b_post_cutoff=_parse_date_pair(s_raw.get("track_b_post_cutoff", ["2025-01-01", "2026-12-31"])),
    )
    models_raw = raw["models"]
    wq = models_raw.get("winsorize_quantiles", [0.01, 0.99])
    models = ModelsConfig(
        top_k_peers=int(models_raw["top_k_peers"]),
        surprise_volatility_floor_pp=float(models_raw["surprise_volatility_floor_pp"]),
        huber_delta=float(models_raw["huber_delta"]),
        decay_half_life_days=float(models_raw.get("decay_half_life_days", 14.0)),
        chronobert_repo_template=str(models_raw["chronobert_repo_template"]),
        chronobert_max_length=int(models_raw.get("chronobert_max_length", 4096)),
        frozen_teacher_model=str(models_raw["frozen_teacher_model"]),
        frozen_teacher_fallback_model=str(
            models_raw.get("frozen_teacher_fallback_model", "Qwen/Qwen2.5-14B-Instruct")
        ),
        frozen_teacher_release_cutoff=date.fromisoformat(models_raw["frozen_teacher_release_cutoff"]),
        vllm_max_model_len=int(models_raw.get("vllm_max_model_len", 8192)),
        vllm_gpu_memory_utilization=float(models_raw.get("vllm_gpu_memory_utilization", 0.88)),
        use_fixed_huber_delta_pp=bool(models_raw.get("use_fixed_huber_delta_pp", False)),
        winsorize_quantiles=(float(wq[0]), float(wq[1])),
        common_ridge_grid=tuple(float(x) for x in models_raw.get("common_ridge_grid", [0.001, 0.01, 0.1, 1.0])),
        gbt_iter_grid=tuple(int(x) for x in models_raw.get("gbt_iter_grid", [25, 50, 100])),
        primary_track_a_encoder=str(models_raw.get("primary_track_a_encoder", "yiyanghkust/finbert-pretrain")),
        primary_track_a_encoder_revision=str(models_raw.get("primary_track_a_encoder_revision", "5b0dae1")),
        secondary_track_a_chronobert=str(
            models_raw.get("secondary_track_a_chronobert", "manelalab/chrono-bert-v1-20201231")
        ),
    )
    g_raw = raw.get("graph", {})
    graph = GraphConfig(
        max_10k_age_days=int(g_raw.get("max_10k_age_days", 548 if universe.mode == "industrial_sic35_38_primary" else 3650)),
        ngram_max=int(g_raw.get("ngram_max", 2 if universe.mode == "industrial_sic35_38_primary" else 1)),
        anonymize_names_and_tickers=bool(g_raw.get("anonymize_names_and_tickers", True)),
        peer_sic_scope=str(
            g_raw.get(
                "peer_sic_scope",
                "same_sic2" if universe.mode == "industrial_sic35_38_primary" else "unconstrained_tnic",
            )
        ),
        top_k_peers=int(g_raw.get("top_k_peers", models.top_k_peers)),
        min_raw_cosine=float(g_raw.get("min_raw_cosine", 0.0)),
        min_shared_terms=int(g_raw.get("min_shared_terms", 0)),
        tightened_min_raw_cosine=float(g_raw.get("tightened_min_raw_cosine", 0.08)),
        tightened_min_shared_terms=int(g_raw.get("tightened_min_shared_terms", 2)),
    )
    qc_raw = raw.get("qc_gates", {})
    qc_gates = QCGatesConfig(
        min_filing_audit_accuracy=float(qc_raw.get("min_filing_audit_accuracy", 0.98)),
        min_peer_rivalry_valid_pairs=int(qc_raw.get("min_peer_rivalry_valid_pairs", 45)),
        peer_rivalry_sample_size=int(qc_raw.get("peer_rivalry_sample_size", 60)),
        min_blind_audit_true_positives=int(qc_raw.get("min_blind_audit_true_positives", 20)),
        min_blind_audit_precision=float(qc_raw.get("min_blind_audit_precision", 0.75)),
        min_targets_per_quarter=int(qc_raw.get("min_targets_per_quarter", 30)),
        min_unique_sources_per_quarter=int(qc_raw.get("min_unique_sources_per_quarter", 10)),
        min_quarter_coverage_fraction=float(qc_raw.get("min_quarter_coverage_fraction", 0.75)),
        min_positive_estimation_sources_per_driver=int(
            qc_raw.get("min_positive_estimation_sources_per_driver", 50)
        ),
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
        models=models,
        deacs_channels=tuple(raw["deacs_schema"]["channels"]),
        graph=graph,
        qc_gates=qc_gates,
        secondary_comparison=str(raw["meta"].get("secondary_comparison", "G_vs_N_paired_quarter_equal_mae")),
        core_v2_labels=tuple(
            raw["deacs_schema"].get("core_v2_labels", ["D_shared_demand", "C_competition", "F_firm_specific"])
        ),
    )
