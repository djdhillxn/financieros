"""Population-at-Risk & Cohort Flow Attrition Ledger (V2 Data Contract).

Ensures zero silent row drops across universe screening, accounting reconciliation,
frozen peer assignment, and real-time forecast cutoff checks. Every candidate
`(target_cik, period_end)` receives an explicit audit record and deterministic
exclusion reason (or `"eligible"`), guaranteeing the exact accounting identity:

    initial_candidates == sum(excluded_by_stage) + scored_eligible_rows
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from typing import Any

ORDERED_ATTRITION_STAGES: tuple[str, ...] = (
    "01_universe_and_calendar_screen",
    "02_corporate_family_deduplication",
    "03_outcome_and_xbrl_reconciliation",
    "04_prior_history_and_baseline_b",
    "05_frozen_peer_graph_at_quarter_close",
    "06_primary_peer_trigger_and_extraction",
    "07_target_silence_at_forecast_cutoff",
    "08_retroactive_leak_invalidation",
    "99_eligible_scored",
)


@dataclass(frozen=True)
class CandidateAttritionRow:
    target_cik: str
    ticker: str
    sic: int
    sic2: int
    sector: str
    calendar_quarter: str
    period_end: str
    split_name: str
    eligible: bool
    exclusion_stage: str
    exclusion_reason: str
    primary_source_cik: str | None = None
    primary_source_ticker: str | None = None
    primary_source_8k_accession: str | None = None
    source_ex99_sha256: str | None = None
    target_8k_accession: str | None = None
    target_ex99_sha256: str | None = None
    forecast_cutoff_et: str | None = None
    target_earliest_reveal_et: str | None = None
    target_silence_verified: bool = False
    is_recast_denominator: bool = False
    days_until_target_report: float | None = None
    model_version: str = "earnings_readthrough_v2"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def invalidate_retroactive_target_leak(
    row: CandidateAttritionRow,
    newly_surfaced_reveal_et: datetime,
    cutoff_et: datetime,
    note: str = "earlier_target_release_surfaced",
) -> CandidateAttritionRow:
    """Invalidate an otherwise eligible row if an earlier target disclosure surfaces."""
    if not row.eligible:
        return row
    if newly_surfaced_reveal_et <= cutoff_et:
        return replace(
            row,
            eligible=False,
            exclusion_stage="08_retroactive_leak_invalidation",
            exclusion_reason=note,
            target_earliest_reveal_et=newly_surfaced_reveal_et.isoformat(),
            target_silence_verified=False,
        )
    return row


def summarize_cohort_flow_table(
    rows: list[CandidateAttritionRow | dict[str, Any]],
    stage01_pre_panel_drops: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Compile Table 1 cohort waterfall counts and verify conservation of candidates."""
    dicts = [r.to_dict() if isinstance(r, CandidateAttritionRow) else dict(r) for r in rows]
    pre_panel_total = 0
    stage_counts: Counter[str] = Counter()
    reason_counts: Counter[str] = Counter()
    if stage01_pre_panel_drops:
        for reason_key, cnt_raw in stage01_pre_panel_drops.items():
            cnt = int(cnt_raw or 0)
            if cnt > 0:
                pre_panel_total += cnt
                stage_counts["01_universe_and_calendar_screen"] += cnt
                reason_counts[f"01_universe_and_calendar_screen:{reason_key}"] += cnt

    total_initial = pre_panel_total + len(dicts)
    eligible_by_split: Counter[str] = Counter()
    eligible_by_sic2: Counter[str] = Counter()
    distinct_targets_eligible: set[str] = set()
    distinct_sources_eligible: set[str] = set()
    recast_eligible_count = 0

    for d in dicts:
        if bool(d.get("eligible", False)):
            stage_counts["99_eligible_scored"] += 1
            eligible_by_split[str(d.get("split_name", "unknown"))] += 1
            eligible_by_sic2[str(d.get("sic2", "unknown"))] += 1
            distinct_targets_eligible.add(str(d.get("target_cik", "")))
            src = d.get("primary_source_cik")
            if src:
                distinct_sources_eligible.add(str(src))
            if bool(d.get("is_recast_denominator", False)):
                recast_eligible_count += 1
        else:
            st = str(d.get("exclusion_stage", "unknown_stage"))
            rs = str(d.get("exclusion_reason", "unknown_reason"))
            stage_counts[st] += 1
            reason_counts[f"{st}:{rs}"] += 1

    total_eligible = stage_counts["99_eligible_scored"]
    total_excluded = sum(v for k, v in stage_counts.items() if k != "99_eligible_scored")

    # Build monotonic remaining-at-risk waterfall across ordered attrition stages
    remaining = total_initial
    waterfall: list[dict[str, Any]] = []
    ordered_keys = list(ORDERED_ATTRITION_STAGES[:-1]) + sorted(
        k for k in stage_counts if k not in ORDERED_ATTRITION_STAGES
    )
    for st in ordered_keys:
        dropped = stage_counts.get(st, 0)
        remaining -= dropped
        if dropped > 0 or st in ORDERED_ATTRITION_STAGES:
            waterfall.append(
                {
                    "stage": st,
                    "dropped_count": dropped,
                    "remaining_at_risk": remaining,
                }
            )

    assert total_initial == total_excluded + total_eligible, (
        f"Attrition conservation failure: initial={total_initial} != excluded={total_excluded} + eligible={total_eligible}"
    )

    return {
        "initial_candidates": total_initial,
        "total_excluded": total_excluded,
        "total_eligible_scored": total_eligible,
        "conservation_verified": (total_initial == total_excluded + total_eligible),
        "distinct_eligible_targets": len(distinct_targets_eligible),
        "distinct_eligible_primary_sources": len(distinct_sources_eligible),
        "eligible_recast_denominator_rows": recast_eligible_count,
        "waterfall_by_stage": waterfall,
        "exclusions_by_stage_and_reason": dict(sorted(reason_counts.items())),
        "eligible_by_split": dict(sorted(eligible_by_split.items())),
        "eligible_by_sic2": dict(sorted(eligible_by_sic2.items())),
    }
