"""Asymmetric Four-Clock Point-in-Time Validator.

Guarantees zero timestamp look-ahead leakage when pairing early-announcing peers
with unannounced target firms:
  1. Peer availability uses an UPPER bound: exact SEC EDGAR 8-K acceptanceDateTime
     converted to America/New_York (or 23:59:59 ET on filing_date if timestamp absent).
  2. Target unannounced eligibility uses a LOWER bound: minimum across 8-K acceptance,
     valid post-quarter 8-K reportDate, parsed Item 2.02 press-release issue date,
     parsed Exhibit 99.1 dateline, any preliminary earnings 8-K date, and 10-Q/10-K
     acceptance, evaluated at 00:00:00 ET for date-only signals, minus a configurable
     safety buffer (default: 1 calendar day).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

NY_TZ = ZoneInfo("America/New_York")


def parse_edgar_acceptance_et(acceptance_str: str | None, fallback_filing_date: date | None = None) -> datetime:
    """Parse SEC acceptanceDateTime (ISO UTC or 14-digit EDGAR timestamp) into US/Eastern."""
    if acceptance_str:
        s = acceptance_str.strip()
        if s.endswith("Z"):
            dt_utc = datetime.fromisoformat(s.replace("Z", "+00:00"))
            return dt_utc.astimezone(NY_TZ)
        if "T" in s and ("+" in s[10:] or "-" in s[10:]):
            return datetime.fromisoformat(s).astimezone(NY_TZ)
        if "T" in s:
            # Naive ISO string from SEC submissions API is UTC
            dt_utc = datetime.fromisoformat(s).replace(tzinfo=timezone.utc)
            return dt_utc.astimezone(NY_TZ)
        if len(s) == 14 and s.isdigit():
            # Legacy SEC header format YYYYMMDDHHMMSS is already Eastern Time
            dt_et = datetime.strptime(s, "%Y%m%d%H%M%S").replace(tzinfo=NY_TZ)
            return dt_et
    if fallback_filing_date is not None:
        # Strict upper-bound fallback: end of filing day in ET
        return datetime.combine(fallback_filing_date, time(23, 59, 59), tzinfo=NY_TZ)
    raise ValueError("Cannot construct acceptance timestamp: both acceptance_str and fallback_filing_date are None.")


def start_of_day_et(d: date) -> datetime:
    """Strict lower-bound instant (00:00:00 ET) for a date-only public reveal signal."""
    return datetime.combine(d, time(0, 0, 0), tzinfo=NY_TZ)


def end_of_day_et(d: date) -> datetime:
    """Canonical decision freeze timestamp (23:59:59 ET) on a calendar date."""
    return datetime.combine(d, time(23, 59, 59), tzinfo=NY_TZ)


@dataclass(frozen=True)
class EarningsReleaseTimestamps:
    cik: str
    ticker: str
    period_end: date
    eight_k_accession: str | None
    eight_k_filing_date: date | None
    eight_k_acceptance_et: datetime | None
    eight_k_report_date: date | None = None
    item202_issue_date: date | None = None
    ex99_dateline_date: date | None = None
    prelim_8k_date: date | None = None
    ten_qk_filing_date: date | None = None
    ten_qk_acceptance_et: datetime | None = None


@dataclass(frozen=True)
class TargetRevealResolution:
    earliest_reveal_et: datetime
    binding_source: str
    wire_to_edgar_lag_days: int
    has_conflict_warning: bool
    notes: tuple[str, ...]


def compute_peer_available_et(ev: EarningsReleaseTimestamps) -> datetime:
    """Strict UPPER bound on when Peer j's earnings release is publicly available on EDGAR."""
    if ev.eight_k_acceptance_et is not None:
        return ev.eight_k_acceptance_et
    if ev.eight_k_filing_date is not None:
        return end_of_day_et(ev.eight_k_filing_date)
    raise ValueError(f"Peer {ev.ticker} ({ev.cik}) period {ev.period_end} has no Form 8-K timestamp.")


def resolve_target_earliest_reveal(ev: EarningsReleaseTimestamps) -> TargetRevealResolution:
    """Strict LOWER bound across all filing and textual press-release reveal signals."""
    candidates: list[tuple[datetime, str]] = []
    notes: list[str] = []
    conflict = False

    if ev.eight_k_acceptance_et is not None:
        candidates.append((ev.eight_k_acceptance_et, "8k_acceptance_et"))
    elif ev.eight_k_filing_date is not None:
        candidates.append((start_of_day_et(ev.eight_k_filing_date), "8k_filing_date_00et"))

    if ev.ten_qk_acceptance_et is not None:
        candidates.append((ev.ten_qk_acceptance_et, "10qk_acceptance_et"))
    elif ev.ten_qk_filing_date is not None:
        candidates.append((start_of_day_et(ev.ten_qk_filing_date), "10qk_filing_date_00et"))

    # SEC Form 8-K reportDate is the event date UNLESS the filer mistakenly entered period_end
    if ev.eight_k_report_date is not None:
        days_after_qend = (ev.eight_k_report_date - ev.period_end).days
        if days_after_qend > 4:
            candidates.append((start_of_day_et(ev.eight_k_report_date), "8k_report_date_00et"))
        else:
            notes.append(f"8k_report_date={ev.eight_k_report_date} equals/near period_end (ignored as event date)")

    for d_val, label in (
        (ev.item202_issue_date, "item202_issue_date_00et"),
        (ev.ex99_dateline_date, "ex99_dateline_00et"),
        (ev.prelim_8k_date, "prelim_8k_date_00et"),
    ):
        if d_val is not None:
            if d_val <= ev.period_end:
                notes.append(f"{label}={d_val} <= period_end (ignored)")
            else:
                candidates.append((start_of_day_et(d_val), label))

    if not candidates:
        raise ValueError(f"Target {ev.ticker} ({ev.cik}) period {ev.period_end} has no valid reveal timestamps.")

    # Check if parsed wire/dateline date diverges abnormally (> 6 calendar days) from 8-K filing
    ref_8k_date = (
        ev.eight_k_acceptance_et.date() if ev.eight_k_acceptance_et is not None else ev.eight_k_filing_date
    )
    wire_dates = [
        d for d in (ev.item202_issue_date, ev.ex99_dateline_date) if d is not None and d > ev.period_end
    ]
    wire_lag_days = 0
    if ref_8k_date is not None and wire_dates:
        earliest_wire = min(wire_dates)
        wire_lag_days = (ref_8k_date - earliest_wire).days
        if wire_lag_days > 6 or wire_lag_days < -1:
            conflict = True
            notes.append(
                f"Abnormal wire-to-8K lag ({wire_lag_days}d): wire={earliest_wire}, 8K={ref_8k_date}"
            )

    candidates.sort(key=lambda x: x[0])
    earliest_dt, binding_src = candidates[0]
    return TargetRevealResolution(
        earliest_reveal_et=earliest_dt,
        binding_source=binding_src,
        wire_to_edgar_lag_days=wire_lag_days,
        has_conflict_warning=conflict,
        notes=tuple(notes),
    )


@dataclass(frozen=True)
class PairEligibilityResult:
    eligible: bool
    reason: str
    alignment_cohort: str  # "strict_aligned" | "staggered_bellwether" | "misaligned"
    peer_available_et: datetime | None
    forecast_freeze_et: datetime | None
    target_earliest_reveal_et: datetime | None
    lead_calendar_days: float


def evaluate_peer_target_clock(
    peer: EarningsReleaseTimestamps,
    target: EarningsReleaseTimestamps,
    forecast_tau_et: datetime | None = None,
    strict_period_max_days: int = 7,
    staggered_window_days: tuple[int, int] = (20, 45),
    safety_buffer_days: int = 1,
    min_lead_days: int = 2,
    max_lead_days: int = 40,
) -> PairEligibilityResult:
    """Certify whether Peer j can strictly inform Target i at decision clock tau_et."""
    if peer.cik == target.cik:
        return PairEligibilityResult(False, "self_pair", "misaligned", None, None, None, 0.0)

    period_diff = (target.period_end - peer.period_end).days
    if abs(period_diff) <= strict_period_max_days:
        cohort = "strict_aligned"
    elif staggered_window_days[0] <= period_diff <= staggered_window_days[1]:
        cohort = "staggered_bellwether"
    else:
        return PairEligibilityResult(
            False, f"period_end_mismatch_{period_diff}d", "misaligned", None, None, None, 0.0
        )

    peer_avail = compute_peer_available_et(peer)
    target_res = resolve_target_earliest_reveal(target)
    if target_res.has_conflict_warning:
        return PairEligibilityResult(
            False,
            "target_timestamp_conflict",
            cohort,
            peer_avail,
            forecast_tau_et,
            target_res.earliest_reveal_et,
            0.0,
        )

    # Default canonical clock: 23:59:59 ET on the calendar day AFTER peer's 8-K EDGAR acceptance
    tau = forecast_tau_et if forecast_tau_et is not None else end_of_day_et(peer_avail.date() + timedelta(days=1))

    if peer_avail > tau:
        return PairEligibilityResult(
            False, "peer_not_yet_available_at_tau", cohort, peer_avail, tau, target_res.earliest_reveal_et, 0.0
        )

    lead_seconds = (target_res.earliest_reveal_et - peer_avail).total_seconds()
    lead_days = lead_seconds / 86400.0
    if lead_days < min_lead_days:
        return PairEligibilityResult(
            False,
            f"insufficient_peer_lead_{lead_days:.2f}d",
            cohort,
            peer_avail,
            tau,
            target_res.earliest_reveal_et,
            lead_days,
        )
    if lead_days > max_lead_days:
        return PairEligibilityResult(
            False,
            f"excessive_peer_lead_{lead_days:.2f}d",
            cohort,
            peer_avail,
            tau,
            target_res.earliest_reveal_et,
            lead_days,
        )

    # Enforce strict buffer: tau + safety_buffer_days < target_earliest_reveal_et
    if tau + timedelta(days=safety_buffer_days) >= target_res.earliest_reveal_et:
        return PairEligibilityResult(
            False,
            "tau_violates_target_safety_buffer",
            cohort,
            peer_avail,
            tau,
            target_res.earliest_reveal_et,
            lead_days,
        )

    return PairEligibilityResult(
        eligible=True,
        reason="ok",
        alignment_cohort=cohort,
        peer_available_et=peer_avail,
        forecast_freeze_et=tau,
        target_earliest_reveal_et=target_res.earliest_reveal_et,
        lead_calendar_days=round(lead_days, 3),
    )
