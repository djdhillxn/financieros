"""What was known when: the SEC filing calendar, and which past results a model may learn from.

A peer's news counts as public only from the LATEST date it could have come out: the press-release dateline,
the Item 2.02 date, the filing date and the EDGAR acceptance day, where anything accepted after 17:30 ET or
on a closed day moves to the next EDGAR business day. The first-peer forecast is then made at 23:59:59 ET on
the business day after that.

A target counts as silent only until the EARLIEST sign of its own results: an 8-K acceptance, a report or
issue date, a dateline, a preliminary announcement (Items 7.01 and 8.01), or its 10-Q or 10-K. A date without
a time counts from midnight.
"""

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
import re
from zoneinfo import ZoneInfo


# ------------------------------------------------------------------------------------------------------------
# Market calendar and when news becomes known
# ------------------------------------------------------------------------------------------------------------

NY_TZ = ZoneInfo("America/New_York")


def _nth_weekday_of_month(year, month, weekday, n):
    """Return nth occurrence (1-based) of `weekday` (0=Mon..6=Sun) in `(year, month)`."""
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _last_weekday_of_month(year, month, weekday):
    if month == 12:
        last_d = date(year, 12, 31)
    else:
        last_d = date(year, month + 1, 1) - timedelta(days=1)
    offset = (last_d.weekday() - weekday) % 7
    return last_d - timedelta(days=offset)


def _observed_fixed_holiday(year, month, day):
    d = date(year, month, day)
    if d.weekday() == 5:  # Saturday -> observed Friday
        return d - timedelta(days=1)
    if d.weekday() == 6:  # Sunday -> observed Monday
        return d + timedelta(days=1)
    return d


def _easter_sunday(year):
    """Anonymous Gregorian algorithm for Easter Sunday (used to identify Good Friday)."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l_val = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_val) // 451
    month = (h + l_val - 7 * m + 114) // 31
    day = ((h + l_val - 7 * m + 114) % 31) + 1
    return date(year, month, day)


_EDGAR_HOLIDAYS_CACHE = {}


def edgar_holidays_for_year(year):
    """Return U.S. Federal / SEC EDGAR & NYSE closed holidays for `year`."""
    cached = _EDGAR_HOLIDAYS_CACHE.get(year)
    if cached is not None:
        return cached

    holidays = {
        _observed_fixed_holiday(year, 1, 1),  # New Year's Day
        _nth_weekday_of_month(year, 1, 0, 3),  # MLK Jr. Day (3rd Monday Jan)
        _nth_weekday_of_month(year, 2, 0, 3),  # Presidents' Day (3rd Monday Feb)
        _easter_sunday(year) - timedelta(days=2),  # Good Friday (market/financial close)
        _last_weekday_of_month(year, 5, 0),  # Memorial Day (last Monday May)
        _observed_fixed_holiday(year, 7, 4),  # Independence Day
        _nth_weekday_of_month(year, 9, 0, 1),  # Labor Day (1st Monday Sept)
        _nth_weekday_of_month(year, 10, 0, 2),  # Columbus Day (SEC federal holiday)
        _observed_fixed_holiday(year, 11, 11),  # Veterans Day (SEC federal holiday)
        _nth_weekday_of_month(year, 11, 3, 4),  # Thanksgiving Day (4th Thursday Nov)
        _observed_fixed_holiday(year, 12, 25),  # Christmas Day
    }
    if year >= 2021:
        holidays.add(_observed_fixed_holiday(year, 6, 19))  # Juneteenth National Independence Day
    # Handle Dec 31 observed New Year's Day when Jan 1 of year+1 falls on Saturday
    if date(year + 1, 1, 1).weekday() == 5:
        holidays.add(date(year, 12, 31))

    frozen = frozenset(holidays)
    _EDGAR_HOLIDAYS_CACHE[year] = frozen
    return frozen


def is_edgar_business_day(d):
    """Return True if `d` is a Monday-Friday non-holiday SEC EDGAR business day."""
    if d.weekday() >= 5:
        return False
    return d not in edgar_holidays_for_year(d.year)


def next_edgar_business_day(d, n_days=1):
    """Advance `n_days` (>= 1) EDGAR business days strictly after `d` (or roll `d` if `n_days == 0`)."""
    cur = d
    if n_days <= 0:
        while not is_edgar_business_day(cur):
            cur += timedelta(days=1)
        return cur
    rem = n_days
    while rem > 0:
        cur += timedelta(days=1)
        if is_edgar_business_day(cur):
            rem -= 1
    return cur


def count_edgar_business_days_between(start_d, end_d):
    """Signed count of EDGAR business days strictly after `start_d` up to and including `end_d`."""
    if end_d == start_d:
        return 0
    if end_d < start_d:
        return -count_edgar_business_days_between(end_d, start_d)
    cnt = 0
    cur = start_d + timedelta(days=1)
    while cur <= end_d:
        if is_edgar_business_day(cur):
            cnt += 1
        cur += timedelta(days=1)
    return cnt


def compute_effective_edgar_dissemination_date(
    acceptance_et, filing_date, dissemination_cutoff_hour=17, dissemination_cutoff_minute=30
):
    """Compute effective EDGAR dissemination business date (rolling post-17:30 ET or weekend/holiday acceptances)."""
    candidates = []
    if acceptance_et is not None:
        acc_et = acceptance_et.astimezone(NY_TZ)
        acc_d = acc_et.date()
        cutoff_t = time(dissemination_cutoff_hour, dissemination_cutoff_minute, 0)
        if not is_edgar_business_day(acc_d):
            eff_d = next_edgar_business_day(acc_d, n_days=0)
        elif acc_et.timetz().replace(tzinfo=None) > cutoff_t:
            eff_d = next_edgar_business_day(acc_d, n_days=1)
        else:
            eff_d = acc_d
        candidates.append(eff_d)
    if filing_date is not None:
        candidates.append(next_edgar_business_day(filing_date, n_days=0))
    if not candidates:
        raise ValueError("Cannot compute EDGAR dissemination date: both acceptance_et and filing_date are None.")
    return max(candidates)


def parse_edgar_acceptance_et(acceptance_str, fallback_filing_date=None):
    """Parse SEC acceptanceDateTime (ISO UTC or 14-digit EDGAR timestamp) into US/Eastern."""
    if acceptance_str:
        s = acceptance_str.strip()
        if s.endswith("Z"):
            dt_utc = datetime.fromisoformat(s.replace("Z", "+00:00"))
            return dt_utc.astimezone(NY_TZ)
        if "T" in s and ("+" in s[10:] or "-" in s[10:]):
            return datetime.fromisoformat(s).astimezone(NY_TZ)
        if "T" in s:
            dt_utc = datetime.fromisoformat(s).replace(tzinfo=timezone.utc)
            return dt_utc.astimezone(NY_TZ)
        if len(s) == 14 and s.isdigit():
            dt_et = datetime.strptime(s, "%Y%m%d%H%M%S").replace(tzinfo=NY_TZ)
            return dt_et
    if fallback_filing_date is not None:
        return datetime.combine(fallback_filing_date, time(23, 59, 59), tzinfo=NY_TZ)
    raise ValueError("Cannot construct acceptance timestamp: both acceptance_str and fallback_filing_date are None.")


def parse_iso_et(iso_str):
    """Parse an ISO-8601 timestamp or YYYY-MM-DD date string into `America/New_York` (`NY_TZ`)."""
    s = str(iso_str or "").strip()
    if not s:
        raise ValueError("Empty ISO timestamp string.")
    if len(s) == 10 and s[4] == "-" and s[7] == "-":
        return datetime.combine(date.fromisoformat(s), time(0, 0, 0), tzinfo=NY_TZ)
    if s.endswith("Z"):
        return datetime.fromisoformat(s[:-1] + "+00:00").astimezone(NY_TZ)
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=NY_TZ)
    return dt.astimezone(NY_TZ)


def start_of_day_et(d):
    """Strict lower-bound instant (00:00:00 ET) for a date-only public reveal signal."""
    return datetime.combine(d, time(0, 0, 0), tzinfo=NY_TZ)


def end_of_day_et(d):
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
    other_8k_preannounce_date: date | None = None


@dataclass(frozen=True)
class TargetRevealResolution:
    earliest_reveal_et: datetime
    binding_source: str
    wire_to_edgar_lag_days: int
    has_conflict_warning: bool
    notes: tuple


def compute_peer_available_et(ev):
    """Strict UPPER bound instant on when Peer j's earnings release is publicly available on EDGAR."""
    if ev.eight_k_acceptance_et is not None:
        base_dt = ev.eight_k_acceptance_et
        # Also ensure assigned filing_date / release dates are never strictly later than base_dt.date()
        late_dates = [
            d
            for d in (ev.eight_k_filing_date, ev.item202_issue_date, ev.ex99_dateline_date)
            if d is not None and d > base_dt.date() and (d - base_dt.date()).days <= 14
        ]
        if late_dates:
            return end_of_day_et(max(late_dates))
        return base_dt
    if ev.eight_k_filing_date is not None:
        return end_of_day_et(ev.eight_k_filing_date)
    raise ValueError(f"Peer {ev.ticker} ({ev.cik}) period {ev.period_end} has no Form 8-K timestamp.")


def compute_peer_dissemination_date_et(ev, dissemination_cutoff_hour=17, dissemination_cutoff_minute=30):
    """Conservative V2 source-available EDGAR business date:
    Takes the latest of release date, Item 2.02 date, assigned filing date, and effective
    EDGAR dissemination business date (rolling post-17:30 ET acceptances to next business day).
    """
    candidates = []
    if ev.eight_k_acceptance_et is not None or ev.eight_k_filing_date is not None:
        candidates.append(
            compute_effective_edgar_dissemination_date(
                ev.eight_k_acceptance_et,
                ev.eight_k_filing_date,
                dissemination_cutoff_hour=dissemination_cutoff_hour,
                dissemination_cutoff_minute=dissemination_cutoff_minute,
            )
        )

    ref_d = ev.eight_k_filing_date or (ev.eight_k_acceptance_et.date() if ev.eight_k_acceptance_et else None)
    for rel_d in (ev.item202_issue_date, ev.ex99_dateline_date):
        if rel_d is not None and rel_d > ev.period_end:
            if ref_d is None or abs((rel_d - ref_d).days) <= 14:
                candidates.append(next_edgar_business_day(rel_d, n_days=0))

    if not candidates:
        raise ValueError(f"Peer {ev.ticker} ({ev.cik}) period {ev.period_end} has no Form 8-K dissemination date.")
    return max(candidates)


def compute_forecast_cutoff_from_peer_et(
    peer, business_days_after=1, dissemination_cutoff_hour=17, dissemination_cutoff_minute=30
):
    """Return `23:59:59 ET` on the `business_days_after`-th EDGAR business day following source availability."""
    src_date = compute_peer_dissemination_date_et(
        peer,
        dissemination_cutoff_hour=dissemination_cutoff_hour,
        dissemination_cutoff_minute=dissemination_cutoff_minute,
    )
    cutoff_date = next_edgar_business_day(src_date, n_days=max(business_days_after, 1))
    return end_of_day_et(cutoff_date)


def resolve_target_earliest_reveal(ev):
    """Strict LOWER bound across all filing and textual press-release reveal signals."""
    candidates = []
    notes = []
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
        (ev.other_8k_preannounce_date, "other_8k_preannounce_00et"),
    ):
        if d_val is not None:
            if d_val <= ev.period_end:
                notes.append(f"{label}={d_val} <= period_end (ignored)")
            else:
                candidates.append((start_of_day_et(d_val), label))

    if not candidates:
        raise ValueError(f"Target {ev.ticker} ({ev.cik}) period {ev.period_end} has no valid reveal timestamps.")

    # Check if parsed wire/dateline date diverges abnormally (> 5 EDGAR business days) from 8-K filing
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
        wire_lag_bdays = count_edgar_business_days_between(earliest_wire, ref_8k_date)
        if wire_lag_bdays > 5 or wire_lag_days < -1:
            conflict = True
            notes.append(
                f"Abnormal wire-to-8K lag ({wire_lag_days}d / {wire_lag_bdays}bd): wire={earliest_wire}, 8K={ref_8k_date}"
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
    peer,
    target,
    forecast_tau_et=None,
    strict_period_max_days=7,
    staggered_window_days=(20, 45),
    safety_buffer_days=1,
    min_lead_days=2,
    max_lead_days=40,
    use_edgar_business_day_cutoff=False,
    business_days_after_peer=1,
):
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

    if forecast_tau_et is not None:
        tau = forecast_tau_et
    elif use_edgar_business_day_cutoff:
        tau = compute_forecast_cutoff_from_peer_et(peer, business_days_after=business_days_after_peer)
    else:
        tau = end_of_day_et(peer_avail.date() + timedelta(days=1))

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


# ------------------------------------------------------------------------------------------------------------
# Quarter ends and which past results a model may learn from
# ------------------------------------------------------------------------------------------------------------

_CAL_QUARTER_RE = re.compile(r"^(\d{4})Q([1-4])$")


def parse_timestamp_or_date_et(raw_val, *, default_end_of_day=False):
    """Parse an ISO-8601 timestamp or `YYYY-MM-DD` date string into a timezone-aware US/Eastern datetime."""
    s = str(raw_val or "").strip()
    if not s:
        raise ValueError("Empty timestamp string.")
    if len(s) == 10 and s[4] == "-" and s[7] == "-":
        d = date.fromisoformat(s)
        if default_end_of_day:
            return end_of_day_et(d)
        return datetime(d.year, d.month, d.day, 0, 0, 0, tzinfo=NY_TZ)
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=NY_TZ)
    return dt.astimezone(NY_TZ)


def calendar_quarter_end_et(cal_q):
    """Return `23:59:59 ET` on the last calendar day of `YYYYQ[1-4]` (`03-31`, `06-30`, `09-30`, `12-31`)."""
    m = _CAL_QUARTER_RE.match(str(cal_q).strip().upper())
    if not m:
        return None
    yr = int(m.group(1))
    q = int(m.group(2))
    md = {1: (3, 31), 2: (6, 30), 3: (9, 30), 4: (12, 31)}[q]
    return end_of_day_et(date(yr, md[0], md[1]))


def compute_quarter_end_training_cutoff_et(cal_q, cur_rows):
    """Return `(quarter_freeze_cutoff_et, earliest_tau_et)` for walk-forward quarterly refits (Proposal Pages 4 & 10).

    Freezes training data at `min(quarter_end_et(cal_q), earliest_tau_et)` so the quarterly refit is
    100% determined at `23:59:59 ET` on the quarter's closing day (invariant to intra-quarter reporting
    dates and industry subsetting) while strictly preceding every forecast cutoff `tau` in `cur_rows`.
    """
    taus = [
        parse_timestamp_or_date_et(r["forecast_tau_et"], default_end_of_day=True)
        for r in cur_rows
        if r.get("forecast_tau_et")
    ]
    if not taus:
        q_end = calendar_quarter_end_et(cal_q) or datetime(1970, 1, 1, tzinfo=NY_TZ)
        return q_end, q_end
    earliest_tau_et = min(taus)
    q_end_et = calendar_quarter_end_et(cal_q)
    if q_end_et is not None:
        return min(q_end_et, earliest_tau_et), earliest_tau_et
    return earliest_tau_et, earliest_tau_et


def is_training_row_revealed_by_quarter_freeze(hist_row, cal_q, quarter_freeze_cutoff_et, earliest_tau_et):
    """True iff `hist_row` belongs to an earlier quarter and its target outcome was public by the freeze cutoff."""
    hr_q = str(hist_row.get("calendar_quarter") or "")
    if hr_q and cal_q and hr_q >= cal_q:
        return False
    rev_raw = hist_row.get("target_earliest_reveal_et")
    if not rev_raw:
        return False
    rev_et = parse_timestamp_or_date_et(rev_raw, default_end_of_day=False)
    return (rev_et <= quarter_freeze_cutoff_et) and (rev_et < earliest_tau_et)
