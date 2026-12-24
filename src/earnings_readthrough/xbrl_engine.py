"""As-First-Reported Point-in-Time XBRL Revenue Engine & Dual-Vintage Recast Reconciler.

Addresses five empirical SEC `companyfacts` and financial-vintage pitfalls:
  1. Never reads the SEC `"frame"` attribute (which attaches to later comparative filings
     and leaks discontinued-operations restatements).
  2. Applies `filed <= as_of_date` strictly and selects `argmin(filed)` per (start, end)
     period to lock first-reported numbers.
  3. Handles the 2018 ASC 606 US-GAAP concept break via a deterministic concept waterfall,
     preferring comparative prior-year values reported inside the *same* original filing
     accession (`accn`) so YoY growth is measured on an identical accounting basis.
  4. Preserves BOTH the same-release comparative prior-year amount AND the originally filed
     prior-year amount (`orig_filed_prior_year_usd`), flagging `is_recast_denominator = True`
     and `recast_wedge_pp` whenever discontinued operations or accounting recasts shift the
     prior-year denominator by > `recast_flag_threshold_pct` (e.g., Terex Q3 2019's 9.84 pp shift).
  5. Detects discontinued-operations XBRL concepts so unaligned Q4 `FY - 9M_YTD` derivations
     cannot silently corrupt outcomes without reconciling against the first-release 3-month table.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

DEFAULT_REVENUE_CONCEPTS: tuple[str, ...] = (
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "Revenues",
    "SalesRevenueNet",
    "SalesRevenueGoodsNet",
    "OperatingRevenues",
    "SalesRevenueServicesNet",
)

DISCONTINUED_OPS_CONCEPTS: tuple[str, ...] = (
    "IncomeLossFromDiscontinuedOperationsNetOfTax",
    "IncomeLossFromDiscontinuedOperationsNetOfTaxAttributableToReportingEntity",
    "DiscontinuedOperationIncomeLossFromDiscontinuedOperationBeforeIncomeTax",
    "DisposalGroupIncludingDiscontinuedOperationRevenue",
)

VALID_PERIODIC_FORMS = frozenset({"10-Q", "10-K", "10-Q/A", "10-K/A"})


@dataclass(frozen=True)
class RawSpanFact:
    concept: str
    concept_rank: int
    start: date
    end: date
    duration_days: int
    val: float
    filed: date
    form: str
    accn: str
    fp: str


@dataclass(frozen=True)
class QuarterlyRevenueRecord:
    period_start: date
    period_end: date
    duration_days: int
    fiscal_quarter_hint: str  # "Q1" | "Q2" | "Q3" | "Q4"
    revenue_usd: float
    first_filed_date: date
    source_form: str
    source_accn: str
    concept: str
    derivation: str  # "standalone_3m" | "derived_fy_minus_9m_ytd" | "retail_16wk"
    prior_year_revenue_usd: float | None = None
    prior_year_basis: str | None = None  # "same_accession_comparative" | "prior_year_first_reported"
    yoy_growth_pp: float | None = None
    orig_filed_prior_year_usd: float | None = None
    orig_vintage_yoy_growth_pp: float | None = None
    is_recast_denominator: bool = False
    recast_wedge_pp: float | None = None
    has_discontinued_ops_tag: bool = False
    is_backfilled_comparative_only: bool = False


@dataclass(frozen=True)
class FirstReleaseReconciliationResult:
    """Authoritative outcome/feature revenue reconciliation between first-release EX-99 and XBRL."""

    valid: bool
    quarantine_reason: str | None
    source_used: str  # "ex99_reconciled_with_xbrl" | "ex99_3m_authoritative" | "xbrl_same_accession"
    current_3m_revenue_usd: float | None
    prior_year_3m_revenue_usd: float | None
    yoy_growth_pp: float | None
    orig_filed_prior_year_usd: float | None
    is_recast_denominator: bool
    recast_wedge_pp: float | None
    dollar_diff_pct: float | None
    yoy_diff_pp: float | None
    orig_vintage_yoy_pp: float | None = None


def _is_original_form(form: str) -> int:
    """Sort helper: prefer original 10-Q / 10-K (0) over amended /A (1) on identical filing date."""
    return 1 if form.endswith("/A") else 0


def _extract_discontinued_ops_accessions(
    us_gaap: dict[str, Any],
    as_of_date: date | None = None,
) -> set[str]:
    """Identify filing accessions that report non-zero discontinued-operations line items."""
    flagged: set[str] = set()
    for d_concept in DISCONTINUED_OPS_CONCEPTS:
        c_obj = us_gaap.get(d_concept)
        if not c_obj:
            continue
        for row in c_obj.get("units", {}).get("USD", []):
            filed_s = row.get("filed")
            val = row.get("val")
            accn = str(row.get("accn") or "")
            if not (filed_s and accn) or val is None:
                continue
            if as_of_date is not None and date.fromisoformat(filed_s) > as_of_date:
                continue
            if abs(float(val)) > 0.0:
                flagged.add(accn)
    return flagged


def extract_quarterly_revenues(
    companyfacts: dict[str, Any],
    as_of_date: date | None = None,
    concepts_priority: tuple[str, ...] = DEFAULT_REVENUE_CONCEPTS,
    q_duration: tuple[int, int] = (75, 105),
    q_retail_16wk: tuple[int, int] = (106, 118),
    q3_ytd_duration: tuple[int, int] = (255, 290),
    fy_duration: tuple[int, int] = (350, 380),
    recast_flag_threshold_pct: float = 1.0,
) -> list[QuarterlyRevenueRecord]:
    """Extract point-in-time as-first-reported quarterly consolidated revenues, YoY growth, and recast flags."""
    us_gaap = companyfacts.get("facts", {}).get("us-gaap", {})
    disc_ops_accns = _extract_discontinued_ops_accessions(us_gaap, as_of_date=as_of_date)
    raw_facts: list[RawSpanFact] = []

    for rank, concept in enumerate(concepts_priority):
        c_obj = us_gaap.get(concept)
        if not c_obj:
            continue
        usd_rows = c_obj.get("units", {}).get("USD", [])
        for row in usd_rows:
            form = row.get("form", "")
            if form not in VALID_PERIODIC_FORMS:
                continue
            start_s, end_s, filed_s = row.get("start"), row.get("end"), row.get("filed")
            val = row.get("val")
            if not (start_s and end_s and filed_s) or val is None:
                continue
            filed_d = date.fromisoformat(filed_s)
            if as_of_date is not None and filed_d > as_of_date:
                continue
            start_d = date.fromisoformat(start_s)
            end_d = date.fromisoformat(end_s)
            dur = (end_d - start_d).days
            if dur <= 0:
                continue
            raw_facts.append(
                RawSpanFact(
                    concept=concept,
                    concept_rank=rank,
                    start=start_d,
                    end=end_d,
                    duration_days=dur,
                    val=float(val),
                    filed=filed_d,
                    form=form,
                    accn=str(row.get("accn", "")),
                    fp=str(row.get("fp", "")),
                )
            )

    if not raw_facts:
        return []

    by_accn_concept: dict[tuple[str, str], list[RawSpanFact]] = {}
    for f in raw_facts:
        by_accn_concept.setdefault((f.accn, f.concept), []).append(f)

    earliest_by_span: dict[tuple[date, date], RawSpanFact] = {}
    for f in sorted(raw_facts, key=lambda x: (x.filed, _is_original_form(x.form), x.concept_rank)):
        key = (f.start, f.end)
        if key not in earliest_by_span:
            earliest_by_span[key] = f

    q_spans: dict[date, tuple[RawSpanFact, str]] = {}
    ytd9_by_start: dict[date, list[RawSpanFact]] = {}
    fy_spans: list[RawSpanFact] = []

    for (_, _), f in sorted(earliest_by_span.items(), key=lambda kv: (kv[0][1], kv[1].filed)):
        d = f.duration_days
        if q_duration[0] <= d <= q_duration[1]:
            if f.end not in q_spans or f.filed < q_spans[f.end][0].filed:
                q_spans[f.end] = (f, "standalone_3m")
        elif q_retail_16wk[0] <= d <= q_retail_16wk[1]:
            if f.end not in q_spans or f.filed < q_spans[f.end][0].filed:
                q_spans[f.end] = (f, "retail_16wk")
        elif q3_ytd_duration[0] <= d <= q3_ytd_duration[1]:
            ytd9_by_start.setdefault(f.start, []).append(f)
        elif fy_duration[0] <= d <= fy_duration[1]:
            fy_spans.append(f)

    quarter_records: dict[date, QuarterlyRevenueRecord] = {}
    for end_d, (f, deriv) in q_spans.items():
        fp_hint = f.fp if f.fp in {"Q1", "Q2", "Q3", "Q4"} else "Q?"
        is_backfilled = (f.filed - f.end).days > 200
        quarter_records[end_d] = QuarterlyRevenueRecord(
            period_start=f.start,
            period_end=f.end,
            duration_days=f.duration_days,
            fiscal_quarter_hint=fp_hint,
            revenue_usd=f.val,
            first_filed_date=f.filed,
            source_form=f.form,
            source_accn=f.accn,
            concept=f.concept,
            derivation=deriv,
            has_discontinued_ops_tag=(f.accn in disc_ops_accns),
            is_backfilled_comparative_only=is_backfilled,
        )

    derived_q4_meta: dict[date, tuple[RawSpanFact, RawSpanFact]] = {}
    for fy in sorted(fy_spans, key=lambda x: (x.end, x.filed, _is_original_form(x.form), x.concept_rank)):
        existing_q = quarter_records.get(fy.end)
        if existing_q is not None and (existing_q.first_filed_date - fy.end).days <= 135:
            if existing_q.derivation != "derived_fy_minus_9m_ytd" or existing_q.first_filed_date <= fy.filed:
                continue
        candidates_9m = ytd9_by_start.get(fy.start, [])
        if not candidates_9m:
            continue
        valid_9m = [
            y for y in candidates_9m if q_duration[0] <= (fy.end - y.end).days <= q_retail_16wk[1]
        ]
        if not valid_9m:
            continue
        valid_9m.sort(key=lambda x: (x.filed, abs(x.concept_rank - fy.concept_rank)))
        y9 = valid_9m[0]
        q4_start = y9.end
        q4_days = (fy.end - y9.end).days
        q4_val = fy.val - y9.val
        if q4_val <= 0:
            continue
        eff_filed = max(fy.filed, y9.filed)
        # Only replace an existing 3M span when the 3M span was a late (>135d) comparative footnote
        # tag filed strictly after the contemporaneous FY - 9M_YTD 10-K (+14d same-cycle grace).
        if existing_q is not None and existing_q.first_filed_date <= eff_filed + timedelta(days=14):
            continue
        quarter_records[fy.end] = QuarterlyRevenueRecord(
            period_start=q4_start,
            period_end=fy.end,
            duration_days=q4_days,
            fiscal_quarter_hint="Q4",
            revenue_usd=q4_val,
            first_filed_date=eff_filed,
            source_form=fy.form,
            source_accn=fy.accn,
            concept=fy.concept,
            derivation="derived_fy_minus_9m_ytd",
            has_discontinued_ops_tag=(fy.accn in disc_ops_accns or y9.accn in disc_ops_accns),
            is_backfilled_comparative_only=((eff_filed - fy.end).days > 200),
        )
        derived_q4_meta[fy.end] = (fy, y9)

    sorted_ends = sorted(quarter_records.keys())
    final_records: list[QuarterlyRevenueRecord] = []

    for end_d in sorted_ends:
        rec = quarter_records[end_d]
        prior_val: float | None = None
        prior_basis: str | None = None

        # Always look up the originally reported q-4 revenue strictly filed <= rec.first_filed_date
        hist_candidates = [
            quarter_records[pe]
            for pe in sorted_ends
            if 350 <= (rec.period_end - pe).days <= 378
            and quarter_records[pe].first_filed_date <= rec.first_filed_date
            and quarter_records[pe].revenue_usd > 0
        ]
        orig_prior_val: float | None = None
        if hist_candidates:
            hist_candidates.sort(key=lambda r: abs((rec.period_end - r.period_end).days - 365))
            orig_prior_val = hist_candidates[0].revenue_usd

        if rec.derivation in {"standalone_3m", "retail_16wk"}:
            same_accn_facts = by_accn_concept.get((rec.source_accn, rec.concept), [])
            comp_matches = [
                sf
                for sf in same_accn_facts
                if 350 <= (rec.period_end - sf.end).days <= 378
                and abs(sf.duration_days - rec.duration_days) <= 10
                and sf.val > 0
            ]
            if comp_matches:
                comp_matches.sort(key=lambda sf: abs((rec.period_end - sf.end).days - 365))
                prior_val = comp_matches[0].val
                prior_basis = "same_accession_comparative"

        elif rec.derivation == "derived_fy_minus_9m_ytd" and end_d in derived_q4_meta:
            fy_f, y9_f = derived_q4_meta[end_d]
            fy_comps = [
                sf
                for sf in by_accn_concept.get((fy_f.accn, fy_f.concept), [])
                if 350 <= (fy_f.end - sf.end).days <= 378 and fy_duration[0] <= sf.duration_days <= fy_duration[1]
            ]
            y9_comps = [
                sf
                for sf in by_accn_concept.get((y9_f.accn, y9_f.concept), [])
                if 350 <= (y9_f.end - sf.end).days <= 378
                and q3_ytd_duration[0] <= sf.duration_days <= q3_ytd_duration[1]
            ]
            fy_comps.sort(key=lambda sf: abs((fy_f.end - sf.end).days - 365))
            y9_comps.sort(key=lambda sf: abs((y9_f.end - sf.end).days - 365))
            if fy_comps and y9_comps and fy_comps[0].start == y9_comps[0].start:
                cand_q4_prior = fy_comps[0].val - y9_comps[0].val
                if cand_q4_prior > 0:
                    prior_val = cand_q4_prior
                    prior_basis = "same_accession_comparative"

        if prior_val is None and orig_prior_val is not None:
            prior_val = orig_prior_val
            prior_basis = "prior_year_first_reported"

        yoy_pp: float | None = None
        if prior_val is not None and prior_val > 0:
            yoy_pp = round(100.0 * (rec.revenue_usd - prior_val) / prior_val, 4)

        orig_yoy_pp: float | None = None
        if orig_prior_val is not None and orig_prior_val > 0:
            orig_yoy_pp = round(100.0 * (rec.revenue_usd - orig_prior_val) / orig_prior_val, 4)

        is_recast = False
        recast_wedge: float | None = None
        if (
            prior_basis == "same_accession_comparative"
            and prior_val is not None
            and orig_prior_val is not None
            and orig_prior_val > 0
            and yoy_pp is not None
            and orig_yoy_pp is not None
        ):
            pct_shift = 100.0 * abs(prior_val - orig_prior_val) / orig_prior_val
            recast_wedge = round(yoy_pp - orig_yoy_pp, 4)
            if pct_shift > recast_flag_threshold_pct:
                is_recast = True

        final_records.append(
            QuarterlyRevenueRecord(
                period_start=rec.period_start,
                period_end=rec.period_end,
                duration_days=rec.duration_days,
                fiscal_quarter_hint=rec.fiscal_quarter_hint,
                revenue_usd=rec.revenue_usd,
                first_filed_date=rec.first_filed_date,
                source_form=rec.source_form,
                source_accn=rec.source_accn,
                concept=rec.concept,
                derivation=rec.derivation,
                prior_year_revenue_usd=prior_val,
                prior_year_basis=prior_basis,
                yoy_growth_pp=yoy_pp,
                orig_filed_prior_year_usd=orig_prior_val,
                orig_vintage_yoy_growth_pp=orig_yoy_pp,
                is_recast_denominator=is_recast,
                recast_wedge_pp=recast_wedge,
                has_discontinued_ops_tag=rec.has_discontinued_ops_tag,
                is_backfilled_comparative_only=rec.is_backfilled_comparative_only,
            )
        )

    return final_records


def reconcile_first_release_and_xbrl(
    *,
    fiscal_quarter_hint: str,
    ex99_current_usd: float | None,
    ex99_prior_usd: float | None,
    ex99_has_explicit_3m_header: bool = True,
    ex99_quarantine_reason: str | None = None,
    xbrl_current_usd: float | None = None,
    xbrl_prior_usd: float | None = None,
    xbrl_yoy_pp: float | None = None,
    xbrl_derivation: str = "standalone_3m",
    xbrl_orig_prior_usd: float | None = None,
    xbrl_has_discontinued_ops: bool = False,
    require_q4_3m_table: bool = True,
    max_dollar_diff_pct: float = 0.50,
    max_yoy_diff_pp: float = 0.25,
    recast_flag_threshold_pct: float = 1.00,
) -> FirstReleaseReconciliationResult:
    """Reconcile first-release EX-99 3-month GAAP comparative figures against first-filed XBRL.

    Follows the V2 Data Contract:
      - Both current and prior-year comparative revenue come from the first full results release
        when available and clean, cross-checked against XBRL.
      - Never allows an unaligned Q4 `FY - 9M_YTD` XBRL subtraction with discontinued operations
        to override a clean 3-month Q4 table or slip through unflagged.
      - Flags `is_recast_denominator` and computes `recast_wedge_pp` relative to `xbrl_orig_prior_usd`.
    """
    if ex99_quarantine_reason:
        return FirstReleaseReconciliationResult(
            False, ex99_quarantine_reason, "quarantined", None, None, None, xbrl_orig_prior_usd, False, None, None, None
        )

    has_clean_ex99 = (
        ex99_current_usd is not None
        and ex99_current_usd > 0
        and ex99_prior_usd is not None
        and ex99_prior_usd > 0
    )

    if fiscal_quarter_hint == "Q4" and require_q4_3m_table:
        if has_clean_ex99 and not ex99_has_explicit_3m_header:
            return FirstReleaseReconciliationResult(
                False,
                "q4_table_lacks_explicit_3m_header",
                "quarantined",
                None,
                None,
                None,
                xbrl_orig_prior_usd,
                False,
                None,
                None,
                None,
            )

    def _compute_recast(cur_v: float, pri_v: float) -> tuple[float, bool, float | None, float | None]:
        yoy_v = round(100.0 * (cur_v - pri_v) / pri_v, 4)
        is_rec = False
        wedge_v: float | None = None
        orig_yoy: float | None = None
        if xbrl_orig_prior_usd is not None and xbrl_orig_prior_usd > 0:
            orig_yoy = round(100.0 * (cur_v - xbrl_orig_prior_usd) / xbrl_orig_prior_usd, 4)
            wedge_v = round(yoy_v - orig_yoy, 4)
            if 100.0 * abs(pri_v - xbrl_orig_prior_usd) / xbrl_orig_prior_usd > recast_flag_threshold_pct:
                is_rec = True
        return yoy_v, is_rec, wedge_v, orig_yoy

    if has_clean_ex99:
        assert ex99_current_usd is not None and ex99_prior_usd is not None
        ex99_yoy, is_rec, wedge_v, orig_yoy_v = _compute_recast(ex99_current_usd, ex99_prior_usd)

        if xbrl_current_usd is not None and xbrl_current_usd > 0:
            d_diff_pct = round(100.0 * abs(ex99_current_usd - xbrl_current_usd) / xbrl_current_usd, 4)
            y_diff_pp = round(abs(ex99_yoy - xbrl_yoy_pp), 4) if xbrl_yoy_pp is not None else None

            if d_diff_pct <= max_dollar_diff_pct and (y_diff_pp is None or y_diff_pp <= max_yoy_diff_pp):
                return FirstReleaseReconciliationResult(
                    True,
                    None,
                    "ex99_reconciled_with_xbrl",
                    ex99_current_usd,
                    ex99_prior_usd,
                    ex99_yoy,
                    xbrl_orig_prior_usd,
                    is_rec,
                    wedge_v,
                    d_diff_pct,
                    y_diff_pp,
                    orig_yoy_v,
                )

            # If Q4 XBRL was derived via FY - 9M_YTD and has discontinued ops (or recast prior year),
            # FY (10-K) and 9M (Q3 10-Q) sit on misaligned bases while EX-99 3M table is same-basis!
            if xbrl_derivation == "derived_fy_minus_9m_ytd" and (xbrl_has_discontinued_ops or is_rec):
                return FirstReleaseReconciliationResult(
                    True,
                    None,
                    "ex99_3m_authoritative_q4_disc_ops",
                    ex99_current_usd,
                    ex99_prior_usd,
                    ex99_yoy,
                    xbrl_orig_prior_usd,
                    True,
                    wedge_v,
                    d_diff_pct,
                    y_diff_pp,
                    orig_yoy_v,
                )

            return FirstReleaseReconciliationResult(
                False,
                f"unreconciled_ex99_vs_xbrl_dollar_{d_diff_pct:.2f}pct_yoy_{(y_diff_pp or 0.0):.2f}pp",
                "quarantined",
                None,
                None,
                None,
                xbrl_orig_prior_usd,
                is_rec,
                wedge_v,
                d_diff_pct,
                y_diff_pp,
                orig_yoy_v,
            )

        return FirstReleaseReconciliationResult(
            True,
            None,
            "ex99_3m_authoritative",
            ex99_current_usd,
            ex99_prior_usd,
            ex99_yoy,
            xbrl_orig_prior_usd,
            is_rec,
            wedge_v,
            None,
            None,
            orig_yoy_v,
        )

    # Fallback when EX-99 table is unavailable: in V2 (`require_q4_3m_table=True`), Q4 requires a
    # separate 3-month comparative table and NEVER falls back to `FY - 9M_YTD` XBRL subtraction.
    if require_q4_3m_table and xbrl_derivation == "derived_fy_minus_9m_ytd":
        q4_reason = (
            "q4_disc_ops_fy_minus_9m_without_ex99_3m_table"
            if xbrl_has_discontinued_ops
            else "q4_requires_separate_3m_table_got_fy_minus_9m"
        )
        return FirstReleaseReconciliationResult(
            False,
            q4_reason,
            "quarantined",
            None,
            None,
            None,
            xbrl_orig_prior_usd,
            False,
            None,
            None,
            None,
            None,
        )

    if (
        xbrl_current_usd is not None
        and xbrl_current_usd > 0
        and xbrl_prior_usd is not None
        and xbrl_prior_usd > 0
    ):
        x_yoy, is_rec, wedge_v, orig_yoy_v = _compute_recast(xbrl_current_usd, xbrl_prior_usd)
        return FirstReleaseReconciliationResult(
            True,
            None,
            "xbrl_same_accession",
            xbrl_current_usd,
            xbrl_prior_usd,
            x_yoy,
            xbrl_orig_prior_usd,
            is_rec,
            wedge_v,
            None,
            None,
            orig_yoy_v,
        )

    return FirstReleaseReconciliationResult(
        False,
        "missing_consolidated_3m_revenue",
        "quarantined",
        None,
        None,
        None,
        xbrl_orig_prior_usd,
        False,
        None,
        None,
        None,
    )
