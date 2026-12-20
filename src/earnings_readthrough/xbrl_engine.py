"""As-First-Reported Point-in-Time XBRL Consolidated Quarterly Revenue Engine.

Addresses four empirical SEC `companyfacts` pitfalls:
  1. Never reads the SEC `"frame"` attribute (which attaches to later comparative filings
     and leaks discontinued-operations restatements).
  2. Applies `filed <= as_of_date` strictly and selects `argmin(filed)` per (start, end)
     period to lock first-reported numbers.
  3. Handles the 2018 ASC 606 US-GAAP concept break via a deterministic concept waterfall,
     preferring comparative prior-year values reported inside the *same* original filing
     accession (`accn`) so YoY growth is measured on an identical accounting basis.
  4. Derives standalone Q4 3-month revenue via `FY (350-380d) - Q3_9M_YTD (255-290d)`
     with exact fiscal-year `start` alignment when 10-K filings omit a 3-month Q4 fact.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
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


def _is_original_form(form: str) -> int:
    """Sort helper: prefer original 10-Q / 10-K (0) over amended /A (1) on identical filing date."""
    return 1 if form.endswith("/A") else 0


def extract_quarterly_revenues(
    companyfacts: dict[str, Any],
    as_of_date: date | None = None,
    concepts_priority: tuple[str, ...] = DEFAULT_REVENUE_CONCEPTS,
    q_duration: tuple[int, int] = (75, 105),
    q_retail_16wk: tuple[int, int] = (106, 118),
    q3_ytd_duration: tuple[int, int] = (255, 290),
    fy_duration: tuple[int, int] = (350, 380),
) -> list[QuarterlyRevenueRecord]:
    """Extract point-in-time as-first-reported quarterly consolidated revenues and YoY growth."""
    us_gaap = companyfacts.get("facts", {}).get("us-gaap", {})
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

    # Index facts by accession for same-filing comparative prior-year lookup
    by_accn_concept: dict[tuple[str, str], list[RawSpanFact]] = {}
    for f in raw_facts:
        by_accn_concept.setdefault((f.accn, f.concept), []).append(f)

    # Group by (start, end) and select argmin(filed), breaking ties by original form then concept_rank
    earliest_by_span: dict[tuple[date, date], RawSpanFact] = {}
    for f in sorted(raw_facts, key=lambda x: (x.filed, _is_original_form(x.form), x.concept_rank)):
        key = (f.start, f.end)
        if key not in earliest_by_span:
            earliest_by_span[key] = f

    # Separate standalone quarterly spans, 9-month YTD spans, and full-year FY spans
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

    # Build initial quarterly map keyed by period_end
    quarter_records: dict[date, QuarterlyRevenueRecord] = {}
    for end_d, (f, deriv) in q_spans.items():
        fp_hint = f.fp if f.fp in {"Q1", "Q2", "Q3", "Q4"} else "Q?"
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
        )

    # Derive missing Q4 standalone quarters via FY (12M) - Q3 (9M YTD) sharing identical FY start
    # Also store FY -> Q3_YTD pairings for same-basis comparative Q4 YoY computation
    derived_q4_meta: dict[date, tuple[RawSpanFact, RawSpanFact]] = {}
    for fy in sorted(fy_spans, key=lambda x: (x.end, x.filed)):
        if fy.end in quarter_records:
            continue
        candidates_9m = ytd9_by_start.get(fy.start, [])
        if not candidates_9m:
            continue
        # Pick earliest-filed 9M YTD whose end precedes FY.end by 75..118 days
        valid_9m = [
            y for y in candidates_9m if q_duration[0] <= (fy.end - y.end).days <= q_retail_16wk[1]
        ]
        if not valid_9m:
            continue
        valid_9m.sort(key=lambda x: (x.filed, abs(x.concept_rank - fy.concept_rank)))
        y9 = valid_9m[0]
        q4_start = y9.end  # Approximate boundary; exact Q4 days = (fy.end - y9.end).days
        q4_days = (fy.end - y9.end).days
        q4_val = fy.val - y9.val
        if q4_val <= 0:
            continue
        eff_filed = max(fy.filed, y9.filed)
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
        )
        derived_q4_meta[fy.end] = (fy, y9)

    # Second pass: resolve prior-year comparative revenue & YoY growth (pp)
    sorted_ends = sorted(quarter_records.keys())
    final_records: list[QuarterlyRevenueRecord] = []

    for end_d in sorted_ends:
        rec = quarter_records[end_d]
        prior_val: float | None = None
        prior_basis: str | None = None

        if rec.derivation in {"standalone_3m", "retail_16wk"}:
            # 1) Look inside the exact same original filing accession for the comparative prior-year 3M span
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
            # Look inside the FY 10-K accession for comparative prior FY, and Q3 10-Q accession for comparative prior 9M YTD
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
            if fy_comps and y9_comps and fy_comps[0].start == y9_comps[0].start:
                cand_q4_prior = fy_comps[0].val - y9_comps[0].val
                if cand_q4_prior > 0:
                    prior_val = cand_q4_prior
                    prior_basis = "same_accession_comparative"

        # 2) Fallback: match prior-year quarter from as-first-reported historical series (strictly filed <= rec.first_filed_date)
        if prior_val is None:
            hist_candidates = [
                quarter_records[pe]
                for pe in sorted_ends
                if 350 <= (rec.period_end - pe).days <= 378
                and quarter_records[pe].first_filed_date <= rec.first_filed_date
                and quarter_records[pe].revenue_usd > 0
            ]
            if hist_candidates:
                hist_candidates.sort(key=lambda r: abs((rec.period_end - r.period_end).days - 365))
                prior_val = hist_candidates[0].revenue_usd
                prior_basis = "prior_year_first_reported"

        yoy_pp = None
        if prior_val is not None and prior_val > 0:
            yoy_pp = round(100.0 * (rec.revenue_usd - prior_val) / prior_val, 4)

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
            )
        )

    return final_records
