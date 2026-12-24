"""Evidence-Grounded Multi-Label Attribution Schema V2 (`D, C, F` + Scoped `Other`).

Implements the attribution taxonomy from `Learning to Read Across Firms`:
  - `D` (`D_shared_demand`): Explicit end-market or customer-group demand shift tied to sales.
  - `C` (`C_competition`): Explicit market-share gain/loss, customer displacement, or rival switch.
  - `F` (`F_firm_specific`): Company-specific outage, integration, launch timing, recall, or single
    named contract without displacement evidence.
  - `Other / Unclear`: Channel/dealer inventory without end-market evidence, FX, M&A accounting
    bridges, mix, or unexplained pricing — keeping `no_driver_evidence` strictly distinct from
    `document_missing_or_corrupt`.

Crucial Accounting-Language Safeguards:
  1. Codes each window's `driver_direction` (-1, 0, +1) SEPARATELY from headline sales growth.
  2. Distinguishes **concordant** drivers (whose direction explains the headline sales move) from
     **offsetting** drivers (`driver_direction * sign(headline_yoy_pp) < 0`, e.g., Caterpillar Q3
     2019 rising end-user demand amid declining sales) so an offsetting demand passage never
     amplifies a negative inventory miss in the wrong direction!
  3. Preserves exact untouched character offsets `[char_start, char_end]` into `prose_narrative`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

CORE_V2_LABELS: tuple[str, ...] = (
    "D_shared_demand",
    "C_competition",
    "F_firm_specific",
)


@dataclass(frozen=True)
class EvidenceWindow:
    window_id: str
    center_sent_idx: int
    char_start: int
    char_end: int
    window_char_start: int
    window_char_end: int
    center_sentence: str
    context_window_text: str
    neutered_window_text: str
    period_scope: str  # "current_quarter" | "ytd_or_full_year" | "forward_outlook" | "legal_boilerplate"
    metric_scope: str  # "consolidated_sales" | "segment_sales" | "adjusted_or_organic_sales" | "non_sales"
    is_eligible_sales_window: bool
    exclusion_reason: str | None = None


@dataclass(frozen=True)
class WindowAttributionScore:
    window_id: str
    char_start: int
    char_end: int
    verbatim_span: str
    metric_scope: str
    D_prob: float
    C_prob: float
    F_prob: float
    D_dir: int  # -1, 0, +1
    C_dir: int
    F_dir: int
    has_channel_inventory: bool = False
    has_fx_or_inorganic: bool = False
    has_supply_constraint: bool = False


@dataclass(frozen=True)
class ReleaseAttributionV2:
    cik: str
    accession_number: str
    # Concordant passing scores in [0, 1] used for `A` and `G` (`s * D`, `s * C`)
    D_score: float
    C_score: float
    F_score: float
    # Raw max passing scores regardless of headline concordance
    D_raw_max: float
    C_raw_max: float
    F_raw_max: float
    # Winning window driver directions (-1, 0, +1)
    D_dir: int
    C_dir: int
    F_dir: int
    # Offsetting & scope metadata
    has_offsetting_driver: int
    offsetting_D_score: float
    offsetting_F_score: float
    has_mixed_segment_scope: int
    has_adjusted_basis_attribution: int
    has_any_driver_evidence: int
    no_driver_evidence_distinct_from_error: int
    document_missing_or_corrupt: int
    total_narrative_sentences: int
    eligible_sales_windows_count: int
    # Diagnostic `Other` sub-flags
    has_channel_inventory: int = 0
    has_fx_or_inorganic: int = 0
    has_supply_constraint: int = 0
    # Verbatim evidence spans & exact character offsets into untouched `prose_narrative`
    D_span_text: str = ""
    D_char_range: tuple[int, int] = (0, 0)
    C_span_text: str = ""
    C_char_range: tuple[int, int] = (0, 0)
    F_span_text: str = ""
    F_char_range: tuple[int, int] = (0, 0)

    def to_flat_dict(self, prefix: str = "") -> dict[str, Any]:
        raw = asdict(self)
        out: dict[str, Any] = {}
        for k, v in raw.items():
            key = f"{prefix}{k}" if prefix else k
            if isinstance(v, tuple):
                out[f"{key}_start"] = int(v[0])
                out[f"{key}_end"] = int(v[1])
            else:
                out[key] = v
        return out


def aggregate_windows_to_release_v2(
    *,
    cik: str,
    accession_number: str,
    all_windows: list[EvidenceWindow],
    scored_windows: list[WindowAttributionScore],
    thresholds: tuple[float, float, float] = (0.50, 0.50, 0.50),
    headline_yoy_growth_pp: float | None = None,
    document_missing: bool = False,
) -> ReleaseAttributionV2:
    """Aggregate window-level `D, C, F` probabilities to release level via max passing score,
    separating headline-concordant explanations from offsetting explanations!
    """
    if document_missing:
        return ReleaseAttributionV2(
            cik=cik,
            accession_number=accession_number,
            D_score=0.0,
            C_score=0.0,
            F_score=0.0,
            D_raw_max=0.0,
            C_raw_max=0.0,
            F_raw_max=0.0,
            D_dir=0,
            C_dir=0,
            F_dir=0,
            has_offsetting_driver=0,
            offsetting_D_score=0.0,
            offsetting_F_score=0.0,
            has_mixed_segment_scope=0,
            has_adjusted_basis_attribution=0,
            has_any_driver_evidence=0,
            no_driver_evidence_distinct_from_error=0,
            document_missing_or_corrupt=1,
            total_narrative_sentences=0,
            eligible_sales_windows_count=0,
        )

    tau_d, tau_c, tau_f = thresholds
    headline_sign = 0
    if headline_yoy_growth_pp is not None and abs(headline_yoy_growth_pp) >= 0.05:
        headline_sign = 1 if headline_yoy_growth_pp > 0 else -1

    d_conc, c_conc, f_conc = 0.0, 0.0, 0.0
    d_raw, c_raw, f_raw = 0.0, 0.0, 0.0
    d_dir, c_dir, f_dir = 0, 0, 0
    off_d, off_f = 0.0, 0.0
    has_offset = 0
    d_span, c_span, f_span = "", "", ""
    d_rng, c_rng, f_rng = (0, 0), (0, 0), (0, 0)
    seg_dirs: set[int] = set()
    has_adj_attr = 0
    has_inv, has_fx, has_sup = 0, 0, 0

    for sw in scored_windows:
        if sw.has_channel_inventory:
            has_inv = 1
        if sw.has_fx_or_inorganic:
            has_fx = 1
        if sw.has_supply_constraint:
            has_sup = 1

        # 1. Shared Demand (D)
        if sw.D_prob >= tau_d:
            if sw.metric_scope == "adjusted_or_organic_sales":
                has_adj_attr = 1
            if sw.metric_scope == "segment_sales" and sw.D_dir != 0:
                seg_dirs.add(sw.D_dir)
            if sw.D_prob > d_raw:
                d_raw = sw.D_prob
            is_opposing = (headline_sign != 0 and sw.D_dir != 0 and sw.D_dir * headline_sign < 0)
            if is_opposing:
                has_offset = 1
                off_d = max(off_d, sw.D_prob)
            else:
                if sw.D_prob > d_conc:
                    d_conc = sw.D_prob
                    d_dir = sw.D_dir
                    d_span = sw.verbatim_span
                    d_rng = (sw.char_start, sw.char_end)
            if not d_span:
                d_span = sw.verbatim_span
                d_rng = (sw.char_start, sw.char_end)
                if d_dir == 0:
                    d_dir = sw.D_dir

        # 2. Competition (C)
        if sw.C_prob >= tau_c:
            if sw.metric_scope == "adjusted_or_organic_sales":
                has_adj_attr = 1
            if sw.metric_scope == "segment_sales" and sw.C_dir != 0:
                seg_dirs.add(sw.C_dir)
            if sw.C_prob > c_raw:
                c_raw = sw.C_prob
            is_opposing = (headline_sign != 0 and sw.C_dir != 0 and sw.C_dir * headline_sign < 0)
            if is_opposing:
                has_offset = 1
            else:
                if sw.C_prob > c_conc:
                    c_conc = sw.C_prob
                    c_dir = sw.C_dir
                    c_span = sw.verbatim_span
                    c_rng = (sw.char_start, sw.char_end)
            if not c_span:
                c_span = sw.verbatim_span
                c_rng = (sw.char_start, sw.char_end)
                if c_dir == 0:
                    c_dir = sw.C_dir

        # 3. Firm-Specific (F)
        if sw.F_prob >= tau_f:
            if sw.metric_scope == "adjusted_or_organic_sales":
                has_adj_attr = 1
            if sw.F_prob > f_raw:
                f_raw = sw.F_prob
            is_opposing = (headline_sign != 0 and sw.F_dir != 0 and sw.F_dir * headline_sign < 0)
            if is_opposing:
                has_offset = 1
                off_f = max(off_f, sw.F_prob)
            else:
                if sw.F_prob > f_conc:
                    f_conc = sw.F_prob
                    f_dir = sw.F_dir
                    f_span = sw.verbatim_span
                    f_rng = (sw.char_start, sw.char_end)
            if not f_span:
                f_span = sw.verbatim_span
                f_rng = (sw.char_start, sw.char_end)
                if f_dir == 0:
                    f_dir = sw.F_dir

    has_mixed_seg = int(len(seg_dirs) >= 2 or (d_raw >= tau_d and c_raw >= tau_c))
    any_ev = int(d_raw >= tau_d or c_raw >= tau_c or f_raw >= tau_f)
    elig_cnt = sum(1 for w in all_windows if w.is_eligible_sales_window)
    tot_sents = len(all_windows)
    no_ev_distinct = int(tot_sents > 0 and any_ev == 0)

    return ReleaseAttributionV2(
        cik=cik,
        accession_number=accession_number,
        D_score=round(d_conc, 5),
        C_score=round(c_conc, 5),
        F_score=round(f_conc, 5),
        D_raw_max=round(d_raw, 5),
        C_raw_max=round(c_raw, 5),
        F_raw_max=round(f_raw, 5),
        D_dir=d_dir,
        C_dir=c_dir,
        F_dir=f_dir,
        has_offsetting_driver=has_offset,
        offsetting_D_score=round(off_d, 5),
        offsetting_F_score=round(off_f, 5),
        has_mixed_segment_scope=has_mixed_seg,
        has_adjusted_basis_attribution=has_adj_attr,
        has_any_driver_evidence=any_ev,
        no_driver_evidence_distinct_from_error=no_ev_distinct,
        document_missing_or_corrupt=0,
        total_narrative_sentences=tot_sents,
        eligible_sales_windows_count=elig_cnt,
        has_channel_inventory=has_inv,
        has_fx_or_inorganic=has_fx,
        has_supply_constraint=has_sup,
        D_span_text=d_span,
        D_char_range=d_rng,
        C_span_text=c_span,
        C_char_range=c_rng,
        F_span_text=f_span,
        F_char_range=f_rng,
    )
