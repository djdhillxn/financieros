"""The forecast rows: who is forecast, when, from which peers, and why any row was dropped.

Three clocks decide when a forecast is made:
  first_peer_plus_1bd  At the end of the business day after the first of five fixed peers reports. The peers
                       and the baseline (last quarter's growth) are fixed at quarter end. If that first
                       release cannot be read the row is dropped; the next peer never takes its place.
  pre_target_3d        Three days before the target reports, from every similar company out by then. Other
                       gaps than three days give the event-time curve.
  first_peer_plus_1d   One calendar day after the first similar company reports.

Every candidate ends as `eligible` or with one reason for its exclusion, and the counts must add up.
"""

from bisect import bisect_left, bisect_right
import calendar
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from datetime import date, timedelta
import json
import math
import statistics

from earnings_readthrough.clock import (
    EarningsReleaseTimestamps, compute_effective_edgar_dissemination_date,
    compute_forecast_cutoff_from_peer_et, compute_peer_dissemination_date_et, end_of_day_et,
    evaluate_peer_target_clock, parse_edgar_acceptance_et, resolve_target_earliest_reveal,
)
from earnings_readthrough.peers import (
    PointInTimeGraphSnapshot, TargetGraphStats, build_pit_competitor_graph, extract_active_10k_fingerprint,
)
from earnings_readthrough.revenue import reconcile_first_release_and_xbrl
from earnings_readthrough.universe import deduplicate_corporate_family_rows


# ------------------------------------------------------------------------------------------------------------
# Why each row was kept or dropped
# ------------------------------------------------------------------------------------------------------------

ORDERED_ATTRITION_STAGES = (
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

    def to_dict(self):
        return asdict(self)


def invalidate_retroactive_target_leak(
    row, newly_surfaced_reveal_et, cutoff_et, note="earlier_target_release_surfaced"
):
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


def summarize_cohort_flow_table(rows, stage01_pre_panel_drops=None):
    """Compile Table 1 cohort waterfall counts and verify conservation of candidates."""
    dicts = [r.to_dict() if isinstance(r, CandidateAttritionRow) else dict(r) for r in rows]
    pre_panel_total = 0
    stage_counts = Counter()
    reason_counts = Counter()
    if stage01_pre_panel_drops:
        for reason_key, cnt_raw in stage01_pre_panel_drops.items():
            cnt = int(cnt_raw or 0)
            if cnt > 0:
                pre_panel_total += cnt
                stage_counts["01_universe_and_calendar_screen"] += cnt
                reason_counts[f"01_universe_and_calendar_screen:{reason_key}"] += cnt

    total_initial = pre_panel_total + len(dicts)
    eligible_by_split = Counter()
    eligible_by_sic2 = Counter()
    distinct_targets_eligible = set()
    distinct_sources_eligible = set()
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
    waterfall = []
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


# ------------------------------------------------------------------------------------------------------------
# Forecast rows
# ------------------------------------------------------------------------------------------------------------

EMBEDDING_KEYS_EXCLUDED_FROM_EDGES = frozenset({"release_embedding", "driver_span_embedding"})


@dataclass(frozen=True)
class AssembledPanel:
    """Flat Parquet-ready relational representation of an assembled point-in-time panel."""

    clock_mode: str
    tau_offset_days: int | None
    allow_staggered_bellwethers: bool
    target_rows: list
    peer_edges: list
    graph_diagnostics: dict
    attrition_ledger: list = field(default_factory=list)
    cohort_flow_summary: dict = field(default_factory=dict)


def canonical_calendar_quarter_cutoff(period_end):
    """Map an eligible fiscal `period_end` to `min(period_end, canonical_calendar_quarter_end)`."""
    anchor = period_end - timedelta(days=6)
    q_num = (anchor.month - 1) // 3 + 1
    q_end_md = {1: (3, 31), 2: (6, 30), 3: (9, 30), 4: (12, 31)}[q_num]
    cal_q_end = date(anchor.year, q_end_md[0], q_end_md[1])
    return period_end if period_end <= cal_q_end else cal_q_end


def monthly_pit_graph_cutoff(period_end):
    """Map any fiscal `period_end` to a shared V1 monthly 10-K graph cutoff strictly `<= period_end`."""
    last_dom = calendar.monthrange(period_end.year, period_end.month)[1]
    if period_end.day == last_dom:
        return period_end
    if period_end.day >= 25:
        return date(period_end.year, period_end.month, 25)
    return period_end - timedelta(days=period_end.day)


def _parse_opt_date(val):
    if val is None or val == "" or (isinstance(val, float) and math.isnan(val)):
        return None
    return date.fromisoformat(str(val)[:10])


def _parse_opt_dt_et(val, fallback_d=None):
    if val is None or val == "" or (isinstance(val, float) and math.isnan(val)):
        return None
    return parse_edgar_acceptance_et(str(val), fallback_d)


def _is_nan_or_none(val):
    return val is None or (isinstance(val, float) and math.isnan(val))


def precompute_monthly_pit_graphs(
    universe_rows,
    item1_rows,
    cfg,
    use_scipy_if_available=True,
    *,
    excluded_duplicate_ciks=None,
    dereg_date_by_cik=None,
    family_ciks_by_cik=None,
):
    """Build monthly OpenTNIC-PIT graph snapshots for all unique cutoffs, deduplicating unchanged 10-K sets."""
    eff_dup_ciks = set(excluded_duplicate_ciks or ())
    eff_dereg_by_cik = dict(dereg_date_by_cik or {})
    eff_family_ciks = {k: set(v) for k, v in (family_ciks_by_cik or {}).items()}

    pre_active_u = []
    for raw_u in universe_rows:
        u_cik = str(raw_u["cik"])
        parent_pre = raw_u.get("corporate_family_duplicate_of_cik") or raw_u.get("duplicate_of_cik")
        if parent_pre is not None and str(parent_pre).strip() and not _is_nan_or_none(parent_pre):
            par_cik = str(parent_pre).strip()
            eff_dup_ciks.add(u_cik)
            eff_family_ciks.setdefault(par_cik, set()).add(u_cik)
            eff_family_ciks.setdefault(u_cik, set()).add(par_cik)
        else:
            pre_active_u.append(raw_u)

    if excluded_duplicate_ciks is None and cfg.universe.deduplicate_corporate_families and pre_active_u:
        _, auto_dups = deduplicate_corporate_family_rows(pre_active_u)
        for dup_u in auto_dups:
            d_cik = str(dup_u["cik"])
            p_cik = str(dup_u.get("corporate_family_duplicate_of_cik") or dup_u.get("duplicate_of_cik") or "")
            eff_dup_ciks.add(d_cik)
            if p_cik:
                eff_family_ciks.setdefault(p_cik, set()).add(d_cik)
                eff_family_ciks.setdefault(d_cik, set()).add(p_cik)

    base_sic_by_cik = {}
    sic_timeline_by_cik = {}
    unique_cutoffs = set()
    for u in universe_rows:
        cik_u = str(u["cik"])
        sic_u = int(u["sic"])
        pe_str = str(u["period_end"])[:10]
        pe = date.fromisoformat(pe_str)
        base_sic_by_cik.setdefault(cik_u, sic_u)
        sic_timeline_by_cik.setdefault(cik_u, []).append((pe_str, sic_u))
        dd = _parse_opt_date(u.get("terminal_deregistration_date") or u.get("deregistration_date_pit"))
        if dd is not None:
            prev_dd = eff_dereg_by_cik.get(cik_u)
            if prev_dd is None or dd < prev_dd:
                eff_dereg_by_cik[cik_u] = dd
        unique_cutoffs.add(monthly_pit_graph_cutoff(pe))
        unique_cutoffs.add(canonical_calendar_quarter_cutoff(pe))

    for tl in sic_timeline_by_cik.values():
        tl.sort(key=lambda x: x[0])

    item1_sic_timeline_by_cik = {}
    for i_row in item1_rows:
        i_cik = str(i_row.get("cik") or "")
        i_fdate = str(i_row.get("filing_date") or "")[:10]
        raw_cov_sic = i_row.get("cover_page_sic") or i_row.get("sic") or 0
        try:
            cov_sic = int(raw_cov_sic) if raw_cov_sic else 0
        except (TypeError, ValueError):
            cov_sic = 0
        if i_cik and i_fdate and cov_sic > 0:
            if i_cik not in base_sic_by_cik:
                base_sic_by_cik[i_cik] = cov_sic
            item1_sic_timeline_by_cik.setdefault(i_cik, []).append((i_fdate, cov_sic))
    for itl in item1_sic_timeline_by_cik.values():
        itl.sort(key=lambda x: x[0])

    max_age = cfg.graph.max_10k_age_days
    ngram_max = cfg.graph.ngram_max
    peer_scope = cfg.graph.peer_sic_scope
    anon_names = cfg.graph.anonymize_names_and_tickers
    min_cos = cfg.graph.min_raw_cosine
    min_shared = cfg.graph.min_shared_terms

    graph_by_cutoff_iso = {}
    snap_by_fingerprint = {}

    for cutoff in sorted(unique_cutoffs):
        c_iso = cutoff.isoformat()
        min_iso = (cutoff - timedelta(days=max_age)).isoformat() if max_age is not None else "0000-01-01"
        excluded_at_cutoff = set(eff_dup_ciks) | {
            c for c, dd in eff_dereg_by_cik.items() if dd <= cutoff
        }

        sic_at_cutoff = dict(base_sic_by_cik)
        for cik_s, tl in sic_timeline_by_cik.items():
            known_sics = [s_val for pe_s, s_val in tl if pe_s <= c_iso]
            sic_at_cutoff[cik_s] = known_sics[-1] if known_sics else tl[0][1]
        for cik_s, itl in item1_sic_timeline_by_cik.items():
            active_cov = [s_val for fd_s, s_val in itl if min_iso <= fd_s <= c_iso]
            if active_cov:
                sic_at_cutoff[cik_s] = active_cov[-1]

        fp = extract_active_10k_fingerprint(
            item1_rows,
            cutoff,
            max_10k_age_days=max_age,
            excluded_ciks=excluded_at_cutoff,
        )
        sic_fp = tuple((c, sic_at_cutoff.get(c, 0)) for c, _ in fp)
        cache_key = (fp, sic_fp)
        cached = snap_by_fingerprint.get(cache_key)
        if cached is not None:
            graph_by_cutoff_iso[c_iso] = PointInTimeGraphSnapshot(
                as_of_date=c_iso,
                active_firms=cached.active_firms,
                sic3_pair_density=cached.sic3_pair_density,
                similarity_threshold=cached.similarity_threshold,
                peers_by_target=cached.peers_by_target,
                stats_by_target=cached.stats_by_target,
                backend_used=f"reused_{cached.backend_used}",
            )
            continue

        snap = build_pit_competitor_graph(
            item1_rows=item1_rows,
            sic_by_cik=sic_at_cutoff,
            as_of_date=cutoff,
            top_k=cfg.graph.top_k_peers,
            use_scipy_if_available=use_scipy_if_available,
            max_10k_age_days=max_age,
            ngram_max=ngram_max,
            peer_sic_scope=peer_scope,
            anonymize_names=anon_names,
            excluded_ciks=excluded_at_cutoff,
            family_ciks_by_cik=eff_family_ciks,
            min_raw_cosine=min_cos,
            min_shared_terms=min_shared,
        )
        snap_by_fingerprint[cache_key] = snap
        graph_by_cutoff_iso[c_iso] = snap

    return graph_by_cutoff_iso


def rehydrate_panel_rows_from_tables(target_rows, peer_edges):
    """Join flat `target_rows` and `peer_edges` into lightweight scalar `announced_peers` rows."""
    edges_by_row_id = {}
    for edge in peer_edges:
        rid = str(edge["row_id"])
        clean_edge = {k: v for k, v in edge.items() if k not in {"row_id", "target_idx"}}
        edges_by_row_id.setdefault(rid, []).append(clean_edge)

    out = []
    for trow in target_rows:
        rc = dict(trow)
        rc["announced_peers"] = edges_by_row_id.get(str(trow["row_id"]), [])
        out.append(rc)
    return out


def flatten_panel_rows_to_tables(panel_rows):
    """Split row-view panel into flat Parquet-native `(target_rows, peer_edges)`, stripping any embeddings."""
    target_rows = []
    peer_edges = []

    for idx, r in enumerate(panel_rows):
        rid = str(r.get("row_id") or f"{r['cik']}_{r['period_end']}_{idx}")
        t_idx = int(r.get("target_idx", idx))
        t_flat = {k: v for k, v in r.items() if k != "announced_peers"}
        t_flat["row_id"] = rid
        t_flat["target_idx"] = t_idx
        target_rows.append(t_flat)

        for p in r.get("announced_peers") or []:
            e_flat = {
                "row_id": rid,
                "target_idx": t_idx,
                **{k: v for k, v in p.items() if k not in EMBEDDING_KEYS_EXCLUDED_FROM_EDGES},
            }
            peer_edges.append(e_flat)

    return target_rows, peer_edges


def _resolve_firm_quarter_8k_and_outcome(u, releases_by_accn, cfg, consumed_full_release_accns=None):
    """Screen all post-quarter candidate 8-Ks (skipping call notices, prior-quarter filings,
    and 8-K/A hijacks while logging prelim/Reg-FD reveal dates) and reconcile against XBRL.
    """
    cik = str(u["cik"])
    pe_str = str(u["period_end"])[:10]
    pe = date.fromisoformat(pe_str)

    cand_accns = []
    raw_cand_json = u.get("candidate_8k_accessions_json")
    if raw_cand_json and isinstance(raw_cand_json, str):
        try:
            cand_accns = [str(x) for x in json.loads(raw_cand_json) if x]
        except json.JSONDecodeError:
            cand_accns = []
    main_acc8 = str(u["eight_k_accession"]) if u.get("eight_k_accession") else None
    if main_acc8 and main_acc8 not in cand_accns:
        cand_accns.append(main_acc8)

    selected_rel = None
    selected_acc8 = main_acc8
    prelim_d = _parse_opt_date(u.get("prelim_8k_date"))
    other_pre_d = None

    non202_full_fallback = None
    amendment_fallback = None
    other_202_fallback = None

    if selected_acc8 and consumed_full_release_accns is not None and selected_acc8 in consumed_full_release_accns:
        selected_acc8 = None

    for acc_c in cand_accns:
        if consumed_full_release_accns is not None and acc_c in consumed_full_release_accns:
            if selected_acc8 == acc_c:
                selected_acc8 = None
            continue
        rel_c = releases_by_accn.get(acc_c)
        if rel_c is None:
            continue

        hint_pe = _parse_opt_date(rel_c.get("reported_period_end_hint"))
        rdate_c = _parse_opt_date(rel_c.get("report_date"))
        # Block delayed q-1 releases or prior-period restatements whose period anchor belongs to another quarter
        if hint_pe is not None and abs((hint_pe - pe).days) > 35:
            if selected_acc8 == acc_c:
                selected_acc8 = None
            continue
        if hint_pe is None and rdate_c is not None and rdate_c < pe - timedelta(days=20):
            if selected_acc8 == acc_c:
                selected_acc8 = None
            continue

        rkind = str(rel_c.get("release_kind") or "full_results_release")
        form_c = str(rel_c.get("form") or "8-K").upper()
        items_c = str(rel_c.get("items") or "2.02")
        has_202 = ("2.02" in items_c)
        fdt_c = _parse_opt_date(rel_c.get("filing_date"))

        if rkind == "call_notice_or_schedule":
            # A call schedule notice (e.g., Terex Oct 21) is neither a results release nor a revenue reveal!
            if selected_acc8 == acc_c:
                selected_acc8 = None
            continue

        if rkind == "preliminary_results":
            if fdt_c and fdt_c > pe and (prelim_d is None or fdt_c < prelim_d):
                prelim_d = fdt_c
            if selected_acc8 == acc_c:
                selected_acc8 = None
            continue

        if rkind == "full_results_release":
            if form_c == "8-K/A":
                if fdt_c and fdt_c > pe and (hint_pe is None or abs((hint_pe - pe).days) <= 20):
                    if other_pre_d is None or fdt_c < other_pre_d:
                        other_pre_d = fdt_c
                if hint_pe is not None and abs((hint_pe - pe).days) <= 20 and amendment_fallback is None:
                    amendment_fallback = (acc_c, rel_c)
                if selected_acc8 == acc_c:
                    selected_acc8 = None
                continue
            if not has_202:
                # Item 7.01 / 8.01 financial tables protect target silence and only serve as primary release
                # if no Item 2.02 full release exists AND period-end hint explicitly matches quarter `pe`.
                if fdt_c and fdt_c > pe and (other_pre_d is None or fdt_c < other_pre_d):
                    other_pre_d = fdt_c
                if hint_pe is not None and abs((hint_pe - pe).days) <= 20 and non202_full_fallback is None:
                    non202_full_fallback = (acc_c, rel_c)
                if selected_acc8 == acc_c:
                    selected_acc8 = None
                continue

            selected_rel = rel_c
            selected_acc8 = acc_c
            break

        # Non-table Item 2.02 8-K (keep only as last-resort fallback if no full_results_release exists)
        if has_202 and form_c != "8-K/A" and other_202_fallback is None:
            other_202_fallback = (acc_c, rel_c)
        if selected_acc8 == acc_c:
            selected_acc8 = None

    if selected_rel is None:
        for fb in (non202_full_fallback, amendment_fallback, other_202_fallback):
            if fb is not None:
                selected_acc8, selected_rel = fb[0], fb[1]
                break

    if selected_rel is None and selected_acc8 is not None:
        # Unparsed accession (e.g., release_rows omitted in legacy timestamp-only tests): guard report_date
        rdate_u = _parse_opt_date(u.get("eight_k_report_date"))
        if rdate_u is not None and rdate_u < pe - timedelta(days=20):
            selected_acc8 = None

    if selected_acc8 is not None and consumed_full_release_accns is not None:
        if selected_rel is None or str(selected_rel.get("release_kind") or "full_results_release") == "full_results_release":
            consumed_full_release_accns.add(selected_acc8)

    if selected_rel is not None and selected_acc8 != main_acc8:
        fdate8 = _parse_opt_date(selected_rel.get("filing_date"))
        acc8_et = _parse_opt_dt_et(selected_rel.get("acceptance_et"), fdate8)
        rdate8 = _parse_opt_date(selected_rel.get("report_date"))
    elif selected_acc8 is not None:
        fdate8 = _parse_opt_date(u.get("eight_k_filing_date"))
        acc8_et = _parse_opt_dt_et(u.get("eight_k_acceptance_et"), fdate8)
        rdate8 = _parse_opt_date(u.get("eight_k_report_date"))
    else:
        fdate8 = None
        acc8_et = None
        rdate8 = None

    fdate10 = _parse_opt_date(u.get("ten_qk_filing_date"))
    acc10_et = _parse_opt_dt_et(u.get("ten_qk_acceptance_et"), fdate10)
    item202_d = _parse_opt_date(selected_rel.get("item202_issue_date")) if selected_rel else None
    ex99_d = _parse_opt_date(selected_rel.get("ex99_dateline_date")) if selected_rel else None

    ev_ts = EarningsReleaseTimestamps(
        cik=cik,
        ticker=str(u["ticker"]),
        period_end=pe,
        eight_k_accession=selected_acc8,
        eight_k_filing_date=fdate8,
        eight_k_acceptance_et=acc8_et,
        eight_k_report_date=rdate8,
        item202_issue_date=item202_d,
        ex99_dateline_date=ex99_d,
        prelim_8k_date=prelim_d,
        ten_qk_filing_date=fdate10,
        ten_qk_acceptance_et=acc10_et,
        other_8k_preannounce_date=other_pre_d,
    )

    ex99_cur = (
        float(selected_rel["ex99_table_revenue_usd"])
        if selected_rel and not _is_nan_or_none(selected_rel.get("ex99_table_revenue_usd"))
        else None
    )
    ex99_pri = (
        float(selected_rel["ex99_table_prior_usd"])
        if selected_rel and not _is_nan_or_none(selected_rel.get("ex99_table_prior_usd"))
        else None
    )
    # Backward compatibility for synthetic/legacy release dicts providing ex99_table_yoy_pp + ex99_table_revenue_usd without ex99_table_prior_usd
    if (
        ex99_pri is None
        and ex99_cur is not None
        and selected_rel
        and not _is_nan_or_none(selected_rel.get("ex99_table_yoy_pp"))
    ):
        g_tmp = float(selected_rel["ex99_table_yoy_pp"])
        if g_tmp > -99.0:
            ex99_pri = ex99_cur / (1.0 + g_tmp / 100.0)

    xbrl_cur = float(u["xbrl_revenue_usd"]) if not _is_nan_or_none(u.get("xbrl_revenue_usd")) else None
    xbrl_pri = float(u["xbrl_prior_year_usd"]) if not _is_nan_or_none(u.get("xbrl_prior_year_usd")) else None
    xbrl_yoy = float(u["xbrl_yoy_growth_pp"]) if not _is_nan_or_none(u.get("xbrl_yoy_growth_pp")) else None
    xbrl_orig_pri = (
        float(u["xbrl_orig_prior_year_usd"])
        if not _is_nan_or_none(u.get("xbrl_orig_prior_year_usd"))
        else xbrl_pri
    )

    rec_res = reconcile_first_release_and_xbrl(
        fiscal_quarter_hint=str(u.get("fiscal_quarter_hint") or "Q?"),
        ex99_current_usd=ex99_cur,
        ex99_prior_usd=ex99_pri,
        ex99_has_explicit_3m_header=bool(
            selected_rel.get("ex99_has_explicit_3m_header", True) if selected_rel else True
        ),
        ex99_quarantine_reason=(selected_rel.get("ex99_quarantine_reason") if selected_rel else None),
        xbrl_current_usd=xbrl_cur,
        xbrl_prior_usd=xbrl_pri,
        xbrl_yoy_pp=xbrl_yoy,
        xbrl_derivation=str(u.get("xbrl_derivation") or "standalone_3m"),
        xbrl_orig_prior_usd=xbrl_orig_pri,
        xbrl_has_discontinued_ops=bool(u.get("xbrl_has_discontinued_ops", False)),
        require_q4_3m_table=cfg.xbrl.require_q4_standalone_3m_table,
        max_dollar_diff_pct=cfg.xbrl.reconciliation_max_dollar_diff_pct,
        max_yoy_diff_pp=cfg.xbrl.reconciliation_max_yoy_diff_pp,
        recast_flag_threshold_pct=cfg.xbrl.recast_flag_threshold_pct,
    )

    return {
        "ts": ev_ts,
        "rel": selected_rel,
        "row": u,
        "reconciliation": rec_res,
    }


def assemble_point_in_time_panel_tables(
    universe_rows,
    release_rows,
    item1_rows,
    cfg,
    clock_mode="pre_target_3d",  # "first_peer_plus_1bd" | "pre_target_3d" | "first_peer_plus_1d"
    tau_offset_days=-3,
    allow_staggered_bellwethers=None,
    extra_lead_business_days=0,
    graph_cache=None,
    stage01_pre_panel_drops=None,
):
    """Assemble flat `(target_rows, peer_edges)` with full population-at-risk attrition logging."""
    if clock_mode not in {"first_peer_plus_1bd", "pre_target_3d", "first_peer_plus_1d"}:
        raise ValueError(f"Unknown clock_mode: {clock_mode}")

    if allow_staggered_bellwethers is None:
        eff_allow_staggered = (
            False if clock_mode == "first_peer_plus_1bd" else cfg.clock.allow_staggered_bellwethers_in_primary
        )
    else:
        eff_allow_staggered = allow_staggered_bellwethers

    releases_by_accn = {str(r["accession_number"]): r for r in release_rows if r.get("accession_number")}

    attrition_rows = []
    family_ciks_by_cik = {}
    dereg_date_by_cik = {}

    pre_active_rows = []
    flagged_dups = []
    for raw_u in universe_rows:
        parent_pre = raw_u.get("corporate_family_duplicate_of_cik") or raw_u.get("duplicate_of_cik")
        if parent_pre is not None and str(parent_pre).strip() and not _is_nan_or_none(parent_pre):
            dup_c = dict(raw_u)
            dup_c["corporate_family_duplicate_of_cik"] = str(parent_pre).strip()
            flagged_dups.append(dup_c)
        else:
            pre_active_rows.append(raw_u)

    if cfg.universe.deduplicate_corporate_families and pre_active_rows:
        active_input_rows, newly_dropped_dups = deduplicate_corporate_family_rows(pre_active_rows)
        flagged_dups.extend(newly_dropped_dups)
    else:
        active_input_rows = pre_active_rows

    for dup_u in flagged_dups:
        dup_cik = str(dup_u["cik"])
        par_cik = str(dup_u.get("corporate_family_duplicate_of_cik") or dup_u.get("duplicate_of_cik") or "")
        if par_cik:
            family_ciks_by_cik.setdefault(par_cik, set()).add(dup_cik)
            family_ciks_by_cik.setdefault(dup_cik, set()).add(par_cik)
        dup_pe_str = str(dup_u["period_end"])[:10]
        dup_pe = date.fromisoformat(dup_pe_str)
        dup_anchor = dup_pe - timedelta(days=6)
        dup_cal_q = f"{dup_anchor.year}Q{(dup_anchor.month - 1) // 3 + 1}"
        dup_sic = int(dup_u.get("sic") or 0)
        attrition_rows.append(
            CandidateAttritionRow(
                target_cik=dup_cik,
                ticker=str(dup_u.get("ticker") or dup_cik),
                sic=dup_sic,
                sic2=dup_sic // 100,
                sector=str(dup_u.get("sector") or f"sic_{dup_sic // 100:02d}"),
                calendar_quarter=dup_cal_q,
                period_end=dup_pe_str,
                split_name=str(dup_u.get("split_name") or cfg.splits.assign_split(dup_pe)),
                eligible=False,
                exclusion_stage="02_corporate_family_deduplication",
                exclusion_reason=f"duplicate_of_{par_cik}" if par_cik else "corporate_family_duplicate",
                target_8k_accession=str(dup_u["eight_k_accession"]) if dup_u.get("eight_k_accession") else None,
            ).to_dict()
        )

    by_cik = {}
    sic_by_cik = {}
    ciks_by_sic2 = {}
    ciks_by_sic3 = {}

    for u in active_input_rows:
        cik = str(u["cik"])
        sic = int(u["sic"])
        pe_str = str(u["period_end"])[:10]
        pe = date.fromisoformat(pe_str)
        anchor = pe - timedelta(days=6)
        cal_q = f"{anchor.year}Q{(anchor.month - 1) // 3 + 1}"
        u_copy = dict(u)
        u_copy["period_end"] = pe_str
        u_copy["calendar_quarter"] = cal_q
        by_cik.setdefault(cik, []).append(u_copy)
        dereg_d = _parse_opt_date(u.get("terminal_deregistration_date") or u.get("deregistration_date_pit"))
        if dereg_d is not None:
            prev_dd = dereg_date_by_cik.get(cik)
            if prev_dd is None or dereg_d < prev_dd:
                dereg_date_by_cik[cik] = dereg_d
        if cik not in sic_by_cik:
            sic_by_cik[cik] = sic
            ciks_by_sic2.setdefault(sic // 100, []).append(cik)
            ciks_by_sic3.setdefault(sic // 10, []).append(cik)

    event_meta = {}
    ordered_universe = []

    # Index firm quarterly history chronologically per CIK so consumed 8-K accessions never leak into later quarters
    pe_ords_by_cik = {}
    # Tuple: (pe_ord, earliest_known_ord, first_release_yoy_pp, first_release_rev_usd, row_dict)
    hist_tuples_by_cik = {}

    for cik, rows in by_cik.items():
        rows.sort(key=lambda r: str(r["period_end"])[:10])
        consumed_accns = set()
        ords = []
        htuples = []
        for r in rows:
            pe_str = str(r["period_end"])[:10]
            pe_ord = date.fromisoformat(pe_str).toordinal()
            ordered_universe.append(r)
            meta_r = _resolve_firm_quarter_8k_and_outcome(
                r,
                releases_by_accn,
                cfg,
                consumed_full_release_accns=consumed_accns,
            )
            event_meta[(cik, pe_str)] = meta_r
            rec_r = meta_r["reconciliation"]
            ev_r = meta_r["ts"]

            # Symmetric EDGAR dissemination date (17:30 ET roll) for when this quarter's own figure became known
            ff_d = date.fromisoformat(str(r["xbrl_first_filed_date"])[:10])
            xbrl_dissem_d = compute_effective_edgar_dissemination_date(
                ev_r.ten_qk_acceptance_et,
                ff_d,
                dissemination_cutoff_hour=cfg.clock.edgar_dissemination_cutoff_hour_et,
                dissemination_cutoff_minute=cfg.clock.edgar_dissemination_cutoff_minute_et,
            )
            known_d = xbrl_dissem_d
            if (
                ev_r.eight_k_accession is not None
                and (ev_r.eight_k_acceptance_et is not None or ev_r.eight_k_filing_date is not None)
                and (clock_mode != "first_peer_plus_1bd" or rec_r.valid)
            ):
                try:
                    rel_dissem_d = compute_peer_dissemination_date_et(
                        ev_r,
                        dissemination_cutoff_hour=cfg.clock.edgar_dissemination_cutoff_hour_et,
                        dissemination_cutoff_minute=cfg.clock.edgar_dissemination_cutoff_minute_et,
                    )
                    if rel_dissem_d < known_d:
                        known_d = rel_dissem_d
                except ValueError:
                    pass

            if clock_mode == "first_peer_plus_1bd":
                yoy_val = rec_r.yoy_growth_pp if rec_r.valid else None
                rev_val = float(rec_r.current_3m_revenue_usd or r.get("xbrl_revenue_usd") or 0.0)
            else:
                raw_yoy = r.get("xbrl_yoy_growth_pp")
                yoy_val = None if _is_nan_or_none(raw_yoy) else float(raw_yoy)
                rev_val = float(r.get("xbrl_revenue_usd") or 0.0)

            ords.append(pe_ord)
            htuples.append((pe_ord, known_d.toordinal(), yoy_val, rev_val, r))
        pe_ords_by_cik[cik] = ords
        hist_tuples_by_cik[cik] = htuples

    ordered_universe.sort(key=lambda r: (str(r["period_end"]), str(r["cik"])))

    excluded_dup_ciks = {str(d["cik"]) for d in flagged_dups}
    graphs = (
        graph_cache
        if graph_cache is not None
        else precompute_monthly_pit_graphs(
            ordered_universe,
            item1_rows,
            cfg,
            excluded_duplicate_ciks=excluded_dup_ciks,
            dereg_date_by_cik=dereg_date_by_cik,
            family_ciks_by_cik=family_ciks_by_cik,
        )
    )

    strict_max_d = cfg.clock.strict_period_end_alignment_max_days
    eff_staggered_win = (
        cfg.clock.staggered_bellwether_period_diff_days
        if eff_allow_staggered
        else (9999, 9998)
    )
    max_lookback_pe_days = (
        max(strict_max_d, eff_staggered_win[1]) if eff_allow_staggered else strict_max_d
    )

    if clock_mode == "pre_target_3d":
        clock_tag = f"pre_target_{abs(tau_offset_days)}d"
    elif clock_mode == "first_peer_plus_1bd":
        b_days = cfg.clock.forecast_cutoff_business_days_after_first_peer + max(extra_lead_business_days, 0)
        clock_tag = f"first_peer_plus_{b_days}bd"
    else:
        clock_tag = "first_peer_plus_1d"

    target_rows = []
    peer_edges = []

    def _prior_baseline_b_at_quarter_close(cik_k, pe_k_ord):
        """Return `(b_{k,q} = g_{k,q-1}, R_{k,q-4})` frozen strictly at quarter-close `pe_k_ord`.

        Enforces strict adjacent-quarter contiguity (`65 <= pe_k_ord - pe_{q-1} <= 115`) so a delayed
        `q-1` filing (> pe_k_ord) never silently falls back to stale `q-2` (`182d` old).
        """
        hk = [
            ht
            for ht in hist_tuples_by_cik.get(cik_k, ())
            if ht[0] < pe_k_ord and ht[1] <= pe_k_ord and ht[2] is not None
        ]
        if not hk:
            return None, None
        gap_days = pe_k_ord - hk[-1][0]
        if not (65 <= gap_days <= 115):
            return None, None
        b_val = float(hk[-1][2])
        # Known year-ago quarter revenue strictly filed <= pe_k_ord
        yago = [ht[3] for ht in hk if 350 <= (pe_k_ord - ht[0]) <= 378 and ht[3] > 0]
        r_lag4 = float(yago[-1]) if yago else None
        return b_val, r_lag4

    for u in ordered_universe:
        cik_i = str(u["cik"])
        tkr_i = str(u["ticker"])
        sic_i = int(u["sic"])
        sic2_i = sic_i // 100
        sic3_i = sic_i // 10
        sec_i = str(u["sector"])
        cal_q = str(u["calendar_quarter"])
        split_i = str(u["split_name"])
        pe_i_str = str(u["period_end"])
        pe_i = date.fromisoformat(pe_i_str)
        pe_i_ord = pe_i.toordinal()
        t0_i = pe_i
        t0_i_ord = pe_i_ord

        meta_i = event_meta[(cik_i, pe_i_str)]
        ev_i = meta_i["ts"]
        rel_i = meta_i["rel"]
        rec_i = meta_i["reconciliation"]

        def _log_drop(stage, reason, **extra):
            attrition_rows.append(
                CandidateAttritionRow(
                    target_cik=cik_i,
                    ticker=tkr_i,
                    sic=sic_i,
                    sic2=sic2_i,
                    sector=sec_i,
                    calendar_quarter=cal_q,
                    period_end=pe_i_str,
                    split_name=split_i,
                    eligible=False,
                    exclusion_stage=stage,
                    exclusion_reason=reason,
                    target_8k_accession=ev_i.eight_k_accession,
                    target_ex99_sha256=str(rel_i.get("ex99_sha256")) if (rel_i and rel_i.get("ex99_sha256")) else None,
                    is_recast_denominator=rec_i.is_recast_denominator,
                    **extra,
                ).to_dict()
            )

        # Outcome verification
        if clock_mode == "first_peer_plus_1bd":
            if not rec_i.valid or rec_i.yoy_growth_pp is None:
                _log_drop("03_outcome_and_xbrl_reconciliation", rec_i.quarantine_reason or "invalid_outcome")
                continue
            y_target_val = float(rec_i.yoy_growth_pp)
        else:
            raw_yt = u.get("xbrl_yoy_growth_pp")
            if _is_nan_or_none(raw_yt):
                _log_drop("03_outcome_and_xbrl_reconciliation", "missing_xbrl_yoy_growth")
                continue
            y_target_val = float(raw_yt)

        g_cutoff = (
            canonical_calendar_quarter_cutoff(pe_i)
            if clock_mode == "first_peer_plus_1bd"
            else monthly_pit_graph_cutoff(pe_i)
        )
        assert g_cutoff <= pe_i, f"PIT violation: graph cutoff {g_cutoff} > period_end {pe_i}"
        g_cutoff_iso = g_cutoff.isoformat()
        if g_cutoff_iso not in graphs:
            graphs[g_cutoff_iso] = precompute_monthly_pit_graphs(
                ordered_universe,
                item1_rows,
                cfg,
                excluded_duplicate_ciks=excluded_dup_ciks,
                dereg_date_by_cik=dereg_date_by_cik,
                family_ciks_by_cik=family_ciks_by_cik,
            )[g_cutoff_iso]
        tnic_snap = graphs[g_cutoff_iso]
        t_stats = tnic_snap.stats_by_target.get(
            cik_i, TargetGraphStats(total_rivals=0, tnic_hhi=1.0, top_k_excess_sim_sum=0.0)
        )

        try:
            rev_i = resolve_target_earliest_reveal(ev_i)
        except ValueError:
            _log_drop("07_target_silence_at_forecast_cutoff", "missing_target_reveal_timestamp")
            continue
        if rev_i.has_conflict_warning:
            _log_drop("07_target_silence_at_forecast_cutoff", "target_timestamp_conflict")
            continue

        # 1. Strictly point-in-time own-history lags (only prior quarters already disclosed <= t0_i)
        all_prior_i = [ht for ht in hist_tuples_by_cik[cik_i] if ht[0] < pe_i_ord]
        hist_i = [ht for ht in all_prior_i if ht[1] <= t0_i_ord and ht[2] is not None]
        has_raw_adj_q1 = any(65 <= (pe_i_ord - ht[0]) <= 115 for ht in all_prior_i)

        if len(hist_i) < 4:
            if has_raw_adj_q1 and (not hist_i or not (65 <= (pe_i_ord - hist_i[-1][0]) <= 115)):
                _log_drop("04_prior_history_and_baseline_b", "adjacent_q_minus_1_unavailable_at_quarter_close")
            else:
                _log_drop("04_prior_history_and_baseline_b", f"insufficient_prior_quarters_{len(hist_i)}")
            continue

        if not (65 <= (pe_i_ord - hist_i[-1][0]) <= 115):
            _log_drop("04_prior_history_and_baseline_b", "adjacent_q_minus_1_unavailable_at_quarter_close")
            continue

        if (pe_i_ord - hist_i[-4][0]) > 410:
            _log_drop("04_prior_history_and_baseline_b", "non_contiguous_prior_4q_history_at_quarter_close")
            continue

        lags = [float(ht[2]) for ht in hist_i[-4:] if ht[2] is not None]
        y_lag4, y_lag3, y_lag2, y_lag1 = lags[0], lags[1], lags[2], lags[3]
        b_target_pp = y_lag1
        r_target_revision_pp = round(y_target_val - b_target_pp, 4)
        qoq_accel = y_lag1 - y_lag2

        yago_matches = [ht[3] for ht in hist_i if 350 <= (pe_i_ord - ht[0]) <= 378 and ht[3] > 0]
        if not yago_matches:
            _log_drop("04_prior_history_and_baseline_b", "missing_aligned_prior_year_q_minus_4_at_quarter_close")
            continue
        r_lag4_usd = float(yago_matches[-1])
        if r_lag4_usd <= 0:
            _log_drop("04_prior_history_and_baseline_b", "nonpositive_prior_year_revenue_base")
            continue

        recent_vals = [float(ht[2]) for ht in hist_i[-8:] if ht[2] is not None]
        diffs = [abs(recent_vals[k] - recent_vals[k - 1]) for k in range(1, len(recent_vals))]
        raw_sigma = statistics.mean(diffs) if diffs else cfg.models.surprise_volatility_floor_pp
        sigma_i = max(raw_sigma, cfg.models.surprise_volatility_floor_pp)

        # Prior-quarter management guidance (from q-1's screened release + any interim pre-t0_i 8-K updates/withdrawals)
        prev_q_row = hist_i[-1][4]
        prev_pe_str = str(prev_q_row["period_end"])[:10]
        prev_meta = event_meta.get((cik_i, prev_pe_str))
        prev_rel = prev_meta["rel"] if prev_meta else None
        if prev_rel is None and prev_q_row.get("eight_k_accession"):
            cand_prev_rel = releases_by_accn.get(str(prev_q_row["eight_k_accession"]))
            if cand_prev_rel and str(cand_prev_rel.get("release_kind") or "") != "call_notice_or_schedule":
                prev_rel = cand_prev_rel

        has_guidance = 0
        has_usd_guidance = 0
        prior_guidance_withdrawn = 0
        guidance_implied_yoy_pp = 0.0
        guidance_width_pp = 0.0

        def _apply_guidance_release(g_rel):
            nonlocal has_guidance, has_usd_guidance, prior_guidance_withdrawn, guidance_implied_yoy_pp, guidance_width_pp
            g_fdate = _parse_opt_date(g_rel.get("filing_date"))
            if g_fdate is None or g_fdate > t0_i:
                return
            g_acc_et = _parse_opt_dt_et(g_rel.get("acceptance_et"), g_fdate)
            if g_acc_et is not None or g_fdate is not None:
                try:
                    eff_gd = compute_effective_edgar_dissemination_date(
                        g_acc_et,
                        g_fdate,
                        dissemination_cutoff_hour=cfg.clock.edgar_dissemination_cutoff_hour_et,
                        dissemination_cutoff_minute=cfg.clock.edgar_dissemination_cutoff_minute_et,
                    )
                    # Allow filings accepted on/before t0_i unless post-17:30 ET rolled them past t0_i
                    if g_acc_et is not None and eff_gd > t0_i and g_acc_et.date() == t0_i:
                        return
                except ValueError:
                    pass

            if bool(g_rel.get("guidance_withdrawn", False)):
                prior_guidance_withdrawn = 1
                has_guidance = 0
                has_usd_guidance = 0
                guidance_implied_yoy_pp = 0.0
                guidance_width_pp = 0.0

            if not _is_nan_or_none(g_rel.get("guidance_midpoint")):
                g_unit = g_rel.get("guidance_unit")
                g_mid = float(g_rel["guidance_midpoint"])
                g_lo = float(g_rel["guidance_low"])
                g_hi = float(g_rel["guidance_high"])
                if g_unit == "pct":
                    has_guidance = 1
                    has_usd_guidance = 0
                    prior_guidance_withdrawn = 0
                    guidance_implied_yoy_pp = g_mid
                    guidance_width_pp = g_hi - g_lo
                elif g_unit == "USD":
                    if r_lag4_usd > 0 and 0.25 <= (g_mid / r_lag4_usd) <= 4.0:
                        has_guidance = 1
                        has_usd_guidance = 1
                        prior_guidance_withdrawn = 0
                        guidance_implied_yoy_pp = 100.0 * (g_mid - r_lag4_usd) / r_lag4_usd
                        guidance_width_pp = 100.0 * (g_hi - g_lo) / r_lag4_usd

        prev_rel_accn = str(prev_rel.get("accession_number") or "") if prev_rel else None
        prev_rel_fdate = _parse_opt_date(prev_rel.get("filing_date")) if prev_rel else None
        if prev_rel is not None:
            _apply_guidance_release(prev_rel)

        # Audit any interim post-q-1 8-Ks filed strictly after prev_rel and <= t0_i for guidance updates/withdrawals
        interim_accns = []
        for raw_ij in (u.get("interim_guidance_8k_accessions_json"), prev_q_row.get("candidate_8k_accessions_json")):
            if raw_ij and isinstance(raw_ij, str):
                try:
                    for x_acc in json.loads(raw_ij):
                        if x_acc and str(x_acc) not in interim_accns:
                            interim_accns.append(str(x_acc))
                except json.JSONDecodeError:
                    pass
        interim_rels = []
        for i_acc in interim_accns:
            if prev_rel_accn and i_acc == prev_rel_accn:
                continue
            i_rel = releases_by_accn.get(i_acc)
            if i_rel is None:
                continue
            i_fd = _parse_opt_date(i_rel.get("filing_date"))
            if i_fd is None or i_fd > t0_i:
                continue
            if prev_rel_fdate is not None and i_fd < prev_rel_fdate:
                continue
            interim_rels.append((str(i_rel.get("filing_date") or ""), i_rel))
        interim_rels.sort(key=lambda x: x[0])
        for _, i_rel in interim_rels:
            _apply_guidance_release(i_rel)

        # Prior-quarter (q-1) SIC-3 median YoY growth known strictly as of t0_i
        prior_sic3_vals = []
        lo_prior_ord = pe_i_ord - 135
        hi_prior_ord = pe_i_ord - 45
        for other_cik in ciks_by_sic3.get(sic3_i, ()):
            if other_cik == cik_i:
                continue
            other_htuples = hist_tuples_by_cik[other_cik]
            other_ords = pe_ords_by_cik[other_cik]
            idx_lo = bisect_left(other_ords, lo_prior_ord)
            idx_hi = bisect_left(other_ords, hi_prior_ord)
            best_yoy = None
            for k in range(idx_lo, idx_hi):
                _, ff_o, yoy_o, _, _ = other_htuples[k]
                if ff_o <= t0_i_ord and yoy_o is not None:
                    best_yoy = yoy_o
            if best_yoy is not None:
                prior_sic3_vals.append(best_yoy)
        prior_sic3_median = statistics.median(prior_sic3_vals) if prior_sic3_vals else y_lag1

        # =====================================================================
        # BRANCH A: V2 PRIMARY REAL-TIME TRIGGER CLOCK (`first_peer_plus_1bd`)
        # =====================================================================
        if clock_mode == "first_peer_plus_1bd":
            fam_exclude = family_ciks_by_cik.get(cik_i, set())
            frozen_peers = tuple(
                pe_edge
                for pe_edge in tnic_snap.peers_by_target.get(cik_i, ())
                if pe_edge.peer_cik not in fam_exclude
                and (
                    dereg_date_by_cik.get(pe_edge.peer_cik) is None
                    or dereg_date_by_cik[pe_edge.peer_cik] > t0_i
                )
            )
            if not frozen_peers:
                _log_drop("05_frozen_peer_graph_at_quarter_close", "no_eligible_10k_peers_in_sic2")
                continue

            # Find all frozen top-5 peers that filed a post-quarter 8-K for this aligned quarter
            peer_release_candidates = []
            for p_edge in frozen_peers:
                cik_j = p_edge.peer_cik
                ords_j = pe_ords_by_cik.get(cik_j)
                if not ords_j:
                    continue
                j_lo = bisect_left(ords_j, pe_i_ord - strict_max_d)
                j_hi = bisect_right(ords_j, pe_i_ord + strict_max_d)
                if j_lo >= j_hi:
                    continue
                best_j_row = min(
                    (by_cik[cik_j][idx_j] for idx_j in range(j_lo, j_hi)),
                    key=lambda rj: abs(pe_i_ord - date.fromisoformat(str(rj["period_end"])[:10]).toordinal()),
                )
                pe_j_str = str(best_j_row["period_end"])[:10]
                meta_j = event_meta[(cik_j, pe_j_str)]
                ev_j = meta_j["ts"]
                if ev_j.eight_k_accession is None or (
                    ev_j.eight_k_acceptance_et is None and ev_j.eight_k_filing_date is None
                ):
                    continue
                d_avail_j = compute_peer_dissemination_date_et(
                    ev_j,
                    dissemination_cutoff_hour=cfg.clock.edgar_dissemination_cutoff_hour_et,
                    dissemination_cutoff_minute=cfg.clock.edgar_dissemination_cutoff_minute_et,
                )
                peer_release_candidates.append((d_avail_j, -p_edge.raw_cosine, cik_j, p_edge, meta_j))

            if not peer_release_candidates:
                _log_drop("06_primary_peer_trigger_and_extraction", "no_frozen_peer_reported_8k")
                continue

            # Deterministic First Peer Rule: earliest dissemination date; ties -> higher cosine, then lower CIK!
            peer_release_candidates.sort(key=lambda x: (x[0], x[1], x[2]))
            d_avail_star, _, cik_star, edge_star, meta_star = peer_release_candidates[0]
            ev_star = meta_star["ts"]
            rel_star = meta_star["rel"]
            rec_star = meta_star["reconciliation"]
            row_star = meta_star["row"]
            pe_star_ord = date.fromisoformat(str(row_star["period_end"])[:10]).toordinal()

            b_star_pp, r_star_lag4_usd = _prior_baseline_b_at_quarter_close(cik_star, pe_star_ord)
            source_sha = str(rel_star.get("ex99_sha256")) if (rel_star and rel_star.get("ex99_sha256")) else None

            try:
                rev_star = resolve_target_earliest_reveal(ev_star)
                star_ts_conflict = rev_star.has_conflict_warning
            except ValueError:
                star_ts_conflict = True

            # NEVER REPLACE AFTER SEEING RESULTS: if j* has timestamp conflict, failed extraction, or lacks prior b, stop!
            if star_ts_conflict:
                _log_drop(
                    "06_primary_peer_trigger_and_extraction",
                    "primary_source_uncertain_timestamp",
                    primary_source_cik=cik_star,
                    primary_source_ticker=str(row_star["ticker"]),
                    primary_source_8k_accession=ev_star.eight_k_accession,
                    source_ex99_sha256=source_sha,
                )
                continue
            if not rec_star.valid or rec_star.yoy_growth_pp is None:
                _log_drop(
                    "06_primary_peer_trigger_and_extraction",
                    f"primary_source_extraction_failed:{rec_star.quarantine_reason or 'invalid'}",
                    primary_source_cik=cik_star,
                    primary_source_ticker=str(row_star["ticker"]),
                    primary_source_8k_accession=ev_star.eight_k_accession,
                    source_ex99_sha256=source_sha,
                )
                continue
            if b_star_pp is None or r_star_lag4_usd is None or r_star_lag4_usd <= 0:
                _log_drop(
                    "06_primary_peer_trigger_and_extraction",
                    "primary_source_missing_prior_baseline_b",
                    primary_source_cik=cik_star,
                    primary_source_ticker=str(row_star["ticker"]),
                    primary_source_8k_accession=ev_star.eight_k_accession,
                    source_ex99_sha256=source_sha,
                )
                continue

            total_bdays = cfg.clock.forecast_cutoff_business_days_after_first_peer + max(extra_lead_business_days, 0)
            tau_et = compute_forecast_cutoff_from_peer_et(
                ev_star,
                business_days_after=total_bdays,
                dissemination_cutoff_hour=cfg.clock.edgar_dissemination_cutoff_hour_et,
                dissemination_cutoff_minute=cfg.clock.edgar_dissemination_cutoff_minute_et,
            )

            # Target silence check: target's earliest reveal across ALL items/wires/prelims MUST be strictly > tau_et!
            if rev_i.earliest_reveal_et <= tau_et:
                _log_drop(
                    "07_target_silence_at_forecast_cutoff",
                    "target_already_disclosed_by_cutoff",
                    primary_source_cik=cik_star,
                    primary_source_ticker=str(row_star["ticker"]),
                    primary_source_8k_accession=ev_star.eight_k_accession,
                    source_ex99_sha256=source_sha,
                    forecast_cutoff_et=tau_et.isoformat(),
                    target_earliest_reveal_et=rev_i.earliest_reveal_et.isoformat(),
                )
                continue

            days_until_target = round((rev_i.earliest_reveal_et - tau_et).total_seconds() / 86400.0, 3)
            if days_until_target > cfg.clock.max_peer_lead_days:
                _log_drop(
                    "07_target_silence_at_forecast_cutoff",
                    f"excessive_target_lag_{days_until_target:.1f}d",
                    primary_source_cik=cik_star,
                    primary_source_ticker=str(row_star["ticker"]),
                    primary_source_8k_accession=ev_star.eight_k_accession,
                    source_ex99_sha256=source_sha,
                    forecast_cutoff_et=tau_et.isoformat(),
                    target_earliest_reveal_et=rev_i.earliest_reveal_et.isoformat(),
                )
                continue

            g_star_pp = float(rec_star.yoy_growth_pp)
            s_star_pp = round(g_star_pp - b_star_pp, 4)

            # Count other known early industry reports in the same 2-digit SIC available by tau_et (8-K or direct 10-Q/10-K)
            other_sic2_surprises = []
            for cik_k in ciks_by_sic2.get(sic2_i, ()):
                if cik_k in {cik_i, cik_star} or cik_k in fam_exclude:
                    continue
                ords_k = pe_ords_by_cik.get(cik_k)
                if not ords_k:
                    continue
                k_lo = bisect_left(ords_k, pe_i_ord - strict_max_d)
                k_hi = bisect_right(ords_k, pe_i_ord + strict_max_d)
                if k_lo >= k_hi:
                    continue
                best_k_row = min(
                    (by_cik[cik_k][idx_k] for idx_k in range(k_lo, k_hi)),
                    key=lambda rk: abs(pe_i_ord - date.fromisoformat(str(rk["period_end"])[:10]).toordinal()),
                )
                meta_k = event_meta[(cik_k, str(best_k_row["period_end"])[:10])]
                ev_k = meta_k["ts"]
                rec_k = meta_k["reconciliation"]
                if not rec_k.valid or rec_k.yoy_growth_pp is None:
                    continue
                d_avail_k_cands = []
                if ev_k.eight_k_accession is not None and (
                    ev_k.eight_k_acceptance_et is not None or ev_k.eight_k_filing_date is not None
                ):
                    try:
                        d_avail_k_cands.append(
                            compute_peer_dissemination_date_et(
                                ev_k,
                                dissemination_cutoff_hour=cfg.clock.edgar_dissemination_cutoff_hour_et,
                                dissemination_cutoff_minute=cfg.clock.edgar_dissemination_cutoff_minute_et,
                            )
                        )
                    except ValueError:
                        pass
                if ev_k.ten_qk_acceptance_et is not None or ev_k.ten_qk_filing_date is not None:
                    try:
                        d_avail_k_cands.append(
                            compute_effective_edgar_dissemination_date(
                                ev_k.ten_qk_acceptance_et,
                                ev_k.ten_qk_filing_date,
                                dissemination_cutoff_hour=cfg.clock.edgar_dissemination_cutoff_hour_et,
                                dissemination_cutoff_minute=cfg.clock.edgar_dissemination_cutoff_minute_et,
                            )
                        )
                    except ValueError:
                        pass
                if not d_avail_k_cands:
                    continue
                d_avail_k = min(d_avail_k_cands)
                if end_of_day_et(d_avail_k) > tau_et:
                    continue
                pe_k_ord = date.fromisoformat(str(best_k_row["period_end"])[:10]).toordinal()
                b_k, _ = _prior_baseline_b_at_quarter_close(cik_k, pe_k_ord)
                if b_k is not None:
                    other_sic2_surprises.append(float(rec_k.yoy_growth_pp) - b_k)

            other_sic2_cnt = len(other_sic2_surprises)
            other_sic2_med_s = statistics.median(other_sic2_surprises) if other_sic2_surprises else 0.0

            org_wedge = 0.0
            has_org_wedge = 0
            if rel_star and not _is_nan_or_none(rel_star.get("organic_or_cc_growth_pp")):
                org_wedge = float(rel_star["organic_or_cc_growth_pp"]) - g_star_pp
                if abs(org_wedge) <= 40.0:
                    has_org_wedge = 1
                else:
                    org_wedge = 0.0

            target_idx = len(target_rows)
            row_id = f"{cik_i}_{pe_i_str}_{clock_tag}"
            peer_avail_dt = end_of_day_et(d_avail_star)
            age_days = max(0.0, (tau_et - peer_avail_dt).total_seconds() / 86400.0)

            primary_edge = {
                "row_id": row_id,
                "target_idx": target_idx,
                "is_primary_source": 1,
                "peer_rank": edge_star.rank,
                "peer_cik": cik_star,
                "peer_ticker": str(row_star["ticker"]),
                "peer_period_end": str(row_star["period_end"])[:10],
                "peer_8k_accession": str(ev_star.eight_k_accession),
                "peer_ex99_sha256": source_sha,
                "alignment_cohort": "strict_aligned",
                "peer_available_et": peer_avail_dt.isoformat(),
                "age_at_tau_days": round(age_days, 3),
                "lead_calendar_days": days_until_target,
                "raw_cosine": edge_star.raw_cosine,
                "w_tnic": edge_star.normalized_weight,
                "shared_top_terms": ",".join(edge_star.shared_top_terms),
                "is_sic3": 1.0 if (sic_by_cik.get(cik_star, 0) // 10) == sic3_i else 0.0,
                "peer_prior_b_pp": round(b_star_pp, 4),
                "peer_as_announced_yoy_pp": round(g_star_pp, 4),
                "peer_surprise_s_pp": s_star_pp,
                "peer_log_prior_year_rev": round(math.log(max(r_star_lag4_usd, 1.0)), 4),
                "growth_surprise_sign_mismatch": int(
                    (g_star_pp > 0 and s_star_pp < 0) or (g_star_pp < 0 and s_star_pp > 0)
                ),
                "commentary_basis_differs_from_gaap": int(
                    bool(rel_star.get("commentary_basis_differs_from_gaap", False)) if rel_star else False
                ),
                "has_organic_wedge": has_org_wedge,
                "organic_minus_gaap_wedge_pp": round(org_wedge, 4),
            }
            peer_edges.append(primary_edge)

            target_rows.append(
                {
                    "row_id": row_id,
                    "target_idx": target_idx,
                    "cik": cik_i,
                    "ticker": tkr_i,
                    "sector": sec_i,
                    "sic": sic_i,
                    "sic2": sic2_i,
                    "sic3": sic3_i,
                    "calendar_quarter": cal_q,
                    "tau_month": tau_et.strftime("%Y-%m"),
                    "split_name": split_i,
                    "period_end": pe_i_str,
                    "fiscal_quarter_hint": str(u["fiscal_quarter_hint"]),
                    "graph_as_of_date": g_cutoff_iso,
                    "tnic_total_rivals": t_stats.total_rivals,
                    "tnic_hhi": t_stats.tnic_hhi,
                    "tnic_top_k_sim_sum": t_stats.top_k_excess_sim_sum,
                    "latest_10k_accession_pit": u.get("latest_10k_accession_pit"),
                    "clock_mode": clock_mode,
                    "forecast_tau_et": tau_et.isoformat(),
                    "target_earliest_reveal_et": rev_i.earliest_reveal_et.isoformat(),
                    "days_since_quarter_close": (tau_et.date() - pe_i).days,
                    "actual_days_until_target_reports": days_until_target,
                    "tau_offset_days": None,
                    "y_target_pp": y_target_val,
                    "orig_vintage_y_target_pp": (
                        rec_i.orig_vintage_yoy_pp if rec_i.orig_vintage_yoy_pp is not None else y_target_val
                    ),
                    "b_target_pp": b_target_pp,
                    "r_target_revision_pp": r_target_revision_pp,
                    "is_recast_denominator": int(rec_i.is_recast_denominator),
                    "recast_wedge_pp": rec_i.recast_wedge_pp or 0.0,
                    "has_discontinued_ops_tag": int(bool(u.get("xbrl_has_discontinued_ops", False))),
                    "state_of_incorporation": str(u.get("state_of_incorporation") or ""),
                    "is_us_incorporated": int(bool(u.get("is_us_incorporated", True))),
                    "y_lag1_pp": y_lag1,
                    "y_lag2_pp": y_lag2,
                    "y_lag3_pp": y_lag3,
                    "y_lag4_pp": y_lag4,
                    "qoq_accel_pp": qoq_accel,
                    "sigma_i_pp": round(sigma_i, 4),
                    "log_prior_year_rev": round(math.log(max(r_lag4_usd, 1.0)), 4),
                    "log_ttm_rev": round(math.log(max(float(u["trailing_4q_revenue_usd_pit"]), 1.0)), 4),
                    "prior_sic3_median_pp": round(prior_sic3_median, 4),
                    "has_prior_guidance": has_guidance,
                    "has_prior_usd_guidance": has_usd_guidance,
                    "prior_guidance_withdrawn": prior_guidance_withdrawn,
                    "prior_guidance_yoy_pp": round(guidance_implied_yoy_pp, 4),
                    "prior_guidance_width_pp": round(guidance_width_pp, 4),
                    "primary_source_cik": cik_star,
                    "primary_source_ticker": str(row_star["ticker"]),
                    "primary_source_8k_accession": str(ev_star.eight_k_accession),
                    "primary_source_ex99_sha256": source_sha,
                    "primary_source_available_et": peer_avail_dt.isoformat(),
                    "primary_source_rank": edge_star.rank,
                    "primary_source_cosine": edge_star.raw_cosine,
                    "primary_source_shared_terms": primary_edge["shared_top_terms"],
                    "primary_source_b_pp": round(b_star_pp, 4),
                    "primary_source_yoy_pp": round(g_star_pp, 4),
                    "primary_source_surprise_pp": s_star_pp,
                    "primary_source_log_prior_rev": round(math.log(max(r_star_lag4_usd, 1.0)), 4),
                    "primary_source_sign_mismatch": primary_edge["growth_surprise_sign_mismatch"],
                    "primary_source_basis_differs": primary_edge["commentary_basis_differs_from_gaap"],
                    "primary_source_is_recast": int(rec_star.is_recast_denominator),
                    "primary_source_recast_wedge_pp": rec_star.recast_wedge_pp or 0.0,
                    "primary_source_has_discontinued_ops_tag": int(
                        bool(row_star.get("xbrl_has_discontinued_ops", False))
                    ),
                    "other_early_sic2_count": other_sic2_cnt,
                    "other_early_sic2_median_surprise_pp": round(other_sic2_med_s, 4),
                    "num_announced_tnic_peers": 1,
                    "num_announced_sic3_peers": int(primary_edge["is_sic3"] > 0),
                    "num_strict_aligned_peers": 1,
                    "num_staggered_peers": 0,
                }
            )
            attrition_rows.append(
                CandidateAttritionRow(
                    target_cik=cik_i,
                    ticker=tkr_i,
                    sic=sic_i,
                    sic2=sic2_i,
                    sector=sec_i,
                    calendar_quarter=cal_q,
                    period_end=pe_i_str,
                    split_name=split_i,
                    eligible=True,
                    exclusion_stage="99_eligible_scored",
                    exclusion_reason="eligible",
                    primary_source_cik=cik_star,
                    primary_source_ticker=str(row_star["ticker"]),
                    primary_source_8k_accession=str(ev_star.eight_k_accession),
                    source_ex99_sha256=source_sha,
                    target_8k_accession=ev_i.eight_k_accession,
                    target_ex99_sha256=str(rel_i.get("ex99_sha256")) if (rel_i and rel_i.get("ex99_sha256")) else None,
                    forecast_cutoff_et=tau_et.isoformat(),
                    target_earliest_reveal_et=rev_i.earliest_reveal_et.isoformat(),
                    target_silence_verified=True,
                    is_recast_denominator=rec_i.is_recast_denominator,
                    days_until_target_report=days_until_target,
                ).to_dict()
            )
            continue

        # =====================================================================
        # BRANCH B: EVENT-TIME & LEGACY MULTI-PEER CLOCKS (`pre_target_3d` / `first_peer_plus_1d`)
        # =====================================================================
        tnic_edges_map = {
            e.peer_cik: e for e in tnic_snap.peers_by_target.get(cik_i, ())
        }
        cand_peer_ciks = (set(tnic_edges_map.keys()) | set(ciks_by_sic3.get(sic3_i, ()))) - {cik_i}

        min_peer_pe_ord = pe_i_ord - max_lookback_pe_days
        max_peer_pe_ord = pe_i_ord + strict_max_d

        cand_peers = []
        for cik_j in sorted(cand_peer_ciks):
            ords_j = pe_ords_by_cik.get(cik_j)
            if not ords_j:
                continue
            j_lo = bisect_left(ords_j, min_peer_pe_ord)
            j_hi = bisect_right(ords_j, max_peer_pe_ord)
            if j_lo >= j_hi:
                continue
            best_j_row = min(
                (by_cik[cik_j][idx_j] for idx_j in range(j_lo, j_hi)),
                key=lambda rj: abs(pe_i_ord - date.fromisoformat(str(rj["period_end"])[:10]).toordinal()),
            )
            ed_obj = tnic_edges_map.get(cik_j)
            w_tnic = ed_obj.normalized_weight if ed_obj else 0.0
            raw_cos = ed_obj.raw_cosine if ed_obj else 0.0
            is_sic3 = 1.0 if (sic_by_cik.get(cik_j, 0) // 10) == sic3_i else 0.0
            if w_tnic > 0.0 or is_sic3 > 0.0:
                cand_peers.append((best_j_row, w_tnic, is_sic3, raw_cos))

        eff_safety_buffer_days = cfg.clock.target_safety_buffer_days
        if clock_mode == "pre_target_3d":
            if tau_offset_days >= 0:
                raise ValueError(f"tau_offset_days must be < 0; got {tau_offset_days}")
            tau_date = rev_i.earliest_reveal_et.date() + timedelta(days=tau_offset_days)
            tau_et = end_of_day_et(tau_date)
            if abs(tau_offset_days) <= cfg.clock.target_safety_buffer_days:
                eff_safety_buffer_days = 0
        else:
            valid_trigger_taus = []
            for cand_u, w_tnic, _, _ in cand_peers:
                if w_tnic <= 0.0:
                    continue
                ev_j = event_meta[(str(cand_u["cik"]), str(cand_u["period_end"])[:10])]["ts"]
                if ev_j.eight_k_acceptance_et is None:
                    continue
                cand_tau = end_of_day_et(ev_j.eight_k_acceptance_et.date() + timedelta(days=1))
                probe = evaluate_peer_target_clock(
                    peer=ev_j,
                    target=ev_i,
                    forecast_tau_et=cand_tau,
                    strict_period_max_days=strict_max_d,
                    staggered_window_days=eff_staggered_win,
                    safety_buffer_days=eff_safety_buffer_days,
                    min_lead_days=cfg.clock.min_peer_lead_days,
                    max_lead_days=cfg.clock.max_peer_lead_days,
                )
                if probe.eligible:
                    valid_trigger_taus.append(cand_tau)

            if valid_trigger_taus:
                tau_et = min(valid_trigger_taus)
            else:
                fallback_d = rev_i.earliest_reveal_et.date() - timedelta(
                    days=max(eff_safety_buffer_days + 1, 2)
                )
                tau_et = end_of_day_et(fallback_d)

        assert tau_et < rev_i.earliest_reveal_et, (
            f"Clock leak: tau_et={tau_et} >= target_reveal={rev_i.earliest_reveal_et}"
        )

        target_idx = len(target_rows)
        row_id = f"{cik_i}_{pe_i_str}_{clock_tag}"
        tau_date_ord = tau_et.date().toordinal()

        row_edges = []
        for cand_u, w_tnic, is_sic3, raw_cos in cand_peers:
            cik_j = str(cand_u["cik"])
            pe_j_str = str(cand_u["period_end"])[:10]
            meta_j = event_meta[(cik_j, pe_j_str)]
            ev_j = meta_j["ts"]
            rel_j = meta_j["rel"]
            if ev_j.eight_k_acceptance_et is None:
                continue

            chk = evaluate_peer_target_clock(
                peer=ev_j,
                target=ev_i,
                forecast_tau_et=tau_et,
                strict_period_max_days=strict_max_d,
                staggered_window_days=eff_staggered_win,
                safety_buffer_days=eff_safety_buffer_days,
                min_lead_days=cfg.clock.min_peer_lead_days,
                max_lead_days=cfg.clock.max_peer_lead_days,
            )
            if not chk.eligible:
                continue

            peer_yoy = None
            if rel_j and not _is_nan_or_none(rel_j.get("ex99_table_yoy_pp")):
                peer_yoy = float(rel_j["ex99_table_yoy_pp"])
            elif rel_j and not _is_nan_or_none(rel_j.get("ex99_table_revenue_usd")):
                cur_tbl_usd = float(rel_j["ex99_table_revenue_usd"])
                pe_j_ord = date.fromisoformat(pe_j_str).toordinal()
                prior_j_rows = [
                    ht
                    for ht in hist_tuples_by_cik[cik_j]
                    if 350 <= (pe_j_ord - ht[0]) <= 378 and ht[1] <= tau_date_ord and ht[3] > 0
                ]
                if prior_j_rows:
                    r_j_lag4 = prior_j_rows[-1][3]
                    if 0.2 <= cur_tbl_usd / r_j_lag4 <= 5.0:
                        peer_yoy = 100.0 * (cur_tbl_usd - r_j_lag4) / r_j_lag4
            if peer_yoy is None and ev_j.ten_qk_acceptance_et is not None and ev_j.ten_qk_acceptance_et <= tau_et:
                if not _is_nan_or_none(cand_u.get("xbrl_yoy_growth_pp")):
                    peer_yoy = float(cand_u["xbrl_yoy_growth_pp"])

            if peer_yoy is None or math.isnan(peer_yoy):
                continue

            pe_j_ord = date.fromisoformat(pe_j_str).toordinal()
            b_j_pp, r_j_lag4_usd = _prior_baseline_b_at_quarter_close(cik_j, pe_j_ord)
            s_j_pp = round(peer_yoy - b_j_pp, 4) if b_j_pp is not None else 0.0

            org_wedge = 0.0
            has_org_wedge = 0
            if rel_j and not _is_nan_or_none(rel_j.get("organic_or_cc_growth_pp")):
                org_wedge = float(rel_j["organic_or_cc_growth_pp"]) - peer_yoy
                if abs(org_wedge) <= 40.0:
                    has_org_wedge = 1
                else:
                    org_wedge = 0.0

            age_days = max(0.0, (tau_et - (chk.peer_available_et or tau_et)).total_seconds() / 86400.0)
            row_edges.append(
                {
                    "row_id": row_id,
                    "target_idx": target_idx,
                    "peer_cik": cik_j,
                    "peer_ticker": str(cand_u["ticker"]),
                    "peer_period_end": pe_j_str,
                    "peer_8k_accession": str(ev_j.eight_k_accession),
                    "alignment_cohort": chk.alignment_cohort,
                    "peer_available_et": chk.peer_available_et.isoformat() if chk.peer_available_et else "",
                    "age_at_tau_days": round(age_days, 3),
                    "lead_calendar_days": chk.lead_calendar_days,
                    "raw_cosine": round(raw_cos, 6),
                    "w_tnic": round(w_tnic, 6),
                    "is_sic3": is_sic3,
                    "peer_prior_b_pp": round(b_j_pp, 4) if b_j_pp is not None else None,
                    "peer_as_announced_yoy_pp": round(peer_yoy, 4),
                    "peer_surprise_s_pp": s_j_pp,
                    "peer_log_prior_year_rev": round(math.log(max(r_j_lag4_usd or 1.0, 1.0)), 4),
                    "growth_surprise_sign_mismatch": int(
                        (peer_yoy > 0 and s_j_pp < 0) or (peer_yoy < 0 and s_j_pp > 0)
                    ),
                    "commentary_basis_differs_from_gaap": int(
                        bool(rel_j.get("commentary_basis_differs_from_gaap", False)) if rel_j else False
                    ),
                    "has_organic_wedge": has_org_wedge,
                    "organic_minus_gaap_wedge_pp": round(org_wedge, 4),
                }
            )

        peer_edges.extend(row_edges)
        tnic_row_edges = [e for e in row_edges if float(e["w_tnic"]) > 0.0]
        tnic_row_edges.sort(key=lambda e: (str(e["peer_available_et"]), -float(e["raw_cosine"]), str(e["peer_cik"])))
        p_first = tnic_row_edges[0] if tnic_row_edges else None

        target_rows.append(
            {
                "row_id": row_id,
                "target_idx": target_idx,
                "cik": cik_i,
                "ticker": tkr_i,
                "sector": sec_i,
                "sic": sic_i,
                "sic2": sic2_i,
                "sic3": sic3_i,
                "calendar_quarter": cal_q,
                "tau_month": tau_et.strftime("%Y-%m"),
                "split_name": split_i,
                "period_end": pe_i_str,
                "fiscal_quarter_hint": str(u["fiscal_quarter_hint"]),
                "graph_as_of_date": g_cutoff_iso,
                "tnic_total_rivals": t_stats.total_rivals,
                "tnic_hhi": t_stats.tnic_hhi,
                "tnic_top_k_sim_sum": t_stats.top_k_excess_sim_sum,
                "latest_10k_accession_pit": u.get("latest_10k_accession_pit"),
                "clock_mode": clock_mode,
                "forecast_tau_et": tau_et.isoformat(),
                "target_earliest_reveal_et": rev_i.earliest_reveal_et.isoformat(),
                "days_since_quarter_close": (tau_et.date() - pe_i).days,
                "tau_offset_days": tau_offset_days if clock_mode == "pre_target_3d" else None,
                "y_target_pp": y_target_val,
                "orig_vintage_y_target_pp": (
                    rec_i.orig_vintage_yoy_pp if rec_i.orig_vintage_yoy_pp is not None else y_target_val
                ),
                "b_target_pp": b_target_pp,
                "r_target_revision_pp": r_target_revision_pp,
                "is_recast_denominator": int(rec_i.is_recast_denominator),
                "recast_wedge_pp": rec_i.recast_wedge_pp or 0.0,
                "has_discontinued_ops_tag": int(bool(u.get("xbrl_has_discontinued_ops", False))),
                "state_of_incorporation": str(u.get("state_of_incorporation") or ""),
                "is_us_incorporated": int(bool(u.get("is_us_incorporated", True))),
                "y_lag1_pp": y_lag1,
                "y_lag2_pp": y_lag2,
                "y_lag3_pp": y_lag3,
                "y_lag4_pp": y_lag4,
                "qoq_accel_pp": qoq_accel,
                "sigma_i_pp": round(sigma_i, 4),
                "log_prior_year_rev": round(math.log(max(r_lag4_usd, 1.0)), 4),
                "log_ttm_rev": round(math.log(max(float(u["trailing_4q_revenue_usd_pit"]), 1.0)), 4),
                "prior_sic3_median_pp": round(prior_sic3_median, 4),
                "has_prior_guidance": has_guidance,
                "has_prior_usd_guidance": has_usd_guidance,
                "prior_guidance_withdrawn": prior_guidance_withdrawn,
                "prior_guidance_yoy_pp": round(guidance_implied_yoy_pp, 4),
                "prior_guidance_width_pp": round(guidance_width_pp, 4),
                "primary_source_cik": p_first["peer_cik"] if p_first else None,
                "primary_source_ticker": p_first["peer_ticker"] if p_first else None,
                "primary_source_8k_accession": p_first["peer_8k_accession"] if p_first else None,
                "primary_source_cosine": p_first["raw_cosine"] if p_first else 0.0,
                "primary_source_b_pp": p_first["peer_prior_b_pp"] if (p_first and p_first["peer_prior_b_pp"] is not None) else 0.0,
                "primary_source_yoy_pp": p_first["peer_as_announced_yoy_pp"] if p_first else 0.0,
                "primary_source_surprise_pp": p_first["peer_surprise_s_pp"] if p_first else 0.0,
                "primary_source_log_prior_rev": p_first["peer_log_prior_year_rev"] if p_first else 0.0,
                "primary_source_sign_mismatch": p_first["growth_surprise_sign_mismatch"] if p_first else 0,
                "primary_source_basis_differs": p_first["commentary_basis_differs_from_gaap"] if p_first else 0,
                "other_early_sic2_count": max(0, len(row_edges) - (1 if p_first else 0)),
                "other_early_sic2_median_surprise_pp": 0.0,
                "num_announced_tnic_peers": sum(1 for p in row_edges if p["w_tnic"] > 0),
                "num_announced_sic3_peers": sum(1 for p in row_edges if p["is_sic3"] > 0),
                "num_strict_aligned_peers": sum(
                    1 for p in row_edges if p["alignment_cohort"] == "strict_aligned"
                ),
                "num_staggered_peers": sum(
                    1 for p in row_edges if p["alignment_cohort"] == "staggered_bellwether"
                ),
            }
        )
        attrition_rows.append(
            CandidateAttritionRow(
                target_cik=cik_i,
                ticker=tkr_i,
                sic=sic_i,
                sic2=sic2_i,
                sector=sec_i,
                calendar_quarter=cal_q,
                period_end=pe_i_str,
                split_name=split_i,
                eligible=True,
                exclusion_stage="99_eligible_scored",
                exclusion_reason="eligible",
                primary_source_cik=p_first["peer_cik"] if p_first else None,
                primary_source_ticker=p_first["peer_ticker"] if p_first else None,
                primary_source_8k_accession=p_first["peer_8k_accession"] if p_first else None,
                target_8k_accession=ev_i.eight_k_accession,
                forecast_cutoff_et=tau_et.isoformat(),
                target_earliest_reveal_et=rev_i.earliest_reveal_et.isoformat(),
                target_silence_verified=True,
                is_recast_denominator=rec_i.is_recast_denominator,
            ).to_dict()
        )

    cohort_flow = summarize_cohort_flow_table(
        attrition_rows,
        stage01_pre_panel_drops=stage01_pre_panel_drops,
    )
    graph_diagnostics = {
        "clock_mode": clock_mode,
        "tau_offset_days": tau_offset_days if clock_mode == "pre_target_3d" else None,
        "extra_lead_business_days": extra_lead_business_days,
        "allow_staggered_bellwethers": eff_allow_staggered,
        "monthly_graph_snapshots_total": len(graphs),
        "distinct_10k_fingerprints_built": sum(
            1 for s in graphs.values() if not s.backend_used.startswith("reused_")
        ),
        "target_rows_count": len(target_rows),
        "peer_edges_count": len(peer_edges),
        "strict_aligned_edges_count": sum(
            1 for e in peer_edges if e["alignment_cohort"] == "strict_aligned"
        ),
        "staggered_bellwether_edges_count": sum(
            1 for e in peer_edges if e["alignment_cohort"] == "staggered_bellwether"
        ),
        "cohort_flow_summary": cohort_flow,
    }

    return AssembledPanel(
        clock_mode=clock_mode,
        tau_offset_days=tau_offset_days if clock_mode == "pre_target_3d" else None,
        allow_staggered_bellwethers=eff_allow_staggered,
        target_rows=target_rows,
        peer_edges=peer_edges,
        graph_diagnostics=graph_diagnostics,
        attrition_ledger=attrition_rows,
        cohort_flow_summary=cohort_flow,
    )


def assemble_both_canonical_clocks(
    universe_rows, release_rows, item1_rows, cfg, allow_staggered_bellwethers=None, graph_cache=None
):
    """Assemble V2 primary (`first_peer_plus_1bd`), `pre_target_3d`, and `first_peer_plus_1d` panels."""
    shared_graphs = (
        graph_cache
        if graph_cache is not None
        else precompute_monthly_pit_graphs(universe_rows, item1_rows, cfg)
    )
    eff_stag = True if allow_staggered_bellwethers is None else allow_staggered_bellwethers
    return {
        "first_peer_plus_1bd": assemble_point_in_time_panel_tables(
            universe_rows=universe_rows,
            release_rows=release_rows,
            item1_rows=item1_rows,
            cfg=cfg,
            clock_mode="first_peer_plus_1bd",
            allow_staggered_bellwethers=False,
            graph_cache=shared_graphs,
        ),
        "pre_target_3d": assemble_point_in_time_panel_tables(
            universe_rows=universe_rows,
            release_rows=release_rows,
            item1_rows=item1_rows,
            cfg=cfg,
            clock_mode="pre_target_3d",
            tau_offset_days=-3,
            allow_staggered_bellwethers=eff_stag,
            graph_cache=shared_graphs,
        ),
        "first_peer_plus_1d": assemble_point_in_time_panel_tables(
            universe_rows=universe_rows,
            release_rows=release_rows,
            item1_rows=item1_rows,
            cfg=cfg,
            clock_mode="first_peer_plus_1d",
            allow_staggered_bellwethers=eff_stag,
            graph_cache=shared_graphs,
        ),
    }


def assemble_point_in_time_panel(
    universe_rows,
    release_rows,
    item1_rows,
    cfg,
    clock_mode="pre_target_3d",
    tau_offset_days=-3,
    allow_staggered_bellwethers=None,
    extra_lead_business_days=0,
    graph_cache=None,
):
    """Pure-Python point-in-time panel assembler returning lightweight scalar row views."""
    panel = assemble_point_in_time_panel_tables(
        universe_rows=universe_rows,
        release_rows=release_rows,
        item1_rows=item1_rows,
        cfg=cfg,
        clock_mode=clock_mode,
        tau_offset_days=tau_offset_days,
        allow_staggered_bellwethers=allow_staggered_bellwethers,
        extra_lead_business_days=extra_lead_business_days,
        graph_cache=graph_cache,
    )
    return rehydrate_panel_rows_from_tables(panel.target_rows, panel.peer_edges)
