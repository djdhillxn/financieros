"""Point-in-Time Forecasting Panel, Rolling Cross-Month Peer Matcher & Flat Edge-Table Assembler.

Joins `universe_quarters`, `releases_8k_parsed`, and monthly `OpenTNIC-PIT` / `SIC-3` peer
graphs under the Asymmetric Four-Clock (`pit_clock.py`) with zero look-ahead leakage:
  1. Monthly Point-in-Time 10-K Competitor Graphs (`monthly_pit_graph_cutoff(period_end) <= period_end`):
     Eliminates the `cal_q` bucketing leak where July-31 off-cycle reporters could see August or
     September 10-Ks, and handles 52/53-week off-end dates (`2024-06-28`, `2024-08-03`) strictly.
  2. Rolling Date-Window Peer Lookup Across All Active Firms:
     Pairs both `strict_aligned` peers (`|e_i - e_j| <= 7d`) and optional cross-month
     `staggered_bellwether` peers (`20 <= e_i - e_j <= 45d`, e.g., June-30 Microsoft/ServiceNow
     informing July-31 Salesforce/Workday/Nvidia/Walmart) seamlessly across month boundaries.
  3. Dual Canonical Decision Clocks (`pre_target_3d` and `first_peer_plus_1d`):
     Guarantees `forecast_tau_et < target_earliest_reveal_et` for 100% of rows, retaining
     first-in-cluster bellwethers with `0` earlier peers so their out-of-sample `M1` forecasts
     populate `m1_lookup` for subsequent followers.
  4. Flat Relational Storage (`AssembledPanel`: `target_rows` + `peer_edges`):
     Keeps Parquet-native scalar tables free of 768-float embedding duplication, with lossless
     round-trip helpers (`rehydrate_panel_rows_from_tables`, `flatten_panel_rows_to_tables`).
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
import calendar
from dataclasses import dataclass
from datetime import date, datetime, timedelta
import math
import statistics
from typing import Any

from earnings_readthrough.config import ProtocolConfig
from earnings_readthrough.graph.tnic_pit import (
    PointInTimeGraphSnapshot,
    TargetGraphStats,
    build_pit_competitor_graph,
    extract_active_10k_fingerprint,
)
from earnings_readthrough.pit_clock import (
    EarningsReleaseTimestamps,
    end_of_day_et,
    evaluate_peer_target_clock,
    parse_edgar_acceptance_et,
    resolve_target_earliest_reveal,
)

EMBEDDING_KEYS_EXCLUDED_FROM_EDGES = frozenset({"release_embedding", "driver_span_embedding"})


@dataclass(frozen=True)
class AssembledPanel:
    """Flat Parquet-ready relational representation of an assembled point-in-time panel."""

    clock_mode: str
    tau_offset_days: int | None
    allow_staggered_bellwethers: bool
    target_rows: list[dict[str, Any]]
    peer_edges: list[dict[str, Any]]
    graph_diagnostics: dict[str, Any]


def monthly_pit_graph_cutoff(period_end: date) -> date:
    """Map any fiscal `period_end` to a shared monthly 10-K graph cutoff strictly `<= period_end`.

    - Calendar month-end (`2024-06-30`, `2024-07-31`, `2024-09-30`) -> exact `period_end`.
    - Late-month 52/53-week Friday/Saturday (`day >= 25`, e.g. `2024-06-28`) -> `YYYY-MM-25`.
    - Early-month 52/53-week spill (`day < 25`, e.g. `2024-08-03`, `2025-01-03`) -> prior month-end
      (`2024-07-31`, `2024-12-31`).
    """
    last_dom = calendar.monthrange(period_end.year, period_end.month)[1]
    if period_end.day == last_dom:
        return period_end
    if period_end.day >= 25:
        return date(period_end.year, period_end.month, 25)
    return period_end - timedelta(days=period_end.day)


def _parse_opt_date(val: Any) -> date | None:
    if val is None or val == "" or (isinstance(val, float) and math.isnan(val)):
        return None
    return date.fromisoformat(str(val)[:10])


def _parse_opt_dt_et(val: Any, fallback_d: date | None = None) -> datetime | None:
    if val is None or val == "" or (isinstance(val, float) and math.isnan(val)):
        return None
    return parse_edgar_acceptance_et(str(val), fallback_d)


def precompute_monthly_pit_graphs(
    universe_rows: list[dict[str, Any]],
    item1_rows: list[dict[str, Any]],
    cfg: ProtocolConfig,
    use_scipy_if_available: bool = True,
) -> dict[str, PointInTimeGraphSnapshot]:
    """Build monthly OpenTNIC-PIT graph snapshots for all unique cutoffs, deduplicating unchanged 10-K sets."""
    sic_by_cik: dict[str, int] = {}
    unique_cutoffs: set[date] = set()
    for u in universe_rows:
        sic_by_cik[str(u["cik"])] = int(u["sic"])
        pe = date.fromisoformat(str(u["period_end"])[:10])
        unique_cutoffs.add(monthly_pit_graph_cutoff(pe))

    graph_by_cutoff_iso: dict[str, PointInTimeGraphSnapshot] = {}
    snap_by_fingerprint: dict[tuple[tuple[str, str], ...], PointInTimeGraphSnapshot] = {}

    for cutoff in sorted(unique_cutoffs):
        c_iso = cutoff.isoformat()
        fp = extract_active_10k_fingerprint(item1_rows, cutoff)
        cached = snap_by_fingerprint.get(fp)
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
            sic_by_cik=sic_by_cik,
            as_of_date=cutoff,
            top_k=cfg.models.top_k_peers,
            use_scipy_if_available=use_scipy_if_available,
        )
        snap_by_fingerprint[fp] = snap
        graph_by_cutoff_iso[c_iso] = snap

    return graph_by_cutoff_iso


def rehydrate_panel_rows_from_tables(
    target_rows: list[dict[str, Any]],
    peer_edges: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Join flat `target_rows` and `peer_edges` into lightweight scalar `announced_peers` rows."""
    edges_by_row_id: dict[str, list[dict[str, Any]]] = {}
    for edge in peer_edges:
        rid = str(edge["row_id"])
        clean_edge = {k: v for k, v in edge.items() if k not in {"row_id", "target_idx"}}
        edges_by_row_id.setdefault(rid, []).append(clean_edge)

    out: list[dict[str, Any]] = []
    for trow in target_rows:
        rc = dict(trow)
        rc["announced_peers"] = edges_by_row_id.get(str(trow["row_id"]), [])
        out.append(rc)
    return out


def flatten_panel_rows_to_tables(
    panel_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split row-view panel into flat Parquet-native `(target_rows, peer_edges)`, stripping any embeddings."""
    target_rows: list[dict[str, Any]] = []
    peer_edges: list[dict[str, Any]] = []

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


def assemble_point_in_time_panel_tables(
    universe_rows: list[dict[str, Any]],
    release_rows: list[dict[str, Any]],
    item1_rows: list[dict[str, Any]],
    cfg: ProtocolConfig,
    clock_mode: str = "pre_target_3d",  # "pre_target_3d" | "first_peer_plus_1d"
    tau_offset_days: int = -3,
    allow_staggered_bellwethers: bool = True,
    graph_cache: dict[str, PointInTimeGraphSnapshot] | None = None,
) -> AssembledPanel:
    """Assemble flat `(target_rows, peer_edges)` under monthly PIT graphs and rolling peer lookup."""
    if clock_mode not in {"pre_target_3d", "first_peer_plus_1d"}:
        raise ValueError(f"Unknown clock_mode: {clock_mode}")

    releases_by_accn: dict[str, dict[str, Any]] = {
        str(r["accession_number"]): r for r in release_rows if r.get("accession_number")
    }

    # Index firm quarterly history sorted by period_end ordinal for fast bisect lookups
    by_cik: dict[str, list[dict[str, Any]]] = {}
    sic_by_cik: dict[str, int] = {}
    ciks_by_sic3: dict[int, list[str]] = {}

    for u in universe_rows:
        cik = str(u["cik"])
        sic = int(u["sic"])
        by_cik.setdefault(cik, []).append(u)
        if cik not in sic_by_cik:
            sic_by_cik[cik] = sic
            ciks_by_sic3.setdefault(sic // 10, []).append(cik)

    pe_ords_by_cik: dict[str, list[int]] = {}
    # Pre-parsed (pe_ord, first_filed_ord, yoy_pp, rev_usd) tuples per CIK for 40x faster PIT history checks
    hist_tuples_by_cik: dict[str, list[tuple[int, int, float | None, float, dict[str, Any]]]] = {}

    for cik, rows in by_cik.items():
        rows.sort(key=lambda r: str(r["period_end"])[:10])
        ords: list[int] = []
        htuples: list[tuple[int, int, float | None, float, dict[str, Any]]] = []
        for r in rows:
            pe_ord = date.fromisoformat(str(r["period_end"])[:10]).toordinal()
            ff_ord = date.fromisoformat(str(r["xbrl_first_filed_date"])[:10]).toordinal()
            raw_yoy = r.get("xbrl_yoy_growth_pp")
            yoy_val = (
                None
                if raw_yoy is None or (isinstance(raw_yoy, float) and math.isnan(raw_yoy))
                else float(raw_yoy)
            )
            rev_val = float(r.get("xbrl_revenue_usd") or 0.0)
            ords.append(pe_ord)
            htuples.append((pe_ord, ff_ord, yoy_val, rev_val, r))
        pe_ords_by_cik[cik] = ords
        hist_tuples_by_cik[cik] = htuples

    # Pre-build EarningsReleaseTimestamps per (cik, period_end_str)
    event_meta: dict[tuple[str, str], dict[str, Any]] = {}
    ordered_universe: list[dict[str, Any]] = []

    for u in universe_rows:
        cik = str(u["cik"])
        pe_str = str(u["period_end"])[:10]
        pe = date.fromisoformat(pe_str)
        anchor = pe - timedelta(days=6)
        cal_q = f"{anchor.year}Q{(anchor.month - 1) // 3 + 1}"
        u_copy = dict(u)
        u_copy["period_end"] = pe_str
        u_copy["calendar_quarter"] = cal_q
        ordered_universe.append(u_copy)

        acc8 = u.get("eight_k_accession")
        rel = releases_by_accn.get(str(acc8)) if acc8 else None
        fdate8 = _parse_opt_date(u.get("eight_k_filing_date"))
        acc8_et = _parse_opt_dt_et(u.get("eight_k_acceptance_et"), fdate8)
        rdate8 = _parse_opt_date(u.get("eight_k_report_date"))
        prelim_d = _parse_opt_date(u.get("prelim_8k_date"))
        fdate10 = _parse_opt_date(u.get("ten_qk_filing_date"))
        acc10_et = _parse_opt_dt_et(u.get("ten_qk_acceptance_et"), fdate10)

        item202_d = _parse_opt_date(rel.get("item202_issue_date")) if rel else None
        ex99_d = _parse_opt_date(rel.get("ex99_dateline_date")) if rel else None

        ev_ts = EarningsReleaseTimestamps(
            cik=cik,
            ticker=str(u["ticker"]),
            period_end=pe,
            eight_k_accession=str(acc8) if acc8 else None,
            eight_k_filing_date=fdate8,
            eight_k_acceptance_et=acc8_et,
            eight_k_report_date=rdate8,
            item202_issue_date=item202_d,
            ex99_dateline_date=ex99_d,
            prelim_8k_date=prelim_d,
            ten_qk_filing_date=fdate10,
            ten_qk_acceptance_et=acc10_et,
        )
        event_meta[(cik, pe_str)] = {"ts": ev_ts, "rel": rel, "row": u_copy}

    ordered_universe.sort(key=lambda r: (str(r["period_end"]), str(r["cik"])))

    # Build or reuse monthly OpenTNIC-PIT graph snapshots
    graphs = (
        graph_cache
        if graph_cache is not None
        else precompute_monthly_pit_graphs(ordered_universe, item1_rows, cfg)
    )

    strict_max_d = cfg.clock.strict_period_end_alignment_max_days
    eff_staggered_win = (
        cfg.clock.staggered_bellwether_period_diff_days
        if allow_staggered_bellwethers
        else (9999, 9998)
    )
    max_lookback_pe_days = (
        max(strict_max_d, eff_staggered_win[1]) if allow_staggered_bellwethers else strict_max_d
    )

    clock_tag = (
        f"pre_target_{abs(tau_offset_days)}d"
        if clock_mode == "pre_target_3d"
        else "first_peer_plus_1d"
    )

    target_rows: list[dict[str, Any]] = []
    peer_edges: list[dict[str, Any]] = []

    for u in ordered_universe:
        y_target = u.get("xbrl_yoy_growth_pp")
        if y_target is None or (isinstance(y_target, float) and math.isnan(y_target)):
            continue

        cik_i = str(u["cik"])
        pe_i_str = str(u["period_end"])
        pe_i = date.fromisoformat(pe_i_str)
        pe_i_ord = pe_i.toordinal()
        t0_i = pe_i
        t0_i_ord = pe_i_ord

        # Strictly point-in-time monthly 10-K competitor graph snapshot (cutoff <= pe_i ALWAYS)
        g_cutoff = monthly_pit_graph_cutoff(pe_i)
        assert g_cutoff <= pe_i, f"PIT violation: graph cutoff {g_cutoff} > period_end {pe_i}"
        g_cutoff_iso = g_cutoff.isoformat()
        tnic_snap = graphs[g_cutoff_iso]
        t_stats: TargetGraphStats = tnic_snap.stats_by_target.get(
            cik_i, TargetGraphStats(total_rivals=0, tnic_hhi=1.0, top_k_excess_sim_sum=0.0)
        )

        meta_i = event_meta[(cik_i, pe_i_str)]
        ev_i: EarningsReleaseTimestamps = meta_i["ts"]
        try:
            rev_i = resolve_target_earliest_reveal(ev_i)
        except ValueError:
            continue
        if rev_i.has_conflict_warning:
            continue

        # 1. Strictly point-in-time own-history lags (only prior quarters whose 10-Q/10-K filed <= t0_i)
        hist_i = [
            ht
            for ht in hist_tuples_by_cik[cik_i]
            if ht[0] < pe_i_ord and ht[1] <= t0_i_ord and ht[2] is not None
        ]
        if len(hist_i) < 4:
            continue

        lags = [float(ht[2]) for ht in hist_i[-4:] if ht[2] is not None]
        y_lag4, y_lag3, y_lag2, y_lag1 = lags[0], lags[1], lags[2], lags[3]
        qoq_accel = y_lag1 - y_lag2

        recent_vals = [float(ht[2]) for ht in hist_i[-8:] if ht[2] is not None]
        diffs = [abs(recent_vals[k] - recent_vals[k - 1]) for k in range(1, len(recent_vals))]
        raw_sigma = statistics.mean(diffs) if diffs else cfg.models.surprise_volatility_floor_pp
        sigma_i = max(raw_sigma, cfg.models.surprise_volatility_floor_pp)

        # Prior-quarter management guidance (from t-1's 8-K filed <= t0_i)
        prev_q_row = hist_i[-1][4]
        prev_acc8 = prev_q_row.get("eight_k_accession")
        prev_rel = releases_by_accn.get(str(prev_acc8)) if prev_acc8 else None
        has_guidance = 0
        guidance_implied_yoy_pp = 0.0
        guidance_width_pp = 0.0

        if prev_rel and prev_rel.get("guidance_midpoint") is not None:
            prev_fdate = _parse_opt_date(prev_rel.get("filing_date"))
            if prev_fdate and prev_fdate <= t0_i:
                g_unit = prev_rel.get("guidance_unit")
                g_mid = float(prev_rel["guidance_midpoint"])
                g_lo = float(prev_rel["guidance_low"])
                g_hi = float(prev_rel["guidance_high"])
                if g_unit == "pct":
                    has_guidance = 1
                    guidance_implied_yoy_pp = g_mid
                    guidance_width_pp = g_hi - g_lo
                elif g_unit == "USD":
                    r_lag4_usd = hist_i[-4][3]
                    if r_lag4_usd > 0 and 0.25 <= (g_mid / r_lag4_usd) <= 4.0:
                        has_guidance = 1
                        guidance_implied_yoy_pp = 100.0 * (g_mid - r_lag4_usd) / r_lag4_usd
                        guidance_width_pp = 100.0 * (g_hi - g_lo) / r_lag4_usd

        # Prior-quarter (t-1) SIC-3 median YoY growth known strictly as of t0_i
        sic3_i = int(u["sic"]) // 10
        prior_sic3_vals: list[float] = []
        lo_prior_ord = pe_i_ord - 135
        hi_prior_ord = pe_i_ord - 45
        for other_cik in ciks_by_sic3.get(sic3_i, ()):
            if other_cik == cik_i:
                continue
            other_htuples = hist_tuples_by_cik[other_cik]
            other_ords = pe_ords_by_cik[other_cik]
            idx_lo = bisect_left(other_ords, lo_prior_ord)
            idx_hi = bisect_left(other_ords, hi_prior_ord)
            best_yoy: float | None = None
            for k in range(idx_lo, idx_hi):
                _, ff_o, yoy_o, _, _ = other_htuples[k]
                if ff_o <= t0_i_ord and yoy_o is not None:
                    best_yoy = yoy_o
            if best_yoy is not None:
                prior_sic3_vals.append(best_yoy)
        prior_sic3_median = statistics.median(prior_sic3_vals) if prior_sic3_vals else y_lag1

        # 2. Rolling date-window candidate peer lookup across month & calendar-quarter boundaries
        tnic_edges = {
            e.peer_cik: e.normalized_weight for e in tnic_snap.peers_by_target.get(cik_i, ())
        }
        cand_peer_ciks = (set(tnic_edges.keys()) | set(ciks_by_sic3.get(sic3_i, ()))) - {cik_i}

        min_peer_pe_ord = pe_i_ord - max_lookback_pe_days
        max_peer_pe_ord = pe_i_ord + strict_max_d

        cand_peers: list[tuple[dict[str, Any], float, float]] = []
        for cik_j in sorted(cand_peer_ciks):
            ords_j = pe_ords_by_cik.get(cik_j)
            if not ords_j:
                continue
            j_lo = bisect_left(ords_j, min_peer_pe_ord)
            j_hi = bisect_right(ords_j, max_peer_pe_ord)
            if j_lo >= j_hi:
                continue
            # Select closest period_end if >1 stub existed in window
            best_j_row = min(
                (by_cik[cik_j][idx_j] for idx_j in range(j_lo, j_hi)),
                key=lambda rj: abs(pe_i_ord - date.fromisoformat(str(rj["period_end"])[:10]).toordinal()),
            )
            w_tnic = tnic_edges.get(cik_j, 0.0)
            is_sic3 = 1.0 if (sic_by_cik.get(cik_j, 0) // 10) == sic3_i else 0.0
            if w_tnic > 0.0 or is_sic3 > 0.0:
                cand_peers.append((best_j_row, w_tnic, is_sic3))

        # 3. Determine canonical decision freeze clock tau_et (strictly < rev_i.earliest_reveal_et!)
        eff_safety_buffer_days = cfg.clock.target_safety_buffer_days
        if clock_mode == "pre_target_3d":
            if tau_offset_days >= 0:
                raise ValueError(f"tau_offset_days must be < 0; got {tau_offset_days}")
            tau_date = rev_i.earliest_reveal_et.date() + timedelta(days=tau_offset_days)
            tau_et = end_of_day_et(tau_date)
            # When probing tau_offset_days == -1 (end of calendar day D-1 before reveal day D),
            # tau_et is already < target_earliest_reveal_et; relax full-day buffer to 0d for that grid point.
            if abs(tau_offset_days) <= cfg.clock.target_safety_buffer_days:
                eff_safety_buffer_days = 0
        else:
            # first_peer_plus_1d: earliest TNIC peer that genuinely reported ahead of Target i's safety window!
            valid_trigger_taus: list[datetime] = []
            for cand_u, w_tnic, _ in cand_peers:
                if w_tnic <= 0.0:
                    continue
                ev_j: EarningsReleaseTimestamps = event_meta[
                    (str(cand_u["cik"]), str(cand_u["period_end"])[:10])
                ]["ts"]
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
                # Target i is the first reporter in its product cluster: keep row at pre-reveal baseline clock
                # so its out-of-sample M1 forecast populates m1_lookup for later followers!
                fallback_d = rev_i.earliest_reveal_et.date() - timedelta(
                    days=max(eff_safety_buffer_days + 1, 2)
                )
                tau_et = end_of_day_et(fallback_d)

        assert tau_et < rev_i.earliest_reveal_et, (
            f"Clock leak: tau_et={tau_et} >= target_reveal={rev_i.earliest_reveal_et}"
        )

        # 4. Filter peers strictly available at tau_et via evaluate_peer_target_clock
        target_idx = len(target_rows)
        row_id = f"{cik_i}_{pe_i_str}_{clock_tag}"
        tau_date_ord = tau_et.date().toordinal()

        row_edges: list[dict[str, Any]] = []
        for cand_u, w_tnic, is_sic3 in cand_peers:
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

            # Strictly as-announced peer YoY revenue growth known at tau_et
            peer_yoy: float | None = None
            if rel_j and rel_j.get("ex99_table_yoy_pp") is not None and not (
                isinstance(rel_j.get("ex99_table_yoy_pp"), float)
                and math.isnan(rel_j["ex99_table_yoy_pp"])
            ):
                peer_yoy = float(rel_j["ex99_table_yoy_pp"])
            elif rel_j and rel_j.get("ex99_table_revenue_usd") is not None:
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
                if cand_u.get("xbrl_yoy_growth_pp") is not None:
                    peer_yoy = float(cand_u["xbrl_yoy_growth_pp"])

            if peer_yoy is None or math.isnan(peer_yoy):
                continue

            org_wedge = 0.0
            has_org_wedge = 0
            if rel_j and rel_j.get("organic_or_cc_growth_pp") is not None and not (
                isinstance(rel_j.get("organic_or_cc_growth_pp"), float)
                and math.isnan(rel_j["organic_or_cc_growth_pp"])
            ):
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
                    "w_tnic": round(w_tnic, 6),
                    "is_sic3": is_sic3,
                    "peer_as_announced_yoy_pp": round(peer_yoy, 4),
                    "has_organic_wedge": has_org_wedge,
                    "organic_minus_gaap_wedge_pp": round(org_wedge, 4),
                }
            )

        peer_edges.extend(row_edges)
        target_rows.append(
            {
                "row_id": row_id,
                "target_idx": target_idx,
                "cik": cik_i,
                "ticker": str(u["ticker"]),
                "sector": str(u["sector"]),
                "sic": int(u["sic"]),
                "sic2": int(u["sic"]) // 100,
                "sic3": sic3_i,
                "calendar_quarter": str(u["calendar_quarter"]),
                "tau_month": tau_et.strftime("%Y-%m"),
                "split_name": str(u["split_name"]),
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
                "tau_offset_days": tau_offset_days if clock_mode == "pre_target_3d" else None,
                "y_target_pp": float(y_target),
                "y_lag1_pp": y_lag1,
                "y_lag2_pp": y_lag2,
                "y_lag3_pp": y_lag3,
                "y_lag4_pp": y_lag4,
                "qoq_accel_pp": qoq_accel,
                "sigma_i_pp": round(sigma_i, 4),
                "log_ttm_rev": round(math.log(max(float(u["trailing_4q_revenue_usd_pit"]), 1.0)), 4),
                "prior_sic3_median_pp": round(prior_sic3_median, 4),
                "has_prior_guidance": has_guidance,
                "prior_guidance_yoy_pp": round(guidance_implied_yoy_pp, 4),
                "prior_guidance_width_pp": round(guidance_width_pp, 4),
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

    graph_diagnostics = {
        "clock_mode": clock_mode,
        "tau_offset_days": tau_offset_days if clock_mode == "pre_target_3d" else None,
        "allow_staggered_bellwethers": allow_staggered_bellwethers,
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
    }

    return AssembledPanel(
        clock_mode=clock_mode,
        tau_offset_days=tau_offset_days if clock_mode == "pre_target_3d" else None,
        allow_staggered_bellwethers=allow_staggered_bellwethers,
        target_rows=target_rows,
        peer_edges=peer_edges,
        graph_diagnostics=graph_diagnostics,
    )


def assemble_both_canonical_clocks(
    universe_rows: list[dict[str, Any]],
    release_rows: list[dict[str, Any]],
    item1_rows: list[dict[str, Any]],
    cfg: ProtocolConfig,
    allow_staggered_bellwethers: bool = True,
    graph_cache: dict[str, PointInTimeGraphSnapshot] | None = None,
) -> dict[str, AssembledPanel]:
    """Assemble both `pre_target_3d` and `first_peer_plus_1d` panels sharing one monthly 10-K graph cache."""
    shared_graphs = (
        graph_cache
        if graph_cache is not None
        else precompute_monthly_pit_graphs(universe_rows, item1_rows, cfg)
    )
    return {
        "pre_target_3d": assemble_point_in_time_panel_tables(
            universe_rows=universe_rows,
            release_rows=release_rows,
            item1_rows=item1_rows,
            cfg=cfg,
            clock_mode="pre_target_3d",
            tau_offset_days=-3,
            allow_staggered_bellwethers=allow_staggered_bellwethers,
            graph_cache=shared_graphs,
        ),
        "first_peer_plus_1d": assemble_point_in_time_panel_tables(
            universe_rows=universe_rows,
            release_rows=release_rows,
            item1_rows=item1_rows,
            cfg=cfg,
            clock_mode="first_peer_plus_1d",
            allow_staggered_bellwethers=allow_staggered_bellwethers,
            graph_cache=shared_graphs,
        ),
    }


def assemble_point_in_time_panel(
    universe_rows: list[dict[str, Any]],
    release_rows: list[dict[str, Any]],
    item1_rows: list[dict[str, Any]],
    cfg: ProtocolConfig,
    clock_mode: str = "pre_target_3d",  # "pre_target_3d" | "first_peer_plus_1d"
    tau_offset_days: int = -3,
    allow_staggered_bellwethers: bool = True,
    graph_cache: dict[str, PointInTimeGraphSnapshot] | None = None,
) -> list[dict[str, Any]]:
    """Pure-Python point-in-time panel assembler returning lightweight scalar row views."""
    panel = assemble_point_in_time_panel_tables(
        universe_rows=universe_rows,
        release_rows=release_rows,
        item1_rows=item1_rows,
        cfg=cfg,
        clock_mode=clock_mode,
        tau_offset_days=tau_offset_days,
        allow_staggered_bellwethers=allow_staggered_bellwethers,
        graph_cache=graph_cache,
    )
    return rehydrate_panel_rows_from_tables(panel.target_rows, panel.peer_edges)
