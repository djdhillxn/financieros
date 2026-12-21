"""Point-in-Time Forecasting Panel & Peer-Event Trajectory Assembler.

Joins `universe_quarters`, `releases_8k_parsed`, and quarterly `OpenTNIC-PIT` / `SIC-3` peer
graphs under the Asymmetric Four-Clock (`pit_clock.py`) to produce:
  1. Target own-history features (`y_{t-1..t-4}`, QoQ acceleration, trailing scale `sigma_i`,
     log TTM revenue, quarter seasonality, prior-quarter SIC-3 median growth, and prior-quarter
     management revenue guidance) — checking `filed <= t_0` on EVERY single feature.
  2. Certified announced peer sets `P_i(tau)` at canonical decision clocks (`pre_target_3d`
     and `first_peer_plus_1d`) and across the event-time arrival grid `tau in {-21,-14,-10,-7,-3,-1}d`.
  3. Strict separation of peer as-announced revenue (`ex99_table_yoy_pp` from 8-K accepted <= tau)
     so future 10-Q/10-K filings are never read before their own acceptance timestamps.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
import math
import statistics
from typing import Any

from earnings_readthrough.config import ProtocolConfig
from earnings_readthrough.graph.tnic_pit import PointInTimeGraphSnapshot, build_pit_competitor_graph
from earnings_readthrough.pit_clock import (
    EarningsReleaseTimestamps,
    end_of_day_et,
    evaluate_peer_target_clock,
    parse_edgar_acceptance_et,
    resolve_target_earliest_reveal,
)


def _quarter_bucket_cutoff(period_end: date) -> date:
    """Quarterly pre-season freeze date t_0 (exact target period_end)."""
    return period_end


def _parse_opt_date(val: Any) -> date | None:
    if val is None or val == "" or (isinstance(val, float) and math.isnan(val)):
        return None
    return date.fromisoformat(str(val)[:10])


def _parse_opt_dt_et(val: Any, fallback_d: date | None = None) -> datetime | None:
    if val is None or val == "" or (isinstance(val, float) and math.isnan(val)):
        return None
    return parse_edgar_acceptance_et(str(val), fallback_d)


def assemble_point_in_time_panel(
    universe_rows: list[dict[str, Any]],
    release_rows: list[dict[str, Any]],
    item1_rows: list[dict[str, Any]],
    cfg: ProtocolConfig,
    clock_mode: str = "pre_target_3d",  # "pre_target_3d" | "first_peer_plus_1d"
    tau_offset_days: int = -3,
) -> list[dict[str, Any]]:
    """Pure-Python point-in-time panel assembler (unit-testable locally & fast on 50k rows)."""
    releases_by_accn: dict[str, dict[str, Any]] = {
        str(r["accession_number"]): r for r in release_rows if r.get("accession_number")
    }

    # Index firm quarterly history sorted by period_end
    by_cik: dict[str, list[dict[str, Any]]] = {}
    sic_by_cik: dict[str, int] = {}
    for u in universe_rows:
        cik = str(u["cik"])
        by_cik.setdefault(cik, []).append(u)
        sic_by_cik[cik] = int(u["sic"])
    for cik in by_cik:
        by_cik[cik].sort(key=lambda r: str(r["period_end"]))

    # Pre-build EarningsReleaseTimestamps and as-announced peer YoY map per (cik, period_end)
    event_meta: dict[tuple[str, str], dict[str, Any]] = {}
    quarters_by_cal_q: dict[str, list[dict[str, Any]]] = {}

    for u in universe_rows:
        cik = str(u["cik"])
        pe_str = str(u["period_end"])
        pe = date.fromisoformat(pe_str)
        # Assign calendar-quarter cohort key (e.g. 2024Q2) anchoring end-of-quarter dates cleanly
        anchor = pe - timedelta(days=6)
        cal_q = f"{anchor.year}Q{(anchor.month - 1) // 3 + 1}"
        u_copy = dict(u)
        u_copy["calendar_quarter"] = cal_q
        quarters_by_cal_q.setdefault(cal_q, []).append(u_copy)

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

    # Build one OpenTNIC-PIT graph snapshot per calendar quarter cutoff (last day of prior quarter / period_end)
    graph_by_cal_q: dict[str, PointInTimeGraphSnapshot] = {}
    for cal_q, q_list in sorted(quarters_by_cal_q.items()):
        # Use median period_end of the calendar quarter as pre-season 10-K cutoff t_0
        pe_ords = sorted(date.fromisoformat(str(r["period_end"])).toordinal() for r in q_list)
        t0_date = date.fromordinal(pe_ords[len(pe_ords) // 2])
        graph_by_cal_q[cal_q] = build_pit_competitor_graph(
            item1_rows=item1_rows,
            sic_by_cik=sic_by_cik,
            as_of_date=t0_date,
            top_k=cfg.models.top_k_peers,
        )

    # Pre-compute prior-quarter SIC-3 known growth lookup helper
    assembled: list[dict[str, Any]] = []

    for cal_q, q_list in sorted(quarters_by_cal_q.items()):
        tnic_snap = graph_by_cal_q[cal_q]

        for u in q_list:
            y_target = u.get("xbrl_yoy_growth_pp")
            if y_target is None or (isinstance(y_target, float) and math.isnan(y_target)):
                continue
            cik_i = str(u["cik"])
            pe_i_str = str(u["period_end"])
            pe_i = date.fromisoformat(pe_i_str)
            t0_i = _quarter_bucket_cutoff(pe_i)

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
                h
                for h in by_cik[cik_i]
                if date.fromisoformat(str(h["period_end"])) < pe_i
                and date.fromisoformat(str(h["xbrl_first_filed_date"])) <= t0_i
                and h.get("xbrl_yoy_growth_pp") is not None
                and not (isinstance(h.get("xbrl_yoy_growth_pp"), float) and math.isnan(h["xbrl_yoy_growth_pp"]))
            ]
            if len(hist_i) < 4:
                continue

            lags = [float(h["xbrl_yoy_growth_pp"]) for h in hist_i[-4:]]  # [t-4, t-3, t-2, t-1]
            y_lag4, y_lag3, y_lag2, y_lag1 = lags[0], lags[1], lags[2], lags[3]
            qoq_accel = y_lag1 - y_lag2

            # Trailing volatility scale sigma_i from past known YoY changes (floored at surprise_volatility_floor_pp)
            recent_vals = [float(h["xbrl_yoy_growth_pp"]) for h in hist_i[-8:]]
            diffs = [abs(recent_vals[k] - recent_vals[k - 1]) for k in range(1, len(recent_vals))]
            raw_sigma = statistics.mean(diffs) if diffs else cfg.models.surprise_volatility_floor_pp
            sigma_i = max(raw_sigma, cfg.models.surprise_volatility_floor_pp)

            # Prior-quarter management guidance (from t-1's 8-K accepted <= t0_i)
            prev_q_row = hist_i[-1]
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
                        # Convert dollar midpoint to YoY % using t-4's already-filed revenue!
                        r_lag4_row = hist_i[-4]
                        r_lag4_usd = float(r_lag4_row["xbrl_revenue_usd"])
                        if r_lag4_usd > 0 and 0.25 <= (g_mid / r_lag4_usd) <= 4.0:
                            has_guidance = 1
                            guidance_implied_yoy_pp = 100.0 * (g_mid - r_lag4_usd) / r_lag4_usd
                            guidance_width_pp = 100.0 * (g_hi - g_lo) / r_lag4_usd

            # Prior-quarter (t-1) SIC-3 median YoY growth known strictly as of t0_i
            sic3_i = int(u["sic"]) // 10
            prior_sic3_vals: list[float] = []
            for other_cik, other_hist in by_cik.items():
                if other_cik == cik_i or (sic_by_cik.get(other_cik, 0) // 10) != sic3_i:
                    continue
                valid_oh = [
                    oh
                    for oh in other_hist
                    if pe_i - timedelta(days=135)
                    <= date.fromisoformat(str(oh["period_end"]))
                    < pe_i - timedelta(days=45)
                    and date.fromisoformat(str(oh["xbrl_first_filed_date"])) <= t0_i
                    and oh.get("xbrl_yoy_growth_pp") is not None
                ]
                if valid_oh:
                    prior_sic3_vals.append(float(valid_oh[-1]["xbrl_yoy_growth_pp"]))
            prior_sic3_median = statistics.median(prior_sic3_vals) if prior_sic3_vals else y_lag1

            # 2. Identify candidate TNIC peers and SIC-3 peers in the same quarter cohort
            tnic_edges = {e.peer_cik: e.normalized_weight for e in tnic_snap.peers_by_target.get(cik_i, ())}
            cand_peers: list[tuple[dict[str, Any], float, float]] = []
            for cand_u in q_list:
                cik_j = str(cand_u["cik"])
                if cik_j == cik_i:
                    continue
                w_tnic = tnic_edges.get(cik_j, 0.0)
                is_sic3 = 1.0 if (int(cand_u["sic"]) // 10) == sic3_i else 0.0
                if w_tnic > 0.0 or is_sic3 > 0.0:
                    cand_peers.append((cand_u, w_tnic, is_sic3))

            # Determine decision freeze clock tau_et
            if clock_mode == "pre_target_3d":
                tau_date = rev_i.earliest_reveal_et.date() + timedelta(days=tau_offset_days)
                tau_et = end_of_day_et(tau_date)
            elif clock_mode == "first_peer_plus_1d":
                # Find earliest eligible TNIC (or SIC-3) peer acceptance timestamp
                early_accepts: list[datetime] = []
                for cand_u, w_tnic, _ in cand_peers:
                    if w_tnic <= 0.0:
                        continue
                    ev_j = event_meta[(str(cand_u["cik"]), str(cand_u["period_end"]))]["ts"]
                    if ev_j.eight_k_acceptance_et is not None:
                        early_accepts.append(ev_j.eight_k_acceptance_et)
                if not early_accepts:
                    continue
                first_acc = min(early_accepts)
                tau_et = end_of_day_et(first_acc.date() + timedelta(days=1))
            else:
                raise ValueError(f"Unknown clock_mode: {clock_mode}")

            # 3. Filter peers strictly available at tau_et using evaluate_peer_target_clock
            announced_peers: list[dict[str, Any]] = []
            for cand_u, w_tnic, is_sic3 in cand_peers:
                cik_j = str(cand_u["cik"])
                pe_j_str = str(cand_u["period_end"])
                meta_j = event_meta[(cik_j, pe_j_str)]
                ev_j: EarningsReleaseTimestamps = meta_j["ts"]
                rel_j = meta_j["rel"]
                if ev_j.eight_k_acceptance_et is None:
                    continue

                chk = evaluate_peer_target_clock(
                    peer=ev_j,
                    target=ev_i,
                    forecast_tau_et=tau_et,
                    strict_period_max_days=cfg.clock.strict_period_end_alignment_max_days,
                    staggered_window_days=cfg.clock.staggered_bellwether_period_diff_days,
                    safety_buffer_days=cfg.clock.target_safety_buffer_days,
                    min_lead_days=cfg.clock.min_peer_lead_days,
                    max_lead_days=cfg.clock.max_peer_lead_days,
                )
                if not chk.eligible:
                    continue

                # Strictly as-announced peer YoY revenue growth known at tau_et:
                # 1) Prefer EX-99.1 3M table YoY parsed from the 8-K already accepted <= tau_et.
                # 2) If EX-99.1 table only had current 3M dollars, divide by j's t-4 XBRL revenue (filed 1 yr ago <= tau_et).
                # 3) Allow j's current XBRL YoY ONLY if j's 10-Q/10-K itself was accepted <= tau_et!
                peer_yoy: float | None = None
                if rel_j and rel_j.get("ex99_table_yoy_pp") is not None and not (
                    isinstance(rel_j.get("ex99_table_yoy_pp"), float)
                    and math.isnan(rel_j["ex99_table_yoy_pp"])
                ):
                    peer_yoy = float(rel_j["ex99_table_yoy_pp"])
                elif rel_j and rel_j.get("ex99_table_revenue_usd") is not None:
                    cur_tbl_usd = float(rel_j["ex99_table_revenue_usd"])
                    pe_j = date.fromisoformat(pe_j_str)
                    prior_j_rows = [
                        hj
                        for hj in by_cik[cik_j]
                        if 350 <= (pe_j - date.fromisoformat(str(hj["period_end"]))).days <= 378
                        and date.fromisoformat(str(hj["xbrl_first_filed_date"])) <= tau_et.date()
                        and float(hj["xbrl_revenue_usd"]) > 0
                    ]
                    if prior_j_rows:
                        r_j_lag4 = float(prior_j_rows[-1]["xbrl_revenue_usd"])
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
                announced_peers.append(
                    {
                        "peer_cik": cik_j,
                        "peer_ticker": str(cand_u["ticker"]),
                        "peer_period_end": pe_j_str,
                        "peer_8k_accession": str(ev_j.eight_k_accession),
                        "peer_available_et": chk.peer_available_et.isoformat() if chk.peer_available_et else "",
                        "age_at_tau_days": round(age_days, 3),
                        "w_tnic": round(w_tnic, 6),
                        "is_sic3": is_sic3,
                        "peer_as_announced_yoy_pp": round(peer_yoy, 4),
                        "has_organic_wedge": has_org_wedge,
                        "organic_minus_gaap_wedge_pp": round(org_wedge, 4),
                    }
                )

            assembled.append(
                {
                    "cik": cik_i,
                    "ticker": str(u["ticker"]),
                    "sector": str(u["sector"]),
                    "sic": int(u["sic"]),
                    "sic2": int(u["sic"]) // 100,
                    "sic3": sic3_i,
                    "calendar_quarter": cal_q,
                    "split_name": str(u["split_name"]),
                    "period_end": pe_i_str,
                    "fiscal_quarter_hint": str(u["fiscal_quarter_hint"]),
                    "latest_10k_accession_pit": u.get("latest_10k_accession_pit"),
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
                    "num_announced_tnic_peers": sum(1 for p in announced_peers if p["w_tnic"] > 0),
                    "num_announced_sic3_peers": sum(1 for p in announced_peers if p["is_sic3"] > 0),
                    "announced_peers": announced_peers,
                }
            )

    return assembled
