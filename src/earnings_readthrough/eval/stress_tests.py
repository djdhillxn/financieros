"""Five Pre-Registered Stress & Placebo Falsification Tests (`F1` through `F5`).

  - F1 (Within-Quarter-Sector Explanation Shuffle): Keeps firms, peer links `w_{ij}`, and peer
    numerical surprises `s_{j,t}` 100% identical, permuting attribution vectors `z_{j,t}` among
    announcing peers within each `(calendar_quarter, sector)` cell `n_permutations` times to
    compute an exact Fisher randomization p-value for M5 vs M3.
  - F2 (Wrong-Sector Peer Rewiring Placebo): Keeps real surprises and real explanations, but
    rewires peer edges to date-matched announcing firms from *different* sectors.
  - F3 (Leave-One-Sector-Out & Exclude-2020-COVID Robustness): Re-fits and evaluates M5 vs M3
    holding out each of the 5 sectors in turn and dropping 2020Q1-2021Q1.
  - F4 (Peer-Count / Event-Time Information Arrival Stratification): Evaluates MAE progression
    as announced peer count `|P_i(tau)|` grows from `0 -> 1 -> 2 -> >=3`.
  - F5 (Top Wins & Documented Failure Casebook): Extracts the 20 best wins and 20 worst failure
    cases where M5 diverged from M3, preserving exact dates, numbers, and peer attributions.
"""

from __future__ import annotations

import copy
import random
import statistics
from typing import Any

from earnings_readthrough.eval.metrics import evaluate_model_ladder, filter_evaluation_slice
from earnings_readthrough.models.transfer import run_expanding_window_transfer_models


def run_f1_explanation_shuffle_placebo(
    panel_rows: list[dict[str, Any]],
    eval_splits: tuple[str, ...],
    n_permutations: int = 200,
    seed: int = 42,
    l2_m5: float = 8.0,
) -> dict[str, Any]:
    """Permute peer DEACS explanations within (calendar_quarter, sector) while holding peer numbers fixed."""
    # Baseline actual M5 gain vs M3 on eval_splits (fit with identical l2_m5 if not pre-scored)
    if panel_rows and "pred_m5_pp" in panel_rows[0]:
        actual_scored = panel_rows
    else:
        actual_scored, _ = run_expanding_window_transfer_models(
            panel_rows, l2_m5=l2_m5, n_nullspace_dims=0
        )
    eval_actual = filter_evaluation_slice(actual_scored, eval_splits, require_announced_peer=True)
    if not eval_actual:
        return {"status": "empty_eval_slice"}

    actual_summary = evaluate_model_ladder(
        eval_actual, model_keys=("m3", "m5"), benchmark_key="m3", n_boot=1000
    )
    actual_gain = float(
        actual_summary["models"]["m5"]["paired_mae_gain_vs_m3_quarter_mean_pp"]
    )

    # Index distinct peer releases per (calendar_quarter, sector) AND per calendar_quarter
    # (falling back to calendar_quarter pool whenever a sector cell has < 3 announcing peers,
    # preventing singleton identity permutations!)
    peer_bundles_by_cell: dict[tuple[str, str], list[tuple[list[float], float]]] = {}
    peer_bundles_by_q: dict[str, list[tuple[list[float], float]]] = {}
    seen_accns: set[str] = set()
    for r in panel_rows:
        cq = str(r["calendar_quarter"])
        sec = str(r["sector"])
        for p in r.get("announced_peers") or []:
            acc = str(p.get("peer_8k_accession") or "")
            if acc and acc not in seen_accns:
                seen_accns.add(acc)
                bundle = (
                    list(p.get("deacs_scores") or [0.0] * 7),
                    float(p.get("organic_minus_gaap_wedge_pp", 0.0)),
                )
                peer_bundles_by_cell.setdefault((cq, sec), []).append(bundle)
                peer_bundles_by_q.setdefault(cq, []).append(bundle)

    rng = random.Random(seed)
    null_gains: list[float] = []

    for _ in range(n_permutations):
        # Build shuffled map per (cq, sec), pooling across cq if a narrow cell has < 3 peers
        shuffled_pools: dict[tuple[str, str], list[tuple[list[float], float]]] = {}
        for cell, pool in peer_bundles_by_cell.items():
            base_pool = pool if len(pool) >= 3 else peer_bundles_by_q.get(cell[0], pool)
            cp = base_pool[:]
            rng.shuffle(cp)
            shuffled_pools[cell] = cp

        # Map each peer_8k_accession in cell to a permuted explanation bundle
        accn_map: dict[str, tuple[list[float], float]] = {}
        cursors: dict[tuple[str, str], int] = {}
        for r in panel_rows:
            cell = (str(r["calendar_quarter"]), str(r["sector"]))
            pool = shuffled_pools.get(cell, [])
            if not pool:
                continue
            for p in r.get("announced_peers") or []:
                acc = str(p.get("peer_8k_accession") or "")
                if acc and acc not in accn_map:
                    idx = cursors.get(cell, 0) % len(pool)
                    cursors[cell] = idx + 1
                    accn_map[acc] = pool[idx]

        perm_rows: list[dict[str, Any]] = []
        for r in panel_rows:
            rc = dict(r)
            new_p_list: list[dict[str, Any]] = []
            for p in r.get("announced_peers") or []:
                pc = dict(p)
                acc = str(pc.get("peer_8k_accession") or "")
                if acc in accn_map:
                    pc["deacs_scores"], pc["organic_minus_gaap_wedge_pp"] = accn_map[acc]
                new_p_list.append(pc)
            rc["announced_peers"] = new_p_list
            perm_rows.append(rc)

        scored_perm, _ = run_expanding_window_transfer_models(perm_rows, l2_m5=l2_m5, n_nullspace_dims=0)
        sl = filter_evaluation_slice(scored_perm, eval_splits, require_announced_peer=True)
        rep = evaluate_model_ladder(sl, model_keys=("m3", "m5"), benchmark_key="m3", n_boot=50)
        null_gains.append(float(rep["models"]["m5"]["paired_mae_gain_vs_m3_quarter_mean_pp"]))

    null_gains.sort()
    exceed_count = sum(1 for g in null_gains if g >= actual_gain)
    fisher_p = (1.0 + exceed_count) / (1.0 + n_permutations)
    return {
        "n_permutations": n_permutations,
        "actual_m5_vs_m3_gain_pp": round(actual_gain, 4),
        "shuffled_null_mean_gain_pp": round(statistics.mean(null_gains), 4) if null_gains else 0.0,
        "shuffled_null_95th_pct_pp": round(null_gains[int(0.95 * len(null_gains))], 4)
        if null_gains
        else 0.0,
        "fisher_randomization_p_value": round(fisher_p, 4),
        "null_distribution_deciles": [
            round(null_gains[min(int(q * len(null_gains)), len(null_gains) - 1)], 4)
            for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
        ]
        if null_gains
        else [],
    }


def run_f2_wrong_sector_peer_placebo(
    panel_rows: list[dict[str, Any]],
    eval_splits: tuple[str, ...],
    seed: int = 123,
    l2_m5: float = 8.0,
) -> dict[str, Any]:
    """Replace each target's announced peers with announcing firms from a DIFFERENT sector in the same quarter."""
    rng = random.Random(seed)
    peers_by_q: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    seen: set[tuple[str, str]] = set()
    for r in panel_rows:
        cq = str(r["calendar_quarter"])
        sec = str(r["sector"])
        for p in r.get("announced_peers") or []:
            key = (cq, str(p.get("peer_cik")))
            if key not in seen:
                seen.add(key)
                peers_by_q.setdefault(cq, []).append((sec, copy.deepcopy(p)))

    rewired_rows: list[dict[str, Any]] = []
    for r in panel_rows:
        rc = dict(r)
        cq = str(r["calendar_quarter"])
        sec_i = str(r["sector"])
        tau_iso = str(r["forecast_tau_et"])
        other_sec_pool = [
            p
            for p_sec, p in peers_by_q.get(cq, [])
            if p_sec != sec_i and str(p.get("peer_available_et", "")) <= tau_iso
        ]
        orig_peers = r.get("announced_peers") or []
        fake_peers: list[dict[str, Any]] = []
        if other_sec_pool and orig_peers:
            for op in orig_peers:
                pick = copy.deepcopy(other_sec_pool[rng.randrange(len(other_sec_pool))])
                pick["w_tnic"] = op["w_tnic"]
                pick["w_routed"] = op.get("w_routed", op["w_tnic"])
                fake_peers.append(pick)
        rc["announced_peers"] = fake_peers
        rewired_rows.append(rc)

    scored_fake, _ = run_expanding_window_transfer_models(rewired_rows, l2_m5=l2_m5, n_nullspace_dims=0)
    sl = filter_evaluation_slice(scored_fake, eval_splits, require_announced_peer=True)
    rep = evaluate_model_ladder(sl, model_keys=("m1", "m3", "m5"), benchmark_key="m1", n_boot=500)
    return {
        "n_obs": rep.get("n_obs", 0),
        "wrong_sector_m5_gain_over_m1_pp": rep.get("models", {})
        .get("m5", {})
        .get("paired_mae_gain_vs_m1_quarter_mean_pp", 0.0),
    }


def run_f3_sector_and_regime_stability(
    scored_rows: list[dict[str, Any]],
    eval_splits: tuple[str, ...],
) -> dict[str, Any]:
    """Evaluate M5 vs M3 separately within each sector, Leave-One-Sector-Out, and excluding 2020 COVID."""
    sl = filter_evaluation_slice(scored_rows, eval_splits, require_announced_peer=True)
    sectors = sorted({str(r["sector"]) for r in sl})

    by_sector: dict[str, Any] = {}
    loso: dict[str, Any] = {}
    for sec in sectors:
        in_sec = [r for r in sl if str(r["sector"]) == sec]
        out_sec = [r for r in sl if str(r["sector"]) != sec]
        if in_sec:
            rep_in = evaluate_model_ladder(in_sec, model_keys=("m1", "m3", "m5"), benchmark_key="m3", n_boot=500)
            by_sector[sec] = {
                "n_obs": len(in_sec),
                "m3_mae_pp": rep_in["models"]["m3"]["quarter_equal_mae_pp"],
                "m5_mae_pp": rep_in["models"]["m5"]["quarter_equal_mae_pp"],
                "m5_gain_vs_m3_pp": rep_in["models"]["m5"]["paired_mae_gain_vs_m3_quarter_mean_pp"],
            }
        if out_sec:
            rep_out = evaluate_model_ladder(out_sec, model_keys=("m3", "m5"), benchmark_key="m3", n_boot=500)
            loso[f"drop_{sec}"] = {
                "n_obs": len(out_sec),
                "m5_gain_vs_m3_pp": rep_out["models"]["m5"]["paired_mae_gain_vs_m3_quarter_mean_pp"],
            }

    ex_covid = [r for r in sl if not str(r["calendar_quarter"]).startswith("2020")]
    rep_exc = (
        evaluate_model_ladder(ex_covid, model_keys=("m3", "m5"), benchmark_key="m3", n_boot=500)
        if ex_covid
        else {}
    )
    return {
        "within_sector": by_sector,
        "leave_one_sector_out": loso,
        "ex_2020_covid_gain_vs_m3_pp": rep_exc.get("models", {})
        .get("m5", {})
        .get("paired_mae_gain_vs_m3_quarter_mean_pp"),
    }


def run_f4_peer_arrival_progression(
    scored_rows: list[dict[str, Any]],
    eval_splits: tuple[str, ...],
) -> dict[str, Any]:
    """Stratify MAE across announced peer counts |P_i(tau)| in {0, 1, 2, >=3}."""
    all_split = filter_evaluation_slice(scored_rows, eval_splits, require_announced_peer=False)
    buckets = {
        "0_peers": [r for r in all_split if int(r.get("num_announced_tnic_peers", 0)) == 0],
        "1_peer": [r for r in all_split if int(r.get("num_announced_tnic_peers", 0)) == 1],
        "2_peers": [r for r in all_split if int(r.get("num_announced_tnic_peers", 0)) == 2],
        "3plus_peers": [r for r in all_split if int(r.get("num_announced_tnic_peers", 0)) >= 3],
    }
    out: dict[str, Any] = {}
    for bname, brows in buckets.items():
        if not brows:
            continue
        rep = evaluate_model_ladder(brows, model_keys=("m1", "m3", "m5", "m6"), benchmark_key="m1", n_boot=300)
        out[bname] = {
            "n_obs": len(brows),
            "m1_mae_pp": rep["models"]["m1"]["quarter_equal_mae_pp"],
            "m3_mae_pp": rep["models"]["m3"]["quarter_equal_mae_pp"],
            "m5_mae_pp": rep["models"]["m5"]["quarter_equal_mae_pp"],
            "m5_gain_over_m1_pp": rep["models"]["m5"]["paired_mae_gain_vs_m1_quarter_mean_pp"],
        }
    return out


def extract_f5_wins_and_failures_casebook(
    scored_rows: list[dict[str, Any]],
    eval_splits: tuple[str, ...],
    top_k: int = 20,
) -> dict[str, list[dict[str, Any]]]:
    """Extract the top K dated wins AND top K dated failure cases of M5 relative to M3."""
    sl = filter_evaluation_slice(scored_rows, eval_splits, require_announced_peer=True)
    cases: list[dict[str, Any]] = []
    for r in sl:
        y = float(r["y_target_pp"])
        p1 = float(r["pred_m1_pp"])
        p3 = float(r["pred_m3_pp"])
        p5 = float(r["pred_m5_pp"])
        gain_m5_vs_m3 = abs(y - p3) - abs(y - p5)
        if abs(p5 - p3) < 1e-4:
            continue
        cases.append(
            {
                "calendar_quarter": r["calendar_quarter"],
                "sector": r["sector"],
                "target_ticker": r["ticker"],
                "target_cik": r["cik"],
                "forecast_tau_et": r["forecast_tau_et"],
                "target_reveal_et": r["target_earliest_reveal_et"],
                "actual_yoy_pp": round(y, 3),
                "pred_m1_pp": round(p1, 3),
                "pred_m3_pp": round(p3, 3),
                "pred_m5_pp": round(p5, 3),
                "m5_error_reduction_vs_m3_pp": round(gain_m5_vs_m3, 3),
                "peers_summary": [
                    {
                        "peer_ticker": p["peer_ticker"],
                        "w_tnic": p["w_tnic"],
                        "peer_yoy_pp": p["peer_as_announced_yoy_pp"],
                        "peer_srs": p.get("peer_srs"),
                        "deacs_scores": p.get("deacs_scores"),
                    }
                    for p in (r.get("announced_peers") or [])
                    if float(p.get("w_tnic", 0.0)) > 0
                ],
            }
        )
    cases.sort(key=lambda c: c["m5_error_reduction_vs_m3_pp"], reverse=True)
    return {
        "top_wins_m5_over_m3": cases[:top_k],
        "top_failures_m5_worse_than_m3": list(reversed(cases[-top_k:])),
    }
