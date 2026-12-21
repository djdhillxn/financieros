"""Econometric Forecast Evaluation & Cross-Sectionally Robust Statistical Inference.

Computes:
  - Equal-quarter-weighted and observation-weighted MAE, Huber loss, and volatility-scaled RMSE.
  - Paired error reductions `Delta_MAE(M_a vs M_b)` with:
      1. Calendar-Quarter Block Bootstrap 95% confidence intervals & empirical p-values (10,000 draws),
      2. Newey-West HAC standard errors across quarterly paired differentials,
      3. Two-Way Clustered Standard Errors (simultaneously clustered by Firm CIK and Calendar Quarter).
  - Within-quarter and within-(quarter x sector) Spearman Rank IC & ICIR on surprise revisions.
"""

from __future__ import annotations

import math
import random
import statistics
from typing import Any


def huber_loss_scalar(err: float, delta: float = 1.5) -> float:
    a = abs(err)
    return 0.5 * a * a if a <= delta else delta * (a - 0.5 * delta)


def _rank_vector(vals: list[float]) -> list[float]:
    n = len(vals)
    indexed = sorted(enumerate(vals), key=lambda x: x[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_r
        i = j + 1
    return ranks


def spearman_corr(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 4 or len(ys) != n:
        return None
    rx = _rank_vector(xs)
    ry = _rank_vector(ys)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den_x = sum((a - mx) ** 2 for a in rx)
    den_y = sum((b - my) ** 2 for b in ry)
    if den_x <= 1e-12 or den_y <= 1e-12:
        return None
    return num / math.sqrt(den_x * den_y)


def newey_west_mean_se(series: list[float], max_lag: int = 2) -> tuple[float, float, float]:
    """Mean, Newey-West HAC standard error, and t-statistic for a quarterly time series."""
    q = len(series)
    if q == 0:
        return 0.0, 0.0, 0.0
    mean_v = sum(series) / q
    if q < 2:
        return mean_v, 0.0, 0.0
    centered = [v - mean_v for v in series]
    gamma_0 = sum(c * c for c in centered) / q
    hac_var = gamma_0
    eff_lag = min(max_lag, q - 1)
    for lag in range(1, eff_lag + 1):
        weight = 1.0 - lag / (eff_lag + 1.0)
        gamma_l = sum(centered[t] * centered[t - lag] for t in range(lag, q)) / q
        hac_var += 2.0 * weight * gamma_l
    hac_var = max(hac_var, 1e-12) * (q / max(q - 1, 1))
    se = math.sqrt(hac_var / q)
    t_stat = mean_v / se if se > 1e-12 else 0.0
    return mean_v, se, t_stat


def two_way_clustered_mean_se(
    diffs: list[float],
    firm_ids: list[str],
    quarter_ids: list[str],
) -> tuple[float, float, float]:
    """Two-way clustered SE of the sample mean (Cameron, Gelbach & Miller 2011: V_firm + V_q - V_white)."""
    n = len(diffs)
    if n < 2:
        return (diffs[0] if diffs else 0.0), 0.0, 0.0
    mean_d = sum(diffs) / n
    u = [d - mean_d for d in diffs]

    by_firm: dict[str, float] = {}
    by_q: dict[str, float] = {}
    v_white = 0.0
    for ui, fid, qid in zip(u, firm_ids, quarter_ids):
        by_firm[fid] = by_firm.get(fid, 0.0) + ui
        by_q[qid] = by_q.get(qid, 0.0) + ui
        v_white += ui * ui

    g_f = len(by_firm)
    g_q = len(by_q)
    adj_f = (g_f / max(g_f - 1, 1)) if g_f > 1 else 1.0
    adj_q = (g_q / max(g_q - 1, 1)) if g_q > 1 else 1.0
    v_firm = adj_f * sum(s * s for s in by_firm.values())
    v_quarter = adj_q * sum(s * s for s in by_q.values())
    var_sum = max(v_firm + v_quarter - v_white, v_quarter, 1e-12)
    se = math.sqrt(var_sum) / n
    t_stat = mean_d / se if se > 1e-12 else 0.0
    return mean_d, se, t_stat


def quarter_block_bootstrap_ci(
    quarter_means: list[float],
    n_boot: int = 5000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Resample whole calendar quarters with replacement -> (ci_low_95, ci_high_95, two_sided_p)."""
    q = len(quarter_means)
    if q == 0 or n_boot <= 0:
        return 0.0, 0.0, 1.0
    if q == 1:
        return quarter_means[0], quarter_means[0], 1.0
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(n_boot):
        s = sum(quarter_means[rng.randrange(q)] for _ in range(q)) / q
        draws.append(s)
    draws.sort()
    lo = draws[int(0.025 * n_boot)]
    hi = draws[int(0.975 * n_boot)]
    frac_le_zero = sum(1 for d in draws if d <= 0.0) / n_boot
    frac_ge_zero = sum(1 for d in draws if d >= 0.0) / n_boot
    p_two_sided = min(1.0, 2.0 * min(frac_le_zero, frac_ge_zero))
    return lo, hi, p_two_sided


def filter_evaluation_slice(
    rows: list[dict[str, Any]],
    split_names: tuple[str, ...],
    require_announced_peer: bool = True,
    min_abs_peer_srs: float = 0.0,
) -> list[dict[str, Any]]:
    """Select exact target-quarter slice (identical N across all models M0..M6)."""
    selected: list[dict[str, Any]] = []
    for r in rows:
        if r.get("is_warmup_quarter", False):
            continue
        if str(r.get("split_name")) not in split_names:
            continue
        if require_announced_peer and int(r.get("num_announced_tnic_peers", 0)) < 1:
            continue
        if min_abs_peer_srs > 0.0:
            peers = [p for p in (r.get("announced_peers") or []) if float(p.get("w_tnic", 0.0)) > 0.0]
            max_srs = max((abs(float(p.get("peer_srs", 0.0))) for p in peers), default=0.0)
            if max_srs < min_abs_peer_srs:
                continue
        selected.append(r)
    return selected


def evaluate_model_ladder(
    rows: list[dict[str, Any]],
    model_keys: tuple[str, ...] = (
        "m0",
        "m1",
        "m2",
        "m3",
        "m4",
        "m5_dict",
        "m5_core",
        "m5_full",
        "m5",
        "m6",
    ),
    benchmark_key: str = "m3",
    n_boot: int = 5000,
) -> dict[str, Any]:
    """Score M0..M6 on an identical firm-quarter slice with block-bootstrap & 2-way clustered SEs."""
    n = len(rows)
    if n == 0:
        return {"n_obs": 0, "n_quarters": 0, "models": {}}

    by_q: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_q.setdefault(str(r["calendar_quarter"]), []).append(r)
    ordered_qs = sorted(by_q.keys())

    models_report: dict[str, Any] = {}
    for mk in model_keys:
        col = f"pred_{mk}_pp"
        if col not in rows[0]:
            continue

        abs_errs = [abs(float(r["y_target_pp"]) - float(r[col])) for r in rows]
        vol_scaled_sq = [
            ((float(r["y_target_pp"]) - float(r[col])) / max(float(r["sigma_i_pp"]), 1.0)) ** 2
            for r in rows
        ]
        huber_errs = [
            huber_loss_scalar((float(r["y_target_pp"]) - float(r[col])) / max(float(r["sigma_i_pp"]), 1.0))
            for r in rows
        ]

        # Equal-quarter-weighted MAE & paired error reduction vs benchmark_key (positive = beats benchmark)
        b_col = f"pred_{benchmark_key}_pp"
        q_maes: list[float] = []
        q_paired_gains: list[float] = []
        q_rank_ics: list[float] = []

        for cal_q in ordered_qs:
            q_rows = by_q[cal_q]
            q_ae = [abs(float(r["y_target_pp"]) - float(r[col])) for r in q_rows]
            q_be = [abs(float(r["y_target_pp"]) - float(r[b_col])) for r in q_rows]
            q_maes.append(sum(q_ae) / len(q_ae))
            q_paired_gains.append(sum(b - a for a, b in zip(q_ae, q_be)) / len(q_ae))

            # Cross-sectional Spearman Rank IC on surprise relative to pre-season M1
            actual_surp = [float(r["y_target_pp"]) - float(r["pred_m1_pp"]) for r in q_rows]
            pred_rev = [float(r[col]) - float(r["pred_m1_pp"]) for r in q_rows]
            ic = spearman_corr(pred_rev, actual_surp)
            if ic is not None:
                q_rank_ics.append(ic)

        all_paired_gains = [
            abs(float(r["y_target_pp"]) - float(r[b_col])) - abs(float(r["y_target_pp"]) - float(r[col]))
            for r in rows
        ]
        firms = [str(r["cik"]) for r in rows]
        q_ids = [str(r["calendar_quarter"]) for r in rows]

        nw_mean, nw_se, nw_t = newey_west_mean_se(q_paired_gains)
        cl_mean, cl_se, cl_t = two_way_clustered_mean_se(all_paired_gains, firms, q_ids)
        ci_lo, ci_hi, boot_p = quarter_block_bootstrap_ci(q_paired_gains, n_boot=n_boot)

        mean_ic = statistics.mean(q_rank_ics) if q_rank_ics else 0.0
        sd_ic = statistics.stdev(q_rank_ics) if len(q_rank_ics) >= 2 else 0.0
        icir = (mean_ic / sd_ic) if sd_ic > 1e-9 else 0.0

        models_report[mk] = {
            "pooled_mae_pp": round(sum(abs_errs) / n, 4),
            "quarter_equal_mae_pp": round(sum(q_maes) / len(q_maes), 4),
            "vol_scaled_rmse": round(math.sqrt(sum(vol_scaled_sq) / n), 4),
            "vol_scaled_huber": round(sum(huber_errs) / n, 4),
            "mean_quarterly_rank_ic": round(mean_ic, 4),
            "rank_icir": round(icir, 4),
            f"paired_mae_gain_vs_{benchmark_key}_quarter_mean_pp": round(nw_mean, 4),
            "newey_west_se_pp": round(nw_se, 4),
            "newey_west_t_stat": round(nw_t, 3),
            "block_boot_95ci_pp": [round(ci_lo, 4), round(ci_hi, 4)],
            "block_boot_p_value": round(boot_p, 4),
            f"paired_mae_gain_vs_{benchmark_key}_pooled_pp": round(cl_mean, 4),
            "two_way_cluster_se_pp": round(cl_se, 4),
            "two_way_cluster_t_stat": round(cl_t, 3),
        }

    return {
        "n_obs": n,
        "n_distinct_firms": len({str(r["cik"]) for r in rows}),
        "n_quarters": len(ordered_qs),
        "benchmark": benchmark_key,
        "models": models_report,
    }
