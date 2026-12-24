""" Econometric Forecast Evaluation & Cross-Sectionally Robust Statistical Inference (V1 + V2).

Computes:
  - Equal-quarter-weighted and observation-weighted MAE, Huber loss, and volatility-scaled RMSE.
  - Paired error reductions `Delta_MAE(M_a vs M_b)` with:
      1. Multi-Quarter Circular Block Bootstrap 95% CIs (`block_size=2` primary, `block_size=4` sensitivity),
      2. Qu, Timmermann & Zhu (2024) Panel Equal Predictive Accuracy (EPA) test statistic,
      3. Newey-West HAC standard errors across quarterly paired differentials,
      4. Two-Way (Target CIK, Quarter) and Three-Way (Target CIK, Source CIK, Quarter) Clustered SEs.
  - Quarter-by-quarter paired differential breakdown (`quarterly_paired_gains_pp`, `positive_quarters_count`),
    distinct source concentration (`n_distinct_primary_sources`, `max_targets_per_source`),
    within-quarter Spearman Rank IC & ICIR, and directional surprise-revision hit rates.
  - Pre-registered 4-part V2 headline project decision check (`evaluate_v2_headline_decision_criteria`).
"""

from __future__ import annotations

import math
import random
import statistics
from typing import Any


def huber_loss_scalar(err: float, delta: float = 1.5) -> float:
    a = abs(err)
    return 0.5 * a * a if a <= delta else delta * (a - 0.5 * delta)


def _normal_two_sided_p(z_val: float) -> float:
    """Exact two-sided standard normal p-value using `math.erfc` (zero external dependencies)."""
    return min(1.0, max(0.0, math.erfc(abs(z_val) / math.sqrt(2.0))))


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


def three_way_clustered_mean_se(
    diffs: list[float],
    target_ids: list[str],
    source_ids: list[str],
    quarter_ids: list[str],
) -> tuple[float, float, float]:
    """Three-way Cameron-Gelbach-Miller (2011) clustered SE by (Target CIK, Primary Source CIK, Quarter).

    Explicitly accounts for shared bellwether announcements where one early reporter's disclosure
    triggers forecasts for multiple target competitors in the same quarter and across quarters.
    """
    n = len(diffs)
    if n < 2:
        return (diffs[0] if diffs else 0.0), 0.0, 0.0
    mean_d = sum(diffs) / n
    u = [d - mean_d for d in diffs]

    def _cluster_sum_sq(keys: list[str]) -> float:
        buckets: dict[str, float] = {}
        for ui, k in zip(u, keys):
            buckets[k] = buckets.get(k, 0.0) + ui
        g = len(buckets)
        adj = (g / max(g - 1, 1)) if g > 1 else 1.0
        return adj * sum(s * s for s in buckets.values())

    v_t = _cluster_sum_sq(target_ids)
    v_s = _cluster_sum_sq(source_ids)
    v_q = _cluster_sum_sq(quarter_ids)
    v_tq = _cluster_sum_sq([f"{t}|{q}" for t, q in zip(target_ids, quarter_ids)])
    v_sq = _cluster_sum_sq([f"{s}|{q}" for s, q in zip(source_ids, quarter_ids)])
    v_ts = _cluster_sum_sq([f"{t}|{s}" for t, s in zip(target_ids, source_ids)])
    v_tsq = _cluster_sum_sq([f"{t}|{s}|{q}" for t, s, q in zip(target_ids, source_ids, quarter_ids)])

    var_3way = v_t + v_s + v_q - v_tq - v_sq - v_ts + v_tsq
    var_safe = max(var_3way, v_q, v_s, 1e-12)
    se = math.sqrt(var_safe) / n
    t_stat = mean_d / se if se > 1e-12 else 0.0
    return mean_d, se, t_stat


def qu_timmermann_zhu_panel_epa_test(
    diffs: list[float],
    firm_ids: list[str],
    quarter_ids: list[str],
    max_lag: int = 2,
) -> tuple[float, float, float, float]:
    """Qu, Timmermann & Zhu (2024) Panel Equal Predictive Accuracy (EPA) test on equal-quarter loss diffs.

    Decomposes panel forecast differential variance into:
      1. Common time-shock / arbitrary cross-sectional dependence variance (Bartlett HAC across
         ordered quarterly cross-sectional means `d_q`), plus
      2. Cross-quarter idiosyncratic firm serial-correlation covariance across demeaned residuals
         `e_{i,q} = d_{i,q} - d_q` without double-counting within-quarter shocks.

    Returns `(quarter_equal_mean, panel_epa_se, panel_epa_t_stat, two_sided_p_value)`.
    """
    if not diffs:
        return 0.0, 0.0, 0.0, 1.0

    by_q: dict[str, list[tuple[str, float]]] = {}
    for d, fid, qid in zip(diffs, firm_ids, quarter_ids):
        by_q.setdefault(qid, []).append((fid, d))
    ordered_qs = sorted(by_q.keys())
    q_count = len(ordered_qs)
    if q_count < 2:
        m = sum(v for _, v in by_q[ordered_qs[0]]) / len(by_q[ordered_qs[0]])
        return m, 0.0, 0.0, 1.0

    q_means: list[float] = []
    firm_weighted_res_sum: dict[str, float] = {}
    within_q_diag_sum = 0.0

    for qid in ordered_qs:
        items = by_q[qid]
        nq = len(items)
        dq = sum(val for _, val in items) / nq
        q_means.append(dq)
        for fid, val in items:
            w_res = (val - dq) / nq
            firm_weighted_res_sum[fid] = firm_weighted_res_sum.get(fid, 0.0) + w_res
            within_q_diag_sum += w_res * w_res

    d_bar, hac_se, _ = newey_west_mean_se(q_means, max_lag=max_lag)
    var_time_hac = hac_se * hac_se
    # Cross-quarter within-firm serial covariance of demeaned loss differentials
    cross_q_firm_cov = (
        sum(s * s for s in firm_weighted_res_sum.values()) - within_q_diag_sum
    ) / (q_count * q_count)

    total_var = max(var_time_hac + max(cross_q_firm_cov, 0.0), var_time_hac, 1e-12)
    se = math.sqrt(total_var)
    t_stat = d_bar / se if se > 1e-12 else 0.0
    p_val = _normal_two_sided_p(t_stat)
    return d_bar, se, t_stat, p_val


def circular_block_bootstrap_ci(
    quarter_means: list[float],
    block_size: int = 2,
    n_boot: int = 5000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Circular block bootstrap across ordered quarterly differentials -> (ci_low_95, ci_high_95, two_sided_p).

    Resamples contiguous blocks of length `block_size` (wrapping `(start + offset) % Q` so edge quarters
    receive equal sampling weight to interior quarters) to preserve multi-quarter serial dependence.
    """
    q = len(quarter_means)
    if q == 0 or n_boot <= 0:
        return 0.0, 0.0, 1.0
    if q == 1:
        return quarter_means[0], quarter_means[0], 1.0

    b = max(1, min(int(block_size), q))
    n_blocks = (q + b - 1) // b
    rng = random.Random(seed)
    draws: list[float] = []

    for _ in range(n_boot):
        sampled: list[float] = []
        for _ in range(n_blocks):
            start = rng.randrange(q)
            for off in range(b):
                sampled.append(quarter_means[(start + off) % q])
                if len(sampled) == q:
                    break
            if len(sampled) == q:
                break
        draws.append(sum(sampled) / q)

    draws.sort()
    lo = draws[int(0.025 * n_boot)]
    hi = draws[min(int(0.975 * n_boot), n_boot - 1)]
    frac_le_zero = sum(1 for d in draws if d <= 0.0) / n_boot
    frac_ge_zero = sum(1 for d in draws if d >= 0.0) / n_boot
    p_two_sided = min(1.0, 2.0 * min(frac_le_zero, frac_ge_zero))
    return lo, hi, p_two_sided


def quarter_block_bootstrap_ci(
    quarter_means: list[float],
    n_boot: int = 5000,
    seed: int = 42,
    block_size: int = 2,
) -> tuple[float, float, float]:
    """Default 2-quarter circular block bootstrap CI (backward-compatible entrypoint)."""
    return circular_block_bootstrap_ci(
        quarter_means, block_size=block_size, n_boot=n_boot, seed=seed
    )


def compute_directional_revision_metrics(
    rows: list[dict[str, Any]],
    pred_col: str,
    baseline_col: str | None = None,
    min_revision_pp: float = 0.05,
) -> tuple[float, float, int]:
    """Evaluate how accurately `(pred - baseline)` predicts the direction of unexpected growth `(y - baseline)`."""
    if not rows or pred_col not in rows[0]:
        return 0.5, 0.5, 0
    if baseline_col is None:
        baseline_col = "pred_p_pp" if "pred_p_pp" in rows[0] else "pred_m1_pp"
    if baseline_col not in rows[0]:
        return 0.5, 0.5, 0

    active_hits = 0
    active_total = 0
    overall_acc = 0.0

    for r in rows:
        y = float(r["y_target_pp"])
        base = float(r[baseline_col])
        pred = float(r[pred_col])
        actual_surp = y - base
        rev = pred - base

        if abs(rev) < min_revision_pp or abs(actual_surp) < min_revision_pp:
            overall_acc += 0.5
        elif (rev > 0 and actual_surp > 0) or (rev < 0 and actual_surp < 0):
            active_hits += 1
            active_total += 1
            overall_acc += 1.0
        else:
            active_total += 1

    hit_rate = (active_hits / active_total) if active_total > 0 else 0.5
    overall_score = overall_acc / len(rows)
    return round(hit_rate, 4), round(overall_score, 4), active_total


def filter_evaluation_slice(
    rows: list[dict[str, Any]],
    split_names: tuple[str, ...],
    require_announced_peer: bool = True,
    min_abs_peer_srs: float = 0.0,
) -> list[dict[str, Any]]:
    """Select exact target-quarter slice (identical N across all models)."""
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
            if peers:
                max_srs = max((abs(float(p.get("peer_srs", 0.0))) for p in peers), default=0.0)
            else:
                max_srs = abs(float(r.get("primary_source_surprise_pp", 0.0))) / max(
                    float(r.get("sigma_i_pp", 5.0)), 1.0
                )
            if max_srs < min_abs_peer_srs:
                continue
        selected.append(r)
    return selected


def _resolve_primary_source_id(row: dict[str, Any]) -> str:
    src = row.get("primary_source_cik")
    if src:
        return str(src)
    peers = row.get("announced_peers") or []
    if peers and peers[0].get("peer_cik"):
        return str(peers[0]["peer_cik"])
    return str(row.get("cik", "unknown"))


def evaluate_model_ladder(
    rows: list[dict[str, Any]],
    model_keys: tuple[str, ...] = (
        "z",
        "p",
        "o",
        "n",
        "n_gbt",
        "a",
        "g_capacity",
        "g_dict",
        "g",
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
    """Score models on an identical firm-quarter slice with 2Q/4Q circular block bootstrap, QTZ EPA, and 3-way SEs."""
    n = len(rows)
    if n == 0:
        return {"n_obs": 0, "n_quarters": 0, "models": {}}

    by_q: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_q.setdefault(str(r["calendar_quarter"]), []).append(r)
    ordered_qs = sorted(by_q.keys())

    # Source concentration diagnostics across the scored slice
    source_counts: dict[str, int] = {}
    for r in rows:
        sid = _resolve_primary_source_id(r)
        source_counts[sid] = source_counts.get(sid, 0) + 1

    b_col = f"pred_{benchmark_key}_pp"
    rev_base_col = "pred_p_pp" if "pred_p_pp" in rows[0] else ("pred_m1_pp" if "pred_m1_pp" in rows[0] else None)

    models_report: dict[str, Any] = {}
    for mk in model_keys:
        col = f"pred_{mk}_pp"
        if col not in rows[0]:
            continue

        abs_errs = [abs(float(r["y_target_pp"]) - float(r[col])) for r in rows]
        vol_scaled_sq = [
            ((float(r["y_target_pp"]) - float(r[col])) / max(float(r.get("sigma_i_pp", 5.0)), 1.0)) ** 2
            for r in rows
        ]
        huber_errs = [
            huber_loss_scalar(
                (float(r["y_target_pp"]) - float(r[col])) / max(float(r.get("sigma_i_pp", 5.0)), 1.0)
            )
            for r in rows
        ]

        q_maes: list[float] = []
        q_paired_gains: list[float] = []
        q_rank_ics: list[float] = []

        for cal_q in ordered_qs:
            q_rows = by_q[cal_q]
            q_ae = [abs(float(r["y_target_pp"]) - float(r[col])) for r in q_rows]
            q_be = (
                [abs(float(r["y_target_pp"]) - float(r[b_col])) for r in q_rows]
                if b_col in q_rows[0]
                else q_ae
            )
            q_maes.append(sum(q_ae) / len(q_ae))
            q_paired_gains.append(sum(b - a for a, b in zip(q_ae, q_be)) / len(q_ae))

            if rev_base_col is not None and rev_base_col in q_rows[0]:
                actual_surp = [float(r["y_target_pp"]) - float(r[rev_base_col]) for r in q_rows]
                pred_rev = [float(r[col]) - float(r[rev_base_col]) for r in q_rows]
                ic = spearman_corr(pred_rev, actual_surp)
                if ic is not None:
                    q_rank_ics.append(ic)

        all_paired_gains = (
            [
                abs(float(r["y_target_pp"]) - float(r[b_col])) - abs(float(r["y_target_pp"]) - float(r[col]))
                for r in rows
            ]
            if b_col in rows[0]
            else [0.0] * len(rows)
        )
        firms = [str(r["cik"]) for r in rows]
        sources = [_resolve_primary_source_id(r) for r in rows]
        q_ids = [str(r["calendar_quarter"]) for r in rows]

        nw_mean, nw_se, nw_t = newey_west_mean_se(q_paired_gains)
        cl_mean, cl_se, cl_t = two_way_clustered_mean_se(all_paired_gains, firms, q_ids)
        _, cl3_se, cl3_t = three_way_clustered_mean_se(all_paired_gains, firms, sources, q_ids)
        _, qtz_se, qtz_t, qtz_p = qu_timmermann_zhu_panel_epa_test(all_paired_gains, firms, q_ids)

        ci2_lo, ci2_hi, boot2_p = circular_block_bootstrap_ci(
            q_paired_gains, block_size=2, n_boot=n_boot, seed=42
        )
        ci4_lo, ci4_hi, boot4_p = circular_block_bootstrap_ci(
            q_paired_gains, block_size=4, n_boot=n_boot, seed=43
        )
        hit_rate, sign_score, n_rev = compute_directional_revision_metrics(
            rows, col, baseline_col=rev_base_col
        )

        mean_ic = statistics.mean(q_rank_ics) if q_rank_ics else 0.0
        sd_ic = statistics.stdev(q_rank_ics) if len(q_rank_ics) >= 2 else 0.0
        icir = (mean_ic / sd_ic) if sd_ic > 1e-9 else 0.0
        pos_q_cnt = sum(1 for g_val in q_paired_gains if g_val > 0.0)

        models_report[mk] = {
            "pooled_mae_pp": round(sum(abs_errs) / n, 4),
            "quarter_equal_mae_pp": round(sum(q_maes) / len(q_maes), 4),
            "vol_scaled_rmse": round(math.sqrt(sum(vol_scaled_sq) / n), 4),
            "vol_scaled_huber": round(sum(huber_errs) / n, 4),
            "mean_quarterly_rank_ic": round(mean_ic, 4),
            "rank_icir": round(icir, 4),
            "directional_revision_hit_rate": hit_rate,
            "overall_revision_sign_score": sign_score,
            "active_revision_count": n_rev,
            f"paired_mae_gain_vs_{benchmark_key}_quarter_mean_pp": round(nw_mean, 4),
            "positive_quarters_count": pos_q_cnt,
            "positive_quarters_fraction": round(pos_q_cnt / len(q_paired_gains), 4),
            "quarterly_paired_gains_pp": {
                cq: round(gv, 4) for cq, gv in zip(ordered_qs, q_paired_gains)
            },
            "newey_west_se_pp": round(nw_se, 4),
            "newey_west_t_stat": round(nw_t, 3),
            "block_boot_95ci_pp": [round(ci2_lo, 4), round(ci2_hi, 4)],
            "block_boot_p_value": round(boot2_p, 4),
            "circular_2q_boot_95ci_pp": [round(ci2_lo, 4), round(ci2_hi, 4)],
            "circular_2q_boot_p_value": round(boot2_p, 4),
            "circular_4q_boot_95ci_pp": [round(ci4_lo, 4), round(ci4_hi, 4)],
            "circular_4q_boot_p_value": round(boot4_p, 4),
            "qtz_panel_epa_se_pp": round(qtz_se, 4),
            "qtz_panel_epa_t_stat": round(qtz_t, 3),
            "qtz_panel_epa_p_value": round(qtz_p, 4),
            f"paired_mae_gain_vs_{benchmark_key}_pooled_pp": round(cl_mean, 4),
            "two_way_cluster_se_pp": round(cl_se, 4),
            "two_way_cluster_t_stat": round(cl_t, 3),
            "three_way_cluster_se_pp": round(cl3_se, 4),
            "three_way_cluster_t_stat": round(cl3_t, 3),
        }

    return {
        "n_obs": n,
        "n_distinct_firms": len({str(r["cik"]) for r in rows}),
        "n_distinct_primary_sources": len(source_counts),
        "max_targets_per_source": max(source_counts.values()) if source_counts else 0,
        "n_quarters": len(ordered_qs),
        "benchmark": benchmark_key,
        "models": models_report,
    }


def evaluate_v2_headline_decision_criteria(
    ladder_report_vs_a: dict[str, Any],
    challenge1_shuffle_report: dict[str, Any] | None = None,
    practical_threshold_pp: float = 0.10,
) -> dict[str, Any]:
    """Evaluate the 4 pre-committed V2 empirical success criteria (Proposal Page 9)."""
    m_dict = ladder_report_vs_a.get("models", {})
    g_rep = m_dict.get("g", {})
    a_rep = m_dict.get("a", {})
    n_rep = m_dict.get("n", {})
    n_gbt_rep = m_dict.get("n_gbt", {})

    gain_g_vs_a = float(g_rep.get("paired_mae_gain_vs_a_quarter_mean_pp", 0.0))
    ci2 = g_rep.get("circular_2q_boot_95ci_pp", [0.0, 0.0])
    ci2_low = float(ci2[0]) if ci2 else 0.0

    mae_g = float(g_rep.get("quarter_equal_mae_pp", float("inf")))
    mae_a = float(a_rep.get("quarter_equal_mae_pp", float("inf")))
    mae_n = float(n_rep.get("quarter_equal_mae_pp", float("inf")))
    mae_n_gbt = float(n_gbt_rep.get("quarter_equal_mae_pp", float("inf"))) if n_gbt_rep else None

    c1_95 = None
    beats_shuffle_95 = False
    if isinstance(challenge1_shuffle_report, dict) and "shuffled_null_95th_pct_pp" in challenge1_shuffle_report:
        c1_95 = float(challenge1_shuffle_report["shuffled_null_95th_pct_pp"])
        beats_shuffle_95 = gain_g_vs_a > c1_95

    crit_1_accuracy = gain_g_vs_a > 0.0 and mae_g < mae_a
    crit_2_practical = gain_g_vs_a >= practical_threshold_pp
    crit_3_beats_numerical = mae_g < mae_n
    crit_4_ci_positive = ci2_low > 0.0

    all_passed = bool(
        crit_1_accuracy
        and crit_2_practical
        and crit_3_beats_numerical
        and crit_4_ci_positive
        and (beats_shuffle_95 if c1_95 is not None else True)
    )
    return {
        "headline_h1_supported": all_passed,
        "gain_g_vs_a_quarter_mean_pp": round(gain_g_vs_a, 4),
        "practical_threshold_pp": practical_threshold_pp,
        "criterion_1_g_improves_over_a": crit_1_accuracy,
        "criterion_2_meets_0_10pp_economic_hurdle": crit_2_practical,
        "criterion_3_g_beats_numerical_model_n": crit_3_beats_numerical,
        "g_also_beats_nonlinear_n_gbt": (mae_g < mae_n_gbt) if mae_n_gbt is not None else None,
        "criterion_4_circular_2q_ci_lower_gt_zero": crit_4_ci_positive,
        "circular_2q_boot_95ci_pp": ci2,
        "criterion_5_exceeds_challenge1_shuffle_95pct": beats_shuffle_95 if c1_95 is not None else None,
        "challenge1_shuffle_95th_pct_pp": round(c1_95, 4) if c1_95 is not None else None,
    }


def evaluate_hhi_and_alignment_interactions(
    scored_rows: list[dict[str, Any]],
    eval_splits: tuple[str, ...],
    n_boot: int = 500,
) -> dict[str, Any]:
    """Stratify M5 vs M3 gains by product-market concentration (`tnic_hhi`) and peer alignment cohort."""
    sl = filter_evaluation_slice(scored_rows, eval_splits, require_announced_peer=True)
    if not sl:
        return {"status": "empty_slice"}

    hhis = sorted(float(r.get("tnic_hhi", 1.0)) for r in sl)
    median_hhi = hhis[len(hhis) // 2]

    high_hhi = [r for r in sl if float(r.get("tnic_hhi", 1.0)) >= median_hhi]
    low_hhi = [r for r in sl if float(r.get("tnic_hhi", 1.0)) < median_hhi]
    strict_only_targets = [r for r in sl if int(r.get("num_staggered_peers", 0)) == 0]
    with_staggered_targets = [r for r in sl if int(r.get("num_staggered_peers", 0)) > 0]

    def _summarize(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"n_obs": 0}
        rep = evaluate_model_ladder(
            sub, model_keys=("m1", "m3", "m5_dict", "m5_core", "m5", "m6"), benchmark_key="m3", n_boot=n_boot
        )
        m5_d = rep["models"].get("m5", {})
        m3_d = rep["models"].get("m3", {})
        return {
            "n_obs": len(sub),
            "m3_mae_pp": m3_d.get("quarter_equal_mae_pp"),
            "m5_mae_pp": m5_d.get("quarter_equal_mae_pp"),
            "m5_gain_vs_m3_pp": m5_d.get("paired_mae_gain_vs_m3_quarter_mean_pp"),
            "m5_revision_hit_rate": m5_d.get("directional_revision_hit_rate"),
            "two_way_cluster_t_stat": m5_d.get("two_way_cluster_t_stat"),
        }

    return {
        "median_tnic_hhi_cutoff": round(median_hhi, 5),
        "high_concentration_oligopoly_hhi": _summarize(high_hhi),
        "low_concentration_dispersed_hhi": _summarize(low_hhi),
        "strict_aligned_peers_only": _summarize(strict_only_targets),
        "includes_staggered_bellwethers": _summarize(with_staggered_targets),
    }
