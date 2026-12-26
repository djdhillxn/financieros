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


def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz continued fraction for regularized incomplete beta `I_x(a, b)`."""
    max_it = 200
    eps = 3.0e-14
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_it + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        del_v = d * c
        h *= del_v
        if abs(del_v - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    bt = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_two_sided_p(t_val: float, df: float) -> float:
    """Exact two-sided Student-t p-value with `df` (>0, real-valued) degrees of freedom (zero dependencies)."""
    if df <= 0.0 or math.isnan(t_val) or math.isnan(df):
        return 1.0
    if abs(t_val) < 1e-15:
        return 1.0
    if df >= 1.0e6:
        return _normal_two_sided_p(t_val)
    x = df / (df + t_val * t_val)
    return min(1.0, max(0.0, _betainc(0.5 * df, 0.5, x)))


def _linear_quantile(sorted_vals: list[float], q: float) -> float:
    """Symmetric Type-7 continuous linear quantile on pre-sorted values."""
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    q_clamped = min(1.0, max(0.0, float(q)))
    pos = q_clamped * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac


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


def bartlett_fixed_b_har_test(
    series: list[float],
    max_lag: int = 2,
) -> tuple[float, float, float, float, float]:
    """Demeaning-unbiased Fixed-b Bartlett HAR test on a quarterly series (Kiefer-Vogelsang 2005; Sun 2014).

    Corrects the exact finite-sample sample-mean centering bias of the Bartlett kernel
    `E[Omega_hat] / sigma^2 = (1 - 1/Q) - (2/Q^2) sum_{h=1}^{L} (1 - h/M)(Q - h)` (`M = L + 1`)
    and evaluates two-sided p-values under Sun (2014) Fixed-b Student-t degrees of freedom
    `nu_fb = min(Q - 1, max(1.0, 1.5 * Q / M))` (`L = 0 -> nu = Q - 1`).

    Returns `(mean_val, har_se, har_t_stat, two_sided_p_value, fixed_b_df)`.
    """
    q = len(series)
    if q == 0:
        return 0.0, 0.0, 0.0, 1.0, 0.0
    mean_v = sum(series) / q
    if q < 2:
        return mean_v, 0.0, 0.0, 1.0, 0.0
    centered = [v - mean_v for v in series]
    eff_lag = min(max(0, int(max_lag)), max(0, (q - 1) // 2))
    m_bw = float(eff_lag + 1)
    hac_raw = sum(c * c for c in centered) / q
    for lag in range(1, eff_lag + 1):
        weight = 1.0 - lag / m_bw
        gamma_l = sum(centered[t] * centered[t - lag] for t in range(lag, q)) / q
        hac_raw += 2.0 * weight * gamma_l

    demean_factor = (1.0 - 1.0 / q) - (2.0 / (q * q)) * sum(
        (1.0 - h / m_bw) * (q - h) for h in range(1, eff_lag + 1)
    )
    lrv = max(hac_raw, 1e-12) / max(demean_factor, 0.1)
    se = math.sqrt(lrv / q)
    t_stat = mean_v / se if se > 1e-12 else 0.0
    df_fb = float(q - 1) if eff_lag == 0 else min(float(q - 1), max(1.0, 1.5 * q / m_bw))
    p_val = student_t_two_sided_p(t_stat, df_fb)
    return mean_v, se, t_stat, p_val, df_fb


def ewc_har_mean_test(
    series: list[float],
    n_basis: int | None = None,
) -> tuple[float, float, float, float, int]:
    """Lazarus, Lewis, Stock & Watson (2018, JBES) Equal-Weighted Cosine (EWC) Fixed-b HAR t-test.

    Projects `{d_q}_{q=1}^Q` onto `B` Type-II Discrete Cosine Transform orthonormal basis vectors
    `psi_j(t) = sqrt(2/Q) cos(pi * j * (t + 0.5) / Q)` (`j = 1..B`), each algebraically orthogonal to
    the constant vector (`sum_t psi_j(t) == 0`), eliminating sample-mean centering bias and yielding
    an exact finite-sample `Student-t_B` null distribution under Gaussian white noise (`B = round(0.4 Q^{2/3})`).

    Returns `(mean_val, ewc_se, ewc_t_stat, two_sided_p_value, n_basis_used)`.
    """
    q = len(series)
    if q == 0:
        return 0.0, 0.0, 0.0, 1.0, 0
    mean_v = sum(series) / q
    if q < 2:
        return mean_v, 0.0, 0.0, 1.0, 0

    default_b = max(2, round(0.4 * (q ** (2.0 / 3.0))))
    b = int(n_basis) if n_basis is not None else default_b
    b = max(1, min(q - 1, b))

    proj_sq_sum = 0.0
    scale = math.sqrt(2.0 / q)
    for j in range(1, b + 1):
        s_j = sum(scale * math.cos(math.pi * j * (t + 0.5) / q) * series[t] for t in range(q))
        proj_sq_sum += s_j * s_j

    lrv = max(proj_sq_sum / b, 1e-12)
    se = math.sqrt(lrv / q)
    t_stat = mean_v / se if se > 1e-12 else 0.0
    p_val = student_t_two_sided_p(t_stat, float(b))
    return mean_v, se, t_stat, p_val, b


def newey_west_mean_se(series: list[float], max_lag: int = 2) -> tuple[float, float, float]:
    """Mean, demeaning-unbiased Bartlett HAC standard error, and t-statistic for a quarterly time series."""
    mean_v, se, t_stat, _, _ = bartlett_fixed_b_har_test(series, max_lag=max_lag)
    return mean_v, se, t_stat


def _normalize_obs_weights(n: int, weights: list[float] | None) -> list[float]:
    if weights is None:
        return [1.0 / n] * n if n > 0 else []
    if len(weights) != n:
        raise ValueError(f"Expected {n} observation weights, got {len(weights)}.")
    tot = sum(max(0.0, float(w)) for w in weights)
    if tot <= 0.0:
        return [1.0 / n] * n if n > 0 else []
    return [max(0.0, float(w)) / tot for w in weights]


def two_way_clustered_mean_se(
    diffs: list[float],
    firm_ids: list[str],
    quarter_ids: list[str],
    *,
    weights: list[float] | None = None,
) -> tuple[float, float, float]:
    """Two-way clustered SE of a (possibly equal-quarter-weighted) mean (Cameron, Gelbach & Miller 2011)."""
    n = len(diffs)
    if n < 2:
        return (diffs[0] if diffs else 0.0), 0.0, 0.0
    w_norm = _normalize_obs_weights(n, weights)
    mean_d = sum(wk * dk for wk, dk in zip(w_norm, diffs))
    # Weighted score contributions r_k = w_k * (d_k - mean_d), summing identically to 0
    r_scores = [wk * (dk - mean_d) for wk, dk in zip(w_norm, diffs)]

    by_firm: dict[str, float] = {}
    by_q: dict[str, float] = {}
    by_fq: dict[str, float] = {}
    for rk, fid, qid in zip(r_scores, firm_ids, quarter_ids):
        by_firm[fid] = by_firm.get(fid, 0.0) + rk
        by_q[qid] = by_q.get(qid, 0.0) + rk
        fq_k = f"{fid}|{qid}"
        by_fq[fq_k] = by_fq.get(fq_k, 0.0) + rk

    g_f = len(by_firm)
    g_q = len(by_q)
    g_fq = len(by_fq)
    adj_f = (g_f / max(g_f - 1, 1)) if g_f > 1 else 1.0
    adj_q = (g_q / max(g_q - 1, 1)) if g_q > 1 else 1.0
    adj_fq = (g_fq / max(g_fq - 1, 1)) if g_fq > 1 else 1.0
    v_firm = adj_f * sum(s * s for s in by_firm.values())
    v_quarter = adj_q * sum(s * s for s in by_q.values())
    v_fq = adj_fq * sum(s * s for s in by_fq.values())
    var_2way = max(v_firm + v_quarter - v_fq, v_quarter, 1e-12)
    se = math.sqrt(var_2way)
    t_stat = mean_d / se if se > 1e-12 else 0.0
    return mean_d, se, t_stat


def three_way_clustered_mean_se(
    diffs: list[float],
    target_ids: list[str],
    source_ids: list[str],
    quarter_ids: list[str],
    *,
    weights: list[float] | None = None,
) -> tuple[float, float, float]:
    """Three-way Cameron-Gelbach-Miller (2011) clustered SE by (Target CIK, Primary Source CIK, Quarter).

    Supports both observation-pooled (`weights=None`) and equal-quarter-weighted (`w_{i,q} = 1 / (Q N_q)`)
    inference so multi-way clustering tests Proposal Page 8's exact equal-quarter estimand `Delta`.
    """
    n = len(diffs)
    if n < 2:
        return (diffs[0] if diffs else 0.0), 0.0, 0.0
    w_norm = _normalize_obs_weights(n, weights)
    mean_d = sum(wk * dk for wk, dk in zip(w_norm, diffs))
    r_scores = [wk * (dk - mean_d) for wk, dk in zip(w_norm, diffs)]

    def _cluster_sum_sq(keys: list[str]) -> float:
        buckets: dict[str, float] = {}
        for rk, k in zip(r_scores, keys):
            buckets[k] = buckets.get(k, 0.0) + rk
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
    se = math.sqrt(var_safe)
    t_stat = mean_d / se if se > 1e-12 else 0.0
    return mean_d, se, t_stat


def decompose_qtz_common_vs_idiosyncratic_variance(
    diffs: list[float],
    firm_ids: list[str],
    quarter_ids: list[str],
    *,
    n_projections: int = 12,
) -> dict[str, float]:
    """Two-way alternating-projection diagnostic decomposition (`d_{i,q} = Delta + alpha_i + lambda_q + e_{i,q}`).

    Separates time-invariant firm heterogeneity (`alpha_i`), common quarterly time shocks (`lambda_q`),
    and two-way orthogonalized idiosyncratic residuals (`e_{i,q}`) without polluting or double-counting
    the Conditional Panel EPA variance of `bar{d} = (1/Q) sum_q d_q`.
    """
    n = len(diffs)
    if n == 0:
        return {
            "common_quarter_shock_var_pp2": 0.0,
            "firm_heterogeneity_var_pp2": 0.0,
            "two_way_idiosyncratic_var_pp2": 0.0,
            "two_way_idiosyncratic_lag1_autocov_pp2": 0.0,
        }
    grand = sum(diffs) / n
    res = [d - grand for d in diffs]
    q_idx_map: dict[str, list[int]] = {}
    f_idx_map: dict[str, list[int]] = {}
    for idx, (fid, qid) in enumerate(zip(firm_ids, quarter_ids)):
        q_idx_map.setdefault(qid, []).append(idx)
        f_idx_map.setdefault(fid, []).append(idx)

    q_eff = {qid: 0.0 for qid in q_idx_map}
    f_eff = {fid: 0.0 for fid in f_idx_map}
    for _ in range(max(2, n_projections)):
        for qid, idxs in q_idx_map.items():
            mq = sum(res[i] for i in idxs) / len(idxs)
            q_eff[qid] += mq
            for i in idxs:
                res[i] -= mq
        for fid, idxs in f_idx_map.items():
            mf = sum(res[i] for i in idxs) / len(idxs)
            f_eff[fid] += mf
            for i in idxs:
                res[i] -= mf

    q_var = sum(v * v for v in q_eff.values()) / max(len(q_eff) - 1, 1) if len(q_eff) > 1 else 0.0
    f_var = sum(v * v for v in f_eff.values()) / max(len(f_eff) - 1, 1) if len(f_eff) > 1 else 0.0
    idio_var = sum(r * r for r in res) / max(n - 1, 1) if n > 1 else 0.0

    ordered_qs = sorted(q_idx_map.keys())
    q_rank = {qid: pos for pos, qid in enumerate(ordered_qs)}
    by_firm_time: dict[str, list[tuple[int, float]]] = {}
    for idx, (fid, qid) in enumerate(zip(firm_ids, quarter_ids)):
        by_firm_time.setdefault(fid, []).append((q_rank[qid], res[idx]))
    lag1_prods: list[float] = []
    for pairs in by_firm_time.values():
        sp = sorted(pairs, key=lambda x: x[0])
        for k in range(1, len(sp)):
            if sp[k][0] == sp[k - 1][0] + 1:
                lag1_prods.append(sp[k][1] * sp[k - 1][1])
    lag1_cov = (sum(lag1_prods) / len(lag1_prods)) if lag1_prods else 0.0

    return {
        "common_quarter_shock_var_pp2": round(q_var, 5),
        "firm_heterogeneity_var_pp2": round(f_var, 5),
        "two_way_idiosyncratic_var_pp2": round(idio_var, 5),
        "two_way_idiosyncratic_lag1_autocov_pp2": round(lag1_cov, 5),
    }


def qu_timmermann_zhu_panel_epa_test(
    diffs: list[float],
    firm_ids: list[str],
    quarter_ids: list[str],
    max_lag: int = 2,
) -> tuple[float, float, float, float]:
    """Qu, Timmermann & Zhu (2024) Conditional Panel Equal Predictive Accuracy (EPA) test on equal-quarter diffs.

    Under common time shocks and arbitrary cross-sectional dependence within quarters (e.g., shared early
    peer disclosures), the Conditional Panel EPA test for `Delta = (1/Q) sum_{q=1}^Q d_q` is governed by
    the cross-sectional average series `{d_q}_{q=1}^Q`, which automatically averages out time-invariant
    firm heterogeneity `mu_i` (`sum_i mu_i = 0`) without double-counting within-firm serial covariance.
    Evaluates small-`Q` inference via demeaning-unbiased Fixed-b Bartlett HAR and Fixed-b Student-t p-values.

    Returns `(quarter_equal_mean, panel_epa_se, panel_epa_t_stat, two_sided_p_value)`.
    """
    if not diffs:
        return 0.0, 0.0, 0.0, 1.0

    by_q: dict[str, list[float]] = {}
    for d, _fid, qid in zip(diffs, firm_ids, quarter_ids):
        by_q.setdefault(qid, []).append(float(d))
    ordered_qs = sorted(by_q.keys())
    if len(ordered_qs) < 2:
        vals0 = by_q[ordered_qs[0]]
        return sum(vals0) / len(vals0), 0.0, 0.0, 1.0

    q_means = [sum(by_q[qid]) / len(by_q[qid]) for qid in ordered_qs]
    d_bar, se, t_stat, p_val, _ = bartlett_fixed_b_har_test(q_means, max_lag=max_lag)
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
    lo = _linear_quantile(draws, 0.025)
    hi = _linear_quantile(draws, 0.975)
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
        q_count_total = max(len(ordered_qs), 1)
        eq_q_weights = [1.0 / (q_count_total * len(by_q[qid])) for qid in q_ids]

        nw_mean, nw_se, nw_t, nw_p, qtz_df = bartlett_fixed_b_har_test(q_paired_gains, max_lag=2)
        _, ewc_se, ewc_t, ewc_p, ewc_df = ewc_har_mean_test(q_paired_gains)
        cl_mean, cl_se, cl_t = two_way_clustered_mean_se(all_paired_gains, firms, q_ids)
        _, cl3_se, cl3_t = three_way_clustered_mean_se(all_paired_gains, firms, sources, q_ids)
        _, cl2_eq_se, cl2_eq_t = two_way_clustered_mean_se(
            all_paired_gains, firms, q_ids, weights=eq_q_weights
        )
        _, cl3_eq_se, cl3_eq_t = three_way_clustered_mean_se(
            all_paired_gains, firms, sources, q_ids, weights=eq_q_weights
        )
        min_cl2_df = max(1, min(len(set(firms)), len(ordered_qs)) - 1) if len(ordered_qs) >= 2 else 0
        min_cl3_df = (
            max(1, min(len(set(firms)), len(set(sources)), len(ordered_qs)) - 1)
            if len(ordered_qs) >= 2
            else 0
        )
        cl2_eq_p = student_t_two_sided_p(cl2_eq_t, float(min_cl2_df)) if min_cl2_df > 0 else 1.0
        cl3_eq_p = student_t_two_sided_p(cl3_eq_t, float(min_cl3_df)) if min_cl3_df > 0 else 1.0
        _, qtz_se, qtz_t, qtz_p = qu_timmermann_zhu_panel_epa_test(all_paired_gains, firms, q_ids)
        qtz_decomp = decompose_qtz_common_vs_idiosyncratic_variance(all_paired_gains, firms, q_ids)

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
            "newey_west_p_value": round(nw_p, 4),
            "ewc_har_se_pp": round(ewc_se, 4),
            "ewc_har_t_stat": round(ewc_t, 3),
            "ewc_har_p_value": round(ewc_p, 4),
            "ewc_har_df": ewc_df,
            "block_boot_95ci_pp": [round(ci2_lo, 4), round(ci2_hi, 4)],
            "block_boot_p_value": round(boot2_p, 4),
            "circular_2q_boot_95ci_pp": [round(ci2_lo, 4), round(ci2_hi, 4)],
            "circular_2q_boot_p_value": round(boot2_p, 4),
            "circular_4q_boot_95ci_pp": [round(ci4_lo, 4), round(ci4_hi, 4)],
            "circular_4q_boot_p_value": round(boot4_p, 4),
            "qtz_panel_epa_se_pp": round(qtz_se, 4),
            "qtz_panel_epa_t_stat": round(qtz_t, 3),
            "qtz_panel_epa_p_value": round(qtz_p, 4),
            "qtz_panel_epa_fixed_b_df": round(qtz_df, 2),
            "qtz_variance_decomposition": qtz_decomp,
            "two_way_cluster_quarter_equal_se_pp": round(cl2_eq_se, 4),
            "two_way_cluster_quarter_equal_t_stat": round(cl2_eq_t, 3),
            "two_way_cluster_quarter_equal_p_value": round(cl2_eq_p, 4),
            "three_way_cluster_quarter_equal_se_pp": round(cl3_eq_se, 4),
            "three_way_cluster_quarter_equal_t_stat": round(cl3_eq_t, 3),
            "three_way_cluster_quarter_equal_p_value": round(cl3_eq_p, 4),
            "three_way_cluster_min_clusters_df": min_cl3_df,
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
    c1_valid = False
    beats_shuffle_95 = False
    if isinstance(challenge1_shuffle_report, dict) and "shuffled_null_95th_pct_pp" in challenge1_shuffle_report:
        n_mov_src = int(challenge1_shuffle_report.get("n_movable_sources", 0))
        n_mov_tgt = int(challenge1_shuffle_report.get("n_movable_eval_targets", 0))
        c1_95 = float(challenge1_shuffle_report["shuffled_null_95th_pct_pp"])
        if n_mov_src >= 2 and n_mov_tgt >= 1:
            c1_valid = True
            beats_shuffle_95 = gain_g_vs_a > c1_95

    crit_1_accuracy = gain_g_vs_a > 0.0 and mae_g < mae_a
    crit_2_practical = gain_g_vs_a >= practical_threshold_pp
    crit_3_beats_numerical = mae_g < mae_n
    crit_4_ci_positive = ci2_low > 0.0

    # Proposal Page 9: All four pre-committed criteria INCLUDING the Challenge 01 source-shuffle
    # 95th percentile hurdle are strictly required for a positive H1 headline claim.
    all_passed = bool(
        crit_1_accuracy
        and crit_2_practical
        and crit_3_beats_numerical
        and crit_4_ci_positive
        and c1_valid
        and beats_shuffle_95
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
        "challenge1_shuffle_valid_and_movable": c1_valid,
        "criterion_5_exceeds_challenge1_shuffle_95pct": beats_shuffle_95,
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
