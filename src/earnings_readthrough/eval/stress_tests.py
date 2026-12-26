"""Six Pre-Registered Stress, Placebo & Look-Ahead Falsification Tests (`F1` through `F6`).

  - F1 (Vectorized Within-Quarter-Sector Explanation Shuffle — `< 15s` for 1,000 Permutations):
    Keeps firms, peer links `w_{ij}`, and peer numerical surprises `s_{j,t}` 100% identical,
    permuting attribution vectors `z_{j,t}` among announcing peers within each `(calendar_quarter, sector)`
    cell `n_permutations` times using pre-indexed flat edge arrays and NumPy vectorization.
  - F2 (Wrong-Sector Peer Rewiring Placebo): Keeps real surprises and real explanations, but
    rewires peer edges to date-matched announcing firms from *different* sectors.
  - F3 (True Out-of-Sector Re-Fitted `LOSO` & Ex-2020 COVID Robustness): Truly re-fits the transfer
    gate across all expanding folds with each held-out sector completely excluded from training,
    scoring zero-shot generalization onto the held-out 5th sector.
  - F4 (Peer-Count Arrival Stratification): Evaluates MAE progression as `|P_i(tau)|` grows `0 -> 1 -> 2 -> >=3`.
  - F5 (Top Wins & Documented Failure Casebook): Extracts the top K dated wins and top K failure cases.
  - F6 (Empirical Look-Ahead Bias & Pre- vs. Post-Cutoff Decomposition, `RQ3`): Compares model gains
    before vs. strictly after `Qwen2.5-32B` / `ChronoBERT-20241231` pretraining cutoffs, plus direct
    Unneutered vs. Entity/Number-Neutered memorization wedge decay when unneutered runs are supplied.
"""

from __future__ import annotations

import copy
import math
import random
import statistics
import time
from typing import Any

from earnings_readthrough.eval.metrics import (
    evaluate_hhi_and_alignment_interactions,
    evaluate_model_ladder,
    filter_evaluation_slice,
)
from earnings_readthrough.models.linear_huber import RegularizedHuberModel
from earnings_readthrough.models.transfer import (
    M5_CORE_FEATURE_NAMES,
    M5_FEATURE_NAMES,
    build_m5_core_feature_vector,
    build_m5_feature_vector,
    run_expanding_window_transfer_models,
)

try:
    import numpy as _np  # type: ignore[import-not-found]
except ImportError:
    _np = None


def _resolve_fold_month(row: dict[str, Any]) -> str:
    tm = row.get("tau_month")
    if tm:
        return str(tm)[:7]
    return str(row["forecast_tau_et"])[:7]


def _run_f1_vectorized_numpy(
    panel_rows: list[dict[str, Any]],
    eval_splits_set: set[str],
    n_permutations: int,
    seed: int,
    l2_m5: float,
    primary_m5_variant: str,
    half_life_days: float,
    huber_delta: float,
    min_train_rows: int,
) -> list[float]:
    """Ultra-fast NumPy-vectorized 1,000x within-(quarter, sector) explanation shuffle (`< 15s` on 30k rows)."""
    assert _np is not None
    n_targets = len(panel_rows)
    decay_k = math.log(2.0) / max(half_life_days, 1.0)
    use_core = primary_m5_variant == "m5_core"
    p_dim = 5 if use_core else 19

    # 1. Index unique peer releases and build per-cell shuffle pools
    acc_to_uid: dict[str, int] = {}
    unique_z_list: list[list[float]] = []
    unique_wedge_list: list[float] = []
    uids_by_cell: dict[tuple[str, str], list[int]] = {}
    uids_by_q: dict[str, list[int]] = {}

    sigma_i_arr = _np.zeros(n_targets, dtype=_np.float64)
    y_target_arr = _np.zeros(n_targets, dtype=_np.float64)
    pred_m1_arr = _np.zeros(n_targets, dtype=_np.float64)
    pred_m3_arr = _np.zeros(n_targets, dtype=_np.float64)
    has_peer_arr = _np.zeros(n_targets, dtype=bool)
    is_warmup_arr = _np.zeros(n_targets, dtype=bool)
    reveal_dates: list[str] = []
    tau_dates: list[str] = []
    fold_keys: list[str] = []
    cal_qs: list[str] = []
    in_eval_arr = _np.zeros(n_targets, dtype=bool)

    # Edge-level flat buffers (only active TNIC edges w_tnic > 0)
    edge_t_idx: list[int] = []
    edge_u_idx: list[int] = []
    edge_norm_w: list[float] = []
    edge_srs: list[float] = []
    edge_sig_j: list[float] = []
    target_peer_counts = _np.zeros(n_targets, dtype=_np.float64)
    target_srs_disp = _np.zeros(n_targets, dtype=_np.float64)

    for t_i, r in enumerate(panel_rows):
        sig_i = float(r["sigma_i_pp"])
        sigma_i_arr[t_i] = sig_i
        y_target_arr[t_i] = float(r["y_target_pp"])
        pred_m1_arr[t_i] = float(r["pred_m1_pp"])
        pred_m3_arr[t_i] = float(r["pred_m3_pp"])
        is_w = bool(r.get("is_warmup_quarter", False))
        is_warmup_arr[t_i] = is_w
        reveal_dates.append(str(r["target_earliest_reveal_et"])[:10])
        tau_dates.append(str(r["forecast_tau_et"])[:10])
        fold_keys.append(_resolve_fold_month(r))
        cq = str(r["calendar_quarter"])
        sec = str(r["sector"])
        cal_qs.append(cq)

        t_peers = [p for p in (r.get("announced_peers") or []) if float(p.get("w_tnic", 0.0)) > 0.0]
        if t_peers:
            has_peer_arr[t_i] = True
            target_peer_counts[t_i] = len(t_peers)
            ws = [
                float(p["w_tnic"]) * math.exp(-decay_k * float(p.get("age_at_tau_days", 0.0)))
                for p in t_peers
            ]
            denom = max(sum(ws), 1.0)
            s_vals = [float(p["peer_srs"]) for p in t_peers]
            if len(s_vals) >= 2:
                ms = sum(s_vals) / len(s_vals)
                target_srs_disp[t_i] = math.sqrt(sum((s - ms) ** 2 for s in s_vals) / len(s_vals))

            for w_val, s_val, p in zip(ws, s_vals, t_peers):
                acc = str(p.get("peer_8k_accession") or f"{p['peer_cik']}_{p.get('peer_period_end', cq)}")
                uid = acc_to_uid.get(acc)
                if uid is None:
                    uid = len(unique_z_list)
                    acc_to_uid[acc] = uid
                    z_raw = list(p.get("deacs_scores") or [0.0] * 7)
                    if len(z_raw) < 7:
                        z_raw.extend([0.0] * (7 - len(z_raw)))
                    unique_z_list.append([float(x) for x in z_raw[:7]])
                    unique_wedge_list.append(float(p.get("organic_minus_gaap_wedge_pp", 0.0)))
                    uids_by_cell.setdefault((cq, sec), []).append(uid)
                    uids_by_q.setdefault(cq, []).append(uid)

                edge_t_idx.append(t_i)
                edge_u_idx.append(uid)
                edge_norm_w.append(w_val / denom)
                edge_srs.append(s_val)
                edge_sig_j.append(max(float(p.get("peer_sigma_pp", sig_i)), 1.0))

        if (not is_w) and (str(r.get("split_name")) in eval_splits_set) and has_peer_arr[t_i]:
            in_eval_arr[t_i] = True

    n_unique = len(unique_z_list)
    if n_unique == 0 or not edge_t_idx:
        return [0.0] * n_permutations

    base_z = _np.asarray(unique_z_list, dtype=_np.float64)  # (U, 7)
    base_wedge = _np.asarray(unique_wedge_list, dtype=_np.float64)  # (U,)

    e_t = _np.asarray(edge_t_idx, dtype=_np.int32)
    e_u = _np.asarray(edge_u_idx, dtype=_np.int32)
    e_nw = _np.asarray(edge_norm_w, dtype=_np.float64)
    e_srs = _np.asarray(edge_srs, dtype=_np.float64)
    e_inv_sig_j = 1.0 / _np.asarray(edge_sig_j, dtype=_np.float64)
    e_peer_cnt = target_peer_counts[e_t]

    log1p_cnt_scaled = sigma_i_arr * _np.log1p(target_peer_counts)
    disp_scaled = sigma_i_arr * target_srs_disp
    y_res_all = y_target_arr - pred_m1_arr
    m3_abs_err = _np.abs(y_target_arr - pred_m3_arr)

    # Pre-build monthly fold index pairs (train_idx_arr, cur_actionable_idx_arr) ONCE!
    by_fold_idx: dict[str, list[int]] = {}
    for idx_i, fk in enumerate(fold_keys):
        by_fold_idx.setdefault(fk, []).append(idx_i)
    ordered_folds = sorted(by_fold_idx.keys())

    fold_specs: list[tuple[Any, Any]] = []
    seen_history: list[int] = []
    for fk in ordered_folds:
        cur_list = by_fold_idx[fk]
        earliest_tau = min(tau_dates[i] for i in cur_list)
        tr_list = [
            hi
            for hi in seen_history
            if (not is_warmup_arr[hi]) and has_peer_arr[hi] and (reveal_dates[hi] < earliest_tau)
        ]
        cur_act = [ci for ci in cur_list if has_peer_arr[ci] and in_eval_arr[ci]]
        if len(tr_list) >= min_train_rows and cur_act:
            fold_specs.append((_np.asarray(tr_list, dtype=_np.int32), _np.asarray(cur_act, dtype=_np.int32)))
        seen_history.extend(cur_list)

    # Pre-group eval indices by calendar_quarter for exact quarter_equal_mae_pp
    eval_indices = _np.nonzero(in_eval_arr)[0]
    eval_q_groups: list[Any] = []
    by_eval_q: dict[str, list[int]] = {}
    for ei in eval_indices.tolist():
        by_eval_q.setdefault(cal_qs[ei], []).append(int(ei))
    for eq in sorted(by_eval_q.keys()):
        eval_q_groups.append(_np.asarray(by_eval_q[eq], dtype=_np.int32))

    # Group cells with >= 3 peers vs small cells falling back to quarter-wide pool
    shuffle_groups: list[list[int]] = []
    small_q_buckets: dict[str, list[int]] = {}
    for (cq, _), uids in uids_by_cell.items():
        if len(uids) >= 3:
            shuffle_groups.append(uids)
        else:
            small_q_buckets.setdefault(cq, []).extend(uids)
    for cq, s_uids in small_q_buckets.items():
        if len(s_uids) >= 2:
            shuffle_groups.append(s_uids)
        elif s_uids and len(uids_by_q.get(cq, [])) >= 2:
            # Borrow full quarter pool if only 1 singleton cell was small
            pass

    rng = random.Random(seed)
    pen_diag = _np.diag([0.0] + [l2_m5] * p_dim)
    eye_reg = 1e-10 * _np.eye(p_dim + 1)
    null_gains: list[float] = []

    for _ in range(n_permutations):
        perm_map = list(range(n_unique))
        for grp in shuffle_groups:
            shuffled_grp = grp[:]
            rng.shuffle(shuffled_grp)
            for orig_u, new_u in zip(grp, shuffled_grp):
                perm_map[orig_u] = new_u
        # Handle any singleton small cells by drawing from their calendar_quarter pool
        for cq, s_uids in small_q_buckets.items():
            if len(s_uids) == 1 and len(uids_by_q.get(cq, [])) >= 2:
                q_pool = uids_by_q[cq]
                perm_map[s_uids[0]] = q_pool[rng.randrange(len(q_pool))]

        p_arr = _np.asarray(perm_map, dtype=_np.int32)
        ez = base_z[p_arr[e_u]]  # (E, 7)
        ew = base_wedge[p_arr[e_u]] * e_inv_sig_j  # (E,)
        s_clean = _np.clip(e_srs + ew, -6.0, 6.0)
        acts = _np.minimum(_np.abs(ez), 1.0)
        ext_e = 0.5 * (ez[:, 0] + ez[:, 1])

        # Cross-peer concordance per target in O(E)
        sum_ext_t = _np.bincount(e_t, weights=ext_e, minlength=n_targets)
        concord_e = _np.where(
            e_peer_cnt >= 2.0,
            ext_e * ((sum_ext_t[e_t] - ext_e) / _np.maximum(e_peer_cnt - 1.0, 1.0)),
            0.0,
        )

        x_mat = _np.zeros((n_targets, p_dim), dtype=_np.float64)
        if use_core:
            shared_int = _np.maximum(_np.maximum(acts[:, 0], acts[:, 1]), acts[:, 6])
            comp_int = _np.maximum(acts[:, 2], acts[:, 4])
            inorg_int = acts[:, 5]
            direct_m = 0.50 * ez[:, 0] + 0.30 * ez[:, 1] + 0.20 * ez[:, 6]

            x_mat[:, 0] = _np.bincount(e_t, weights=e_nw * s_clean, minlength=n_targets)
            x_mat[:, 1] = _np.bincount(e_t, weights=e_nw * s_clean * shared_int, minlength=n_targets)
            x_mat[:, 2] = _np.bincount(e_t, weights=e_nw * s_clean * comp_int, minlength=n_targets)
            x_mat[:, 3] = _np.bincount(
                e_t, weights=e_nw * (e_srs * inorg_int - ew), minlength=n_targets
            )
            x_mat[:, 4] = _np.bincount(
                e_t, weights=e_nw * (direct_m + concord_e * s_clean), minlength=n_targets
            )
            x_mat *= sigma_i_arr[:, None]
        else:
            s_pos = _np.maximum(s_clean, 0.0)
            s_neg = _np.minimum(s_clean, 0.0)
            x_mat[:, 0] = sigma_i_arr * _np.bincount(e_t, weights=e_nw * s_clean, minlength=n_targets)
            x_mat[:, 1] = sigma_i_arr * _np.bincount(e_t, weights=e_nw * ew, minlength=n_targets)
            x_mat[:, 2] = log1p_cnt_scaled
            x_mat[:, 3] = disp_scaled
            for c_i in range(6):
                x_mat[:, 4 + c_i] = sigma_i_arr * _np.bincount(
                    e_t, weights=e_nw * s_pos * acts[:, c_i], minlength=n_targets
                )
                x_mat[:, 10 + c_i] = sigma_i_arr * _np.bincount(
                    e_t, weights=e_nw * s_neg * acts[:, c_i], minlength=n_targets
                )
            x_mat[:, 16] = sigma_i_arr * _np.bincount(
                e_t, weights=e_nw * concord_e * s_clean, minlength=n_targets
            )
            x_mat[:, 17] = sigma_i_arr * _np.bincount(
                e_t,
                weights=e_nw * (0.45 * ez[:, 0] + 0.35 * ez[:, 1] + 0.20 * ez[:, 6]),
                minlength=n_targets,
            )
            x_mat[:, 18] = sigma_i_arr * _np.bincount(e_t, weights=e_nw * ez[:, 2], minlength=n_targets)

        # Fast 6-iteration vectorized IRLS Huber across pre-indexed monthly folds
        pred_perm = pred_m3_arr.copy()
        for tr_idx, cur_idx in fold_specs:
            x_tr = x_mat[tr_idx]
            y_tr = y_res_all[tr_idx]
            n_tr = len(tr_idx)
            means = x_tr.mean(axis=0)
            stds = _np.where(x_tr.std(axis=0) < 1e-8, 1.0, x_tr.std(axis=0))
            xs = (x_tr - means) / stds
            design = _np.column_stack([_np.ones(n_tr), xs])
            eff_pen = pen_diag * max(n_tr / 100.0, 1.0) + eye_reg

            beta = _np.zeros(p_dim + 1, dtype=_np.float64)
            beta[0] = float(_np.median(y_tr))
            for _it in range(8):
                resid = y_tr - design @ beta
                sigma = max(float(_np.median(_np.abs(resid))) * 1.4826, 0.5)
                thresh = huber_delta * sigma
                abs_r = _np.abs(resid)
                w = _np.where(abs_r <= thresh, 1.0, thresh / _np.maximum(abs_r, 1e-9))
                xtw = design.T * w
                beta_new = _np.linalg.solve(xtw @ design + eff_pen, xtw @ y_tr)
                if float(_np.max(_np.abs(beta_new - beta))) < 1e-4:
                    beta = beta_new
                    break
                beta = beta_new

            x_cur_s = (x_mat[cur_idx] - means) / stds
            rev_cur = beta[0] + x_cur_s @ beta[1:]
            pred_perm[cur_idx] = pred_m1_arr[cur_idx] + rev_cur

        perm_abs_err = _np.abs(y_target_arr - pred_perm)
        diff_arr = m3_abs_err - perm_abs_err
        q_means = [float(diff_arr[q_idx].mean()) for q_idx in eval_q_groups]
        null_gains.append(sum(q_means) / len(q_means))

    return null_gains


def _run_f1_preindexed_python(
    panel_rows: list[dict[str, Any]],
    eval_splits_set: set[str],
    n_permutations: int,
    seed: int,
    l2_m5: float,
    primary_m5_variant: str,
    half_life_days: float,
    huber_delta: float,
    min_train_rows: int,
) -> list[float]:
    """Zero-dependency pure-Python pre-indexed `F1` fallback for local MacBook unit tests."""
    use_core = primary_m5_variant == "m5_core"
    feat_fn = build_m5_core_feature_vector if use_core else build_m5_feature_vector
    feat_names = M5_CORE_FEATURE_NAMES if use_core else M5_FEATURE_NAMES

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

    # Pre-index monthly folds once so we don't re-sort or run M4/M6 inside the permutation loop!
    by_fold_idx: dict[str, list[int]] = {}
    for idx_i, r in enumerate(panel_rows):
        by_fold_idx.setdefault(_resolve_fold_month(r), []).append(idx_i)
    ordered_folds = sorted(by_fold_idx.keys())

    fold_specs: list[tuple[list[int], list[int]]] = []
    seen_hist: list[int] = []
    in_eval_set: set[int] = set()
    for idx_i, r in enumerate(panel_rows):
        if (
            not r.get("is_warmup_quarter", False)
            and str(r.get("split_name")) in eval_splits_set
            and int(r.get("num_announced_tnic_peers", 0)) > 0
        ):
            in_eval_set.add(idx_i)

    for fk in ordered_folds:
        cur_list = by_fold_idx[fk]
        earliest_tau = min(str(panel_rows[i]["forecast_tau_et"])[:10] for i in cur_list)
        tr_list = [
            hi
            for hi in seen_hist
            if not panel_rows[hi].get("is_warmup_quarter", False)
            and int(panel_rows[hi].get("num_announced_tnic_peers", 0)) > 0
            and str(panel_rows[hi]["target_earliest_reveal_et"])[:10] < earliest_tau
        ]
        cur_act = [ci for ci in cur_list if ci in in_eval_set]
        if len(tr_list) >= min_train_rows and cur_act:
            fold_specs.append((tr_list, cur_act))
        seen_hist.extend(cur_list)

    eval_by_q: dict[str, list[int]] = {}
    for ei in sorted(in_eval_set):
        eval_by_q.setdefault(str(panel_rows[ei]["calendar_quarter"]), []).append(ei)

    rng = random.Random(seed)
    null_gains: list[float] = []
    y_res_all = [float(r["y_target_pp"]) - float(r["pred_m1_pp"]) for r in panel_rows]

    for _ in range(n_permutations):
        shuffled_pools: dict[tuple[str, str], list[tuple[list[float], float]]] = {}
        for cell, pool in peer_bundles_by_cell.items():
            base_pool = pool if len(pool) >= 3 else peer_bundles_by_q.get(cell[0], pool)
            cp = base_pool[:]
            rng.shuffle(cp)
            shuffled_pools[cell] = cp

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

        x_perm_all: list[list[float]] = []
        for r in panel_rows:
            if int(r.get("num_announced_tnic_peers", 0)) == 0:
                x_perm_all.append([0.0] * len(feat_names))
                continue
            rc = {
                "sigma_i_pp": r["sigma_i_pp"],
                "announced_peers": [
                    {
                        **p,
                        "deacs_scores": accn_map[str(p.get("peer_8k_accession", ""))][0]
                        if str(p.get("peer_8k_accession", "")) in accn_map
                        else p.get("deacs_scores"),
                        "organic_minus_gaap_wedge_pp": accn_map[str(p.get("peer_8k_accession", ""))][1]
                        if str(p.get("peer_8k_accession", "")) in accn_map
                        else p.get("organic_minus_gaap_wedge_pp", 0.0),
                    }
                    for p in (r.get("announced_peers") or [])
                ],
            }
            x_perm_all.append(feat_fn(rc, half_life_days=half_life_days))

        pred_perm = {ei: float(panel_rows[ei]["pred_m3_pp"]) for ei in in_eval_set}
        for tr_list, cur_act in fold_specs:
            mdl = RegularizedHuberModel(l2_penalty=l2_m5, huber_delta=huber_delta, max_iter=12).fit(
                [x_perm_all[i] for i in tr_list],
                [y_res_all[i] for i in tr_list],
                feat_names,
            )
            revs = mdl.predict([x_perm_all[i] for i in cur_act])
            for ci, rv in zip(cur_act, revs):
                pred_perm[ci] = float(panel_rows[ci]["pred_m1_pp"]) + rv

        q_gains: list[float] = []
        for _, q_idxs in sorted(eval_by_q.items()):
            g_sum = 0.0
            for ei in q_idxs:
                yt = float(panel_rows[ei]["y_target_pp"])
                m3 = float(panel_rows[ei]["pred_m3_pp"])
                g_sum += abs(yt - m3) - abs(yt - pred_perm[ei])
            q_gains.append(g_sum / len(q_idxs))
        null_gains.append(sum(q_gains) / len(q_gains) if q_gains else 0.0)

    return null_gains


def run_f1_explanation_shuffle_placebo(
    panel_rows: list[dict[str, Any]],
    eval_splits: tuple[str, ...],
    n_permutations: int = 1000,
    seed: int = 42,
    l2_m5: float = 4.0,
    primary_m5_variant: str = "m5_core",
    half_life_days: float = 14.0,
    huber_delta: float = 1.5,
    min_train_rows: int = 12,
) -> dict[str, Any]:
    """Permute peer DEACS explanations within `(calendar_quarter, sector)` holding peer numbers fixed."""
    t0 = time.monotonic()
    target_col = f"pred_{primary_m5_variant}_pp"
    if panel_rows and ("pred_m5_pp" in panel_rows[0] or target_col in panel_rows[0]):
        actual_scored = panel_rows
    else:
        actual_scored, _ = run_expanding_window_transfer_models(
            panel_rows,
            l2_m5_core=l2_m5,
            l2_m5_full=l2_m5,
            primary_m5_variant=primary_m5_variant,
            half_life_days=half_life_days,
            huber_delta=huber_delta,
            n_nullspace_dims=0,
            min_train_rows=min_train_rows,
        )

    eval_actual = filter_evaluation_slice(actual_scored, eval_splits, require_announced_peer=True)
    if not eval_actual:
        return {"status": "empty_eval_slice"}

    eval_mk = primary_m5_variant if f"pred_{primary_m5_variant}_pp" in eval_actual[0] else "m5"
    actual_summary = evaluate_model_ladder(
        eval_actual, model_keys=("m3", eval_mk), benchmark_key="m3", n_boot=1000
    )
    actual_gain = float(
        actual_summary["models"][eval_mk]["paired_mae_gain_vs_m3_quarter_mean_pp"]
    )

    eval_splits_set = set(eval_splits)
    if _np is not None:
        null_gains = _run_f1_vectorized_numpy(
            actual_scored,
            eval_splits_set,
            n_permutations=n_permutations,
            seed=seed,
            l2_m5=l2_m5,
            primary_m5_variant=primary_m5_variant,
            half_life_days=half_life_days,
            huber_delta=huber_delta,
            min_train_rows=min_train_rows,
        )
        backend = "numpy_vectorized"
    else:
        null_gains = _run_f1_preindexed_python(
            actual_scored,
            eval_splits_set,
            n_permutations=n_permutations,
            seed=seed,
            l2_m5=l2_m5,
            primary_m5_variant=primary_m5_variant,
            half_life_days=half_life_days,
            huber_delta=huber_delta,
            min_train_rows=min_train_rows,
        )
        backend = "python_preindexed"

    elapsed_s = round(time.monotonic() - t0, 3)
    sorted_null = sorted(null_gains)
    exceed_count = sum(1 for g in sorted_null if g >= actual_gain)
    fisher_p = (1.0 + exceed_count) / (1.0 + n_permutations)

    return {
        "n_permutations": n_permutations,
        "backend": backend,
        "elapsed_seconds": elapsed_s,
        "primary_m5_variant": primary_m5_variant,
        "actual_m5_vs_m3_gain_pp": round(actual_gain, 4),
        "shuffled_null_mean_gain_pp": round(statistics.mean(sorted_null), 4) if sorted_null else 0.0,
        "shuffled_null_std_pp": round(statistics.stdev(sorted_null), 4) if len(sorted_null) >= 2 else 0.0,
        "shuffled_null_95th_pct_pp": round(
            sorted_null[0] if len(sorted_null) == 1 else (
                sorted_null[int(math.floor(0.95 * (len(sorted_null) - 1)))] * (1.0 - (0.95 * (len(sorted_null) - 1) - math.floor(0.95 * (len(sorted_null) - 1))))
                + sorted_null[min(len(sorted_null) - 1, int(math.floor(0.95 * (len(sorted_null) - 1))) + 1)] * (0.95 * (len(sorted_null) - 1) - math.floor(0.95 * (len(sorted_null) - 1)))
            ),
            4,
        )
        if sorted_null
        else 0.0,
        "fisher_randomization_p_value": round(fisher_p, 4),
        "null_distribution_deciles": [
            round(sorted_null[min(int(q * len(sorted_null)), len(sorted_null) - 1)], 4)
            for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
        ]
        if sorted_null
        else [],
        "null_gains_sample": [round(g, 4) for g in null_gains[:1000]],
    }


def run_f2_wrong_sector_peer_placebo(
    panel_rows: list[dict[str, Any]],
    eval_splits: tuple[str, ...],
    seed: int = 123,
    l2_m5: float = 4.0,
    primary_m5_variant: str = "m5_core",
    half_life_days: float = 14.0,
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
                p_slim = {k: v for k, v in p.items() if k != "release_embedding"}
                peers_by_q.setdefault(cq, []).append((sec, p_slim))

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
                pick = dict(other_sec_pool[rng.randrange(len(other_sec_pool))])
                pick["w_tnic"] = op["w_tnic"]
                pick["w_routed"] = op.get("w_routed", op["w_tnic"])
                fake_peers.append(pick)
        rc["announced_peers"] = fake_peers
        rewired_rows.append(rc)

    scored_fake, _ = run_expanding_window_transfer_models(
        rewired_rows,
        l2_m5_core=l2_m5,
        l2_m5_full=l2_m5,
        primary_m5_variant=primary_m5_variant,
        half_life_days=half_life_days,
        n_nullspace_dims=0,
    )
    sl = filter_evaluation_slice(scored_fake, eval_splits, require_announced_peer=True)
    rep = evaluate_model_ladder(sl, model_keys=("m1", "m3", "m5"), benchmark_key="m1", n_boot=500)
    return {
        "n_obs": rep.get("n_obs", 0),
        "wrong_sector_m5_gain_over_m1_pp": rep.get("models", {})
        .get("m5", {})
        .get("paired_mae_gain_vs_m1_quarter_mean_pp", 0.0),
    }


def _run_true_refitted_out_of_sector_loso(
    panel_rows: list[dict[str, Any]],
    held_out_sector: str,
    eval_splits_set: set[str],
    l2_m5: float,
    primary_m5_variant: str,
    half_life_days: float,
    huber_delta: float,
    min_train_rows: int,
) -> list[dict[str, Any]]:
    """Re-fit M5 across all monthly expanding folds excluding `held_out_sector` from training,
    and score zero-shot out-of-sector predictions on `held_out_sector` during `eval_splits_set`.
    """
    use_core = primary_m5_variant == "m5_core"
    feat_fn = build_m5_core_feature_vector if use_core else build_m5_feature_vector
    feat_names = M5_CORE_FEATURE_NAMES if use_core else M5_FEATURE_NAMES

    by_fold: dict[str, list[dict[str, Any]]] = {}
    for r in panel_rows:
        by_fold.setdefault(_resolve_fold_month(r), []).append(r)
    ordered_folds = sorted(by_fold.keys())

    train_pool_other_sectors: list[dict[str, Any]] = []
    held_out_scored: list[dict[str, Any]] = []

    for fk in ordered_folds:
        cur_rows = by_fold[fk]
        earliest_tau = min(str(r["forecast_tau_et"])[:10] for r in cur_rows)
        elig_tr = [
            hr
            for hr in train_pool_other_sectors
            if not hr.get("is_warmup_quarter", False)
            and int(hr.get("num_announced_tnic_peers", 0)) > 0
            and str(hr["target_earliest_reveal_et"])[:10] < earliest_tau
        ]

        cur_held_out = [
            r
            for r in cur_rows
            if str(r.get("sector")) == held_out_sector
            and not r.get("is_warmup_quarter", False)
            and str(r.get("split_name")) in eval_splits_set
            and int(r.get("num_announced_tnic_peers", 0)) > 0
        ]

        if cur_held_out:
            if len(elig_tr) >= min_train_rows:
                x_tr = [feat_fn(hr, half_life_days=half_life_days) for hr in elig_tr]
                y_tr = [float(hr["y_target_pp"]) - float(hr["pred_m1_pp"]) for hr in elig_tr]
                mdl = RegularizedHuberModel(l2_penalty=l2_m5, huber_delta=huber_delta).fit(
                    x_tr, y_tr, feat_names
                )
                revs = mdl.predict([feat_fn(r, half_life_days=half_life_days) for r in cur_held_out])
                for r, rv in zip(cur_held_out, revs):
                    rc = dict(r)
                    rc["pred_m5_loso_pp"] = round(float(r["pred_m1_pp"]) + rv, 4)
                    held_out_scored.append(rc)
            else:
                for r in cur_held_out:
                    rc = dict(r)
                    rc["pred_m5_loso_pp"] = float(r["pred_m3_pp"])
                    held_out_scored.append(rc)

        # ONLY non-held-out sectors ever enter the training pool!
        for r in cur_rows:
            if str(r.get("sector")) != held_out_sector:
                train_pool_other_sectors.append(r)

    return held_out_scored


def run_f3_sector_and_regime_stability(
    scored_rows: list[dict[str, Any]],
    eval_splits: tuple[str, ...],
    l2_m5: float = 4.0,
    primary_m5_variant: str = "m5_core",
    half_life_days: float = 14.0,
    huber_delta: float = 1.5,
    min_train_rows: int = 8,
) -> dict[str, Any]:
    """Evaluate within-sector performance, drop-one-sector aggregate, TRUE out-of-sector refitted LOSO, and ex-2020 COVID."""
    sl = filter_evaluation_slice(scored_rows, eval_splits, require_announced_peer=True)
    sectors = sorted({str(r["sector"]) for r in sl})
    eval_splits_set = set(eval_splits)

    by_sector: dict[str, Any] = {}
    drop_sector_agg: dict[str, Any] = {}
    true_refit_loso: dict[str, Any] = {}
    all_loso_rows: list[dict[str, Any]] = []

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
                "m5_revision_hit_rate": rep_in["models"]["m5"]["directional_revision_hit_rate"],
            }
        if out_sec:
            rep_out = evaluate_model_ladder(out_sec, model_keys=("m3", "m5"), benchmark_key="m3", n_boot=500)
            drop_sector_agg[f"drop_{sec}"] = {
                "n_obs": len(out_sec),
                "m5_gain_vs_m3_pp": rep_out["models"]["m5"]["paired_mae_gain_vs_m3_quarter_mean_pp"],
            }

        # True out-of-sector refit: train ONLY on sectors != sec, predict zero-shot on sec
        loso_sec_rows = _run_true_refitted_out_of_sector_loso(
            scored_rows,
            held_out_sector=sec,
            eval_splits_set=eval_splits_set,
            l2_m5=l2_m5,
            primary_m5_variant=primary_m5_variant,
            half_life_days=half_life_days,
            huber_delta=huber_delta,
            min_train_rows=min_train_rows,
        )
        if loso_sec_rows:
            all_loso_rows.extend(loso_sec_rows)
            rep_loso = evaluate_model_ladder(
                loso_sec_rows, model_keys=("m3", "m5_loso"), benchmark_key="m3", n_boot=400
            )
            true_refit_loso[sec] = {
                "n_obs": len(loso_sec_rows),
                "m3_mae_pp": rep_loso["models"]["m3"]["quarter_equal_mae_pp"],
                "m5_loso_mae_pp": rep_loso["models"]["m5_loso"]["quarter_equal_mae_pp"],
                "out_of_sector_gain_vs_m3_pp": rep_loso["models"]["m5_loso"][
                    "paired_mae_gain_vs_m3_quarter_mean_pp"
                ],
                "out_of_sector_revision_hit_rate": rep_loso["models"]["m5_loso"][
                    "directional_revision_hit_rate"
                ],
            }

    pooled_loso_gain = None
    if all_loso_rows:
        rep_all_loso = evaluate_model_ladder(
            all_loso_rows, model_keys=("m3", "m5_loso"), benchmark_key="m3", n_boot=500
        )
        pooled_loso_gain = rep_all_loso["models"]["m5_loso"]["paired_mae_gain_vs_m3_quarter_mean_pp"]

    ex_covid = [r for r in sl if not str(r["calendar_quarter"]).startswith("2020")]
    rep_exc = (
        evaluate_model_ladder(ex_covid, model_keys=("m3", "m5"), benchmark_key="m3", n_boot=500)
        if ex_covid
        else {}
    )
    return {
        "within_sector": by_sector,
        "leave_one_sector_out": drop_sector_agg,
        "true_out_of_sector_refitted_loso": true_refit_loso,
        "pooled_true_out_of_sector_loso_gain_vs_m3_pp": pooled_loso_gain,
        "ex_2020_covid_gain_vs_m3_pp": rep_exc.get("models", {})
        .get("m5", {})
        .get("paired_mae_gain_vs_m3_quarter_mean_pp"),
    }


def run_f4_peer_arrival_progression(
    scored_rows: list[dict[str, Any]],
    eval_splits: tuple[str, ...],
) -> dict[str, Any]:
    """Stratify MAE across announced peer counts `|P_i(tau)|` in `{0, 1, 2, >=3}`."""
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
        rep = evaluate_model_ladder(
            brows, model_keys=("m1", "m3", "m5_dict", "m5_core", "m5", "m6"), benchmark_key="m1", n_boot=300
        )
        out[bname] = {
            "n_obs": len(brows),
            "m1_mae_pp": rep["models"]["m1"]["quarter_equal_mae_pp"],
            "m3_mae_pp": rep["models"]["m3"]["quarter_equal_mae_pp"],
            "m5_dict_mae_pp": rep["models"].get("m5_dict", {}).get("quarter_equal_mae_pp"),
            "m5_mae_pp": rep["models"]["m5"]["quarter_equal_mae_pp"],
            "m5_gain_over_m1_pp": rep["models"]["m5"]["paired_mae_gain_vs_m1_quarter_mean_pp"],
        }
    return out


def extract_f5_wins_and_failures_casebook(
    scored_rows: list[dict[str, Any]],
    eval_splits: tuple[str, ...],
    top_k: int = 20,
) -> dict[str, Any]:
    """Extract the top K dated wins AND top K dated failure cases (`Model G vs Model A` in V2, `M5 vs M3` in V1)."""
    sl = filter_evaluation_slice(scored_rows, eval_splits, require_announced_peer=True)
    if not sl:
        return {
            "comparison_mode": "empty",
            "top_wins_g_over_a": [],
            "top_failures_g_worse_than_a": [],
            "top_wins_m5_over_m3": [],
            "top_failures_m5_worse_than_m3": [],
        }

    is_v2 = ("pred_g_pp" in sl[0]) and ("pred_a_pp" in sl[0])
    cases: list[dict[str, Any]] = []

    if is_v2:
        for r in sl:
            y = float(r["y_target_pp"])
            b_t = float(r.get("b_target_pp", r.get("pred_p_pp", r.get("y_lag1_pp", 0.0))))
            p_p = float(r.get("pred_p_pp", b_t))
            p_o = float(r.get("pred_o_pp", r.get("pred_m1_pp", p_p)))
            p_n = float(r.get("pred_n_pp", r.get("pred_m3_pp", p_o)))
            p_ngbt = float(r.get("pred_n_gbt_pp", p_n))
            p_a = float(r["pred_a_pp"])
            p_gcap = float(r.get("pred_g_capacity_pp", p_a))
            p_gdict = float(r.get("pred_g_dict_pp", r.get("pred_m5_dict_pp", p_a)))
            p_g = float(r["pred_g_pp"])

            gain_g_vs_a = abs(y - p_a) - abs(y - p_g)
            gain_g_vs_n = abs(y - p_n) - abs(y - p_g)
            if abs(p_g - p_a) < 1e-4 and abs(p_g - p_n) < 1e-4:
                continue

            sic_v = int(r.get("sic", 0) or 0)
            sic2_v = _resolve_v2_sic2(r)
            peers = r.get("announced_peers") or []
            p0 = peers[0] if peers else {}

            cases.append(
                {
                    "calendar_quarter": str(r["calendar_quarter"]),
                    "sector": str(r.get("sector") or f"sic_{sic2_v}"),
                    "sic": sic_v,
                    "sic2": sic2_v,
                    "target_ticker": str(r.get("ticker", r["cik"])),
                    "target_cik": str(r["cik"]),
                    "forecast_tau_et": str(r["forecast_tau_et"]),
                    "target_reveal_et": str(r["target_earliest_reveal_et"]),
                    "actual_yoy_pp": round(y, 3),
                    "b_target_pp": round(b_t, 3),
                    "pred_p_pp": round(p_p, 3),
                    "pred_o_pp": round(p_o, 3),
                    "pred_n_pp": round(p_n, 3),
                    "pred_n_gbt_pp": round(p_ngbt, 3),
                    "pred_a_pp": round(p_a, 3),
                    "pred_g_capacity_pp": round(p_gcap, 3),
                    "pred_g_dict_pp": round(p_gdict, 3),
                    "pred_g_pp": round(p_g, 3),
                    "g_error_reduction_vs_a_pp": round(gain_g_vs_a, 3),
                    "g_error_reduction_vs_n_pp": round(gain_g_vs_n, 3),
                    "primary_source_ticker": str(
                        r.get("primary_source_ticker") or p0.get("peer_ticker") or r.get("primary_source_cik", "")
                    ),
                    "primary_source_cik": str(r.get("primary_source_cik") or p0.get("peer_cik") or ""),
                    "primary_source_8k_accession": str(
                        r.get("primary_source_8k_accession") or p0.get("peer_8k_accession") or ""
                    ),
                    "primary_source_available_et": str(
                        r.get("primary_source_available_et") or p0.get("peer_available_et") or ""
                    ),
                    "primary_source_cosine": round(float(r.get("primary_source_cosine", p0.get("w_tnic", 0.0))), 4),
                    "primary_source_yoy_pp": round(
                        float(r.get("primary_source_yoy_pp", p0.get("peer_as_announced_yoy_pp", 0.0))), 3
                    ),
                    "primary_source_b_pp": round(
                        float(r.get("primary_source_b_pp", p0.get("peer_m1_expectation_pp", 0.0))), 3
                    ),
                    "primary_source_surprise_pp": round(float(r.get("primary_source_surprise_pp", 0.0)), 3),
                    "primary_source_basis_differs": int(r.get("primary_source_basis_differs", 0)),
                    "is_recast_denominator": int(
                        bool(int(r.get("is_recast_denominator", 0)) or int(r.get("primary_source_is_recast", 0)))
                    ),
                    "source_D_score": round(float(r.get("source_D_score", 0.0)), 4),
                    "source_C_score": round(float(r.get("source_C_score", 0.0)), 4),
                    "source_F_score": round(float(r.get("source_F_score", 0.0)), 4),
                    "source_has_offsetting_driver": int(r.get("source_has_offsetting_driver", 0)),
                    "source_has_mixed_segment_scope": int(r.get("source_has_mixed_segment_scope", 0)),
                    "source_lm_net_tone": round(float(r.get("source_lm_net_tone", 0.0)), 4),
                    "source_D_span_text": str(r.get("source_D_span_text", "")),
                    "source_C_span_text": str(r.get("source_C_span_text", "")),
                    "source_F_span_text": str(r.get("source_F_span_text", "")),
                    "source_offsetting_span_text": str(r.get("source_offsetting_span_text", "")),
                    # Backward-compatible V1 aliases
                    "pred_m1_pp": round(p_o, 3),
                    "pred_m3_pp": round(p_n, 3),
                    "pred_m5_dict_pp": round(p_gdict, 3),
                    "pred_m5_pp": round(p_g, 3),
                    "m5_error_reduction_vs_m3_pp": round(gain_g_vs_n, 3),
                    "peers_summary": [
                        {
                            "peer_ticker": p["peer_ticker"],
                            "alignment_cohort": p.get("alignment_cohort", "strict_aligned"),
                            "w_tnic": p["w_tnic"],
                            "peer_yoy_pp": p["peer_as_announced_yoy_pp"],
                            "peer_srs": p.get("peer_srs"),
                            "deacs_scores": p.get("deacs_scores"),
                        }
                        for p in peers
                        if float(p.get("w_tnic", 0.0)) > 0
                    ],
                }
            )
        cases.sort(key=lambda c: c["g_error_reduction_vs_a_pp"], reverse=True)
        wins_ga = [c for c in cases if c["g_error_reduction_vs_a_pp"] > 0.0][:top_k]
        fails_ga = [c for c in reversed(cases) if c["g_error_reduction_vs_a_pp"] < 0.0][:top_k]
        return {
            "comparison_mode": "v2_g_vs_a",
            "top_wins_g_over_a": wins_ga,
            "top_failures_g_worse_than_a": fails_ga,
            "top_wins_m5_over_m3": wins_ga if wins_ga else cases[:top_k],
            "top_failures_m5_worse_than_m3": fails_ga if fails_ga else list(reversed(cases[-top_k:])),
        }

    if "pred_m5_pp" not in sl[0] or "pred_m3_pp" not in sl[0]:
        return {
            "comparison_mode": "numerical_only",
            "top_wins_g_over_a": [],
            "top_failures_g_worse_than_a": [],
            "top_wins_m5_over_m3": [],
            "top_failures_m5_worse_than_m3": [],
        }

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
                "sector": r.get("sector", ""),
                "target_ticker": r["ticker"],
                "target_cik": r["cik"],
                "forecast_tau_et": r["forecast_tau_et"],
                "target_reveal_et": r["target_earliest_reveal_et"],
                "actual_yoy_pp": round(y, 3),
                "pred_m1_pp": round(p1, 3),
                "pred_m3_pp": round(p3, 3),
                "pred_m5_dict_pp": round(float(r.get("pred_m5_dict_pp", p3)), 3),
                "pred_m5_pp": round(p5, 3),
                "m5_error_reduction_vs_m3_pp": round(gain_m5_vs_m3, 3),
                "peers_summary": [
                    {
                        "peer_ticker": p["peer_ticker"],
                        "alignment_cohort": p.get("alignment_cohort", "strict_aligned"),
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
        "comparison_mode": "v1_m5_vs_m3",
        "top_wins_m5_over_m3": cases[:top_k],
        "top_failures_m5_worse_than_m3": list(reversed(cases[-top_k:])),
    }


def run_f6_lookahead_and_regime_audit(
    neutered_scored_rows: list[dict[str, Any]],
    unneutered_scored_rows: list[dict[str, Any]] | None = None,
    teacher_cutoff_iso: str = "2024-09-17",
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Empirical Look-Ahead Bias Decomposition (`RQ3`) & Structural Interaction Audit.

    1. Compares model gains in the Pre-Cutoff window (`2022-01-01` .. `teacher_cutoff_iso`) vs. the
       Strictly Prospective Post-Cutoff Holdout (`2025-01-01` .. `2026-09-30`, physically after both
       `Qwen2.5-32B` Sept-2024 and `ChronoBERT-20241231` pretraining freezes).
    2. Stratifies holdout gains by Hoberg-Phillips `tnic_hhi` concentration and peer alignment cohort.
    3. When `unneutered_scored_rows` (from `colab_cli.py run-lookahead-audit`) is supplied, computes
       the exact paired memorization wedge `(Gain_unneutered - Gain_neutered)` pre-cutoff vs. post-cutoff.
    """
    actionable = [
        r
        for r in neutered_scored_rows
        if not r.get("is_warmup_quarter", False) and int(r.get("num_announced_tnic_peers", 0)) > 0
    ]
    pre_cutoff = [
        r
        for r in actionable
        if "2022-01-01" <= str(r["period_end"])[:10] <= teacher_cutoff_iso
    ]
    post_cutoff = [r for r in actionable if str(r["period_end"])[:10] >= "2025-01-01"]

    rep_pre = (
        evaluate_model_ladder(
            pre_cutoff,
            model_keys=("m1", "m3", "m4", "m5_dict", "m5_core", "m5_full", "m5", "m6"),
            benchmark_key="m3",
            n_boot=n_boot,
        )
        if pre_cutoff
        else {}
    )
    rep_post = (
        evaluate_model_ladder(
            post_cutoff,
            model_keys=("m1", "m3", "m4", "m5_dict", "m5_core", "m5_full", "m5", "m6"),
            benchmark_key="m3",
            n_boot=n_boot,
        )
        if post_cutoff
        else {}
    )

    pre_m5_gain = (
        rep_pre.get("models", {}).get("m5", {}).get("paired_mae_gain_vs_m3_quarter_mean_pp")
    )
    post_m5_gain = (
        rep_post.get("models", {}).get("m5", {}).get("paired_mae_gain_vs_m3_quarter_mean_pp")
    )
    retention_ratio = (
        round(float(post_m5_gain) / float(pre_m5_gain), 4)
        if (pre_m5_gain is not None and post_m5_gain is not None and abs(float(pre_m5_gain)) > 1e-4)
        else None
    )

    hhi_and_cohort = evaluate_hhi_and_alignment_interactions(
        neutered_scored_rows, ("historical_test", "prospective_post_cutoff_holdout"), n_boot=500
    )

    report: dict[str, Any] = {
        "teacher_cutoff_date": teacher_cutoff_iso,
        "chronobert_max_vintage": "2024-12-31",
        "pre_cutoff_2022_to_cutoff": {
            "n_obs": len(pre_cutoff),
            "m3_mae_pp": rep_pre.get("models", {}).get("m3", {}).get("quarter_equal_mae_pp"),
            "m5_dict_gain_vs_m3_pp": rep_pre.get("models", {})
            .get("m5_dict", {})
            .get("paired_mae_gain_vs_m3_quarter_mean_pp"),
            "m5_gain_vs_m3_pp": pre_m5_gain,
            "m5_two_way_t_stat": rep_pre.get("models", {}).get("m5", {}).get("two_way_cluster_t_stat"),
        },
        "strict_post_cutoff_2025_2026": {
            "n_obs": len(post_cutoff),
            "m3_mae_pp": rep_post.get("models", {}).get("m3", {}).get("quarter_equal_mae_pp"),
            "m5_dict_gain_vs_m3_pp": rep_post.get("models", {})
            .get("m5_dict", {})
            .get("paired_mae_gain_vs_m3_quarter_mean_pp"),
            "m5_gain_vs_m3_pp": post_m5_gain,
            "m5_two_way_t_stat": rep_post.get("models", {}).get("m5", {}).get("two_way_cluster_t_stat"),
        },
        "post_vs_pre_cutoff_gain_retention_ratio": retention_ratio,
        "structure_and_cohort_interactions": hhi_and_cohort,
    }

    # Optional direct Unneutered vs. Neutered counterfactual ablation on matched row_ids
    if unneutered_scored_rows:
        un_by_rid = {
            str(r.get("row_id") or f"{r['cik']}_{r['period_end']}"): r for r in unneutered_scored_rows
        }
        pre_wedges: list[float] = []
        post_wedges: list[float] = []
        for r in actionable:
            rid = str(r.get("row_id") or f"{r['cik']}_{r['period_end']}")
            ur = un_by_rid.get(rid)
            if ur is None or "pred_m5_pp" not in ur:
                continue
            yt = float(r["y_target_pp"])
            err_neutered = abs(yt - float(r["pred_m5_pp"]))
            err_unneutered = abs(yt - float(ur["pred_m5_pp"]))
            # Positive wedge => unneutered had lower error than neutered (potential entity recall boost)
            wedge = err_neutered - err_unneutered
            pe_s = str(r["period_end"])[:10]
            if "2022-01-01" <= pe_s <= teacher_cutoff_iso:
                pre_wedges.append(wedge)
            elif pe_s >= "2025-01-01":
                post_wedges.append(wedge)

        mean_pre_w = statistics.mean(pre_wedges) if pre_wedges else 0.0
        mean_post_w = statistics.mean(post_wedges) if post_wedges else 0.0
        report["neutered_vs_unneutered_counterfactual"] = {
            "matched_pre_cutoff_obs": len(pre_wedges),
            "matched_post_cutoff_obs": len(post_wedges),
            "unneutered_minus_neutered_gain_pre_cutoff_pp": round(mean_pre_w, 4),
            "unneutered_minus_neutered_gain_post_cutoff_pp": round(mean_post_w, 4),
            "memorization_inflation_decay_pp": round(mean_pre_w - mean_post_w, 4),
        }

    return report


# ==============================================================================
# V2 PREDETERMINED CHALLENGES 01-03 (Proposal Page 9 & V2 Master Plan Phase 6)
# ==============================================================================


def _resolve_v2_source_key(row: dict[str, Any]) -> str:
    acc = row.get("primary_source_8k_accession")
    if acc:
        return str(acc)
    scik = row.get("primary_source_cik")
    if scik:
        return f"{scik}_{row.get('calendar_quarter', '')}"
    return f"{row.get('cik', '')}_{row.get('calendar_quarter', '')}"


def _resolve_v2_sic2(row: dict[str, Any]) -> int:
    if row.get("sic2") is not None:
        return int(row["sic2"])
    if row.get("sic") is not None:
        return int(row["sic"]) // 100
    return 0


def run_v2_challenge1_source_explanation_shuffle(
    enriched_rows: list[dict[str, Any]],
    eval_splits: tuple[str, ...] = ("historical_test",),
    *,
    n_permutations: int = 500,
    seed: int = 42,
    common_l2_penalty: float = 0.1,
    huber_delta_pp: float = 5.0,
    winsorize_quantiles: tuple[float, float] = (0.01, 0.99),
    active_interactions: tuple[str, ...] = ("D", "C"),
    min_warmup_quarters: int = 4,
    min_train_rows: int = 12,
) -> dict[str, Any]:
    """Challenge 01: Joint `Model A & Model G` Within-`(SIC2, Quarter)` Source-Level Attribution Shuffle.

    - Groups DISTINCT primary source releases strictly by `(sic2, calendar_quarter)` — NEVER merging
      singleton or small cells across different industries or quarters!
    - Reports exact `movable_source_fraction` and `movable_eval_target_fraction`.
    - Permutes `(D_score, C_score, F_score, has_any_driver_evidence, has_offsetting_driver)` jointly
      across distinct primary sources within each `(sic2, quarter)` cell, propagates each source's
      swapped attribution vector to ALL targets sharing that source, and REFITS BOTH `Model A` and
      `Model G` across all walk-forward quarters for `n_permutations` draws.
    """
    from earnings_readthrough.models.revision_ladder import (
        A_FEATURE_NAMES,
        TrainingFoldPreprocessor,
        compute_quarter_end_training_cutoff_et,
        is_training_row_revealed_by_quarter_freeze,
        run_quarterly_revision_ladder,
    )

    t0 = time.monotonic()
    if enriched_rows and "pred_g_pp" in enriched_rows[0] and "pred_a_pp" in enriched_rows[0]:
        actual_scored = enriched_rows
    else:
        actual_scored, _ = run_quarterly_revision_ladder(
            enriched_rows,
            common_l2_penalty=common_l2_penalty,
            huber_delta_pp=huber_delta_pp,
            winsorize_quantiles=winsorize_quantiles,
            active_interactions=active_interactions,
            include_n_gbt=False,
            min_warmup_quarters=min_warmup_quarters,
            min_train_rows=min_train_rows,
        )

    eval_set = set(eval_splits)
    eval_actual = filter_evaluation_slice(actual_scored, eval_splits, require_announced_peer=True)
    if not eval_actual or not active_interactions:
        return {"status": "empty_eval_slice_or_no_active_interactions"}

    actual_rep = evaluate_model_ladder(
        eval_actual, model_keys=("a", "g"), benchmark_key="a", n_boot=1000
    )
    actual_gain_g_vs_a = float(actual_rep["models"]["g"]["paired_mae_gain_vs_a_quarter_mean_pp"])

    # 1. Index distinct primary sources across the entire panel strictly by (sic2, calendar_quarter)
    src_to_uid: dict[str, int] = {}
    uid_bundles: list[tuple[float, float, float, float, float]] = []
    cell_to_uids: dict[tuple[int, str], list[int]] = {}
    row_uid: list[int] = []

    for r in actual_scored:
        skey = _resolve_v2_source_key(r)
        sic2 = _resolve_v2_sic2(r)
        cq = str(r["calendar_quarter"])
        # Partition distinct source IDs strictly within (sic2, cq) so cross-SIC2 mixing is impossible
        scoped_key = f"{sic2}|{cq}|{skey}"
        uid = src_to_uid.get(scoped_key)
        if uid is None:
            uid = len(uid_bundles)
            src_to_uid[scoped_key] = uid
            d_v = min(max(float(r.get("source_D_score", 0.0)), 0.0), 1.0)
            c_v = min(max(float(r.get("source_C_score", 0.0)), 0.0), 1.0)
            f_v = min(max(float(r.get("source_F_score", 0.0)), 0.0), 1.0)
            ev_v = 1.0 if int(r.get("source_has_any_driver_evidence", int((d_v + c_v + f_v) > 0))) > 0 else 0.0
            off_v = 1.0 if int(r.get("source_has_offsetting_driver", 0)) > 0 else 0.0
            uid_bundles.append((d_v, c_v, f_v, ev_v, off_v))
            cell_to_uids.setdefault((sic2, cq), []).append(uid)
        row_uid.append(uid)

    n_sources_total = len(uid_bundles)
    movable_cells: list[list[int]] = [uids for uids in cell_to_uids.values() if len(uids) >= 2]
    movable_uid_set = {u for grp in movable_cells for u in grp}
    n_movable_sources = len(movable_uid_set)

    in_eval_flags = [
        (not r.get("is_warmup_quarter", False))
        and (str(r.get("split_name")) in eval_set)
        and (int(r.get("num_announced_tnic_peers", 0)) >= 1)
        for r in actual_scored
    ]
    eval_row_indices = [idx for idx, flag in enumerate(in_eval_flags) if flag]
    n_movable_eval_targets = sum(1 for idx in eval_row_indices if row_uid[idx] in movable_uid_set)
    n_eval_quarters = max(int(actual_rep.get("n_quarters", 1)), 1)

    # Cell-size & permutation-space capacity diagnostics (Proposal Page 8: "Small cells limit inference")
    eval_uid_set = {row_uid[idx] for idx in eval_row_indices}
    n_cells_total = len(cell_to_uids)
    n_singleton_cells = sum(1 for uids in cell_to_uids.values() if len(uids) == 1)
    n_cells_ge3 = sum(1 for uids in cell_to_uids.values() if len(uids) >= 3)
    eval_active_cells = [uids for uids in cell_to_uids.values() if any(u in eval_uid_set for u in uids)]
    eval_movable_cells = [uids for uids in eval_active_cells if len(uids) >= 2]
    eval_log10_perms = sum(math.lgamma(len(uids) + 1) / math.log(10.0) for uids in eval_movable_cells)
    eff_distinct_perms_capped = int(round(10.0**eval_log10_perms)) if eval_log10_perms < 9.0 else 1_000_000_000

    # 2. Precompute per-quarter walk-forward fold matrices (`x_a_base` and capped `src_s`) ONCE!
    # In `A_FEATURE_NAMES`: indices 25..29 are (D_score, C_score, F_score, has_ev, has_off),
    # while index 17 (`25 - 8`) is capped `source_s_pp`!
    idx_src_s = A_FEATURE_NAMES.index("source_s_pp")
    idx_d = A_FEATURE_NAMES.index("D_score")  # 25..29 contiguous block of 5 features
    g_feature_names = A_FEATURE_NAMES + tuple(f"source_s_x_{lbl}" for lbl in active_interactions)
    use_d_int = "D" in active_interactions
    use_c_int = "C" in active_interactions

    by_q_idx: dict[str, list[int]] = {}
    for idx, r in enumerate(actual_scored):
        by_q_idx.setdefault(str(r["calendar_quarter"]), []).append(idx)
    ordered_qs = sorted(by_q_idx.keys())
    warmup_qs = set(ordered_qs[:min_warmup_quarters])

    # Precomputed fold structure: (cal_q, tr_indices, cur_eval_indices, x_a_tr_base, r_tr, s_tr, x_a_cur_base, r_cur_actual, s_cur)
    pre_folds: list[dict[str, Any]] = []
    seen_hist: list[int] = []

    for cal_q in ordered_qs:
        cur_idxs = by_q_idx[cal_q]
        cur_q_rows = [actual_scored[i] for i in cur_idxs]
        freeze_cutoff_et, earliest_tau_et = compute_quarter_end_training_cutoff_et(cal_q, cur_q_rows)
        is_warmup = cal_q in warmup_qs
        elig_tr = [
            hi
            for hi in seen_hist
            if is_training_row_revealed_by_quarter_freeze(
                actual_scored[hi], cal_q, freeze_cutoff_et, earliest_tau_et
            )
        ]
        cur_eval = [ci for ci in cur_idxs if in_eval_flags[ci]]
        if (not is_warmup) and len(elig_tr) >= min_train_rows and cur_eval:
            pre = TrainingFoldPreprocessor(
                q_low=winsorize_quantiles[0], q_high=winsorize_quantiles[1]
            ).fit([actual_scored[hi] for hi in elig_tr])
            xa_tr = [
                pre.build_model_vectors(actual_scored[hi], active_interactions=active_interactions)["a"]
                for hi in elig_tr
            ]
            xa_cur = [
                pre.build_model_vectors(actual_scored[ci], active_interactions=active_interactions)["a"]
                for ci in cur_eval
            ]
            r_tr = [
                float(
                    actual_scored[hi].get(
                        "r_target_revision_pp",
                        float(actual_scored[hi]["y_target_pp"])
                        - float(actual_scored[hi].get("b_target_pp", actual_scored[hi]["y_lag1_pp"])),
                    )
                )
                for hi in elig_tr
            ]
            r_cur = [
                float(actual_scored[ci]["y_target_pp"])
                - float(actual_scored[ci].get("b_target_pp", actual_scored[ci]["y_lag1_pp"]))
                for ci in cur_eval
            ]
            pre_folds.append(
                {
                    "cal_q": cal_q,
                    "tr_uids": [row_uid[hi] for hi in elig_tr],
                    "cur_uids": [row_uid[ci] for ci in cur_eval],
                    "xa_tr": xa_tr,
                    "xa_cur": xa_cur,
                    "s_tr": [v[idx_src_s] for v in xa_tr],
                    "s_cur": [v[idx_src_s] for v in xa_cur],
                    "r_tr": r_tr,
                    "r_cur": r_cur,
                }
            )
        seen_hist.extend(cur_idxs)

    rng = random.Random(seed)
    null_gains: list[float] = []

    if _np is not None and pre_folds:
        # Fast NumPy vectorized joint refitting of BOTH Model A and Model G
        base_bundles_np = _np.asarray(uid_bundles, dtype=_np.float64)  # (U, 5)
        p_a = len(A_FEATURE_NAMES)
        p_g = len(g_feature_names)
        pen_a = _np.diag([0.0] + [common_l2_penalty] * p_a)
        pen_g = _np.diag([0.0] + [common_l2_penalty] * p_g)
        eye_a = 1e-10 * _np.eye(p_a + 1)
        eye_g = 1e-10 * _np.eye(p_g + 1)

        np_folds = []
        for fd in pre_folds:
            np_folds.append(
                {
                    "tr_u": _np.asarray(fd["tr_uids"], dtype=_np.int32),
                    "cur_u": _np.asarray(fd["cur_uids"], dtype=_np.int32),
                    "xa_tr": _np.asarray(fd["xa_tr"], dtype=_np.float64),
                    "xa_cur": _np.asarray(fd["xa_cur"], dtype=_np.float64),
                    "s_tr": _np.asarray(fd["s_tr"], dtype=_np.float64),
                    "s_cur": _np.asarray(fd["s_cur"], dtype=_np.float64),
                    "r_tr": _np.asarray(fd["r_tr"], dtype=_np.float64),
                    "r_cur": _np.asarray(fd["r_cur"], dtype=_np.float64),
                }
            )

        def _fit_predict_mean_huber_np(x_tr_m: Any, y_tr_v: Any, x_cur_m: Any, pen_m: Any, eye_m: Any) -> Any:
            n_tr, p_dim = x_tr_m.shape
            means = x_tr_m.mean(axis=0)
            stds = x_tr_m.std(axis=0)
            stds = _np.where(stds < 1e-8, 1.0, stds)
            xs = (x_tr_m - means) / stds
            design = _np.column_stack([_np.ones(n_tr), xs])
            pen_vec = _np.diag(pen_m)
            beta = _np.zeros(p_dim + 1, dtype=_np.float64)
            beta[0] = float(_np.median(y_tr_v))

            def _obj_v(b_v: Any) -> float:
                ar = _np.abs(y_tr_v - design @ b_v)
                el = _np.where(ar <= huber_delta_pp, 0.5 * ar * ar, huber_delta_pp * (ar - 0.5 * huber_delta_pp))
                return float(el.mean() + 0.5 * float(_np.dot(pen_vec * b_v, b_v)))

            cur_l = _obj_v(beta)
            for it in range(1, 50):
                resid = y_tr_v - design @ beta
                psi = _np.clip(resid, -huber_delta_pp, huber_delta_pp)
                grad = -(design.T @ psi) / n_tr + pen_vec * beta
                if float(_np.max(_np.abs(grad))) < 1e-6:
                    break
                in_q = (resid >= -huber_delta_pp) & (resid <= huber_delta_pp)
                acc_ssn = False
                if it >= 2 and int(in_q.sum()) >= 2:
                    hess = ((design.T * in_q.astype(_np.float64)) @ design) / n_tr + pen_m + eye_m
                    step = _np.linalg.solve(hess, -grad)
                    for alpha in (1.0, 0.5, 0.25):
                        cand = beta + alpha * step
                        cl = _obj_v(cand)
                        if cl < cur_l - 1e-12:
                            beta = cand
                            cur_l = cl
                            acc_ssn = True
                            break
                if not acc_ssn:
                    abs_r = _np.abs(resid)
                    w = _np.where(abs_r <= huber_delta_pp, 1.0, huber_delta_pp / _np.maximum(abs_r, 1e-9))
                    xtw = design.T * w
                    lhs = (xtw @ design) / n_tr + pen_m + eye_m
                    rhs = (xtw @ y_tr_v) / n_tr
                    beta_new = _np.linalg.solve(lhs, rhs)
                    if float(_np.max(_np.abs(beta_new - beta))) < 1e-6:
                        beta = beta_new
                        break
                    beta = beta_new
                    cur_l = _obj_v(beta)
            x_cur_s = (x_cur_m - means) / stds
            return beta[0] + x_cur_s @ beta[1:]

        for _ in range(n_permutations):
            perm_map = list(range(n_sources_total))
            for grp in movable_cells:
                shuf = grp[:]
                rng.shuffle(shuf)
                for orig_u, new_u in zip(grp, shuf):
                    perm_map[orig_u] = new_u
            p_arr = _np.asarray(perm_map, dtype=_np.int32)
            shuf_b = base_bundles_np[p_arr]

            q_diffs: list[float] = []
            for nfd in np_folds:
                xa_tr = nfd["xa_tr"].copy()
                xa_cur = nfd["xa_cur"].copy()
                b_tr = shuf_b[nfd["tr_u"]]
                b_cur = shuf_b[nfd["cur_u"]]
                xa_tr[:, idx_d : idx_d + 5] = b_tr
                xa_cur[:, idx_d : idx_d + 5] = b_cur

                extra_tr = []
                extra_cur = []
                if use_d_int:
                    extra_tr.append(nfd["s_tr"] * b_tr[:, 0])
                    extra_cur.append(nfd["s_cur"] * b_cur[:, 0])
                if use_c_int:
                    extra_tr.append(nfd["s_tr"] * b_tr[:, 1])
                    extra_cur.append(nfd["s_cur"] * b_cur[:, 1])
                xg_tr = _np.column_stack([xa_tr, *extra_tr])
                xg_cur = _np.column_stack([xa_cur, *extra_cur])

                rev_a = _fit_predict_mean_huber_np(xa_tr, nfd["r_tr"], xa_cur, pen_a, eye_a)
                rev_g = _fit_predict_mean_huber_np(xg_tr, nfd["r_tr"], xg_cur, pen_g, eye_g)
                err_a = _np.abs(nfd["r_cur"] - rev_a)
                err_g = _np.abs(nfd["r_cur"] - rev_g)
                q_diffs.append(float((err_a - err_g).mean()))

            null_gains.append(sum(q_diffs) / n_eval_quarters if q_diffs else 0.0)
        backend = "numpy_vectorized_joint_A_and_G"
    else:
        # Zero-dependency pure-Python joint refitting of BOTH Model A and Model G
        for _ in range(n_permutations):
            perm_map = list(range(n_sources_total))
            for grp in movable_cells:
                shuf = grp[:]
                rng.shuffle(shuf)
                for orig_u, new_u in zip(grp, shuf):
                    perm_map[orig_u] = new_u

            q_diffs = []
            for fd in pre_folds:
                xa_tr_p: list[list[float]] = []
                xg_tr_p: list[list[float]] = []
                for row_v, s_v, u_orig in zip(fd["xa_tr"], fd["s_tr"], fd["tr_uids"]):
                    b_tup = uid_bundles[perm_map[u_orig]]
                    ra = row_v[:]
                    ra[idx_d : idx_d + 5] = list(b_tup)
                    xa_tr_p.append(ra)
                    rg = ra[:]
                    if use_d_int:
                        rg.append(s_v * b_tup[0])
                    if use_c_int:
                        rg.append(s_v * b_tup[1])
                    xg_tr_p.append(rg)

                xa_cur_p: list[list[float]] = []
                xg_cur_p: list[list[float]] = []
                for row_v, s_v, u_orig in zip(fd["xa_cur"], fd["s_cur"], fd["cur_uids"]):
                    b_tup = uid_bundles[perm_map[u_orig]]
                    ra = row_v[:]
                    ra[idx_d : idx_d + 5] = list(b_tup)
                    xa_cur_p.append(ra)
                    rg = ra[:]
                    if use_d_int:
                        rg.append(s_v * b_tup[0])
                    if use_c_int:
                        rg.append(s_v * b_tup[1])
                    xg_cur_p.append(rg)

                mdl_a = RegularizedHuberModel(
                    l2_penalty=common_l2_penalty,
                    huber_delta=huber_delta_pp,
                    max_iter=80,
                    tol=1e-6,
                    use_mean_loss_and_fixed_delta=True,
                ).fit(xa_tr_p, fd["r_tr"], A_FEATURE_NAMES)
                mdl_g = RegularizedHuberModel(
                    l2_penalty=common_l2_penalty,
                    huber_delta=huber_delta_pp,
                    max_iter=80,
                    tol=1e-6,
                    use_mean_loss_and_fixed_delta=True,
                ).fit(xg_tr_p, fd["r_tr"], g_feature_names)

                rev_a = mdl_a.predict(xa_cur_p)
                rev_g = mdl_g.predict(xg_cur_p)
                qd = sum(
                    abs(rc - ra_v) - abs(rc - rg_v)
                    for rc, ra_v, rg_v in zip(fd["r_cur"], rev_a, rev_g)
                ) / len(fd["r_cur"])
                q_diffs.append(qd)

            null_gains.append(sum(q_diffs) / n_eval_quarters if q_diffs else 0.0)
        backend = "python_joint_A_and_G"

    from earnings_readthrough.eval.metrics import _linear_quantile

    elapsed_s = round(time.monotonic() - t0, 3)
    sorted_null = sorted(null_gains)
    exceed_count = sum(1 for g in sorted_null if g >= actual_gain_g_vs_a)
    fisher_p = (1.0 + exceed_count) / (1.0 + max(len(sorted_null), 1))
    p95 = _linear_quantile(sorted_null, 0.95) if sorted_null else 0.0

    return {
        "challenge": "01_within_sic2_quarter_joint_A_and_G_source_shuffle",
        "cross_sic2_cell_merging_allowed": False,
        "n_permutations": n_permutations,
        "backend": backend,
        "elapsed_seconds": elapsed_s,
        "n_distinct_sources_total": n_sources_total,
        "n_movable_sources": n_movable_sources,
        "movable_source_fraction": round(n_movable_sources / max(n_sources_total, 1), 4),
        "n_eval_targets_total": len(eval_row_indices),
        "n_movable_eval_targets": n_movable_eval_targets,
        "movable_eval_target_fraction": round(n_movable_eval_targets / max(len(eval_row_indices), 1), 4),
        "cell_size_diagnostics": {
            "n_cells_total": n_cells_total,
            "n_singleton_cells": n_singleton_cells,
            "n_movable_cells_ge2": len(movable_cells),
            "n_cells_ge3": n_cells_ge3,
            "eval_active_cells_total": len(eval_active_cells),
            "eval_movable_cells_ge2": len(eval_movable_cells),
            "eval_log10_distinct_permutations": round(eval_log10_perms, 4),
            "effective_distinct_permutations_capped": eff_distinct_perms_capped,
            "permutation_space_sufficient_for_5pct_test": bool(eval_log10_perms >= math.log10(20.0)),
        },
        "actual_g_vs_a_gain_pp": round(actual_gain_g_vs_a, 4),
        "shuffled_null_mean_gain_pp": round(statistics.mean(sorted_null), 4) if sorted_null else 0.0,
        "shuffled_null_std_pp": round(statistics.stdev(sorted_null), 4) if len(sorted_null) >= 2 else 0.0,
        "shuffled_null_95th_pct_pp": round(p95, 4),
        "exceeds_95th_percentile": bool(n_movable_sources >= 2 and n_movable_eval_targets >= 1 and actual_gain_g_vs_a > p95),
        "fisher_randomization_p_value": round(fisher_p, 4),
        "null_gains_sample": [round(g, 4) for g in null_gains[:1000]],
    }


def run_v2_challenge2_nonlinear_and_capacity(
    scored_rows: list[dict[str, Any]],
    eval_splits: tuple[str, ...] = ("historical_test",),
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Challenge 02: Compare `Model G` against `Model A`, `Model N`, `N_GBT` (depth-3 boosted trees),
    `G_capacity` (matched-DOF interaction control `s * length + s * has_evidence`), and `G_dict`.
    """
    sl = filter_evaluation_slice(scored_rows, eval_splits, require_announced_peer=True)
    if not sl:
        return {"status": "empty_eval_slice"}

    comparisons: dict[str, Any] = {}
    for bmk in ("a", "n", "n_gbt", "g_capacity", "g_dict"):
        if f"pred_{bmk}_pp" not in sl[0] or "pred_g_pp" not in sl[0]:
            continue
        rep = evaluate_model_ladder(sl, model_keys=(bmk, "g"), benchmark_key=bmk, n_boot=n_boot)
        g_d = rep["models"]["g"]
        b_d = rep["models"][bmk]
        comparisons[f"g_vs_{bmk}"] = {
            f"{bmk}_quarter_equal_mae_pp": b_d["quarter_equal_mae_pp"],
            "g_quarter_equal_mae_pp": g_d["quarter_equal_mae_pp"],
            "paired_mae_gain_quarter_mean_pp": g_d[f"paired_mae_gain_vs_{bmk}_quarter_mean_pp"],
            "circular_2q_boot_95ci_pp": g_d["circular_2q_boot_95ci_pp"],
            "circular_4q_boot_95ci_pp": g_d["circular_4q_boot_95ci_pp"],
            "qtz_panel_epa_t_stat": g_d["qtz_panel_epa_t_stat"],
            "three_way_cluster_t_stat": g_d["three_way_cluster_t_stat"],
            "positive_quarters_count": g_d["positive_quarters_count"],
        }

    return {
        "challenge": "02_nonlinear_numerical_and_matched_capacity_controls",
        "n_obs": len(sl),
        "comparisons": comparisons,
    }


def run_v2_challenge3_episode_and_dominance_sensitivities(
    scored_rows: list[dict[str, Any]],
    eval_splits: tuple[str, ...] = ("historical_test",),
    *,
    common_l2_penalty: float = 0.1,
    huber_delta_pp: float = 5.0,
    winsorize_quantiles: tuple[float, float] = (0.01, 0.99),
    active_interactions: tuple[str, ...] = ("D", "C"),
    min_warmup_quarters: int = 4,
    min_train_rows: int = 8,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Challenge 03: Episode Dominance, Bellwether Source Concentration, Recast & Lead-Time Sensitivities.

    Evaluates:
      1. `leave_one_year_out` (held-out year drop),
      2. `leave_one_sic2_out` (both eval drop AND true out-of-SIC2 refitted `A` & `G` zero-shot LOSO),
      3. `remove_most_reused_source` (drops most reused `primary_source_cik` overall and top-1 per SIC2),
      4. `exclude_recast_denominators` (drops target or source rows with recast prior-year revenue),
      5. `plus_2_business_days_lead_time` (requires target reveal strictly after `tau + 2 EDGAR business days`, refitted),
      6. `growth_vs_surprise_sign_split` (concordant vs. divergent growth-vs-surprise signs, e.g., Delta Q2 2024).
    """
    from datetime import date as _date
    from earnings_readthrough.models.revision_ladder import run_quarterly_revision_ladder
    from earnings_readthrough.pit_clock import next_edgar_business_day

    sl = filter_evaluation_slice(scored_rows, eval_splits, require_announced_peer=True)
    if not sl:
        return {"status": "empty_eval_slice"}
    total_eval_n = len(sl)

    def _score_sub(sub_rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub_rows:
            return {"n_obs": 0, "coverage_retained_fraction": 0.0}
        rep = evaluate_model_ladder(sub_rows, model_keys=("n", "a", "g"), benchmark_key="a", n_boot=n_boot)
        gd = rep["models"]["g"]
        ad = rep["models"]["a"]
        nd = rep["models"]["n"]
        return {
            "n_obs": len(sub_rows),
            "n_quarters": rep["n_quarters"],
            "coverage_retained_fraction": round(len(sub_rows) / max(total_eval_n, 1), 4),
            "n_mae_pp": nd["quarter_equal_mae_pp"],
            "a_mae_pp": ad["quarter_equal_mae_pp"],
            "g_mae_pp": gd["quarter_equal_mae_pp"],
            "g_vs_a_gain_pp": gd["paired_mae_gain_vs_a_quarter_mean_pp"],
            "circular_2q_boot_95ci_pp": gd["circular_2q_boot_95ci_pp"],
            "positive_quarters_count": gd["positive_quarters_count"],
        }

    # 1. Leave-One-Year-Out
    years = sorted({str(r["calendar_quarter"])[:4] for r in sl})
    loyo: dict[str, Any] = {}
    for yr in years:
        rem = [r for r in sl if not str(r["calendar_quarter"]).startswith(yr)]
        loyo[f"drop_{yr}"] = _score_sub(rem)

    # 2. Leave-One-SIC2-Out (eval drop + TRUE out-of-SIC2 refitted A & G)
    sic2_list = sorted({_resolve_v2_sic2(r) for r in sl})
    drop_sic2: dict[str, Any] = {}
    within_sic2: dict[str, Any] = {}
    true_loso_sic2: dict[str, Any] = {}
    eval_set = set(eval_splits)

    for s2 in sic2_list:
        within_sic2[f"sic_{s2}"] = _score_sub([r for r in sl if _resolve_v2_sic2(r) == s2])
        drop_sic2[f"drop_sic_{s2}"] = _score_sub([r for r in sl if _resolve_v2_sic2(r) != s2])

        # True out-of-SIC2 refit: train ONLY on SIC2 != s2, evaluate zero-shot on SIC2 == s2
        by_q_all: dict[str, list[dict[str, Any]]] = {}
        for r in scored_rows:
            by_q_all.setdefault(str(r["calendar_quarter"]), []).append(r)
        o_qs = sorted(by_q_all.keys())
        w_qs = set(o_qs[:min_warmup_quarters])
        other_hist: list[dict[str, Any]] = []
        loso_scored_s2: list[dict[str, Any]] = []

        from earnings_readthrough.models.revision_ladder import (
            A_FEATURE_NAMES,
            TrainingFoldPreprocessor,
            compute_quarter_end_training_cutoff_et,
            is_training_row_revealed_by_quarter_freeze,
        )

        g_fnames = A_FEATURE_NAMES + tuple(f"source_s_x_{lbl}" for lbl in active_interactions)
        for cq in o_qs:
            c_rows = by_q_all[cq]
            freeze_cutoff_et, earliest_tau_et = compute_quarter_end_training_cutoff_et(cq, c_rows)
            tr_other = [
                hr
                for hr in other_hist
                if is_training_row_revealed_by_quarter_freeze(hr, cq, freeze_cutoff_et, earliest_tau_et)
            ]
            c_target_s2 = [
                cr
                for cr in c_rows
                if (cq not in w_qs)
                and str(cr.get("split_name")) in eval_set
                and int(cr.get("num_announced_tnic_peers", 0)) >= 1
                and _resolve_v2_sic2(cr) == s2
            ]
            if c_target_s2 and len(tr_other) >= min_train_rows:
                pre = TrainingFoldPreprocessor(
                    q_low=winsorize_quantiles[0], q_high=winsorize_quantiles[1]
                ).fit(tr_other)
                tr_v = [pre.build_model_vectors(hr, active_interactions=active_interactions) for hr in tr_other]
                r_tr = [
                    float(
                        hr.get(
                            "r_target_revision_pp",
                            float(hr["y_target_pp"]) - float(hr.get("b_target_pp", hr["y_lag1_pp"])),
                        )
                    )
                    for hr in tr_other
                ]
                cur_v = [pre.build_model_vectors(cr, active_interactions=active_interactions) for cr in c_target_s2]
                ma = RegularizedHuberModel(
                    l2_penalty=common_l2_penalty,
                    huber_delta=huber_delta_pp,
                    use_mean_loss_and_fixed_delta=True,
                ).fit([v["a"] for v in tr_v], r_tr, A_FEATURE_NAMES)
                mg = RegularizedHuberModel(
                    l2_penalty=common_l2_penalty,
                    huber_delta=huber_delta_pp,
                    use_mean_loss_and_fixed_delta=True,
                ).fit([v["g"] for v in tr_v], r_tr, g_fnames)
                ra_l, rg_l = ma.predict([v["a"] for v in cur_v]), mg.predict([v["g"] for v in cur_v])
                for cr, ra_val, rg_val in zip(c_target_s2, ra_l, rg_l):
                    rc = dict(cr)
                    bv = float(cr.get("b_target_pp", cr["y_lag1_pp"]))
                    rc["pred_a_pp"] = round(bv + ra_val, 4)
                    rc["pred_g_pp"] = round(bv + rg_val, 4)
                    loso_scored_s2.append(rc)
            for cr in c_rows:
                if _resolve_v2_sic2(cr) != s2:
                    other_hist.append(cr)
        true_loso_sic2[f"zero_shot_on_sic_{s2}"] = _score_sub(loso_scored_s2)

    # 3. Remove Most Reused Source Company (overall & top-1 per SIC2)
    src_freq: dict[str, int] = {}
    src_freq_by_s2: dict[int, dict[str, int]] = {}
    for r in sl:
        scik = str(r.get("primary_source_cik") or _resolve_v2_source_key(r))
        s2 = _resolve_v2_sic2(r)
        src_freq[scik] = src_freq.get(scik, 0) + 1
        b_s2 = src_freq_by_s2.setdefault(s2, {})
        b_s2[scik] = b_s2.get(scik, 0) + 1

    top_global_source = max(src_freq.items(), key=lambda kv: (kv[1], kv[0]))[0] if src_freq else ""
    top_per_sic2_sources = {
        max(b.items(), key=lambda kv: (kv[1], kv[0]))[0] for b in src_freq_by_s2.values() if b
    }

    no_top1_global = [
        r for r in sl if str(r.get("primary_source_cik") or _resolve_v2_source_key(r)) != top_global_source
    ]
    no_top1_per_sic2 = [
        r for r in sl if str(r.get("primary_source_cik") or _resolve_v2_source_key(r)) not in top_per_sic2_sources
    ]

    # 4. Exclude Recast / Discontinued-Operations Denominators (eval slice AND full recast-free refit)
    def _is_clean_non_recast(row: dict[str, Any]) -> bool:
        return (
            int(row.get("is_recast_denominator", 0)) == 0
            and int(row.get("primary_source_is_recast", 0)) == 0
            and int(row.get("has_discontinued_ops_tag", 0)) == 0
            and int(row.get("primary_source_has_discontinued_ops_tag", 0)) == 0
        )

    no_recasts = [r for r in sl if _is_clean_non_recast(r)]
    recast_free_pool = [dict(r) for r in scored_rows if _is_clean_non_recast(r)]
    if recast_free_pool:
        rescored_no_recasts, _ = run_quarterly_revision_ladder(
            recast_free_pool,
            common_l2_penalty=common_l2_penalty,
            huber_delta_pp=huber_delta_pp,
            winsorize_quantiles=winsorize_quantiles,
            active_interactions=active_interactions,
            include_n_gbt=False,
            min_warmup_quarters=min_warmup_quarters,
            min_train_rows=min_train_rows,
        )
        sl_no_recasts_refitted = filter_evaluation_slice(
            rescored_no_recasts, eval_splits, require_announced_peer=True
        )
    else:
        sl_no_recasts_refitted = []

    # 5. +2 Additional EDGAR Business Days Lead-Time Sensitivity (fixed-tau slice AND DST-exact refitted panel)
    from earnings_readthrough.pit_clock import end_of_day_et, parse_iso_et

    plus_2bd_pool: list[dict[str, Any]] = []
    sl_2bd_fixed_tau: list[dict[str, Any]] = []
    for r in scored_rows:
        try:
            tau_d = parse_iso_et(str(r["forecast_tau_et"])).date()
            rev_dt = parse_iso_et(str(r["target_earliest_reveal_et"]))
            tau_plus_2bd = next_edgar_business_day(tau_d, 2)
            tau_plus_2bd_et = end_of_day_et(tau_plus_2bd)
            if rev_dt > tau_plus_2bd_et:
                rc = dict(r)
                rc["forecast_tau_et"] = tau_plus_2bd_et.isoformat()
                pe_raw = str(r.get("period_end") or "")[:10]
                if len(pe_raw) == 10:
                    rc["days_since_quarter_close"] = float((tau_plus_2bd - _date.fromisoformat(pe_raw)).days)
                plus_2bd_pool.append(rc)
        except Exception:
            continue

    for r in sl:
        try:
            tau_d = parse_iso_et(str(r["forecast_tau_et"])).date()
            rev_dt = parse_iso_et(str(r["target_earliest_reveal_et"]))
            if rev_dt > end_of_day_et(next_edgar_business_day(tau_d, 2)):
                sl_2bd_fixed_tau.append(r)
        except Exception:
            continue

    if plus_2bd_pool:
        rescored_2bd, _ = run_quarterly_revision_ladder(
            plus_2bd_pool,
            common_l2_penalty=common_l2_penalty,
            huber_delta_pp=huber_delta_pp,
            winsorize_quantiles=winsorize_quantiles,
            active_interactions=active_interactions,
            include_n_gbt=False,
            min_warmup_quarters=min_warmup_quarters,
            min_train_rows=min_train_rows,
        )
        sl_2bd = filter_evaluation_slice(rescored_2bd, eval_splits, require_announced_peer=True)
    else:
        sl_2bd = []

    # 6. Reported Growth vs. Surprise Sign-Divergence Split (e.g., Delta Q2 2024: +6.93% YoY vs -0.82 pp surprise)
    def _is_sign_divergent(row: dict[str, Any]) -> bool:
        if "primary_source_sign_mismatch" in row:
            return int(row["primary_source_sign_mismatch"]) == 1
        g_yoy = float(row.get("primary_source_yoy_pp", 0.0))
        s_pp = float(row.get("primary_source_surprise_pp", 0.0))
        return (g_yoy > 0.0 and s_pp < 0.0) or (g_yoy < 0.0 and s_pp > 0.0)

    sign_divergent = [r for r in sl if _is_sign_divergent(r)]
    sign_concordant = [r for r in sl if not _is_sign_divergent(r)]

    return {
        "challenge": "03_episode_dominance_recast_leadtime_and_sign_divergence",
        "baseline_full_eval": _score_sub(sl),
        "leave_one_year_out": loyo,
        "within_sic2": within_sic2,
        "leave_one_sic2_out": drop_sic2,
        "true_out_of_sic2_refitted_loso": true_loso_sic2,
        "remove_most_reused_source": {
            "most_reused_global_source_cik": top_global_source,
            "most_reused_global_source_target_count": src_freq.get(top_global_source, 0),
            "drop_global_top1_source": _score_sub(no_top1_global),
            "drop_top1_source_per_sic2": _score_sub(no_top1_per_sic2),
        },
        "exclude_recast_denominators": _score_sub(no_recasts),
        "exclude_recast_denominators_refitted": _score_sub(sl_no_recasts_refitted),
        "plus_2_business_days_lead_time_fixed_tau_slice": _score_sub(sl_2bd_fixed_tau),
        "plus_2_business_days_lead_time_refitted": _score_sub(sl_2bd),
        "growth_vs_surprise_sign_split": {
            "sign_concordant_growth_and_surprise": _score_sub(sign_concordant),
            "sign_divergent_growth_vs_surprise": _score_sub(sign_divergent),
        },
    }


def run_v2_predetermined_challenges(
    scored_rows: list[dict[str, Any]],
    eval_splits: tuple[str, ...] = ("historical_test",),
    *,
    n_permutations: int = 500,
    common_l2_penalty: float = 0.1,
    huber_delta_pp: float = 5.0,
    winsorize_quantiles: tuple[float, float] = (0.01, 0.99),
    active_interactions: tuple[str, ...] = ("D", "C"),
    h2_enabled_by_qc: bool = True,
    min_warmup_quarters: int = 4,
    min_train_rows: int = 12,
) -> dict[str, Any]:
    """Run all three V2 Predetermined Challenges (`01`, `02`, `03`), H2 directional slopes, and headline criteria."""
    from earnings_readthrough.eval.h2_slopes import evaluate_h2_directional_transfer_slopes
    from earnings_readthrough.eval.metrics import evaluate_v2_headline_decision_criteria

    sl = filter_evaluation_slice(scored_rows, eval_splits, require_announced_peer=True)
    ladder_vs_a = evaluate_model_ladder(
        sl,
        model_keys=("z", "p", "o", "n", "n_gbt", "a", "g_capacity", "g_dict", "g"),
        benchmark_key="a",
        n_boot=5000,
    )
    c1 = run_v2_challenge1_source_explanation_shuffle(
        scored_rows,
        eval_splits=eval_splits,
        n_permutations=n_permutations,
        common_l2_penalty=common_l2_penalty,
        huber_delta_pp=huber_delta_pp,
        winsorize_quantiles=winsorize_quantiles,
        active_interactions=active_interactions,
        min_warmup_quarters=min_warmup_quarters,
        min_train_rows=min_train_rows,
    )
    c2 = run_v2_challenge2_nonlinear_and_capacity(scored_rows, eval_splits=eval_splits)
    c3 = run_v2_challenge3_episode_and_dominance_sensitivities(
        scored_rows,
        eval_splits=eval_splits,
        common_l2_penalty=common_l2_penalty,
        huber_delta_pp=huber_delta_pp,
        winsorize_quantiles=winsorize_quantiles,
        active_interactions=active_interactions,
        min_warmup_quarters=min_warmup_quarters,
        min_train_rows=max(8, min_train_rows // 2),
    )
    h2 = evaluate_h2_directional_transfer_slopes(
        scored_rows,
        common_l2_penalty=common_l2_penalty,
        huber_delta_pp=huber_delta_pp,
        winsorize_quantiles=winsorize_quantiles,
        active_interactions=active_interactions,
        eval_splits=eval_splits,
        h2_enabled_by_qc=h2_enabled_by_qc,
        min_warmup_quarters=min_warmup_quarters,
        min_train_rows=min_train_rows,
    )
    headline = evaluate_v2_headline_decision_criteria(ladder_vs_a, c1)
    from earnings_readthrough.eval.qc_gates import classify_v2_empirical_outcome_taxonomy

    m_rep = ladder_vs_a.get("models", {})
    g_m = m_rep.get("g", {})
    a_m = m_rep.get("a", {})
    n_m = m_rep.get("n", {})
    o_m = m_rep.get("o", {})
    ci2_g = g_m.get("circular_2q_boot_95ci_pp", [0.0, 0.0])
    outcome_tax = classify_v2_empirical_outcome_taxonomy(
        g_vs_a_gain_pp=float(g_m.get("paired_mae_gain_vs_a_quarter_mean_pp", 0.0)),
        g_vs_a_ci_low_pp=float(ci2_g[0]) if ci2_g else 0.0,
        g_mae_pp=float(g_m.get("quarter_equal_mae_pp", float("inf"))),
        a_mae_pp=float(a_m.get("quarter_equal_mae_pp", float("inf"))),
        n_mae_pp=float(n_m.get("quarter_equal_mae_pp", float("inf"))),
        o_mae_pp=float(o_m.get("quarter_equal_mae_pp", float("inf"))),
        exceeds_shuffle_95pct=bool(headline.get("criterion_5_exceeds_challenge1_shuffle_95pct", False)),
        h2_report=h2,
    )
    if list(active_interactions) == ["D"]:
        caveats = list(outcome_tax.get("mandatory_reporting_caveats") or [])
        if "competition_channel_dropped_pre_test_shared_demand_transfer_only" not in caveats:
            caveats.append("competition_channel_dropped_pre_test_shared_demand_transfer_only")
        outcome_tax["mandatory_reporting_caveats"] = caveats

    return {
        "ladder_vs_additive_benchmark": ladder_vs_a,
        "headline_decision_criteria": headline,
        "empirical_outcome_taxonomy": outcome_tax,
        "challenge_01_source_explanation_shuffle": c1,
        "challenge_02_nonlinear_and_capacity": c2,
        "challenge_03_episode_and_dominance": c3,
        "h2_directional_transfer_slopes": h2,
    }
