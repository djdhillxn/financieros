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
        "shuffled_null_95th_pct_pp": round(sorted_null[int(0.95 * len(sorted_null))], 4)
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
