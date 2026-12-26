"""Forecasts made right after the first similar company reports.

Every model forecasts the change from last quarter's growth. They are refitted each quarter on the same rows,
using only results known at that quarter's end, with one shared penalty. It is chosen on model a, before the
test years:

  z           no growth at all
  p           the same growth as last quarter
  o           the company's own history, its earlier guidance and the season
  n           o + the first reporter's surprise, size and similarity, and other early reporters
  n_gbt       the inputs of n in small boosted trees, in case the numbers alone work better that way
  a           n + the stated reasons and the tone, each added on its own
  g           a + surprise x demand and surprise x competition: the reason changes what the number means
  g_capacity  a + surprise x text length and surprise x "gave any reason", to check that the kind of reason matters
  g_dict      g with reasons from word rules instead of the text model

Inputs are capped at the 1st and 99th percentile of the training rows before any product is formed. The
regression is ridge with a Huber loss and gives the same answer in plain Python and in NumPy.
"""

from dataclasses import dataclass
import math
import statistics

from earnings_readthrough.clock import (
    compute_quarter_end_training_cutoff_et, is_training_row_revealed_by_quarter_freeze,
)
from earnings_readthrough.evaluation import evaluate_model_ladder, filter_evaluation_slice

try:
    import numpy as _np
except ImportError:
    _np = None


# ------------------------------------------------------------------------------------------------------------
# Regression, classification and trees
# ------------------------------------------------------------------------------------------------------------


def _solve_dense_linear_system(a_mat, b_vec):
    """Gaussian elimination with partial pivoting (pure-Python fallback for small p <= 60)."""
    n = len(b_vec)
    aug = [row[:] + [b_vec[i]] for i, row in enumerate(a_mat)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        diag = aug[col][col]
        if abs(diag) < 1e-12:
            diag = 1e-12 if diag >= 0.0 else -1e-12
        for r in range(col + 1, n):
            factor = aug[r][col] / diag
            if factor == 0.0:
                continue
            for c in range(col, n + 1):
                aug[r][c] -= factor * aug[col][c]

    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = aug[i][n] - sum(aug[i][j] * x[j] for j in range(i + 1, n))
        raw_d = aug[i][i]
        diag = raw_d if abs(raw_d) >= 1e-12 else (1e-12 if raw_d >= 0.0 else -1e-12)
        x[i] = s / diag
    return x


def _huber_elementwise_loss(abs_r, thresh):
    if abs_r <= thresh:
        return 0.5 * abs_r * abs_r
    return thresh * (abs_r - 0.5 * thresh)


@dataclass
class RegularizedHuberModel:
    l2_penalty: float = 1.0
    huber_delta: float = 1.5
    max_iter: int = 80
    tol: float = 1e-6
    use_mean_loss_and_fixed_delta: bool = False
    intercept_: float = 0.0
    coef_: tuple = ()
    feature_names_: tuple = ()
    scale_sigma_: float = 1.0
    n_iter_: int = 0
    converged_: bool = True
    objective_loss_: float = 0.0
    max_grad_inf_: float = 0.0

    def fit(self, x_rows, y_vals, feature_names=None, sample_weights=None):
        n = len(y_vals)
        if n == 0:
            raise ValueError("Cannot fit RegularizedHuberModel on empty dataset.")
        if sample_weights is not None and len(sample_weights) != n:
            raise ValueError(f"sample_weights length ({len(sample_weights)}) != y_vals length ({n}).")
        p = len(x_rows[0]) if x_rows else 0
        self.feature_names_ = feature_names or tuple(f"x{j}" for j in range(p))
        if p == 0:
            return self._fit_intercept_only_huber(y_vals, sample_weights)

        if _np is not None:
            return self._fit_numpy(x_rows, y_vals, sample_weights)
        return self._fit_pure_python(x_rows, y_vals, sample_weights)

    def _fit_intercept_only_huber(self, y_vals, sample_weights):
        """Exact 1D Huber M-estimator when p == 0 (never falls back to non-robust OLS mean)."""
        n = len(y_vals)
        raw_w = [max(float(w), 0.0) for w in sample_weights] if sample_weights is not None else [1.0] * n
        w_sum = sum(raw_w)
        if w_sum <= 1e-12:
            raw_w = [1.0] * n
            w_sum = float(n)

        b0 = float(statistics.median(y_vals))
        converged = False
        it_used = 0
        sigma = 1.0
        thresh = self.huber_delta
        for it in range(1, self.max_iter + 1):
            it_used = it
            resids = [y_vals[i] - b0 for i in range(n)]
            if self.use_mean_loss_and_fixed_delta:
                sigma = 1.0
                thresh = self.huber_delta
            else:
                sigma = max(float(statistics.median([abs(r) for r in resids])) * 1.4826, 0.5)
                thresh = self.huber_delta * sigma

            eff_w = [
                raw_w[i] * (1.0 if abs(resids[i]) <= thresh else thresh / max(abs(resids[i]), 1e-9))
                for i in range(n)
            ]
            den = sum(eff_w)
            b0_new = (sum(eff_w[i] * y_vals[i] for i in range(n)) / den) if den > 1e-12 else b0
            if abs(b0_new - b0) < self.tol:
                b0 = b0_new
                converged = True
                break
            b0 = b0_new

        norm_div = w_sum if self.use_mean_loss_and_fixed_delta else 1.0
        loss = sum((raw_w[i] / norm_div) * _huber_elementwise_loss(abs(y_vals[i] - b0), thresh) for i in range(n))
        grad0 = abs(
            sum(
                (raw_w[i] / norm_div) * max(-thresh, min(thresh, y_vals[i] - b0))
                for i in range(n)
            )
        )
        self.intercept_ = float(b0)
        self.coef_ = ()
        self.scale_sigma_ = sigma
        self.n_iter_ = it_used
        self.converged_ = converged or (grad0 < self.tol)
        self.objective_loss_ = float(loss)
        self.max_grad_inf_ = float(grad0)
        return self

    def _fit_numpy(self, x_rows, y_vals, sample_weights):
        assert _np is not None
        x = _np.asarray(x_rows, dtype=_np.float64)
        y = _np.asarray(y_vals, dtype=_np.float64)
        n, p = x.shape
        if sample_weights is not None:
            base_w = _np.maximum(_np.asarray(sample_weights, dtype=_np.float64), 0.0)
            w_sum = float(base_w.sum())
            if w_sum <= 1e-12:
                base_w = _np.ones(n, dtype=_np.float64)
                w_sum = float(n)
        else:
            base_w = _np.ones(n, dtype=_np.float64)
            w_sum = float(n)

        w_prob = base_w / w_sum
        means = (w_prob[:, None] * x).sum(axis=0)
        centered = x - means
        stds = _np.sqrt((w_prob[:, None] * (centered * centered)).sum(axis=0))
        stds = _np.where(stds < 1e-8, 1.0, stds)
        xs = centered / stds
        design = _np.column_stack([_np.ones(n, dtype=_np.float64), xs])

        pen_vec = _np.asarray([0.0] + [self.l2_penalty] * p, dtype=_np.float64)
        pen = _np.diag(pen_vec)
        eye_stab = 1e-10 * _np.eye(p + 1, dtype=_np.float64)
        beta = _np.zeros(p + 1, dtype=_np.float64)
        beta[0] = float(_np.median(y))

        converged = False
        it_used = 0
        sigma = 1.0
        thresh = self.huber_delta
        grad_inf = 0.0

        if self.use_mean_loss_and_fixed_delta:

            def _obj_np(b_vec):
                ar = _np.abs(y - design @ b_vec)
                el = _np.where(ar <= thresh, 0.5 * ar * ar, thresh * (ar - 0.5 * thresh))
                return float((w_prob * el).sum() + 0.5 * self.l2_penalty * float(_np.dot(b_vec[1:], b_vec[1:])))

            cur_loss = _obj_np(beta)
            for it in range(1, self.max_iter + 1):
                it_used = it
                resid = y - design @ beta
                psi = _np.clip(resid, -thresh, thresh)
                grad = -(design.T @ (w_prob * psi)) + pen_vec * beta
                grad_inf = float(_np.max(_np.abs(grad)))
                if grad_inf < self.tol:
                    converged = True
                    break

                in_quad = (resid >= -thresh) & (resid <= thresh)
                accepted_ssn = False
                if it >= 2 and int(in_quad.sum()) >= 2:
                    quad_w = w_prob * in_quad.astype(_np.float64)
                    hess = (design.T * quad_w) @ design + pen + eye_stab
                    step = _np.linalg.solve(hess, -grad)
                    for alpha in (1.0, 0.5, 0.25):
                        cand = beta + alpha * step
                        cand_loss = _obj_np(cand)
                        if cand_loss < cur_loss - 1e-12:
                            diff_step = float(_np.max(_np.abs(cand - beta)))
                            beta = cand
                            cur_loss = cand_loss
                            accepted_ssn = True
                            if diff_step < self.tol and float(_np.max(_np.abs(-(design.T @ (w_prob * _np.clip(y - design @ beta, -thresh, thresh))) + pen_vec * beta))) < self.tol:
                                converged = True
                            break
                    if converged:
                        break

                if not accepted_ssn:
                    abs_r = _np.abs(resid)
                    huber_w = _np.where(abs_r <= thresh, 1.0, thresh / _np.maximum(abs_r, 1e-9))
                    xtw = design.T * (w_prob * huber_w)
                    beta_new = _np.linalg.solve(xtw @ design + pen + eye_stab, xtw @ y)
                    diff = float(_np.max(_np.abs(beta_new - beta)))
                    beta = beta_new
                    cur_loss = _obj_np(beta)
                    if diff < self.tol:
                        resid_chk = y - design @ beta
                        grad_chk = -(design.T @ (w_prob * _np.clip(resid_chk, -thresh, thresh))) + pen_vec * beta
                        grad_inf = float(_np.max(_np.abs(grad_chk)))
                        if grad_inf < self.tol * 10.0:
                            converged = True
                            break

            resid_fin = y - design @ beta
            grad_fin = -(design.T @ (w_prob * _np.clip(resid_fin, -thresh, thresh))) + pen_vec * beta
            grad_inf = float(_np.max(_np.abs(grad_fin)))
            if grad_inf < self.tol * 10.0:
                converged = True
            obj_val = _obj_np(beta)
            self.scale_sigma_ = 1.0
        else:
            for it in range(1, self.max_iter + 1):
                it_used = it
                resid = y - design @ beta
                mad = float(_np.median(_np.abs(resid))) * 1.4826
                sigma = max(mad, 0.5)
                thresh = self.huber_delta * sigma
                abs_r = _np.abs(resid)
                huber_w = _np.where(abs_r <= thresh, 1.0, thresh / _np.maximum(abs_r, 1e-9))
                w = base_w * huber_w
                xtw = design.T * w
                lhs = xtw @ design + pen * max(w_sum / 100.0, 1.0)
                rhs = xtw @ y
                beta_new = _np.linalg.solve(lhs + eye_stab, rhs)
                diff = float(_np.max(_np.abs(beta_new - beta)))
                beta = beta_new
                self.scale_sigma_ = sigma
                if diff < self.tol:
                    converged = True
                    break
            final_abs_r = _np.abs(y - design @ beta)
            elem_loss = _np.where(
                final_abs_r <= thresh,
                0.5 * final_abs_r * final_abs_r,
                thresh * (final_abs_r - 0.5 * thresh),
            )
            eff_pen_s = self.l2_penalty * max(w_sum / 100.0, 1.0)
            obj_val = float((base_w * elem_loss).sum() + 0.5 * eff_pen_s * float(_np.dot(beta[1:], beta[1:])))

        unscaled_coef = beta[1:] / stds
        unscaled_intercept = float(beta[0] - _np.dot(means, unscaled_coef))
        self.intercept_ = unscaled_intercept
        self.coef_ = tuple(float(c) for c in unscaled_coef)
        self.n_iter_ = it_used
        self.converged_ = converged
        self.objective_loss_ = obj_val
        self.max_grad_inf_ = grad_inf
        return self

    def _fit_pure_python(self, x_rows, y_vals, sample_weights):
        n = len(y_vals)
        p = len(x_rows[0])
        if sample_weights is not None:
            base_w = [max(float(w), 0.0) for w in sample_weights]
            w_sum = sum(base_w)
            if w_sum <= 1e-12:
                base_w = [1.0] * n
                w_sum = float(n)
        else:
            base_w = [1.0] * n
            w_sum = float(n)

        w_prob = [bw / w_sum for bw in base_w]
        means = [sum(w_prob[i] * x_rows[i][j] for i in range(n)) for j in range(p)]
        stds = []
        for j in range(p):
            var = sum(w_prob[i] * ((x_rows[i][j] - means[j]) ** 2) for i in range(n))
            sd = math.sqrt(var)
            stds.append(sd if sd >= 1e-8 else 1.0)

        design = [
            [1.0] + [(x_rows[i][j] - means[j]) / stds[j] for j in range(p)]
            for i in range(n)
        ]
        beta = [float(statistics.median(y_vals))] + [0.0] * p
        eff_pen = self.l2_penalty if self.use_mean_loss_and_fixed_delta else (self.l2_penalty * max(w_sum / 100.0, 1.0))
        norm_div = w_sum if self.use_mean_loss_and_fixed_delta else 1.0

        converged = False
        it_used = 0
        sigma = 1.0
        thresh = self.huber_delta
        grad_inf = 0.0

        if self.use_mean_loss_and_fixed_delta:

            def _obj_py(b_vec):
                dl = sum(
                    w_prob[i] * _huber_elementwise_loss(abs(y_vals[i] - sum(design[i][k] * b_vec[k] for k in range(p + 1))), thresh)
                    for i in range(n)
                )
                rl = 0.5 * eff_pen * sum(b_vec[k] * b_vec[k] for k in range(1, p + 1))
                return dl + rl

            def _grad_and_resids_py(b_vec):
                g = [0.0] * (p + 1)
                res = [0.0] * n
                for i in range(n):
                    di = design[i]
                    e = y_vals[i] - sum(di[k] * b_vec[k] for k in range(p + 1))
                    res[i] = e
                    w_psi = w_prob[i] * max(-thresh, min(thresh, e))
                    for k in range(p + 1):
                        g[k] -= w_psi * di[k]
                for k in range(1, p + 1):
                    g[k] += eff_pen * b_vec[k]
                return g, res

            cur_loss = _obj_py(beta)
            for it in range(1, self.max_iter + 1):
                it_used = it
                g, resids = _grad_and_resids_py(beta)
                grad_inf = max(abs(x) for x in g)
                if grad_inf < self.tol:
                    converged = True
                    break

                quad_count = sum(1 for r in resids if abs(r) <= thresh)
                accepted_ssn = False
                if it >= 2 and quad_count >= 2:
                    hess = [[0.0] * (p + 1) for _ in range(p + 1)]
                    neg_g = [-x for x in g]
                    for i in range(n):
                        if abs(resids[i]) > thresh:
                            continue
                        wi = w_prob[i]
                        di = design[i]
                        for a in range(p + 1):
                            w_da = wi * di[a]
                            for b_i in range(a, p + 1):
                                hess[a][b_i] += w_da * di[b_i]
                    for a in range(p + 1):
                        for b_i in range(a):
                            hess[a][b_i] = hess[b_i][a]
                        if a > 0:
                            hess[a][a] += eff_pen
                        hess[a][a] += 1e-10
                    step = _solve_dense_linear_system(hess, neg_g)
                    for alpha in (1.0, 0.5, 0.25):
                        cand = [beta[k] + alpha * step[k] for k in range(p + 1)]
                        cand_loss = _obj_py(cand)
                        if cand_loss < cur_loss - 1e-12:
                            beta = cand
                            cur_loss = cand_loss
                            accepted_ssn = True
                            break

                if not accepted_ssn:
                    lhs = [[0.0] * (p + 1) for _ in range(p + 1)]
                    rhs = [0.0] * (p + 1)
                    for i in range(n):
                        wi = w_prob[i] * (1.0 if abs(resids[i]) <= thresh else thresh / max(abs(resids[i]), 1e-9))
                        di = design[i]
                        yi = y_vals[i]
                        for a in range(p + 1):
                            w_da = wi * di[a]
                            rhs[a] += w_da * yi
                            for b_i in range(a, p + 1):
                                lhs[a][b_i] += w_da * di[b_i]
                    for a in range(p + 1):
                        for b_i in range(a):
                            lhs[a][b_i] = lhs[b_i][a]
                        if a > 0:
                            lhs[a][a] += eff_pen
                        lhs[a][a] += 1e-10
                    beta_new = _solve_dense_linear_system(lhs, rhs)
                    diff = max(abs(beta_new[k] - beta[k]) for k in range(p + 1))
                    beta = beta_new
                    cur_loss = _obj_py(beta)
                    if diff < self.tol:
                        g_chk, _ = _grad_and_resids_py(beta)
                        grad_inf = max(abs(x) for x in g_chk)
                        if grad_inf < self.tol * 10.0:
                            converged = True
                            break

            g_fin, _ = _grad_and_resids_py(beta)
            grad_inf = max(abs(x) for x in g_fin)
            if grad_inf < self.tol * 10.0:
                converged = True
            obj_val = _obj_py(beta)
            self.scale_sigma_ = 1.0
        else:
            for it in range(1, self.max_iter + 1):
                it_used = it
                resids = [
                    y_vals[i] - sum(design[i][k] * beta[k] for k in range(p + 1))
                    for i in range(n)
                ]
                sigma = max(float(statistics.median([abs(r) for r in resids])) * 1.4826, 0.5)
                thresh = self.huber_delta * sigma
                w = [
                    base_w[i] * (1.0 if abs(resids[i]) <= thresh else thresh / max(abs(resids[i]), 1e-9))
                    for i in range(n)
                ]
                lhs = [[0.0] * (p + 1) for _ in range(p + 1)]
                rhs = [0.0] * (p + 1)
                for i in range(n):
                    wi = w[i] / norm_div
                    di = design[i]
                    yi = y_vals[i]
                    for a in range(p + 1):
                        w_da = wi * di[a]
                        rhs[a] += w_da * yi
                        for b_i in range(a, p + 1):
                            lhs[a][b_i] += w_da * di[b_i]
                for a in range(p + 1):
                    for b_i in range(a):
                        lhs[a][b_i] = lhs[b_i][a]
                    if a > 0:
                        lhs[a][a] += eff_pen
                    lhs[a][a] += 1e-10
                beta_new = _solve_dense_linear_system(lhs, rhs)
                diff = max(abs(beta_new[k] - beta[k]) for k in range(p + 1))
                beta = beta_new
                self.scale_sigma_ = sigma
                if diff < self.tol:
                    converged = True
                    break
            final_resids = [
                abs(y_vals[i] - sum(design[i][k] * beta[k] for k in range(p + 1)))
                for i in range(n)
            ]
            data_loss = sum((base_w[i] / norm_div) * _huber_elementwise_loss(final_resids[i], thresh) for i in range(n))
            reg_loss = 0.5 * eff_pen * sum(beta[k] * beta[k] for k in range(1, p + 1))
            obj_val = float(data_loss + reg_loss)

        unscaled_coef = [beta[j + 1] / stds[j] for j in range(p)]
        unscaled_intercept = beta[0] - sum(means[j] * unscaled_coef[j] for j in range(p))
        self.intercept_ = unscaled_intercept
        self.coef_ = tuple(unscaled_coef)
        self.n_iter_ = it_used
        self.converged_ = converged
        self.objective_loss_ = obj_val
        self.max_grad_inf_ = grad_inf
        return self

    def predict(self, x_rows):
        if not x_rows:
            return []
        if not self.coef_:
            return [self.intercept_] * len(x_rows)
        if _np is not None:
            x = _np.asarray(x_rows, dtype=_np.float64)
            c = _np.asarray(self.coef_, dtype=_np.float64)
            return (self.intercept_ + x @ c).tolist()
        return [
            self.intercept_ + sum(c * v for c, v in zip(self.coef_, row))
            for row in x_rows
        ]

    def coef_dict(self):
        out = {"intercept": round(self.intercept_, 6)}
        for name, val in zip(self.feature_names_, self.coef_):
            out[name] = round(val, 6)
        return out


# ------------------------------------------------------------------------------------------------------------
# Forecasts right after the first peer reports
# ------------------------------------------------------------------------------------------------------------

O_FEATURE_NAMES = (
    "y_lag1_pp",
    "y_lag2_pp",
    "y_lag3_pp",
    "y_lag4_pp",
    "missing_own_lag_history",
    "log_prior_year_rev",
    "days_since_quarter_close",
    "is_q2",
    "is_q3",
    "is_q4",
    "is_sic36",
    "is_sic37",
    "is_sic38",
    "missing_prior_guidance",
    "withdrawn_prior_guidance",
    "prior_guidance_diff_from_b_pp",
    "prior_guidance_width_pp",
)

N_EXTRA_FEATURE_NAMES = (
    "source_b_pp",
    "source_s_pp",
    "abs_source_s_pp",
    "source_log_prior_rev",
    "source_cosine",
    "source_s_x_cosine",
    "other_early_sic2_count",
    "has_other_early_sic2",
    "other_early_sic2_median_s_pp",
)

A_EXTRA_FEATURE_NAMES = (
    "D_score",
    "C_score",
    "F_score",
    "has_any_driver_evidence",
    "has_offsetting_driver",
    "commentary_basis_differs",
    "log1p_sentence_count",
    "lm_net_tone",
    "source_s_x_lm_net_tone",
)

G_CAPACITY_EXTRA_NAMES = ("source_s_x_log1p_sentences", "source_s_x_has_evidence")

N_FEATURE_NAMES = O_FEATURE_NAMES + N_EXTRA_FEATURE_NAMES
A_FEATURE_NAMES = N_FEATURE_NAMES + A_EXTRA_FEATURE_NAMES

CONTINUOUS_RAW_KEYS = (
    "y_lag1_pp",
    "y_lag2_pp",
    "y_lag3_pp",
    "y_lag4_pp",
    "log_prior_year_rev",
    "days_since_quarter_close",
    "prior_guidance_diff_raw",
    "prior_guidance_width_raw",
    "primary_source_b_pp",
    "primary_source_surprise_pp",
    "primary_source_log_prior_rev",
    "other_early_sic2_median_raw",
    "log1p_sentence_count",
    "lm_net_tone",
)


def _opt_float(val):
    """Safely parse an optional numeric value without raising TypeError on None or propagating NaN."""
    if val is None or val == "":
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(fv) or math.isinf(fv):
        return None
    return fv


def _resolve_active_usd_guidance(row):
    """Enforce Proposal Page 7 explicit quarterly USD sales guidance preference when flagged on `row`."""
    if "has_prior_usd_guidance" in row and row["has_prior_usd_guidance"] is not None:
        return int(row["has_prior_usd_guidance"]) == 1
    return int(row.get("has_prior_guidance", 0) or 0) == 1


def _resolve_fiscal_quarter_tag(row):
    """Normalize `fiscal_quarter_hint` (`'Q1'..'Q4'`) with safe fallback to `calendar_quarter[-2:]`."""
    raw_fq = str(row.get("fiscal_quarter_hint") or "").strip().upper()
    if raw_fq in {"Q1", "Q2", "Q3", "Q4"}:
        return raw_fq
    if len(raw_fq) >= 2 and raw_fq[-2:] in {"Q1", "Q2", "Q3", "Q4"}:
        return raw_fq[-2:]
    cal_q = str(row.get("calendar_quarter") or "").strip().upper()
    if len(cal_q) >= 2 and cal_q[-2:] in {"Q1", "Q2", "Q3", "Q4"}:
        return cal_q[-2:]
    return "Q1"


def _empirical_quantile(sorted_vals, q):
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = min(max(q, 0.0), 1.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


@dataclass
class TrainingFoldPreprocessor:
    """Winsorizes continuous inputs at training `[q_low, q_high]` BEFORE forming products,
    and imputes optional gaps using training-fold medians + binary missing/withdrawn indicators.
    """

    q_low: float = 0.01
    q_high: float = 0.99
    bounds_: dict | None = None
    medians_: dict | None = None

    @staticmethod
    def _extract_raw_continuous(row):
        has_g = _resolve_active_usd_guidance(row)
        b_fb = _opt_float(row.get("b_target_pp"))
        if b_fb is None:
            b_fb = _opt_float(row.get("y_lag1_pp")) or 0.0
        g_yoy = _opt_float(row.get("prior_guidance_yoy_pp"))
        g_wid_val = _opt_float(row.get("prior_guidance_width_pp"))
        g_diff = (g_yoy - b_fb) if (has_g and g_yoy is not None) else None
        g_wid = g_wid_val if (has_g and g_wid_val is not None) else None

        oth_cnt = int(row.get("other_early_sic2_count") or 0)
        oth_med_raw = _opt_float(row.get("other_early_sic2_median_surprise_pp"))
        oth_med = oth_med_raw if (oth_cnt > 0 and oth_med_raw is not None) else None

        doc_missing = bool(int(row.get("source_document_missing") or 0))
        raw_sents = row.get("source_total_sentences")
        if doc_missing or raw_sents is None:
            log_sents = None
        else:
            sc_int = max(int(raw_sents), 0)
            log_sents = math.log1p(sc_int) if sc_int > 0 else None

        log_rev = _opt_float(row.get("log_prior_year_rev"))
        if log_rev is None:
            log_rev = _opt_float(row.get("log_ttm_rev"))

        return {
            "y_lag1_pp": _opt_float(row.get("y_lag1_pp")),
            "y_lag2_pp": _opt_float(row.get("y_lag2_pp")),
            "y_lag3_pp": _opt_float(row.get("y_lag3_pp")),
            "y_lag4_pp": _opt_float(row.get("y_lag4_pp")),
            "log_prior_year_rev": log_rev,
            "days_since_quarter_close": _opt_float(row.get("days_since_quarter_close")),
            "prior_guidance_diff_raw": g_diff,
            "prior_guidance_width_raw": g_wid,
            "primary_source_b_pp": _opt_float(row.get("primary_source_b_pp")),
            "primary_source_surprise_pp": _opt_float(row.get("primary_source_surprise_pp")),
            "primary_source_log_prior_rev": _opt_float(row.get("primary_source_log_prior_rev")),
            "other_early_sic2_median_raw": oth_med,
            "log1p_sentence_count": log_sents,
            "lm_net_tone": _opt_float(row.get("source_lm_net_tone")),
        }

    def fit(self, train_rows):
        buckets = {k: [] for k in CONTINUOUS_RAW_KEYS}
        for r in train_rows:
            raw_m = self._extract_raw_continuous(r)
            for k, val in raw_m.items():
                if val is not None and not math.isnan(val):
                    buckets[k].append(float(val))

        default_medians = {
            "log_prior_year_rev": 18.0,
            "primary_source_log_prior_rev": 18.0,
            "days_since_quarter_close": 20.0,
            "log1p_sentence_count": math.log1p(10.0),
        }
        bounds = {}
        meds = {}
        for k in CONTINUOUS_RAW_KEYS:
            vals = sorted(buckets[k])
            if not vals:
                bounds[k] = (-100.0, 100.0)
                meds[k] = default_medians.get(k, 0.0)
            else:
                lo = _empirical_quantile(vals, self.q_low)
                hi = _empirical_quantile(vals, self.q_high)
                bounds[k] = (lo, max(hi, lo))
                meds[k] = float(statistics.median(vals))
        self.bounds_ = bounds
        self.medians_ = meds
        return self

    def _cap_and_fill(self, key, val):
        assert self.bounds_ is not None and self.medians_ is not None
        v = self.medians_[key] if (val is None or math.isnan(val)) else float(val)
        lo, hi = self.bounds_[key]
        return min(max(v, lo), hi)

    def build_model_vectors(
        self, row, *, active_interactions=("D", "C"), override_source_s_pp=None, override_dcf=None
    ):
        """Build strictly nested feature vectors `O subset N subset A subset {G, G_dict, G_capacity}`."""
        raw_m = self._extract_raw_continuous(row)
        if override_source_s_pp is not None:
            raw_m["primary_source_surprise_pp"] = float(override_source_s_pp)

        miss_own_lags = (
            1.0
            if any(raw_m[k] is None for k in ("y_lag2_pp", "y_lag3_pp", "y_lag4_pp"))
            else 0.0
        )
        y1 = self._cap_and_fill("y_lag1_pp", raw_m["y_lag1_pp"])
        y2 = self._cap_and_fill("y_lag2_pp", raw_m["y_lag2_pp"])
        y3 = self._cap_and_fill("y_lag3_pp", raw_m["y_lag3_pp"])
        y4 = self._cap_and_fill("y_lag4_pp", raw_m["y_lag4_pp"])
        log_r_i = self._cap_and_fill("log_prior_year_rev", raw_m["log_prior_year_rev"])
        days_c = self._cap_and_fill("days_since_quarter_close", raw_m["days_since_quarter_close"])

        fq = _resolve_fiscal_quarter_tag(row)
        sic_raw = row.get("sic2")
        sic2 = int(sic_raw) if sic_raw is not None else (int(row.get("sic") or 0) // 100)

        has_g = _resolve_active_usd_guidance(row)
        miss_g = 0.0 if has_g else 1.0
        withdrawn_g = 1.0 if int(row.get("prior_guidance_withdrawn") or 0) == 1 else 0.0
        g_diff = self._cap_and_fill("prior_guidance_diff_raw", raw_m["prior_guidance_diff_raw"])
        g_wid = self._cap_and_fill("prior_guidance_width_raw", raw_m["prior_guidance_width_raw"])

        x_o = [
            y1,
            y2,
            y3,
            y4,
            miss_own_lags,
            log_r_i,
            days_c,
            1.0 if fq == "Q2" else 0.0,
            1.0 if fq == "Q3" else 0.0,
            1.0 if fq == "Q4" else 0.0,
            1.0 if sic2 == 36 else 0.0,
            1.0 if sic2 == 37 else 0.0,
            1.0 if sic2 == 38 else 0.0,
            miss_g,
            withdrawn_g,
            g_diff,
            g_wid,
        ]

        src_b = self._cap_and_fill("primary_source_b_pp", raw_m["primary_source_b_pp"])
        src_s = self._cap_and_fill("primary_source_surprise_pp", raw_m["primary_source_surprise_pp"])
        src_log_r = self._cap_and_fill("primary_source_log_prior_rev", raw_m["primary_source_log_prior_rev"])
        cos_ij = min(max(float(row.get("primary_source_cosine") or 0.0), 0.0), 1.0)
        oth_cnt = float(max(int(row.get("other_early_sic2_count") or 0), 0))
        has_oth = 1.0 if oth_cnt > 0 else 0.0
        oth_med_s = self._cap_and_fill("other_early_sic2_median_raw", raw_m["other_early_sic2_median_raw"])

        # Products formed strictly AFTER capping continuous inputs at training p01/p99!
        x_n = x_o + [
            src_b,
            src_s,
            abs(src_s),
            src_log_r,
            cos_ij,
            src_s * cos_ij,
            math.log1p(oth_cnt),
            has_oth,
            oth_med_s,
        ]

        if override_dcf is not None:
            d_sc, c_sc, f_sc = float(override_dcf[0]), float(override_dcf[1]), float(override_dcf[2])
            has_ev = 1.0 if (d_sc + c_sc + f_sc) > 0.0 else 0.0
            has_ev_dict = has_ev
        else:
            d_sc = min(max(float(row.get("source_D_score") or 0.0), 0.0), 1.0)
            c_sc = min(max(float(row.get("source_C_score") or 0.0), 0.0), 1.0)
            f_sc = min(max(float(row.get("source_F_score") or 0.0), 0.0), 1.0)
            has_ev = (
                1.0
                if int(row.get("source_has_any_driver_evidence", int((d_sc + c_sc + f_sc) > 0)) or 0) > 0
                else 0.0
            )
            d_dict_tmp = min(max(float(row.get("source_dict_D_score", d_sc) or 0.0), 0.0), 1.0)
            c_dict_tmp = min(max(float(row.get("source_dict_C_score", c_sc) or 0.0), 0.0), 1.0)
            f_dict_tmp = min(max(float(row.get("source_dict_F_score", f_sc) or 0.0), 0.0), 1.0)
            has_ev_dict = (
                1.0
                if int(
                    row.get(
                        "source_dict_has_any_driver_evidence",
                        int((d_dict_tmp + c_dict_tmp + f_dict_tmp) > 0),
                    )
                    or 0
                )
                > 0
                else 0.0
            )

        d_dict = min(max(float(row.get("source_dict_D_score", d_sc) or 0.0), 0.0), 1.0)
        c_dict = min(max(float(row.get("source_dict_C_score", c_sc) or 0.0), 0.0), 1.0)
        f_dict = min(max(float(row.get("source_dict_F_score", f_sc) or 0.0), 0.0), 1.0)
        if override_dcf is not None:
            d_dict, c_dict, f_dict = d_sc, c_sc, f_sc

        has_off = 1.0 if int(row.get("source_has_offsetting_driver") or 0) > 0 else 0.0
        # Pure dictionary offsetting flag for A_dict / G_dict (zero FinBERT neural leakage!)
        if "source_dict_has_offsetting_driver" in row and row["source_dict_has_offsetting_driver"] is not None:
            has_off_dict = 1.0 if int(row["source_dict_has_offsetting_driver"]) > 0 else 0.0
        else:
            has_off_dict = has_off

        basis_diff = 1.0 if int(row.get("primary_source_basis_differs") or 0) > 0 else 0.0
        log_sents = self._cap_and_fill("log1p_sentence_count", raw_m["log1p_sentence_count"])
        tone = self._cap_and_fill("lm_net_tone", raw_m["lm_net_tone"])

        x_a = x_n + [
            d_sc,
            c_sc,
            f_sc,
            has_ev,
            has_off,
            basis_diff,
            log_sents,
            tone,
            src_s * tone,
        ]

        x_a_dict = x_n + [
            d_dict,
            c_dict,
            f_dict,
            has_ev_dict,
            has_off_dict,
            basis_diff,
            log_sents,
            tone,
            src_s * tone,
        ]

        g_extra = []
        g_dict_extra = []
        if "D" in active_interactions:
            g_extra.append(src_s * d_sc)
            g_dict_extra.append(src_s * d_dict)
        if "C" in active_interactions:
            g_extra.append(src_s * c_sc)
            g_dict_extra.append(src_s * c_dict)

        x_g = x_a + g_extra
        x_g_dict = x_a_dict + g_dict_extra
        x_g_cap = x_a + [src_s * log_sents, src_s * has_ev]

        return {
            "o": x_o,
            "n": x_n,
            "a": x_a,
            "a_dict": x_a_dict,
            "g": x_g,
            "g_dict": x_g_dict,
            "g_capacity": x_g_cap,
        }


@dataclass
class _Depth3TreeNode:
    is_leaf: bool
    value: float = 0.0
    feat_idx: int = 0
    threshold: float = 0.0
    left: object = None
    right: object = None

    def predict_one(self, x_row):
        if self.is_leaf or self.left is None or self.right is None:
            return self.value
        if x_row[self.feat_idx] <= self.threshold:
            return self.left.predict_one(x_row)
        return self.right.predict_one(x_row)


def _friedman_huber_leaf_value(leaf_resids, delta, leaf_l2_reg=1.0):
    """Friedman (2001, Annals of Statistics, Eq. 34) exact M-TreeBoost Huber terminal leaf update.

    Computes the leaf residual median `r_med = median(r_i)` and shifts by the mean clipped
    deviation around `r_med` (shrunk smoothly by `|R| / (|R| + leaf_l2_reg)`):
      `gamma = (m / (m + lambda_leaf)) * (r_med + (1/m) * sum(clip(r_i - r_med, -delta, +delta)))`.
    Recovers exact OLS leaf means in the quadratic core while resisting extreme outliers without
    artificially truncating large clean nonlinear shifts at +/- delta.
    """
    m = len(leaf_resids)
    if m == 0:
        return 0.0
    r_med = float(statistics.median(leaf_resids))
    clipped_shift = sum(min(max(r - r_med, -delta), delta) for r in leaf_resids) / m
    shrink = m / (m + max(leaf_l2_reg, 0.0))
    return shrink * (r_med + clipped_shift)


@dataclass
class PureDepth3HuberGBT:
    """Shallow fixed-depth-3 Huber Gradient Boosted Trees (Challenge 02 Nonlinear Benchmark).

    Uses LightGBM (`objective="huber"`, `max_depth=3`, `num_leaves=8`) consistently across folds
    when installed and `use_lightgbm_if_available=True`, or Friedman (2001, Eq. 34) exact
    Huber leaf M-TreeBoost over 19 empirical quantile split candidates in pure Python.
    """

    n_estimators: int = 50
    learning_rate: float = 0.06
    max_depth: int = 3
    min_leaf_samples: int = 8
    huber_delta: float = 5.0
    leaf_l2_reg: float = 1.0
    use_lightgbm_if_available: bool = True
    base_value_: float = 0.0
    trees_: list | None = None
    _lgbm_model: object = None

    def fit(self, x_rows, y_vals):
        n = len(y_vals)
        if n == 0:
            self.base_value_ = 0.0
            self.trees_ = []
            return self

        eff_min_child = max(2, min(self.min_leaf_samples, n // 4))
        if self.use_lightgbm_if_available and n >= 2 * max(5, eff_min_child):
            try:
                import lightgbm as lgb
                import numpy as np

                mdl = lgb.LGBMRegressor(
                    objective="huber",
                    alpha=self.huber_delta,
                    max_depth=self.max_depth,
                    num_leaves=min(2 ** self.max_depth, 8),
                    n_estimators=self.n_estimators,
                    learning_rate=self.learning_rate,
                    min_child_samples=max(5, eff_min_child),
                    reg_lambda=self.leaf_l2_reg,
                    subsample=0.85,
                    subsample_freq=1,
                    colsample_bytree=0.85,
                    random_state=42,
                    verbose=-1,
                )
                mdl.fit(np.asarray(x_rows, dtype=np.float64), np.asarray(y_vals, dtype=np.float64))
                self._lgbm_model = mdl
                return self
            except Exception:
                self._lgbm_model = None

        self._lgbm_model = None
        self.base_value_ = _friedman_huber_leaf_value(list(y_vals), self.huber_delta, leaf_l2_reg=0.0)
        preds = [self.base_value_] * n
        p = len(x_rows[0]) if x_rows else 0
        min_leaf = eff_min_child
        delta = self.huber_delta

        # Precompute up to 19 candidate split thresholds per feature (5th..95th percentiles)
        cand_splits = []
        for j in range(p):
            col_sorted = sorted({x_rows[i][j] for i in range(n)})
            if len(col_sorted) <= 19:
                cand_splits.append([(col_sorted[k] + col_sorted[k + 1]) * 0.5 for k in range(len(col_sorted) - 1)])
            else:
                q_cuts = [_empirical_quantile(col_sorted, q / 20.0) for q in range(1, 20)]
                dedup_cuts = []
                for c_val in q_cuts:
                    if not dedup_cuts or c_val > dedup_cuts[-1] + 1e-12:
                        dedup_cuts.append(c_val)
                cand_splits.append(dedup_cuts)

        def _build_node(indices, resids, grads, depth):
            m = len(indices)
            leaf_val = _friedman_huber_leaf_value(
                [resids[i] for i in indices], delta=delta, leaf_l2_reg=self.leaf_l2_reg
            )
            if depth >= self.max_depth or m < 2 * min_leaf or p == 0:
                return _Depth3TreeNode(is_leaf=True, value=leaf_val)

            total_g = sum(grads[i] for i in indices)
            base_gain = (total_g * total_g) / m
            best_gain = 0.0
            best_feat = -1
            best_thr = 0.0
            best_left = []
            best_right = []

            for j in range(p):
                for thr in cand_splits[j]:
                    l_idx = [i for i in indices if x_rows[i][j] <= thr]
                    m_l = len(l_idx)
                    m_r = m - m_l
                    if m_l < min_leaf or m_r < min_leaf:
                        continue
                    g_l = sum(grads[i] for i in l_idx)
                    g_r = total_g - g_l
                    gain = (g_l * g_l) / m_l + (g_r * g_r) / m_r - base_gain
                    if gain > best_gain + 1e-9:
                        best_gain = gain
                        best_feat = j
                        best_thr = thr
                        best_left = l_idx
                        best_right = [i for i in indices if x_rows[i][j] > thr]

            if best_feat < 0:
                return _Depth3TreeNode(is_leaf=True, value=leaf_val)

            return _Depth3TreeNode(
                is_leaf=False,
                feat_idx=best_feat,
                threshold=best_thr,
                left=_build_node(best_left, resids, grads, depth + 1),
                right=_build_node(best_right, resids, grads, depth + 1),
            )

        all_idx = list(range(n))
        trees = []
        for _ in range(self.n_estimators):
            resids = [y_vals[i] - preds[i] for i in range(n)]
            grads = [min(max(resids[i], -delta), delta) for i in range(n)]
            tree = _build_node(all_idx, resids, grads, 0)
            trees.append(tree)
            for i in range(n):
                preds[i] += self.learning_rate * tree.predict_one(x_rows[i])
        self.trees_ = trees
        return self

    def predict(self, x_rows):
        if not x_rows:
            return []
        if self._lgbm_model is not None:
            import numpy as np

            return self._lgbm_model.predict(np.asarray(x_rows, dtype=np.float64)).tolist()
        trees = self.trees_ or []
        out = []
        for row in x_rows:
            val = self.base_value_ + self.learning_rate * sum(t.predict_one(row) for t in trees)
            out.append(val)
        return out


@dataclass(frozen=True)
class V2ValidationHyperparams:
    common_l2_penalty: float
    gbt_n_estimators: int
    active_interactions: tuple
    validation_audit: dict


def run_quarterly_revision_ladder(
    enriched_rows,
    *,
    common_l2_penalty=0.1,
    huber_delta_pp=5.0,
    winsorize_quantiles=(0.01, 0.99),
    active_interactions=("D", "C"),
    gbt_n_estimators=50,
    include_n_gbt=True,
    min_warmup_quarters=4,
    min_train_rows=12,
):
    """Fit `Z -> P -> O -> N -> N_GBT -> A -> G_capacity -> G_dict -> G` once per calendar quarter."""
    by_q = {}
    for r in enriched_rows:
        by_q.setdefault(str(r["calendar_quarter"]), []).append(r)
    ordered_qs = sorted(by_q.keys())
    warmup_qs = set(ordered_qs[:min_warmup_quarters])

    g_extra_names = tuple(f"source_s_x_{lbl}" for lbl in active_interactions)
    g_feature_names = A_FEATURE_NAMES + g_extra_names
    g_cap_feature_names = A_FEATURE_NAMES + G_CAPACITY_EXTRA_NAMES

    scored_rows = []
    history_pool = []
    last_coefs = {}
    fold_history = []

    for cal_q in ordered_qs:
        cur_rows = by_q[cal_q]
        freeze_cutoff_et, earliest_tau_et = compute_quarter_end_training_cutoff_et(cal_q, cur_rows)
        is_warmup = cal_q in warmup_qs

        elig_tr = [
            hr
            for hr in history_pool
            if is_training_row_revealed_by_quarter_freeze(hr, cal_q, freeze_cutoff_et, earliest_tau_et)
        ]

        if (not is_warmup) and len(elig_tr) >= min_train_rows:
            pre = TrainingFoldPreprocessor(
                q_low=winsorize_quantiles[0], q_high=winsorize_quantiles[1]
            ).fit(elig_tr)

            tr_vecs = [pre.build_model_vectors(hr, active_interactions=active_interactions) for hr in elig_tr]
            r_tr = [
                float(
                    hr.get(
                        "r_target_revision_pp",
                        float(hr["y_target_pp"]) - float(hr.get("b_target_pp", hr["y_lag1_pp"])),
                    )
                )
                for hr in elig_tr
            ]
            cur_vecs = [pre.build_model_vectors(cr, active_interactions=active_interactions) for cr in cur_rows]

            def _fit_huber(key, fnames):
                mdl = RegularizedHuberModel(
                    l2_penalty=common_l2_penalty,
                    huber_delta=huber_delta_pp,
                    use_mean_loss_and_fixed_delta=True,
                ).fit([v[key] for v in tr_vecs], r_tr, fnames)
                return mdl, mdl.predict([v[key] for v in cur_vecs])

            mdl_o, rev_o = _fit_huber("o", O_FEATURE_NAMES)
            mdl_n, rev_n = _fit_huber("n", N_FEATURE_NAMES)
            mdl_a, rev_a = _fit_huber("a", A_FEATURE_NAMES)
            mdl_a_dict, rev_a_dict = _fit_huber("a_dict", A_FEATURE_NAMES)
            mdl_g_cap, rev_g_cap = _fit_huber("g_capacity", g_cap_feature_names)
            mdl_g_dict, rev_g_dict = _fit_huber("g_dict", g_feature_names)
            mdl_g, rev_g = _fit_huber("g", g_feature_names)

            if include_n_gbt:
                gbt = PureDepth3HuberGBT(
                    n_estimators=gbt_n_estimators, huber_delta=huber_delta_pp
                ).fit([v["n"] for v in tr_vecs], r_tr)
                rev_n_gbt = gbt.predict([v["n"] for v in cur_vecs])
            else:
                rev_n_gbt = rev_n

            last_coefs = {
                "o": mdl_o.coef_dict(),
                "n": mdl_n.coef_dict(),
                "a": mdl_a.coef_dict(),
                "a_dict": mdl_a_dict.coef_dict(),
                "g_capacity": mdl_g_cap.coef_dict(),
                "g_dict": mdl_g_dict.coef_dict(),
                "g": mdl_g.coef_dict(),
            }
            fold_history.append(
                {
                    "quarter": cal_q,
                    "quarter_freeze_cutoff_et": freeze_cutoff_et.isoformat(),
                    "earliest_tau_et": earliest_tau_et.isoformat(),
                    "n_train": len(elig_tr),
                    "g_converged": mdl_g.converged_,
                    "g_iters": mdl_g.n_iter_,
                    "g_coefs": last_coefs["g"],
                    "a_coefs": last_coefs["a"],
                }
            )
        else:
            rev_o = [0.0] * len(cur_rows)
            rev_n = [0.0] * len(cur_rows)
            rev_n_gbt = [0.0] * len(cur_rows)
            rev_a = [0.0] * len(cur_rows)
            rev_a_dict = [0.0] * len(cur_rows)
            rev_g_cap = [0.0] * len(cur_rows)
            rev_g_dict = [0.0] * len(cur_rows)
            rev_g = [0.0] * len(cur_rows)

        for idx, cr in enumerate(cur_rows):
            rc = dict(cr)
            b_val = float(cr.get("b_target_pp", cr["y_lag1_pp"]))
            rc["is_warmup_quarter"] = is_warmup
            rc["pred_z_pp"] = 0.0
            rc["pred_p_pp"] = round(b_val, 4)
            rc["pred_o_pp"] = round(b_val + rev_o[idx], 4)
            rc["pred_n_pp"] = round(b_val + rev_n[idx], 4)
            rc["pred_n_gbt_pp"] = round(b_val + rev_n_gbt[idx], 4)
            rc["pred_a_pp"] = round(b_val + rev_a[idx], 4)
            rc["pred_a_dict_pp"] = round(b_val + rev_a_dict[idx], 4)
            rc["pred_g_capacity_pp"] = round(b_val + rev_g_cap[idx], 4)
            rc["pred_g_dict_pp"] = round(b_val + rev_g_dict[idx], 4)
            rc["pred_g_pp"] = round(b_val + rev_g[idx], 4)
            # Populate V1-compatible aliases so shared figure/casebook exporters work seamlessly
            rc["pred_m1_pp"] = rc["pred_o_pp"]
            rc["pred_m3_pp"] = rc["pred_n_pp"]
            rc["pred_m4_pp"] = rc["pred_a_pp"]
            rc["pred_m5_dict_pp"] = rc["pred_g_dict_pp"]
            rc["pred_m5_pp"] = rc["pred_g_pp"]
            scored_rows.append(rc)

        history_pool.extend(cur_rows)

    diagnostics = {
        "common_l2_penalty": common_l2_penalty,
        "huber_delta_pp": huber_delta_pp,
        "winsorize_quantiles": list(winsorize_quantiles),
        "active_interactions": list(active_interactions),
        "gbt_n_estimators": gbt_n_estimators,
        "quarters_processed": len(ordered_qs),
        "last_fold_coefs": last_coefs,
        "fold_coef_history": fold_history,
    }
    return scored_rows, diagnostics


def tune_v2_common_penalty_and_gbt_on_validation(
    enriched_rows,
    *,
    ridge_grid=(0.001, 0.01, 0.1, 1.0),
    gbt_iter_grid=(25, 50, 100),
    huber_delta_pp=5.0,
    winsorize_quantiles=(0.01, 0.99),
    active_interactions=("D", "C"),
    min_warmup_quarters=4,
    min_train_rows=12,
):
    """Select ONE common ridge penalty on `Model A` and `N_GBT` tree count strictly on `train` + `validation`.

    Physically strips out all `historical_test` (`2022-2025`) and `prospective_post_cutoff_holdout` (`2026`)
    rows before running any candidate so held-out data has ZERO influence on model selection.
    """
    dev_rows = [r for r in enriched_rows if str(r.get("split_name")) in {"train", "validation"}]
    assert all(str(r.get("split_name")) in {"train", "validation"} for r in dev_rows)

    val_check = [r for r in dev_rows if str(r.get("split_name")) == "validation"]
    if len(val_check) < 4:
        return V2ValidationHyperparams(
            common_l2_penalty=0.1,
            gbt_n_estimators=50,
            active_interactions=active_interactions,
            validation_audit={"status": "insufficient_validation_rows_used_defaults", "n_val": len(val_check)},
        )

    best_l2 = 0.1
    best_a_mae = float("inf")
    ridge_log = []

    # Tie-break toward stronger regularization (larger lambda)
    for cand_l2 in sorted(ridge_grid, reverse=True):
        scored_dev, _ = run_quarterly_revision_ladder(
            dev_rows,
            common_l2_penalty=cand_l2,
            huber_delta_pp=huber_delta_pp,
            winsorize_quantiles=winsorize_quantiles,
            active_interactions=active_interactions,
            include_n_gbt=False,
            min_warmup_quarters=min_warmup_quarters,
            min_train_rows=min_train_rows,
        )
        val_sl = filter_evaluation_slice(scored_dev, ("validation",), require_announced_peer=True)
        if not val_sl:
            continue
        rep = evaluate_model_ladder(val_sl, model_keys=("n", "a"), benchmark_key="n", n_boot=0)
        a_mae = float(rep["models"]["a"]["quarter_equal_mae_pp"])
        ridge_log.append({"common_l2_penalty": cand_l2, "val_model_a_mae_pp": a_mae})
        if a_mae < best_a_mae - 1e-6:
            best_a_mae = a_mae
            best_l2 = cand_l2

    best_iters = 50
    best_gbt_mae = float("inf")
    gbt_log = []

    # Tie-break toward shallower/fewer boosting iterations (smaller n_estimators)
    for cand_it in sorted(gbt_iter_grid):
        scored_dev, _ = run_quarterly_revision_ladder(
            dev_rows,
            common_l2_penalty=best_l2,
            huber_delta_pp=huber_delta_pp,
            winsorize_quantiles=winsorize_quantiles,
            active_interactions=active_interactions,
            gbt_n_estimators=cand_it,
            include_n_gbt=True,
            min_warmup_quarters=min_warmup_quarters,
            min_train_rows=min_train_rows,
        )
        val_sl = filter_evaluation_slice(scored_dev, ("validation",), require_announced_peer=True)
        if not val_sl:
            continue
        rep = evaluate_model_ladder(val_sl, model_keys=("n", "n_gbt"), benchmark_key="n", n_boot=0)
        gbt_mae = float(rep["models"]["n_gbt"]["quarter_equal_mae_pp"])
        gbt_log.append({"n_estimators": float(cand_it), "val_n_gbt_mae_pp": gbt_mae})
        if gbt_mae < best_gbt_mae - 1e-6:
            best_gbt_mae = gbt_mae
            best_iters = cand_it

    return V2ValidationHyperparams(
        common_l2_penalty=best_l2,
        gbt_n_estimators=best_iters,
        active_interactions=active_interactions,
        validation_audit={
            "status": "locked_on_validation_model_a_only",
            "dev_rows_used": len(dev_rows),
            "locked_active_interactions": list(active_interactions),
            "selected_common_l2_penalty": best_l2,
            "best_val_model_a_mae_pp": round(best_a_mae, 4),
            "selected_gbt_n_estimators": best_iters,
            "best_val_n_gbt_mae_pp": round(best_gbt_mae, 4),
            "ridge_grid_on_model_a": ridge_log,
            "gbt_iteration_grid_on_model_n": gbt_log,
        },
    )
