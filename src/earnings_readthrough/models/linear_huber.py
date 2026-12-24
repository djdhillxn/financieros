"""L2-Regularized Huber Regressor via Iteratively Reweighted Least Squares (IRLS).

Runs identically in zero-dependency pure Python (for local MacBook unit tests) and
automatically accelerates with `numpy` on Google Colab for large panels and 1,000x
permutation tests. Standardizes predictors internally using training-fold statistics
only, never penalizing the intercept.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

try:
    import numpy as _np  # type: ignore[import-not-found]
except ImportError:
    _np = None


def _solve_dense_linear_system(a_mat: list[list[float]], b_vec: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting (pure-Python fallback for small p <= 50)."""
    n = len(b_vec)
    aug = [row[:] + [b_vec[i]] for i, row in enumerate(a_mat)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        diag = aug[col][col]
        if abs(diag) < 1e-12:
            diag = 1e-12
        for r in range(col + 1, n):
            factor = aug[r][col] / diag
            if factor == 0.0:
                continue
            for c in range(col, n + 1):
                aug[r][c] -= factor * aug[col][c]

    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = aug[i][n] - sum(aug[i][j] * x[j] for j in range(i + 1, n))
        diag = aug[i][i] if abs(aug[i][i]) >= 1e-12 else 1e-12
        x[i] = s / diag
    return x


@dataclass
class RegularizedHuberModel:
    l2_penalty: float = 1.0
    huber_delta: float = 1.5
    max_iter: int = 25
    tol: float = 1e-5
    use_mean_loss_and_fixed_delta: bool = False
    intercept_: float = 0.0
    coef_: tuple[float, ...] = ()
    feature_names_: tuple[str, ...] = ()
    scale_sigma_: float = 1.0

    def fit(
        self,
        x_rows: list[list[float]],
        y_vals: list[float],
        feature_names: tuple[str, ...] | None = None,
        sample_weights: list[float] | None = None,
    ) -> RegularizedHuberModel:
        n = len(y_vals)
        if n == 0:
            raise ValueError("Cannot fit RegularizedHuberModel on empty dataset.")
        p = len(x_rows[0]) if x_rows else 0
        self.feature_names_ = feature_names or tuple(f"x{j}" for j in range(p))
        if p == 0:
            self.intercept_ = sum(y_vals) / n
            self.coef_ = ()
            return self

        if _np is not None:
            return self._fit_numpy(x_rows, y_vals, sample_weights)
        return self._fit_pure_python(x_rows, y_vals, sample_weights)

    def _fit_numpy(
        self,
        x_rows: list[list[float]],
        y_vals: list[float],
        sample_weights: list[float] | None,
    ) -> RegularizedHuberModel:
        assert _np is not None
        x = _np.asarray(x_rows, dtype=_np.float64)
        y = _np.asarray(y_vals, dtype=_np.float64)
        n, p = x.shape
        base_w = _np.asarray(sample_weights, dtype=_np.float64) if sample_weights else _np.ones(n)

        means = x.mean(axis=0)
        stds = x.std(axis=0)
        stds = _np.where(stds < 1e-8, 1.0, stds)
        xs = (x - means) / stds
        design = _np.column_stack([_np.ones(n), xs])

        pen = _np.diag([0.0] + [self.l2_penalty] * p)
        beta = _np.zeros(p + 1, dtype=_np.float64)
        beta[0] = float(_np.median(y))

        for _ in range(self.max_iter):
            resid = y - design @ beta
            if self.use_mean_loss_and_fixed_delta:
                sigma = 1.0
                thresh = self.huber_delta
            else:
                mad = float(_np.median(_np.abs(resid))) * 1.4826
                sigma = max(mad, 0.5)
                thresh = self.huber_delta * sigma
            abs_r = _np.abs(resid)
            huber_w = _np.where(abs_r <= thresh, 1.0, thresh / _np.maximum(abs_r, 1e-9))
            w = base_w * huber_w

            xtw = design.T * w
            if self.use_mean_loss_and_fixed_delta:
                lhs = (xtw @ design) / n + pen
                rhs = (xtw @ y) / n
            else:
                lhs = xtw @ design + pen * max(n / 100.0, 1.0)
                rhs = xtw @ y
            beta_new = _np.linalg.solve(lhs + 1e-10 * _np.eye(p + 1), rhs)
            if float(_np.max(_np.abs(beta_new - beta))) < self.tol:
                beta = beta_new
                self.scale_sigma_ = sigma
                break
            beta = beta_new
            self.scale_sigma_ = sigma

        unscaled_coef = beta[1:] / stds
        unscaled_intercept = float(beta[0] - _np.dot(means, unscaled_coef))
        self.intercept_ = unscaled_intercept
        self.coef_ = tuple(float(c) for c in unscaled_coef)
        return self

    def _fit_pure_python(
        self,
        x_rows: list[list[float]],
        y_vals: list[float],
        sample_weights: list[float] | None,
    ) -> RegularizedHuberModel:
        n = len(y_vals)
        p = len(x_rows[0])
        base_w = sample_weights[:] if sample_weights else [1.0] * n

        means = [sum(x_rows[i][j] for i in range(n)) / n for j in range(p)]
        stds: list[float] = []
        for j in range(p):
            var = sum((x_rows[i][j] - means[j]) ** 2 for i in range(n)) / n
            sd = math.sqrt(var)
            stds.append(sd if sd >= 1e-8 else 1.0)

        design = [
            [1.0] + [(x_rows[i][j] - means[j]) / stds[j] for j in range(p)]
            for i in range(n)
        ]
        sorted_y = sorted(y_vals)
        beta = [sorted_y[n // 2]] + [0.0] * p
        eff_pen = self.l2_penalty if self.use_mean_loss_and_fixed_delta else (self.l2_penalty * max(n / 100.0, 1.0))
        norm_div = float(n) if self.use_mean_loss_and_fixed_delta else 1.0

        for _ in range(self.max_iter):
            resids = [
                y_vals[i] - sum(design[i][k] * beta[k] for k in range(p + 1))
                for i in range(n)
            ]
            if self.use_mean_loss_and_fixed_delta:
                sigma = 1.0
                thresh = self.huber_delta
            else:
                abs_sorted = sorted(abs(r) for r in resids)
                sigma = max(abs_sorted[n // 2] * 1.4826, 0.5)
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
                    for b in range(a, p + 1):
                        lhs[a][b] += w_da * di[b]
            for a in range(p + 1):
                for b in range(a):
                    lhs[a][b] = lhs[b][a]
                if a > 0:
                    lhs[a][a] += eff_pen
                lhs[a][a] += 1e-10

            beta_new = _solve_dense_linear_system(lhs, rhs)
            diff = max(abs(beta_new[k] - beta[k]) for k in range(p + 1))
            beta = beta_new
            self.scale_sigma_ = sigma
            if diff < self.tol:
                break

        unscaled_coef = [beta[j + 1] / stds[j] for j in range(p)]
        unscaled_intercept = beta[0] - sum(means[j] * unscaled_coef[j] for j in range(p))
        self.intercept_ = unscaled_intercept
        self.coef_ = tuple(unscaled_coef)
        return self

    def predict(self, x_rows: list[list[float]]) -> list[float]:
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

    def coef_dict(self) -> dict[str, float]:
        out = {"intercept": round(self.intercept_, 6)}
        for name, val in zip(self.feature_names_, self.coef_):
            out[name] = round(val, 6)
        return out
