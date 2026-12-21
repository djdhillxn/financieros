"""Null-Space Nuisance Subspace Projection for Representation Transfer (`M6`).

Inspired by AlphaSteer's null-space utility preservation constraint and the Frisch-Waugh-Lovell
theorem: on each expanding training window, estimates the linear subspace in ChronoBERT
embedding space spanned by static sector identity, boilerplate mean direction, Loughran-McDonald
sentiment/uncertainty, document tone, and numerical surprise sign, then projects peer embeddings
onto the orthogonal complement `h_perp = (I - Q Q^T) h` before learning residual spillover directions.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


def _orthonormalize_rows(rows: list[list[float]], eps: float = 1e-9) -> list[list[float]]:
    """Modified Gram-Schmidt orthonormalization of basis row vectors in R^d."""
    basis: list[list[float]] = []
    for v in rows:
        w = v[:]
        for q in basis:
            dot = sum(w_k * q_k for w_k, q_k in zip(w, q))
            for k in range(len(w)):
                w[k] -= dot * q[k]
        norm = math.sqrt(sum(x * x for x in w))
        if norm > eps:
            inv = 1.0 / norm
            basis.append([x * inv for x in w])
    return basis


@dataclass
class NullSpaceProjector:
    ridge_lambda: float = 5.0
    n_pls_directions: int = 4
    nuisance_basis_: tuple[tuple[float, ...], ...] = ()
    pls_directions_: tuple[tuple[float, ...], ...] = ()

    def fit(
        self,
        embeddings: list[list[float]],
        nuisance_features: list[list[float]],
        spillover_targets: list[float] | None = None,
    ) -> NullSpaceProjector:
        """Fit orthonormal nuisance basis Q_nuis (and top residual PLS directions) on training fold."""
        n = len(embeddings)
        if n == 0:
            self.nuisance_basis_ = ()
            self.pls_directions_ = ()
            return self
        d = len(embeddings[0])

        # 1. Include corporate boilerplate mean vector as first nuisance direction
        mean_emb = [sum(embeddings[i][k] for i in range(n)) / n for k in range(d)]
        spanning_vecs: list[list[float]] = [mean_emb]

        # 2. For each nuisance column z_m, compute centered covariance direction Z_m^T H / (Z_m^T Z_m + lambda)
        if nuisance_features and nuisance_features[0]:
            m_cols = len(nuisance_features[0])
            z_means = [sum(nuisance_features[i][c] for i in range(n)) / n for c in range(m_cols)]
            for c in range(m_cols):
                zc = [nuisance_features[i][c] - z_means[c] for i in range(n)]
                denom = sum(v * v for v in zc) + self.ridge_lambda
                if denom <= self.ridge_lambda + 1e-10:
                    continue
                dir_c = [sum(zc[i] * embeddings[i][k] for i in range(n)) / denom for k in range(d)]
                spanning_vecs.append(dir_c)

        basis = _orthonormalize_rows(spanning_vecs)
        self.nuisance_basis_ = tuple(tuple(row) for row in basis)

        # 3. Optionally learn top-K orthogonal PLS directions in the null-space predicting spillover_targets
        if spillover_targets is not None and len(spillover_targets) == n and self.n_pls_directions > 0:
            proj_embs = [self.project_one(e) for e in embeddings]
            y_mean = sum(spillover_targets) / n
            y_res = [y - y_mean for y in spillover_targets]
            pls_basis: list[list[float]] = []

            cur_h = [row[:] for row in proj_embs]
            for _ in range(self.n_pls_directions):
                # Direction of maximum covariance with residual spillover target
                cov_vec = [sum(y_res[i] * cur_h[i][k] for i in range(n)) for k in range(d)]
                # Re-project to ensure machine-precision orthogonality to both nuisance_basis_ and prior PLS dirs
                for q in list(self.nuisance_basis_) + pls_basis:
                    dot = sum(a * b for a, b in zip(cov_vec, q))
                    for k in range(d):
                        cov_vec[k] -= dot * q[k]
                norm = math.sqrt(sum(x * x for x in cov_vec))
                if norm < 1e-9:
                    break
                u_dir = [x / norm for x in cov_vec]
                pls_basis.append(u_dir)

                # Deflate cur_h and y_res along u_dir
                scores = [sum(cur_h[i][k] * u_dir[k] for k in range(d)) for i in range(n)]
                s_denom = sum(s * s for s in scores) + 1e-9
                y_coef = sum(scores[i] * y_res[i] for i in range(n)) / s_denom
                for i in range(n):
                    si = scores[i]
                    y_res[i] -= y_coef * si
                    for k in range(d):
                        cur_h[i][k] -= si * u_dir[k]

            self.pls_directions_ = tuple(tuple(u) for u in pls_basis)
        else:
            self.pls_directions_ = ()

        return self

    def project_one(self, emb: list[float]) -> list[float]:
        """Project single embedding onto the null space of nuisance_basis_."""
        out = emb[:]
        for q in self.nuisance_basis_:
            dot = sum(a * b for a, b in zip(out, q))
            for k in range(len(out)):
                out[k] -= dot * q[k]
        return out

    def max_nuisance_inner_product(self, projected_emb: list[float]) -> float:
        """Diagnostic check: returns max_q |<q, h_perp>| (should be < 1e-10)."""
        if not self.nuisance_basis_:
            return 0.0
        return max(abs(sum(a * b for a, b in zip(projected_emb, q))) for q in self.nuisance_basis_)

    def extract_nullspace_pls_scores(self, emb: list[float] | None) -> list[float]:
        """Project emb onto null space and extract low-dimensional orthogonal PLS coordinates."""
        k_dim = self.n_pls_directions
        if not emb or not self.pls_directions_:
            return [0.0] * k_dim
        h_perp = self.project_one(emb)
        coords = [sum(a * b for a, b in zip(h_perp, u)) for u in self.pls_directions_]
        if len(coords) < k_dim:
            coords.extend([0.0] * (k_dim - len(coords)))
        return coords[:k_dim]
