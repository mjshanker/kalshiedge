"""Bayesian / EKF-style coefficient updater for θ.

Spec (Part 3)
- Add process noise Q
- Compute Jacobian via finite differences
- EKF-style update:
    Prec_new = Prec + weight * I
    mu_new   = mu + Sigma_new @ (weight * g)
- Enforce bounds via clipping

We treat each observation as a Bernoulli outcome with probability p(θ) returned
by `model_prob_fn(theta)`.

Let log-likelihood ℓ(θ) = y log p + (1-y) log(1-p).
We compute gradient g = ∂ℓ/∂θ by finite differences.

Notes
- Matrices are small (a few coefficients), so we implement dense linear algebra
  in pure python to avoid external deps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, List, Sequence, Tuple


ModelProbFn = Callable[[List[float]], float]


# ---- small linear algebra (dense) ----

def mat_identity(n: int) -> List[List[float]]:
    m = [[0.0] * n for _ in range(n)]
    for i in range(n):
        m[i][i] = 1.0
    return m


def mat_copy(A: Sequence[Sequence[float]]) -> List[List[float]]:
    return [[float(v) for v in row] for row in A]


def mat_add(A: Sequence[Sequence[float]], B: Sequence[Sequence[float]]) -> List[List[float]]:
    n = len(A)
    return [[float(A[i][j]) + float(B[i][j]) for j in range(n)] for i in range(n)]


def mat_vec(A: Sequence[Sequence[float]], x: Sequence[float]) -> List[float]:
    n = len(A)
    out = [0.0] * n
    for i in range(n):
        s = 0.0
        for j in range(n):
            s += float(A[i][j]) * float(x[j])
        out[i] = s
    return out


def vec_add(a: Sequence[float], b: Sequence[float]) -> List[float]:
    return [float(a[i]) + float(b[i]) for i in range(len(a))]


def vec_scale(a: Sequence[float], s: float) -> List[float]:
    return [float(v) * float(s) for v in a]


def mat_inv(A: Sequence[Sequence[float]], eps: float = 1e-12) -> List[List[float]]:
    """Gauss-Jordan inversion for small dense matrices."""
    n = len(A)
    M = [list(map(float, row)) for row in A]
    I = mat_identity(n)

    # Augment [M | I]
    aug = [M[i] + I[i] for i in range(n)]

    for col in range(n):
        # Find pivot
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot_row][col]) < eps:
            raise ValueError("matrix is singular")
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]

        pivot = aug[col][col]
        inv_pivot = 1.0 / pivot
        for j in range(2 * n):
            aug[col][j] *= inv_pivot

        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor == 0.0:
                continue
            for j in range(2 * n):
                aug[r][j] -= factor * aug[col][j]

    inv = [row[n:] for row in aug]
    return inv


def clamp_delta(delta: Sequence[float], bounds: Sequence[float]) -> List[float]:
    if len(delta) != len(bounds):
        raise ValueError("delta/bounds mismatch")
    out: List[float] = []
    for d, b in zip(delta, bounds):
        b = abs(float(b))
        d = float(d)
        if d > b:
            out.append(b)
        elif d < -b:
            out.append(-b)
        else:
            out.append(d)
    return out


def _safe_prob(p: float, eps: float = 1e-9) -> float:
    return max(eps, min(1.0 - eps, float(p)))


def loglik_bernoulli(p: float, outcome: int) -> float:
    p = _safe_prob(p)
    y = 1 if int(outcome) == 1 else 0
    return (y * math.log(p)) + ((1 - y) * math.log(1 - p))


def finite_diff_grad(
    mu: Sequence[float],
    model_prob_fn: ModelProbFn,
    outcome: int,
    step: float = 1e-4,
) -> List[float]:
    """Central finite-difference gradient of log-likelihood at mu."""
    mu0 = [float(x) for x in mu]
    base = loglik_bernoulli(model_prob_fn(mu0), outcome)

    g: List[float] = [0.0] * len(mu0)
    for i in range(len(mu0)):
        x1 = list(mu0)
        x2 = list(mu0)
        x1[i] += step
        x2[i] -= step
        f1 = loglik_bernoulli(model_prob_fn(x1), outcome)
        f2 = loglik_bernoulli(model_prob_fn(x2), outcome)
        g[i] = (f1 - f2) / (2.0 * step)

    # If numerical issues, fall back to zero gradient rather than explode
    if any((not math.isfinite(v)) for v in g):
        return [0.0] * len(mu0)
    return g


@dataclass
class UpdateResult:
    mu_new: List[float]
    Sigma_new: List[List[float]]
    grad: List[float]


class CoeffUpdater:
    def __init__(
        self,
        process_noise_var: float = 1e-4,
        fd_step: float = 1e-4,
    ):
        self.process_noise_var = float(process_noise_var)
        self.fd_step = float(fd_step)

    def update(
        self,
        mu: Sequence[float],
        Sigma: Sequence[Sequence[float]],
        model_prob_fn: ModelProbFn,
        outcome: int,
        weight: float = 1.0,
        bounds: Sequence[float] | None = None,
    ) -> UpdateResult:
        """Single-observation EKF-style update.

        1) Sigma <- Sigma + Q
        2) g <- finite diff gradient at mu
        3) Prec_new = Prec + weight * I
        4) mu_new = mu + Sigma_new @ (weight * g)
        5) clip Δmu to bounds
        """

        mu0 = [float(x) for x in mu]
        n = len(mu0)
        if n == 0:
            raise ValueError("empty mu")

        S0 = mat_copy(Sigma)
        if len(S0) != n or any(len(r) != n for r in S0):
            raise ValueError("Sigma shape mismatch")

        # Add process noise
        Q = [[0.0] * n for _ in range(n)]
        for i in range(n):
            Q[i][i] = self.process_noise_var
        S_pred = mat_add(S0, Q)

        g = finite_diff_grad(mu0, model_prob_fn=model_prob_fn, outcome=outcome, step=self.fd_step)

        Prec = mat_inv(S_pred)
        I = mat_identity(n)
        Prec_new = mat_add(Prec, [[float(weight) * I[i][j] for j in range(n)] for i in range(n)])
        S_new = mat_inv(Prec_new)

        step_vec = mat_vec(S_new, vec_scale(g, float(weight)))
        mu_new = vec_add(mu0, step_vec)

        if bounds is not None:
            delta = [mu_new[i] - mu0[i] for i in range(n)]
            delta = clamp_delta(delta, bounds)
            mu_new = [mu0[i] + delta[i] for i in range(n)]

        return UpdateResult(mu_new=mu_new, Sigma_new=S_new, grad=g)
