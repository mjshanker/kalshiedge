"""Score-test drift detector (Part 4).

We accumulate gradients and Fisher information and perform a score test:

  T = Gᵀ I⁻¹ G   ~ χ²(df=n)

where
- G is the sum of per-observation gradients of log-likelihood at current θ
- I is the sum of per-observation Fisher info (approx via outer product of g)

We also compute per-coefficient z-scores:
  z_i = G_i / sqrt(I_ii)

and a suggested θ change:
  delta = I⁻¹ G

No external deps (no scipy). We approximate chi-square 0.99 quantile via the
Wilson–Hilferty transform + an Acklam normal-ppf approximation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from coeff_updater import ModelProbFn, finite_diff_grad, mat_inv, mat_vec, vec_add


def _norm_ppf(p: float) -> float:
    """Acklam's inverse normal CDF approximation."""
    if p <= 0.0 or p >= 1.0:
        raise ValueError("p must be in (0,1)")

    # Coefficients in rational approximations
    a = [
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    ]
    b = [
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    ]
    c = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    ]
    d = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    ]

    plow = 0.02425
    phigh = 1 - plow

    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
        )
    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
        )

    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
        (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    )


def chi2_ppf_approx(p: float, df: int) -> float:
    """Approximate χ² quantile using Wilson–Hilferty transform."""
    if df <= 0:
        raise ValueError("df must be >0")
    z = _norm_ppf(p)
    k = float(df)
    # Wilson–Hilferty
    return k * (1 - 2 / (9 * k) + z * math.sqrt(2 / (9 * k))) ** 3


def outer(g: Sequence[float]) -> List[List[float]]:
    n = len(g)
    return [[float(g[i]) * float(g[j]) for j in range(n)] for i in range(n)]


@dataclass
class DriftResult:
    drift_detected: bool
    T: float
    threshold: float
    z_scores: List[float]
    suggestion: List[float]  # delta = I^{-1} G


class DriftDetector:
    def __init__(self, p_value: float = 0.99, min_obs: int = 50, fd_step: float = 1e-4, reg: float = 1e-6):
        self.p_value = float(p_value)
        self.min_obs = int(min_obs)
        self.fd_step = float(fd_step)
        self.reg = float(reg)

        self.reset()

    def reset(self) -> None:
        self.n = 0
        self.G: Optional[List[float]] = None
        self.I: Optional[List[List[float]]] = None

    def update(self, theta: Sequence[float], model_prob_fn: ModelProbFn, outcome: int, weight: float = 1.0) -> None:
        g = finite_diff_grad(list(theta), model_prob_fn=model_prob_fn, outcome=outcome, step=self.fd_step)
        g = [float(weight) * v for v in g]

        if self.G is None:
            self.G = [0.0] * len(g)
            self.I = [[0.0] * len(g) for _ in range(len(g))]

        for i in range(len(g)):
            self.G[i] += g[i]

        og = outer(g)
        assert self.I is not None
        for i in range(len(g)):
            for j in range(len(g)):
                self.I[i][j] += og[i][j]

        self.n += 1

    def score_test(self) -> DriftResult:
        if self.G is None or self.I is None:
            return DriftResult(False, 0.0, 0.0, [], [])

        n = len(self.G)
        # Regularize I
        Ireg = [[float(self.I[i][j]) for j in range(n)] for i in range(n)]
        for i in range(n):
            Ireg[i][i] += self.reg

        Iinv = mat_inv(Ireg)
        v = mat_vec(Iinv, self.G)
        T = sum(self.G[i] * v[i] for i in range(n))

        threshold = chi2_ppf_approx(self.p_value, df=n)

        z_scores = []
        for i in range(n):
            denom = math.sqrt(max(1e-12, Ireg[i][i]))
            z_scores.append(self.G[i] / denom)

        drift = (self.n >= self.min_obs) and (T > threshold)
        return DriftResult(drift, float(T), float(threshold), z_scores, v)
