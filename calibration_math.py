"""calibration_math.py

Sprint 33 — AUTO-CALIBRATION math utilities

Dependency-light helpers used by AutoCalibrator.

Includes:
  - Brier score
  - Bayesian smoothing for Bernoulli win-rate
  - Simple drift detection (recent vs long-run)

Design goals:
  - stdlib-only
  - deterministic + easy to unit test
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Tuple


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(x)))


def brier_score(p: float, y: float) -> float:
    """Brier score for a single probabilistic forecast.

    Args:
        p: predicted probability in [0,1]
        y: realized outcome 0 or 1
    """

    pp = clamp(float(p), 0.0, 1.0)
    yy = 1.0 if bool(y) else 0.0
    return float((pp - yy) ** 2)


def bayes_smooth_rate(
    successes: float,
    trials: float,
    *,
    alpha: float = 2.0,
    beta: float = 2.0,
) -> float:
    """Posterior mean of Bernoulli rate with Beta(alpha,beta) prior."""

    s = max(0.0, float(successes))
    n = max(0.0, float(trials))
    a = max(0.0, float(alpha))
    b = max(0.0, float(beta))
    denom = a + b + n
    if denom <= 0:
        return 0.5
    return float((a + s) / denom)


@dataclass(frozen=True)
class DriftResult:
    drifted: bool
    recent_rate: Optional[float]
    long_rate: Optional[float]
    delta: Optional[float]
    n_recent: int
    n_total: int


def detect_drift(
    *,
    recent_outcomes: Iterable[int],
    total_successes: float,
    total_trials: float,
    min_recent: int = 20,
    threshold: float = 0.12,
    alpha: float = 2.0,
    beta: float = 2.0,
) -> DriftResult:
    """Detect drift as a gap between recent and long-run calibrated win rates.

    This is intentionally simple: if the Bayesian-smoothed recent win-rate differs
    from the smoothed long-run win-rate by more than `threshold`, we flag drift.
    """

    recent = [1 if bool(x) else 0 for x in list(recent_outcomes)]
    n_r = len(recent)
    n_t = int(max(0.0, float(total_trials)))

    if n_r < int(min_recent) or n_t <= 0:
        return DriftResult(False, None, None, None, n_r, n_t)

    s_r = float(sum(recent))
    r_rate = bayes_smooth_rate(s_r, float(n_r), alpha=alpha, beta=beta)
    l_rate = bayes_smooth_rate(float(total_successes), float(total_trials), alpha=alpha, beta=beta)
    delta = float(r_rate - l_rate)

    drifted = abs(delta) >= float(threshold)
    return DriftResult(bool(drifted), float(r_rate), float(l_rate), float(delta), n_r, n_t)
