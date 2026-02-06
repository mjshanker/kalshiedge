"""Economic release model utilities.

Goal: compare (nowcast vs consensus vs Kalshi prices) to detect pre-release edge.

We use a simple Normal error model to translate point estimates -> probabilities.

No SciPy dependency: we implement CDF via erf.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Optional


# Default standard deviations (in units of the target variable)
# CONSERVATIVE: Start wide, tighten with confidence engine later
DEFAULT_SIGMA = {
    # Part 4 - CPI (note: Kalshi KXCPI markets are MoM, not YoY)
    "CPI_MOM": 0.10,  # Wide: ±0.1% uncertainty on MoM nowcast
    "CPI_YOY": 0.15,  # Year-over-year (wider)
    "CORE_CPI_YOY": 0.15,
    "PCE_YOY": 0.15,
    "CORE_PCE_YOY": 0.15,
    # Part 4 (GDP - high uncertainty)
    "GDP_QOQ_SAAR": 0.50,  # ±0.5% on GDP nowcast
    # Part 5 (NFP in thousands of jobs)
    "NFP": 100_000.0,  # Wide: ±100k jobs uncertainty
}


@dataclass(frozen=True)
class EconSignal:
    ticker: str
    title: str
    release: str
    action: str  # BUY_YES/BUY_NO/NO_TRADE
    model_prob: float
    market_yes_ask: float
    market_yes_bid: float
    edge: float
    edge_pct: float
    threshold: Optional[float] = None
    std_dev: Optional[float] = None
    notes: str = ""


def normal_cdf(x: float, mu: float, sigma: float) -> float:
    if sigma <= 0:
        raise ValueError("sigma must be > 0")
    z = (x - mu) / (sigma * math.sqrt(2))
    return 0.5 * (1.0 + math.erf(z))


def normal_prob_above(estimate: float, threshold: float, std_dev: float) -> float:
    """P(X > threshold) for X ~ Normal(estimate, std_dev)."""
    return max(0.0, min(1.0, 1.0 - normal_cdf(threshold, estimate, std_dev)))


def normal_prob_below(estimate: float, threshold: float, std_dev: float) -> float:
    return max(0.0, min(1.0, normal_cdf(threshold, estimate, std_dev)))


def prob_between(estimate: float, low: float, high: float, std_dev: float) -> float:
    return max(0.0, min(1.0, normal_cdf(high, estimate, std_dev) - normal_cdf(low, estimate, std_dev)))


_THRESHOLD_RE = re.compile(
    r"(?P<dir>above|over|below|under|more than|less than)\s+(?P<num>-?\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_RANGE_RE = re.compile(r"(?P<low>-?\d+(?:\.\d+)?)\s*(?:-|to|–)\s*(?P<high>-?\d+(?:\.\d+)?)")


def parse_threshold_from_title(title: str) -> Optional[tuple[str, float]]:
    """Parse direction + threshold from a title, e.g. "CPI above 3.0%"."""
    m = _THRESHOLD_RE.search(title or "")
    if not m:
        return None
    return m.group("dir").lower(), float(m.group("num"))


def parse_range_from_title(title: str) -> Optional[tuple[float, float]]:
    """Parse numeric range from title, e.g. "2.5 to 3.0" or "2.5-3.0"."""
    m = _RANGE_RE.search(title or "")
    if not m:
        return None
    low = float(m.group("low"))
    high = float(m.group("high"))
    return (low, high) if low <= high else (high, low)


def model_prob_from_market_title(estimate: float, std_dev: float, title: str) -> Optional[float]:
    """Infer a model probability for YES from a market title."""
    t = title or ""

    thr = parse_threshold_from_title(t)
    if thr:
        direction, num = thr
        if direction in ("above", "over", "more than"):
            return normal_prob_above(estimate, num, std_dev)
        if direction in ("below", "under", "less than"):
            return normal_prob_below(estimate, num, std_dev)

    rng = parse_range_from_title(t)
    if rng:
        low, high = rng
        return prob_between(estimate, low, high, std_dev)

    return None


def choose_sigma(release_code: str, overrides: Optional[dict[str, float]] = None) -> float:
    if overrides and release_code in overrides:
        return overrides[release_code]
    return DEFAULT_SIGMA.get(release_code, 0.25)


def compare_model_to_kalshi_binary(
    *,
    ticker: str,
    title: str,
    release: str,
    estimate: float,
    std_dev: float,
    yes_ask: float,
    yes_bid: float,
    fee: float = 0.015,
    min_abs_edge: float = 0.05,
) -> EconSignal:
    """Compute an edge signal against a (YES/NO) Kalshi market.

    Edge definition (same as spec):
        edge = model_prob - yes_ask - fee
    We also compute NO edge similarly.

    We only emit BUY signals if abs(best_edge) > min_abs_edge.
    """

    mp = model_prob_from_market_title(estimate=estimate, std_dev=std_dev, title=title)
    thr = parse_threshold_from_title(title)
    threshold = thr[1] if thr else None

    if mp is None:
        return EconSignal(
            ticker=ticker,
            title=title,
            release=release,
            action="NO_TRADE",
            model_prob=0.0,
            market_yes_ask=yes_ask,
            market_yes_bid=yes_bid,
            edge=0.0,
            edge_pct=0.0,
            threshold=threshold,
            std_dev=std_dev,
            notes="Could not parse threshold/range from title",
        )

    yes_edge = mp - yes_ask - fee
    no_edge = (1.0 - mp) - (1.0 - yes_bid) - fee

    # choose best action
    if yes_edge >= no_edge:
        best_edge = yes_edge
        action = "BUY_YES" if abs(best_edge) > min_abs_edge else "NO_TRADE"
        notes = "Model>market on YES" if action != "NO_TRADE" else "Edge below threshold"
    else:
        best_edge = no_edge
        action = "BUY_NO" if abs(best_edge) > min_abs_edge else "NO_TRADE"
        notes = "Model>market on NO" if action != "NO_TRADE" else "Edge below threshold"

    return EconSignal(
        ticker=ticker,
        title=title,
        release=release,
        action=action,
        model_prob=mp,
        market_yes_ask=yes_ask,
        market_yes_bid=yes_bid,
        edge=best_edge,
        edge_pct=best_edge * 100,
        threshold=threshold,
        std_dev=std_dev,
        notes=notes,
    )
