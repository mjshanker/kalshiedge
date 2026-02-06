"""Confidence engine.

Transforms model probability + market microstructure + historical bucket stats
into a 0-100 confidence score for taking a trade.

This is intentionally lightweight and designed to be calibrated over time.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

from fee_model import net_entry_price
from stats_store import StatsStore


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _sigmoid(x: float) -> float:
    # numerically stable-ish sigmoid for moderate x
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def default_priors() -> Dict[str, float]:
    return {
        "n0_bias": 200.0,
        "n0_var": 200.0,
        "sigma0": 0.08,
        "sigma_min": 0.03,
        "sigma_max": 0.15,
        "spread_ref": 0.02,
        "vol_ref": 2000.0,
        "tau_ref": 20.0,  # minutes
        "spread_max": 0.07,
        "vol_good": 10000.0,
        "beta_count": 0.06,
        # polymarket agreement scale
        "poly_scale": 0.08,
    }


def calculate_confidence(
    p_model: float,
    price_ask: float,
    price_bid: Optional[float],
    contracts: int,
    bucket: str,
    stats_store: StatsStore,
    count: float = 0.0,
    poly_prob: Optional[float] = None,
    volume: float = 1000,
    seconds_to_close: float = 3600,
    priors: Optional[Dict[str, float]] = None,
    maker: bool = False,
    slippage: float = 0.0,
    regime_score: float = 0.0,
    calibration_multiplier: float = 1.0,
) -> Dict[str, Any]:
    """Compute a confidence score and diagnostics.

    Returns a dict with key diagnostics for logging and debugging.

    Notes:
      - This score is for *buying YES* at price_ask.
      - If you want NO-side confidence, convert to p_no and price_no.
    """
    P = default_priors()
    if priors:
        P.update({k: float(v) for k, v in priors.items()})

    p_model = float(p_model)
    ask = float(price_ask)
    bid = float(price_bid) if price_bid is not None else None

    # 1) Bias adjustment with shrinkage
    bs = stats_store.get(bucket)
    n = float(bs.n)
    bias_shrunk = (n * float(bs.bias_ewma)) / (n + P["n0_bias"]) if n > 0 else 0.0
    p_adj = _clamp(p_model - bias_shrunk, 0.001, 0.999)

    # 2) Scenario uncertainty with shrinkage to prior
    # var_ewma is an EWMA of squared error (MSE proxy). Use shrinkage to prior sigma0^2.
    var_prior = P["sigma0"] ** 2
    var_bucket = (P["n0_var"] * var_prior + n * float(bs.var_ewma)) / (P["n0_var"] + n)
    sigma_bucket = math.sqrt(max(1e-9, var_bucket))
    sigma_bucket = _clamp(sigma_bucket, P["sigma_min"], P["sigma_max"])

    # 3) Polymarket disagreement penalty (both as a probability penalty and sigma add-on)
    sigma_poly = 0.0
    p_val = 1.0
    poly_diff = None
    if poly_prob is not None:
        poly_prob = float(poly_prob)
        poly_diff = abs(poly_prob - p_adj)
        # validation probability: agreement -> 1, disagreement -> decays
        p_val = math.exp(-((poly_diff / P["poly_scale"]) ** 2))
        # treat disagreement as additional uncertainty
        sigma_poly = 0.5 * poly_diff

    # 4) Microstructure penalty (spread, volume, time)
    spread = max(0.0, ask - bid) if bid is not None else 0.0
    # Convert volume and time into [0,1] factors; tune to yield ~0.75-0.9 in normal cases.
    p_vol = 0.6 + 0.4 * _clamp(volume / P["vol_ref"], 0.0, 1.0)
    minutes_to_close = max(0.0, float(seconds_to_close)) / 60.0
    p_time = 0.6 + 0.4 * _clamp(minutes_to_close / P["tau_ref"], 0.0, 1.0)
    p_spread = 1.0 - 0.3 * _clamp(spread / P["spread_max"], 0.0, 1.0)
    p_exec = _clamp(p_vol * p_time * p_spread, 0.05, 1.0)

    # Microstructure uncertainty add-ons
    sigma_spread = 0.5 * spread
    # less volume => more sigma
    sigma_vol = 0.03 * max(0.0, 1.0 - _clamp(volume / P["vol_ref"], 0.0, 1.0))
    # very short time -> more sigma (execution + model stability)
    sigma_time = 0.02 * max(0.0, 1.0 - _clamp(minutes_to_close / P["tau_ref"], 0.0, 1.0))

    # 5) Regime penalty from count
    # count can represent number of recent alerts/trades in a window; larger count => lower confidence.
    count = float(count)
    p_regime = math.exp(-P["beta_count"] * max(0.0, count))

    # 6) Effective uncertainty
    sigma_eff = math.sqrt(
        sigma_bucket**2 + sigma_poly**2 + sigma_spread**2 + sigma_vol**2 + sigma_time**2
    )

    # 6b) Regime affects sigma (uncertainty), NOT probability.
    # Spec: sigma_regime_multiplier = exp(-0.05 * regime_score)
    #   - positive score => lower sigma (more confidence in edge)
    #   - negative score => higher sigma (more cautious)
    regime_score = float(regime_score)
    sigma_regime_multiplier = math.exp(-0.05 * regime_score)
    sigma_eff *= sigma_regime_multiplier

    sigma_eff = _clamp(sigma_eff, P["sigma_min"], P["sigma_max"])

    # 7) Net entry price including fees
    entry_net = net_entry_price(ask, contracts=contracts, maker=maker, slippage=slippage)

    # 8) Edge and z-score
    edge_net = p_adj - entry_net
    z = edge_net / max(1e-9, sigma_eff)

    # 9) Execution probability already computed as p_exec
    # 10) Validation probability already computed as p_val

    # 11) Final confidence
    # P_edge converts edge-vs-uncertainty into probability that edge is positive.
    p_edge = _sigmoid(z)
    base_conf = 100.0 * _clamp(p_edge * p_exec * p_val * p_regime, 0.0, 1.0)
    calibration_multiplier = float(calibration_multiplier)
    confidence = int(round(_clamp(base_conf * calibration_multiplier, 0.0, 100.0)))

    return {
        "confidence": confidence,
        "calibration_multiplier": calibration_multiplier,
        "p_model": p_model,
        "p_adj": p_adj,
        "bucket": bucket,
        "bias_shrunk": bias_shrunk,
        "sigma_bucket": sigma_bucket,
        "sigma_eff": sigma_eff,
        "regime_score": regime_score,
        "sigma_regime_multiplier": sigma_regime_multiplier,
        "poly_prob": poly_prob,
        "poly_diff": poly_diff,
        "p_edge": p_edge,
        "p_exec": p_exec,
        "p_val": p_val,
        "p_regime": p_regime,
        "price_ask": ask,
        "price_bid": bid,
        "spread": spread,
        "volume": volume,
        "seconds_to_close": seconds_to_close,
        "entry_net": entry_net,
        "edge_net": edge_net,
        "z": z,
    }
