#!/usr/bin/env python3
"""Validation tests for the confidence engine.

Run:
  python3 test_confidence.py
"""

from __future__ import annotations

import os
import tempfile

from confidence_engine import calculate_confidence
from fee_model import kalshi_fee_total
from scenario_bucketer import make_bucket
from stats_store import BucketStats, StatsStore


def assert_close(name: str, actual: float, expected: float, tol: float = 0.02) -> bool:
    ok = abs(actual - expected) <= tol
    status = "✓ PASS" if ok else "✗ FAIL"
    print(f"{status}: {name} expected {expected:.2f}, got {actual:.2f}")
    return ok


def test_fee_model() -> bool:
    print("Fee Model Tests")
    print("-" * 60)
    results = []

    results.append(assert_close(
        "fee_total p=0.50, contracts=100",
        kalshi_fee_total(0.50, 100, maker=False),
        1.75,
        tol=0.0001,
    ))
    results.append(assert_close(
        "fee_total p=0.50, contracts=10",
        kalshi_fee_total(0.50, 10, maker=False),
        0.18,
        tol=0.0001,
    ))
    results.append(assert_close(
        "fee_total p=0.70, contracts=50",
        kalshi_fee_total(0.70, 50, maker=False),
        0.74,
        tol=0.0001,
    ))

    passed = sum(results)
    print(f"Fee tests: {passed}/{len(results)} passed\n")
    return passed == len(results)


def test_bucketer_smoke() -> bool:
    print("Scenario Bucketer Smoke Tests")
    print("-" * 60)

    b1 = make_bucket("nba", {"seconds_remaining": 60, "score_home": 100, "score_away": 98})
    b2 = make_bucket("nfl", {"seconds_remaining": 100, "score_home": 21, "score_away": 20, "has_ball": True})
    b3 = make_bucket("ufc", {"round": 2})
    b4 = make_bucket("tennis", {"set": 3})
    b5 = make_bucket("soccer", {"minute": 80, "score_home": 1, "score_away": 0})
    b6 = make_bucket("cbb", {"seconds_remaining": 1000, "home_score": 70, "away_score": 65})

    print("nba bucket:", b1)
    print("nfl bucket:", b2)
    print("ufc bucket:", b3)
    print("tennis bucket:", b4)
    print("soccer bucket:", b5)
    print("cbb bucket:", b6)

    ok = all(isinstance(x, str) and "|" in x for x in [b1, b2, b3, b4, b5, b6])
    print(("✓ PASS" if ok else "✗ FAIL") + ": bucketer produces bucket strings\n")
    return ok


def test_confidence_scenarios() -> bool:
    print("Confidence Engine Tests")
    print("-" * 60)

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "bucket_stats.json")
        store = StatsStore(path=path)

        # Scenario 1: sigma_eff around 0.08 (prior-ish)
        bucket1 = "nba|late|close"
        # leave at defaults (n=0 -> sigma ~ sigma0)
        out1 = calculate_confidence(
            p_model=0.62,
            price_ask=0.56,
            price_bid=0.55,
            contracts=10,
            bucket=bucket1,
            stats_store=store,
            volume=1000,
            seconds_to_close=3600,
        )

        print("Scenario 1 output:", {k: out1[k] for k in ["confidence", "sigma_eff", "entry_net", "edge_net", "z", "p_exec"]})

        ok1_sigma = abs(out1["sigma_eff"] - 0.08) < 0.015
        ok1_conf = 40 <= out1["confidence"] <= 56

        # Scenario 2: calibrated bucket with lower variance (~0.05)
        bucket2 = "nba|mid|close"
        # Large n so shrinkage to prior doesn't dominate; this should yield sigma_eff ~0.05.
        store.set(bucket2, BucketStats(n=5000, bias_ewma=0.0, var_ewma=0.05**2, skill_ewma=0.0))
        store.save()

        out2 = calculate_confidence(
            p_model=0.74,
            price_ask=0.60,
            price_bid=0.59,
            contracts=50,
            bucket=bucket2,
            stats_store=store,
            volume=1500,
            seconds_to_close=7200,
        )

        print("Scenario 2 output:", {k: out2[k] for k in ["confidence", "sigma_eff", "entry_net", "edge_net", "z", "p_exec"]})

        ok2_sigma = abs(out2["sigma_eff"] - 0.05) < 0.015
        ok2_conf = 70 <= out2["confidence"] <= 85

        ok = ok1_sigma and ok1_conf and ok2_sigma and ok2_conf
        print(("✓ PASS" if ok else "✗ FAIL") + ": confidence scenarios within expected ranges\n")
        return ok


def main() -> int:
    all_ok = True
    all_ok &= test_fee_model()
    all_ok &= test_bucketer_smoke()
    all_ok &= test_confidence_scenarios()

    if all_ok:
        print("All confidence engine tests passed!")
        return 0
    print("Some tests failed.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
