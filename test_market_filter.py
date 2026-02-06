#!/usr/bin/env python3
"""Sprint 28 tests: market selection filter (modelability).

Repo uses lightweight script-style tests (no pytest).
Run:
  python3 test_market_filter.py
"""

from __future__ import annotations

import os

from market_filter import MarketFilter, ModelabilityTier


def _assert(name: str, cond: bool) -> bool:
    if cond:
        print(f"✅ {name}")
        return True
    print(f"❌ {name}")
    return False


def _tmp_history() -> str:
    return os.path.join("data", "_test_market_filter_history.json")


def test_high_modelability_nba_winner() -> bool:
    hist = _tmp_history()
    if os.path.exists(hist):
        os.remove(hist)
    mf = MarketFilter(history_path=hist)
    res = mf.check_market(
        {
            "market_id": "m1",
            "sport": "nba",
            "title": "Los Angeles Lakers vs Boston Celtics winner",
            "volume": 500,
            "yes_bid": 0.56,
            "yes_ask": 0.58,
        }
    )
    return _assert(
        "High modelability NBA winner -> HIGH tier",
        res.tier == ModelabilityTier.HIGH and res.should_trade is True and res.score >= 75,
    )


def test_blacklisted_market_detection() -> bool:
    hist = _tmp_history()
    if os.path.exists(hist):
        os.remove(hist)
    mf = MarketFilter(history_path=hist)
    res = mf.check_market(
        {
            "market_id": "m2",
            "sport": "econ",
            "title": "Company X earnings announcement this week",
            "volume": 1000,
            "yes_bid": 0.49,
            "yes_ask": 0.51,
        }
    )
    return _assert(
        "Blacklist pattern -> BLACKLIST tier",
        res.tier == ModelabilityTier.BLACKLIST and res.should_trade is False and res.score == 0,
    )


def test_low_liquidity_penalty() -> bool:
    hist = _tmp_history()
    if os.path.exists(hist):
        os.remove(hist)
    mf = MarketFilter(history_path=hist)

    good = mf.check_market(
        {
            "market_id": "m3a",
            "sport": "nba",
            "title": "Warriors vs Suns winner",
            "volume": 500,
            "yes_bid": 0.56,
            "yes_ask": 0.58,
        }
    )
    bad = mf.check_market(
        {
            "market_id": "m3b",
            "sport": "nba",
            "title": "Warriors vs Suns winner",
            "volume": 0,
            "yes_bid": 0.40,
            "yes_ask": 0.60,
        }
    )

    return _assert(
        "Low liquidity reduces score",
        bad.score < good.score and bad.factors.get("liquidity_points", 0) < good.factors.get("liquidity_points", 0),
    )


def test_ufc_lower_base_score() -> bool:
    hist = _tmp_history()
    if os.path.exists(hist):
        os.remove(hist)
    mf = MarketFilter(history_path=hist)

    nba = mf.check_market(
        {
            "market_id": "m4a",
            "sport": "nba",
            "title": "Knicks vs Nets winner",
            "volume": 500,
            "yes_bid": 0.56,
            "yes_ask": 0.58,
        }
    )

    ufc = mf.check_market(
        {
            "market_id": "m4b",
            "sport": "ufc",
            "title": "UFC main event winner",
            "volume": 500,
            "yes_bid": 0.56,
            "yes_ask": 0.58,
        }
    )

    return _assert(
        "UFC base score lower than NBA",
        ufc.score < nba.score and ufc.tier != ModelabilityTier.HIGH,
    )


def main() -> bool:
    print("=" * 60)
    print("SPRINT 28: Market Filter Tests")
    print("=" * 60)

    tests = [
        test_high_modelability_nba_winner,
        test_blacklisted_market_detection,
        test_low_liquidity_penalty,
        test_ufc_lower_base_score,
    ]

    ok = True
    for t in tests:
        try:
            ok = t() and ok
        except Exception as e:
            ok = False
            print(f"❌ {t.__name__} raised: {e}")

    # cleanup
    hist = _tmp_history()
    if os.path.exists(hist):
        os.remove(hist)

    print("=" * 60)
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
