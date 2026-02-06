#!/usr/bin/env python3
"""Validation tests for Sprint 19 regime tracking.

Stop conditions:
- All tests pass
- Clear separation between model confidence and game probability
- No gambler's fallacy logic (no outcome-streak probability adjustments)
- Integrates with confidence engine (sigma only) and bet sizer (fraction only)

Run:
  python3 test_regime.py
"""

from __future__ import annotations

import math
import os
import tempfile

from bet_sizer import calculate_bet_size
from bankroll_tracker import BankrollTracker
from confidence_engine import calculate_confidence
from model_health import ModelHealthTracker
from market_regime import MarketRegimeTracker
from regime_tracker import RegimeTracker
from risk_limits import RiskManager, RiskParams
from stats_store import StatsStore


def test_model_advantage_sign_table() -> None:
    t = ModelHealthTracker(path="", lam=0.97, recent_window=10)

    # Table:
    # 0.70 vs 0.50 outcome 1 => positive
    adv1 = t.record_outcome(model_prob=0.70, market_mid=0.50, outcome=1, sport="nba", bucket="b")
    assert adv1 > 0

    # 0.70 vs 0.50 outcome 0 => negative
    adv2 = t.record_outcome(model_prob=0.70, market_mid=0.50, outcome=0, sport="nba", bucket="b")
    assert adv2 < 0

    # 0.60 vs 0.60 any => zero
    adv3 = t.record_outcome(model_prob=0.60, market_mid=0.60, outcome=1, sport="nba", bucket="b")
    assert abs(adv3) < 1e-12


def test_market_regime_expected_labels() -> None:
    mr = MarketRegimeTracker(path="", lam=0.97)

    # Feed a small baseline distribution so z-scores are meaningful.
    # Baseline: spread ~0.03, volume ~5000
    for _ in range(80):
        mr.record_snapshot({"spread": 0.03, "volume": 5000, "seconds_to_close": 3600})

    # Now probe expected regimes.
    mr.record_snapshot({"spread": 0.06, "volume": 500, "seconds_to_close": 3600})
    rep1 = mr.get_regime_report()
    assert rep1 in {"SLOPPY", "SOMEWHAT_SLOPPY"}

    mr.record_snapshot({"spread": 0.02, "volume": 10000, "seconds_to_close": 3600})
    rep2 = mr.get_regime_report()
    assert rep2 in {"TIGHT", "SOMEWHAT_TIGHT"}

    mr.record_snapshot({"spread": 0.03, "volume": 5000, "seconds_to_close": 3600})
    rep3 = mr.get_regime_report()
    assert rep3 == "NORMAL"


def test_combined_score_and_multipliers() -> None:
    mh = ModelHealthTracker(path="", lam=0.97)
    mr = MarketRegimeTracker(path="", lam=0.97)
    rt = RegimeTracker(model_health=mh, market_regime=mr)

    # Establish baseline for market regime
    for _ in range(50):
        mr.record_snapshot({"spread": 0.03, "volume": 5000, "seconds_to_close": 3600})

    # Give model a bunch of positive advantages
    for _ in range(80):
        mh.record_outcome(model_prob=0.65, market_mid=0.55, outcome=1, sport="nba", bucket="b")

    score = rt.get_combined_score(sport="nba", bucket="b")
    assert -5.0 <= score <= 5.0

    # Threshold adjustment direction: positive score => lower threshold
    base = 0.03
    adj = rt.get_threshold_adjustment(base, sport="nba", bucket="b")
    assert adj <= base

    # Sizing multiplier direction: positive score => >1
    m = rt.get_sizing_multiplier(sport="nba", bucket="b")
    assert 0.5 <= m <= 1.4
    assert m >= 1.0


def test_integration_sigma_not_probability_and_sizing_only_fraction() -> None:
    # Confidence engine: regime affects sigma only.
    store = StatsStore(path="")

    out0 = calculate_confidence(
        p_model=0.62,
        price_ask=0.56,
        price_bid=0.55,
        contracts=10,
        bucket="nba|late|close",
        stats_store=store,
        volume=1000,
        seconds_to_close=3600,
        regime_score=0.0,
    )

    out_hi = calculate_confidence(
        p_model=0.62,
        price_ask=0.56,
        price_bid=0.55,
        contracts=10,
        bucket="nba|late|close",
        stats_store=store,
        volume=1000,
        seconds_to_close=3600,
        regime_score=3.0,
    )

    # Probability untouched (p_adj identical); sigma decreases when score positive.
    assert abs(out0["p_adj"] - out_hi["p_adj"]) < 1e-12
    assert out_hi["sigma_eff"] <= out0["sigma_eff"]

    # Bet sizer: regime multiplier affects fraction only (not p_adj/p_net).
    with tempfile.TemporaryDirectory() as td:
        br = BankrollTracker(path=os.path.join(td, "bankroll.json"), initial_bankroll=1000.0)
        rm = RiskManager(RiskParams())

        r0 = calculate_bet_size(
            p_adj=0.74,
            p_net=0.617,
            sigma_eff=0.05,
            confidence=76,
            bankroll_tracker=br,
            risk_manager=rm,
            game_id="g1",
            count=0.0,
            regime_multiplier=1.0,
        )
        r1 = calculate_bet_size(
            p_adj=0.74,
            p_net=0.617,
            sigma_eff=0.05,
            confidence=76,
            bankroll_tracker=br,
            risk_manager=rm,
            game_id="g2",
            count=0.0,
            regime_multiplier=1.2,
        )

        # In general, higher regime multiplier should not reduce size.
        assert r1.stake >= r0.stake or r1.contracts >= r0.contracts


def main() -> int:
    tests = [
        ("model advantage sign table", test_model_advantage_sign_table),
        ("market regime expected labels", test_market_regime_expected_labels),
        ("combined score and multipliers", test_combined_score_and_multipliers),
        ("integration: sigma only + sizing fraction", test_integration_sigma_not_probability_and_sizing_only_fraction),
    ]

    print("=" * 70)
    print("Sprint 19 Regime Tracker Tests")
    print("=" * 70)

    for name, fn in tests:
        fn()
        print(f"✓ PASS: {name}")

    print("=" * 70)
    print(f"All {len(tests)}/{len(tests)} tests passed")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
