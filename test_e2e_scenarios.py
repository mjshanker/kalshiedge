#!/usr/bin/env python3
"""test_e2e_scenarios.py

Sprint 29 — End-to-end scenario tests (dependency-light).

Run:
  python3 test_e2e_scenarios.py

These tests don't hit external APIs; they validate that the Sprint 23–28
components compose cleanly and produce the expected qualitative behavior.
"""

from __future__ import annotations

import asyncio
import os
import tempfile

from calibration_tracker import CalibrationTracker, ContextKey
from confidence_grader import AlertTier, ConfidenceGrader
from dynamic_sizer import DynamicSizer, SizingConfig, SizingState
from edge_persistence import EdgePersistenceTracker, PersistenceConfig
from market_filter import MarketFilter
from poly_validator import PolyValidator
from unified_pipeline import UnifiedPipelineV2


def _assert(name: str, cond: bool) -> bool:
    status = "✓ PASS" if cond else "✗ FAIL"
    print(f"{status}: {name}")
    return bool(cond)


def _mk_cal_tracker(tmpdir: str, acc: float = 0.80, n: int = 80) -> tuple[CalibrationTracker, ContextKey]:
    hist = os.path.join(tmpdir, "cal_hist.json")
    tr = CalibrationTracker(history_path=hist)

    key = ContextKey(
        sport="nba",
        game_phase="q4",
        margin_bucket="close_4to7",
        edge_size="medium_8to12",
        time_remaining="crunch_under5_min",
        favorite_status="betting_favorite",
    )

    tr._history.setdefault("contexts", {})
    tr._history["contexts"][key.to_str()] = {"n": int(n), "correct": int(round(acc * n)), "brier_sum": 10.0}
    return tr, key


def scenario_high_confidence_tier1() -> bool:
    print("Scenario: high confidence edge -> TIER_1")
    with tempfile.TemporaryDirectory() as d:
        tr, key = _mk_cal_tracker(d, acc=0.85, n=120)
        grader = ConfidenceGrader(calibration_tracker=tr)

        # Strong edge, poly agrees, high volume tight spread, close to settle.
        res = grader.grade(
            sport="nba",
            edge_pct=14.0,
            p_model=0.64,
            p_market=0.50,
            ask=0.50,
            bid=0.49,
            volume=20000,
            seconds_to_close=120,
            poly_prob=0.63,
            calibration_context_key=key,
        )

        ok = True
        ok &= _assert("tier == TIER_1", res.tier == AlertTier.TIER_1)
        ok &= _assert("score >= 80", int(res.score) >= 80)
        print()
        return ok


def scenario_poly_disagrees_reduces_confidence() -> bool:
    print("Scenario: poly disagrees -> reduced confidence")
    with tempfile.TemporaryDirectory() as d:
        tr, key = _mk_cal_tracker(d, acc=0.85, n=120)
        grader = ConfidenceGrader(calibration_tracker=tr)

        agree = grader.grade(
            sport="nba",
            edge_pct=12.0,
            p_model=0.62,
            p_market=0.50,
            ask=0.50,
            bid=0.49,
            volume=10000,
            seconds_to_close=600,
            poly_prob=0.60,
            calibration_context_key=key,
        )
        disagree = grader.grade(
            sport="nba",
            edge_pct=12.0,
            p_model=0.62,
            p_market=0.50,
            ask=0.50,
            bid=0.49,
            volume=10000,
            seconds_to_close=600,
            poly_prob=0.40,
            calibration_context_key=key,
        )

        ok = True
        ok &= _assert("disagree score < agree score", int(disagree.score) < int(agree.score))

        tier_rank = {AlertTier.TIER_1: 3, AlertTier.TIER_2: 2, AlertTier.TIER_3: 1, AlertTier.SKIP: 0}
        ok &= _assert(
            "disagree tier not better",
            tier_rank.get(disagree.tier, 0) <= tier_rank.get(agree.tier, 0),
        )
        print()
        return ok


def scenario_low_liquidity_cautious_sizing() -> bool:
    print("Scenario: low liquidity -> cautious sizing")
    with tempfile.TemporaryDirectory() as d:
        state_path = os.path.join(d, "sizer_state.json")
        sizer = DynamicSizer(config=SizingConfig(state_path=state_path))

        # Same model edge/confidence, but low liquidity implies higher entry_net in real system;
        # here we emulate cautious behavior by using lower confidence.
        bet_high_conf = sizer.size_bet(
            p_model=0.62,
            p_market=0.52,
            confidence=80,
            bankroll=1000,
            sport="nba",
            game_id="g1",
        )
        bet_low_conf = sizer.size_bet(
            p_model=0.62,
            p_market=0.52,
            confidence=45,
            bankroll=1000,
            sport="nba",
            game_id="g2",
        )

        ok = True
        ok &= _assert("low confidence stake <= high confidence stake", float(bet_low_conf.stake) <= float(bet_high_conf.stake))
        ok &= _assert("high confidence yields contracts", int(bet_high_conf.contracts) >= 10)
        print()
        return ok


def scenario_drawdown_defensive_sizing() -> bool:
    print("Scenario: drawdown -> defensive sizing")
    with tempfile.TemporaryDirectory() as d:
        state_path = os.path.join(d, "sizer_state.json")
        sizer = DynamicSizer(config=SizingConfig(state_path=state_path))

        # Force drawdown by setting internal peak high and bankroll low.
        sizer.bankroll_state.peak_bankroll = 2000.0
        sizer.set_bankroll(1500.0)

        bet = sizer.size_bet(
            p_model=0.62,
            p_market=0.52,
            confidence=80,
            bankroll=1500,
            sport="nba",
            game_id="g",
        )

        ok = True
        ok &= _assert("state is DEFENSIVE or PAUSED", bet.state in {SizingState.DEFENSIVE, SizingState.PAUSED})
        print()
        return ok


def scenario_blacklisted_market_filtered_out() -> bool:
    print("Scenario: blacklisted market -> filtered out")
    with tempfile.TemporaryDirectory() as d:
        hist = os.path.join(d, "mf_hist.json")
        mf = MarketFilter(history_path=hist)
        mf.add_to_blacklist("MKT1", reason="test")

        res = mf.check_market({"market_id": "MKT1", "sport": "nba", "title": "Winner", "volume": 10000, "yes_bid": 0.49, "yes_ask": 0.51})
        ok = True
        ok &= _assert("tier == BLACKLIST", res.tier.value == "BLACKLIST")
        ok &= _assert("should_trade == False", res.should_trade is False)
        print()
        return ok


async def scenario_pipeline_processes_mock_game() -> bool:
    print("Scenario: UnifiedPipelineV2 processes mock game without errors")
    pipe = UnifiedPipelineV2(config={"poll_interval": 9999})

    # Minimal NBA-like record; model step is best-effort.
    game = {
        "game_id": "G123",
        "kalshi_market_id": "M123",
        "home_team": "HOME",
        "away_team": "AWAY",
        "home_score": 100,
        "away_score": 98,
        "quarter": "Q4",
        "time_remaining": "02:00",
        "kalshi_home_yes_ask": 0.52,
        "kalshi_home_yes_bid": 0.50,
        "kalshi_volume": 5000,
        "seconds_to_close": 600,
    }

    markets = [{"market_id": "M123", "title": "AWAY vs HOME - Winner"}]
    poly_prices = {"M123": 0.53}

    pe = await pipe.process_edge(game=game, markets=markets, poly_prices=poly_prices, sport="nba")

    ok = True
    ok &= _assert("processed edge returns ProcessedEdge", pe.game_id == "G123")
    ok &= _assert("confidence_score is int", isinstance(pe.confidence_score, int))
    print()
    return ok


def main() -> int:
    ok = True
    ok &= scenario_high_confidence_tier1()
    ok &= scenario_poly_disagrees_reduces_confidence()
    ok &= scenario_low_liquidity_cautious_sizing()
    ok &= scenario_drawdown_defensive_sizing()
    ok &= scenario_blacklisted_market_filtered_out()
    ok &= asyncio.run(scenario_pipeline_processes_mock_game())

    print("\nALL PASS" if ok else "\nSOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
