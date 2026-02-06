"""test_arbitrage.py

Sprint 32 — unit tests for cross-platform arbitrage.

This repo primarily uses simple assert-based tests.
Run:
  python3 test_arbitrage.py
"""

from __future__ import annotations

import time

from arbitrage_detector import ArbitrageConfig, ArbitrageDetector
from fee_calculator import FeeCalculator
from market_matcher import MarketMatcher


class TestFeeCalculator:
    def test_kalshi_fee_basic(self) -> None:
        fc = FeeCalculator()
        # price 0.40 -> winnings 0.60 -> 2% = 0.012
        assert abs(fc.kalshi_fee(0.40, contracts=1) - 0.012) < 1e-9

    def test_kalshi_fee_minimum(self) -> None:
        fc = FeeCalculator()
        # price 0.90 -> winnings 0.10 -> 2% = 0.002 < min 0.01
        assert abs(fc.kalshi_fee(0.90, contracts=1) - 0.01) < 1e-9

    def test_poly_fee_basic(self) -> None:
        fc = FeeCalculator()
        # price 0.40 -> winnings 0.60 -> 2% = 0.012
        assert abs(fc.poly_fee(0.40, contracts=1) - 0.012) < 1e-9

    def test_arb_profit_calc(self) -> None:
        fc = FeeCalculator()
        # Example (rough): Kalshi YES 0.42, Poly YES 0.58 => buy Kalshi YES + Poly NO (0.42)
        profit_pct, k_side, p_side = fc.calculate_arb_profit(
            kalshi_yes=0.42,
            kalshi_no=0.58,
            poly_yes=0.58,
            poly_no=0.42,
            contracts=1,
        )
        assert (k_side, p_side) == ("YES", "NO")
        # Gross = 1 - (0.42 + 0.42) = 0.16. Fees ~0.012+0.0116 => net ~0.1364; outlay=0.84 => ~16.2%
        assert profit_pct > 0.10


class TestMarketMatcher:
    def test_extract_teams(self) -> None:
        mm = MarketMatcher()
        away, home = mm._extract_teams("Los Angeles Lakers at Boston Celtics Winner?")
        assert away == "los angeles lakers"
        assert home == "boston celtics"

    def test_detect_sport(self) -> None:
        mm = MarketMatcher()
        assert mm._detect_sport("Lakers vs Celtics") == "NBA"
        assert mm._detect_sport("Chiefs vs Eagles") == "NFL"

    def test_match_markets(self) -> None:
        mm = MarketMatcher()
        kalshi = [
            {
                "market_id": "KXNBAGAME-TEST",
                "event_ticker": "KXNBAGAME-26FEB01LALBOS",
                "event_name": "Los Angeles Lakers at Boston Celtics",
                "title": "Los Angeles Lakers at Boston Celtics Winner?",
                "yes_ask": 0.40,
                "yes_bid": 0.39,
                "volume": 50000,
            }
        ]
        poly = [
            {
                "condition_id": "poly-1",
                "question": "Will the Los Angeles Lakers beat the Boston Celtics on Feb 1?",
                "outcomes": ["Yes", "No"],
                "outcome_prices": [0.60, 0.40],
                "volume": 100000,
                "liquidity": 100000,
                "slug": "lakers-vs-celtics-feb-1",
            }
        ]
        matched = mm.match_markets(kalshi, poly)
        assert len(matched) == 1
        assert matched[0].match_score >= 0.75


class TestArbitrageDetector:
    def test_detect_profitable_arb(self) -> None:
        det = ArbitrageDetector(
            config=ArbitrageConfig(
                min_divergence_pct=0.05,
                min_net_profit_pct=0.02,
                min_volume_usd=1000,
                cooldown_minutes=15,
                persistence_path="/tmp/arb_test_state.json",
            )
        )

        kalshi = [
            {
                "market_id": "KXNBAGAME-TEST",
                "event_ticker": "KXNBAGAME-26FEB01LALBOS",
                "event_name": "Los Angeles Lakers at Boston Celtics",
                "title": "Los Angeles Lakers at Boston Celtics Winner?",
                "yes_ask": 0.42,
                "yes_bid": 0.41,
                "volume": 50000,
            }
        ]
        poly = [
            {
                "condition_id": "poly-1",
                "question": "Will the Los Angeles Lakers beat the Boston Celtics?",
                "outcomes": ["Yes", "No"],
                "outcome_prices": [0.58, 0.42],
                "volume": 100000,
                "liquidity": 100000,
                "slug": "lakers-vs-celtics",
            }
        ]

        opps = det.scan_for_arbitrage(kalshi_markets=kalshi, poly_markets=poly)
        assert len(opps) == 1
        assert opps[0].net_profit_pct >= 0.02

    def test_ignore_small_divergence(self) -> None:
        det = ArbitrageDetector(
            config=ArbitrageConfig(
                min_divergence_pct=0.10,
                min_net_profit_pct=0.0,
                min_volume_usd=0,
                cooldown_minutes=15,
                persistence_path="/tmp/arb_test_state2.json",
            )
        )
        kalshi = [{"market_id": "KXNBAGAME-TEST", "title": "Lakers at Celtics Winner?", "yes_ask": 0.50, "yes_bid": 0.49, "volume": 50000}]
        poly = [{"condition_id": "poly-1", "question": "Will the Lakers beat the Celtics?", "outcome_prices": [0.55, 0.45], "liquidity": 50000, "slug": "x"}]
        opps = det.scan_for_arbitrage(kalshi_markets=kalshi, poly_markets=poly)
        assert opps == []

    def test_cooldown(self) -> None:
        det = ArbitrageDetector(
            config=ArbitrageConfig(
                min_divergence_pct=0.05,
                min_net_profit_pct=0.0,
                min_volume_usd=0,
                cooldown_minutes=15,
                persistence_path="/tmp/arb_test_state3.json",
            )
        )
        kalshi = [{"market_id": "KXNBAGAME-TEST", "title": "Lakers at Celtics Winner?", "yes_ask": 0.40, "yes_bid": 0.39, "volume": 50000}]
        poly = [{"condition_id": "poly-1", "question": "Will the Los Angeles Lakers beat the Boston Celtics?", "outcome_prices": [0.60, 0.40], "liquidity": 50000, "slug": "x"}]
        opps1 = det.scan_for_arbitrage(kalshi_markets=kalshi, poly_markets=poly)
        assert len(opps1) == 1
        opps2 = det.scan_for_arbitrage(kalshi_markets=kalshi, poly_markets=poly)
        assert opps2 == []


def run_tests() -> None:
    tests = [
        TestFeeCalculator(),
        TestMarketMatcher(),
        TestArbitrageDetector(),
    ]

    # FeeCalculator
    tests[0].test_kalshi_fee_basic()
    tests[0].test_kalshi_fee_minimum()
    tests[0].test_poly_fee_basic()
    tests[0].test_arb_profit_calc()

    # MarketMatcher
    tests[1].test_extract_teams()
    tests[1].test_detect_sport()
    tests[1].test_match_markets()

    # ArbitrageDetector
    tests[2].test_detect_profitable_arb()
    tests[2].test_ignore_small_divergence()
    tests[2].test_cooldown()

    print("Sprint 32 arbitrage tests: ALL PASSED")


if __name__ == "__main__":
    run_tests()
