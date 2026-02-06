import os
import tempfile
import unittest

from dynamic_sizer import DynamicSizer, SizingConfig, SizingState


class TestDynamicSizer(unittest.TestCase):
    def _make(self, td: str) -> DynamicSizer:
        cfg = SizingConfig(state_path=os.path.join(td, "sizer_state.json"))
        return DynamicSizer(config=cfg)

    def test_basic_sizing(self):
        with tempfile.TemporaryDirectory() as td:
            sizer = self._make(td)
            sizer.set_bankroll(1000.0)

            r = sizer.size_bet(
                p_model=0.65,
                p_market=0.55,
                confidence=80,
                sport="nba",
                game_id="g1",
            )
            self.assertGreater(r.contracts, 0)
            self.assertLessEqual(r.fraction, 0.03 + 1e-9)  # single bet cap

    def test_confidence_scaling(self):
        with tempfile.TemporaryDirectory() as td:
            sizer = self._make(td)
            sizer.set_bankroll(1000.0)

            # Use a small edge so we don't hit the 3% single-bet cap.
            r_low = sizer.size_bet(p_model=0.60, p_market=0.58, confidence=50, sport="nba", game_id="g1")
            r_high = sizer.size_bet(p_model=0.60, p_market=0.58, confidence=90, sport="nba", game_id="g1")

            self.assertGreater(r_high.stake, r_low.stake)
            # ensure exponent is applied
            self.assertGreater(r_high.details["confidence_weight"], r_low.details["confidence_weight"])

    def test_minimum_confidence_block(self):
        with tempfile.TemporaryDirectory() as td:
            sizer = self._make(td)
            sizer.set_bankroll(1000.0)

            r = sizer.size_bet(p_model=0.70, p_market=0.55, confidence=10, sport="nba", game_id="g1")
            self.assertEqual(r.contracts, 0)
            self.assertEqual(r.limited_reason, "MIN_CONFIDENCE")

    def test_drawdown_protection_defensive(self):
        with tempfile.TemporaryDirectory() as td:
            sizer = self._make(td)
            # create 10% drawdown
            sizer.bankroll_state.peak_bankroll = 1000.0
            sizer.set_bankroll(900.0)

            self.assertEqual(sizer.current_state(), SizingState.DEFENSIVE)

            r = sizer.size_bet(p_model=0.70, p_market=0.55, confidence=90, sport="nba", game_id="g1")
            self.assertEqual(r.state, SizingState.DEFENSIVE)
            self.assertAlmostEqual(r.details["state_multiplier"], 0.5, places=6)

    def test_pause_on_high_drawdown(self):
        with tempfile.TemporaryDirectory() as td:
            sizer = self._make(td)
            sizer.bankroll_state.peak_bankroll = 1000.0
            sizer.set_bankroll(700.0)  # 30% drawdown

            self.assertEqual(sizer.current_state(), SizingState.PAUSED)
            r = sizer.size_bet(p_model=0.70, p_market=0.55, confidence=90, sport="nba", game_id="g1")
            self.assertEqual(r.contracts, 0)
            self.assertEqual(r.limited_reason, "PAUSED_DRAWDOWN")

    def test_streak_adjustments(self):
        with tempfile.TemporaryDirectory() as td:
            sizer = self._make(td)
            sizer.set_bankroll(1000.0)

            # baseline
            r0 = sizer.size_bet(p_model=0.70, p_market=0.55, confidence=90, sport="nba", game_id="g1")

            # make a win streak (recorded via close_bet)
            for i in range(3):
                sizer.open_bet(
                    bet_id=f"b{i}",
                    market_id="m",
                    game_id="g1",
                    sport="nba",
                    side="YES",
                    contracts=10,
                    entry_price=0.50,
                )
                sizer.close_bet(f"b{i}", resolved_true=True)

            self.assertGreaterEqual(sizer.performance.streak, 3)
            r1 = sizer.size_bet(p_model=0.70, p_market=0.55, confidence=90, sport="nba", game_id="g1")
            self.assertGreaterEqual(r1.details["streak_multiplier"], 1.0)
            self.assertGreater(r1.details["streak_multiplier"], r0.details["streak_multiplier"])

            # create a loss streak
            for i in range(2):
                sizer.open_bet(
                    bet_id=f"l{i}",
                    market_id="m",
                    game_id="g1",
                    sport="nba",
                    side="YES",
                    contracts=10,
                    entry_price=0.50,
                )
                sizer.close_bet(f"l{i}", resolved_true=False)

            self.assertLessEqual(sizer.performance.streak, -2)
            r2 = sizer.size_bet(p_model=0.70, p_market=0.55, confidence=90, sport="nba", game_id="g1")
            self.assertLess(r2.details["streak_multiplier"], 1.0)

    def test_sport_multipliers(self):
        with tempfile.TemporaryDirectory() as td:
            sizer = self._make(td)
            sizer.set_bankroll(1000.0)

            r_nba = sizer.size_bet(p_model=0.70, p_market=0.55, confidence=90, sport="nba", game_id="g1")
            r_ufc = sizer.size_bet(p_model=0.70, p_market=0.55, confidence=90, sport="ufc", game_id="g1")

            # UFC multiplier is 0.8 so stake should be lower (unless capped)
            self.assertLessEqual(r_ufc.details["sport_multiplier"], r_nba.details["sport_multiplier"])
            self.assertLessEqual(r_ufc.stake, r_nba.stake + 1e-9)

    def test_exposure_limits(self):
        with tempfile.TemporaryDirectory() as td:
            sizer = self._make(td)
            sizer.set_bankroll(1000.0)

            # Open a bet that takes up 5% exposure in the same game
            sizer.open_bet(
                bet_id="existing",
                market_id="m1",
                game_id="g1",
                sport="nba",
                side="YES",
                contracts=100,
                entry_price=0.50,
            )
            # stake = 50 => 5% exposure

            r = sizer.size_bet(p_model=0.70, p_market=0.55, confidence=90, sport="nba", game_id="g1")
            # game cap is 6%, so only ~1% headroom
            self.assertLessEqual(r.fraction, 0.015 + 1e-9)
            self.assertIn(r.limited_reason, ("CAP_GAME", "CAP_SINGLE_BET", "CAP_TOTAL", None))

    def test_bet_recording_and_closing_updates_state_and_persists(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = SizingConfig(state_path=os.path.join(td, "sizer_state.json"))
            sizer = DynamicSizer(config=cfg)
            sizer.set_bankroll(1000.0)

            sizer.open_bet(
                bet_id="p1",
                market_id="m1",
                game_id="g1",
                sport="nba",
                side="YES",
                contracts=10,
                entry_price=0.40,
            )
            self.assertAlmostEqual(sizer.bankroll_state.open_stake_total(), 4.0, places=6)

            sizer.close_bet("p1", resolved_true=True)
            self.assertTrue(sizer.bankroll_state.open_bets["p1"].closed)
            self.assertTrue(sizer.bankroll_state.open_bets["p1"].won)

            # Reload and ensure it persisted
            sizer2 = DynamicSizer(config=cfg)
            self.assertIn("p1", sizer2.bankroll_state.open_bets)
            self.assertTrue(sizer2.bankroll_state.open_bets["p1"].closed)
            self.assertGreaterEqual(sizer2.performance.n, 1)


if __name__ == "__main__":
    unittest.main()
