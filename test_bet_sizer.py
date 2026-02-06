import os
import tempfile
import unittest

from bankroll_tracker import BankrollTracker
from bet_sizer import calculate_bet_size, drawdown_multiplier
from risk_limits import RiskManager, RiskParams


class TestDynamicBetSizer(unittest.TestCase):
    def test_edge_check_lower_bound_blocks(self):
        with tempfile.TemporaryDirectory() as td:
            br = BankrollTracker(path=os.path.join(td, "bankroll.json"), initial_bankroll=1000.0)
            rm = RiskManager(RiskParams())

            # p_adj=0.62, p_net=0.577, sigma=0.08
            # p_low = 0.62 - 0.674*0.08 = 0.566... < 0.577 => size=0
            r = calculate_bet_size(
                p_adj=0.62,
                p_net=0.577,
                sigma_eff=0.08,
                confidence=60,
                bankroll_tracker=br,
                risk_manager=rm,
                game_id="g1",
                count=0.0,
            )
            self.assertEqual(r.contracts, 0)
            self.assertEqual(r.limited_reason, "NO_EDGE")

    def test_edge_case_positive_sizes_and_caps(self):
        with tempfile.TemporaryDirectory() as td:
            br = BankrollTracker(path=os.path.join(td, "bankroll.json"), initial_bankroll=1000.0)
            rm = RiskManager(RiskParams())

            # p_adj=0.74, p_net=0.617, sigma=0.05 => should size >0 but cap at 3%
            r = calculate_bet_size(
                p_adj=0.74,
                p_net=0.617,
                sigma_eff=0.05,
                confidence=76,
                bankroll_tracker=br,
                risk_manager=rm,
                game_id="g2",
                count=0.0,
            )
            self.assertGreater(r.contracts, 0)
            # trade cap: 3% => fraction should be ~3% (stake will round down to whole contracts)
            # rounding to whole contracts means fraction will be slightly below 3%
            self.assertLessEqual(r.fraction, 0.03 + 1e-9)
            self.assertGreater(r.fraction, 0.025)
            self.assertLessEqual(r.stake, 30.0 + 1e-6)

    def test_drawdown_multiplier_table(self):
        self.assertAlmostEqual(drawdown_multiplier(0.00), 1.0, places=6)
        self.assertAlmostEqual(drawdown_multiplier(0.05), 1.0, places=6)
        self.assertAlmostEqual(drawdown_multiplier(0.10), 0.75, places=6)
        self.assertAlmostEqual(drawdown_multiplier(0.20), 0.0, places=6)

    def test_risk_manager_state_transitions(self):
        params = RiskParams()
        rm = RiskManager(params)

        with tempfile.TemporaryDirectory() as td:
            br = BankrollTracker(path=os.path.join(td, "bankroll.json"), initial_bankroll=1000.0)
            st = br.state

            # Normal baseline
            s = rm.update_state(st, count=0.0, llr=0.0)
            self.assertEqual(s, "Normal")

            # Aggressive: count >=3, dd<5%, llr>1
            s = rm.update_state(st, count=3.0, llr=1.2)
            self.assertEqual(s, "Aggressive")

            # Defensive: drawdown >=10% (avoid triggering daily loss pause by resetting day_start)
            br.update_bankroll(899.0)  # ~10.1% drawdown from peak=1000
            br.state.day_start_bankroll = br.state.bankroll
            s = rm.update_state(br.state, count=0.0, llr=0.0)
            self.assertEqual(s, "Defensive")

            # Paused: drawdown >=30%
            br.update_bankroll(700.0)
            s = rm.update_state(br.state, count=0.0, llr=0.0)
            self.assertEqual(s, "Paused")

    def test_min_10_contracts_enforced(self):
        with tempfile.TemporaryDirectory() as td:
            br = BankrollTracker(path=os.path.join(td, "bankroll.json"), initial_bankroll=1000.0)
            rm = RiskManager(RiskParams())

            # Make a tiny allowed fraction by setting confidence extremely low
            # such that stake/price yields <10 contracts.
            r = calculate_bet_size(
                p_adj=0.60,
                p_net=0.50,
                sigma_eff=0.00,
                confidence=1,
                bankroll_tracker=br,
                risk_manager=rm,
                game_id="g3",
                count=0.0,
            )
            self.assertEqual(r.contracts, 0)
            self.assertEqual(r.limited_reason, "MIN_CONTRACTS")


if __name__ == "__main__":
    unittest.main()
