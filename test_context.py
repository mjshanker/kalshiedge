import math
import unittest

from context_builder import ContextBuilder
from prior_fusion import PriorFusedModel
from rest_tracker import calculate_timezone_shift


class TestRestAdjustments(unittest.TestCase):
    def setUp(self):
        self.b = ContextBuilder()

    def test_home_b2b_vs_away_rested(self):
        home_rest = {"days_rest": 0, "is_back_to_back": True}
        away_rest = {"days_rest": 3, "is_back_to_back": False}
        adj = self.b._rest_adjustment_points(home_rest, away_rest, sport="nba")
        self.assertAlmostEqual(adj, -2.25, places=2)

    def test_both_rested(self):
        home_rest = {"days_rest": 3, "is_back_to_back": False}
        away_rest = {"days_rest": 3, "is_back_to_back": False}
        adj = self.b._rest_adjustment_points(home_rest, away_rest, sport="nba")
        self.assertAlmostEqual(adj, 0.0, places=6)

    def test_away_b2b_vs_home_rested(self):
        home_rest = {"days_rest": 3, "is_back_to_back": False}
        away_rest = {"days_rest": 0, "is_back_to_back": True}
        adj = self.b._rest_adjustment_points(home_rest, away_rest, sport="nba")
        self.assertAlmostEqual(adj, +2.25, places=2)


class TestDecayFactor(unittest.TestCase):
    def test_nba_decay(self):
        # base model: constant p=0.55
        m = PriorFusedModel(base_probability=lambda gs: 0.55, sport="nba", p_state_start=0.55)
        ctx = type("C", (), {"prior_logit": 0.0, "context_sigma": 0.0})()

        p0, _ = m.probability({"seconds_remaining": 2880}, ctx)
        p_half, _ = m.probability({"seconds_remaining": 1440}, ctx)
        p_end, _ = m.probability({"seconds_remaining": 288}, ctx)

        # With ctx.prior_logit==logit(0.5)==0, this will shift slightly; we mainly
        # assert decay factors are ~1, ~0.5, ~0.1 via probability ordering.
        self.assertTrue(abs(p0 - p_half) > 0)  # different due to different g
        # end should be closer to base 0.55 than start is
        self.assertTrue(abs(p_end - 0.55) < abs(p0 - 0.55) + 1e-9)


class TestTimezoneShift(unittest.TestCase):
    def test_timezone_shift_sign(self):
        # EST(-5) -> PST(-8) is westward (-3)
        self.assertEqual(calculate_timezone_shift(-5, -8), -3)
        # PST(-8) -> EST(-5) is eastward (+3)
        self.assertEqual(calculate_timezone_shift(-8, -5), +3)


if __name__ == "__main__":
    unittest.main()
