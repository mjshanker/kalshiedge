#!/usr/bin/env python3
"""test_confidence_grader.py

Sprint 24 — Confidence Gradation tests.

Run:
  python3 test_confidence_grader.py

This repo's tests are intentionally dependency-light (no pytest).
"""

from __future__ import annotations

import os
import tempfile

from calibration_tracker import CalibrationTracker, ContextKey
from confidence_grader import AlertTier, ConfidenceGrader


def _assert(name: str, cond: bool) -> bool:
    status = "✓ PASS" if cond else "✗ FAIL"
    print(f"{status}: {name}")
    return bool(cond)


def test_edge_magnitude() -> bool:
    print("Edge magnitude scoring")
    g = ConfidenceGrader()

    s8, _ = g.score_edge_magnitude(8.0)
    s12, _ = g.score_edge_magnitude(12.0)
    s16, _ = g.score_edge_magnitude(16.0)

    ok = True
    ok &= _assert("8% -> ~10", 9.0 <= s8 <= 11.0)
    ok &= _assert("12% -> ~18", 17.0 <= s12 <= 19.0)
    ok &= _assert("16% -> >=22", 22.0 <= s16 <= 25.0)
    print()
    return ok


def test_calibration_scoring() -> bool:
    print("Calibration scoring")

    with tempfile.TemporaryDirectory() as d:
        hist = os.path.join(d, "cal_hist.json")
        tr = CalibrationTracker(history_path=hist)

        # Create a plausible key.
        key = ContextKey(
            sport="nba",
            game_phase="any",
            margin_bucket="any",
            edge_size="any",
            time_remaining="any",
            favorite_status="any",
        )

        # Inject stats: 80% accuracy, n=100
        tr._history.setdefault("contexts", {})
        tr._history["contexts"][key.to_str()] = {"n": 100, "correct": 80, "brier_sum": 10.0}

        g = ConfidenceGrader(calibration_tracker=tr)
        pts, note = g.score_calibration(sport="nba", context_key=key)

        ok = True
        ok &= _assert("80% accuracy -> >=20 pts", pts >= 20.0)
        ok &= _assert("note contains acc", "acc=" in note)
        print()
        return ok


def test_poly_validation_scoring() -> bool:
    print("Polymarket validation scoring")
    g = ConfidenceGrader()

    pts_agree, _ = g.score_poly_validation(p_model=0.62, p_market=0.54, poly_prob=0.60)
    pts_disagree, _ = g.score_poly_validation(p_model=0.62, p_market=0.54, poly_prob=0.45)
    pts_na, _ = g.score_poly_validation(p_model=0.62, p_market=0.54, poly_prob=None)

    ok = True
    ok &= _assert("agree -> high teens", 14.0 <= pts_agree <= 18.5)
    ok &= _assert("disagree -> low single digits", 4.0 <= pts_disagree <= 7.0)
    ok &= _assert("poly N/A -> 10", abs(pts_na - 10.0) < 1e-9)
    print()
    return ok


def test_market_quality_scoring() -> bool:
    print("Market quality scoring")
    g = ConfidenceGrader()

    pts_good, _ = g.score_market_quality(volume=12000, spread=0.01)
    pts_bad, _ = g.score_market_quality(volume=100, spread=0.08)

    ok = True
    ok &= _assert("high vol + tight spread -> 15", abs(pts_good - 15.0) < 1e-9)
    ok &= _assert("low vol + wide spread -> near 0", 0.0 <= pts_bad <= 2.0)
    print()
    return ok


def test_timing_scoring() -> bool:
    print("Timing scoring")
    g = ConfidenceGrader()

    pts_crunch, _ = g.score_timing(seconds_to_close=100)
    pts_early, _ = g.score_timing(seconds_to_close=4000)

    ok = True
    ok &= _assert("<2m -> 15", abs(pts_crunch - 15.0) < 1e-9)
    ok &= _assert("early -> 7", abs(pts_early - 7.0) < 1e-9)
    print()
    return ok


def test_tier_assignment() -> bool:
    print("Tier assignment")

    ok = True
    ok &= _assert("85 -> TIER_1", AlertTier.from_score(85) == AlertTier.TIER_1)
    ok &= _assert("70 -> TIER_2", AlertTier.from_score(70) == AlertTier.TIER_2)
    ok &= _assert("50 -> TIER_3", AlertTier.from_score(50) == AlertTier.TIER_3)
    ok &= _assert("10 -> SKIP", AlertTier.from_score(10) == AlertTier.SKIP)
    print()
    return ok


def test_full_grading_flow() -> bool:
    print("Full grading flow")

    with tempfile.TemporaryDirectory() as d:
        hist = os.path.join(d, "cal_hist.json")
        tr = CalibrationTracker(history_path=hist)
        key = ContextKey(
            sport="nba",
            game_phase="any",
            margin_bucket="any",
            edge_size="any",
            time_remaining="any",
            favorite_status="any",
        )
        tr._history.setdefault("contexts", {})
        tr._history["contexts"][key.to_str()] = {"n": 60, "correct": 45, "brier_sum": 12.0}  # 75%

        g = ConfidenceGrader(calibration_tracker=tr)
        res = g.grade(
            sport="nba",
            edge_pct=12.0,
            p_model=0.62,
            p_market=0.54,
            ask=0.54,
            bid=0.53,
            volume=8000,
            seconds_to_close=110,
            poly_prob=0.60,
            calibration_context_key=key,
        )

        ok = True
        ok &= _assert("score is 0-100", 0 <= res.score <= 100)
        ok &= _assert("tier not None", res.tier in (AlertTier.TIER_1, AlertTier.TIER_2, AlertTier.TIER_3, AlertTier.SKIP))
        ok &= _assert("crunch time boosts", res.factors.timing == 15.0)
        ok &= _assert("edge 12% contributes ~18", 17.0 <= res.factors.edge_magnitude <= 19.0)
        # This should be a strong signal overall.
        ok &= _assert("expected >=60 total", res.score >= 60)
        print("Result:", res)
        print()
        return ok


def main() -> int:
    all_ok = True
    all_ok &= test_edge_magnitude()
    all_ok &= test_calibration_scoring()
    all_ok &= test_poly_validation_scoring()
    all_ok &= test_market_quality_scoring()
    all_ok &= test_timing_scoring()
    all_ok &= test_tier_assignment()
    all_ok &= test_full_grading_flow()

    if all_ok:
        print("All confidence grader tests passed!")
        return 0
    print("Some confidence grader tests failed.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
