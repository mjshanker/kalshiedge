from __future__ import annotations

import os
import tempfile

from auto_calibrator import AutoCalibrator, bucket_id_for
from calibration_math import bayes_smooth_rate, brier_score, detect_drift


def test_brier_score_basic():
    assert brier_score(0.5, 1.0) == 0.25
    assert brier_score(1.0, 1.0) == 0.0
    assert brier_score(0.0, 1.0) == 1.0


def test_bayes_smoothing_basic():
    # symmetric prior pulls toward 0.5
    r = bayes_smooth_rate(0, 0, alpha=2.0, beta=2.0)
    assert 0.49 <= r <= 0.51

    r2 = bayes_smooth_rate(8, 10, alpha=2.0, beta=2.0)
    assert r2 < 0.8
    assert r2 > 0.6


def test_detect_drift_flags_large_delta():
    # recent all 1s vs long-run ~0.5 -> should drift
    recent = [1] * 30
    res = detect_drift(recent_outcomes=recent, total_successes=50, total_trials=100, threshold=0.12)
    assert res.n_recent == 30
    assert res.n_total == 100
    assert res.drifted is True


def test_auto_calibrator_persistence_and_adjustment_direction():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "auto_cal.json")
        cal = AutoCalibrator(path=path, min_samples=10)

        ctx = "nba|q4|any|any|any|any"
        p = 0.60

        # Make this bucket strongly overperform: 9/10 successes.
        for i in range(10):
            cal.record_outcome(
                prediction_id=str(i),
                context_key=ctx,
                p_model=p,
                actual=(i != 0),  # 9 wins, 1 loss
            )

        adj = cal.get_adjustment(context_key=ctx, p_model=p)
        assert adj.n == 10
        assert adj.observed_rate is not None
        assert adj.factor > 1.0
        assert adj.adjusted_p > p

        # Reload and ensure bucket still exists.
        cal2 = AutoCalibrator(path=path, min_samples=10)
        adj2 = cal2.get_adjustment(context_key=ctx, p_model=p)
        assert adj2.n == 10


def test_bucket_id_stability():
    bid = bucket_id_for(context_key="nba|q4|any|any|any|any", p_model=0.61, bin_size=0.05)
    assert bid.endswith("pbin=0.62")
