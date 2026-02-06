"""Validation for coefficient self-tuning system (Parts 2-7).

Repo doesn't guarantee pytest/numpy availability; run via:

    python3 test_coeff_tuning.py

Test criteria from spec:
- Underestimate home -> θ_home increases
- Overestimate favorites -> θ_spread_scale decreases (simulated as single coeff)
- 100 biased observations -> drift_detected = True
- Random 50/50 -> drift_detected = False

Also checks champion/challenger + audit trail JSON writing.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
from typing import List

from coeff_store import CoeffSpec, CoeffStore, TransformType
from coeff_updater import CoeffUpdater
from drift_detector import DriftDetector


def _make_tmp_store() -> tuple[CoeffStore, str]:
    tmp = tempfile.mkdtemp()
    return CoeffStore(path=tmp), tmp


def test_underestimate_home_theta_increases():
    # One-parameter model: p = sigmoid(theta)
    specs = [CoeffSpec("home_advantage", 2.5, TransformType.MULTIPLICATIVE, 0.182, "")]
    store, tmp = _make_tmp_store()
    try:
        v = store.create_initial_version("nba_inplay", specs)
        mu = v.theta_mu
        Sigma = v.theta_cov

        def model_prob_fn(theta: List[float]) -> float:
            z = theta[0]
            return 1.0 / (1.0 + math.exp(-z))

        updater = CoeffUpdater(process_noise_var=1e-6, fd_step=1e-4)

        # Outcome=1 repeatedly while p starts at 0.5 -> gradient should push theta up.
        res = updater.update(mu, Sigma, model_prob_fn=model_prob_fn, outcome=1, weight=1.0, bounds=[specs[0].bound])
        assert res.mu_new[0] > mu[0]
    finally:
        shutil.rmtree(tmp)


def test_overestimate_favorites_theta_decreases():
    # Interpret theta as a scale that increases p; if outcomes are 0 while p too high, theta should go down.
    specs = [CoeffSpec("spread_scale", 1.0, TransformType.MULTIPLICATIVE, 0.182, "")]
    store, tmp = _make_tmp_store()
    try:
        v = store.create_initial_version("nfl_pregame", specs)
        mu = [1.0]  # start overly positive
        Sigma = v.theta_cov

        def model_prob_fn(theta: List[float]) -> float:
            z = theta[0]
            return 1.0 / (1.0 + math.exp(-z))

        updater = CoeffUpdater(process_noise_var=1e-6, fd_step=1e-4)
        res = updater.update(mu, Sigma, model_prob_fn=model_prob_fn, outcome=0, weight=1.0, bounds=[specs[0].bound])
        assert res.mu_new[0] < mu[0]
    finally:
        shutil.rmtree(tmp)


def test_drift_detector_biased_triggers():
    specs = [CoeffSpec("theta", 1.0, TransformType.ADDITIVE, 0.182, "")]

    def model_prob_fn(theta: List[float]) -> float:
        # fixed at 0.5 regardless of theta; gradients near 0, so to create bias we need sensitivity.
        # Use sigmoid(theta) so gradients exist.
        return 1.0 / (1.0 + math.exp(-theta[0]))

    det = DriftDetector(p_value=0.99, min_obs=50, fd_step=1e-4)
    theta = [0.0]

    # 100 biased outcomes (all 1s) => strong drift
    for _ in range(100):
        det.update(theta=theta, model_prob_fn=model_prob_fn, outcome=1, weight=1.0)
    res = det.score_test()
    assert res.drift_detected is True


def test_drift_detector_random_does_not_trigger():
    def model_prob_fn(theta: List[float]) -> float:
        return 1.0 / (1.0 + math.exp(-theta[0]))

    det = DriftDetector(p_value=0.99, min_obs=50, fd_step=1e-4)
    theta = [0.0]

    # Deterministic pseudo-random 50/50 pattern
    for i in range(200):
        outcome = 1 if (i % 2 == 0) else 0
        det.update(theta=theta, model_prob_fn=model_prob_fn, outcome=outcome, weight=1.0)

    res = det.score_test()
    assert res.drift_detected is False


def test_audit_trail_json_written():
    specs = [CoeffSpec("home_advantage", 2.5, TransformType.MULTIPLICATIVE, 0.182, "")]
    store, tmp = _make_tmp_store()
    try:
        v0 = store.create_initial_version("nba_inplay", specs)
        assert os.path.exists(os.path.join(tmp, "versions", f"{v0.version_id}.json"))
        assert os.path.exists(os.path.join(tmp, "events", "coeff_change_events.jsonl"))

        # Create + promote challenger
        ch = store.create_challenger(
            model_name="nba_inplay",
            parent=v0,
            specs=specs,
            theta_mu=[0.01],
            theta_cov=v0.theta_cov,
            created_by="test",
            reason="unit",
            n_observations=10,
            phase=2,
        )
        store.promote_challenger("nba_inplay", ch.version_id, reason="unit")

        # Ensure events are valid JSON lines
        with open(os.path.join(tmp, "events", "coeff_change_events.jsonl"), "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f.readlines() if ln.strip()]
        assert len(lines) >= 3
        for ln in lines:
            json.loads(ln)
    finally:
        shutil.rmtree(tmp)


def run_all() -> int:
    tests = [
        test_underestimate_home_theta_increases,
        test_overestimate_favorites_theta_decreases,
        test_drift_detector_biased_triggers,
        test_drift_detector_random_does_not_trigger,
        test_audit_trail_json_written,
    ]
    for t in tests:
        t()
    return len(tests)


if __name__ == "__main__":
    n = run_all()
    print(f"OK ({n} tests)")
