"""Recalibration job (Part 5).

Phases
- Phase 1 (<200 obs): log_only (no challengers)
- Phase 2 (200-800): create challenger (human approval required), no auto-promote
- Phase 3 (800+): auto-promote if drift detected

Other rules
- Application rate = 25% of suggested change
- Bounds enforced per-coefficient (spec.bound)

This job consumes a batch of observations. Each observation must provide a
`model_prob_fn(theta)` (probability under current θ) and the realized outcome.

We keep the core job model-agnostic via a simple observation dataclass.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

from coeff_store import CoeffSpec, CoeffStore
from drift_detector import DriftDetector


@dataclass(frozen=True)
class Observation:
    model_prob_fn: Callable[[List[float]], float]
    outcome: int  # 0/1
    weight: float = 1.0


@dataclass
class RecalibrationOutput:
    phase: int
    drift_detected: bool
    created_challenger_id: Optional[str]
    auto_promoted: bool
    notes: str


def clamp_delta(delta: Sequence[float], bounds: Sequence[float]) -> List[float]:
    out: List[float] = []
    for d, b in zip(delta, bounds):
        b = abs(float(b))
        d = float(d)
        if d > b:
            out.append(b)
        elif d < -b:
            out.append(-b)
        else:
            out.append(d)
    return out


class RecalibrationJob:
    phase_thresholds = {1: 0, 2: 200, 3: 800}

    def __init__(
        self,
        model_name: str,
        specs: Sequence[CoeffSpec],
        store: Optional[CoeffStore] = None,
        drift_detector: Optional[DriftDetector] = None,
        application_rate: float = 0.25,
    ):
        self.model_name = model_name
        self.specs = list(specs)
        self.store = store or CoeffStore()
        self.detector = drift_detector or DriftDetector(p_value=0.99, min_obs=50)
        self.application_rate = float(application_rate)

    def _phase_for_n(self, n_obs: int) -> int:
        if n_obs < self.phase_thresholds[2]:
            return 1
        if n_obs < self.phase_thresholds[3]:
            return 2
        return 3

    def run(self, observations: Sequence[Observation], created_by: str = "system") -> RecalibrationOutput:
        champ = self.store.get_champion(self.model_name)
        if champ is None:
            champ = self.store.create_initial_version(self.model_name, self.specs)

        phase = self._phase_for_n(champ.n_observations)

        theta = list(champ.theta_mu)
        bounds = [self.specs[i].bound for i in range(len(self.specs))]

        # Phase 1: just update drift stats for logging.
        for obs in observations:
            self.detector.update(theta=theta, model_prob_fn=obs.model_prob_fn, outcome=obs.outcome, weight=obs.weight)

        res = self.detector.score_test()

        # Always log the score test result
        self.store.append_event(
            {
                "event": "drift_score_test",
                "model_name": self.model_name,
                "champion_version_id": champ.version_id,
                "phase": phase,
                "n_obs_champion": champ.n_observations,
                "n_obs_batch": len(observations),
                "T": res.T,
                "threshold": res.threshold,
                "drift_detected": res.drift_detected,
                "z_scores": res.z_scores,
            }
        )

        if phase == 1:
            # No changes.
            return RecalibrationOutput(
                phase=phase,
                drift_detected=res.drift_detected,
                created_challenger_id=None,
                auto_promoted=False,
                notes="phase1_log_only",
            )

        if not res.drift_detected:
            return RecalibrationOutput(
                phase=phase,
                drift_detected=False,
                created_challenger_id=None,
                auto_promoted=False,
                notes="no_drift",
            )

        # Suggested delta = I^{-1} G (from detector)
        suggestion = list(res.suggestion)
        applied = [self.application_rate * v for v in suggestion]
        applied = clamp_delta(applied, bounds)
        theta_new = [theta[i] + applied[i] for i in range(len(theta))]

        # Keep covariance same for now (the detector is about drift, not full posterior).
        # A future enhancement can re-run a proper posterior update here.
        challenger = self.store.create_challenger(
            model_name=self.model_name,
            parent=champ,
            specs=self.specs,
            theta_mu=theta_new,
            theta_cov=champ.theta_cov,
            created_by=created_by,
            reason="drift_suggestion_applied",
            n_observations=champ.n_observations + len(observations),
            phase=phase,
        )

        auto_promoted = False
        if phase == 3:
            self.store.promote_challenger(self.model_name, challenger.version_id, reason="phase3_auto_promote")
            auto_promoted = True

        return RecalibrationOutput(
            phase=phase,
            drift_detected=True,
            created_challenger_id=challenger.version_id,
            auto_promoted=auto_promoted,
            notes="challenger_created" + ("_auto_promoted" if auto_promoted else ""),
        )
