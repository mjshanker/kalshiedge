"""confidence_grader.py

Sprint 24 — Confidence Gradation

This module replaces the legacy single-formula confidence score with an
interpretable, factor-based grade.

Score: 0–100 across five factors:
  - Edge magnitude (0–25)
  - Calibration (0–25)
  - Polymarket validation (0–20)
  - Market quality (0–15)
  - Timing (0–15)

It is designed to be dependency-light and to degrade gracefully when the
CalibrationTracker is not available.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Optional, Tuple

from poly_validator import PolyValidator

# Sprint 33: auto-calibration (optional)
try:
    from auto_calibrator import AutoCalibrator
except Exception:  # pragma: no cover
    AutoCalibrator = None  # type: ignore


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(x)))


class AlertTier(str, Enum):
    TIER_1 = "TIER_1"  # 80-100
    TIER_2 = "TIER_2"  # 60-79
    TIER_3 = "TIER_3"  # 40-59
    SKIP = "SKIP"      # 0-39

    @staticmethod
    def from_score(score: float) -> "AlertTier":
        s = float(score)
        if s >= 80:
            return AlertTier.TIER_1
        if s >= 60:
            return AlertTier.TIER_2
        if s >= 40:
            return AlertTier.TIER_3
        return AlertTier.SKIP


TIER_EMOJI: Dict[AlertTier, str] = {
    AlertTier.TIER_1: "🟢",
    AlertTier.TIER_2: "🟡",
    AlertTier.TIER_3: "🟠",
    AlertTier.SKIP: "⚫",
}


@dataclass(frozen=True)
class ConfidenceFactors:
    edge_magnitude: float
    calibration: float
    poly_validation: float
    market_quality: float
    timing: float

    @property
    def total(self) -> float:
        return float(self.edge_magnitude + self.calibration + self.poly_validation + self.market_quality + self.timing)

    def as_dict(self) -> Dict[str, float]:
        return {
            "edge_magnitude": float(self.edge_magnitude),
            "calibration": float(self.calibration),
            "poly_validation": float(self.poly_validation),
            "market_quality": float(self.market_quality),
            "timing": float(self.timing),
            "total": float(self.total),
        }


@dataclass(frozen=True)
class ConfidenceResult:
    score: int
    tier: AlertTier
    factors: ConfidenceFactors
    notes: Tuple[str, ...] = ()

    @property
    def emoji(self) -> str:
        return TIER_EMOJI.get(self.tier, "🎯")


class ConfidenceGrader:
    """Factor-based confidence grading.

    Intended inputs:
      - edge_pct: edge as percent (e.g., 8.0 for 8%)
      - p_model: model probability for the recommended side
      - p_market: market ask price for the recommended side
      - poly_prob: polymarket implied prob for the same side (optional)
      - volume: Kalshi volume (best effort)
      - spread: ask-bid (for the recommended side)
      - seconds_to_close: time until market close

    Calibration:
      - If a CalibrationTracker (Sprint 23) is provided and exposes
        get_context_stats(key), we will use accuracy (correct/n) to score.
      - If not available, calibration factor returns a neutral mid score.
    """

    def __init__(
        self,
        calibration_tracker: Optional[Any] = None,
        poly_validator: Optional[PolyValidator] = None,
        auto_calibrator: Optional[Any] = None,
    ):
        self.calibration_tracker = calibration_tracker
        self.poly_validator = poly_validator or PolyValidator()
        # AutoCalibrator is optional and must not break older flows.
        if auto_calibrator is not None:
            self.auto_calibrator = auto_calibrator
        else:
            self.auto_calibrator = AutoCalibrator() if AutoCalibrator is not None else None

    # -----------------
    # Factor scoring
    # -----------------

    def score_edge_magnitude(self, edge_pct: float) -> Tuple[float, str]:
        """0–25 with diminishing returns.

        Targets:
          - 8% -> 10 pts
          - 12% -> 18 pts
          - 15%+ -> 22–25 pts
        """
        e = float(edge_pct or 0.0)
        if e <= 0.0:
            return 0.0, "no_edge"

        # Piecewise curve with diminishing returns.
        if e < 4.0:
            pts = 5.0 * (e / 4.0)  # 0->0, 4->5
        elif e < 8.0:
            pts = 5.0 + (e - 4.0) * (5.0 / 4.0)  # 4->5, 8->10
        elif e < 12.0:
            pts = 10.0 + (e - 8.0) * (8.0 / 4.0)  # 8->10, 12->18
        elif e < 15.0:
            pts = 18.0 + (e - 12.0) * (4.0 / 3.0)  # 12->18, 15->22
        else:
            pts = 22.0 + 0.5 * (e - 15.0)  # slow tail

        pts = _clamp(pts, 0.0, 25.0)
        return float(pts), f"edge_pct={e:.1f}"

    def score_calibration(self, *, sport: str, context_key: Optional[Any] = None) -> Tuple[float, str]:
        """0–25 from historical accuracy.

        Spec:
          - >=70% accuracy -> 20–25 pts
          - 50–70% -> 10–20 pts
          - <50% -> penalty

        We shrink toward a neutral mid score for small sample sizes.
        """
        neutral = 15.0

        tr = self.calibration_tracker
        if tr is None or context_key is None:
            return neutral, "no_calibration_tracker"

        # Best-effort: use CalibrationTracker.get_context_stats(key)
        try:
            st = tr.get_context_stats(context_key)
        except Exception:
            st = None

        if not st:
            return neutral, "no_calibration_stats"

        n = float(st.get("n", 0) or 0)
        correct = float(st.get("correct", 0) or 0)
        acc = (correct / n) if n > 0 else None

        if acc is None:
            return neutral, "calibration_acc_na"

        # Raw score from accuracy
        if acc >= 0.70:
            raw = 20.0 + 5.0 * _clamp((acc - 0.70) / 0.15, 0.0, 1.0)  # 0.85 -> 25
        elif acc >= 0.50:
            raw = 10.0 + 10.0 * ((acc - 0.50) / 0.20)  # 0.70 -> 20
        else:
            raw = 10.0 * _clamp((acc - 0.30) / 0.20, 0.0, 1.0)  # 0.30 -> 0, 0.50 -> 10

        # Shrink to neutral when n small.
        w = _clamp(n / 30.0, 0.0, 1.0)
        pts = neutral + w * (raw - neutral)
        pts = _clamp(pts, 0.0, 25.0)

        return float(pts), f"acc={acc:.2f},n={int(n)}"

    def score_poly_validation(self, *, p_model: float, p_market: float, poly_prob: Optional[float]) -> Tuple[float, str]:
        """0–20 based on Polymarket agreement.

        Sprint 26 spec:
          Agreement levels -> base adjustment:
            - STRONG_AGREE: 1.4x
            - MODERATE_AGREE: 1.2x
            - POLY_NEUTRAL / NO_POLY_DATA: 1.0x
            - DISAGREE: 0.6x

          We then blend 70% base adjustment with 30% adjustment implied by
          historical accuracy for that agreement level.

        Finally we convert the (blended) adjustment multiplier into points:
          - 1.4 -> 18 pts
          - 1.0 -> 10 pts
          - 0.6 -> 4 pts
        """

        res = self.poly_validator.validate(p_model=float(p_model), p_market=float(p_market), poly_prob=poly_prob)
        pts = PolyValidator.adjustment_to_score(res.blended_adjustment)
        pts = _clamp(pts, 0.0, 20.0)
        note = f"{res.agreement_level.value},adj={res.blended_adjustment:.3f},base={res.base_adjustment:.1f},acc={res.historical_accuracy:.2f}"
        return float(pts), note

    def score_market_quality(self, *, volume: float, spread: float) -> Tuple[float, str]:
        """0–15: volume (0–8) + spread (0–7)."""
        v = max(0.0, float(volume or 0.0))
        s = max(0.0, float(spread or 0.0))

        # Volume score (0-8)
        if v >= 10000:
            v_pts = 8.0
        elif v >= 5000:
            v_pts = 6.0
        elif v >= 2000:
            v_pts = 4.0
        elif v >= 500:
            v_pts = 2.0
        else:
            v_pts = 0.0

        # Spread score (0-7) -- tighter spread is better
        if s <= 0.01:
            s_pts = 7.0
        elif s <= 0.02:
            s_pts = 6.0
        elif s <= 0.04:
            s_pts = 4.0
        elif s <= 0.06:
            s_pts = 2.0
        else:
            s_pts = 0.0

        pts = _clamp(v_pts + s_pts, 0.0, 15.0)
        return float(pts), f"vol={int(v)},spread={s:.3f}"

    def score_timing(self, *, seconds_to_close: float) -> Tuple[float, str]:
        """0–15 based on time-to-close.

        Spec:
          - crunch time (<2min) = 15pts
          - early game = 7pts
        """
        t = max(0.0, float(seconds_to_close or 0.0))
        if t < 120:
            return 15.0, "crunch_under2m"
        if t < 300:
            return 12.0, "late_under5m"
        if t < 900:
            return 9.0, "mid_under15m"
        return 7.0, "early"

    # -----------------
    # Overall grading
    # -----------------

    def grade(
        self,
        *,
        sport: str,
        edge_pct: float,
        p_model: float,
        p_market: float,
        ask: float,
        bid: float,
        volume: float,
        seconds_to_close: float,
        poly_prob: Optional[float] = None,
        calibration_context_key: Optional[Any] = None,
    ) -> ConfidenceResult:
        spread = max(0.0, float(ask) - float(bid))

        # Sprint 33: apply auto-calibration adjustment to p_model (best-effort).
        p_used = float(p_model)
        ac_note = None
        try:
            if self.auto_calibrator is not None and calibration_context_key is not None:
                p_used, info = self.auto_calibrator.adjust_probability(
                    context_key=str(getattr(calibration_context_key, "to_str", lambda: calibration_context_key)()),
                    p_model=float(p_model),
                )
                ac_note = f"auto_cal:f={info.get('factor'):.3f},n={int(info.get('n') or 0)}"
        except Exception:
            p_used = float(p_model)

        edge_pts, edge_note = self.score_edge_magnitude(edge_pct)
        cal_pts, cal_note = self.score_calibration(sport=str(sport or "unknown"), context_key=calibration_context_key)
        poly_pts, poly_note = self.score_poly_validation(p_model=float(p_used), p_market=float(p_market), poly_prob=poly_prob)
        mq_pts, mq_note = self.score_market_quality(volume=float(volume), spread=float(spread))
        t_pts, t_note = self.score_timing(seconds_to_close=float(seconds_to_close))

        factors = ConfidenceFactors(
            edge_magnitude=edge_pts,
            calibration=cal_pts,
            poly_validation=poly_pts,
            market_quality=mq_pts,
            timing=t_pts,
        )

        score = int(round(_clamp(factors.total, 0.0, 100.0)))
        tier = AlertTier.from_score(score)

        notes = [edge_note, cal_note, poly_note, mq_note, t_note]
        if ac_note:
            notes.append(ac_note)
        return ConfidenceResult(score=score, tier=tier, factors=factors, notes=tuple(notes))
