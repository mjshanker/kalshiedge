"""poly_validator.py

Sprint 26 — Polymarket validation as signal.

We treat Polymarket as an *external* signal that can validate (or contradict)
our model's edge against Kalshi.

Core ideas:
- Classify agreement between model vs Kalshi and Poly vs Kalshi.
- Translate agreement level to a base confidence adjustment multiplier.
- Track historical accuracy per agreement level.
- Blend 70% base adjustment with 30% adjustment implied by historical accuracy.

History file schema (data/poly_validation_history.json):
{
  "levels": {
    "STRONG_AGREE": {"n": 0, "correct": 0},
    ...
  },
  "pending": {
    "<prediction_id>": {"agreement_level": "STRONG_AGREE", "ts": "..."}
  }
}

"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Dict, Optional

logger = logging.getLogger(__name__)


class AgreementLevel(str, Enum):
    STRONG_AGREE = "STRONG_AGREE"
    MODERATE_AGREE = "MODERATE_AGREE"
    POLY_NEUTRAL = "POLY_NEUTRAL"
    DISAGREE = "DISAGREE"
    NO_POLY_DATA = "NO_POLY_DATA"


@dataclass(frozen=True)
class ValidationResult:
    agreement_level: AgreementLevel
    base_adjustment: float
    historical_accuracy: float
    blended_adjustment: float
    note: str


class PolyValidator:
    """Validate model edge against Polymarket and track historical outcomes."""

    DEFAULT_HISTORY_PATH = Path(__file__).parent / "data" / "poly_validation_history.json"

    # Thresholds (probability points)
    EDGE_MIN = 0.01          # minimum edge to count as a directional view
    STRONG_EDGE_MIN = 0.05   # 5%+ edge threshold for strong agreement
    POLY_NEUTRAL_MAX = 0.01  # poly within 1% of Kalshi treated as neutral

    BASE_ADJUSTMENTS: Dict[AgreementLevel, float] = {
        AgreementLevel.STRONG_AGREE: 1.4,
        AgreementLevel.MODERATE_AGREE: 1.2,
        AgreementLevel.POLY_NEUTRAL: 1.0,
        AgreementLevel.DISAGREE: 0.6,
        AgreementLevel.NO_POLY_DATA: 1.0,
    }

    def __init__(self, history_path: Optional[str | os.PathLike[str]] = None):
        self.history_path = Path(history_path) if history_path else self.DEFAULT_HISTORY_PATH
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        self._history = self._load_history()

    # -----------------
    # Public API
    # -----------------

    def validate(self, *, p_model: float, p_market: float, poly_prob: Optional[float]) -> ValidationResult:
        """Classify agreement and return adjustment multipliers.

        Args:
            p_model: model probability for the recommended side.
            p_market: Kalshi ask probability for the recommended side.
            poly_prob: Polymarket implied probability for the same side.
        """

        pm = float(p_model)
        mk = float(p_market)

        if poly_prob is None:
            level = AgreementLevel.NO_POLY_DATA
            base_adj = self.BASE_ADJUSTMENTS[level]
            acc = self._get_level_accuracy(level)
            blended = self._blend_adjustment(base_adj, acc)
            return ValidationResult(level, base_adj, acc, blended, "poly_na")

        pp = float(poly_prob)
        model_edge = pm - mk
        poly_edge = pp - mk

        # Poly neutral: it doesn't meaningfully disagree or agree with the market.
        if abs(poly_edge) < self.POLY_NEUTRAL_MAX:
            level = AgreementLevel.POLY_NEUTRAL
        else:
            # If model doesn't have a directional view, poly cannot validate.
            if abs(model_edge) < self.EDGE_MIN:
                level = AgreementLevel.POLY_NEUTRAL
            else:
                same_direction = (model_edge * poly_edge) > 0
                if not same_direction:
                    level = AgreementLevel.DISAGREE
                else:
                    if abs(model_edge) >= self.STRONG_EDGE_MIN and abs(poly_edge) >= self.STRONG_EDGE_MIN:
                        level = AgreementLevel.STRONG_AGREE
                    else:
                        # Both directional but at least one is < 5% edge.
                        level = AgreementLevel.MODERATE_AGREE

        base_adj = float(self.BASE_ADJUSTMENTS[level])
        acc = self._get_level_accuracy(level)
        blended = self._blend_adjustment(base_adj, acc)

        note = f"lvl={level.value},model_edge={model_edge:+.3f},poly_edge={poly_edge:+.3f},acc={acc:.2f},adj={blended:.3f}"
        return ValidationResult(level, base_adj, acc, blended, note)

    def log_validation(
        self,
        *,
        prediction_id: str,
        agreement_level: AgreementLevel,
        ts: Optional[str] = None,
    ) -> None:
        """Record that a prediction was made with a given agreement level.

        We keep a 'pending' entry keyed by prediction_id, then resolve it
        to update historical accuracy when the outcome is known.
        """

        if not prediction_id:
            return

        self._history.setdefault("pending", {})
        self._history["pending"][str(prediction_id)] = {
            "agreement_level": str(agreement_level.value),
            "ts": ts,
        }
        self._save_history()

    def resolve_validation(
        self,
        *,
        prediction_id: str,
        actual_correct: bool,
        agreement_level: Optional[str | AgreementLevel] = None,
    ) -> bool:
        """Resolve a previously logged validation and update history.

        Returns True if history was updated.
        """

        pid = str(prediction_id or "")
        if not pid:
            return False

        pending = self._history.get("pending", {}) or {}
        entry = pending.get(pid)

        lvl_val: Optional[str] = None
        if entry:
            lvl_val = entry.get("agreement_level")
        elif agreement_level is not None:
            lvl_val = agreement_level.value if isinstance(agreement_level, AgreementLevel) else str(agreement_level)

        if not lvl_val:
            return False

        try:
            lvl = AgreementLevel(str(lvl_val))
        except Exception:
            return False

        self._history.setdefault("levels", {})
        self._history["levels"].setdefault(lvl.value, {"n": 0, "correct": 0})

        self._history["levels"][lvl.value]["n"] = int(self._history["levels"][lvl.value].get("n", 0) or 0) + 1
        if bool(actual_correct):
            self._history["levels"][lvl.value]["correct"] = int(self._history["levels"][lvl.value].get("correct", 0) or 0) + 1

        # Remove pending entry if present.
        if pid in pending:
            try:
                del pending[pid]
            except Exception:
                pass
        self._history["pending"] = pending

        self._save_history()
        return True

    # -----------------
    # Internals
    # -----------------

    def _history_skeleton(self) -> dict:
        return {
            "levels": {lvl.value: {"n": 0, "correct": 0} for lvl in AgreementLevel},
            "pending": {},
        }

    def _load_history(self) -> dict:
        if not self.history_path.exists():
            return self._history_skeleton()

        try:
            with open(self.history_path, "r") as f:
                data = json.load(f)
        except Exception:
            data = {}

        # Normalize / backfill missing keys.
        sk = self._history_skeleton()
        levels = data.get("levels") if isinstance(data, dict) else None
        pending = data.get("pending") if isinstance(data, dict) else None

        out = {
            "levels": sk["levels"],
            "pending": {},
        }

        if isinstance(levels, dict):
            for k, v in levels.items():
                if k in out["levels"] and isinstance(v, dict):
                    out["levels"][k]["n"] = int(v.get("n", 0) or 0)
                    out["levels"][k]["correct"] = int(v.get("correct", 0) or 0)

        if isinstance(pending, dict):
            out["pending"] = pending

        return out

    def _save_history(self) -> None:
        tmp = self.history_path.with_suffix(self.history_path.suffix + ".tmp")
        try:
            with open(tmp, "w") as f:
                json.dump(self._history, f, indent=2, sort_keys=True)
            tmp.replace(self.history_path)
        except Exception as e:
            logger.warning(f"Failed saving poly validation history: {e}")
            try:
                if tmp.exists():
                    tmp.unlink()
            except Exception:
                pass

    def _get_level_accuracy(self, level: AgreementLevel) -> float:
        st = (self._history.get("levels", {}) or {}).get(level.value) or {}
        n = float(st.get("n", 0) or 0)
        correct = float(st.get("correct", 0) or 0)
        if n <= 0:
            return 0.50
        return max(0.0, min(1.0, correct / n))

    @staticmethod
    def _accuracy_to_adjustment(acc: float) -> float:
        """Map accuracy (0..1) to adjustment multiplier (0.6..1.4)."""
        a = max(0.0, min(1.0, float(acc)))
        return 0.6 + 0.8 * a

    def _blend_adjustment(self, base_adjustment: float, historical_accuracy: float) -> float:
        base = float(base_adjustment)
        hist_adj = self._accuracy_to_adjustment(historical_accuracy)
        blended = 0.70 * base + 0.30 * hist_adj
        return float(blended)

    @staticmethod
    def adjustment_to_score(adjustment: float) -> float:
        """Convert adjustment multiplier to 0–20 factor points.

        Spec anchors:
          - 1.4 -> 18
          - 1.0 -> 10
          - 0.6 -> 4

        We use piecewise-linear interpolation between the anchor points.
        """

        a = float(adjustment)
        if a <= 0.6:
            return 4.0
        if a >= 1.4:
            return 18.0
        if a <= 1.0:
            # (0.6,4) to (1.0,10)
            return 4.0 + (a - 0.6) * (6.0 / 0.4)
        # (1.0,10) to (1.4,18)
        return 10.0 + (a - 1.0) * (8.0 / 0.4)
