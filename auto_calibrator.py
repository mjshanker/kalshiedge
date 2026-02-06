"""auto_calibrator.py

Sprint 33 — AUTO-CALIBRATION

Maintains persistent calibration buckets and provides an adjustment that can be
applied to model probabilities at scoring time.

Core concepts:
  - bucket_id: context_key + probability-bin (e.g. 0.55)
  - bucket stats: n, successes, brier_sum, recent_outcomes
  - adjustment: observed_rate / p_bin_center (clamped)

This module is intentionally dependency-light (stdlib only).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from calibration_math import bayes_smooth_rate, brier_score, clamp, detect_drift


DATA_DIR = Path(__file__).parent / "data"
DEFAULT_AUTO_CAL_PATH = DATA_DIR / "auto_calibration.json"


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True))
    tmp.replace(path)


def _p_to_bin_center(p: float, *, bin_size: float = 0.05) -> float:
    bs = float(bin_size)
    if bs <= 0:
        bs = 0.05
    pp = clamp(float(p), 0.0, 1.0)
    # put into [0,1] with centers at bs/2, 3bs/2, ...
    idx = int(pp / bs)
    center = (idx * bs) + (bs / 2.0)
    return float(clamp(center, bs / 2.0, 1.0 - bs / 2.0))


def bucket_id_for(*, context_key: str, p_model: float, bin_size: float = 0.05) -> str:
    """Build a stable bucket_id compatible with CalibrationTracker context_key."""

    c = str(context_key or "unknown")
    center = _p_to_bin_center(float(p_model), bin_size=float(bin_size))
    return f"{c}|pbin={center:.2f}"


@dataclass(frozen=True)
class AutoCalAdjustment:
    adjusted_p: float
    factor: float
    observed_rate: Optional[float]
    bucket_id: str
    n: int
    drifted: bool

    def as_dict(self) -> Dict[str, Any]:
        return {
            "adjusted_p": float(self.adjusted_p),
            "factor": float(self.factor),
            "observed_rate": float(self.observed_rate) if self.observed_rate is not None else None,
            "bucket_id": str(self.bucket_id),
            "n": int(self.n),
            "drifted": bool(self.drifted),
        }


class AutoCalibrator:
    def __init__(
        self,
        *,
        path: Path = DEFAULT_AUTO_CAL_PATH,
        bin_size: float = 0.05,
        alpha: float = 2.0,
        beta: float = 2.0,
        min_samples: int = 30,
        max_recent: int = 50,
    ):
        self.path = Path(path)
        self.bin_size = float(bin_size)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.min_samples = int(min_samples)
        self.max_recent = int(max_recent)

        self._data: Dict[str, Any] = self._load()

    def _load(self) -> Dict[str, Any]:
        try:
            if not self.path.exists():
                return {"version": 1, "buckets": {}, "last_ts": None}
            return json.loads(self.path.read_text())
        except Exception:
            return {"version": 1, "buckets": {}, "last_ts": None}

    def _save(self) -> None:
        self._data["last_ts"] = _utcnow_iso()
        _atomic_write_json(self.path, self._data)

    # -----------------
    # Public API
    # -----------------

    def record_outcome(
        self,
        *,
        prediction_id: str,
        context_key: str,
        p_model: float,
        actual: bool,
        ts: Optional[str] = None,
    ) -> str:
        """Record a resolved outcome into the appropriate bucket.

        Args:
            prediction_id: used for idempotence
            context_key: CalibrationTracker ContextKey.to_str() output
            p_model: model probability for the *recommended* side
            actual: True if recommended side won

        Returns:
            bucket_id
        """

        pid = str(prediction_id)
        resolved = self._data.setdefault("resolved_ids", {})
        if pid in resolved:
            return str(resolved[pid].get("bucket_id") or "")

        bucket_id = bucket_id_for(context_key=str(context_key), p_model=float(p_model), bin_size=self.bin_size)

        buckets = self._data.setdefault("buckets", {})
        b = buckets.get(bucket_id) or {
            "n": 0,
            "successes": 0,
            "brier_sum": 0.0,
            "recent": [],
            "created_ts": _utcnow_iso(),
            "last_ts": None,
            "drifted": False,
        }

        y = 1 if bool(actual) else 0
        b["n"] = int(b.get("n", 0) or 0) + 1
        b["successes"] = int(b.get("successes", 0) or 0) + y
        b["brier_sum"] = float(b.get("brier_sum", 0.0) or 0.0) + float(brier_score(float(p_model), float(y)))
        recent = list(b.get("recent") or [])
        recent.append(int(y))
        if len(recent) > self.max_recent:
            recent = recent[-self.max_recent :]
        b["recent"] = recent

        drift = detect_drift(
            recent_outcomes=recent,
            total_successes=float(b["successes"]),
            total_trials=float(b["n"]),
            min_recent=min(20, self.max_recent),
            threshold=0.12,
            alpha=self.alpha,
            beta=self.beta,
        )
        b["drifted"] = bool(drift.drifted)
        b["last_ts"] = str(ts or _utcnow_iso())

        buckets[bucket_id] = b
        resolved[pid] = {"ts": str(ts or _utcnow_iso()), "bucket_id": bucket_id}
        self._save()
        return str(bucket_id)

    def get_adjustment(self, *, context_key: str, p_model: float) -> AutoCalAdjustment:
        bucket_id = bucket_id_for(context_key=str(context_key), p_model=float(p_model), bin_size=self.bin_size)
        b = (self._data.get("buckets", {}) or {}).get(bucket_id)
        base = _p_to_bin_center(float(p_model), bin_size=self.bin_size)

        if not b or int(b.get("n", 0) or 0) <= 0:
            return AutoCalAdjustment(
                adjusted_p=clamp(float(p_model), 0.01, 0.99),
                factor=1.0,
                observed_rate=None,
                bucket_id=bucket_id,
                n=0,
                drifted=False,
            )

        n = int(b.get("n", 0) or 0)
        obs = bayes_smooth_rate(float(b.get("successes", 0) or 0), float(n), alpha=self.alpha, beta=self.beta)

        # Convert observed vs expected to an adjustment factor.
        # Shrink to 1.0 for small sample sizes.
        raw = (float(obs) / float(base)) if base > 0 else 1.0
        raw = clamp(raw, 0.75, 1.25)
        w = clamp(float(n) / float(self.min_samples), 0.0, 1.0)
        factor = 1.0 + w * (raw - 1.0)
        factor = clamp(factor, 0.8, 1.2)

        adjusted = clamp(float(p_model) * float(factor), 0.01, 0.99)
        return AutoCalAdjustment(
            adjusted_p=float(adjusted),
            factor=float(factor),
            observed_rate=float(obs),
            bucket_id=bucket_id,
            n=n,
            drifted=bool(b.get("drifted", False)),
        )

    def adjust_probability(self, *, context_key: str, p_model: float) -> Tuple[float, Dict[str, Any]]:
        adj = self.get_adjustment(context_key=str(context_key), p_model=float(p_model))
        return float(adj.adjusted_p), adj.as_dict()


# Singleton instance
_auto_calibrator: Optional[AutoCalibrator] = None


def get_auto_calibrator() -> AutoCalibrator:
    """Get the global AutoCalibrator instance."""
    global _auto_calibrator
    if _auto_calibrator is None:
        _auto_calibrator = AutoCalibrator()
    return _auto_calibrator
