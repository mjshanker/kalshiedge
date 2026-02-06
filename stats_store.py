"""Persistent per-bucket statistics store.

We keep light-weight calibration statistics per *scenario bucket*:
- bias_ewma: EWMA of (p_model - outcome)
- var_ewma: EWMA of squared error (variance proxy)
- skill_ewma: EWMA of -(Brier score), i.e. higher is better

These are used by the confidence engine with shrinkage to priors.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Dict


@dataclass
class BucketStats:
    n: int = 0
    bias_ewma: float = 0.0
    var_ewma: float = 0.01
    skill_ewma: float = 0.0
    last_update: str = ""


class StatsStore:
    """Load/save and update per-bucket EWMA stats."""

    def __init__(self, path: str = "data/bucket_stats.json", lam: float = 0.97):
        self.path = path
        self.lam = float(lam)
        self._stats: Dict[str, BucketStats] = {}
        self._load()

    def _now_iso(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def _load(self) -> None:
        if not self.path:
            return
        if not os.path.exists(self.path):
            self._stats = {}
            return
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            out: Dict[str, BucketStats] = {}
            for k, v in (raw or {}).items():
                if isinstance(v, dict):
                    out[k] = BucketStats(**v)
            self._stats = out
        except Exception:
            # Corrupt file shouldn't crash the bot; start fresh.
            self._stats = {}

    def save(self) -> None:
        if not self.path:
            return
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        payload = {k: asdict(v) for k, v in self._stats.items()}
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
        os.replace(tmp, self.path)

    def get(self, bucket: str) -> BucketStats:
        if bucket not in self._stats:
            self._stats[bucket] = BucketStats()
        return self._stats[bucket]

    def set(self, bucket: str, stats: BucketStats) -> None:
        self._stats[bucket] = stats

    def update(self, bucket: str, p_model: float, outcome: float) -> BucketStats:
        """Update stats for a bucket.

        Args:
            bucket: bucket key
            p_model: predicted probability in [0, 1]
            outcome: realized outcome 0/1 (can be float)
        """
        bs = self.get(bucket)
        p = float(p_model)
        y = float(outcome)
        err = p - y
        lam = self.lam

        bs.n = int(bs.n) + 1
        bs.bias_ewma = lam * float(bs.bias_ewma) + (1.0 - lam) * err

        # EWMA of squared error (acts like MSE proxy; always non-negative)
        bs.var_ewma = lam * float(bs.var_ewma) + (1.0 - lam) * (err * err)

        # Skill as negative Brier (larger is better)
        brier = (p - y) ** 2
        bs.skill_ewma = lam * float(bs.skill_ewma) + (1.0 - lam) * (-brier)

        bs.last_update = self._now_iso()
        self.save()
        return bs
