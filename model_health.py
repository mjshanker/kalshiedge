"""model_health.py

Sprint 19: Model Health & Market Regime Tracker

This module tracks persistent *model quality* by comparing the model's
probabilistic forecast to the market-implied forecast using a proper scoring
rule (log score).

Key framing (anti-gambler's-fallacy):
- Each event remains independent.
- We do NOT update game probabilities based on recent outcomes.
- We DO measure whether our *tool* (model) is beating the market over time
  (cumulative evidence).

Spec highlights:
- advantage = log_score(model) - log_score(market)
- Maintain global/per-sport/per-bucket EWMA stats (lambda=0.97)
- Provide standardized skill z-scores (positive => beating market)
- Detect broken model via cumulative advantage threshold
"""

from __future__ import annotations

import json
import math
import os
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Deque, Dict, Optional


def _clamp_prob(p: float, eps: float = 1e-9) -> float:
    p = float(p)
    if p != p:  # NaN
        return 0.5
    return min(1.0 - eps, max(eps, p))


@dataclass
class EWMAStats:
    """EWMA mean/variance tracker for a scalar stream.

    We use this to standardize advantages into a z-score.

    Notes:
      - var_ewma is EWMA of squared deviation from the *previous* mean.
      - This is a pragmatic variance proxy suitable for online diagnostics.
    """

    n: int = 0
    mean_ewma: float = 0.0
    var_ewma: float = 1.0
    last_update: str = ""

    def update(self, x: float, lam: float) -> None:
        x = float(x)
        lam = float(lam)

        prev_mean = float(self.mean_ewma)
        self.n = int(self.n) + 1
        self.mean_ewma = lam * prev_mean + (1.0 - lam) * x

        # EWMA variance proxy
        dev = x - prev_mean
        self.var_ewma = lam * float(self.var_ewma) + (1.0 - lam) * (dev * dev)
        self.last_update = datetime.now(timezone.utc).isoformat()

    @property
    def std_ewma(self) -> float:
        return math.sqrt(max(1e-12, float(self.var_ewma)))

    @property
    def z(self) -> float:
        # standardized mean advantage
        return float(self.mean_ewma) / self.std_ewma


@dataclass
class ModelHealthStats:
    # Given by spec (Part 1)
    n_resolved: int = 0
    cumulative_log_score_advantage: float = 0.0  # Model - market log score
    recent_advantages: Deque[float] = field(default_factory=lambda: deque(maxlen=50))
    sport_stats: Dict[str, EWMAStats] = field(default_factory=dict)  # sport -> EWMAStats
    bucket_stats: Dict[str, EWMAStats] = field(default_factory=dict)  # bucket -> EWMAStats

    # Global EWMA (not in snippet, but required by spec: "update global")
    global_stats: EWMAStats = field(default_factory=EWMAStats)

    def to_dict(self) -> dict:
        return {
            "n_resolved": self.n_resolved,
            "cumulative_log_score_advantage": self.cumulative_log_score_advantage,
            "recent_advantages": list(self.recent_advantages),
            "sport_stats": {k: asdict(v) for k, v in self.sport_stats.items()},
            "bucket_stats": {k: asdict(v) for k, v in self.bucket_stats.items()},
            "global_stats": asdict(self.global_stats),
        }

    @classmethod
    def from_dict(cls, raw: dict, recent_maxlen: int = 50) -> "ModelHealthStats":
        raw = raw or {}

        out = cls()
        out.n_resolved = int(raw.get("n_resolved", 0) or 0)
        out.cumulative_log_score_advantage = float(
            raw.get("cumulative_log_score_advantage", 0.0) or 0.0
        )

        out.recent_advantages = deque(
            [float(x) for x in (raw.get("recent_advantages") or [])],
            maxlen=recent_maxlen,
        )

        out.sport_stats = {}
        for k, v in (raw.get("sport_stats") or {}).items():
            if isinstance(v, dict):
                out.sport_stats[str(k)] = EWMAStats(**v)

        out.bucket_stats = {}
        for k, v in (raw.get("bucket_stats") or {}).items():
            if isinstance(v, dict):
                out.bucket_stats[str(k)] = EWMAStats(**v)

        gs = raw.get("global_stats")
        if isinstance(gs, dict):
            out.global_stats = EWMAStats(**gs)
        else:
            out.global_stats = EWMAStats()

        return out


class ModelHealthTracker:
    def __init__(
        self,
        path: str = "data/model_health.json",
        lam: float = 0.97,
        recent_window: int = 50,
        eps: float = 1e-9,
    ):
        self.path = path
        self.lam = float(lam)
        self.recent_window = int(recent_window)
        self.eps = float(eps)

        self.stats = self._load()
        if self.stats.recent_advantages.maxlen != self.recent_window:
            self.stats.recent_advantages = deque(
                list(self.stats.recent_advantages), maxlen=self.recent_window
            )

    # ----------------------- scoring -----------------------

    def log_score(self, prob: float, outcome: float) -> float:
        """Proper scoring rule (Bernoulli log score)."""
        p = _clamp_prob(prob, eps=self.eps)
        y = 1.0 if float(outcome) >= 0.5 else 0.0
        return y * math.log(p) + (1.0 - y) * math.log(1.0 - p)

    # ----------------------- persistence -----------------------

    def _load(self) -> ModelHealthStats:
        if not self.path or not os.path.exists(self.path):
            return ModelHealthStats(recent_advantages=deque(maxlen=self.recent_window))
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            return ModelHealthStats.from_dict(raw, recent_maxlen=self.recent_window)
        except Exception:
            # Corrupt file shouldn't crash the bot; start fresh.
            return ModelHealthStats(recent_advantages=deque(maxlen=self.recent_window))

    def save(self) -> None:
        if not self.path:
            return
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.stats.to_dict(), f, indent=2, sort_keys=True)
        os.replace(tmp, self.path)

    # ----------------------- core API -----------------------

    def record_outcome(
        self,
        model_prob: float,
        market_mid: float,
        outcome: float,
        sport: str,
        bucket: str,
    ) -> float:
        """Record a resolved event and update trackers.

        Args:
            model_prob: model probability in [0,1]
            market_mid: market mid probability in [0,1]
            outcome: realized outcome 0/1 (or bool)
            sport: sport key
            bucket: scenario bucket

        Returns:
            advantage (model - market) log score
        """
        sport = (sport or "unknown").lower()
        bucket = bucket or "unknown"

        adv = self.log_score(model_prob, outcome) - self.log_score(market_mid, outcome)

        self.stats.n_resolved += 1
        self.stats.cumulative_log_score_advantage += float(adv)
        self.stats.recent_advantages.append(float(adv))

        # Global
        self.stats.global_stats.update(adv, lam=self.lam)

        # Per sport
        if sport not in self.stats.sport_stats:
            self.stats.sport_stats[sport] = EWMAStats()
        self.stats.sport_stats[sport].update(adv, lam=self.lam)

        # Per bucket
        if bucket not in self.stats.bucket_stats:
            self.stats.bucket_stats[bucket] = EWMAStats()
        self.stats.bucket_stats[bucket].update(adv, lam=self.lam)

        self.save()
        return float(adv)

    def get_skill_z(self, scope: str = "global", sport: Optional[str] = None, bucket: Optional[str] = None) -> float:
        """Standardized skill score: positive => model beating market."""
        scope = (scope or "global").lower()

        if scope == "global":
            return float(self.stats.global_stats.z)

        if scope == "sport":
            if not sport:
                return float(self.stats.global_stats.z)
            st = self.stats.sport_stats.get(str(sport).lower())
            return float(st.z) if st else 0.0

        if scope == "bucket":
            if not bucket:
                return float(self.stats.global_stats.z)
            bt = self.stats.bucket_stats.get(str(bucket))
            return float(bt.z) if bt else 0.0

        # fallback
        return float(self.stats.global_stats.z)

    def is_model_broken(self, threshold: float = -3.0) -> bool:
        """Heuristic "broken model" detector.

        Previous versions compared *cumulative* log-score advantage against a
        fixed threshold. Cumulative advantage scales with the number of settled
        events, so a mildly-negative average edge will eventually cross any
        fixed threshold and permanently pause long-running services.

        We instead gate on the global EWMA z-score once we have enough resolved
        outcomes to be meaningful.
        """

        # Threshold is interpreted as a z-score cutoff (e.g. -3.0 = very broken).
        z_threshold = float(threshold)

        # Require enough resolved outcomes before declaring "broken".
        # This avoids noisy warmup behavior.
        min_n = 200
        try:
            n = int(getattr(self.stats.global_stats, "n", 0) or 0)
            z = float(self.stats.global_stats.z)
        except Exception:
            return False

        if n < min_n:
            return False

        return z < z_threshold

    # ----------------------- helpers -----------------------

    def update_from_prediction(self, pred: dict, bucket: Optional[str] = None) -> Optional[float]:
        """Convenience: update from predictions_log row.

        Expects a settled prediction with:
          - outcome (True=home won)
          - model_prob
          - kalshi_ask / kalshi_bid (used to compute mid)
        """
        if not pred or not pred.get("settled"):
            return None
        outcome = pred.get("outcome")
        if outcome is None:
            return None

        sport = pred.get("sport", "unknown")
        model_prob = float(pred.get("model_prob", 0.5) or 0.5)

        ask = pred.get("kalshi_ask")
        bid = pred.get("kalshi_bid")
        if ask is None and bid is None:
            market_mid = 0.5
        elif ask is None:
            market_mid = float(bid)
        elif bid is None:
            market_mid = float(ask)
        else:
            market_mid = 0.5 * (float(ask) + float(bid))

        if bucket is None:
            bucket = pred.get("bucket") or "unknown"

        return self.record_outcome(
            model_prob=model_prob,
            market_mid=market_mid,
            outcome=1.0 if bool(outcome) else 0.0,
            sport=sport,
            bucket=str(bucket),
        )

    def summary(self) -> dict:
        return {
            "n_resolved": self.stats.n_resolved,
            "cumulative_advantage": self.stats.cumulative_log_score_advantage,
            "skill_z_global": self.get_skill_z("global"),
            "recent_mean_advantage": (sum(self.stats.recent_advantages) / len(self.stats.recent_advantages))
            if self.stats.recent_advantages
            else 0.0,
        }
