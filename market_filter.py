"""market_filter.py

Sprint 28 — Market Selection Filter (Modelability)

Purpose: gate markets before running edge detection.

Scoring (0-100):
  - Sport base (0-30): derived from a 0-100 sport score map
  - Market pattern (0-25): blacklist => 0 (and tier BLACKLIST), high-modelability patterns => 25
  - Liquidity (0-20): volume (0-10) + spread (0-10)
  - Historical performance (0-25): win-rate in similar markets (empirical Bayes)

History is stored at: data/market_filter_history.json

This repo uses lightweight, dependency-free components (no pandas/pytest).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class ModelabilityTier(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    BLACKLIST = "BLACKLIST"


@dataclass
class ModelabilityResult:
    tier: ModelabilityTier
    score: int  # 0-100
    factors: Dict[str, Any]
    reasoning: str
    should_trade: bool


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _clamp_int(x: float, lo: int, hi: int) -> int:
    return int(max(lo, min(hi, round(float(x)))))


def _safe_lower(s: Any) -> str:
    return str(s or "").lower()


def _ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


class MarketFilter:
    # Sport “base strength” map (0-100). Converted to 0-30 points.
    SPORT_BASE_0_100: Dict[str, int] = {
        "nba": 85,
        "nfl": 80,
        "cbb": 70,
        "soccer": 65,
        "nhl": 60,
        "tennis": 60,
        "ufc": 50,
        "econ": 55,
    }

    # Patterns
    BLACKLIST_PATTERNS: Tuple[str, ...] = (
        "announcement",
        "release date",
        "earnings",
        "product launch",
        "acquisition",
        "merger",
        "ipo",
        "tweet",
        "press conference",
        "statement",
    )

    HIGH_MODELABILITY_PATTERNS: Tuple[str, ...] = (
        "winner",
        "final score",
        "total points",
        "spread",
        "moneyline",
        "over under",
        "over/under",
        "over-under",
    )

    def __init__(self, history_path: Optional[str] = None):
        self.history_path = history_path or os.path.join("data", "market_filter_history.json")
        self._history: Dict[str, Any] = {}
        self._load_history()

    # -------------------------
    # Persistence
    # -------------------------

    def _load_history(self) -> None:
        try:
            if os.path.exists(self.history_path):
                with open(self.history_path, "r", encoding="utf-8") as f:
                    self._history = json.load(f) or {}
            else:
                self._history = {}
        except Exception:
            self._history = {}

        # Normalize schema
        self._history.setdefault("version", 1)
        self._history.setdefault("blacklist", [])  # list[str] market_id
        self._history.setdefault("outcomes", [])  # list[dict]

    def _save_history(self) -> None:
        _ensure_parent_dir(self.history_path)
        tmp = self.history_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self._history, f, indent=2, sort_keys=True)
        os.replace(tmp, self.history_path)

    # -------------------------
    # Public API
    # -------------------------

    def add_to_blacklist(self, market_id: str, reason: str = "manual") -> None:
        mid = str(market_id or "")
        if not mid:
            return
        bl = self._history.get("blacklist") or []
        if mid not in bl:
            bl.append(mid)
            self._history["blacklist"] = bl
        # also store an audit trail as an outcome-like event
        self._history.setdefault("events", [])
        self._history["events"].append({"ts": _now_iso(), "type": "blacklist_add", "market_id": mid, "reason": reason})
        self._save_history()

    def record_outcome(
        self,
        market_id: str,
        sport: str,
        market_text: str,
        won: bool,
        tier_at_trade: Optional[str] = None,
        score_at_trade: Optional[int] = None,
    ) -> None:
        """Record whether a trade was a win/loss.

        `market_text` is stored to allow later similarity bucketing.
        """
        rec = {
            "ts": _now_iso(),
            "market_id": str(market_id or ""),
            "sport": str(sport or "").lower(),
            "market_text": str(market_text or ""),
            "won": bool(won),
        }
        if tier_at_trade is not None:
            rec["tier_at_trade"] = str(tier_at_trade)
        if score_at_trade is not None:
            rec["score_at_trade"] = int(score_at_trade)

        self._history.setdefault("outcomes", [])
        self._history["outcomes"].append(rec)
        self._save_history()

    def get_stats(self) -> Dict[str, Any]:
        outcomes = self._history.get("outcomes") or []
        total = len(outcomes)
        wins = sum(1 for o in outcomes if o.get("won") is True)
        by_sport: Dict[str, Dict[str, int]] = {}
        for o in outcomes:
            s = str(o.get("sport") or "unknown")
            by_sport.setdefault(s, {"n": 0, "wins": 0})
            by_sport[s]["n"] += 1
            by_sport[s]["wins"] += 1 if o.get("won") is True else 0

        return {
            "total": total,
            "wins": wins,
            "win_rate": (wins / total) if total else None,
            "blacklist_count": len(self._history.get("blacklist") or []),
            "by_sport": by_sport,
        }

    def check_market(self, market: Dict[str, Any]) -> ModelabilityResult:
        """Return modelability score and trade decision.

        Expected keys (best-effort):
          - market_id, title, subtitle, question, description
          - sport
          - volume
          - yes_bid/yes_ask or bid/ask
        """

        sport = str(market.get("sport") or "").lower()
        market_id = str(market.get("market_id") or market.get("kalshi_market_id") or "")
        title = str(market.get("title") or market.get("question") or market.get("name") or "")
        subtitle = str(market.get("subtitle") or market.get("description") or "")
        text = (title + " " + subtitle).strip()
        text_l = _safe_lower(text)

        # Manual blacklist by id
        if market_id and market_id in (self._history.get("blacklist") or []):
            return ModelabilityResult(
                tier=ModelabilityTier.BLACKLIST,
                score=0,
                factors={"reason": "manual_blacklist", "market_id": market_id},
                reasoning="Market is manually blacklisted.",
                should_trade=False,
            )

        # Pattern blacklist
        bl_hits = [p for p in self.BLACKLIST_PATTERNS if p in text_l]
        if bl_hits:
            return ModelabilityResult(
                tier=ModelabilityTier.BLACKLIST,
                score=0,
                factors={"blacklist_hits": bl_hits, "market_text": text},
                reasoning=f"Blacklisted pattern(s) detected: {', '.join(bl_hits)}",
                should_trade=False,
            )

        # ----- Factor: sport base (0-30) -----
        base_0_100 = int(self.SPORT_BASE_0_100.get(sport, 55))
        sport_points = _clamp_int((base_0_100 / 100.0) * 30.0, 0, 30)

        # ----- Factor: market pattern (0-25) -----
        hi_hits = [p for p in self.HIGH_MODELABILITY_PATTERNS if p in text_l]
        if hi_hits:
            pattern_points = 25
        else:
            # Neutral fallback (some markets are still modelable, but we require extra caution)
            pattern_points = 8

        # ----- Factor: liquidity (0-20) -----
        volume = float(market.get("volume") or market.get("kalshi_volume") or 0.0)
        bid = market.get("yes_bid")
        ask = market.get("yes_ask")
        if bid is None:
            bid = market.get("bid")
        if ask is None:
            ask = market.get("ask")
        spread = None
        try:
            if bid is not None and ask is not None:
                spread = max(0.0, float(ask) - float(bid))
        except Exception:
            spread = None

        vol_pts = self._volume_points(volume)
        spr_pts = self._spread_points(spread)
        liquidity_points = int(vol_pts + spr_pts)

        # ----- Factor: historical performance (0-25) -----
        hist_points, hist_meta = self._historical_points(sport=sport, market_text=text)

        score = int(sport_points + pattern_points + liquidity_points + hist_points)
        score = max(0, min(100, score))

        tier: ModelabilityTier
        should_trade: bool
        if score >= 75:
            tier = ModelabilityTier.HIGH
            should_trade = True
        elif score >= 50:
            tier = ModelabilityTier.MEDIUM
            should_trade = True
        else:
            tier = ModelabilityTier.LOW
            should_trade = False

        factors: Dict[str, Any] = {
            "sport": sport,
            "market_id": market_id,
            "market_text": text,
            "sport_base_0_100": base_0_100,
            "sport_points": sport_points,
            "pattern_points": pattern_points,
            "high_modelability_hits": hi_hits,
            "liquidity_points": liquidity_points,
            "volume": volume,
            "volume_points": vol_pts,
            "spread": spread,
            "spread_points": spr_pts,
            "historical_points": hist_points,
            "historical": hist_meta,
        }

        reasoning = self._build_reasoning(tier, score, factors)
        return ModelabilityResult(tier=tier, score=int(score), factors=factors, reasoning=reasoning, should_trade=should_trade)

    # -------------------------
    # Internal scoring helpers
    # -------------------------

    def _volume_points(self, volume: float) -> int:
        v = float(volume or 0.0)
        if v >= 1000:
            return 10
        if v >= 200:
            return 8
        if v >= 50:
            return 6
        if v >= 10:
            return 4
        if v > 0:
            return 2
        return 0

    def _spread_points(self, spread: Optional[float]) -> int:
        if spread is None:
            return 0
        s = float(spread)
        if s <= 0.01:
            return 10
        if s <= 0.03:
            return 8
        if s <= 0.05:
            return 6
        if s <= 0.08:
            return 4
        if s <= 0.12:
            return 2
        return 0

    def _similarity_key(self, sport: str, market_text: str) -> str:
        """Coarse bucketing key for performance lookups."""
        t = _safe_lower(market_text)
        if any(p in t for p in self.HIGH_MODELABILITY_PATTERNS):
            kind = "high_pattern"
        else:
            kind = "other"

        # Simplify into a stable token bucket
        t2 = re.sub(r"\s+", " ", t)
        t2 = re.sub(r"[^a-z0-9 /-]", "", t2)
        # only keep a few common phrases
        key_bits = []
        for p in self.HIGH_MODELABILITY_PATTERNS:
            if p in t:
                key_bits.append(p)
        key = "|".join(key_bits[:2]) if key_bits else kind
        return f"{sport}:{key}"

    def _historical_points(self, sport: str, market_text: str) -> Tuple[int, Dict[str, Any]]:
        outcomes = self._history.get("outcomes") or []
        key = self._similarity_key(sport=sport, market_text=market_text)

        # Filter to similar
        sim: List[dict] = []
        for o in outcomes:
            if str(o.get("sport") or "").lower() != str(sport or "").lower():
                continue
            ot = str(o.get("market_text") or "")
            if self._similarity_key(sport=sport, market_text=ot) == key:
                sim.append(o)

        n = len(sim)
        wins = sum(1 for o in sim if o.get("won") is True)

        # Empirical Bayes prior (5 pseudo-observations)
        prior_wr = 0.52
        prior_n = 5
        post_wr = (wins + prior_wr * prior_n) / (n + prior_n) if (n + prior_n) else prior_wr

        points = _clamp_int(post_wr * 25.0, 0, 25)
        meta = {"key": key, "n": n, "wins": wins, "post_wr": post_wr}
        return points, meta

    def _build_reasoning(self, tier: ModelabilityTier, score: int, factors: Dict[str, Any]) -> str:
        bits: List[str] = []
        bits.append(f"tier={tier.value} score={score}")
        bits.append(f"sport_points={factors.get('sport_points')}/30")
        bits.append(f"pattern_points={factors.get('pattern_points')}/25")
        bits.append(f"liquidity_points={factors.get('liquidity_points')}/20")
        bits.append(f"historical_points={factors.get('historical_points')}/25")
        hi = factors.get("high_modelability_hits") or []
        if hi:
            bits.append(f"patterns={','.join(hi)}")
        return " | ".join(bits)
