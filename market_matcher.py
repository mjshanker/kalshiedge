"""market_matcher.py

Sprint 32 — Cross-platform market matching (Kalshi ↔ Polymarket).

Kalshi and Polymarket use different naming conventions. We use a fuzzy matcher
based on:
- Team extraction ("X at Y", "X vs Y")
- Alias normalization (e.g., "LA Lakers" -> "Los Angeles Lakers")
- Sport detection (NBA/NFL)
- Optional date extraction from Kalshi event_ticker

This matcher is intentionally conservative; it should avoid false positives.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class MatchedMarket:
    kalshi_market: dict
    poly_market: dict
    match_score: float
    sport: str

    @property
    def price_divergence(self) -> float:
        """Absolute divergence between the YES prices (fraction)."""
        ky = float(self.kalshi_market.get("yes_ask") or self.kalshi_market.get("yes_bid") or 0.0)
        prices = self.poly_market.get("outcome_prices") or []
        py = float(prices[0]) if prices else 0.0
        return abs(py - ky)


class MarketMatcher:
    """Pair Kalshi markets to Polymarket markets."""

    # Minimal, high-value alias map (NBA + NFL). Extend as needed.
    TEAM_ALIASES: Dict[str, str] = {
        # NBA
        "lakers": "los angeles lakers",
        "la lakers": "los angeles lakers",
        "los angeles lakers": "los angeles lakers",
        "celtics": "boston celtics",
        "boston celtics": "boston celtics",
        "warriors": "golden state warriors",
        "gs warriors": "golden state warriors",
        "golden state warriors": "golden state warriors",
        "knicks": "new york knicks",
        "new york knicks": "new york knicks",
        # NFL
        "chiefs": "kansas city chiefs",
        "kc chiefs": "kansas city chiefs",
        "kansas city chiefs": "kansas city chiefs",
        "eagles": "philadelphia eagles",
        "philadelphia eagles": "philadelphia eagles",
        "49ers": "san francisco 49ers",
        "niners": "san francisco 49ers",
        "san francisco 49ers": "san francisco 49ers",
        "bills": "buffalo bills",
        "buffalo bills": "buffalo bills",
    }

    # Capture the full right-hand side; many market titles append words like "Winner".
    _AT_RE = re.compile(r"\b(.+?)\s+at\s+(.+)", re.IGNORECASE)
    _VS_RE = re.compile(r"\b(.+?)\s+vs\.?\s+(.+)", re.IGNORECASE)

    _BEAT_RE = re.compile(r"\b(?:will\s+)?(.+?)\s+(?:beat|beats|defeat|defeats)\s+(.+?)(?:\s+on\s+|\?|$)", re.IGNORECASE)

    _KALSHI_TICKER_DATE_RE = re.compile(r"-(\d{2})([A-Z]{3})(\d{2})", re.IGNORECASE)
    _MONTHS = {
        "JAN": 1,
        "FEB": 2,
        "MAR": 3,
        "APR": 4,
        "MAY": 5,
        "JUN": 6,
        "JUL": 7,
        "AUG": 8,
        "SEP": 9,
        "OCT": 10,
        "NOV": 11,
        "DEC": 12,
    }

    def match_markets(self, kalshi_markets: List[dict], poly_markets: List[dict]) -> List[MatchedMarket]:
        out: List[MatchedMarket] = []
        for km in kalshi_markets or []:
            pm, score, sport = self._find_poly_match(km, poly_markets or [])
            if pm is None:
                continue
            out.append(MatchedMarket(kalshi_market=km, poly_market=pm, match_score=score, sport=sport))
        # best-first
        out.sort(key=lambda m: m.match_score, reverse=True)
        return out

    def _find_poly_match(self, kalshi_market: dict, poly_markets: List[dict]) -> Tuple[Optional[dict], float, str]:
        best: Optional[dict] = None
        best_score = 0.0
        sport = self._detect_sport(str(kalshi_market.get("title") or kalshi_market.get("event_name") or ""))

        for pm in poly_markets:
            s = self._calculate_match_score(kalshi_market, pm)
            if s > best_score:
                best_score = s
                best = pm

        # Conservative threshold
        if best is None or best_score < 0.75:
            return None, 0.0, sport
        return best, float(best_score), sport

    def _calculate_match_score(self, kalshi_market: dict, poly_market: dict) -> float:
        kt = str(kalshi_market.get("title") or kalshi_market.get("event_name") or "")
        pq = str(poly_market.get("question") or "")

        k_sport = self._detect_sport(kt)
        p_sport = self._detect_sport(pq)

        k_teams = self._extract_teams(kt) or self._extract_teams(str(kalshi_market.get("event_name") or ""))
        p_teams = self._extract_teams(pq)

        if not k_teams or not p_teams:
            return 0.0

        # team overlap (order-insensitive)
        k_set = {t.lower() for t in k_teams}
        p_set = {t.lower() for t in p_teams}
        overlap = len(k_set.intersection(p_set))

        if overlap == 0:
            return 0.0

        team_score = overlap / 2.0  # 0.5 or 1.0

        sport_score = 0.0
        if k_sport and p_sport and k_sport == p_sport:
            sport_score = 0.2
        elif k_sport and not p_sport:
            sport_score = 0.1

        # date match (weak signal; many poly questions omit exact date)
        date_score = 0.0
        kd = self._extract_date(str(kalshi_market.get("event_ticker") or ""))
        if kd is not None:
            # If the poly question includes something like "Feb 1" / "02/01" / "2026-02-01" etc.
            q = pq.lower()
            if kd.isoformat() in q:
                date_score = 0.15
            else:
                # month/day presence
                md1 = kd.strftime("%b").lower()  # 'feb'
                if md1 in q and str(kd.day) in q:
                    date_score = 0.10

        # total
        score = 0.65 * team_score + sport_score + date_score
        return float(min(1.0, score))

    def _normalize_team(self, t: str) -> str:
        raw = re.sub(r"[^a-zA-Z0-9\s]", " ", str(t)).strip().lower()
        raw = re.sub(r"\s+", " ", raw)

        # Strip common non-team suffix/prefix words that appear in market titles/questions.
        stop = {"winner", "win", "to win", "beats", "beat", "will", "the"}
        tokens = [x for x in raw.split() if x not in stop]
        raw = " ".join(tokens).strip()

        return self.TEAM_ALIASES.get(raw, raw)

    def _extract_teams(self, text: str) -> Optional[Tuple[str, str]]:
        """Extract (away, home) from common matchup strings."""
        s = re.sub(r"\?", "", str(text or "")).strip()
        s = re.sub(r"\s+", " ", s)
        s_low = s.lower()

        m = self._AT_RE.search(s_low)
        if m:
            away = self._normalize_team(m.group(1))
            home = self._normalize_team(m.group(2))
            return away, home

        m = self._VS_RE.search(s_low)
        if m:
            t1 = self._normalize_team(m.group(1))
            t2 = self._normalize_team(m.group(2))
            return t1, t2

        m = self._BEAT_RE.search(s_low)
        if m:
            t1 = self._normalize_team(m.group(1))
            t2 = self._normalize_team(m.group(2))
            return t1, t2

        return None

    def _extract_date(self, kalshi_event_ticker: str) -> Optional[date]:
        """Parse date from Kalshi event_ticker.

        Example: "KXNBAGAME-26FEB01CLEPOR" -> 2026-02-01
        """
        s = str(kalshi_event_ticker or "")
        m = self._KALSHI_TICKER_DATE_RE.search(s)
        if not m:
            return None
        yy, mon, dd = m.group(1), m.group(2).upper(), m.group(3)
        month = self._MONTHS.get(mon)
        if not month:
            return None
        year = 2000 + int(yy)
        try:
            return date(year, int(month), int(dd))
        except Exception:
            return None

    def _detect_sport(self, text: str) -> str:
        """Best-effort sport detection from question/title."""
        s = str(text or "").lower()
        if "nba" in s or any(t in s for t in ["lakers", "celtics", "warriors", "knicks"]):
            return "NBA"
        if "nfl" in s or any(t in s for t in ["chiefs", "eagles", "49ers", "niners", "bills"]):
            return "NFL"
        return ""
