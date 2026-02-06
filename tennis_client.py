"""Tennis Client

Fetches live tennis matches from ESPN (ATP/WTA) and provides basic player stats.

ESPN Tennis APIs are structured slightly differently than NBA/NFL:
- /scoreboard returns *tournaments* in `events`
- each tournament has `groupings`, and each grouping contains `competitions` (matches)

This client normalizes live matches into a simple dict format compatible with the
rest of the kalshi-edge codebase.

Note: ESPN does not reliably expose detailed serve/return statistics in the
scoreboard payload. This client therefore provides:
- rankings (when present)
- placeholders/defaults for serve/return stats (via TennisPlayerStats)

If you later add Tennis Abstract / Sackmann-derived stats locally, you can plug
that into `_load_external_player_priors()`.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Any

import aiohttp

logger = logging.getLogger(__name__)

ESPN_TENNIS_ATP_SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/tennis/atp/scoreboard"
ESPN_TENNIS_WTA_SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/tennis/wta/scoreboard"


@dataclass
class TennisPlayerStats:
    name: str
    ranking: int
    elo_rating: float  # ~1500 avg, 2100+ elite
    first_serve_pct: float  # 0.55-0.70
    first_serve_won_pct: float  # 0.70-0.80
    second_serve_won_pct: float  # 0.45-0.60
    ace_rate: float
    double_fault_rate: float
    first_return_won_pct: float  # 0.25-0.40
    second_return_won_pct: float  # 0.45-0.55
    break_point_conversion: float
    hard_court_win_pct: float
    clay_win_pct: float
    grass_win_pct: float
    last_10_results: list
    h2h_vs_opponent: tuple  # (wins, losses)


class TennisClient:
    """Async client for ESPN tennis scoreboards + lightweight player priors."""

    def __init__(self, timeout: float = 10.0, data_dir: str | Path = "/home/claude/kalshi-edge/data"):
        self.timeout = aiohttp.ClientTimeout(total=timeout)
        self.data_dir = Path(data_dir)
        self._priors_loaded = False
        self._elo_by_name: dict[str, float] = {}
        self._rank_by_name: dict[str, int] = {}

    async def fetch_live_atp_matches(self) -> list[dict]:
        return await self.fetch_live_matches(tour="atp")

    async def fetch_live_wta_matches(self) -> list[dict]:
        return await self.fetch_live_matches(tour="wta")

    async def fetch_live_matches(self, tour: str = "atp") -> list[dict]:
        """Fetch live matches for a tour ("atp" or "wta")."""
        tour = tour.lower()
        url = ESPN_TENNIS_ATP_SCOREBOARD_URL if tour == "atp" else ESPN_TENNIS_WTA_SCOREBOARD_URL

        data = await self._fetch_with_retry(url)
        if not data:
            return []

        return self._parse_live_matches(data, tour=tour)

    # Back-compat / public API alias (used by main.py integration)
    async def get_live_matches(self, tour: str = "atp") -> list[dict]:
        """Alias for fetch_live_matches()."""
        return await self.fetch_live_matches(tour=tour)

    async def get_player_stats(
        self,
        name: str,
        opponent_name: Optional[str] = None,
        ranking_hint: Optional[int] = None,
    ) -> TennisPlayerStats:
        """Return best-effort player stats.

        ESPN scoreboard typically includes name + (sometimes) ranking.
        ESPN does *not* reliably provide serve/return splits in the public
        scoreboard API, so we synthesize plausible defaults.

        If `ranking_hint` is provided (from ESPN), it will be used to infer a
        rough Elo when no explicit Elo prior is available.
        """
        if not self._priors_loaded:
            self._load_external_player_priors()
            self._priors_loaded = True

        clean = self._normalize_name(name)
        ranking = int(self._rank_by_name.get(clean, 999))
        if ranking_hint is not None:
            ranking = int(ranking_hint)

        elo = self._elo_by_name.get(clean)
        if elo is None:
            # Infer a rough Elo from ranking if available; otherwise default.
            if ranking_hint is not None and ranking_hint > 0:
                import math

                elo = 2000.0 - 250.0 * math.log10(max(1.0, float(ranking_hint)))
            else:
                elo = 1500.0
        elo = float(elo)

        # Map Elo to plausible serve/return skill defaults.
        # These are intentionally conservative; the model will do the heavy lifting.
        elo_delta = max(-400.0, min(400.0, elo - 1500.0))
        skill = elo_delta / 400.0  # -1..1

        first_serve_pct = 0.62 + 0.03 * skill
        first_serve_won_pct = 0.74 + 0.05 * skill
        second_serve_won_pct = 0.52 + 0.04 * skill

        ace_rate = 0.05 + 0.03 * max(0.0, skill)
        double_fault_rate = 0.04 - 0.01 * max(0.0, skill)

        first_return_won_pct = 0.32 + 0.03 * skill
        second_return_won_pct = 0.50 + 0.03 * skill
        break_point_conversion = 0.40 + 0.03 * skill

        def clamp(x: float, lo: float, hi: float) -> float:
            return max(lo, min(hi, x))

        first_serve_pct = clamp(first_serve_pct, 0.55, 0.70)
        first_serve_won_pct = clamp(first_serve_won_pct, 0.68, 0.82)
        second_serve_won_pct = clamp(second_serve_won_pct, 0.45, 0.62)
        ace_rate = clamp(ace_rate, 0.01, 0.15)
        double_fault_rate = clamp(double_fault_rate, 0.02, 0.10)
        first_return_won_pct = clamp(first_return_won_pct, 0.25, 0.42)
        second_return_won_pct = clamp(second_return_won_pct, 0.45, 0.58)
        break_point_conversion = clamp(break_point_conversion, 0.30, 0.55)

        # Surface splits: keep broad defaults. Later: load historical splits.
        hard = clamp(0.55 + 0.10 * skill, 0.35, 0.80)
        clay = clamp(0.52 + 0.10 * skill, 0.30, 0.80)
        grass = clamp(0.53 + 0.10 * skill, 0.30, 0.80)

        return TennisPlayerStats(
            name=name,
            ranking=ranking,
            elo_rating=elo,
            first_serve_pct=first_serve_pct,
            first_serve_won_pct=first_serve_won_pct,
            second_serve_won_pct=second_serve_won_pct,
            ace_rate=ace_rate,
            double_fault_rate=double_fault_rate,
            first_return_won_pct=first_return_won_pct,
            second_return_won_pct=second_return_won_pct,
            break_point_conversion=break_point_conversion,
            hard_court_win_pct=hard,
            clay_win_pct=clay,
            grass_win_pct=grass,
            last_10_results=[],
            h2h_vs_opponent=(0, 0) if not opponent_name else (0, 0),
        )

    # ---------------------------------------------------------------------
    # Parsing
    # ---------------------------------------------------------------------

    def _parse_live_matches(self, data: dict, tour: str) -> list[dict]:
        """Parse ESPN tennis scoreboard into list of live match dicts."""
        live: list[dict] = []

        for tournament in data.get("events", []) or []:
            tournament_name = tournament.get("name") or tournament.get("shortName") or "Tennis"

            groupings = tournament.get("groupings", []) or []
            for grouping in groupings:
                for comp in grouping.get("competitions", []) or []:
                    try:
                        status_type = (comp.get("status") or {}).get("type") or {}
                        if status_type.get("state") != "in":
                            continue

                        match = self._parse_match_competition(comp, tournament_name=tournament_name, tour=tour)
                        if match:
                            live.append(match)
                    except Exception as e:
                        logger.debug(f"Failed parsing tennis competition: {e}")
                        continue

        return live

    def _parse_match_competition(self, comp: dict, tournament_name: str, tour: str) -> Optional[dict]:
        competitors = comp.get("competitors", []) or []
        if len(competitors) != 2:
            return None

        # ESPN tennis competitor ordering isn't always consistent; use homeAway.
        a = competitors[0]
        b = competitors[1]

        def athlete_name(x: dict) -> str:
            return (x.get("athlete") or {}).get("displayName") or "Unknown"

        def athlete_id(x: dict) -> str:
            return str(x.get("id") or (x.get("athlete") or {}).get("id") or "")

        def ranking(x: dict) -> Optional[int]:
            cr = x.get("curatedRank") or {}
            cur = cr.get("current")
            return int(cur) if cur is not None else None

        # Try to keep a stable (player_a, player_b) ordering.
        # We'll map "home" to player_a.
        if a.get("homeAway") != "home" and b.get("homeAway") == "home":
            a, b = b, a

        player_a = athlete_name(a)
        player_b = athlete_name(b)

        # Set scores (linescores holds per-set games)
        lines_a = a.get("linescores", []) or []
        lines_b = b.get("linescores", []) or []
        sets = []
        for i in range(max(len(lines_a), len(lines_b))):
            ga = int((lines_a[i].get("value") if i < len(lines_a) else 0) or 0)
            gb = int((lines_b[i].get("value") if i < len(lines_b) else 0) or 0)
            sets.append((ga, gb))

        status = (comp.get("status") or {}).get("type") or {}
        round_name = (comp.get("round") or {}).get("displayName") or ""

        # Best-of is in format.regulation.periods (but ESPN sometimes uses 5 always)
        fmt = (comp.get("format") or {}).get("regulation") or {}
        best_of = int(fmt.get("periods") or 3)

        return {
            "match_id": str(comp.get("id") or ""),
            "tour": tour,
            "tournament": tournament_name,
            "round": round_name,
            "status": status.get("description") or status.get("shortDetail") or "In Progress",
            "player_a": player_a,
            "player_b": player_b,
            "player_a_id": athlete_id(a),
            "player_b_id": athlete_id(b),
            "player_a_ranking": ranking(a),
            "player_b_ranking": ranking(b),
            "sets": sets,  # list[(games_a, games_b)]
            "best_of": best_of,
        }

    # ---------------------------------------------------------------------
    # External priors (optional)
    # ---------------------------------------------------------------------

    def _load_external_player_priors(self) -> None:
        """Load optional priors from local files.

        Supported (optional) files:
        - data/tennis/elo.csv  (columns: name, elo)
        - data/tennis/rank.csv (columns: name, rank)

        These files are not required; if missing, defaults are used.
        """
        tennis_dir = self.data_dir / "tennis"
        elo_path = tennis_dir / "elo.csv"
        rank_path = tennis_dir / "rank.csv"

        def try_load_csv(path: Path, key: str, val: str) -> dict[str, Any]:
            if not path.exists():
                return {}
            out: dict[str, Any] = {}
            try:
                import csv

                with path.open("r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        name = self._normalize_name(row.get(key, "") or "")
                        if not name:
                            continue
                        out[name] = row.get(val)
            except Exception as e:
                logger.warning(f"Failed loading {path}: {e}")
            return out

        if elo_path.exists():
            raw = try_load_csv(elo_path, key="name", val="elo")
            for k, v in raw.items():
                try:
                    self._elo_by_name[k] = float(v)
                except Exception:
                    continue

        if rank_path.exists():
            raw = try_load_csv(rank_path, key="name", val="rank")
            for k, v in raw.items():
                try:
                    self._rank_by_name[k] = int(float(v))
                except Exception:
                    continue

    # ---------------------------------------------------------------------
    # HTTP
    # ---------------------------------------------------------------------

    async def _fetch_with_retry(self, url: str, retries: int = 1) -> Optional[dict]:
        for attempt in range(retries + 1):
            try:
                async with aiohttp.ClientSession(timeout=self.timeout) as session:
                    async with session.get(url) as resp:
                        if resp.status == 200:
                            return await resp.json()
                        logger.warning(f"ESPN tennis API returned status {resp.status}")
            except aiohttp.ClientError as e:
                logger.warning(f"ESPN tennis API request failed (attempt {attempt+1}): {e}")
            except asyncio.TimeoutError:
                logger.warning(f"ESPN tennis API request timed out (attempt {attempt+1})")

            if attempt < retries:
                await asyncio.sleep(1)

        return None

    @staticmethod
    def _normalize_name(name: str) -> str:
        return " ".join((name or "").strip().lower().split())
