"""March Madness tournament logic + CLI.

Contains:
- Historical seed upset rates
- Seed-prior blending for tournament games
- UpsetValueDetector (edge scanning)
- TournamentBracketTracker (ESPN group=100 scoreboard)
- Alert formatting
- CLI entrypoint

DATA ACCESS NOTES
- KenPom fetch requires auth cookie (KENPOM_COOKIE). Without it, the detector
  will fall back to BartTorvik.
- Kalshi CBB market series ticker is not standardized here; set env
  KALSHI_CBB_SERIES and use KalshiClient.fetch_cbb_markets().
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Optional

import aiohttp

from cbb_client import CBBClient
from espn_client import ESPNClient
from models.cbb_model import CBBTeamRatings, cbb_win_probability

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


# -----------------------------------------------------------------------------
# Part 9: schedule
# -----------------------------------------------------------------------------

MARCH_MADNESS_DATES = {
    "first_four": ["2026-03-17", "2026-03-18"],
    "first_round": ["2026-03-19", "2026-03-20"],
    "second_round": ["2026-03-21", "2026-03-22"],
    "sweet_16": ["2026-03-26", "2026-03-27"],
    "elite_8": ["2026-03-28", "2026-03-29"],
    "final_four": ["2026-04-04"],
    "championship": ["2026-04-06"],
}


# -----------------------------------------------------------------------------
# Part 1/updated: upset priors + tournament blending
# -----------------------------------------------------------------------------

# Upset rate is probability that the *underdog* wins.
HISTORICAL_UPSET_RATES: dict[tuple[int, int], float] = {
    (5, 12): 0.35,
    (6, 11): 0.37,
    (7, 10): 0.40,
    (4, 13): 0.21,
    (3, 14): 0.15,
    (2, 15): 0.06,
    (1, 16): 0.015,
}


def historical_upset_rate(higher_seed_num: int, lower_seed_num: int) -> Optional[float]:
    return HISTORICAL_UPSET_RATES.get((int(higher_seed_num), int(lower_seed_num)))


def tournament_win_probability(
    higher_seed: CBBTeamRatings,
    lower_seed: CBBTeamRatings,
    higher_seed_num: int,
    lower_seed_num: int,
    blend_model_weight: float = 0.70,
) -> float:
    """Probability higher seed wins.

    Blend: model (default 70%) + historical prior (30%) when available.
    """
    p_model = cbb_win_probability(higher_seed, lower_seed, neutral_site=True)
    upset = historical_upset_rate(higher_seed_num, lower_seed_num)
    if upset is None:
        return p_model

    p_hist = 1.0 - float(upset)
    w = max(0.0, min(1.0, float(blend_model_weight)))
    p = w * p_model + (1.0 - w) * p_hist
    return max(0.01, min(0.99, float(p)))


# -----------------------------------------------------------------------------
# Part 4: upset value detector
# -----------------------------------------------------------------------------

@dataclass
class TournamentEdge:
    round_name: str
    underdog: str
    favorite: str
    underdog_seed: int
    favorite_seed: int
    underdog_prob: float
    favorite_prob: float
    underdog_market_price: float
    edge: float
    source: str
    kenpom_rank_underdog: Optional[int] = None
    kenpom_rank_favorite: Optional[int] = None
    historical_upset: Optional[float] = None
    action: str = ""


class UpsetValueDetector:
    def __init__(self, min_edge: float = 0.05, fee_adjust: float = 0.015):
        self.min_edge = float(min_edge)
        self.fee_adjust = float(fee_adjust)
        self.cbb = CBBClient()

        self._kenpom: dict[str, Any] = {}
        self._barttorvik: dict[str, Any] = {}

    async def refresh_ratings(self, year: Optional[int] = None) -> None:
        bundle = await self.cbb.fetch_all(year=year)
        self._kenpom = bundle.kenpom
        self._barttorvik = bundle.barttorvik

    def _ratings_for_team(self, team: str) -> Optional[CBBTeamRatings]:
        # Prefer KenPom; fall back to BartTorvik.
        if team in self._kenpom:
            kp = self._kenpom[team]
            return CBBTeamRatings(team=kp.team, adj_em=kp.adj_em, adj_o=kp.adj_o, adj_d=kp.adj_d, adj_t=kp.adj_t)
        if team in self._barttorvik:
            bt = self._barttorvik[team]
            return CBBTeamRatings(team=bt.team, adj_em=bt.adj_em, adj_o=bt.adj_o, adj_d=bt.adj_d, adj_t=float(bt.adj_t or 67.5))
        return None

    async def scan_tournament_games(self, kalshi_markets: list[dict], round_name: str = "") -> list[TournamentEdge]:
        """Scan Kalshi markets for March Madness upset edges.

        Expected market schema (best-effort):
            {
              "favorite": "Tennessee",
              "underdog": "Grand Canyon",
              "favorite_seed": 5,
              "underdog_seed": 12,
              "underdog_ask": 0.26,
              ...
            }

        If the required fields aren't present, the market is skipped.
        """
        edges: list[TournamentEdge] = []

        for market in kalshi_markets:
            underdog = market.get("underdog")
            favorite = market.get("favorite")
            us = market.get("underdog_seed")
            fs = market.get("favorite_seed")
            if not underdog or not favorite or us is None or fs is None:
                continue

            u_r = self._ratings_for_team(str(underdog))
            f_r = self._ratings_for_team(str(favorite))
            if not u_r or not f_r:
                continue

            # Higher seed number is the underdog.
            # We compute P(favorite wins) then convert to underdog.
            p_fav = tournament_win_probability(
                higher_seed=f_r,
                lower_seed=u_r,
                higher_seed_num=int(fs),
                lower_seed_num=int(us),
            )
            p_dog = 1.0 - p_fav

            underdog_market_price = float(market.get("underdog_ask", 0.5) or 0.5)
            edge = p_dog - underdog_market_price - self.fee_adjust

            if edge <= self.min_edge:
                continue

            src = "kenpom" if underdog in self._kenpom and favorite in self._kenpom else "barttorvik"
            hist = historical_upset_rate(int(fs), int(us))

            kp_u = self._kenpom.get(underdog)
            kp_f = self._kenpom.get(favorite)

            edges.append(
                TournamentEdge(
                    round_name=round_name or market.get("round", ""),
                    underdog=str(underdog),
                    favorite=str(favorite),
                    underdog_seed=int(us),
                    favorite_seed=int(fs),
                    underdog_prob=p_dog,
                    favorite_prob=p_fav,
                    underdog_market_price=underdog_market_price,
                    edge=edge,
                    source=src,
                    kenpom_rank_underdog=getattr(kp_u, "ranking", None) if kp_u else None,
                    kenpom_rank_favorite=getattr(kp_f, "ranking", None) if kp_f else None,
                    historical_upset=hist,
                    action=f"BUY {underdog} YES @ ${underdog_market_price:.2f}",
                )
            )

        return sorted(edges, key=lambda e: e.edge, reverse=True)


# -----------------------------------------------------------------------------
# Part 5: bracket tracking (ESPN group=100)
# -----------------------------------------------------------------------------

class TournamentBracketTracker:
    """Loads March Madness tournament games from ESPN scoreboard group=100.

    ESPN endpoint:
      https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/scoreboard?groups=100

    This is a scoreboard-style feed; it doesn't expose a full bracket tree in
    a stable way, but it's sufficient for:
    - list of tournament games
    - status (pre/in/final)
    - scores
    """

    def __init__(self, timeout: float = 10.0):
        self.espn = ESPNClient(timeout=timeout)

    async def load_scoreboard(self) -> dict:
        url = "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/scoreboard"
        params = {"groups": "100"}
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10.0)) as session:
            async with session.get(url, params=params) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"ESPN CBB scoreboard HTTP {resp.status}")
                return await resp.json()

    async def list_games(self) -> list[dict]:
        data = await self.load_scoreboard()
        games = []
        for event in data.get("events", []) or []:
            competitions = event.get("competitions") or []
            if not competitions:
                continue
            comp = competitions[0]
            status = (comp.get("status") or {}).get("type") or {}
            state = status.get("state")  # pre/in/post

            competitors = comp.get("competitors") or []
            if len(competitors) < 2:
                continue

            def parse_competitor(c: dict) -> dict:
                team = (c.get("team") or {})
                return {
                    "team": team.get("shortDisplayName") or team.get("displayName") or "Unknown",
                    "seed": c.get("curatedRank") or c.get("seed"),
                    "score": int(float(c.get("score") or 0)),
                    "homeAway": c.get("homeAway"),
                }

            a = parse_competitor(competitors[0])
            b = parse_competitor(competitors[1])

            games.append(
                {
                    "event_id": event.get("id"),
                    "name": event.get("name"),
                    "state": state,
                    "start_time": event.get("date"),
                    "competitors": [a, b],
                }
            )

        return games


# -----------------------------------------------------------------------------
# Part 8: alert format
# -----------------------------------------------------------------------------

import re


def format_march_madness_edge_alert(edge: TournamentEdge) -> str:
    round_name = edge.round_name or "Tournament"
    kp_line = ""
    if edge.kenpom_rank_underdog and edge.kenpom_rank_favorite:
        kp_line = f"\n📊 KenPom: {edge.underdog} #{edge.kenpom_rank_underdog}, {edge.favorite} #{edge.kenpom_rank_favorite}"

    hist_line = ""
    if edge.historical_upset is not None:
        pct = int(round(edge.historical_upset * 100))
        hist_line = f"\n📈 Historical: {edge.underdog_seed}-seeds win {pct}%"

    return (
        f"🏀 MARCH MADNESS EDGE: {round_name}\n"
        f"#{edge.underdog_seed} {edge.underdog} vs #{edge.favorite_seed} {edge.favorite}\n"
        f"Model: {edge.underdog} {edge.underdog_prob*100:.0f}% | Kalshi: {edge.underdog_market_price*100:.0f}¢\n"
        f"Edge: +{edge.edge*100:.0f}%"
        f"{kp_line}"
        f"{hist_line}\n"
        f"🎯 Action: BUY {edge.underdog} YES @ ${edge.underdog_market_price:.2f}"
    )


def parse_kalshi_march_madness_market(market: dict) -> Optional[dict]:
    """Best-effort parse of a Kalshi March Madness market into detector schema.

    Because Kalshi naming/metadata varies, this tries a few patterns.
    Output keys:
      favorite, underdog, favorite_seed, underdog_seed, underdog_ask

    Notes:
    - If we can't identify which contract corresponds to the underdog, we use
      market['yes_ask'] as a placeholder for underdog_ask.
    """

    title = str(market.get("title") or "")
    event_name = str(market.get("event_name") or "")
    text = title or event_name
    if not text:
        return None

    # Pattern: "#12 Grand Canyon vs #5 Tennessee" (or "v.")
    m = re.search(r"#\s*(\d+)\s+(.+?)\s+v(?:s\.?|\.)\s+#\s*(\d+)\s+(.+)$", text, re.IGNORECASE)
    if not m:
        return None

    seed_a, team_a, seed_b, team_b = int(m.group(1)), m.group(2).strip(), int(m.group(3)), m.group(4).strip()

    # Determine favorite/underdog by seed.
    if seed_a < seed_b:
        favorite_seed, favorite = seed_a, team_a
        underdog_seed, underdog = seed_b, team_b
    else:
        favorite_seed, favorite = seed_b, team_b
        underdog_seed, underdog = seed_a, team_a

    underdog_ask = market.get("underdog_ask")
    if underdog_ask is None:
        underdog_ask = market.get("yes_ask")  # placeholder
    try:
        underdog_ask = float(underdog_ask)
    except Exception:
        underdog_ask = 0.5

    return {
        "favorite": favorite,
        "underdog": underdog,
        "favorite_seed": favorite_seed,
        "underdog_seed": underdog_seed,
        "underdog_ask": underdog_ask,
        "market_id": market.get("market_id") or market.get("ticker") or "",
        "round": market.get("round") or "",
    }


# -----------------------------------------------------------------------------
# Part 7: CLI
# -----------------------------------------------------------------------------

def _dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True))


async def _cmd_load_kenpom(args: argparse.Namespace) -> int:
    cbb = CBBClient()
    kp = await cbb.fetch_kenpom(year=args.year)
    out = {k: vars(v) for k, v in kp.items()}
    _dump_json(DATA_DIR / "kenpom.json", out)
    print(f"Saved KenPom ratings: {len(out)} teams -> {DATA_DIR/'kenpom.json'}")
    if not out:
        print("NOTE: 0 teams fetched. Likely cookie/auth issue. Set KENPOM_COOKIE.")
    return 0


async def _cmd_load_bracket(_args: argparse.Namespace) -> int:
    tracker = TournamentBracketTracker()
    games = await tracker.list_games()
    _dump_json(DATA_DIR / "bracket_scoreboard.json", games)
    print(f"Saved ESPN tournament scoreboard games: {len(games)} -> {DATA_DIR/'bracket_scoreboard.json'}")
    return 0


async def _cmd_scan_edges(args: argparse.Namespace) -> int:
    # This CLI expects you to provide a JSON file with simplified market objects.
    # (Kalshi integration is handled by main.py / KalshiClient.)
    markets_path = Path(args.markets)
    markets = json.loads(markets_path.read_text())

    det = UpsetValueDetector(min_edge=args.min_edge)
    await det.refresh_ratings(year=args.year)

    edges = await det.scan_tournament_games(markets, round_name=args.round)
    for e in edges[: args.limit]:
        print(format_march_madness_edge_alert(e))
        print("-" * 60)

    print(f"Found {len(edges)} edges (min_edge={args.min_edge:.3f})")
    return 0


def _today_round_name() -> str:
    today = date.today().isoformat()
    for k, days in MARCH_MADNESS_DATES.items():
        if today in days:
            return k
    return "tournament"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, default=None)

    parser.add_argument("--load-kenpom", action="store_true")
    parser.add_argument("--load-bracket", action="store_true")
    parser.add_argument("--scan-edges", action="store_true")

    parser.add_argument("--markets", type=str, default="")
    parser.add_argument("--min-edge", type=float, default=0.05)
    parser.add_argument("--limit", type=int, default=10)

    parser.add_argument("--round", type=str, default="")
    parser.add_argument("--today", action="store_true")

    args = parser.parse_args()

    if args.today:
        args.round = _today_round_name()

    async def runner() -> int:
        if args.load_kenpom:
            return await _cmd_load_kenpom(args)
        if args.load_bracket:
            return await _cmd_load_bracket(args)
        if args.scan_edges:
            if not args.markets:
                raise SystemExit("--scan-edges requires --markets path to JSON")
            return await _cmd_scan_edges(args)

        parser.print_help()
        return 0

    return asyncio.run(runner())


if __name__ == "__main__":
    raise SystemExit(main())
