"""BartTorvik ratings (backup source).

BartTorvik (barttorvik.com) provides free T-Rank efficiency ratings.
We fetch the CSV export from trank.php.

This is a *backup* if KenPom is unavailable.
"""

from __future__ import annotations

import csv
import io
import logging
from dataclasses import dataclass
from typing import Optional

import aiohttp

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BartTorvikRatings:
    team: str
    adj_em: float
    adj_o: Optional[float] = None
    adj_d: Optional[float] = None
    adj_t: Optional[float] = None
    ranking: Optional[int] = None


class BartTorvikClient:
    def __init__(self, session: aiohttp.ClientSession):
        self.session = session

    def _url(self, year: Optional[int] = None) -> str:
        if year:
            return f"https://barttorvik.com/trank.php?year={int(year)}&csv=1"
        return "https://barttorvik.com/trank.php?csv=1"

    async def fetch_ratings(self, year: Optional[int] = None) -> dict[str, BartTorvikRatings]:
        url = self._url(year)
        headers = {"User-Agent": "Mozilla/5.0 (compatible; kalshi-edge/1.0)"}
        async with self.session.get(url, headers=headers) as resp:
            text = await resp.text()
            if resp.status != 200:
                raise RuntimeError(f"BartTorvik HTTP {resp.status}")
        return parse_barttorvik_csv(text)


def parse_barttorvik_csv(csv_text: str) -> dict[str, BartTorvikRatings]:
    buf = io.StringIO(csv_text)
    reader = csv.DictReader(buf)

    def get_float(row: dict, *keys: str) -> Optional[float]:
        for k in keys:
            if k in row and row[k] not in (None, ""):
                try:
                    return float(str(row[k]).replace("+", "").strip())
                except Exception:
                    return None
        return None

    def get_int(row: dict, *keys: str) -> Optional[int]:
        for k in keys:
            if k in row and row[k] not in (None, ""):
                try:
                    return int(float(str(row[k]).strip()))
                except Exception:
                    return None
        return None

    out: dict[str, BartTorvikRatings] = {}
    for row in reader:
        team = (row.get("Team") or row.get("TEAM") or row.get("team") or "").strip()
        if not team:
            continue

        adj_em = get_float(row, "ADJ EM", "AdjEM", "Adj EM", "adjem", "EM")
        if adj_em is None:
            continue

        out[team] = BartTorvikRatings(
            team=team,
            adj_em=adj_em,
            adj_o=get_float(row, "ADJ O", "AdjO", "Adj O", "OE", "OFF"),
            adj_d=get_float(row, "ADJ D", "AdjD", "Adj D", "DE", "DEF"),
            adj_t=get_float(row, "ADJ T", "AdjT", "Adj T", "Tempo", "T"),
            ranking=get_int(row, "Rk", "RK", "Rank"),
        )

    if not out:
        raise ValueError("BartTorvik CSV parsed but produced 0 teams")

    return out
