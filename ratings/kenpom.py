"""KenPom ratings scraper/parser.

KenPom (kenpom.com) is widely considered the gold standard for college
basketball power ratings (AdjEM, AdjO, AdjD, tempo). The site is typically
paywalled; you generally need an authenticated cookie.

This module intentionally separates:
- network fetch (requires cookie)
- HTML parsing (testable offline with saved HTML)

DATA ACCESS NOTES / KNOWN ISSUES
- If your cookie is invalid/expired, KenPom will return a login page.
- KenPom HTML structure can change season-to-season.

Env:
- KENPOM_COOKIE: raw Cookie header value (e.g. "PHPSESSID=...; other=...")
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Optional

import aiohttp
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

KENPOM_BASE_URL = "https://kenpom.com/"


@dataclass(frozen=True)
class KenPomRatings:
    team: str
    conference: str
    record: str
    adj_em: float  # Adjusted Efficiency Margin
    adj_o: float  # Adjusted Offensive Efficiency
    adj_d: float  # Adjusted Defensive Efficiency
    adj_t: float  # Adjusted Tempo
    luck: float
    sos: float
    ranking: int


def _to_float(x: str) -> float:
    x = (x or "").strip().replace("+", "")
    return float(x)


def _clean_team_name(name: str) -> str:
    name = name or ""
    # Remove tournament seed / parentheticals that sometimes appear.
    name = re.sub(r"\s*\(.*?\)\s*", " ", name)
    name = re.sub(r"\s+", " ", name).strip()
    return name


class KenPomClient:
    """Thin client wrapper; kept for compatibility with spec naming."""

    def __init__(self, session: aiohttp.ClientSession, cookie: str):
        self.session = session
        self.cookie = cookie

    async def fetch_ratings(self, year: Optional[int] = None) -> dict[str, KenPomRatings]:
        url = KENPOM_BASE_URL
        if year:
            url = f"{KENPOM_BASE_URL}?y={int(year)}"

        headers = {
            "User-Agent": "Mozilla/5.0 (compatible; kalshi-edge/1.0)",
            "Accept": "text/html,application/xhtml+xml",
            "Cookie": self.cookie,
        }

        async with self.session.get(url, headers=headers) as resp:
            text = await resp.text()
            if resp.status != 200:
                raise RuntimeError(f"KenPom HTTP {resp.status}")

        if "Log In" in text and "Password" in text:
            logger.warning("KenPom response looks like a login page; cookie may be invalid")

        return parse_kenpom_html(text)


# Backward-compatible alias
KenPomScraper = KenPomClient


def parse_kenpom_html(html: str) -> dict[str, KenPomRatings]:
    """Parse KenPom ratings HTML table.

    Returns:
        Mapping team -> KenPomRatings

    Raises:
        ValueError if no usable table is found.
    """

    soup = BeautifulSoup(html, "html.parser")
    tables = soup.find_all("table")

    def table_score(t) -> int:
        headers = "|".join(th.get_text(" ", strip=True).lower() for th in t.find_all("th"))
        headers_norm = headers.replace(" ", "")
        needles = ["adjem", "adjo", "adjd", "adjt", "luck", "sos", "team"]
        return sum(1 for n in needles if n in headers_norm)

    best_table = None
    best_score = -1
    for t in tables:
        s = table_score(t)
        if s > best_score:
            best_score = s
            best_table = t

    if best_table is None or best_score < 4:
        raise ValueError("Could not locate KenPom ratings table (auth/layout issue?)")

    # Find the most header-like row (the one containing AdjEM etc.)
    header_row = None
    for tr in best_table.find_all("tr"):
        cells = tr.find_all(["th", "td"])
        txt = " ".join(c.get_text(" ", strip=True).lower() for c in cells)
        if "adj" in txt and "em" in txt:
            header_row = tr
    if header_row is None:
        header_row = best_table.find("tr")

    headers = [c.get_text(" ", strip=True).lower().replace("\xa0", " ") for c in header_row.find_all(["th", "td"])]

    def find_idx(*names: str) -> Optional[int]:
        for i, h in enumerate(headers):
            hn = h.replace(" ", "")
            for name in names:
                nn = name.lower().replace(" ", "")
                if hn == nn or nn in hn:
                    return i
        return None

    idx_rank = find_idx("rk", "rank")
    idx_team = find_idx("team")
    idx_conf = find_idx("conf", "conference")
    idx_rec = find_idx("w-l", "record", "wl")
    idx_em = find_idx("adjem", "adj em")
    idx_o = find_idx("adjo", "adj o")
    idx_d = find_idx("adjd", "adj d")
    idx_t = find_idx("adjt", "adj t")
    idx_luck = find_idx("luck")
    idx_sos = find_idx("sos")

    required = [idx_rank, idx_team, idx_em, idx_o, idx_d, idx_t]
    if any(i is None for i in required):
        raise ValueError(f"Missing required KenPom columns; headers={headers}")

    out: dict[str, KenPomRatings] = {}

    for tr in best_table.find_all("tr"):
        tds = tr.find_all("td")
        if not tds:
            continue
        cells = [td.get_text(" ", strip=True) for td in tds]

        # Guard for short rows
        if len(cells) <= max(i for i in required if i is not None):
            continue

        try:
            rk_raw = cells[idx_rank] if idx_rank is not None else ""
            m = re.match(r"^(\d+)", rk_raw.strip())
            if not m:
                continue
            ranking = int(m.group(1))

            team = _clean_team_name(cells[idx_team])
            if not team:
                continue

            conf = cells[idx_conf].strip() if idx_conf is not None and idx_conf < len(cells) else ""
            rec = cells[idx_rec].strip() if idx_rec is not None and idx_rec < len(cells) else ""

            out[team] = KenPomRatings(
                team=team,
                conference=conf,
                record=rec,
                adj_em=_to_float(cells[idx_em]),
                adj_o=_to_float(cells[idx_o]),
                adj_d=_to_float(cells[idx_d]),
                adj_t=_to_float(cells[idx_t]),
                luck=_to_float(cells[idx_luck]) if idx_luck is not None and idx_luck < len(cells) else 0.0,
                sos=_to_float(cells[idx_sos]) if idx_sos is not None and idx_sos < len(cells) else 0.0,
                ranking=ranking,
            )
        except Exception:
            continue

    if not out:
        raise ValueError("Parsed table but got 0 teams (auth/layout issue?)")

    return out
