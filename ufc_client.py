"""UFC client (primary: UFCStats, fallback: ESPN).

Spec goals:
- Fetch UFC event + fighter data.
- Primary datasource: https://ufcstats.com (scrapeable)
- Alternative datasource: ESPN UFC scoreboard.

This module is designed so the model can request FighterStats by name.
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

import aiohttp

logger = logging.getLogger(__name__)

UFCSTATS_FIGHTERS_URL = "https://ufcstats.com/statistics/fighters"
UFCSTATS_FIGHTER_DETAILS_PREFIX = "http"  # hrefs are absolute

ESPN_UFC_SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/mma/ufc/scoreboard"
ESPN_UFC_ATHLETE_URL = "https://site.web.api.espn.com/apis/common/v3/sports/mma/ufc/athletes/{athlete_id}"


def _parse_pct(s: str) -> float:
    s = (s or "").strip()
    if not s:
        return 0.0
    s = s.replace("%", "").strip()
    try:
        return float(s) / 100.0
    except Exception:
        return 0.0


def _parse_inch(s: str) -> int:
    # UFCStats uses e.g. 72" or --
    s = (s or "").strip()
    if not s or s == "--":
        return 0
    m = re.search(r"(\d+)", s)
    return int(m.group(1)) if m else 0


def _parse_height_inches(s: str) -> int:
    # e.g. 5' 11" or --
    s = (s or "").strip()
    if not s or s == "--":
        return 0
    m = re.search(r"(\d+)\s*'\s*(\d+)", s)
    if not m:
        return 0
    ft = int(m.group(1))
    inch = int(m.group(2))
    return ft * 12 + inch


def _parse_record(record: str) -> tuple[int, int, int]:
    # "20-5-0"
    parts = (record or "").split("-")
    try:
        w = int(parts[0]) if len(parts) > 0 else 0
        l = int(parts[1]) if len(parts) > 1 else 0
        d = int(parts[2]) if len(parts) > 2 else 0
    except Exception:
        return 0, 0, 0
    return w, l, d


def _parse_time_mmss(s: str) -> float:
    # returns minutes as float
    s = (s or "").strip()
    if not s or s == "--":
        return 0.0
    if ":" not in s:
        try:
            return float(s)
        except Exception:
            return 0.0
    mm, ss = s.split(":", 1)
    try:
        return float(mm) + float(ss) / 60.0
    except Exception:
        return 0.0


@dataclass
class FighterStats:
    name: str
    record: str  # "20-5-0"
    wins: int
    losses: int
    ko_wins: int
    sub_wins: int
    dec_wins: int
    sig_strikes_landed_pm: float
    sig_strikes_absorbed_pm: float
    sig_strike_accuracy: float  # 0-1
    sig_strike_defense: float  # 0-1
    takedown_avg: float  # Per 15 min
    takedown_accuracy: float
    takedown_defense: float
    submission_avg: float
    reach_inches: int
    height_inches: int
    age: int
    last_5_results: list  # ["W", "W", "L", "W", "W"]
    avg_fight_time: float  # minutes


class UFCClient:
    def __init__(self, timeout: float = 15.0):
        self.timeout = aiohttp.ClientTimeout(total=timeout)
        self._fighters_index: Optional[list[dict]] = None

    # ---------------------------------------------------------------------
    # ESPN event source (for building fight cards)
    # ---------------------------------------------------------------------

    async def fetch_espn_events(self) -> list[dict]:
        """Fetch UFC events/fights from ESPN scoreboard."""
        data = await self._fetch_json(ESPN_UFC_SCOREBOARD_URL)
        if not data:
            return []

        events_out: list[dict] = []
        for event in data.get("events", []) or []:
            event_id = str(event.get("id", ""))
            event_name = event.get("name") or event.get("shortName") or "UFC"
            date = event.get("date")

            fights: list[dict] = []
            for comp in event.get("competitions", []) or []:
                competitors = comp.get("competitors", []) or []
                if len(competitors) != 2:
                    continue

                c1, c2 = competitors[0], competitors[1]
                a1 = c1.get("athlete", {}) or {}
                a2 = c2.get("athlete", {}) or {}

                away_name = a1.get("displayName") or a1.get("fullName") or a1.get("shortName")
                home_name = a2.get("displayName") or a2.get("fullName") or a2.get("shortName")

                away_id = str(c1.get("id", ""))
                home_id = str(c2.get("id", ""))

                status = comp.get("status", {}) or {}
                state = ((status.get("type", {}) or {}).get("state")) or "unknown"
                fight_id = str(comp.get("id") or comp.get("uid") or "")

                fights.append(
                    {
                        "game_id": fight_id or f"{event_id}:{away_id}:{home_id}",
                        "sport": "ufc",
                        "event_id": event_id,
                        "event_name": event_name,
                        "start_time": date,
                        "state": state,
                        "home_team": home_name,
                        "away_team": away_name,
                        "home_fighter_id": home_id,
                        "away_fighter_id": away_id,
                    }
                )

            events_out.append({"event_id": event_id, "event_name": event_name, "date": date, "fights": fights})

        return events_out

    # Back-compat / public API alias (used by main.py integration)
    async def get_events(self) -> list[dict]:
        """Alias for fetch_espn_events()."""
        return await self.fetch_espn_events()

    async def fetch_espn_fighter_meta(self, athlete_id: str) -> dict:
        """Fetch fighter meta from ESPN (used only as fallback)."""
        if not athlete_id:
            return {}
        url = ESPN_UFC_ATHLETE_URL.format(athlete_id=str(athlete_id))
        data = await self._fetch_json(url)
        if not data:
            return {}

        athlete = data.get("athlete", {}) or {}
        name = athlete.get("displayName") or athlete.get("fullName") or str(athlete_id)
        age = int(athlete.get("age") or 0)
        reach = _parse_inch(athlete.get("displayReach") or "")
        height = _parse_height_inches(athlete.get("displayHeight") or "")

        # recent from eventsMap
        last5: list[str] = []
        events_map = data.get("eventsMap") or {}
        if isinstance(events_map, dict) and events_map:
            fights = sorted(events_map.values(), key=lambda v: v.get("gameDate", ""), reverse=True)
            for f in fights[:5]:
                r = str(f.get("gameResult") or "").strip().upper()
                if r in ("W", "L", "D"):
                    last5.append(r)

        return {"name": name, "age": age, "reach_inches": reach, "height_inches": height, "last_5_results": last5}

    # ---------------------------------------------------------------------
    # UFCStats (primary fighter stats)
    # ---------------------------------------------------------------------

    async def refresh_fighters_index(self) -> list[dict]:
        """Scrape the UFCStats fighters index and cache it."""
        try:
            from bs4 import BeautifulSoup  # type: ignore
        except Exception as e:
            raise RuntimeError("beautifulsoup4 is required for UFCStats scraping") from e

        html = await self._fetch_text(UFCSTATS_FIGHTERS_URL)
        if not html:
            self._fighters_index = []
            return []

        soup = BeautifulSoup(html, "html.parser")
        table = soup.find("table", class_=re.compile(r"b-statistics__table"))
        if not table:
            self._fighters_index = []
            return []

        fighters: list[dict] = []
        for tr in table.find_all("tr"):
            tds = tr.find_all("td")
            if not tds:
                continue

            a = tr.find("a", href=re.compile(r"fighter-details"))
            if not a:
                continue
            href = a.get("href")
            name = " ".join(a.get_text(" ", strip=True).split())
            if not href or not name:
                continue

            # record usually in last column
            record = ""
            if len(tds) >= 11:
                record = "".join(tds[-1].get_text("", strip=True).split())

            fighters.append({"name": name, "href": href, "record": record})

        self._fighters_index = fighters
        return fighters

    async def find_ufcstats_fighter(self, name: str) -> Optional[dict]:
        """Find fighter in UFCStats index by fuzzy-ish normalization."""
        if not name:
            return None

        if self._fighters_index is None:
            await self.refresh_fighters_index()

        target = self._norm_name(name)
        best = None
        for f in self._fighters_index or []:
            n = self._norm_name(f.get("name", ""))
            if n == target:
                return f
            if target in n or n in target:
                best = best or f

        return best

    async def fetch_fighter_stats(self, name: str, *, espn_athlete_id: Optional[str] = None) -> FighterStats:
        """Fetch FighterStats (UFCStats primary, ESPN fallback for missing basics)."""
        # Try UFCStats
        ufcstats_entry = await self.find_ufcstats_fighter(name)
        ufcstats = await self._fetch_ufcstats_details(ufcstats_entry["href"]) if ufcstats_entry else {}

        # ESPN fallback for age/reach/height/last5 if missing
        espn_meta = await self.fetch_espn_fighter_meta(str(espn_athlete_id or "")) if espn_athlete_id else {}

        merged_name = ufcstats.get("name") or espn_meta.get("name") or name
        record = ufcstats.get("record") or ufcstats_entry.get("record") if ufcstats_entry else ""
        record = record or "0-0-0"
        wins, losses, _ = _parse_record(record)

        last5 = ufcstats.get("last_5_results") or espn_meta.get("last_5_results") or []

        reach = int(ufcstats.get("reach_inches") or 0) or int(espn_meta.get("reach_inches") or 0)
        height = int(ufcstats.get("height_inches") or 0) or int(espn_meta.get("height_inches") or 0)
        age = int(ufcstats.get("age") or 0) or int(espn_meta.get("age") or 0)

        return FighterStats(
            name=merged_name,
            record=record,
            wins=wins,
            losses=losses,
            ko_wins=int(ufcstats.get("ko_wins") or 0),
            sub_wins=int(ufcstats.get("sub_wins") or 0),
            dec_wins=int(ufcstats.get("dec_wins") or 0),
            sig_strikes_landed_pm=float(ufcstats.get("sig_strikes_landed_pm") or 0.0),
            sig_strikes_absorbed_pm=float(ufcstats.get("sig_strikes_absorbed_pm") or 0.0),
            sig_strike_accuracy=float(ufcstats.get("sig_strike_accuracy") or 0.0),
            sig_strike_defense=float(ufcstats.get("sig_strike_defense") or 0.0),
            takedown_avg=float(ufcstats.get("takedown_avg") or 0.0),
            takedown_accuracy=float(ufcstats.get("takedown_accuracy") or 0.0),
            takedown_defense=float(ufcstats.get("takedown_defense") or 0.0),
            submission_avg=float(ufcstats.get("submission_avg") or 0.0),
            reach_inches=reach,
            height_inches=height,
            age=age,
            last_5_results=list(last5)[:5],
            avg_fight_time=float(ufcstats.get("avg_fight_time") or 0.0),
        )

    async def _fetch_ufcstats_details(self, url: str) -> dict:
        """Scrape a UFCStats fighter-details page."""
        try:
            from bs4 import BeautifulSoup  # type: ignore
        except Exception as e:
            raise RuntimeError("beautifulsoup4 is required for UFCStats scraping") from e

        html = await self._fetch_text(url)
        if not html:
            return {}

        soup = BeautifulSoup(html, "html.parser")

        # Name
        h2 = soup.find("span", class_=re.compile(r"b-content__title-highlight"))
        name = " ".join(h2.get_text(" ", strip=True).split()) if h2 else ""

        # Record
        rec = ""
        rec_span = soup.find("span", class_=re.compile(r"b-content__title-record"))
        if rec_span:
            txt = rec_span.get_text(" ", strip=True)
            m = re.search(r"Record:\s*(\d+-\d+-\d+)", txt)
            rec = m.group(1) if m else ""

        # Stat box list items
        items = soup.find_all("li", class_=re.compile(r"b-list__box-list-item"))
        meta = {}
        for it in items:
            text = " ".join(it.get_text(" ", strip=True).split())
            if ":" not in text:
                continue
            k, v = text.split(":", 1)
            meta[k.strip().lower()] = v.strip()

        slpm = float(meta.get("slpm", "0") or 0)
        sapm = float(meta.get("sapm", "0") or 0)
        str_acc = _parse_pct(meta.get("str. acc.", "0%"))
        str_def = _parse_pct(meta.get("str. def", "0%"))
        td_avg = float(meta.get("td avg.", "0") or 0)
        td_acc = _parse_pct(meta.get("td acc.", "0%"))
        td_def = _parse_pct(meta.get("td def.", "0%"))
        sub_avg = float(meta.get("sub. avg.", "0") or 0)

        reach_in = _parse_inch(meta.get("reach", ""))
        height_in = _parse_height_inches(meta.get("height", ""))

        # Age from DOB
        age = 0
        dob = meta.get("dob")
        if dob and dob != "--":
            try:
                # e.g. Mar 02, 1990
                dob_dt = datetime.strptime(dob, "%b %d, %Y").replace(tzinfo=timezone.utc)
                now = datetime.now(timezone.utc)
                age = now.year - dob_dt.year - ((now.month, now.day) < (dob_dt.month, dob_dt.day))
            except Exception:
                age = 0

        # Fight history table for last5 + win breakdown + avg fight time
        ko_w = sub_w = dec_w = 0
        last5: list[str] = []
        times: list[float] = []

        table = soup.find("table", class_=re.compile(r"b-fight-details__table"))
        if table:
            for tr in table.find_all("tr"):
                tds = tr.find_all("td")
                if len(tds) < 10:
                    continue

                # Columns (roughly): W/L, opponent, ... method, round, time
                wl = tds[0].get_text(" ", strip=True).upper()
                method = tds[7].get_text(" ", strip=True).upper()
                rnd = tds[8].get_text(" ", strip=True)
                tm = tds[9].get_text(" ", strip=True)

                if wl in ("W", "L", "D") and len(last5) < 5:
                    last5.append(wl)

                # duration in minutes
                dur = 0.0
                try:
                    r_i = int(rnd)
                    if r_i <= 0:
                        r_i = 1
                    dur = (r_i - 1) * 5.0 + _parse_time_mmss(tm)
                except Exception:
                    dur = 0.0
                if dur > 0:
                    times.append(dur)

                if wl == "W":
                    if "KO" in method or "TKO" in method:
                        ko_w += 1
                    elif "SUB" in method:
                        sub_w += 1
                    elif "DEC" in method:
                        dec_w += 1

        avg_time = sum(times) / len(times) if times else 0.0

        return {
            "name": name,
            "record": rec,
            "sig_strikes_landed_pm": slpm,
            "sig_strikes_absorbed_pm": sapm,
            "sig_strike_accuracy": str_acc,
            "sig_strike_defense": str_def,
            "takedown_avg": td_avg,
            "takedown_accuracy": td_acc,
            "takedown_defense": td_def,
            "submission_avg": sub_avg,
            "reach_inches": reach_in,
            "height_inches": height_in,
            "age": age,
            "ko_wins": ko_w,
            "sub_wins": sub_w,
            "dec_wins": dec_w,
            "last_5_results": last5,
            "avg_fight_time": avg_time,
        }

    # ---------------------------------------------------------------------
    # HTTP helpers
    # ---------------------------------------------------------------------

    async def _fetch_text(self, url: str) -> Optional[str]:
        try:
            async with aiohttp.ClientSession(timeout=self.timeout) as session:
                async with session.get(url, headers={"User-Agent": "Mozilla/5.0"}) as resp:
                    if resp.status != 200:
                        return None
                    return await resp.text()
        except Exception as e:
            logger.warning(f"fetch_text failed {url}: {e}")
            return None

    async def _fetch_json(self, url: str) -> Optional[dict]:
        try:
            async with aiohttp.ClientSession(timeout=self.timeout) as session:
                async with session.get(url, headers={"User-Agent": "Mozilla/5.0"}) as resp:
                    if resp.status != 200:
                        return None
                    return await resp.json()
        except Exception as e:
            logger.warning(f"fetch_json failed {url}: {e}")
            return None

    @staticmethod
    def _norm_name(name: str) -> str:
        return (
            (name or "")
            .lower()
            .replace("'", "")
            .replace(".", "")
            .replace("-", " ")
            .replace("  ", " ")
            .strip()
        )
