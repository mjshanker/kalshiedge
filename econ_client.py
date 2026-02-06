"""Economic data clients.

Sources:
- Cleveland Fed Inflation Nowcasting (CPI/Core CPI/PCE/Core PCE; YoY + MoM)
  * JSON endpoints embedded in their site assets.
- Atlanta Fed GDPNow via FRED API series GDPNOW.

Part 8 (historical validation):
- We can append fetched nowcasts to a local JSONL file for later calibration.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import aiohttp

logger = logging.getLogger(__name__)


CLEVELAND_NOWCAST_BASE = (
    "https://www.clevelandfed.org/-/media/files/webcharts/inflationnowcasting"
)
CLEVELAND_NOWCAST_YOY_URL = f"{CLEVELAND_NOWCAST_BASE}/nowcast_year.json?sc_lang=en"
CLEVELAND_NOWCAST_MOM_URL = f"{CLEVELAND_NOWCAST_BASE}/nowcast_month.json?sc_lang=en"

FRED_BASE_URL = "https://api.stlouisfed.org/fred"
FRED_GDPNOW_SERIES = "GDPNOW"

# Direct Atlanta Fed GDPNow endpoint (more current than FRED)
ATLANTA_FED_GDPNOW_URL = "https://www.atlantafed.org/cqer/research/gdpnow"

DEFAULT_HISTORY_PATH = Path(__file__).resolve().parent / "data" / "econ_nowcast_history.jsonl"


@dataclass
class InflationNowcast:
    date: datetime
    cpi_headline: float  # YoY %
    cpi_core: float
    pce_headline: float
    pce_core: float
    cpi_mom: float  # MoM %
    source: str = "Cleveland Fed"
    
    @property
    def data_age_days(self) -> float:
        """Age of the nowcast in days."""
        return (datetime.now(timezone.utc) - self.date).total_seconds() / 86400
    
    @property
    def is_fresh(self) -> bool:
        """Is the nowcast less than 7 days old?"""
        return self.data_age_days < 7


@dataclass
class GDPNow:
    date: datetime
    gdpnow: float  # % q/q SAAR
    source: str = "Atlanta Fed GDPNow (FRED)"
    
    @property
    def data_age_days(self) -> float:
        """Age of the nowcast in days."""
        return (datetime.now(timezone.utc) - self.date).total_seconds() / 86400
    
    @property
    def is_fresh(self) -> bool:
        """Is the nowcast less than 7 days old?"""
        return self.data_age_days < 7


# Maximum acceptable age for nowcast data (in days)
MAX_NOWCAST_AGE_DAYS = 7


def check_freshness(nowcast, name: str = "nowcast") -> bool:
    """Check if nowcast is fresh enough to use. Logs warning if stale."""
    age = nowcast.data_age_days
    if age > MAX_NOWCAST_AGE_DAYS:
        logger.warning(
            f"STALE DATA: {name} is {age:.1f} days old (max {MAX_NOWCAST_AGE_DAYS}). "
            f"Date: {nowcast.date.isoformat()}. Skipping."
        )
        return False
    elif age > 3:
        logger.info(f"{name} is {age:.1f} days old - getting stale, but usable.")
    return True


class EconClient:
    def __init__(self, timeout: float = 20.0):
        self.timeout = aiohttp.ClientTimeout(total=timeout)

    async def fetch_cleveland_inflation_nowcast(
        self, *, record_history: bool = True, history_path: Path = DEFAULT_HISTORY_PATH
    ) -> InflationNowcast:
        """Fetch latest Cleveland Fed inflation nowcast."""
        async with aiohttp.ClientSession(timeout=self.timeout) as session:
            yoy_req = session.get(CLEVELAND_NOWCAST_YOY_URL)
            mom_req = session.get(CLEVELAND_NOWCAST_MOM_URL)
            async with yoy_req as yoy_resp, mom_req as mom_resp:
                yoy_resp.raise_for_status()
                mom_resp.raise_for_status()
                yoy_json = await yoy_resp.json(content_type=None)
                mom_json = await mom_resp.json(content_type=None)

        asof = _extract_asof_date(yoy_json) or _extract_asof_date(mom_json) or datetime.now(
            timezone.utc
        )

        yoy = _extract_latest_series_values(
            yoy_json,
            {
                "cpi_headline": "CPI Inflation",
                "cpi_core": "Core CPI Inflation",
                "pce_headline": "PCE Inflation",
                "pce_core": "Core PCE Inflation",
            },
        )
        mom = _extract_latest_series_values(mom_json, {"cpi_mom": "CPI Inflation"})

        nowcast = InflationNowcast(
            date=asof,
            cpi_headline=yoy["cpi_headline"],
            cpi_core=yoy["cpi_core"],
            pce_headline=yoy["pce_headline"],
            pce_core=yoy["pce_core"],
            cpi_mom=mom["cpi_mom"],
        )

        if record_history:
            try:
                record_nowcast(nowcast, path=history_path)
            except Exception as e:
                logger.info(f"Failed to record nowcast history: {e}")

        return nowcast

    async def fetch_gdpnow_from_atlanta_fed(self) -> Optional[GDPNow]:
        """Fetch GDPNow directly from Atlanta Fed website (most current)."""
        import re
        try:
            async with aiohttp.ClientSession(timeout=self.timeout) as session:
                async with session.get(ATLANTA_FED_GDPNOW_URL) as resp:
                    if resp.status != 200:
                        logger.warning(f"Atlanta Fed returned status {resp.status}")
                        return None
                    html = await resp.text()
            
            # Parse the latest estimate from the page
            # Look for patterns like "Latest estimate: X.X percent"
            # or "GDPNow model estimate for real GDP growth ... is X.X percent"
            patterns = [
                r"Latest estimate[:\s]+(-?\d+\.?\d*)\s*percent",
                r"GDPNow[^:]*:\s*(-?\d+\.?\d*)\s*percent",
                r"estimate[^:]*:\s*(-?\d+\.?\d*)\s*percent",
                r"(\d+\.?\d*)\s*percent\s*on\s*(\w+\s+\d+,?\s*\d*)",
            ]
            
            value = None
            for pattern in patterns:
                match = re.search(pattern, html, re.IGNORECASE)
                if match:
                    value = float(match.group(1))
                    break
            
            if value is None:
                logger.warning("Could not parse GDPNow value from Atlanta Fed page")
                return None
            
            # Try to extract the date
            date_match = re.search(
                r"(?:as of|updated|on)\s+(\w+\s+\d+,?\s*\d*)",
                html, re.IGNORECASE
            )
            if date_match:
                try:
                    from dateutil import parser as date_parser
                    dt = date_parser.parse(date_match.group(1))
                    dt = dt.replace(tzinfo=timezone.utc)
                except Exception:
                    dt = datetime.now(timezone.utc)
            else:
                dt = datetime.now(timezone.utc)
            
            return GDPNow(date=dt, gdpnow=value, source="Atlanta Fed (direct scrape)")
            
        except Exception as e:
            logger.warning(f"Failed to scrape Atlanta Fed directly: {e}")
            return None

    async def fetch_gdpnow_from_fred(self, fred_api_key: Optional[str] = None) -> GDPNow:
        """Fetch GDPNow from FRED API (may be less current than direct scrape)."""
        api_key = fred_api_key or os.getenv("FRED_API_KEY")
        if not api_key:
            raise RuntimeError("Missing FRED_API_KEY (env var) for GDPNow")

        url = f"{FRED_BASE_URL}/series/observations"
        params = {
            "series_id": FRED_GDPNOW_SERIES,
            "api_key": api_key,
            "file_type": "json",
            "sort_order": "desc",
            "limit": 10,
        }

        async with aiohttp.ClientSession(timeout=self.timeout) as session:
            async with session.get(url, params=params) as resp:
                resp.raise_for_status()
                data = await resp.json()

        obs = data.get("observations") or []
        if not obs:
            raise RuntimeError("FRED returned no observations for GDPNOW")

        for o in obs:
            v = o.get("value")
            if v is None or v in (".", ""):
                continue
            try:
                val = float(v)
            except ValueError:
                continue
            dt = _parse_date(o.get("date"))
            return GDPNow(date=dt, gdpnow=val, source="Atlanta Fed GDPNow (FRED)")

        raise RuntimeError("No numeric GDPNOW value found in latest observations")

    async def fetch_gdpnow_latest(self, fred_api_key: Optional[str] = None) -> GDPNow:
        """Fetch latest GDPNow - tries direct Atlanta Fed first, falls back to FRED."""
        # Try direct scrape first (most current)
        direct = await self.fetch_gdpnow_from_atlanta_fed()
        if direct and direct.is_fresh:
            logger.info(f"Using fresh GDPNow from Atlanta Fed: {direct.gdpnow}% (age: {direct.data_age_days:.1f}d)")
            return direct
        
        # Fall back to FRED
        fred = await self.fetch_gdpnow_from_fred(fred_api_key)
        
        # If direct was stale but fresher than FRED, prefer direct
        if direct and (not fred.is_fresh or direct.data_age_days < fred.data_age_days):
            logger.info(f"Using GDPNow from Atlanta Fed (fresher than FRED): {direct.gdpnow}%")
            return direct
        
        # Log freshness warning
        if not fred.is_fresh:
            logger.warning(
                f"STALE GDPNOW: {fred.data_age_days:.1f} days old. "
                f"Consider checking Atlanta Fed website directly."
            )
        
        return fred

    async def fetch_consensus_stub(self, release: str) -> Optional[float]:
        """Placeholder consensus forecast loader (env var override).

        Set env vars like:
            CONSENSUS_CPI=3.1
            CONSENSUS_NONFARM_PAYROLLS=180000
        """
        key = f"CONSENSUS_{release.upper().replace(' ', '_')}"
        v = os.getenv(key)
        if not v:
            return None
        try:
            return float(v)
        except ValueError:
            return None


# ----------------- Historical recording (Part 8) -----------------


def record_nowcast(nowcast: InflationNowcast, *, path: Path = DEFAULT_HISTORY_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    row = asdict(nowcast)
    row["date"] = nowcast.date.astimezone(timezone.utc).isoformat()
    row["recorded_at"] = datetime.now(timezone.utc).isoformat()

    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


# ----------------- helpers -----------------


def _parse_date(s: Optional[str]) -> datetime:
    if not s:
        return datetime.now(timezone.utc)
    try:
        return datetime.fromisoformat(s).replace(tzinfo=timezone.utc)
    except ValueError:
        return datetime.now(timezone.utc)


def _extract_asof_date(nowcast_json: Any) -> Optional[datetime]:
    try:
        if isinstance(nowcast_json, list) and nowcast_json:
            c = (nowcast_json[0] or {}).get("chart") or {}
        else:
            c = (nowcast_json or {}).get("chart") or {}
        comment = c.get("_comment")
        if not comment:
            return None
        dt = datetime.strptime(comment.strip(), "%Y-%m-%d %H:%M")
        return dt.replace(tzinfo=timezone.utc)
    except Exception:
        return None


def _extract_latest_series_values(nowcast_json: Any, mapping: dict[str, str]) -> dict[str, float]:
    """Extract latest numeric values for each FusionCharts series."""
    if not isinstance(nowcast_json, list):
        raise ValueError("Expected Cleveland nowcast JSON to be a list")

    want = set(mapping.values())
    found: dict[str, float] = {}

    for chart_obj in reversed(nowcast_json):
        ds = (chart_obj or {}).get("dataset") or []
        if not isinstance(ds, list):
            continue

        for series in ds:
            name = (series or {}).get("seriesname")
            if name not in want or name in found:
                continue

            data = (series or {}).get("data") or []
            val = None
            for point in reversed(data):
                v = (point or {}).get("value")
                if v is None:
                    continue
                if isinstance(v, (int, float)):
                    val = float(v)
                    break
                v = str(v).strip()
                if not v:
                    continue
                try:
                    val = float(v)
                    break
                except ValueError:
                    continue

            if val is not None:
                found[name] = val

        if len(found) == len(want):
            break

    out: dict[str, float] = {}
    for out_key, series_name in mapping.items():
        if series_name not in found:
            raise RuntimeError(f"Missing series '{series_name}' in nowcast JSON")
        out[out_key] = found[series_name]
    return out


# Convenience sync wrappers

def fetch_cleveland_inflation_nowcast_sync(timeout: float = 20.0) -> InflationNowcast:
    return asyncio.run(EconClient(timeout=timeout).fetch_cleveland_inflation_nowcast())


def fetch_gdpnow_latest_sync(timeout: float = 20.0, fred_api_key: Optional[str] = None) -> GDPNow:
    return asyncio.run(EconClient(timeout=timeout).fetch_gdpnow_latest(fred_api_key=fred_api_key))
