"""Pre-release economic edge scanner (Sprint 16).

Implements:
- Part 4: inflation + GDP edge detection via Normal model
- Part 5: jobs predictor (NFP) combining ADP + claims + consensus (stub inputs)
- Part 6: scheduled scanning cadence
- Part 7: CLI
- Part 8: lightweight history recording via econ_client.record_nowcast

Notes:
- Kalshi economic market schemas vary. We parse thresholds from `title` when
  possible ("above X", "below X", "A to B").
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional, Tuple

import re

try:
    from zoneinfo import ZoneInfo
except Exception:  # pragma: no cover
    ZoneInfo = None

from econ_calendar import EconomicRelease, get_upcoming_releases
from econ_client import EconClient, check_freshness
from kalshi_client import KalshiClient
from models.econ_model import (
    EconSignal,
    compare_model_to_kalshi_binary,
    choose_sigma,
    parse_threshold_from_title,
)

logger = logging.getLogger(__name__)


# ----------------- Scanner safeguards (Sprint 29) -----------------

# Don't trade markets that resolve too far in the future for nowcast-based models.
MAX_DAYS_OUT = 30

# Reduce effective confidence/edge for longer-dated markets.
CONFIDENCE_DISCOUNT_THRESHOLD = 30  # days
CONFIDENCE_DISCOUNT_FACTOR = 0.8  # 20% reduction


# Kalshi series tickers
# NOTE: KXCPI markets are MONTH-OVER-MONTH ("Will CPI rise more than 0.4%?"), not YoY
SERIES_CPI_MOM = "KXCPI"  # Month-over-month CPI
SERIES_CORE_CPI = "KXCPIC"  # Core CPI (currently no active markets)
SERIES_INFL_BRACKETS = "KXINFL"  # Inflation brackets (currently no active markets)
SERIES_GDP = "KXGDP"  # GDP growth
SERIES_NFP = "KXNFP"  # Nonfarm payrolls (currently no active markets)
SERIES_UNEMP = "KXUNEMP"  # Unemployment (currently no active markets)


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


def _parse_kalshi_close_time(value: object) -> Optional[datetime]:
    """Parse Kalshi close_time values into timezone-aware UTC datetimes."""
    if not value:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if not isinstance(value, str):
        return None

    s = value.strip()
    if not s:
        return None

    # Kalshi commonly returns ISO-8601 with trailing Z.
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:
        return None


def parse_release_datetime_from_ticker(*, ticker: str, series_ticker: str) -> Optional[datetime]:
    """Best-effort parsing of release dates from market tickers.

    Examples:
      - KXGDP-26JAN30 -> 2026-01-30
      - KXCPI-26JAN   -> ~2026-02-12 (CPI released ~12 days into following month)

    Returns a UTC datetime at 00:00:00 for day-level resolution.
    """
    # Match the YYMON[DD] segment even when additional suffixes exist (e.g., -T4.0).
    m = re.search(r"-(\d{2})([A-Z]{3})(\d{2})?(?=-|$)", ticker)
    if not m:
        return None

    yy = int(m.group(1))
    mon = _MONTHS.get(m.group(2))
    if mon is None:
        return None

    year = 2000 + yy
    dd = m.group(3)

    # GDP tickers include a day-of-month.
    if dd is not None:
        day = int(dd)
        try:
            return datetime(year, mon, day, tzinfo=timezone.utc)
        except Exception:
            return None

    # Month-only tickers: depends on series.
    if series_ticker == SERIES_CPI_MOM:
        # CPI for month MON (e.g., Jan 2026) releases the following month, typically around the 12th.
        rel_year = year
        rel_month = mon + 1
        if rel_month == 13:
            rel_month = 1
            rel_year += 1
        return datetime(rel_year, rel_month, 12, tzinfo=timezone.utc)

    return None


def _market_release_datetime(market: dict, *, series_ticker: str) -> Optional[datetime]:
    """Pick the best available timestamp for market validity checks.

    Important: Kalshi `close_time` can be *after* the underlying economic release.
    For nowcast methodology, we care about the *release* date (from ticker) when
    available, so we skip markets whose underlying release has already happened
    even if the market remains open.
    """
    t = market.get("market_id") or market.get("ticker") or ""
    parsed_dt = None
    if isinstance(t, str) and t:
        parsed_dt = parse_release_datetime_from_ticker(ticker=t, series_ticker=series_ticker)

    close_dt = _parse_kalshi_close_time(market.get("close_time"))

    # Prefer parsed release date when present; otherwise fall back to close_time.
    if parsed_dt is not None:
        return parsed_dt
    return close_dt


def _skip_reason_for_market(
    *,
    release_dt: Optional[datetime],
    now: datetime,
) -> Tuple[bool, str, Optional[int]]:
    """Return (skip, reason, days_out).

    This enforces generic time-based safeguards:
      - release must be in the future
      - release must be within MAX_DAYS_OUT
      - release must be in the current or next calendar month
    """
    if release_dt is None:
        return False, "", None

    if release_dt <= now:
        return True, "release time is in the past", 0

    days_out = int((release_dt - now).total_seconds() // 86400)
    if days_out > MAX_DAYS_OUT:
        return True, f"release is too far out ({days_out}d > {MAX_DAYS_OUT}d)", days_out

    # Only trade releases happening this month or next month.
    y, m = now.year, now.month
    next_y, next_m = (y + 1, 1) if m == 12 else (y, m + 1)
    if not (
        (release_dt.year == y and release_dt.month == m)
        or (release_dt.year == next_y and release_dt.month == next_m)
    ):
        return True, "release is not in current/next month", days_out

    return False, "", days_out


def _previous_month(now: datetime) -> tuple[int, int]:
    y, m = now.year, now.month
    if m == 1:
        return y - 1, 12
    return y, m - 1


def _parse_cpi_period_from_ticker(ticker: str) -> Optional[tuple[int, int]]:
    """Return (year, month) for CPI period encoded in KXCPI-YYMON."""
    m = re.search(r"-(\d{2})([A-Z]{3})(?=-|$)", ticker)
    if not m:
        return None
    yy = int(m.group(1))
    mon = _MONTHS.get(m.group(2))
    if mon is None:
        return None
    return 2000 + yy, mon


def _parse_gdp_quarter_from_title(title: str) -> Optional[tuple[int, int]]:
    """Extract (year, quarter) from GDP market titles like '... in Q4 2025?'."""
    m = re.search(r"\bQ([1-4])\s*(\d{4})\b", title)
    if not m:
        return None
    q = int(m.group(1))
    y = int(m.group(2))
    return y, q


def _quarter_end_utc(year: int, quarter: int) -> datetime:
    # End dates for calendar quarters.
    if quarter == 1:
        return datetime(year, 3, 31, 23, 59, 59, tzinfo=timezone.utc)
    if quarter == 2:
        return datetime(year, 6, 30, 23, 59, 59, tzinfo=timezone.utc)
    if quarter == 3:
        return datetime(year, 9, 30, 23, 59, 59, tzinfo=timezone.utc)
    return datetime(year, 12, 31, 23, 59, 59, tzinfo=timezone.utc)


def _apply_confidence_discount(sig: EconSignal, *, days_out: Optional[int]) -> EconSignal:
    if days_out is None or days_out < CONFIDENCE_DISCOUNT_THRESHOLD:
        return sig

    # EconSignal is frozen; create a discounted copy.
    discounted_edge = sig.edge * CONFIDENCE_DISCOUNT_FACTOR
    discounted_edge_pct = sig.edge_pct * CONFIDENCE_DISCOUNT_FACTOR
    notes = sig.notes
    suffix = (
        f"confidence discounted for long-dated release ({days_out}d out; x{CONFIDENCE_DISCOUNT_FACTOR})"
    )
    notes = (notes + " | " + suffix) if notes else suffix

    return EconSignal(
        ticker=sig.ticker,
        title=sig.title,
        release=sig.release,
        action=sig.action,
        model_prob=sig.model_prob,
        market_yes_ask=sig.market_yes_ask,
        market_yes_bid=sig.market_yes_bid,
        edge=discounted_edge,
        edge_pct=discounted_edge_pct,
        threshold=sig.threshold,
        std_dev=sig.std_dev,
        notes=notes,
    )


@dataclass
class ScannerConfig:
    min_abs_edge: float = 0.05
    fee: float = 0.015


class EconScanner:
    """Facade used by main.py integration.

    Runs a one-shot scan across supported economic releases and returns a list
    of EconSignal objects (sorted by edge desc).
    """

    def __init__(self):
        self.detector = EconEdgeDetector()

    async def scan(self) -> list[EconSignal]:
        # Match integration spec: scheduled scan, not live monitoring.
        return await run_scan("all")


class JobsPredictor:
    """Part 5: Simple jobs model (NFP)."""

    def predict_nfp(self, *, adp: float, claims_adjusted: float, consensus: float) -> dict:
        # ADP correlation ~0.6, claims ~-0.4 (spec); simple linear blend.
        estimate = 0.4 * adp + 0.3 * claims_adjusted + 0.3 * consensus
        return {"estimate": estimate, "std_dev": 75_000.0}


class EconEdgeDetector:
    """Part 4: Edge detector across inflation / GDP / jobs."""

    def __init__(self, config: Optional[ScannerConfig] = None):
        self.config = config or ScannerConfig()
        self.econ = EconClient()
        self.kalshi = KalshiClient()
        self.jobs = JobsPredictor()

    async def scan_inflation_edges(self) -> list[EconSignal]:
        nowcast = await self.econ.fetch_cleveland_inflation_nowcast(record_history=True)
        
        # Check freshness - reject stale data
        if not check_freshness(nowcast, "Cleveland Fed CPI nowcast"):
            logger.warning(f"Skipping inflation scan due to stale data ({nowcast.data_age_days:.1f} days old)")
            return []

        # CPI Month-over-Month series (Kalshi KXCPI markets are MoM, not YoY)
        # Example: "Will CPI rise more than 0.4% in February 2026?"
        cpi = await self._scan_series(
            series_ticker=SERIES_CPI_MOM,
            release="CPI MoM",
            estimate=nowcast.cpi_mom,  # Use MoM value from Cleveland Fed
            std_dev=choose_sigma("CPI_MOM"),  # MoM has different uncertainty than YoY
        )

        # Core CPI series (currently no active markets on Kalshi)
        core = await self._scan_series(
            series_ticker=SERIES_CORE_CPI,
            release="Core CPI",
            estimate=nowcast.cpi_core,
            std_dev=choose_sigma("CORE_CPI_YOY"),
        )

        # Brackets / broader inflation products (currently no active markets)
        infl = await self._scan_series(
            series_ticker=SERIES_INFL_BRACKETS,
            release="Inflation (brackets)",
            estimate=nowcast.cpi_headline,  # YoY for broader inflation brackets
            std_dev=choose_sigma("CPI_YOY"),
        )

        return sorted(cpi + core + infl, key=lambda s: s.edge, reverse=True)

    async def scan_gdp_edges(self) -> list[EconSignal]:
        gdpnow = await self.econ.fetch_gdpnow_latest()
        
        # Check freshness - reject stale data
        if not check_freshness(gdpnow, "Atlanta Fed GDPNow"):
            logger.warning(f"Skipping GDP scan due to stale data ({gdpnow.data_age_days:.1f} days old)")
            return []
        
        return await self._scan_series(
            series_ticker=SERIES_GDP,
            release="GDP",
            estimate=gdpnow.gdpnow,
            std_dev=choose_sigma("GDP_QOQ_SAAR"),
        )

    async def scan_jobs_edges(
        self,
        *,
        adp: Optional[float] = None,
        claims_adjusted: Optional[float] = None,
        consensus: Optional[float] = None,
    ) -> list[EconSignal]:
        """Scan NFP edges.

        Inputs are optional; if missing we fall back to env var consensus via EconClient.
        """
        # Fetch consensus (if not provided)
        if consensus is None:
            c = await self.econ.fetch_consensus_stub("NONFARM_PAYROLLS")
            consensus = c if c is not None else 0.0

        # ADP / claims placeholders; in practice wire up ADP release + jobless claims.
        adp = 0.0 if adp is None else adp
        claims_adjusted = 0.0 if claims_adjusted is None else claims_adjusted

        pred = self.jobs.predict_nfp(adp=adp, claims_adjusted=claims_adjusted, consensus=consensus)

        return await self._scan_series(
            series_ticker=SERIES_NFP,
            release="Nonfarm Payrolls",
            estimate=float(pred["estimate"]),
            std_dev=float(pred["std_dev"]),
        )

    async def _scan_series(
        self,
        *,
        series_ticker: str,
        release: str,
        estimate: float,
        std_dev: float,
    ) -> list[EconSignal]:
        """Fetch Kalshi markets for a series ticker and compute edge signals."""
        url = f"{self.kalshi.base_url}/markets"
        params = {"series_ticker": series_ticker, "status": "open", "limit": 200}

        data = await self.kalshi._fetch_with_retry(url, params)  # type: ignore[attr-defined]
        if not data:
            return []

        markets = self.kalshi._parse_markets(data, series_ticker)  # type: ignore[attr-defined]
        out: list[EconSignal] = []

        now = datetime.now(timezone.utc)

        for m in markets:
            ticker = m.get("market_id") or ""
            title = m.get("title") or ""
            yes_ask = float(m.get("yes_ask") or 0.0)
            yes_bid = float(m.get("yes_bid") or 0.0)
            if not ticker or yes_ask <= 0 or yes_bid <= 0:
                continue

            # Sprint 29 safeguards: don't alert on already-resolved or invalid-dated markets.
            release_dt = _market_release_datetime(m, series_ticker=series_ticker)
            skip, reason, days_out = _skip_reason_for_market(release_dt=release_dt, now=now)
            if skip:
                logger.info(f"Skipping market {ticker}: {reason}")
                continue

            # Series-specific constraints.
            if series_ticker == SERIES_CPI_MOM:
                # Only trade the upcoming release for last month's CPI.
                period = _parse_cpi_period_from_ticker(ticker)
                prev_y, prev_m = _previous_month(now)
                if period is None:
                    logger.info(f"Skipping market {ticker}: could not parse CPI period")
                    continue
                if period != (prev_y, prev_m):
                    logger.info(
                        f"Skipping market {ticker}: CPI period {period[0]}-{period[1]:02d} is not previous month {prev_y}-{prev_m:02d}"
                    )
                    continue

            if series_ticker == SERIES_GDP:
                # Only trade GDP markets for quarters that have already ended.
                qinfo = _parse_gdp_quarter_from_title(title)
                if qinfo is None:
                    logger.info(f"Skipping market {ticker}: could not parse GDP quarter from title")
                    continue
                qy, qq = qinfo
                if now <= _quarter_end_utc(qy, qq):
                    logger.info(f"Skipping market {ticker}: GDP quarter Q{qq} {qy} has not ended")
                    continue

            sig = compare_model_to_kalshi_binary(
                ticker=ticker,
                title=title,
                release=release,
                estimate=estimate,
                std_dev=std_dev,
                yes_ask=yes_ask,
                yes_bid=yes_bid,
                fee=self.config.fee,
                min_abs_edge=self.config.min_abs_edge,
            )
            sig = _apply_confidence_discount(sig, days_out=days_out)

            if sig.action != "NO_TRADE":
                out.append(sig)

        return out


# ----------------- Scheduling (Part 6) -----------------


def _scheduled_interval_seconds(now: datetime, next_release: Optional[EconomicRelease]) -> int:
    if not next_release:
        # Nothing scheduled; run twice daily
        return 12 * 3600

    dt = next_release.datetime_utc - now
    days = dt.total_seconds() / 86400.0

    if days <= 1.0:
        return 3600  # every hour
    if days <= 3.0:
        return 4 * 3600
    if days <= 7.0:
        return 12 * 3600
    return 12 * 3600


def _format_time_until(now: datetime, release_dt: datetime) -> str:
    delta = release_dt - now
    secs = int(delta.total_seconds())
    if secs < 0:
        return "already happened"

    days, rem = divmod(secs, 86400)
    hours, rem = divmod(rem, 3600)
    mins, _ = divmod(rem, 60)
    if days > 0:
        return f"{days} days {hours}h"
    if hours > 0:
        return f"{hours}h {mins}m"
    return f"{mins}m"


def format_alert(sig: EconSignal, *, release: Optional[EconomicRelease] = None) -> str:
    # Best-effort ET formatting
    et = None
    if ZoneInfo is not None:
        try:
            et = ZoneInfo("America/New_York")
        except Exception:
            et = None

    release_label = sig.release
    when_line = ""

    if release:
        dt_et = release.datetime_utc.astimezone(et) if et else release.datetime_utc
        time_str = dt_et.strftime("%a %b %d %I:%M%p %Z")
        until = _format_time_until(datetime.now(timezone.utc), release.datetime_utc)
        when_line = f"\n📅 Release: {time_str} ({until})"

    price_cents = int(round(sig.market_yes_ask * 100))
    prob_pct = int(round(sig.model_prob * 100))
    edge_pct = int(round(sig.edge_pct))

    return (
        f"📈 ECONOMIC EDGE: {release_label}\n"
        f"Kalshi Market: \"{sig.title}\"\n"
        f"Nowcast implies: {prob_pct}% probability\n"
        f"Market price: {price_cents}¢\n"
        f"Edge: {edge_pct:+d}%"
        f"{when_line}\n"
        f"🎯 Action: {sig.action} {('YES' if sig.action=='BUY_YES' else 'NO')} @ ${sig.market_yes_ask:.2f}\n"
        f"Ticker: {sig.ticker}"
    )


# ----------------- CLI (Part 7) -----------------


def _pick_next_release(release_name: str) -> Optional[EconomicRelease]:
    now = datetime.now(timezone.utc)
    upcoming = get_upcoming_releases(now=now, horizon=timedelta(days=30))
    # match loosely
    rn = release_name.lower()
    for r in upcoming:
        if rn in r.release.lower():
            return r
    return upcoming[0] if upcoming else None


async def run_scan(mode: str) -> list[EconSignal]:
    det = EconEdgeDetector()

    if mode == "cpi":
        return await det.scan_inflation_edges()
    if mode == "gdp":
        return await det.scan_gdp_edges()
    if mode == "jobs":
        return await det.scan_jobs_edges()
    if mode == "all":
        out: list[EconSignal] = []
        out += await det.scan_inflation_edges()
        try:
            out += await det.scan_gdp_edges()
        except Exception as e:
            logger.info(f"GDP scan skipped/failed: {e}")
        out += await det.scan_jobs_edges()
        out.sort(key=lambda s: s.edge, reverse=True)
        return out

    raise ValueError(f"Unknown mode: {mode}")


async def run_scheduled() -> None:
    while True:
        now = datetime.now(timezone.utc)
        next_rel = get_upcoming_releases(now=now, horizon=timedelta(days=30))
        next_rel = next_rel[0] if next_rel else None

        signals = await run_scan("all")
        if signals:
            # print top 5 alerts
            for sig in signals[:5]:
                # try to attach an appropriate release for timing context
                rel = None
                if sig.release.lower().startswith("cpi"):
                    rel = _pick_next_release("CPI")
                elif sig.release.lower().startswith("core cpi"):
                    rel = _pick_next_release("CPI")
                elif sig.release.lower().startswith("gdp"):
                    rel = _pick_next_release("GDP")
                elif "payroll" in sig.release.lower():
                    rel = _pick_next_release("Nonfarm")

                print(format_alert(sig, release=rel))
                print()
        else:
            print("No econ edges found.")

        interval = _scheduled_interval_seconds(now, next_rel)
        await asyncio.sleep(interval)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    p = argparse.ArgumentParser(description="Economic pre-release edge scanner")
    g = p.add_mutually_exclusive_group(required=False)
    g.add_argument("--cpi", action="store_true", help="scan CPI / inflation markets")
    g.add_argument("--gdp", action="store_true", help="scan GDP markets")
    g.add_argument("--jobs", action="store_true", help="scan jobs (NFP) markets")
    g.add_argument("--all", action="store_true", help="scan all supported releases")
    g.add_argument("--scheduled", action="store_true", help="run scheduled loop")

    args = p.parse_args()

    if args.scheduled:
        asyncio.run(run_scheduled())
        return

    mode = "all"
    if args.cpi:
        mode = "cpi"
    elif args.gdp:
        mode = "gdp"
    elif args.jobs:
        mode = "jobs"
    elif args.all:
        mode = "all"

    signals = asyncio.run(run_scan(mode))
    if not signals:
        print("No econ edges found.")
        return

    # Attempt to attach next release context for pretty alerts.
    rel = None
    if mode in ("cpi", "all"):
        rel = _pick_next_release("CPI")

    for sig in signals[:10]:
        print(format_alert(sig, release=rel))
        print()


if __name__ == "__main__":
    main()
