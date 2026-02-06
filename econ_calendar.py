"""Economic release calendar utilities.

Primary mode: a CSV-backed schedule (recommended).
Fallback: a rough heuristic schedule for key releases.

CLI (Part 7):
    python3 econ_calendar.py --next
    python3 econ_calendar.py --week

CSV format (data/econ_calendar.csv):
    release,datetime_utc,source,notes
Example:
    CPI,2026-02-12T13:30:00Z,Cleveland Fed,

All datetimes are stored/returned as UTC-aware.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional


DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_CSV_PATH = DATA_DIR / "econ_calendar.csv"


@dataclass(frozen=True)
class EconomicRelease:
    release: str
    datetime_utc: datetime
    source: str
    notes: str = ""


def parse_datetime_utc(s: str) -> datetime:
    s = s.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def load_calendar_csv(path: Path = DEFAULT_CSV_PATH) -> list[EconomicRelease]:
    if not path.exists():
        return []

    out: list[EconomicRelease] = []
    with path.open("r", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            release = (row.get("release") or "").strip()
            dt = (row.get("datetime_utc") or "").strip()
            source = (row.get("source") or "").strip()
            notes = (row.get("notes") or "").strip()
            if not release or not dt:
                continue
            out.append(
                EconomicRelease(
                    release=release,
                    datetime_utc=parse_datetime_utc(dt),
                    source=source,
                    notes=notes,
                )
            )

    out.sort(key=lambda x: x.datetime_utc)
    return out


def get_upcoming_releases(
    *,
    now: Optional[datetime] = None,
    horizon: timedelta = timedelta(days=14),
    csv_path: Path = DEFAULT_CSV_PATH,
) -> list[EconomicRelease]:
    now = now or datetime.now(timezone.utc)

    releases = load_calendar_csv(csv_path)
    if releases:
        return [r for r in releases if now <= r.datetime_utc <= now + horizon]

    return _heuristic_schedule(now=now, horizon=horizon)


def _heuristic_schedule(*, now: datetime, horizon: timedelta) -> list[EconomicRelease]:
    # Typical US macro releases are 13:30 UTC (8:30 ET).
    def at_1330(d: datetime) -> datetime:
        return d.replace(hour=13, minute=30, second=0, microsecond=0)

    upcoming: list[EconomicRelease] = []

    nf = _first_friday(now)
    upcoming.append(EconomicRelease("Nonfarm Payrolls", at_1330(nf), "ADP/Claims"))

    cpi_day = _next_day_of_month(now, 12)
    upcoming.append(EconomicRelease("CPI", at_1330(cpi_day), "Cleveland Fed"))
    upcoming.append(EconomicRelease("Core CPI", at_1330(cpi_day), "Cleveland Fed"))

    pce_day = _next_day_of_month(now, 28)
    upcoming.append(EconomicRelease("PCE", at_1330(pce_day), "Cleveland Fed"))

    gdp_day = _next_quarterly_anchor(now, day=25)
    upcoming.append(EconomicRelease("GDP", at_1330(gdp_day), "Atlanta Fed GDPNow"))

    upcoming = [r for r in upcoming if now <= r.datetime_utc <= now + horizon]
    upcoming.sort(key=lambda x: x.datetime_utc)
    return upcoming


def _first_friday(now: datetime) -> datetime:
    y, m = now.year, now.month
    first = datetime(y, m, 1, tzinfo=timezone.utc)
    delta = (4 - first.weekday()) % 7
    ff = first + timedelta(days=delta)

    if ff >= now.replace(hour=0, minute=0, second=0, microsecond=0):
        return ff

    if m == 12:
        y += 1
        m = 1
    else:
        m += 1
    first = datetime(y, m, 1, tzinfo=timezone.utc)
    delta = (4 - first.weekday()) % 7
    return first + timedelta(days=delta)


def _next_day_of_month(now: datetime, day: int) -> datetime:
    y, m = now.year, now.month

    def mk(yy: int, mm: int) -> datetime:
        try:
            return datetime(yy, mm, day, tzinfo=timezone.utc)
        except ValueError:
            for d in range(31, 27, -1):
                try:
                    return datetime(yy, mm, d, tzinfo=timezone.utc)
                except ValueError:
                    continue
            return datetime(yy, mm, 28, tzinfo=timezone.utc)

    c = mk(y, m)
    if c >= now.replace(hour=0, minute=0, second=0, microsecond=0):
        return c

    if m == 12:
        y += 1
        m = 1
    else:
        m += 1
    return mk(y, m)


def _next_quarterly_anchor(now: datetime, day: int = 25) -> datetime:
    months = [1, 4, 7, 10]
    y = now.year

    candidates = []
    for yy in (y, y + 1):
        for mm in months:
            try:
                candidates.append(datetime(yy, mm, day, tzinfo=timezone.utc))
            except ValueError:
                candidates.append(datetime(yy, mm, 1, tzinfo=timezone.utc))

    future = [c for c in candidates if c >= now.replace(hour=0, minute=0, second=0, microsecond=0)]
    future.sort()
    return future[0]


# ----------------- CLI -----------------


def _fmt(r: EconomicRelease) -> str:
    return f"{r.datetime_utc.isoformat()} | {r.release} | {r.source}" + (f" | {r.notes}" if r.notes else "")


def main():
    p = argparse.ArgumentParser(description="Economic release calendar")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--next", action="store_true", help="show next upcoming release")
    g.add_argument("--week", action="store_true", help="show releases in next 7 days")
    args = p.parse_args()

    now = datetime.now(timezone.utc)

    if args.next:
        upcoming = get_upcoming_releases(now=now, horizon=timedelta(days=30))
        if not upcoming:
            print("No upcoming releases found")
            return
        print(_fmt(upcoming[0]))
        return

    if args.week:
        upcoming = get_upcoming_releases(now=now, horizon=timedelta(days=7))
        if not upcoming:
            print("No releases in next week")
            return
        for r in upcoming:
            print(_fmt(r))


if __name__ == "__main__":
    main()
