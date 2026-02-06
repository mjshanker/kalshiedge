#!/usr/bin/env python3
"""Tests for econ_scanner safeguards (Sprint 29).

Run:
    python3 test_econ_scanner.py
"""

from datetime import datetime, timedelta, timezone

from econ_scanner import (
    MAX_DAYS_OUT,
    SERIES_CPI_MOM,
    SERIES_GDP,
    _parse_gdp_quarter_from_title,
    _quarter_end_utc,
    _skip_reason_for_market,
    parse_release_datetime_from_ticker,
)


def _assert(cond: bool, msg: str):
    if not cond:
        raise AssertionError(msg)


def test_ticker_date_parsing_gdp_day_level():
    dt = parse_release_datetime_from_ticker(ticker="KXGDP-26JAN30", series_ticker=SERIES_GDP)
    _assert(dt is not None, "Expected GDP ticker to parse")
    _assert(dt == datetime(2026, 1, 30, tzinfo=timezone.utc), f"Unexpected dt: {dt}")

    # Real market tickers often include additional suffixes.
    dt2 = parse_release_datetime_from_ticker(ticker="KXGDP-26JAN30-T4", series_ticker=SERIES_GDP)
    _assert(dt2 == dt, f"Unexpected dt for suffixed ticker: {dt2}")


def test_ticker_date_parsing_cpi_month_level_rolls_forward():
    # CPI tickers are month-only; we approximate release as the 12th of the following month.
    dt = parse_release_datetime_from_ticker(ticker="KXCPI-26JAN", series_ticker=SERIES_CPI_MOM)
    _assert(dt is not None, "Expected CPI ticker to parse")
    _assert(dt == datetime(2026, 2, 12, tzinfo=timezone.utc), f"Unexpected dt: {dt}")


def test_past_close_markets_are_filtered():
    now = datetime(2026, 2, 1, tzinfo=timezone.utc)
    release_dt = now - timedelta(days=1)
    skip, reason, _days_out = _skip_reason_for_market(release_dt=release_dt, now=now)
    _assert(skip is True, "Expected market to be skipped")
    _assert("past" in reason.lower(), f"Unexpected reason: {reason}")


def test_far_future_markets_are_filtered():
    now = datetime(2026, 2, 1, tzinfo=timezone.utc)
    release_dt = now + timedelta(days=MAX_DAYS_OUT + 10)
    skip, reason, days_out = _skip_reason_for_market(release_dt=release_dt, now=now)
    _assert(skip is True, "Expected far-future market to be skipped")
    _assert(days_out is not None and days_out > MAX_DAYS_OUT, "Expected days_out > MAX_DAYS_OUT")
    _assert("too far" in reason.lower(), f"Unexpected reason: {reason}")


def test_release_must_be_current_or_next_month():
    # Construct a case where the date is within MAX_DAYS_OUT but still not in current/next month.
    # Jan 31 -> Mar 1 is ~29 days out, but March is neither Jan nor Feb.
    now = datetime(2026, 1, 31, tzinfo=timezone.utc)
    release_dt = datetime(2026, 3, 1, tzinfo=timezone.utc)
    skip, reason, _days_out = _skip_reason_for_market(release_dt=release_dt, now=now)
    _assert(skip is True, "Expected release-month filter to skip")
    _assert("current/next" in reason.lower(), f"Unexpected reason: {reason}")


def test_gdp_quarter_must_have_ended_helpers():
    title = "Will **real GDP** increase by more than 4% in Q4 2025?"
    qinfo = _parse_gdp_quarter_from_title(title)
    _assert(qinfo == (2025, 4), f"Unexpected quarter parse: {qinfo}")

    q_end = _quarter_end_utc(2025, 4)
    _assert(q_end == datetime(2025, 12, 31, 23, 59, 59, tzinfo=timezone.utc), f"Unexpected q_end: {q_end}")


def main() -> bool:
    tests = [
        ("ticker_date_gdp", test_ticker_date_parsing_gdp_day_level),
        ("ticker_date_cpi", test_ticker_date_parsing_cpi_month_level_rolls_forward),
        ("past_close_filtered", test_past_close_markets_are_filtered),
        ("far_future_filtered", test_far_future_markets_are_filtered),
        ("release_month_filter", test_release_must_be_current_or_next_month),
        ("gdp_quarter_helpers", test_gdp_quarter_must_have_ended_helpers),
    ]

    print("=" * 60)
    print("Econ Scanner Safeguards Tests")
    print("=" * 60)

    passed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"✓ PASS: {name}")
            passed += 1
        except Exception as e:
            print(f"✗ FAIL: {name}: {e}")

    print("=" * 60)
    print(f"{passed}/{len(tests)} tests passed")
    print("=" * 60)

    return passed == len(tests)


if __name__ == "__main__":
    ok = main()
    raise SystemExit(0 if ok else 1)
