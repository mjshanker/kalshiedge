#!/usr/bin/env python3
"""Validation tests for econ modules.

Run:
    python3 test_econ.py

Stop-condition coverage:
- Cleveland Fed parsing helper logic works
- Edge model probabilities are sensible (Part 4 test criteria)
"""

from datetime import timezone

from econ_client import _extract_asof_date, _extract_latest_series_values
from models.econ_model import normal_prob_above


def _assert(cond: bool, msg: str):
    if not cond:
        raise AssertionError(msg)


def _approx(x: float, y: float, tol: float = 0.03) -> bool:
    return abs(x - y) <= tol


def test_extract_asof_date_from_cleveland_json():
    sample = [
        {
            "chart": {"_comment": "2026-01-30 00:00"},
            "dataset": [{"seriesname": "CPI Inflation", "data": [{"value": "1.2"}]}],
        }
    ]
    dt = _extract_asof_date(sample)
    _assert(dt is not None, "Expected a parsed datetime")
    _assert(dt.year == 2026 and dt.month == 1 and dt.day == 30, "Unexpected date")
    _assert(dt.tzinfo == timezone.utc, "Expected UTC tzinfo")


def test_extract_latest_series_values_scans_backwards_and_skips_blanks():
    sample = [
        {
            "chart": {"_comment": "2026-01-01 00:00"},
            "dataset": [
                {"seriesname": "CPI Inflation", "data": [{"value": ""}, {"value": "2.0"}]},
                {
                    "seriesname": "Core CPI Inflation",
                    "data": [{"value": ""}, {"value": ""}, {"value": "3.0"}],
                },
            ],
        },
        {
            "chart": {"_comment": "2026-01-02 00:00"},
            "dataset": [
                {"seriesname": "CPI Inflation", "data": [{"value": ""}, {"value": ""}, {"value": "2.5"}]},
                {"seriesname": "Core CPI Inflation", "data": [{"value": ""}]},
            ],
        },
    ]

    out = _extract_latest_series_values(sample, {"cpi": "CPI Inflation", "core": "Core CPI Inflation"})
    _assert(out["cpi"] == 2.5, "CPI should come from most recent chart")
    _assert(out["core"] == 3.0, "Core CPI should fall back to older chart")


def test_normal_probability_criteria_part4():
    # Test criteria:
    # | Nowcast | Threshold | Std Dev | Expected Prob |
    # | 3.1%    | 3.0%      | 0.1     | ~84% above |
    # | 3.1%    | 3.2%      | 0.1     | ~16% above |
    # | 2.5%    | 2.5%      | 0.5     | ~50% above |

    p1 = normal_prob_above(3.1, 3.0, 0.1)
    _assert(_approx(p1, 0.841, tol=0.04), f"Expected ~0.84, got {p1}")

    p2 = normal_prob_above(3.1, 3.2, 0.1)
    _assert(_approx(p2, 0.159, tol=0.04), f"Expected ~0.16, got {p2}")

    p3 = normal_prob_above(2.5, 2.5, 0.5)
    _assert(_approx(p3, 0.5, tol=0.02), f"Expected ~0.50, got {p3}")


def main():
    tests = [
        ("asof_date", test_extract_asof_date_from_cleveland_json),
        ("latest_series_values", test_extract_latest_series_values_scans_backwards_and_skips_blanks),
        ("normal_probability", test_normal_probability_criteria_part4),
    ]

    print("=" * 60)
    print("Econ Tests")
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
