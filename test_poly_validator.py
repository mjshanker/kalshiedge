#!/usr/bin/env python3
"""test_poly_validator.py

Sprint 26 — Polymarket validation as signal.

Run:
  python3 test_poly_validator.py

Dependency-light (no pytest).
"""

from __future__ import annotations

import json
import os
import tempfile

from poly_validator import AgreementLevel, PolyValidator


def _assert(name: str, cond: bool) -> bool:
    status = "✓ PASS" if cond else "✗ FAIL"
    print(f"{status}: {name}")
    return bool(cond)


def test_strong_agreement_detection() -> bool:
    print("Strong agreement detection")
    with tempfile.TemporaryDirectory() as d:
        hist = os.path.join(d, "poly_hist.json")
        v = PolyValidator(history_path=hist)
        res = v.validate(p_model=0.65, p_market=0.55, poly_prob=0.62)  # +0.10, +0.07

        ok = True
        ok &= _assert("level == STRONG_AGREE", res.agreement_level == AgreementLevel.STRONG_AGREE)
        ok &= _assert("base adjustment == 1.4", abs(res.base_adjustment - 1.4) < 1e-9)
        print()
        return ok


def test_disagreement_detection() -> bool:
    print("Disagreement detection")
    with tempfile.TemporaryDirectory() as d:
        hist = os.path.join(d, "poly_hist.json")
        v = PolyValidator(history_path=hist)
        res = v.validate(p_model=0.62, p_market=0.54, poly_prob=0.45)  # +0.08, -0.09

        ok = True
        ok &= _assert("level == DISAGREE", res.agreement_level == AgreementLevel.DISAGREE)
        ok &= _assert("base adjustment == 0.6", abs(res.base_adjustment - 0.6) < 1e-9)
        print()
        return ok


def test_no_poly_data_handling() -> bool:
    print("No poly data handling")
    with tempfile.TemporaryDirectory() as d:
        hist = os.path.join(d, "poly_hist.json")
        v = PolyValidator(history_path=hist)
        res = v.validate(p_model=0.62, p_market=0.54, poly_prob=None)

        ok = True
        ok &= _assert("level == NO_POLY_DATA", res.agreement_level == AgreementLevel.NO_POLY_DATA)
        ok &= _assert("base adjustment == 1.0", abs(res.base_adjustment - 1.0) < 1e-9)
        print()
        return ok


def test_historical_accuracy_tracking() -> bool:
    print("Historical accuracy tracking")
    with tempfile.TemporaryDirectory() as d:
        hist = os.path.join(d, "poly_hist.json")
        v = PolyValidator(history_path=hist)

        # Before any history, shrink to 50%.
        res0 = v.validate(p_model=0.65, p_market=0.55, poly_prob=0.62)
        ok = True
        ok &= _assert("initial acc == 0.50", abs(res0.historical_accuracy - 0.50) < 1e-9)

        pid = "pred_1"
        v.log_validation(prediction_id=pid, agreement_level=AgreementLevel.STRONG_AGREE, ts="2026-01-01T00:00:00Z")
        updated = v.resolve_validation(prediction_id=pid, actual_correct=True)
        ok &= _assert("resolve returns True", updated is True)

        # Verify file updated.
        with open(hist, "r") as f:
            data = json.load(f)
        st = data.get("levels", {}).get("STRONG_AGREE", {})
        ok &= _assert("n incremented", int(st.get("n", 0)) == 1)
        ok &= _assert("correct incremented", int(st.get("correct", 0)) == 1)

        # Now validator should see 100% accuracy for STRONG_AGREE.
        v2 = PolyValidator(history_path=hist)
        res1 = v2.validate(p_model=0.65, p_market=0.55, poly_prob=0.62)
        ok &= _assert("acc == 1.00", abs(res1.historical_accuracy - 1.00) < 1e-9)
        ok &= _assert("blended adjustment >= base", res1.blended_adjustment >= res1.base_adjustment)
        print()
        return ok


def main() -> int:
    all_ok = True
    all_ok &= test_strong_agreement_detection()
    all_ok &= test_disagreement_detection()
    all_ok &= test_no_poly_data_handling()
    all_ok &= test_historical_accuracy_tracking()

    if all_ok:
        print("All poly validator tests passed!")
        return 0
    print("Some poly validator tests failed.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
