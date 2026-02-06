"""calibration_reporter.py

Sprint 33 — AUTO-CALIBRATION reporter

Produces lightweight summaries for debugging / daily digest.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from auto_calibrator import AutoCalibrator, DEFAULT_AUTO_CAL_PATH


@dataclass(frozen=True)
class BucketSummary:
    bucket_id: str
    n: int
    observed_rate: float
    brier: Optional[float]
    drifted: bool


def summarize_buckets(
    *,
    calibrator: Optional[AutoCalibrator] = None,
    path: Path = DEFAULT_AUTO_CAL_PATH,
    min_n: int = 20,
    limit: int = 20,
) -> List[BucketSummary]:
    cal = calibrator or AutoCalibrator(path=path)
    data: Dict[str, Any] = getattr(cal, "_data", {})  # intentionally best-effort
    buckets = (data.get("buckets") or {})

    rows: List[BucketSummary] = []
    for bid, b in buckets.items():
        n = int(b.get("n", 0) or 0)
        if n < int(min_n):
            continue
        successes = float(b.get("successes", 0) or 0)
        observed = successes / float(n) if n > 0 else 0.5
        brier_sum = float(b.get("brier_sum", 0.0) or 0.0)
        brier = (brier_sum / float(n)) if n > 0 else None
        rows.append(
            BucketSummary(
                bucket_id=str(bid),
                n=n,
                observed_rate=float(observed),
                brier=float(brier) if brier is not None else None,
                drifted=bool(b.get("drifted", False)),
            )
        )

    # Sort: drifted first, then largest n
    rows.sort(key=lambda r: (not r.drifted, -r.n))
    return rows[: int(limit)]


def format_report(rows: List[BucketSummary]) -> str:
    if not rows:
        return "AUTO-CAL: no buckets (or below min_n)"

    lines = ["AUTO-CAL buckets (top):"]
    for r in rows:
        drift = "DRIFT" if r.drifted else "ok"
        brier = f"{r.brier:.3f}" if r.brier is not None else "na"
        lines.append(f"- {drift} n={r.n:4d} obs={r.observed_rate:.2f} brier={brier} | {r.bucket_id}")
    return "\n".join(lines)
