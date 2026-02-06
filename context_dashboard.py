"""Sprint 22 — Diagnostic dashboard for context flags.

Analyzes logged predictions grouped by context flags and computes:
- log score (cross-entropy)
- Brier score

Also emits lightweight recommendations for reweighting flags.

This is an offline report: it reads `data/predictions.json` via predictions_log.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from predictions_log import load_predictions


def _clip(p: float) -> float:
    return max(1e-6, min(1.0 - 1e-6, float(p)))


def log_score(p: float, y: int) -> float:
    p = _clip(p)
    return -(y * math.log(p) + (1 - y) * math.log(1 - p))


def brier(p: float, y: int) -> float:
    return (float(p) - float(y)) ** 2


@dataclass(frozen=True)
class FlagGroupReport:
    flag: str
    n: int
    log_score: float
    brier: float


def get_context_performance_report(min_n: int = 30) -> dict:
    preds = load_predictions()

    # Only settled games have outcomes.
    settled = [p for p in preds if p.get("settled") and p.get("outcome") is not None]

    per_flag: dict[str, list[tuple[float, int]]] = defaultdict(list)

    for p in settled:
        meta = p.get("meta") or {}
        flags = meta.get("context_flags") or []
        if not isinstance(flags, list):
            continue

        y = 1 if bool(p.get("outcome")) else 0
        prob = float(p.get("model_prob") or 0.5)

        for f in flags:
            per_flag[str(f)].append((prob, y))

    groups: list[FlagGroupReport] = []
    for flag, rows in per_flag.items():
        if len(rows) < min_n:
            continue
        ls = sum(log_score(prob, y) for prob, y in rows) / len(rows)
        br = sum(brier(prob, y) for prob, y in rows) / len(rows)
        groups.append(FlagGroupReport(flag=flag, n=len(rows), log_score=ls, brier=br))

    groups.sort(key=lambda g: g.log_score, reverse=True)

    # Recommendations (very simple): flags with materially worse log-score than global.
    global_ls = None
    if settled:
        global_ls = sum(log_score(float(p.get("model_prob") or 0.5), 1 if p.get("outcome") else 0) for p in settled) / len(
            settled
        )

    recs: list[str] = []
    if global_ls is not None:
        for g in groups:
            if g.log_score > global_ls + 0.03:
                recs.append(
                    f"Flag '{g.flag}' underperforms (log_score {g.log_score:.3f} vs global {global_ls:.3f}); consider reducing prior weight or increasing sigma when present."
                )
            elif g.log_score < global_ls - 0.03:
                recs.append(
                    f"Flag '{g.flag}' overperforms (log_score {g.log_score:.3f} vs global {global_ls:.3f}); consider modestly increasing prior weight when present."
                )

    return {
        "n_settled": len(settled),
        "global_log_score": global_ls,
        "groups": [g.__dict__ for g in groups],
        "recommendations": recs,
    }
