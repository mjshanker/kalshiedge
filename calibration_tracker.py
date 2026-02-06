"""calibration_tracker.py

Sprint 23 — Model Calibration Loop

Maintains a lightweight calibration history keyed by a discrete context:
  - sport
  - game_phase
  - margin_bucket
  - edge_size
  - time_remaining
  - favorite_status

The tracker stores:
  - pending predictions (by prediction_id)
  - resolved context aggregates (Brier + accuracy)

It supports partial matching (dropping dimensions) when an exact context
aggregate is not available.

This module is intentionally dependency-light (stdlib only).
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


DATA_DIR = Path(__file__).parent / "data"
DEFAULT_HISTORY_PATH = DATA_DIR / "calibration_history.json"
DEFAULT_PREDICTIONS_PATH = DATA_DIR / "predictions.json"


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(x)))


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True))
    tmp.replace(path)


def _parse_score_from_state(game_state: str) -> Optional[Tuple[int, int]]:
    # Accept "... | 78-81" and similar.
    if not game_state:
        return None
    m = re.search(r"\b(\d{1,3})\s*[-:]\s*(\d{1,3})\b", str(game_state))
    if not m:
        return None
    try:
        a, b = int(m.group(1)), int(m.group(2))
        return a, b
    except Exception:
        return None


def _parse_clock_mmss(game_state: str) -> Optional[Tuple[int, int]]:
    # Finds first occurrence of MM:SS
    if not game_state:
        return None
    m = re.search(r"\b(\d{1,2}):(\d{2})\b", str(game_state))
    if not m:
        return None
    try:
        return int(m.group(1)), int(m.group(2))
    except Exception:
        return None


def _bucket_margin(abs_margin: Optional[int]) -> str:
    if abs_margin is None:
        return "unknown"
    if abs_margin >= 15:
        return "blowout_15plus"
    if 8 <= abs_margin <= 14:
        return "comfortable_8to14"
    if 4 <= abs_margin <= 7:
        return "close_4to7"
    return "nail_biter_0to3"


def _bucket_edge(edge_pct: Optional[float]) -> str:
    if edge_pct is None:
        return "unknown"
    e = float(edge_pct)
    if e >= 12.0:
        return "large_12plus"
    if e >= 8.0:
        return "medium_8to12"
    if e >= 5.0:
        return "small_5to8"
    # out of spec but avoids dropping dimension entirely
    return "tiny_under5"


def _bucket_time_remaining(minutes_remaining: Optional[float]) -> str:
    if minutes_remaining is None:
        return "na"
    m = float(minutes_remaining)
    if m > 20.0:
        return "early_20plus_min"
    if m > 10.0:
        return "mid_10to20_min"
    if m > 5.0:
        return "late_5to10_min"
    return "crunch_under5_min"


def _favorite_status(entry_price: Optional[float]) -> str:
    if entry_price is None:
        return "unknown"
    p = float(entry_price)
    if p >= 0.55:
        return "betting_favorite"
    if p <= 0.45:
        return "betting_underdog"
    return "pick_em"


def _sport_norm(sport: Optional[str]) -> str:
    s = (sport or "").strip().lower()
    if s in {"ncaab", "college", "cbb"}:
        return "cbb"
    return s or "unknown"


def _phase_from_state(sport: str, game_state: str, extra: Optional[dict] = None) -> str:
    s = _sport_norm(sport)
    gs = str(game_state or "")
    extra = extra or {}

    # Explicit markers
    if re.search(r"\bOT\b", gs, re.IGNORECASE):
        return "ot"

    if s in {"nba", "cbb"}:
        m = re.search(r"\bQ\s*(\d)\b", gs, re.IGNORECASE)
        if m:
            q = int(m.group(1))
            if q >= 1 and q <= 4:
                return f"q{q}"
        # Some feeds may say "Halftime" etc.
        return "unknown"

    if s == "nfl":
        m = re.search(r"\bQ\s*(\d)\b", gs, re.IGNORECASE)
        if m:
            q = int(m.group(1))
            if q >= 1 and q <= 4:
                return f"q{q}"
        return "unknown"

    if s == "soccer":
        # common: H1 / H2
        if re.search(r"\bH\s*1\b", gs, re.IGNORECASE):
            return "h1"
        if re.search(r"\bH\s*2\b", gs, re.IGNORECASE):
            return "h2"
        # fallback based on minutes if present
        m = re.search(r"\b(\d{1,3})\b\s*'", gs)
        if m:
            minute = int(m.group(1))
            return "h1" if minute <= 45 else "h2"
        return "unknown"

    if s == "ufc":
        m = re.search(r"\bR(?:ound)?\s*(\d)\b", gs, re.IGNORECASE)
        if m:
            r = int(m.group(1))
            if 1 <= r <= 3:
                return f"round{r}"
        return "unknown"

    if s == "tennis":
        m = re.search(r"\bSet\s*(\d)\b", gs, re.IGNORECASE)
        if m:
            st = int(m.group(1))
            if 1 <= st <= 5:
                return f"set{min(st,3)}"  # spec: set1-set3
        return "unknown"

    if s == "econ":
        # Econ signals are pre/post release.
        if str(extra.get("econ_phase") or "").lower() in {"pre", "pre_release"}:
            return "pre_release"
        if str(extra.get("econ_phase") or "").lower() in {"post", "post_release"}:
            return "post_release"
        if re.search(r"\bpre\b", gs, re.IGNORECASE):
            return "pre_release"
        if re.search(r"\bpost\b", gs, re.IGNORECASE):
            return "post_release"
        return "unknown"

    return "unknown"


def _minutes_remaining_from_state(sport: str, game_state: str) -> Optional[float]:
    """Approximate minutes remaining in game from the human display state.

    Used only for bucketing; precision is not critical.
    """

    s = _sport_norm(sport)
    mmss = _parse_clock_mmss(game_state)
    if not mmss:
        return None
    mm, ss = mmss
    clock_min = mm + ss / 60.0

    if s in {"nba", "cbb"}:
        m = re.search(r"\bQ\s*(\d)\b", str(game_state), re.IGNORECASE)
        if not m:
            return None
        q = int(m.group(1))
        # 12 minutes per quarter
        remaining_quarters = max(0, 4 - q)
        return remaining_quarters * 12.0 + clock_min

    if s == "nfl":
        m = re.search(r"\bQ\s*(\d)\b", str(game_state), re.IGNORECASE)
        if not m:
            return None
        q = int(m.group(1))
        remaining_quarters = max(0, 4 - q)
        return remaining_quarters * 15.0 + clock_min

    if s == "ufc":
        m = re.search(r"\bR(?:ound)?\s*(\d)\b", str(game_state), re.IGNORECASE)
        if not m:
            return None
        r = int(m.group(1))
        remaining_rounds = max(0, 3 - r)
        return remaining_rounds * 5.0 + clock_min

    if s == "soccer":
        # no consistent clock parsing; treat as unknown
        return None

    if s == "tennis":
        return None

    return None


@dataclass
class ContextKey:
    sport: str
    game_phase: str
    margin_bucket: str
    edge_size: str
    time_remaining: str
    favorite_status: str

    def as_dict(self) -> Dict[str, str]:
        return {
            "sport": self.sport,
            "game_phase": self.game_phase,
            "margin_bucket": self.margin_bucket,
            "edge_size": self.edge_size,
            "time_remaining": self.time_remaining,
            "favorite_status": self.favorite_status,
        }

    def to_str(self) -> str:
        # stable string key
        return "|".join(
            [
                self.sport,
                self.game_phase,
                self.margin_bucket,
                self.edge_size,
                self.time_remaining,
                self.favorite_status,
            ]
        )

    @staticmethod
    def from_str(s: str) -> "ContextKey":
        parts = (s or "").split("|")
        parts += ["unknown"] * (6 - len(parts))
        return ContextKey(
            sport=parts[0],
            game_phase=parts[1],
            margin_bucket=parts[2],
            edge_size=parts[3],
            time_remaining=parts[4],
            favorite_status=parts[5],
        )

    # Sprint 33: stable AUTO-CAL bucket ids
    def to_bucket_id(self, *, p_model: float, bin_size: float = 0.05) -> str:
        """Return a stable bucket id for Sprint 33 AUTO-CALIBRATION.

        bucket_id := <context_key>|pbin=<bin_center>

        Note: AutoCalibrator uses the same format to avoid mismatches.
        """

        bs = float(bin_size) if float(bin_size) > 0 else 0.05
        p = _clamp(float(p_model), 0.0, 1.0)
        idx = int(p / bs)
        center = (idx * bs) + (bs / 2.0)
        center = _clamp(center, bs / 2.0, 1.0 - bs / 2.0)
        return f"{self.to_str()}|pbin={center:.2f}"


class CalibrationTracker:
    def __init__(
        self,
        history_path: Path | str = DEFAULT_HISTORY_PATH,
        predictions_path: Path | str = DEFAULT_PREDICTIONS_PATH,
        min_samples_full: int = 20,
    ):
        self.history_path = Path(history_path)
        self.predictions_path = Path(predictions_path)
        self.min_samples_full = int(min_samples_full)
        self._history = self._load_history()

        # Best-effort backfill (safe to skip if file absent)
        try:
            self.backfill_from_predictions_if_available()
        except Exception:
            pass

    # -----------------
    # Persistence
    # -----------------

    def _load_history(self) -> dict:
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.history_path.exists():
            base = {"version": 1, "contexts": {}, "pending": {}, "resolved_ids": {}}
            _atomic_write_json(self.history_path, base)
            return base
        try:
            data = json.loads(self.history_path.read_text())
            if "contexts" not in data:
                data["contexts"] = {}
            if "pending" not in data:
                data["pending"] = {}
            if "resolved_ids" not in data:
                data["resolved_ids"] = {}
            if "version" not in data:
                data["version"] = 1
            return data
        except Exception:
            return {"version": 1, "contexts": {}, "pending": {}, "resolved_ids": {}}

    def _save(self) -> None:
        _atomic_write_json(self.history_path, self._history)

    # -----------------
    # Context extraction
    # -----------------

    def extract_context(
        self,
        *,
        sport: str,
        game_state: str,
        edge_pct: Optional[float],
        entry_price: Optional[float],
        extra: Optional[dict] = None,
    ) -> ContextKey:
        sport_n = _sport_norm(sport)
        phase = _phase_from_state(sport_n, game_state, extra=extra)

        score = _parse_score_from_state(game_state)
        abs_margin = abs(score[0] - score[1]) if score else None
        margin_bucket = _bucket_margin(abs_margin)

        edge_bucket = _bucket_edge(edge_pct)

        minutes_remaining = _minutes_remaining_from_state(sport_n, game_state)
        time_bucket = _bucket_time_remaining(minutes_remaining)

        fav = _favorite_status(entry_price)

        return ContextKey(
            sport=sport_n,
            game_phase=phase,
            margin_bucket=margin_bucket,
            edge_size=edge_bucket,
            time_remaining=time_bucket,
            favorite_status=fav,
        )

    # -----------------
    # Lookup / partial match
    # -----------------

    def _iter_fallback_keys(self, key: ContextKey) -> Iterable[Tuple[str, List[str]]]:
        """Yield (key_str, dropped_dims) from most-specific to least-specific."""

        dims = [
            "sport",
            "game_phase",
            "margin_bucket",
            "edge_size",
            "time_remaining",
            "favorite_status",
        ]
        values = key.as_dict()

        # order to drop (least important first)
        drop_order = ["time_remaining", "margin_bucket", "favorite_status", "edge_size", "game_phase"]

        # exact
        yield (ContextKey(**values).to_str(), [])

        current = dict(values)
        dropped: List[str] = []
        for d in drop_order:
            current[d] = "any"
            dropped.append(d)
            yield (ContextKey(**current).to_str(), list(dropped))

        # final fallback: sport only
        current = {k: (values["sport"] if k == "sport" else "any") for k in dims}
        yield (ContextKey(**current).to_str(), ["all_but_sport"])

    def get_context_stats(self, key: ContextKey) -> Optional[dict]:
        ctxs = self._history.get("contexts", {})
        for k_str, dropped in self._iter_fallback_keys(key):
            st = ctxs.get(k_str)
            if st:
                st = dict(st)
                st["matched_key"] = k_str
                st["dropped_dims"] = dropped
                return st
        return None

    def get_calibration_multiplier(self, key: ContextKey) -> float:
        """Return a confidence multiplier in ~[0.7, 1.2].

        Uses (normalized) Brier vs baseline 0.25 and shrinks with sample size.
        """

        st = self.get_context_stats(key)
        if not st:
            return 1.0

        n = float(st.get("n", 0) or 0)
        brier_sum = float(st.get("brier_sum", 0.0) or 0.0)
        if n <= 0:
            return 1.0

        brier = brier_sum / n
        # baseline for random-ish 50/50 is 0.25. Lower is better.
        raw = 1.0 - (brier - 0.25)
        raw = _clamp(raw, 0.5, 1.5)

        # shrink toward 1.0 when sample size small
        w = _clamp(n / float(self.min_samples_full), 0.0, 1.0)
        mult = 1.0 + w * (raw - 1.0)
        return float(_clamp(mult, 0.7, 1.2))

    # -----------------
    # Logging and resolving
    # -----------------

    def log_prediction(
        self,
        *,
        prediction_id: str,
        sport: str,
        game_state: str,
        edge_pct: Optional[float],
        entry_price: Optional[float],
        p_win: float,
        ts: Optional[str] = None,
        extra: Optional[dict] = None,
        # Sprint 31: enrich pending calibration logs
        confidence_score: Optional[float] = None,
        confidence_tier: Optional[str] = None,
        calibration_score: Optional[float] = None,
        suggested_bet: Optional[str] = None,
    ) -> ContextKey:
        """Record a pending prediction for later resolution."""

        # If already resolved (shouldn't happen in normal flow), skip.
        if str(prediction_id) in (self._history.get("resolved_ids", {}) or {}):
            key = self.extract_context(
                sport=sport,
                game_state=game_state,
                edge_pct=edge_pct,
                entry_price=entry_price,
                extra=extra,
            )
            return key

        key = self.extract_context(
            sport=sport,
            game_state=game_state,
            edge_pct=edge_pct,
            entry_price=entry_price,
            extra=extra,
        )

        self._history.setdefault("pending", {})[str(prediction_id)] = {
            "ts": ts or _utcnow_iso(),
            "context": key.as_dict(),
            "context_key": key.to_str(),
            "p_win": float(p_win),
            "entry_price": float(entry_price) if entry_price is not None else None,
            "edge_pct": float(edge_pct) if edge_pct is not None else None,
            "sport": _sport_norm(sport),
            # Sprint 31 enrichment
            "confidence_score": float(confidence_score) if confidence_score is not None else None,
            "confidence_tier": str(confidence_tier) if confidence_tier is not None else None,
            "calibration_score": float(calibration_score) if calibration_score is not None else None,
            "suggested_bet": str(suggested_bet) if suggested_bet is not None else None,
        }
        self._save()
        return key

    def resolve_prediction(
        self,
        *,
        prediction_id: str,
        actual_win: bool,
        ts: Optional[str] = None,
    ) -> bool:
        """Resolve a previously logged prediction.

        Returns True if it was found and resolved.
        """

        pid = str(prediction_id)
        pending = self._history.get("pending", {})
        rec = pending.get(pid)
        if not rec:
            return False

        p_win = float(rec.get("p_win", 0.5) or 0.5)
        y = 1.0 if bool(actual_win) else 0.0
        brier = (p_win - y) ** 2
        correct = (p_win >= 0.5) == bool(actual_win)

        ctx_key = str(rec.get("context_key") or "")
        if not ctx_key:
            # reconstruct from dict
            ctx = rec.get("context") or {}
            key_obj = ContextKey(
                sport=str(ctx.get("sport") or "unknown"),
                game_phase=str(ctx.get("game_phase") or "unknown"),
                margin_bucket=str(ctx.get("margin_bucket") or "unknown"),
                edge_size=str(ctx.get("edge_size") or "unknown"),
                time_remaining=str(ctx.get("time_remaining") or "na"),
                favorite_status=str(ctx.get("favorite_status") or "unknown"),
            )
            ctx_key = key_obj.to_str()

        ctxs = self._history.setdefault("contexts", {})

        # Update exact context + a few generalized aggregates ("any" dimensions)
        key_obj = ContextKey.from_str(ctx_key)
        for k_str, _dropped in self._iter_fallback_keys(key_obj):
            st = ctxs.get(k_str) or {
                "n": 0,
                "correct": 0,
                "brier_sum": 0.0,
                "last_ts": None,
            }
            st["n"] = int(st.get("n", 0) or 0) + 1
            st["correct"] = int(st.get("correct", 0) or 0) + (1 if correct else 0)
            st["brier_sum"] = float(st.get("brier_sum", 0.0) or 0.0) + float(brier)
            st["last_ts"] = ts or _utcnow_iso()
            ctxs[k_str] = st

        # mark resolved and remove pending
        self._history.setdefault("resolved_ids", {})[pid] = True
        pending.pop(pid, None)
        self._history["pending"] = pending
        self._save()
        return True

    # -----------------
    # Backfill
    # -----------------

    def backfill_from_predictions_if_available(self) -> int:
        """Backfill calibration aggregates from data/predictions.json.

        Only uses settled predictions. Does not duplicate already-resolved
        predictions: if a prediction id is in pending, it will be resolved;
        otherwise it is ignored (we don't keep a separate resolved-id set
        in this simple version).

        Returns number of predictions resolved during backfill.
        """

        if not self.predictions_path.exists():
            return 0
        try:
            preds = json.loads(self.predictions_path.read_text())
        except Exception:
            return 0

        resolved = 0
        resolved_ids = self._history.get("resolved_ids", {}) or {}
        for p in preds:
            if not p.get("settled"):
                continue
            pid = str(p.get("id") or "")
            if not pid:
                continue
            if pid in resolved_ids:
                continue

            # If not pending yet, log a synthetic pending record and resolve.
            if pid not in (self._history.get("pending", {}) or {}):
                sport = p.get("sport")
                game_state = p.get("game_state")
                edge_pct = p.get("edge_pct")
                entry_price = p.get("entry_price")

                # p_win is probability of the side we recommended.
                side = str(p.get("recommended_side") or "YES").upper()
                p_home = float(p.get("model_prob") or 0.5)
                p_win = (1.0 - p_home) if side == "NO" else p_home

                self.log_prediction(
                    prediction_id=pid,
                    sport=str(sport or "unknown"),
                    game_state=str(game_state or ""),
                    edge_pct=float(edge_pct) if edge_pct is not None else None,
                    entry_price=float(entry_price) if entry_price is not None else None,
                    p_win=float(p_win),
                    ts=str(p.get("timestamp") or None),
                )

            # Actual win means: recommended side won
            actual_win = bool(p.get("correct"))
            if self.resolve_prediction(prediction_id=pid, actual_win=actual_win, ts=str(p.get("timestamp") or None)):
                resolved += 1

        return resolved

    # -----------------
    # Reporting
    # -----------------

    def pending_count(self) -> int:
        return len(self._history.get("pending", {}) or {})

    def contexts(self) -> List[Tuple[str, dict]]:
        ctxs = self._history.get("contexts", {}) or {}
        return sorted(ctxs.items(), key=lambda kv: int(kv[1].get("n", 0) or 0), reverse=True)

    def report(self, top_n: int = 12) -> dict:
        ctxs = self._history.get("contexts", {}) or {}
        n_total = 0
        correct_total = 0
        brier_sum = 0.0
        by_sport: Dict[str, Dict[str, float]] = {}

        for k, st in ctxs.items():
            n = int(st.get("n", 0) or 0)
            c = int(st.get("correct", 0) or 0)
            b = float(st.get("brier_sum", 0.0) or 0.0)
            n_total += n
            correct_total += c
            brier_sum += b

            sport = ContextKey.from_str(k).sport
            ss = by_sport.get(sport) or {"n": 0, "correct": 0, "brier_sum": 0.0}
            ss["n"] += n
            ss["correct"] += c
            ss["brier_sum"] += b
            by_sport[sport] = ss

        overall = {
            "n": n_total,
            "accuracy": (correct_total / n_total) if n_total else None,
            "brier": (brier_sum / n_total) if n_total else None,
            "pending": self.pending_count(),
        }

        by_sport_out = {}
        for s, st in by_sport.items():
            n = float(st["n"])
            by_sport_out[s] = {
                "n": int(n),
                "accuracy": (float(st["correct"]) / n) if n else None,
                "brier": (float(st["brier_sum"]) / n) if n else None,
            }

        top_contexts = []
        for k, st in self.contexts()[: int(top_n)]:
            n = int(st.get("n", 0) or 0)
            c = int(st.get("correct", 0) or 0)
            b = float(st.get("brier_sum", 0.0) or 0.0)
            top_contexts.append(
                {
                    "context": k,
                    "n": n,
                    "accuracy": (c / n) if n else None,
                    "brier": (b / n) if n else None,
                }
            )

        return {"overall": overall, "by_sport": by_sport_out, "top_contexts": top_contexts}

    def format_digest_section(self, top_n: int = 5) -> str:
        rep = self.report(top_n=top_n)
        o = rep["overall"]
        acc = o["accuracy"]
        brier = o["brier"]

        lines = [
            "<b>Calibration:</b>",
            f"Resolved: {o['n']} | Pending: {o['pending']}",
            f"Overall accuracy: {f'{100*acc:.1f}%' if acc is not None else 'N/A'}",
            f"Overall Brier: {f'{brier:.3f}' if brier is not None else 'N/A'}",
        ]

        if rep["top_contexts"]:
            lines.append("Top contexts:")
            for tc in rep["top_contexts"][:top_n]:
                ctx = tc["context"]
                n = tc["n"]
                a = tc["accuracy"]
                br = tc["brier"]
                lines.append(
                    f"  <code>{ctx}</code> — n={n}, acc={f'{100*a:.0f}%' if a is not None else 'N/A'}, brier={f'{br:.3f}' if br is not None else 'N/A'}"
                )

        return "\n".join(lines)


def _cmd_report(args: argparse.Namespace) -> None:
    tr = CalibrationTracker(history_path=args.history)
    rep = tr.report(top_n=args.top)
    print(json.dumps(rep, indent=2))


def _cmd_contexts(args: argparse.Namespace) -> None:
    tr = CalibrationTracker(history_path=args.history)
    for k, st in tr.contexts()[: args.top]:
        n = int(st.get("n", 0) or 0)
        c = int(st.get("correct", 0) or 0)
        b = float(st.get("brier_sum", 0.0) or 0.0)
        acc = (c / n) if n else None
        br = (b / n) if n else None
        print(f"{k}  n={n}  acc={acc:.3f}  brier={br:.3f}" if acc is not None and br is not None else f"{k}  n={n}")


def _cmd_pending(args: argparse.Namespace) -> None:
    tr = CalibrationTracker(history_path=args.history)
    pending = tr._history.get("pending", {}) or {}
    print(f"Pending: {len(pending)}")
    if args.show:
        for pid, rec in list(pending.items())[: args.top]:
            print(f"{pid}  {rec.get('context_key')}")


def _cmd_backfill(args: argparse.Namespace) -> None:
    tr = CalibrationTracker(history_path=args.history, predictions_path=args.predictions)
    n = tr.backfill_from_predictions_if_available()
    print(f"Backfilled/Resolved: {n}")


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Calibration tracker CLI")
    p.add_argument("--history", default=str(DEFAULT_HISTORY_PATH), help="Path to calibration_history.json")

    sub = p.add_subparsers(dest="cmd", required=True)

    s1 = sub.add_parser("report", help="Print calibration report JSON")
    s1.add_argument("--top", type=int, default=12)
    s1.set_defaults(func=_cmd_report)

    s2 = sub.add_parser("contexts", help="List contexts by sample size")
    s2.add_argument("--top", type=int, default=30)
    s2.set_defaults(func=_cmd_contexts)

    s3 = sub.add_parser("pending", help="Show pending predictions")
    s3.add_argument("--show", action="store_true")
    s3.add_argument("--top", type=int, default=20)
    s3.set_defaults(func=_cmd_pending)

    s4 = sub.add_parser("backfill", help="Backfill from predictions.json")
    s4.add_argument("--predictions", default=str(DEFAULT_PREDICTIONS_PATH))
    s4.set_defaults(func=_cmd_backfill)

    args = p.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# -------------------------
# Sprint 23 convenience API
# -------------------------

def get_game_context(
    *,
    sport: str,
    game_state: str,
    edge_pct: Optional[float],
    entry_price: Optional[float],
    extra: Optional[dict] = None,
    tracker: Optional[CalibrationTracker] = None,
) -> ContextKey:
    """Convenience wrapper to build a calibration ContextKey.

    The pipeline uses CalibrationTracker.extract_context directly, but the
    sprint spec also exposes a functional helper.

    Args:
        tracker: optional CalibrationTracker instance to reuse (avoids IO).
    """

    tr = tracker or CalibrationTracker()
    return tr.extract_context(
        sport=sport,
        game_state=game_state,
        edge_pct=edge_pct,
        entry_price=entry_price,
        extra=extra,
    )
