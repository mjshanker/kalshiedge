#!/usr/bin/env python3
"""daily_digest.py

Sprint 31: Daily Digest Auto-Push

Generates a compact daily/weekly/all-time summary of alert performance and
calibration. Uses:
- data/predictions.json for resolved outcomes
- data/calibration_history.json for calibration pending records (and additional
  per-alert metadata logged by calibration_tracker)

CLI:
  python3 daily_digest.py preview
  python3 daily_digest.py send
  python3 daily_digest.py send-dm
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from alerter import KALSHI_GROUP_CHAT_ID, KALSHI_TOPIC_THREAD_ID, TelegramAlerter


DATA_DIR = Path(__file__).parent / "data"
CAL_HISTORY_PATH = DATA_DIR / "calibration_history.json"
PREDICTIONS_PATH = DATA_DIR / "predictions.json"

PHASE_1_TARGET_ALERTS = 50


def _parse_ts(ts: Optional[str]) -> Optional[datetime]:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(str(ts).replace("Z", "+00:00")).astimezone(timezone.utc)
    except Exception:
        return None


def _fmt_pct(x: Optional[float], digits: int = 0) -> str:
    if x is None:
        return "—"
    return f"{x:.{digits}f}%"


def _safe_float(x: Any) -> Optional[float]:
    try:
        if x is None:
            return None
        return float(x)
    except Exception:
        return None


@dataclass
class DigestStats:
    alerts: int
    wins: int
    losses: int
    pending: int

    @property
    def settled(self) -> int:
        return int(self.wins + self.losses)

    @property
    def win_rate(self) -> Optional[float]:
        if self.settled <= 0:
            return None
        return 100.0 * float(self.wins) / float(self.settled)


class DailyDigest:
    def __init__(
        self,
        *,
        calibration_history_path: Path = CAL_HISTORY_PATH,
        predictions_path: Path = PREDICTIONS_PATH,
        now: Optional[datetime] = None,
    ):
        self.calibration_history_path = Path(calibration_history_path)
        self.predictions_path = Path(predictions_path)
        self.now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)

    # -----------------
    # Load + filter
    # -----------------

    def _load_predictions(self) -> List[dict]:
        """Load alert records for digest calculations.

        Source of truth for outcomes is data/predictions.json, but we also load
        data/calibration_history.json to enrich pending alert records.

        We intentionally restrict to *alerts* (alert_sent == True) to avoid
        counting internal NO_TRADE evaluations.
        """

        preds: List[dict] = []

        alerted_ids: set[str] = set()

        # Prediction log (includes outcomes)
        if self.predictions_path.exists():
            try:
                data = json.loads(self.predictions_path.read_text())
                if isinstance(data, list):
                    for rec in data:
                        if not bool(rec.get("alert_sent")):
                            continue
                        r = dict(rec)
                        r.setdefault("source", "predictions")
                        preds.append(r)
                        if r.get("id"):
                            alerted_ids.add(str(r.get("id")))
            except Exception:
                pass

        # Calibration pending records (optional enrichment)
        if alerted_ids and self.calibration_history_path.exists():
            try:
                h = json.loads(self.calibration_history_path.read_text())
                pending = (h.get("pending") or {})
                for pid, rec in pending.items():
                    pid_s = str(pid)
                    if pid_s not in alerted_ids:
                        continue
                    r = dict(rec)
                    r.setdefault("id", pid_s)
                    r.setdefault("source", "calibration_history")
                    preds.append(r)
            except Exception:
                pass

        return preds

    def _filter_by_date(self, records: Iterable[dict], d: date) -> List[dict]:
        out: List[dict] = []
        for r in records:
            ts = _parse_ts(r.get("timestamp") or r.get("ts"))
            if ts and ts.date() == d:
                out.append(r)
        return out

    def _filter_by_range(self, records: Iterable[dict], start: datetime, end: datetime) -> List[dict]:
        out: List[dict] = []
        for r in records:
            ts = _parse_ts(r.get("timestamp") or r.get("ts"))
            if ts and start <= ts <= end:
                out.append(r)
        return out

    # -----------------
    # Stats
    # -----------------

    def _is_pending(self, r: dict) -> bool:
        # predictions.json uses settled flag; calibration_history uses absence of outcome
        if r.get("source") == "predictions":
            return not bool(r.get("settled"))
        return True

    def _is_win_loss(self, r: dict) -> Optional[bool]:
        # returns True=win, False=loss, None=pending/unknown
        if r.get("source") != "predictions":
            return None
        if not bool(r.get("settled")):
            return None
        c = r.get("correct")
        if c is True:
            return True
        if c is False:
            return False
        return None

    def _calc_stats(self, records: Iterable[dict]) -> DigestStats:
        wins = losses = pending = alerts = 0
        for r in records:
            # Only count alerts from the prediction log (alert_sent=True filter is
            # applied in _load_predictions). calibration_history records are
            # loaded for enrichment only.
            if r.get("source") != "predictions":
                continue

            action = str(r.get("action") or "").upper()
            if action == "NO_TRADE":
                continue

            alerts += 1
            wl = self._is_win_loss(r)
            if wl is True:
                wins += 1
            elif wl is False:
                losses += 1
            else:
                pending += 1

        return DigestStats(alerts=alerts, wins=wins, losses=losses, pending=pending)

    def _calc_tier_stats(self, records: Iterable[dict], tier: str = "TIER_1") -> Tuple[Optional[float], int, int]:
        tier = str(tier).upper()
        wins = losses = 0
        for r in records:
            if r.get("source") != "predictions":
                continue
            if not bool(r.get("settled")):
                continue
            meta = r.get("meta") or {}
            if str(meta.get("confidence_tier") or "").upper() != tier:
                continue
            wl = self._is_win_loss(r)
            if wl is True:
                wins += 1
            elif wl is False:
                losses += 1

        n = wins + losses
        if n <= 0:
            return None, 0, 0
        return (100.0 * wins / n), wins, n

    def _calc_calibration_drift(self, records: Iterable[dict]) -> Tuple[Optional[float], Optional[float]]:
        """Return (avg_predicted%, actual_win%)."""
        p_sum = 0.0
        y_sum = 0.0
        n = 0

        for r in records:
            if r.get("source") != "predictions":
                continue
            if not bool(r.get("settled")):
                continue
            c = r.get("correct")
            if c is None:
                continue

            side = str(r.get("recommended_side") or "YES").upper()
            p_home = _safe_float(r.get("model_prob"))
            if p_home is None:
                continue
            p_win = (1.0 - p_home) if side == "NO" else p_home

            p_sum += float(p_win)
            y_sum += 1.0 if bool(c) else 0.0
            n += 1

        if n <= 0:
            return None, None
        return 100.0 * (p_sum / n), 100.0 * (y_sum / n)

    def _calc_theoretical_roi(self, records: Iterable[dict]) -> Optional[float]:
        """Compute theoretical ROI (%) on cost for settled predictions.

        For each contract purchased at price p, expected profit per contract is:
          EV = p_win - p
        ROI on cost is:
          ROI = (p_win - p) / p
        """
        roi_sum = 0.0
        n = 0

        for r in records:
            if r.get("source") != "predictions":
                continue
            action = str(r.get("action") or "").upper()
            if action == "NO_TRADE":
                continue
            entry = _safe_float(r.get("entry_price"))
            if entry is None or entry <= 0:
                # fall back to kalshi_ask if present
                entry = _safe_float(r.get("kalshi_ask"))
            if entry is None or entry <= 0:
                continue

            side = str(r.get("recommended_side") or "YES").upper()
            p_home = _safe_float(r.get("model_prob"))
            if p_home is None:
                continue
            p_win = (1.0 - p_home) if side == "NO" else p_home

            roi_sum += (float(p_win) - float(entry)) / float(entry)
            n += 1

        if n <= 0:
            return None
        return 100.0 * (roi_sum / n)

    # -----------------
    # Formatting + sending
    # -----------------

    def _phase1_bar(self, all_time_alerts: int) -> Tuple[str, bool]:
        blocks = 10
        filled = min(blocks, int(round(blocks * min(all_time_alerts / float(PHASE_1_TARGET_ALERTS), 1.0))))
        bar = "[" + ("█" * filled) + ("░" * (blocks - filled)) + "]"
        ready = all_time_alerts >= PHASE_1_TARGET_ALERTS
        return bar, ready

    def generate_digest(self) -> str:
        records = self._load_predictions()

        today = self.now.date()
        start_week = (self.now - timedelta(days=6)).replace(hour=0, minute=0, second=0, microsecond=0)
        end_now = self.now

        today_records = self._filter_by_date(records, today)
        week_records = self._filter_by_range(records, start_week, end_now)
        all_records = list(records)

        st_today = self._calc_stats(today_records)
        st_week = self._calc_stats(week_records)
        st_all = self._calc_stats(all_records)

        tier1_rate, tier1_wins, tier1_n = self._calc_tier_stats(all_records, tier="TIER_1")

        pred_pct, actual_pct = self._calc_calibration_drift(all_records)
        roi_pct = self._calc_theoretical_roi(all_records)

        bar, ready = self._phase1_bar(st_all.alerts)

        month_str = self.now.strftime("%b")
        day_num = int(self.now.strftime("%d"))
        header_date = f"{month_str} {day_num}"

        cal_line = "Calibration: —"
        if pred_pct is not None and actual_pct is not None:
            check = " ✓" if abs(pred_pct - actual_pct) <= 5.0 else ""
            cal_line = f"Calibration: {pred_pct:.0f}% predicted → {actual_pct:.0f}% actual{check}"

        roi_line = "Theo ROI: —"
        if roi_pct is not None:
            roi_check = " ✓" if roi_pct > 0 else ""
            roi_line = f"Theo ROI: {roi_pct:+.1f}%{roi_check}"

        tier1_line = "TIER_1: —"
        if tier1_rate is not None:
            tier1_line = f"TIER_1: {tier1_rate:.0f}% ({tier1_wins}/{tier1_n})"

        today_rate = "—" if st_today.win_rate is None else f"{st_today.win_rate:.0f}%"
        week_rate = "—" if st_week.win_rate is None else f"{st_week.win_rate:.0f}%"
        all_rate = "—" if st_all.win_rate is None else f"{st_all.win_rate:.0f}%"

        phase_line = f"Phase 1: {bar} {st_all.alerts}/{PHASE_1_TARGET_ALERTS}"
        if ready:
            phase_line += " ✅ READY FOR PHASE 2"

        lines = [
            "══════════════════════════════",
            f"📊 DAILY DIGEST — {header_date}",
            "══════════════════════════════",
            f"Today: {st_today.alerts} alerts, {st_today.wins}W-{st_today.losses}L-{st_today.pending}P ({today_rate})",
            f"Week: {st_week.alerts} alerts, {st_week.wins}W-{st_week.losses}L ({week_rate})",
            f"All-time: {st_all.alerts} alerts, {all_rate} win rate",
            "",
            tier1_line,
            cal_line,
            roi_line,
            "",
            phase_line,
            "══════════════════════════════",
        ]
        return "\n".join(lines)

    async def send_digest(self) -> None:
        digest = self.generate_digest()
        alerter = TelegramAlerter()
        # Use the underlying sender to route specifically to the Kalshi topic.
        await alerter._send_message(chat_id=KALSHI_GROUP_CHAT_ID, thread_id=KALSHI_TOPIC_THREAD_ID, text=digest, parse_mode="HTML")

    async def send_to_dm(self) -> None:
        digest = self.generate_digest()
        alerter = TelegramAlerter()
        dm = alerter.dm_chat_id
        if not dm:
            raise RuntimeError("TELEGRAM_CHAT_ID not set (DM chat id)")

        # Only send the Phase 1 completion notification if ready.
        # (Still includes the full digest so the DM has context.)
        records = self._load_predictions()
        st_all = self._calc_stats(records)
        if st_all.alerts < PHASE_1_TARGET_ALERTS:
            raise RuntimeError(f"Phase 1 not complete: {st_all.alerts}/{PHASE_1_TARGET_ALERTS}")

        await alerter._send_message(chat_id=str(dm), thread_id=None, text=f"✅ <b>PHASE 1 COMPLETE</b>\n\n{digest}", parse_mode="HTML")


def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Kalshi Edge Daily Digest")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("preview", help="Print digest to stdout")
    sub.add_parser("send", help="Send digest to Kalshi topic")
    sub.add_parser("send-dm", help="Send Phase 1 completion DM (only if ready)")
    return p


def main() -> None:
    args = _build_cli().parse_args()
    dd = DailyDigest()

    if args.cmd == "preview":
        print(dd.generate_digest())
        return

    if args.cmd == "send":
        asyncio.run(dd.send_digest())
        return

    if args.cmd == "send-dm":
        asyncio.run(dd.send_to_dm())
        return


if __name__ == "__main__":
    main()
