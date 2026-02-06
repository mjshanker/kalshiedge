#!/usr/bin/env python3
"""Performance reporting - metrics, digests, and scheduled reports."""

import argparse
import asyncio
import csv
import json
import logging
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import aiohttp

from predictions_log import (
    load_predictions,
    load_predictions_for_date,
    load_predictions_in_range,
    get_prediction_stats,
    backup_predictions,
    DATA_DIR,
)
from outcome_tracker import OutcomeTracker, reconcile_all
from calibration_tracker import CalibrationTracker

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

REPORT_STATE_FILE = DATA_DIR / "report_state.json"


class PerformanceCalculator:
    """Calculate performance metrics from predictions."""
    
    def __init__(self, predictions: list):
        self.all_preds = predictions
        self.settled = [p for p in predictions if p.get("settled")]
        self.edges = [p for p in self.settled if p.get("edge_pct", 0) >= 5.0]
        self.alerts = [p for p in self.settled if p.get("alert_sent")]
    
    def brier_score(self) -> Optional[float]:
        """
        Calculate Brier score. Lower = better calibration.
        0.0 = perfect, 0.25 = coin flip baseline.
        """
        if not self.settled:
            return None
        
        total = 0.0
        for p in self.settled:
            model_prob = p.get("model_prob", 0.5)
            outcome = 1.0 if p.get("outcome") else 0.0
            total += (model_prob - outcome) ** 2
        
        return round(total / len(self.settled), 4)
    
    def edge_accuracy(self) -> tuple[int, int, Optional[float]]:
        """
        Win rate on edges detected.
        
        Returns (correct, total, accuracy)
        """
        if not self.edges:
            return (0, 0, None)
        
        correct = sum(1 for p in self.edges if p.get("correct"))
        total = len(self.edges)
        accuracy = correct / total if total > 0 else None
        
        return (correct, total, accuracy)
    
    def alert_accuracy(self) -> tuple[int, int, Optional[float]]:
        """Win rate on alerts sent."""
        if not self.alerts:
            return (0, 0, None)
        
        correct = sum(1 for p in self.alerts if p.get("correct"))
        total = len(self.alerts)
        accuracy = correct / total if total > 0 else None
        
        return (correct, total, accuracy)
    
    def theoretical_pnl(self, bet_size: float = 100.0) -> float:
        """
        Calculate P&L if we'd bet $bet_size on every alert.
        
        Win: profit = bet_size * (1 - ask_price) / ask_price
        Lose: loss = -bet_size
        """
        if not self.alerts:
            return 0.0
        
        pnl = 0.0
        for p in self.alerts:
            ask = p.get("kalshi_ask", 0.5)
            if ask <= 0:
                continue
            
            if p.get("correct"):
                # Won: paid ask, received $1
                pnl += bet_size * (1 - ask) / ask
            else:
                # Lost: lost stake
                pnl -= bet_size
        
        return round(pnl, 2)
    
    def roi(self, bet_size: float = 100.0) -> Optional[float]:
        """Return on investment as percentage."""
        if not self.alerts:
            return None
        
        total_wagered = len(self.alerts) * bet_size
        pnl = self.theoretical_pnl(bet_size)
        
        return round((pnl / total_wagered) * 100, 2) if total_wagered > 0 else None
    
    def best_and_worst(self) -> dict:
        """Find biggest edge that hit vs missed."""
        if not self.edges:
            return {"best": None, "worst": None}
        
        hits = [p for p in self.edges if p.get("correct")]
        misses = [p for p in self.edges if p.get("correct") is False]
        
        best = max(hits, key=lambda p: p.get("edge_pct", 0)) if hits else None
        worst = max(misses, key=lambda p: p.get("edge_pct", 0)) if misses else None
        
        return {"best": best, "worst": worst}
    
    def by_sport(self) -> dict:
        """Break down accuracy by sport."""
        sports = {}
        
        for p in self.edges:
            sport = p.get("sport", "unknown")
            if sport not in sports:
                sports[sport] = {"correct": 0, "total": 0}
            
            sports[sport]["total"] += 1
            if p.get("correct"):
                sports[sport]["correct"] += 1
        
        for sport in sports:
            s = sports[sport]
            s["accuracy"] = s["correct"] / s["total"] if s["total"] > 0 else None
        
        return sports


async def send_telegram_message(message: str) -> bool:
    """Send message to Telegram."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    
    if not token or not chat_id:
        logger.warning("Telegram not configured")
        print(message)  # Print to console instead
        return False
    
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(url, json={
                "chat_id": chat_id,
                "text": message,
                "parse_mode": "HTML",
            }) as response:
                return response.status == 200
    except Exception as e:
        logger.error(f"Failed to send Telegram: {e}")
        return False


async def send_daily_digest(date_str: str = None) -> bool:
    """Send daily performance digest."""
    date_str = date_str or datetime.utcnow().strftime("%Y-%m-%d")
    
    # First reconcile any unsettled predictions
    await reconcile_all()
    
    preds = load_predictions_for_date(date_str)
    calc = PerformanceCalculator(preds)
    
    correct, total, accuracy = calc.edge_accuracy()
    pnl = calc.theoretical_pnl()
    
    # Build results list
    results_lines = []
    for p in [pr for pr in preds if pr.get("alert_sent") and pr.get("settled")]:
        emoji = "✅" if p.get("correct") else "❌"
        results_lines.append(
            f"  {emoji} {p.get('matchup', 'Unknown')} — "
            f"Model {p.get('model_prob', 0)*100:.0f}%, {p.get('winner', '?')} won"
        )
    
    results_text = "\n".join(results_lines) if results_lines else "  No alerts settled yet"
    
    # Get running totals
    all_preds = load_predictions()
    all_calc = PerformanceCalculator([p for p in all_preds if p.get("settled")])
    _, _, season_acc = all_calc.edge_accuracy()
    season_pnl = all_calc.theoretical_pnl()
    
    games_monitored = len(set(p.get("game_id") for p in preds if p.get("game_id")))
    edges_detected = len([p for p in preds if p.get("edge_pct", 0) >= 5])
    alerts_sent = len([p for p in preds if p.get("alert_sent")])
    
    # Sprint 23: calibration summary
    cal_section = ""
    try:
        cal_section = "\n\n" + CalibrationTracker().format_digest_section(top_n=5)
    except Exception:
        cal_section = ""

    message = f"""📊 <b>DAILY DIGEST — {date_str}</b>

Games monitored: {games_monitored}
Edges detected: {edges_detected}
Alerts sent: {alerts_sent}

<b>Results:</b>
{results_text}

Today's edge accuracy: {f'{accuracy*100:.1f}%' if accuracy else 'N/A'} ({correct}/{total} settled)
Today's theoretical P&L: ${pnl:+.2f}

<b>Running totals:</b>
Season edge accuracy: {f'{season_acc*100:.1f}%' if season_acc else 'N/A'}
Season P&L: ${season_pnl:+.2f}{cal_section}
"""
    
    return await send_telegram_message(message)


async def send_weekly_digest() -> bool:
    """Send weekly performance digest."""
    end_date = datetime.utcnow()
    start_date = end_date - timedelta(days=7)
    
    # Reconcile first
    await reconcile_all()
    
    preds = load_predictions_in_range(start_date, end_date)
    calc = PerformanceCalculator([p for p in preds if p.get("settled")])
    
    correct, total, accuracy = calc.edge_accuracy()
    pnl = calc.theoretical_pnl()
    roi = calc.roi()
    brier = calc.brier_score()
    best_worst = calc.best_and_worst()
    by_sport = calc.by_sport()
    
    # All-time stats
    all_preds = load_predictions()
    all_calc = PerformanceCalculator([p for p in all_preds if p.get("settled")])
    cumulative_pnl = all_calc.theoretical_pnl()
    
    # Format best/worst
    best_text = "None"
    if best_worst["best"]:
        b = best_worst["best"]
        best_text = f"{b.get('matchup', '?')} +{b.get('edge_pct', 0):.0f}% @ {b.get('kalshi_ask', 0)*100:.0f}¢ ✅"
    
    worst_text = "None"
    if best_worst["worst"]:
        w = best_worst["worst"]
        worst_text = f"{w.get('matchup', '?')} +{w.get('edge_pct', 0):.0f}% @ {w.get('kalshi_ask', 0)*100:.0f}¢ ❌"
    
    # Sport breakdown
    sport_lines = []
    for sport, stats in by_sport.items():
        acc = stats.get("accuracy")
        sport_lines.append(
            f"  {sport.upper()}: {stats['correct']}/{stats['total']} "
            f"({acc*100:.0f}%)" if acc else f"  {sport.upper()}: {stats['correct']}/{stats['total']}"
        )
    sport_text = "\n".join(sport_lines) if sport_lines else "  No data"
    
    games_monitored = len(set(p.get("game_id") for p in preds if p.get("game_id")))
    edges_detected = len([p for p in preds if p.get("edge_pct", 0) >= 5])
    alerts_sent = len([p for p in preds if p.get("alert_sent")])
    
    significance = "✅ Statistical significance reached" if total >= 50 else f"⚠️ Sample size: {total} edges — need 50+ for significance"
    
    message = f"""📊 <b>WEEKLY DIGEST — Week of {start_date.strftime('%b %d')}</b>

Games monitored: {games_monitored}
Edges detected: {edges_detected}
Alerts sent: {alerts_sent}

Edge accuracy: {f'{accuracy*100:.1f}%' if accuracy else 'N/A'} ({correct}/{total})
Brier score: {f'{brier:.3f}' if brier else 'N/A'} (baseline: 0.250)
ROI: {f'{roi:+.1f}%' if roi else 'N/A'}
Weekly P&L: ${pnl:+.2f}

<b>By Sport:</b>
{sport_text}

Best edge: {best_text}
Worst miss: {worst_text}

<b>Cumulative P&L:</b> ${cumulative_pnl:+.2f}

{significance}
"""
    
    return await send_telegram_message(message)


class ReportScheduler:
    """Manages scheduled report sending."""
    
    def __init__(self):
        self.state = self._load_state()
    
    def _load_state(self) -> dict:
        """Load report state from file."""
        if REPORT_STATE_FILE.exists():
            try:
                with open(REPORT_STATE_FILE) as f:
                    return json.load(f)
            except:
                pass
        return {"last_daily_date": None, "last_weekly_week": None}
    
    def _save_state(self):
        """Save report state to file."""
        DATA_DIR.mkdir(exist_ok=True)
        with open(REPORT_STATE_FILE, "w") as f:
            json.dump(self.state, f)
    
    async def check_and_send_reports(self, all_games_final: bool = False):
        """Check if reports should be sent and send them."""
        now = datetime.utcnow()
        today = now.strftime("%Y-%m-%d")
        week_num = now.isocalendar()[1]
        
        # Daily: send after 11pm UTC OR when all games final
        late_enough = now.hour >= 23
        
        if (all_games_final or late_enough) and self.state.get("last_daily_date") != today:
            logger.info("Sending daily digest...")
            if await send_daily_digest(today):
                self.state["last_daily_date"] = today
                self._save_state()
        
        # Weekly: send Sunday night after games
        is_sunday = now.weekday() == 6
        
        if is_sunday and (all_games_final or late_enough) and self.state.get("last_weekly_week") != week_num:
            logger.info("Sending weekly digest...")
            if await send_weekly_digest():
                self.state["last_weekly_week"] = week_num
                self._save_state()


def export_predictions(format: str = "csv") -> str:
    """Export predictions to file."""
    predictions = load_predictions()
    
    if format == "json":
        output_path = DATA_DIR / "predictions_export.json"
        with open(output_path, "w") as f:
            json.dump(predictions, f, indent=2)
    else:
        output_path = DATA_DIR / "predictions_export.csv"
        if predictions:
            with open(output_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=predictions[0].keys())
                writer.writeheader()
                writer.writerows(predictions)
    
    return str(output_path)


def print_stats():
    """Print current performance stats to console."""
    stats = get_prediction_stats()
    predictions = load_predictions()
    settled = [p for p in predictions if p.get("settled")]
    
    calc = PerformanceCalculator(predictions)
    correct, total, accuracy = calc.edge_accuracy()
    pnl = calc.theoretical_pnl()
    brier = calc.brier_score()
    
    print("\n=== Performance Stats ===\n")
    print(f"Total predictions: {stats['total']}")
    print(f"Settled: {stats['settled']}")
    print(f"Unsettled: {stats['unsettled']}")
    print(f"Alerts sent: {stats['alerts_sent']}")
    print()
    print(f"Edge accuracy: {accuracy*100:.1f}% ({correct}/{total})" if accuracy else "Edge accuracy: N/A")
    print(f"Brier score: {brier:.4f} (baseline: 0.2500)" if brier else "Brier score: N/A")
    print(f"Theoretical P&L: ${pnl:+.2f}")
    print()


async def main():
    parser = argparse.ArgumentParser(description="Performance reporting")
    parser.add_argument("--reconcile", action="store_true", help="Reconcile outcomes first")
    parser.add_argument("--daily", action="store_true", help="Send daily digest")
    parser.add_argument("--weekly", action="store_true", help="Send weekly digest")
    parser.add_argument("--date", type=str, help="Specific date for daily (YYYY-MM-DD)")
    parser.add_argument("--export", action="store_true", help="Export predictions")
    parser.add_argument("--format", choices=["csv", "json"], default="csv", help="Export format")
    args = parser.parse_args()
    
    if args.reconcile:
        count = await reconcile_all()
        print(f"Settled {count} predictions")
    
    if args.daily:
        await send_daily_digest(args.date)
        print("Daily digest sent")
    elif args.weekly:
        await send_weekly_digest()
        print("Weekly digest sent")
    elif args.export:
        path = export_predictions(args.format)
        print(f"Exported to {path}")
    else:
        # Default: print stats
        if args.reconcile:
            pass  # Already did reconcile
        print_stats()


if __name__ == "__main__":
    asyncio.run(main())
