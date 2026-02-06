# reporting.py
"""
Generate performance reports and digests.

Daily digest: P&L, positions closed, calibration updates
Weekly digest: Full breakdown by sport, win rates, lessons learned
"""

import logging
from datetime import datetime, timedelta
from typing import Optional, List, Dict
from dataclasses import dataclass

from position_tracker import PositionTracker, Position, PositionStatus
from paper_trading_stats import PaperTradingStats, PerformanceStats
from calibration_tracker import CalibrationTracker

logger = logging.getLogger(__name__)


@dataclass
class DailyDigest:
    """Daily performance digest."""
    date: datetime
    positions_opened: int
    positions_closed: int
    total_pnl: float
    wins: int
    losses: int
    biggest_win: Optional[float]
    biggest_loss: Optional[float]
    by_sport: Dict[str, float]
    bankroll_start: float
    bankroll_end: float
    notes: List[str]


@dataclass
class WeeklyDigest:
    """Weekly performance summary."""
    week_start: datetime
    week_end: datetime
    total_trades: int
    total_pnl: float
    win_rate: float
    profit_factor: float
    avg_win: float
    avg_loss: float
    best_day: str
    worst_day: str
    by_sport: Dict[str, Dict]
    calibration_updates: int
    lessons: List[str]


class ReportGenerator:
    """
    Generate performance reports.
    
    Integrates with:
    - PositionTracker: Position data
    - PaperTradingStats: Cumulative stats
    - CalibrationTracker: Learning metrics
    """
    
    def __init__(
        self,
        position_tracker: PositionTracker,
        paper_stats: PaperTradingStats,
        calibration_tracker: Optional[CalibrationTracker] = None
    ):
        self.positions = position_tracker
        self.stats = paper_stats
        self.calibration = calibration_tracker
    
    def generate_daily_digest(
        self,
        date: Optional[datetime] = None
    ) -> DailyDigest:
        """Generate daily performance digest."""
        if date is None:
            date = datetime.utcnow()
        
        # Get day boundaries
        day_start = date.replace(hour=0, minute=0, second=0, microsecond=0)
        day_end = day_start + timedelta(days=1)
        
        # Get positions closed today
        closed = self.positions.get_closed_positions(since=day_start)
        closed_today = [p for p in closed if p.exit_time and p.exit_time < day_end]
        
        # Calculate metrics
        total_pnl = sum(p.realized_pnl for p in closed_today)
        wins = [p for p in closed_today if p.status == PositionStatus.CLOSED_WIN]
        losses = [p for p in closed_today if p.status == PositionStatus.CLOSED_LOSS]
        
        biggest_win = max((p.realized_pnl for p in wins), default=None)
        biggest_loss = min((p.realized_pnl for p in losses), default=None)
        
        # By sport
        by_sport = {}
        for p in closed_today:
            sport = p.sport
            by_sport[sport] = by_sport.get(sport, 0) + p.realized_pnl
        
        # Count positions opened today (check entry_time)
        all_positions = list(self.positions.positions.values())
        opened_today = [
            p for p in all_positions
            if p.entry_time >= day_start and p.entry_time < day_end
        ]
        
        # Generate notes
        notes = []
        if total_pnl > 0:
            notes.append(f"Profitable day: ${total_pnl:+.2f}")
        elif total_pnl < 0:
            notes.append(f"Down day: ${total_pnl:.2f}")
        
        if len(wins) > len(losses):
            notes.append(f"Win rate: {len(wins)}/{len(closed_today)} ({len(wins)/len(closed_today)*100:.0f}%)")
        
        return DailyDigest(
            date=date,
            positions_opened=len(opened_today),
            positions_closed=len(closed_today),
            total_pnl=total_pnl,
            wins=len(wins),
            losses=len(losses),
            biggest_win=biggest_win,
            biggest_loss=biggest_loss,
            by_sport=by_sport,
            bankroll_start=self.stats.current_bankroll - total_pnl,
            bankroll_end=self.stats.current_bankroll,
            notes=notes
        )
    
    def generate_weekly_digest(
        self,
        week_end: Optional[datetime] = None
    ) -> WeeklyDigest:
        """Generate weekly performance summary."""
        if week_end is None:
            week_end = datetime.utcnow()
        
        week_start = week_end - timedelta(days=7)
        
        # Get all closed positions this week
        closed = self.positions.get_closed_positions(since=week_start)
        
        if not closed:
            return WeeklyDigest(
                week_start=week_start,
                week_end=week_end,
                total_trades=0,
                total_pnl=0,
                win_rate=0,
                profit_factor=0,
                avg_win=0,
                avg_loss=0,
                best_day="N/A",
                worst_day="N/A",
                by_sport={},
                calibration_updates=0,
                lessons=["No trades this week"]
            )
        
        # Calculate stats
        stats = self.stats.calculate_stats(since=week_start)
        
        # By day
        pnl_by_day = {}
        for p in closed:
            if p.exit_time:
                day = p.exit_time.strftime("%A")
                pnl_by_day[day] = pnl_by_day.get(day, 0) + p.realized_pnl
        
        best_day = max(pnl_by_day.items(), key=lambda x: x[1])[0] if pnl_by_day else "N/A"
        worst_day = min(pnl_by_day.items(), key=lambda x: x[1])[0] if pnl_by_day else "N/A"
        
        # By sport with details
        by_sport = {}
        sports = set(p.sport for p in closed)
        for sport in sports:
            sport_positions = [p for p in closed if p.sport == sport]
            sport_wins = [p for p in sport_positions if p.status == PositionStatus.CLOSED_WIN]
            by_sport[sport] = {
                "trades": len(sport_positions),
                "pnl": sum(p.realized_pnl for p in sport_positions),
                "win_rate": len(sport_wins) / len(sport_positions) if sport_positions else 0
            }
        
        # Generate lessons
        lessons = []
        
        # Best performing sport
        if by_sport:
            best_sport = max(by_sport.items(), key=lambda x: x[1]["pnl"])
            if best_sport[1]["pnl"] > 0:
                lessons.append(f"Best sport: {best_sport[0].upper()} (${best_sport[1]['pnl']:+.2f})")
            
            worst_sport = min(by_sport.items(), key=lambda x: x[1]["pnl"])
            if worst_sport[1]["pnl"] < 0:
                lessons.append(f"Worst sport: {worst_sport[0].upper()} (${worst_sport[1]['pnl']:.2f})")
        
        if stats.profit_factor > 1.5:
            lessons.append(f"Strong profit factor: {stats.profit_factor:.2f}")
        elif stats.profit_factor < 1.0:
            lessons.append(f"⚠️ Profit factor below 1: {stats.profit_factor:.2f}")
        
        # Calibration updates count
        calibration_updates = 0
        if self.calibration:
            try:
                # Count predictions logged this week (approximate)
                calibration_updates = len(self.calibration.history)
            except Exception:
                pass
        
        return WeeklyDigest(
            week_start=week_start,
            week_end=week_end,
            total_trades=stats.total_trades,
            total_pnl=stats.total_pnl,
            win_rate=stats.win_rate,
            profit_factor=stats.profit_factor,
            avg_win=stats.avg_win,
            avg_loss=stats.avg_loss,
            best_day=best_day,
            worst_day=worst_day,
            by_sport=by_sport,
            calibration_updates=calibration_updates,
            lessons=lessons
        )
    
    def format_daily_digest(self, digest: DailyDigest) -> str:
        """Format daily digest for Telegram."""
        lines = [
            f"📅 *DAILY DIGEST* — {digest.date.strftime('%B %d, %Y')}",
            "",
            f"*P&L:* ${digest.total_pnl:+.2f}",
            f"*Bankroll:* ${digest.bankroll_end:.2f}",
            "",
            f"*Positions:*",
            f"├─ Opened: {digest.positions_opened}",
            f"├─ Closed: {digest.positions_closed}",
            f"├─ Wins: {digest.wins}",
            f"└─ Losses: {digest.losses}",
        ]
        
        if digest.biggest_win:
            lines.append(f"\n*Best trade:* ${digest.biggest_win:+.2f}")
        if digest.biggest_loss:
            lines.append(f"*Worst trade:* ${digest.biggest_loss:.2f}")
        
        if digest.by_sport:
            lines.append("\n*By Sport:*")
            for sport, pnl in sorted(digest.by_sport.items(), key=lambda x: x[1], reverse=True):
                lines.append(f"├─ {sport.upper()}: ${pnl:+.2f}")
        
        if digest.notes:
            lines.append("\n*Notes:*")
            for note in digest.notes:
                lines.append(f"• {note}")
        
        return "\n".join(lines)
    
    def format_weekly_digest(self, digest: WeeklyDigest) -> str:
        """Format weekly digest for Telegram."""
        lines = [
            f"📊 *WEEKLY SUMMARY*",
            f"_{digest.week_start.strftime('%b %d')} — {digest.week_end.strftime('%b %d, %Y')}_",
            "",
            f"*Overall:*",
            f"├─ Trades: {digest.total_trades}",
            f"├─ P&L: ${digest.total_pnl:+.2f}",
            f"├─ Win Rate: {digest.win_rate:.0%}",
            f"└─ Profit Factor: {digest.profit_factor:.2f}",
            "",
            f"*Averages:*",
            f"├─ Avg Win: ${digest.avg_win:.2f}",
            f"└─ Avg Loss: ${digest.avg_loss:.2f}",
            "",
            f"*Days:*",
            f"├─ Best: {digest.best_day}",
            f"└─ Worst: {digest.worst_day}",
        ]
        
        if digest.by_sport:
            lines.append("\n*By Sport:*")
            for sport, data in sorted(digest.by_sport.items(), key=lambda x: x[1]["pnl"], reverse=True):
                lines.append(
                    f"├─ {sport.upper()}: ${data['pnl']:+.2f} "
                    f"({data['trades']} trades, {data['win_rate']:.0%} WR)"
                )
        
        if digest.lessons:
            lines.append("\n*Lessons:*")
            for lesson in digest.lessons:
                lines.append(f"• {lesson}")
        
        return "\n".join(lines)
    
    def generate_position_summary(self) -> str:
        """Generate quick summary of current positions."""
        open_pos = self.positions.get_open_positions()
        
        if not open_pos:
            return "📭 No open positions"
        
        total_unrealized = sum(
            p.calculate_unrealized_pnl(p.current_price or p.entry_price)
            for p in open_pos
        )
        total_size = sum(p.total_size_usd for p in open_pos)
        
        lines = [
            f"📊 *POSITION SUMMARY*",
            "",
            f"*Open Positions:* {len(open_pos)}",
            f"*Total Size:* ${total_size:.2f}",
            f"*Unrealized P&L:* ${total_unrealized:+.2f}",
            "",
            "*By Sport:*"
        ]
        
        by_sport = {}
        for p in open_pos:
            if p.sport not in by_sport:
                by_sport[p.sport] = {"count": 0, "pnl": 0}
            by_sport[p.sport]["count"] += 1
            by_sport[p.sport]["pnl"] += p.calculate_unrealized_pnl(p.current_price or p.entry_price)
        
        for sport, data in sorted(by_sport.items()):
            lines.append(f"├─ {sport.upper()}: {data['count']} (${data['pnl']:+.2f})")
        
        return "\n".join(lines)


# ============================================
# Sprint 35 Update: Pre-game and EOD Reports
# ============================================

class PregameReport:
    """Pre-game report showing positions taken before games start."""
    
    def __init__(
        self,
        position_tracker,
        paper_stats,
    ):
        self.positions = position_tracker
        self.stats = paper_stats
    
    def generate(self) -> dict:
        """Generate pre-game report data."""
        open_positions = self.positions.get_open_positions()
        
        # Group by sport
        by_sport = {}
        for pos in open_positions:
            sport = pos.sport or "other"
            if sport not in by_sport:
                by_sport[sport] = []
            by_sport[sport].append(pos)
        
        total_exposure = sum(p.entry_size_usd for p in open_positions)
        
        return {
            "timestamp": datetime.utcnow().isoformat(),
            "total_positions": len(open_positions),
            "total_exposure_usd": total_exposure,
            "positions_by_sport": by_sport,
            "positions": open_positions,
        }
    
    def format(self, data: dict) -> str:
        """Format pre-game report for Telegram."""
        lines = ["📋 <b>PRE-GAME REPORT</b>\n"]
        
        if data["total_positions"] == 0:
            lines.append("No positions taken yet.")
            lines.append("\nWatching for pregame edges...")
            return "\n".join(lines)
        
        lines.append(f"<b>Positions:</b> {data['total_positions']}")
        lines.append(f"<b>Total Exposure:</b> ${data['total_exposure_usd']:.2f}\n")
        
        for sport, positions in data["positions_by_sport"].items():
            emoji = {"nba": "🏀", "nfl": "🏈", "ufc": "🥊"}.get(sport, "📊")
            lines.append(f"{emoji} <b>{sport.upper()}</b> ({len(positions)})")
            
            for pos in positions:
                lines.append(f"  • {pos.market_title}")
                lines.append(f"    {pos.side.value} @ {pos.entry_price*100:.0f}¢ | ${pos.entry_size_usd:.0f}")
                lines.append(f"    Edge: {pos.edge_pct:.1f}% | Conf: {pos.confidence_score}")
            lines.append("")
        
        lines.append("<i>EOD report will show results after games end.</i>")
        
        return "\n".join(lines)


class EODReport:
    """End-of-day report with full results."""
    
    def __init__(
        self,
        position_tracker,
        paper_stats,
    ):
        self.positions = position_tracker
        self.stats = paper_stats
    
    def generate(self) -> dict:
        """Generate EOD report data."""
        # Get today's closed positions
        today = datetime.utcnow().date()
        all_positions = list(self.positions.positions.values())
        
        todays_closed = [
            p for p in all_positions
            if p.exit_time and p.exit_time.date() == today
        ]
        
        still_open = self.positions.get_open_positions()
        
        # Calculate P&L
        realized_pnl = sum(p.realized_pnl or 0 for p in todays_closed)
        unrealized_pnl = sum(p.unrealized_pnl or 0 for p in still_open)
        
        wins = [p for p in todays_closed if (p.realized_pnl or 0) > 0]
        losses = [p for p in todays_closed if (p.realized_pnl or 0) < 0]
        
        # Separate pregame vs live entries
        pregame = [p for p in todays_closed if not getattr(p, 'is_live_entry', False)]
        live = [p for p in todays_closed if getattr(p, 'is_live_entry', False)]
        
        return {
            "timestamp": datetime.utcnow().isoformat(),
            "date": today.isoformat(),
            "closed_count": len(todays_closed),
            "still_open_count": len(still_open),
            "realized_pnl": realized_pnl,
            "unrealized_pnl": unrealized_pnl,
            "total_pnl": realized_pnl + unrealized_pnl,
            "wins": len(wins),
            "losses": len(losses),
            "win_rate": len(wins) / len(todays_closed) * 100 if todays_closed else 0,
            "pregame_count": len(pregame),
            "live_count": len(live),
            "closed_positions": todays_closed,
            "open_positions": still_open,
        }
    
    def format(self, data: dict) -> str:
        """Format EOD report for Telegram."""
        lines = ["📊 <b>END OF DAY REPORT</b>"]
        lines.append(f"<i>{data['date']}</i>\n")
        
        # P&L Summary
        total = data["total_pnl"]
        emoji = "🟢" if total > 0 else "🔴" if total < 0 else "⚪"
        lines.append(f"{emoji} <b>Total P&L: ${total:+.2f}</b>")
        lines.append(f"├─ Realized: ${data['realized_pnl']:+.2f}")
        lines.append(f"└─ Unrealized: ${data['unrealized_pnl']:+.2f}\n")
        
        # Record
        if data["closed_count"] > 0:
            lines.append(f"<b>Record:</b> {data['wins']}-{data['losses']} ({data['win_rate']:.0f}%)")
            lines.append(f"├─ Pregame: {data['pregame_count']}")
            lines.append(f"└─ Live: {data['live_count']}\n")
        
        # Closed positions summary
        if data["closed_positions"]:
            lines.append("<b>Closed Today:</b>")
            for pos in data["closed_positions"][:5]:  # Top 5
                pnl = pos.realized_pnl or 0
                emoji = "✅" if pnl > 0 else "❌" if pnl < 0 else "➖"
                lines.append(f"{emoji} {pos.market_title}: ${pnl:+.2f}")
            if len(data["closed_positions"]) > 5:
                lines.append(f"  ... and {len(data['closed_positions']) - 5} more")
            lines.append("")
        
        # Still open
        if data["still_open_count"] > 0:
            lines.append(f"<b>Still Open:</b> {data['still_open_count']} positions")
            lines.append("<i>(Will resolve when games end)</i>")
        
        return "\n".join(lines)
