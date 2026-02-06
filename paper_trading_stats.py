# paper_trading_stats.py
"""
Track cumulative paper trading performance.
"""

import os
import json
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from dataclasses import dataclass

from position_tracker import PositionTracker, Position, PositionStatus

logger = logging.getLogger(__name__)


@dataclass
class PerformanceStats:
    """Performance statistics."""
    # Counts
    total_trades: int
    wins: int
    losses: int
    pushes: int
    bail_outs: int

    # P&L
    total_pnl: float
    gross_profit: float
    gross_loss: float

    # Ratios
    win_rate: float
    profit_factor: float  # gross_profit / gross_loss
    avg_win: float
    avg_loss: float

    # By sport
    pnl_by_sport: Dict[str, float]
    win_rate_by_sport: Dict[str, float]

    # Time-based
    pnl_today: float
    pnl_this_week: float
    pnl_this_month: float


class PaperTradingStats:
    """
    Track and report paper trading performance.
    Feeds into calibration system for learning.
    """

    def __init__(
        self,
        position_tracker: PositionTracker,
        store_path: str = "data/paper_trading_stats.json"
    ):
        self.positions = position_tracker
        self.store_path = store_path

        # Cumulative stats
        self.starting_bankroll = 1000.0
        self.current_bankroll = 1000.0
        self.high_water_mark = 1000.0
        self.max_drawdown = 0.0

        self._load()

    def _load(self):
        """Load persisted stats."""
        if os.path.exists(self.store_path):
            try:
                with open(self.store_path, 'r') as f:
                    data = json.load(f)
                self.starting_bankroll = data.get("starting_bankroll", 1000.0)
                self.current_bankroll = data.get("current_bankroll", 1000.0)
                self.high_water_mark = data.get("high_water_mark", 1000.0)
                self.max_drawdown = data.get("max_drawdown", 0.0)
            except Exception as e:
                logger.error(f"Error loading stats: {e}")

    def _save(self):
        """Persist stats."""
        os.makedirs(os.path.dirname(self.store_path), exist_ok=True)
        data = {
            "starting_bankroll": self.starting_bankroll,
            "current_bankroll": self.current_bankroll,
            "high_water_mark": self.high_water_mark,
            "max_drawdown": self.max_drawdown,
            "last_updated": datetime.utcnow().isoformat()
        }
        with open(self.store_path, 'w') as f:
            json.dump(data, f, indent=2)

    def record_closed_position(self, position: Position):
        """
        Record a closed position and update stats.
        Called by position_tracker when position closes.
        """
        # Update bankroll
        self.current_bankroll += position.realized_pnl

        # Update high water mark
        if self.current_bankroll > self.high_water_mark:
            self.high_water_mark = self.current_bankroll

        # Update max drawdown
        drawdown = (self.high_water_mark - self.current_bankroll) / self.high_water_mark
        if drawdown > self.max_drawdown:
            self.max_drawdown = drawdown

        self._save()

        logger.info(
            f"Stats updated: Bankroll ${self.current_bankroll:.2f} | "
            f"HWM ${self.high_water_mark:.2f} | DD {self.max_drawdown:.1%}"
        )

    def calculate_stats(
        self,
        since: Optional[datetime] = None
    ) -> PerformanceStats:
        """Calculate performance statistics."""
        closed = self.positions.get_closed_positions(since)

        if not closed:
            return PerformanceStats(
                total_trades=0,
                wins=0,
                losses=0,
                pushes=0,
                bail_outs=0,
                total_pnl=0,
                gross_profit=0,
                gross_loss=0,
                win_rate=0,
                profit_factor=0,
                avg_win=0,
                avg_loss=0,
                pnl_by_sport={},
                win_rate_by_sport={},
                pnl_today=0,
                pnl_this_week=0,
                pnl_this_month=0
            )

        # Count outcomes
        wins = [p for p in closed if p.status == PositionStatus.CLOSED_WIN]
        losses = [p for p in closed if p.status == PositionStatus.CLOSED_LOSS]
        pushes = [p for p in closed if p.status == PositionStatus.CLOSED_PUSH]
        bail_outs = [p for p in closed if p.status == PositionStatus.BAILED_OUT]

        # P&L
        total_pnl = sum(p.realized_pnl for p in closed)
        gross_profit = sum(p.realized_pnl for p in closed if p.realized_pnl > 0)
        gross_loss = abs(sum(p.realized_pnl for p in closed if p.realized_pnl < 0))

        # Ratios
        win_rate = len(wins) / len(closed) if closed else 0
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
        avg_win = gross_profit / len(wins) if wins else 0
        avg_loss = gross_loss / len(losses) if losses else 0

        # By sport
        pnl_by_sport = {}
        win_rate_by_sport = {}
        sports = set(p.sport for p in closed)

        for sport in sports:
            sport_positions = [p for p in closed if p.sport == sport]
            pnl_by_sport[sport] = sum(p.realized_pnl for p in sport_positions)
            sport_wins = [p for p in sport_positions if p.status == PositionStatus.CLOSED_WIN]
            win_rate_by_sport[sport] = len(sport_wins) / len(sport_positions) if sport_positions else 0

        # Time-based
        now = datetime.utcnow()
        today = now.replace(hour=0, minute=0, second=0, microsecond=0)
        week_ago = now - timedelta(days=7)
        month_ago = now - timedelta(days=30)

        pnl_today = sum(p.realized_pnl for p in closed if p.exit_time and p.exit_time >= today)
        pnl_this_week = sum(p.realized_pnl for p in closed if p.exit_time and p.exit_time >= week_ago)
        pnl_this_month = sum(p.realized_pnl for p in closed if p.exit_time and p.exit_time >= month_ago)

        return PerformanceStats(
            total_trades=len(closed),
            wins=len(wins),
            losses=len(losses),
            pushes=len(pushes),
            bail_outs=len(bail_outs),
            total_pnl=total_pnl,
            gross_profit=gross_profit,
            gross_loss=gross_loss,
            win_rate=win_rate,
            profit_factor=profit_factor,
            avg_win=avg_win,
            avg_loss=avg_loss,
            pnl_by_sport=pnl_by_sport,
            win_rate_by_sport=win_rate_by_sport,
            pnl_today=pnl_today,
            pnl_this_week=pnl_this_week,
            pnl_this_month=pnl_this_month
        )

    def format_stats_message(self, stats: PerformanceStats) -> str:
        """Format stats for Telegram."""
        lines = [
            "📈 **PAPER TRADING STATS**",
            "",
            f"**Bankroll:** ${self.current_bankroll:,.2f}",
            f"**Total P&L:** ${stats.total_pnl:+,.2f}",
            f"**Max Drawdown:** {self.max_drawdown:.1%}",
            "",
            f"**Trades:** {stats.total_trades}",
            f"├─ Wins: {stats.wins} ({stats.win_rate:.0%})",
            f"├─ Losses: {stats.losses}",
            f"├─ Pushes: {stats.pushes}",
            f"└─ Bail-outs: {stats.bail_outs}",
            "",
            f"**Profit Factor:** {stats.profit_factor:.2f}",
            f"**Avg Win:** ${stats.avg_win:.2f}",
            f"**Avg Loss:** ${stats.avg_loss:.2f}",
            ""
        ]

        if stats.pnl_by_sport:
            lines.append("**By Sport:**")
            for sport, pnl in sorted(stats.pnl_by_sport.items(), key=lambda x: x[1], reverse=True):
                wr = stats.win_rate_by_sport.get(sport, 0)
                lines.append(f"├─ {sport.upper()}: ${pnl:+.2f} ({wr:.0%} WR)")

        lines.append("")
        lines.extend([
            "**Recent:**",
            f"├─ Today: ${stats.pnl_today:+.2f}",
            f"├─ Week: ${stats.pnl_this_week:+.2f}",
            f"└─ Month: ${stats.pnl_this_month:+.2f}"
        ])

        return "\n".join(lines)
