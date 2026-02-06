# position_monitor.py
"""
Monitor open positions for management signals.

Runs continuously to:
1. Update prices on open positions
2. Detect double-down opportunities
3. Detect bail-out signals
4. Alert on position management events
"""

import asyncio
import logging
from datetime import datetime, timedelta
from typing import List, Optional, Callable
from dataclasses import dataclass

from position_tracker import PositionTracker, Position
from trade_simulator import TradeSimulator, TradeDecision

logger = logging.getLogger(__name__)


@dataclass
class PositionAlert:
    """Alert for position management event."""
    position: Position
    alert_type: str  # "add", "bail", "unrealized_gain", "unrealized_loss"
    message: str
    current_price: float
    unrealized_pnl: float


class PositionMonitor:
    """
    Monitor open positions continuously.

    Integrates with pipeline to:
    1. Fetch current prices for open positions
    2. Evaluate for management signals
    3. Send alerts for position events
    """

    def __init__(
        self,
        position_tracker: PositionTracker,
        trade_simulator: TradeSimulator,
        kalshi_client,  # Injected
        on_alert: Optional[Callable[[PositionAlert], None]] = None,
        poll_interval_seconds: int = 30
    ):
        self.positions = position_tracker
        self.simulator = trade_simulator
        self.kalshi = kalshi_client
        self.on_alert = on_alert
        self.poll_interval = poll_interval_seconds
        self._running = False

        # Track alerts to avoid spam
        self.last_alert_time: dict = {}  # position_id -> datetime
        self.alert_cooldown = timedelta(minutes=5)

    async def start(self):
        """Start continuous monitoring."""
        self._running = True
        logger.info("Starting position monitor")

        while self._running:
            try:
                await self._monitor_cycle()
            except Exception as e:
                logger.error(f"Position monitor error: {e}")

            await asyncio.sleep(self.poll_interval)

    def stop(self):
        """Stop monitoring."""
        self._running = False
        logger.info("Position monitor stopped")

    async def _monitor_cycle(self):
        """Single monitoring cycle."""
        open_positions = self.positions.get_open_positions()

        if not open_positions:
            return

        logger.debug(f"Monitoring {len(open_positions)} open positions")

        for position in open_positions:
            await self._monitor_position(position)

    async def _monitor_position(self, position: Position):
        """Monitor a single position."""
        try:
            # Fetch current market data
            market = await self.kalshi.get_market(position.market_ticker)
            if not market:
                logger.warning(f"Could not fetch market {position.market_ticker}")
                return

            current_price = market.get("yes_price", position.current_price)

            # Update position with current price
            self.positions.update_price(position.market_ticker, current_price)

            # Calculate unrealized P&L
            unrealized = position.calculate_unrealized_pnl(current_price)

            # Check for significant unrealized gain/loss
            await self._check_unrealized_pnl(position, current_price, unrealized)

            # Re-evaluate edge with current data
            # (This would need model recalculation - simplified here)
            await self._check_position_health(position, market)

        except Exception as e:
            logger.error(f"Error monitoring position {position.position_id}: {e}")

    async def _check_unrealized_pnl(
        self,
        position: Position,
        current_price: float,
        unrealized: float
    ):
        """Check for significant unrealized P&L and alert."""
        pnl_pct = unrealized / position.total_size_usd if position.total_size_usd > 0 else 0

        # Alert on significant gain (>20%)
        if pnl_pct > 0.20:
            await self._send_alert(PositionAlert(
                position=position,
                alert_type="unrealized_gain",
                message=f"Position up {pnl_pct:.0%} (${unrealized:+.2f})",
                current_price=current_price,
                unrealized_pnl=unrealized
            ))

        # Alert on significant loss (>30%)
        elif pnl_pct < -0.30:
            await self._send_alert(PositionAlert(
                position=position,
                alert_type="unrealized_loss",
                message=f"Position down {pnl_pct:.0%} (${unrealized:+.2f})",
                current_price=current_price,
                unrealized_pnl=unrealized
            ))

    async def _check_position_health(self, position: Position, market: dict):
        """
        Check if position should be managed.

        Note: Full implementation would recalculate model probability.
        This simplified version checks price movement.
        """
        current_price = market.get("yes_price", 0.5)

        # Calculate implied edge based on entry model_prob vs current price
        if position.side.value == "YES":
            current_edge = (position.model_prob - current_price) * 100
        else:
            current_edge = (current_price - (1 - position.model_prob)) * 100

        # If edge has flipped significantly, simulator will handle bail
        # This is a backup check
        if current_edge < -10:  # Edge flipped by 10%+
            logger.warning(
                f"Position {position.position_id} edge flipped: "
                f"entry {position.edge_pct:.1f}% → current {current_edge:.1f}%"
            )

    async def _send_alert(self, alert: PositionAlert):
        """Send alert if not in cooldown."""
        pos_id = alert.position.position_id

        # Check cooldown
        if pos_id in self.last_alert_time:
            if datetime.utcnow() - self.last_alert_time[pos_id] < self.alert_cooldown:
                return

        self.last_alert_time[pos_id] = datetime.utcnow()

        if self.on_alert:
            self.on_alert(alert)

        logger.info(f"Position alert: {alert.alert_type} | {alert.message}")
