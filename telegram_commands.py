# telegram_commands.py
"""
Handle Telegram commands from user.

Commands:
  /positions - List open positions
  /close <id> - Close a position
  /close all - Close all positions
  /bail <id> - Alias for close
  /hold <id> - Lock position from auto-management
  /unhold <id> - Unlock position
  /stats - Performance summary
  /stats week - Weekly breakdown
  /stats month - Monthly breakdown
  /pause - Pause new entries
  /resume - Resume entries
  /config - Show current settings
  /help - Show commands
"""

import logging
from datetime import datetime, timedelta
from typing import Optional, List
from dataclasses import dataclass
from enum import Enum

from position_tracker import PositionTracker, Position, PositionStatus
from trade_simulator import TradeSimulator
from paper_trading_stats import PaperTradingStats, PerformanceStats

# Optional import for auto-calibrator
try:
    from auto_calibrator import get_auto_calibrator
except ImportError:
    get_auto_calibrator = None

logger = logging.getLogger(__name__)


class CommandType(Enum):
    POSITIONS = "positions"
    CLOSE = "close"
    BAIL = "bail"
    HOLD = "hold"
    UNHOLD = "unhold"
    STATS = "stats"
    PAUSE = "pause"
    RESUME = "resume"
    CONFIG = "config"
    HELP = "help"
    UNKNOWN = "unknown"


@dataclass
class ParsedCommand:
    """Parsed command from user message."""
    command_type: CommandType
    args: List[str]
    raw_text: str


@dataclass
class CommandResult:
    """Result of command execution."""
    success: bool
    message: str
    data: Optional[dict] = None


class TelegramCommandHandler:
    """
    Handle Telegram commands.
    
    Integrates with:
    - PositionTracker for position management
    - TradeSimulator for pause/resume
    - PaperTradingStats for performance data
    """
    
    def __init__(
        self,
        position_tracker: PositionTracker,
        trade_simulator: TradeSimulator,
        paper_stats: PaperTradingStats
    ):
        self.positions = position_tracker
        self.simulator = trade_simulator
        self.stats = paper_stats
        
        # State
        self.is_paused = False
        self.held_positions: set = set()  # position_ids locked from auto-management
    
    def parse_command(self, text: str) -> Optional[ParsedCommand]:
        """Parse a message into a command."""
        text = text.strip()
        
        if not text.startswith('/'):
            return None
        
        parts = text[1:].split()
        if not parts:
            return None
        
        cmd = parts[0].lower()
        args = parts[1:] if len(parts) > 1 else []
        
        command_map = {
            "positions": CommandType.POSITIONS,
            "pos": CommandType.POSITIONS,
            "p": CommandType.POSITIONS,
            "close": CommandType.CLOSE,
            "c": CommandType.CLOSE,
            "bail": CommandType.BAIL,
            "b": CommandType.BAIL,
            "hold": CommandType.HOLD,
            "unhold": CommandType.UNHOLD,
            "stats": CommandType.STATS,
            "s": CommandType.STATS,
            "pause": CommandType.PAUSE,
            "resume": CommandType.RESUME,
            "start": CommandType.RESUME,
            "config": CommandType.CONFIG,
            "settings": CommandType.CONFIG,
            "help": CommandType.HELP,
            "h": CommandType.HELP,
        }
        
        command_type = command_map.get(cmd, CommandType.UNKNOWN)
        
        return ParsedCommand(
            command_type=command_type,
            args=args,
            raw_text=text
        )
    
    async def handle_command(self, text: str) -> CommandResult:
        """
        Handle a command and return result.
        Main entry point called by Telegram bot.
        """
        parsed = self.parse_command(text)
        if not parsed:
            return CommandResult(False, "Not a command")
        
        handlers = {
            CommandType.POSITIONS: self._handle_positions,
            CommandType.CLOSE: self._handle_close,
            CommandType.BAIL: self._handle_close,  # Alias
            CommandType.HOLD: self._handle_hold,
            CommandType.UNHOLD: self._handle_unhold,
            CommandType.STATS: self._handle_stats,
            CommandType.PAUSE: self._handle_pause,
            CommandType.RESUME: self._handle_resume,
            CommandType.CONFIG: self._handle_config,
            CommandType.HELP: self._handle_help,
            CommandType.UNKNOWN: self._handle_unknown,
        }
        
        handler = handlers.get(parsed.command_type, self._handle_unknown)
        
        try:
            return await handler(parsed)
        except Exception as e:
            logger.error(f"Command error: {e}")
            return CommandResult(False, f"Error: {str(e)}")
    
    async def _handle_positions(self, cmd: ParsedCommand) -> CommandResult:
        """List open positions."""
        open_positions = self.positions.get_open_positions()
        
        if not open_positions:
            return CommandResult(
                True,
                "📭 **No open positions**\nSystem is watching for edges..."
            )
        
        lines = [f"📊 **OPEN POSITIONS** ({len(open_positions)})\n"]
        
        total_unrealized = 0.0
        
        for pos in sorted(open_positions, key=lambda p: p.entry_time, reverse=True):
            # Calculate current P&L
            unrealized = pos.unrealized_pnl
            total_unrealized += unrealized
            pnl_str = f"${unrealized:+.2f}" if unrealized else "—"
            pnl_emoji = "🟢" if unrealized > 0 else "🔴" if unrealized < 0 else "⚪"
            
            # Hold status
            hold_flag = " 🔒" if pos.position_id in self.held_positions else ""
            
            # Event-driven flag
            event_flag = " ⚡" if getattr(pos, 'event_signal_id', None) else ""
            
            lines.append(f"**{pos.market_title}**{hold_flag}{event_flag}")
            lines.append(f"├─ ID: `{pos.position_id}`")
            lines.append(f"├─ {pos.side.value} @ {pos.avg_entry_price*100:.0f}¢")
            lines.append(f"├─ Size: ${pos.total_size_usd:.2f}")
            lines.append(f"├─ Current: {pos.current_price*100:.0f}¢" if pos.current_price else "├─ Current: —")
            lines.append(f"└─ P&L: {pnl_emoji} {pnl_str}")
            lines.append("")
        
        # Total
        total_emoji = "🟢" if total_unrealized > 0 else "🔴" if total_unrealized < 0 else "⚪"
        lines.append(f"**Total Unrealized:** {total_emoji} ${total_unrealized:+.2f}")
        
        # Legend
        lines.append("\n_🔒 = held, ⚡ = news-driven_")
        
        return CommandResult(True, "\n".join(lines))
    
    async def _handle_close(self, cmd: ParsedCommand) -> CommandResult:
        """Close a position."""
        if not cmd.args:
            return CommandResult(
                False,
                "❌ Usage: `/close <position_id>` or `/close all`"
            )
        
        target = cmd.args[0].lower()
        
        if target == "all":
            return await self._close_all_positions()
        
        # Find position by ID (partial match)
        position = self._find_position(target)
        if not position:
            return CommandResult(
                False,
                f"❌ Position not found: `{target}`\nUse `/positions` to see open positions."
            )
        
        # Close it
        current_price = position.current_price or position.entry_price
        pnl = self.positions.close_position(
            position.position_id,
            exit_price=current_price,
            exit_reason="Manual close by user"
        )
        
        # Update calibration
        self._record_outcome(position, pnl)
        
        # Remove from held if applicable
        self.held_positions.discard(position.position_id)
        
        pnl_str = f"${pnl:+.2f}" if pnl else "$0.00"
        
        return CommandResult(
            True,
            f"✅ **Position Closed**\n"
            f"**{position.market_title}**\n"
            f"├─ Entry: {position.avg_entry_price*100:.0f}¢\n"
            f"├─ Exit: {current_price*100:.0f}¢\n"
            f"└─ P&L: {pnl_str}",
            data={"position_id": position.position_id, "pnl": pnl}
        )
    
    async def _close_all_positions(self) -> CommandResult:
        """Close all open positions."""
        open_positions = self.positions.get_open_positions()
        
        if not open_positions:
            return CommandResult(True, "📭 No positions to close")
        
        total_pnl = 0.0
        closed_count = 0
        
        for pos in open_positions:
            current_price = pos.current_price or pos.entry_price
            pnl = self.positions.close_position(
                pos.position_id,
                exit_price=current_price,
                exit_reason="Manual close all by user"
            )
            if pnl:
                total_pnl += pnl
            closed_count += 1
            
            # Update calibration
            self._record_outcome(pos, pnl)
        
        self.held_positions.clear()
        
        return CommandResult(
            True,
            f"✅ **Closed {closed_count} Positions**\n"
            f"Total P&L: ${total_pnl:+.2f}",
            data={"closed": closed_count, "total_pnl": total_pnl}
        )
    
    async def _handle_hold(self, cmd: ParsedCommand) -> CommandResult:
        """Hold a position (prevent auto-management)."""
        if not cmd.args:
            return CommandResult(
                False,
                "❌ Usage: `/hold <position_id>`"
            )
        
        position = self._find_position(cmd.args[0])
        if not position:
            return CommandResult(False, f"❌ Position not found: `{cmd.args[0]}`")
        
        self.held_positions.add(position.position_id)
        
        return CommandResult(
            True,
            f"🔒 **Position Held**\n"
            f"**{position.market_title}**\n"
            f"This position will not be auto-managed (no auto-bail).\n"
            f"Use `/unhold {position.position_id}` to release."
        )
    
    async def _handle_unhold(self, cmd: ParsedCommand) -> CommandResult:
        """Unhold a position (allow auto-management)."""
        if not cmd.args:
            return CommandResult(
                False,
                "❌ Usage: `/unhold <position_id>`"
            )
        
        position = self._find_position(cmd.args[0])
        if not position:
            return CommandResult(False, f"❌ Position not found: `{cmd.args[0]}`")
        
        self.held_positions.discard(position.position_id)
        
        return CommandResult(
            True,
            f"🔓 **Position Released**\n"
            f"**{position.market_title}**\n"
            f"Auto-management re-enabled."
        )
    
    async def _handle_stats(self, cmd: ParsedCommand) -> CommandResult:
        """Show performance stats."""
        period = cmd.args[0].lower() if cmd.args else "all"
        
        # Determine time range
        since = None
        period_label = "All Time"
        
        if period in ("today", "day", "d"):
            since = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
            period_label = "Today"
        elif period in ("week", "w"):
            since = datetime.utcnow() - timedelta(days=7)
            period_label = "Past 7 Days"
        elif period in ("month", "m"):
            since = datetime.utcnow() - timedelta(days=30)
            period_label = "Past 30 Days"
        
        # Calculate stats
        perf = self.stats.calculate_stats(since)
        message = self.stats.format_stats_message(perf)
        message = message.replace("**PAPER TRADING STATS**", f"**PAPER TRADING STATS** ({period_label})")
        
        return CommandResult(True, message)
    
    async def _handle_pause(self, cmd: ParsedCommand) -> CommandResult:
        """Pause new position entries."""
        if self.is_paused:
            return CommandResult(True, "⏸️ Already paused")
        
        self.is_paused = True
        self.simulator.pause("User requested pause")
        
        return CommandResult(
            True,
            "⏸️ **Entries Paused**\n"
            "No new positions will be opened.\n"
            "Existing positions continue to be monitored.\n"
            "Use `/resume` to restart entries."
        )
    
    async def _handle_resume(self, cmd: ParsedCommand) -> CommandResult:
        """Resume position entries."""
        if not self.is_paused:
            return CommandResult(True, "▶️ Already running")
        
        self.is_paused = False
        self.simulator.resume()
        
        return CommandResult(
            True,
            "▶️ **Entries Resumed**\n"
            "System is now taking new positions."
        )
    
    async def _handle_config(self, cmd: ParsedCommand) -> CommandResult:
        """Show current configuration."""
        config = self.simulator.config
        
        message = f"""⚙️ **CURRENT CONFIG**

**Entry Thresholds:**
├─ Min Edge: {config.min_edge_to_enter}%
├─ Min Confidence: {config.min_confidence_to_enter}
└─ Base Size: {config.base_position_pct*100}% of bankroll

**Position Management:**
├─ Add Threshold: +{config.add_threshold_edge_increase}% edge increase
├─ Bail Threshold: {config.bail_threshold_edge_flip}% edge flip
└─ Max Position: {config.max_position_pct*100}% of bankroll

**Limits:**
├─ Max Open: {config.max_open_positions} positions
└─ Max Per Sport: {config.max_positions_per_sport}

**Status:**
├─ Entries: {'⏸️ Paused' if self.is_paused else '▶️ Active'}
├─ Open Positions: {len(self.positions.get_open_positions())}
└─ Held Positions: {len(self.held_positions)}

**Bankroll:** ${self.simulator.bankroll:,.2f}"""
        
        return CommandResult(True, message)
    
    async def _handle_help(self, cmd: ParsedCommand) -> CommandResult:
        """Show help."""
        message = """📖 **COMMANDS**

**Position Management:**
├─ `/positions` — List open positions
├─ `/close <id>` — Close a position
├─ `/close all` — Close all positions
├─ `/hold <id>` — Lock from auto-bail
└─ `/unhold <id>` — Unlock position

**Performance:**
├─ `/stats` — All-time performance
├─ `/stats week` — Past 7 days
└─ `/stats month` — Past 30 days

**Control:**
├─ `/pause` — Stop new entries
├─ `/resume` — Resume entries
└─ `/config` — Show settings

**Shortcuts:**
├─ `/p` = `/positions`
├─ `/c` = `/close`
├─ `/s` = `/stats`
└─ `/b` = `/bail` (same as close)

_Position IDs support partial matching_"""
        
        return CommandResult(True, message)
    
    async def _handle_unknown(self, cmd: ParsedCommand) -> CommandResult:
        """Handle unknown command."""
        return CommandResult(
            False,
            f"❓ Unknown command: `{cmd.raw_text}`\nUse `/help` to see available commands."
        )
    
    def _find_position(self, identifier: str) -> Optional[Position]:
        """Find position by ID (supports partial match)."""
        identifier = identifier.lower()
        
        for pos in self.positions.get_open_positions():
            if pos.position_id.lower() == identifier:
                return pos
            if identifier in pos.position_id.lower():
                return pos
            if identifier in pos.market_ticker.lower():
                return pos
        
        return None
    
    def _record_outcome(self, position: Position, pnl: Optional[float]):
        """Record outcome to auto-calibrator."""
        if pnl is None:
            return
        
        if get_auto_calibrator is None:
            return
        
        try:
            calibrator = get_auto_calibrator()
            
            # Determine outcome (True if recommended side won)
            actual = pnl > 0
            
            calibrator.record_outcome(
                prediction_id=position.position_id,
                context_key=position.bucket_id,
                p_model=position.model_prob,
                actual=actual,
                ts=position.entry_time.isoformat() if position.entry_time else None
            )
            
            logger.info(f"Recorded outcome to calibrator: {position.bucket_id} → {actual}")
        except Exception as e:
            logger.error(f"Failed to record outcome: {e}")
    
    def is_position_held(self, position_id: str) -> bool:
        """Check if position is held from auto-management."""
        return position_id in self.held_positions


# Alias for backward compatibility
CommandHandler = TelegramCommandHandler
