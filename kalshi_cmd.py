#!/usr/bin/env python3
"""CLI for Kalshi Edge commands.

Usage:
    python3 kalshi_cmd.py /positions
    python3 kalshi_cmd.py /stats
    python3 kalshi_cmd.py /config
    python3 kalshi_cmd.py /close all
"""

import asyncio
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from position_tracker import PositionTracker
from trade_simulator import TradeSimulator, SimulatorConfig
from paper_trading_stats import PaperTradingStats
from telegram_commands import TelegramCommandHandler


async def main():
    if len(sys.argv) < 2:
        print("Usage: python3 kalshi_cmd.py /command [args...]")
        sys.exit(1)
    
    # Build command from args
    command = " ".join(sys.argv[1:])
    if not command.startswith("/"):
        command = "/" + command
    
    # Initialize components
    tracker = PositionTracker(store_path="data/positions.json")
    simulator = TradeSimulator(
        tracker,
        config=SimulatorConfig(
            min_edge_to_enter=5.0,
            min_confidence_to_enter=40,
            max_position_pct=0.05,
        ),
        bankroll=float(os.environ.get("BANKROLL", 1000.0)),
    )
    stats = PaperTradingStats(tracker, store_path="data/paper_stats.json")
    
    handler = TelegramCommandHandler(tracker, simulator, stats)
    
    # Execute command
    result = await handler.handle_command(command)
    
    # Output result (HTML → plain text for CLI)
    output = result.message
    # Strip HTML tags for CLI display
    import re
    output = re.sub(r'<[^>]+>', '', output)
    output = output.replace('&lt;', '<').replace('&gt;', '>').replace('&amp;', '&')
    
    print(output)
    
    return 0 if result.success else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
