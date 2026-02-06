#!/usr/bin/env python3
"""Sprint 21: Kalshi Edge — Unified CLI

Spec CLI:
- --sport choices: nba, nfl, ufc, tennis, soccer, cbb, econ, all
- --dry-run, --threshold, --bankroll, --poll-interval, --min-confidence

Sprint 31:
- Daily digest auto-push scheduled at 23:00 (via APScheduler)

Note: This repo uses python3 (python may not exist on some systems).
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import signal
from datetime import datetime, timezone

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.date import DateTrigger

from daily_digest import DailyDigest
from unified_pipeline import UnifiedPipeline
from game_schedule import get_report_times, format_time_pt
from reporting import PregameReport, EODReport
from position_tracker import PositionTracker
from paper_trading_stats import PaperTradingStats


def _setup_logging() -> None:
    os.makedirs("/home/claude/kalshi-edge/logs", exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    fh = logging.FileHandler("/home/claude/kalshi-edge/logs/kalshi_edge.log")
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s"))
    logging.getLogger().addHandler(fh)


async def run_daily_digest() -> None:
    """Scheduled job: generate + send daily digest to Kalshi topic."""
    dd = DailyDigest()
    await dd.send_digest()


async def send_pregame_report() -> None:
    """Send pre-game report showing positions taken."""
    logger = logging.getLogger(__name__)
    logger.info("Sending pre-game report...")
    
    try:
        tracker = PositionTracker(store_path="data/positions.json")
        stats = PaperTradingStats(tracker, store_path="data/paper_trading_stats.json")
        
        report = PregameReport(tracker, stats)
        data = report.generate()
        message = report.format(data)
        
        # Send via relay spool
        await _send_report_message(message)
        logger.info(f"Pre-game report sent: {data['total_positions']} positions")
    except Exception as e:
        logger.error(f"Failed to send pre-game report: {e}")


async def send_eod_report() -> None:
    """Send end-of-day report with results."""
    logger = logging.getLogger(__name__)
    logger.info("Sending EOD report...")
    
    try:
        tracker = PositionTracker(store_path="data/positions.json")
        stats = PaperTradingStats(tracker, store_path="data/paper_trading_stats.json")
        
        report = EODReport(tracker, stats)
        data = report.generate()
        message = report.format(data)
        
        # Send via relay spool
        await _send_report_message(message)
        logger.info(f"EOD report sent: ${data['total_pnl']:+.2f} P&L")
    except Exception as e:
        logger.error(f"Failed to send EOD report: {e}")


async def _send_report_message(message: str) -> None:
    """Send a report message via the Clawdbot relay spool."""
    import json
    from datetime import datetime
    from pathlib import Path
    
    spool = Path("/home/claude/kalshi-edge/state/outgoing_alerts.jsonl")
    spool.parent.mkdir(parents=True, exist_ok=True)
    
    dm_chat_id = os.environ.get("TELEGRAM_CHAT_ID", "1632712370")
    
    rec = {
        "ts": datetime.utcnow().isoformat() + "Z",
        "chat_id": str(dm_chat_id),
        "thread_id": None,
        "parse_mode": "HTML",
        "text": message,
    }
    
    with spool.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


async def schedule_dynamic_reports(scheduler: AsyncIOScheduler) -> None:
    """Schedule pre-game and EOD reports based on today's game times."""
    logger = logging.getLogger(__name__)
    
    try:
        pregame_time, eod_time = await get_report_times()
        
        if pregame_time is None:
            logger.info("No games scheduled today - skipping dynamic reports")
            return
        
        now = datetime.now(timezone.utc)
        
        # Schedule pre-game report (if not already past)
        if pregame_time > now:
            scheduler.add_job(
                send_pregame_report,
                trigger=DateTrigger(run_date=pregame_time),
                id="pregame_report",
                replace_existing=True,
                misfire_grace_time=300
            )
            logger.info(f"Pre-game report scheduled: {pregame_time.isoformat()} ({format_time_pt(pregame_time)})")
        else:
            logger.info(f"Pre-game time already passed: {pregame_time.isoformat()}")
        
        # Schedule EOD report
        if eod_time > now:
            scheduler.add_job(
                send_eod_report,
                trigger=DateTrigger(run_date=eod_time),
                id="eod_report",
                replace_existing=True,
                misfire_grace_time=600
            )
            logger.info(f"EOD report scheduled: {eod_time.isoformat()} ({format_time_pt(eod_time)})")
        else:
            logger.info(f"EOD time already passed: {eod_time.isoformat()}")
            
    except Exception as e:
        logger.error(f"Failed to schedule dynamic reports: {e}")


def setup_scheduler() -> AsyncIOScheduler:
    """Create and configure APScheduler for background jobs."""
    scheduler = AsyncIOScheduler(timezone=timezone.utc)

    # Fallback: Run daily digest at 23:00 UTC if no dynamic EOD scheduled
    trigger = CronTrigger(hour=23, minute=0)
    scheduler.add_job(run_daily_digest, trigger=trigger, id="daily_digest", replace_existing=True, misfire_grace_time=3600)
    
    # Re-check game schedule daily at 10:00 UTC (2 AM PT) for next day's games
    refresh_trigger = CronTrigger(hour=10, minute=0)
    scheduler.add_job(
        lambda: asyncio.create_task(schedule_dynamic_reports(scheduler)),
        trigger=refresh_trigger,
        id="refresh_game_schedule",
        replace_existing=True
    )

    return scheduler


async def _amain() -> None:
    p = argparse.ArgumentParser(description="Kalshi Edge unified pipeline")
    p.add_argument(
        "--sport",
        choices=["nba", "nfl", "ufc", "tennis", "soccer", "cbb", "econ", "all"],
        default="nba",
        help="Sport to monitor (default: nba)",
    )
    p.add_argument("--dry-run", action="store_true", help="Do not send alerts")
    p.add_argument(
        "--threshold",
        type=float,
        default=0.08,
        help="Base edge threshold (probability, default 0.08)",
    )
    p.add_argument(
        "--bankroll",
        type=float,
        default=None,
        help="Override bankroll (also sets env BANKROLL)",
    )
    p.add_argument(
        "--poll-interval",
        type=float,
        default=5.0,
        help="Polling interval seconds (default 5)",
    )
    p.add_argument(
        "--min-confidence",
        type=int,
        default=40,
        help="Minimum confidence to alert (0-100, default 40)",
    )

    args = p.parse_args()

    if args.bankroll is not None:
        os.environ["BANKROLL"] = str(float(args.bankroll))

    config = {
        "base_edge_threshold": float(args.threshold),
        "min_confidence": int(args.min_confidence),
        "poll_interval": float(args.poll_interval),
        "cooldown_seconds": 300,
    }

    pipe = UnifiedPipeline(config=config)

    def _handle_signal(signum, frame):
        _ = frame
        logging.getLogger(__name__).info(f"Received signal {signum}, stopping...")
        pipe.stop()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    # Sprint 31: daily digest background scheduler
    # Sprint 35: dynamic pre-game and EOD reports
    scheduler = setup_scheduler()
    scheduler.start()
    
    # Schedule dynamic reports based on today's games
    await schedule_dynamic_reports(scheduler)
    
    try:
        for job_id in ["pregame_report", "eod_report", "daily_digest"]:
            job = scheduler.get_job(job_id)
            if job and job.next_run_time:
                logging.getLogger(__name__).info(f"{job_id} scheduled: {job.next_run_time}")
    except Exception:
        pass

    # Run continuously; systemd keeps it alive.
    sports = [args.sport]
    await pipe.run(sports=sports, dry_run=bool(args.dry_run))


def main() -> None:
    _setup_logging()
    asyncio.run(_amain())


if __name__ == "__main__":
    main()
