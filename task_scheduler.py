# task_scheduler.py
"""
Scheduled task runner for daily/weekly digests.

Tasks:
- Daily (23:00 UTC): P&L digest + calibration report
- Weekly (Sunday 23:00 UTC): Weekly summary
"""

import asyncio
import logging
from datetime import datetime, timedelta, time
from typing import Callable, Optional, List
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class ScheduledTask:
    """A scheduled task."""
    name: str
    callback: Callable
    schedule_type: str  # "daily", "weekly"
    time_utc: time  # Time of day to run (UTC)
    day_of_week: Optional[int] = None  # 0=Monday, 6=Sunday (for weekly)
    last_run: Optional[datetime] = None
    enabled: bool = True


class TaskScheduler:
    """
    Schedule and run periodic tasks.
    
    Integrates with:
    - ReportGenerator for digest generation
    - TelegramAlerter for sending reports
    """
    
    def __init__(self):
        self.tasks: List[ScheduledTask] = []
        self._running = False
        self._check_interval = 60  # Check every minute
    
    def add_daily_task(
        self,
        name: str,
        callback: Callable,
        hour_utc: int = 23,
        minute_utc: int = 0
    ):
        """Add a task that runs daily at specified time."""
        task = ScheduledTask(
            name=name,
            callback=callback,
            schedule_type="daily",
            time_utc=time(hour_utc, minute_utc)
        )
        self.tasks.append(task)
        logger.info(f"Added daily task: {name} at {hour_utc}:{minute_utc:02d} UTC")
    
    def add_weekly_task(
        self,
        name: str,
        callback: Callable,
        day_of_week: int,  # 0=Monday, 6=Sunday
        hour_utc: int = 23,
        minute_utc: int = 0
    ):
        """Add a task that runs weekly on specified day."""
        day_names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        task = ScheduledTask(
            name=name,
            callback=callback,
            schedule_type="weekly",
            time_utc=time(hour_utc, minute_utc),
            day_of_week=day_of_week
        )
        self.tasks.append(task)
        logger.info(f"Added weekly task: {name} on {day_names[day_of_week]} at {hour_utc}:{minute_utc:02d} UTC")
    
    async def start(self):
        """Start the scheduler loop."""
        self._running = True
        logger.info(f"Task scheduler started with {len(self.tasks)} tasks")
        
        while self._running:
            try:
                await self._check_tasks()
            except Exception as e:
                logger.error(f"Scheduler error: {e}")
            
            await asyncio.sleep(self._check_interval)
    
    def stop(self):
        """Stop the scheduler."""
        self._running = False
        logger.info("Task scheduler stopped")
    
    async def _check_tasks(self):
        """Check and run due tasks."""
        now = datetime.utcnow()
        
        for task in self.tasks:
            if not task.enabled:
                continue
            
            if self._is_due(task, now):
                await self._run_task(task)
    
    def _is_due(self, task: ScheduledTask, now: datetime) -> bool:
        """Check if a task is due to run."""
        # Check if we already ran today/this week
        if task.last_run:
            if task.schedule_type == "daily":
                if task.last_run.date() == now.date():
                    return False
            elif task.schedule_type == "weekly":
                # Check if we ran this week
                days_since_run = (now - task.last_run).days
                if days_since_run < 7:
                    return False
        
        # Check time
        current_time = now.time()
        scheduled_time = task.time_utc
        
        # Allow 2-minute window
        scheduled_dt = datetime.combine(now.date(), scheduled_time)
        time_diff = abs((now - scheduled_dt).total_seconds())
        
        if time_diff > 120:  # More than 2 minutes away
            return False
        
        # For weekly tasks, check day of week
        if task.schedule_type == "weekly":
            if now.weekday() != task.day_of_week:
                return False
        
        return True
    
    async def _run_task(self, task: ScheduledTask):
        """Run a scheduled task."""
        logger.info(f"Running scheduled task: {task.name}")
        
        try:
            if asyncio.iscoroutinefunction(task.callback):
                await task.callback()
            else:
                task.callback()
            
            task.last_run = datetime.utcnow()
            logger.info(f"Task completed: {task.name}")
            
        except Exception as e:
            logger.error(f"Task failed: {task.name} - {e}")
    
    async def run_task_now(self, name: str):
        """Manually run a task by name."""
        for task in self.tasks:
            if task.name == name:
                await self._run_task(task)
                return True
        return False
    
    def get_status(self) -> dict:
        """Get scheduler status."""
        return {
            "running": self._running,
            "tasks": [
                {
                    "name": t.name,
                    "type": t.schedule_type,
                    "time": t.time_utc.isoformat(),
                    "day": t.day_of_week,
                    "last_run": t.last_run.isoformat() if t.last_run else None,
                    "enabled": t.enabled
                }
                for t in self.tasks
            ]
        }


# Singleton scheduler instance
_scheduler: Optional[TaskScheduler] = None


def get_scheduler() -> TaskScheduler:
    """Get the global scheduler instance."""
    global _scheduler
    if _scheduler is None:
        _scheduler = TaskScheduler()
    return _scheduler


def setup_default_tasks(
    report_generator,
    alerter,
    dm_chat_id: str
):
    """
    Set up default scheduled tasks.
    
    Args:
        report_generator: ReportGenerator instance
        alerter: TelegramAlerter instance
        dm_chat_id: Chat ID to send digests to
    """
    scheduler = get_scheduler()
    
    async def send_daily_digest():
        """Generate and send daily digest."""
        try:
            digest = report_generator.generate_daily_digest()
            message = report_generator.format_daily_digest(digest)
            await alerter.send_message(dm_chat_id, message)
            logger.info("Daily digest sent")
        except Exception as e:
            logger.error(f"Failed to send daily digest: {e}")
    
    async def send_weekly_report():
        """Generate and send weekly report."""
        try:
            report = report_generator.generate_weekly_report()
            message = report_generator.format_weekly_report(report)
            await alerter.send_message(dm_chat_id, message)
            logger.info("Weekly report sent")
        except Exception as e:
            logger.error(f"Failed to send weekly report: {e}")
    
    # Add tasks
    scheduler.add_daily_task(
        name="daily_digest",
        callback=send_daily_digest,
        hour_utc=23,
        minute_utc=0
    )
    
    scheduler.add_weekly_task(
        name="weekly_report",
        callback=send_weekly_report,
        day_of_week=6,  # Sunday
        hour_utc=23,
        minute_utc=0
    )
    
    return scheduler
