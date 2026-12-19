"""US Eastern Time (America/New_York) background scheduler for automated intelligence updates."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

from src.pipeline import run_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("scheduler")
ET = ZoneInfo("America/New_York")


def main() -> None:
    scheduler = BlockingScheduler(timezone=ET)

    # 1. 美东盘前早报 (工作日 08:30 ET)
    scheduler.add_job(
        run_pipeline,
        CronTrigger(day_of_week="mon-fri", hour=8, minute=30, timezone=ET),
        kwargs={"mode": "full"},
        id="premarket_full",
        name="美东盘前全量情报早报",
    )

    # 2. 美东盘中每 30 分钟扫描事件与 SEC 8-K (工作日 09:30 - 16:00 ET)
    scheduler.add_job(
        run_pipeline,
        CronTrigger(day_of_week="mon-fri", hour="9-16", minute="0,30", timezone=ET),
        kwargs={"mode": "events"},
        id="intraday_events",
        name="美东盘中实时事件/SEC监控",
    )

    # 3. 美东盘后量化与三合一复盘 (工作日 16:35 ET)
    scheduler.add_job(
        run_pipeline,
        CronTrigger(day_of_week="mon-fri", hour=16, minute=35, timezone=ET),
        kwargs={"mode": "full"},
        id="postmarket_full",
        name="美东盘后全量量化复盘",
    )

    logger.info("美股本地情报定时调度器已启动 (时区: America/New_York)...")
    logger.info("已注册任务: 08:30 ET 盘前全量 | 09:30-16:00 ET 每30分钟事件扫描 | 16:35 ET 盘后全量复盘")
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("定时调度器已停止。")


if __name__ == "__main__":
    main()
