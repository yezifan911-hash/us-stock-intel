"""Main orchestration pipeline for US Stock Intelligence Network."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

# Ensure project root is importable when invoked as script
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rich.console import Console
from rich.table import Table

from src.ai.gemini_analyzer import GeminiAnalyzer
from src.collectors.market_data import collect_market_data
from src.collectors.news_rss import collect_news_and_events
from src.collectors.sec_edgar import collect_sec_filings
from src.config import load_config
from src.db import IntelDatabase
from src.engines.event_engine import enrich_recent_events
from src.engines.fusion_engine import run_fusion_engine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
console = Console()


def run_pipeline(mode: str = "full", export_cache: bool = False) -> dict[str, Any]:
    """Execute data collection, enrichment, and 3-engine fusion.

    mode:
      - 'full': market OHLCV + fundamentals + options + SEC EDGAR + news/RSS + fusion
      - 'events': SEC EDGAR + news/RSS + event enrichment + fusion
      - 'quant': market OHLCV + fusion
    """
    cfg = load_config()
    db = IntelDatabase()
    analyzer = GeminiAnalyzer(cfg)
    result: dict[str, Any] = {"mode": mode, "tickers": cfg.tickers}

    try:
        if mode in ("full", "quant"):
            console.print("[bold cyan]1/4[/] 正在采集美股复权行情、财务基本面与期权情绪...")
            result["market"] = collect_market_data(cfg, db)

        if mode in ("full", "events"):
            console.print("[bold cyan]2/4[/] 正在拉取 SEC EDGAR 官方公告 (10-K/10-Q/8-K/Form 4)...")
            result["sec"] = collect_sec_filings(cfg, db)

            console.print("[bold cyan]3/4[/] 正在采集多源美股快讯与宏观 RSS 情报流...")
            result["news"] = collect_news_and_events(cfg, db)
            result["events_enriched"] = enrich_recent_events(cfg, db, analyzer)

        console.print("[bold cyan]4/4[/] 正在运行基本面 + 事件 + 量化三引擎融合与 Markdown 档案沉淀...")
        snapshots = run_fusion_engine(cfg, db, analyzer)
        result["snapshots_count"] = len(snapshots)

        summary = (
            f"mode={mode} | tickers={len(cfg.tickers)} | "
            f"ohlcv={result.get('market', {}).get('ohlcv_rows', 0)} | "
            f"sec_new={result.get('sec', {}).get('filings_inserted', 0)} | "
            f"news_new={result.get('news', {}).get('inserted_new', 0)}"
        )
        db.log_run(mode=mode, status="success", summary=summary)
        db.mark_local_updated(tickers=cfg.tickers)
        if export_cache:
            console.print("[bold cyan]5/5[/] 正在导出轻量 Parquet + SQLite 快照到 cloud_cache/ ...")
            db.export_cloud_cache(tickers=cfg.tickers)
        result["summary"] = summary
        _print_summary_table(snapshots)
        return result
    except Exception as exc:
        db.log_run(mode=mode, status="error", summary=str(exc))
        raise


def _print_summary_table(snapshots: list[dict[str, Any]]) -> None:
    table = Table(title="US Stock Intel — 三引擎融合信号总览")
    table.add_column("代码", style="bold cyan")
    table.add_column("收盘价", justify="right")
    table.add_column("1D%", justify="right")
    table.add_column("基本面", justify="center")
    table.add_column("短期事件", justify="center")
    table.add_column("量化信号", justify="center")
    table.add_column("综合分/建议", style="bold")
    table.add_column("ATR止损", justify="right")

    for s in snapshots:
        c1d = s.get("change_1d_pct")
        c1d_str = f"{c1d:+.2f}%" if isinstance(c1d, (int, float)) else "N/A"
        table.add_row(
            s["ticker"],
            f"${s['close_price']}" if s.get("close_price") else "N/A",
            c1d_str,
            f"{s['fundamental_grade']} ({s['fundamental_score']})",
            f"{s['event_bias']} ({s['event_score']})",
            f"{s['quant_action']} ({s['quant_score']})",
            f"{s['fusion_score']} | {s['fusion_action']}",
            f"${s['stop_loss']}" if s.get("stop_loss") else "N/A",
        )
    console.print(table)


def main() -> None:
    parser = argparse.ArgumentParser(description="US Stock Intelligence Pipeline")
    parser.add_argument(
        "--mode",
        choices=["full", "events", "quant"],
        default="full",
        help="Pipeline execution mode",
    )
    parser.add_argument(
        "--export-cache",
        action="store_true",
        help="Export lightweight snapshot to cloud_cache/ for cloud dashboard auto-sync",
    )
    args = parser.parse_args()
    run_pipeline(mode=args.mode, export_cache=args.export_cache)


if __name__ == "__main__":
    main()
