"""Three-engine signal fusion (Fundamental + Event + Quant) & Obsidian-ready Markdown vault writer."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from src.ai.gemini_analyzer import GeminiAnalyzer
from src.config import AppConfig, BRIEFINGS_VAULT_DIR, TICKERS_VAULT_DIR, WatchlistItem
from src.db import IntelDatabase
from src.engines.event_engine import evaluate_ticker_events
from src.engines.fundamental_engine import evaluate_fundamentals
from src.engines.quant_engine import evaluate_quant_signal


def _write_ticker_markdown(
    item: WatchlistItem,
    snap: dict[str, Any],
    fund_data: dict[str, Any] | None,
    sec_filings: list[dict[str, Any]],
) -> None:
    d = snap["details"]
    qm = d.get("quant", {}).get("metrics", {})
    headlines = d.get("event", {}).get("top_headlines", [])
    fd = fund_data or {}

    hl_md = "\n".join(
        f"- **[{h['priority']} | {h['sentiment']}]** `{str(h['published_at'])[:10]}` [{h['title']}]({h['url']}) — *{h['source']}*"
        + (f"\n  - 解读：{h['ai_analysis']}" if h.get("ai_analysis") else "")
        for h in headlines
    ) or "- 近期暂无显著新闻事件"

    sec_md = "\n".join(
        f"- **`{f['form_type']}`** ({f['filing_date']}) — [{f['description']}]({f['url']})"
        for f in sec_filings[:8]
    ) or "- 暂无 SEC 申报记录"

    content = f"""# {item.ticker} — {item.name} 投研情报档案

> 更新时间 (UTC): `{snap['updated_at']}`  
> 行业：`{item.sector}` | 综合行动建议：**{snap['fusion_action']}** (`{snap['fusion_score']}/100`)

## 核心投资逻辑
{item.thesis or '暂无'}

## 三引擎综合雷达
| 维度 | 评分 | 状态/结论 |
| :--- | :---: | :--- |
| **长期基本面 (35%)** | **{snap['fundamental_score']}** | 等级 `{snap['fundamental_grade']}` |
| **短期事件催化 (25%)** | **{snap['event_score']}** | `{snap['event_bias']}` |
| **量化买卖择时 (40%)** | **{snap['quant_score']}** | `{snap['quant_action']}` / `{snap['trend_state']}` |
| **三合一综合分** | **{snap['fusion_score']}** | **{snap['fusion_action']}** |

## 量化买卖点与风控执行
- **最新收盘价**：`${snap['close_price']}` (1D: `{snap['change_1d_pct']}%` | 5D: `{snap['change_5d_pct']}%`)
- **参考入场区**：`{snap['entry_zone']}`
- **动态止损位 (ATR)**：`${snap['stop_loss']}` | **目标止盈位**：`${snap['take_profit']}`
- **关键均线**：EMA20 `${qm.get('ema20')}` / EMA50 `${qm.get('ema50')}` / EMA200 `${qm.get('ema200')}` / VWAP20 `${qm.get('vwap20')}`
- **动量与相对强弱**：RSI(14) `{snap['rsi_14']}` | 20日超额收益 vs SPY `{snap['rs_vs_spy_20d']}%`
- **下次财报日期**：`{fd.get('next_earnings_date') or 'N/A'}` | **期权 Put/Call 比**：`{fd.get('put_call_vol_ratio') or 'N/A'}`

## AI 综合简评
{snap['ai_brief']}

## 近期核心事件流
{hl_md}

## SEC EDGAR 官方公告
{sec_md}
"""
    path = TICKERS_VAULT_DIR / f"{item.ticker}.md"
    path.write_text(content, encoding="utf-8")


def _write_daily_briefing(snapshots: list[dict[str, Any]], macro_events: list[dict[str, Any]]) -> None:
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    rows = "\n".join(
        f"| **{s['ticker']}** | ${s['close_price']} ({s['change_1d_pct']}%) | "
        f"{s['fundamental_grade']} ({s['fundamental_score']}) | {s['event_bias']} ({s['event_score']}) | "
        f"{s['quant_action']} ({s['quant_score']}) | **{s['fusion_action']} ({s['fusion_score']})** | "
        f"{s['entry_zone']} | ${s['stop_loss']} |"
        for s in snapshots
    )
    macro_md = "\n".join(
        f"- `[{e['priority']}]` [{e['title']}]({e['url']}) — *{e['source']}*"
        for e in macro_events[:10]
    ) or "- 暂无宏观要闻"

    md = f"""# 美股每日情报与买卖点雷达 ({today_str})

## 自选股三合一信号总览
| 代码 | 现价 (1D) | 基本面 | 短期事件 | 量化信号 | 综合建议 | 参考买点区间 | ATR止损 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{rows}

## 宏观与大盘要闻
{macro_md}
"""
    (BRIEFINGS_VAULT_DIR / f"{today_str}_briefing.md").write_text(md, encoding="utf-8")


def run_fusion_engine(cfg: AppConfig, db: IntelDatabase, analyzer: GeminiAnalyzer) -> list[dict[str, Any]]:
    """Fuse fundamental, event, and quant signals for all watchlist tickers and write Markdown vault."""
    benchmark_df = db.get_ohlcv(cfg.benchmark, limit_days=400)
    snapshots: list[dict[str, Any]] = []
    now_iso = datetime.now(timezone.utc).isoformat()

    for item in cfg.watchlist:
        ticker = item.ticker
        ohlcv = db.get_ohlcv(ticker, limit_days=400)
        fund_data = db.get_fundamental(ticker)
        sec_filings = db.get_sec_filings(ticker=ticker, limit=10)

        quant_eval = evaluate_quant_signal(ohlcv, benchmark_df=benchmark_df, params=cfg.quant_params)
        fund_eval = evaluate_fundamentals(fund_data)
        event_eval = evaluate_ticker_events(ticker, db, days=10)

        f_score = float(fund_eval["fundamental_score"])
        e_score = float(event_eval["event_score"])
        q_score = float(quant_eval["quant_score"])

        # Weighted fusion score
        fusion_score = round(0.35 * f_score + 0.25 * e_score + 0.40 * q_score, 1)

        # Risk override guardrails
        if e_score <= 32 and q_score < 45:
            fusion_action = "高危预警 / 严格风控"
        elif fusion_score >= 73 and q_score >= 65 and f_score >= 62:
            fusion_action = "强共振做多机会"
        elif fusion_score >= 64 and q_score >= 58:
            fusion_action = "偏多关注 / 择机低吸"
        elif quant_eval["quant_action"] == "超买减仓":
            fusion_action = "趋势强势 / 警惕超买止盈"
        elif fusion_score <= 42:
            fusion_action = "弱势回避 / 观望"
        else:
            fusion_action = "中性持有 / 等待催化"

        ai_brief = analyzer.generate_ticker_brief(
            item=item,
            fund_data=fund_data,
            fund_eval=fund_eval,
            quant_eval=quant_eval,
            event_eval=event_eval,
            sec_filings=sec_filings,
            use_pro=False,
        )

        snap = {
            "ticker": ticker,
            "updated_at": now_iso,
            "close_price": quant_eval.get("close_price"),
            "change_1d_pct": quant_eval.get("change_1d_pct"),
            "change_5d_pct": quant_eval.get("change_5d_pct"),
            "fundamental_score": f_score,
            "fundamental_grade": fund_eval["fundamental_grade"],
            "event_score": e_score,
            "event_bias": event_eval["event_bias"],
            "quant_score": q_score,
            "quant_action": quant_eval["quant_action"],
            "fusion_score": fusion_score,
            "fusion_action": fusion_action,
            "entry_zone": quant_eval["entry_zone"],
            "stop_loss": quant_eval["stop_loss"],
            "take_profit": quant_eval["take_profit"],
            "rsi_14": quant_eval["rsi_14"],
            "rs_vs_spy_20d": quant_eval["rs_vs_spy_20d"],
            "trend_state": quant_eval["trend_state"],
            "ai_brief": ai_brief,
            "details": {
                "fundamental": fund_eval,
                "event": event_eval,
                "quant": quant_eval,
            },
        }
        db.upsert_signal_snapshot(snap)
        _write_ticker_markdown(item, snap, fund_data, sec_filings)
        snapshots.append(snap)

    snapshots.sort(key=lambda x: x["fusion_score"], reverse=True)
    macro_events = db.get_events(ticker="MACRO", limit=15)
    _write_daily_briefing(snapshots, macro_events)
    return snapshots
