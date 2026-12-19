"""Gemini Dual-Mode Analyzer:
1) Official Google Gemini API via `google-genai` when GEMINI_API_KEY is configured.
2) Zero-error local synthesis + 1-click Deep Research Prompt exporter for Gemini Web subscribers.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from src.config import AppConfig, WatchlistItem

logger = logging.getLogger(__name__)


class GeminiAnalyzer:
    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self.api_key = cfg.gemini_api_key
        self.fast_model = cfg.gemini_fast_model
        self.pro_model = cfg.gemini_pro_model
        self._client = None

        if self.api_key:
            try:
                from google import genai
                from google.genai import types

                self._client = genai.Client(
                    api_key=self.api_key,
                    http_options=types.HttpOptions(timeout=45_000),
                )
            except Exception as exc:
                logger.warning("Failed to initialize google-genai client: %s", exc)
                self._client = None

    @property
    def has_api_key(self) -> bool:
        return self._client is not None

    def triage_events_batch(self, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Use Gemini Flash to classify priority, sentiment, and write concise Chinese takeaways."""
        if not self._client or not events:
            return []

        payload = [
            {
                "event_id": e["event_id"],
                "ticker": e["ticker"],
                "source": e["source"],
                "title": e["title"],
                "summary": e.get("summary", "")[:260],
            }
            for e in events
        ]
        prompt = (
            "你是美股买方事件驱动研究员。请分析以下美股新闻/SEC公告列表，返回严格 JSON 数组，"
            "每个对象包含字段: event_id, priority (P0/P1/P2), sentiment (bullish/bearish/neutral), "
            "sentiment_score (-1.0到1.0浮点数), event_type (earnings/guidance/sec_filing/rating/product/macro/risk/news), "
            "chinese_summary (不超过45字中文核心影响点评)。只输出JSON，不要Markdown代码块。\n\n"
            f"输入数据:\n{json.dumps(payload, ensure_ascii=False)}"
        )
        try:
            resp = self._client.models.generate_content(
                model=self.fast_model,
                contents=prompt,
            )
            raw = (resp.text or "").strip()
            if raw.startswith("```"):
                raw = raw.strip("`").removeprefix("json").strip()
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return parsed
        except Exception as exc:
            logger.warning("Gemini Flash event triage failed: %s", exc)
        return []

    def generate_ticker_brief(
        self,
        item: WatchlistItem,
        fund_data: dict[str, Any] | None,
        fund_eval: dict[str, Any],
        quant_eval: dict[str, Any],
        event_eval: dict[str, Any],
        sec_filings: list[dict[str, Any]],
        use_pro: bool = False,
    ) -> str:
        """Generate a unified 3-in-1 Chinese research brief (Gemini API or deterministic fallback)."""
        if self._client:
            prompt = self.build_web_gemini_prompt(
                item=item,
                fund_data=fund_data,
                fund_eval=fund_eval,
                quant_eval=quant_eval,
                event_eval=event_eval,
                sec_filings=sec_filings,
                concise=not use_pro,
            )
            try:
                model_name = self.pro_model if use_pro else self.fast_model
                resp = self._client.models.generate_content(model=model_name, contents=prompt)
                if resp.text and resp.text.strip():
                    return resp.text.strip()
            except Exception as exc:
                logger.warning("Gemini API brief generation failed for %s: %s", item.ticker, exc)

        # Local structured fallback (zero cost, always works)
        hl = "；".join(fund_eval.get("highlights", [])[:3]) or "指标平稳"
        rk = "；".join(fund_eval.get("risks", [])[:2]) or "暂无显著财务红旗"
        qs = "；".join(quant_eval.get("signals", [])[:3]) or "等待方向明确"
        top_ev = event_eval.get("top_headlines", [])
        ev_line = top_ev[0]["title"] if top_ev else "近期无重大突发催化"

        return (
            f"**【本地三引擎综合诊断 - {item.ticker}】**\n"
            f"- **长期基本面 ({fund_eval['fundamental_grade']} / {fund_eval['fundamental_score']}分)**：{hl}。关注风险：{rk}。\n"
            f"- **短期事件催化 ({event_eval['event_bias']} / {event_eval['event_score']}分)**：近10天监控到 P0 级事件 {event_eval['p0_count']} 条；最新焦点：`{ev_line}`。\n"
            f"- **量化买卖点 ({quant_eval['quant_action']} / {quant_eval['quant_score']}分)**：{qs}。参考入场区 `{quant_eval['entry_zone']}`，动态止损 `${quant_eval['stop_loss']}`，目标止盈 `${quant_eval['take_profit']}`。"
        )

    @staticmethod
    def build_web_gemini_prompt(
        item: WatchlistItem,
        fund_data: dict[str, Any] | None,
        fund_eval: dict[str, Any],
        quant_eval: dict[str, Any],
        event_eval: dict[str, Any],
        sec_filings: list[dict[str, Any]],
        concise: bool = False,
    ) -> str:
        """Build a high-signal prompt that can be pasted directly into Gemini Web (Google AI Pro/Ultra)."""
        fd = fund_data or {}
        qm = quant_eval.get("metrics", {})

        headlines_md = "\n".join(
            f"- [{h['priority']}|{h['sentiment']}] ({str(h['published_at'])[:10]}) {h['title']} (来源: {h['source']})"
            for h in event_eval.get("top_headlines", [])[:8]
        ) or "- 暂无最新事件"

        sec_md = "\n".join(
            f"- [{f['form_type']}] {f['filing_date']} | {f['description']} | {f['url']}"
            for f in sec_filings[:6]
        ) or "- 暂无近期核心 SEC 申报"

        style_instruction = (
            "请用精炼中文输出 220 字以内的三段式决策摘要（基本面结论 / 短期催化与风险 / 量化买卖点执行计划）。"
            if concise
            else (
                "请你扮演华尔街资深买方基金经理，结合以上【一手本地采集数据】与你自身的联网/深度研究能力，输出一份结构化中文投研与交易计划：\n"
                "1. **长期基本面体检**：核心护城河与增长逻辑是否强化或证伪？当前估值与预期差在哪里？\n"
                "2. **短期事件驱动推演**：梳理近期新闻、SEC 公告与即将到来的财报/行业节点，列出未来 1–4 周最可能引爆行情的正反催化剂。\n"
                "3. **量化买卖点与风控执行**：结合上方 EMA/VWAP/RSI/期权 PCR 与 ATR 止损位，给出明确的分批建仓区间、止损纪律、止盈目标及仓位建议。\n"
                "4. **证伪条件（Kill Switch）**：什么情况发生时必须果断离场？\n"
                "要求：严禁编造未给出的财务数字，如引用新事实请注明来源。"
            )
        )

        def _fmt_pct(v: Any) -> str:
            return f"{v * 100:.1f}%" if isinstance(v, (int, float)) else "N/A"

        def _fmt_num(v: Any, suffix: str = "") -> str:
            return f"{v:.2f}{suffix}" if isinstance(v, (int, float)) else "N/A"

        return f"""# 美股三合一投研数据包：{item.ticker} ({item.name})

## 1. 投资主线与行业背景
- 行业板块：{item.sector} | 主要竞品：{', '.join(item.competitors) or 'N/A'}
- 核心跟踪逻辑：{item.thesis or '未填写'}

## 2. 长期基本面快照（本地评分：{fund_eval.get('fundamental_score')} / 评级 {fund_eval.get('fundamental_grade')}）
- 最新股价：${quant_eval.get('close_price')} | 1日涨跌：{_fmt_num(quant_eval.get('change_1d_pct'), '%')} | 5日涨跌：{_fmt_num(quant_eval.get('change_5d_pct'), '%')}
- Forward PE：{_fmt_num(fd.get('pe_forward'), 'x')} | Trailing PE：{_fmt_num(fd.get('pe_trailing'), 'x')} | PEG：{_fmt_num(fd.get('peg_ratio'))} | P/S：{_fmt_num(fd.get('price_to_sales'), 'x')}
- 营收增速：{_fmt_pct(fd.get('revenue_growth'))} | 盈利增速：{_fmt_pct(fd.get('earnings_growth'))} | 毛利率：{_fmt_pct(fd.get('gross_margin'))} | 经营利润率：{_fmt_pct(fd.get('operating_margin'))} | ROE：{_fmt_pct(fd.get('roe'))}
- 华尔街一致目标价：${fd.get('target_mean_price') or 'N/A'} (评级: {fd.get('recommendation_key') or 'N/A'}) | 下次财报日期：{fd.get('next_earnings_date') or 'N/A'}
- 期权情绪：Put/Call 成交量比 {_fmt_num(fd.get('put_call_vol_ratio'))} | Put/Call 持仓比 {_fmt_num(fd.get('put_call_oi_ratio'))} | 近月 ATM IV：{_fmt_pct(fd.get('atm_iv'))}

## 3. 量化择时与买卖点指标（本地评分：{quant_eval.get('quant_score')} / 信号：{quant_eval.get('quant_action')}）
- 趋势状态：{quant_eval.get('trend_state')} | 相对大盘 SPY 20日超额收益：{_fmt_num(quant_eval.get('rs_vs_spy_20d'), '%')}
- EMA20: ${qm.get('ema20')} | EMA50: ${qm.get('ema50')} | EMA200: ${qm.get('ema200')} | 20日 VWAP: ${qm.get('vwap20')}
- RSI(14): {quant_eval.get('rsi_14')} | ATR(14): ${qm.get('atr14')} | 量比: {qm.get('vol_ratio')}x
- 参考买点区间：{quant_eval.get('entry_zone')}
- 建议动态止损：${quant_eval.get('stop_loss')} (风险 -{qm.get('risk_pct')}%) | 目标止盈：${quant_eval.get('take_profit')} (潜在收益 +{qm.get('reward_pct')}% | 盈亏比 {qm.get('rr_ratio')}:1)
- 量化触发特征：{'；'.join(quant_eval.get('signals', []))}

## 4. 短期事件流（近10日情绪：{event_eval.get('event_bias')} / 评分 {event_eval.get('event_score')}）
{headlines_md}

## 5. SEC EDGAR 最新官方申报
{sec_md}

---
## 任务指令
{style_instruction}
"""
