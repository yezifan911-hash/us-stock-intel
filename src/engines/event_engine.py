"""Short-term event-driven engine: rule-based priority/sentiment scoring + optional Gemini batch triage."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from src.ai.gemini_analyzer import GeminiAnalyzer
from src.config import AppConfig
from src.db import IntelDatabase

P0_KEYWORDS = (
    "earnings", "guidance", "sec 8-k", "10-k", "10-q", "sec investigation",
    "doj", "antitrust", "recall", "fda", "acquisition", "merger", "buyout",
    "bankruptcy", "ceo resign", "cfo resign", "layoff", "tariff", "export ban",
    "stock split", "buyback", "warning", "downgrade", "upgrade", "lawsuit",
    "sc 13d", "beats", "misses", "surge", "plunge", "crash",
)

BULLISH_WORDS = (
    "beat", "beats", "raised guidance", "raises guidance", "upgrade", "upgraded",
    "buyback", "repurchase", "record revenue", "breakthrough", "partnership",
    "contract win", "approved", "fda approval", "outperform", "strong demand",
    "surge", "soar", "rally", "bullish", "accelerate", "accelerating", "raises target",
    "price target raised", "insider buy", "overweight", "tops estimates",
)

BEARISH_WORDS = (
    "miss", "misses", "cut guidance", "cuts guidance", "lowers guidance", "downgrade",
    "downgraded", "investigation", "probe", "lawsuit", "antitrust", "ban", "tariff",
    "recall", "delay", "delayed", "shortfall", "layoffs", "resigns", "plunge",
    "slump", "tumble", "bearish", "warning", "underperform", "cuts target",
    "price target cut", "dilution", "offering", "subpoena", "sec charge",
)


def classify_event_rules(title: str, summary: str, event_type: str = "news") -> tuple[str, str, float, str]:
    """Return (priority, sentiment, sentiment_score, tag_note) via deterministic financial rules."""
    text = f"{title} {summary}".lower()

    bull_hits = [w for w in BULLISH_WORDS if w in text]
    bear_hits = [w for w in BEARISH_WORDS if w in text]
    p0_hits = [w for w in P0_KEYWORDS if w in text]

    raw_score = (len(bull_hits) * 0.32) - (len(bear_hits) * 0.36)
    score = round(max(-1.0, min(1.0, raw_score)), 2)

    if score >= 0.2:
        sentiment = "bullish"
    elif score <= -0.2:
        sentiment = "bearish"
    else:
        sentiment = "neutral"

    if event_type == "sec_filing":
        if any(f in title.upper() for f in ("[SEC 8-K]", "[SEC 10-K]", "[SEC 10-Q]", "[SEC SC 13D]")):
            priority = "P0"
        else:
            priority = "P1"
    elif p0_hits and (abs(score) >= 0.3 or len(p0_hits) >= 2):
        priority = "P0"
    elif p0_hits or abs(score) >= 0.25:
        priority = "P1"
    else:
        priority = "P2"

    note_parts = []
    if p0_hits:
        note_parts.append(f"关键催化词: {', '.join(p0_hits[:3])}")
    if bull_hits:
        note_parts.append(f"偏多信号: {', '.join(bull_hits[:3])}")
    if bear_hits:
        note_parts.append(f"风险信号: {', '.join(bear_hits[:3])}")
    note = " | ".join(note_parts) if note_parts else "常规行业/个股资讯"

    return priority, sentiment, score, note


def enrich_recent_events(cfg: AppConfig, db: IntelDatabase, analyzer: GeminiAnalyzer) -> int:
    """Enrich unanalyzed events with deterministic rules and optional Gemini Flash triage."""
    events = db.get_events(limit=150)
    updated = 0
    for_ai: list[dict[str, Any]] = []

    for ev in events:
        if ev.get("ai_analysis"):
            continue
        priority, sentiment, score, note = classify_event_rules(
            ev.get("title", ""), ev.get("summary", ""), ev.get("event_type", "news")
        )
        db.update_event_enrichment(
            event_id=ev["event_id"],
            priority=priority,
            sentiment=sentiment,
            sentiment_score=score,
            event_type=ev.get("event_type", "news"),
            ai_analysis=note,
        )
        updated += 1
        if priority in ("P0", "P1") and ev.get("ticker") != "MACRO":
            ev_copy = dict(ev)
            ev_copy["priority"] = priority
            for_ai.append(ev_copy)

    # If Gemini API Key is configured, upgrade top P0/P1 events with real LLM semantic analysis
    if analyzer.has_api_key and for_ai:
        ai_results = analyzer.triage_events_batch(for_ai[:20])
        for item in ai_results:
            eid = item.get("event_id")
            if not eid:
                continue
            db.update_event_enrichment(
                event_id=eid,
                priority=item.get("priority", "P1"),
                sentiment=item.get("sentiment", "neutral"),
                sentiment_score=float(item.get("sentiment_score", 0.0)),
                event_type=item.get("event_type", "news"),
                ai_analysis=item.get("chinese_summary", ""),
            )

    return updated


def evaluate_ticker_events(ticker: str, db: IntelDatabase, days: int = 10) -> dict[str, Any]:
    """Aggregate recent events & SEC filings for a single ticker into an event score (0-100)."""
    events = db.get_events(ticker=ticker, limit=30)
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)

    recent_events: list[dict[str, Any]] = []
    for ev in events:
        try:
            pub = datetime.fromisoformat(str(ev.get("published_at", "")).replace("Z", "+00:00"))
            if pub.tzinfo is None:
                pub = pub.replace(tzinfo=timezone.utc)
            if pub >= cutoff:
                recent_events.append(ev)
        except Exception:
            recent_events.append(ev)

    if not recent_events:
        return {
            "event_score": 50.0,
            "event_bias": "近期平淡",
            "p0_count": 0,
            "bullish_count": 0,
            "bearish_count": 0,
            "top_headlines": [],
        }

    weighted_sum = 0.0
    weight_total = 0.0
    p0_count = 0
    bull_count = 0
    bear_count = 0

    for ev in recent_events:
        pr = ev.get("priority", "P2")
        w = 3.0 if pr == "P0" else (1.8 if pr == "P1" else 1.0)
        s = float(ev.get("sentiment_score") or 0.0)
        weighted_sum += s * w
        weight_total += w
        if pr == "P0":
            p0_count += 1
        if ev.get("sentiment") == "bullish":
            bull_count += 1
        elif ev.get("sentiment") == "bearish":
            bear_count += 1

    avg_sent = weighted_sum / weight_total if weight_total else 0.0
    event_score = round(max(0.0, min(100.0, 50.0 + avg_sent * 45.0)), 1)

    if event_score >= 66:
        bias = "强利好催化"
    elif event_score >= 56:
        bias = "事件偏多"
    elif event_score <= 34:
        bias = "重大利空预警"
    elif event_score <= 44:
        bias = "事件偏空"
    else:
        bias = "多空交织/中性"

    top_headlines = [
        {
            "priority": e.get("priority", "P2"),
            "sentiment": e.get("sentiment", "neutral"),
            "title": e.get("title", ""),
            "source": e.get("source", ""),
            "published_at": e.get("published_at", ""),
            "url": e.get("url", ""),
            "ai_analysis": e.get("ai_analysis", ""),
        }
        for e in recent_events[:6]
    ]

    return {
        "event_score": event_score,
        "event_bias": bias,
        "p0_count": p0_count,
        "bullish_count": bull_count,
        "bearish_count": bear_count,
        "top_headlines": top_headlines,
    }
