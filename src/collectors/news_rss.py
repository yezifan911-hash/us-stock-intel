"""Multi-source news & event collector (yfinance news, Google News RSS, macro RSS, optional Finnhub/RSSHub)."""

from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import quote_plus

import feedparser
import httpx
import yfinance as yf

from src.config import AppConfig
from src.db import IntelDatabase

logger = logging.getLogger(__name__)


def _parse_pub_date(raw_date: Any) -> str:
    if not raw_date:
        return datetime.now(timezone.utc).isoformat()
    if isinstance(raw_date, (int, float)):
        return datetime.fromtimestamp(float(raw_date), tz=timezone.utc).isoformat()
    text = str(raw_date).strip()
    try:
        dt = parsedate_to_datetime(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    except Exception:
        pass
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    except Exception:
        return datetime.now(timezone.utc).isoformat()


def _clean_html(text: str) -> str:
    cleaned = re.sub(r"<[^>]+>", " ", text or "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:500]


def _match_tickers_from_text(text: str, cfg: AppConfig) -> list[str]:
    low = text.lower()
    matched: list[str] = []
    for item in cfg.watchlist:
        candidates = [item.ticker, item.name] + item.aliases
        for alias in candidates:
            a = alias.strip().lower()
            if not a:
                continue
            if len(a) <= 4:
                if re.search(rf"\b{re.escape(a)}\b", low):
                    matched.append(item.ticker)
                    break
            else:
                if a in low:
                    matched.append(item.ticker)
                    break
    return matched


def _collect_yfinance_news(cfg: AppConfig) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for item in cfg.watchlist:
        try:
            tk = yf.Ticker(item.ticker)
            raw_news = tk.news or []
            for n in raw_news[:12]:
                # Handle both yfinance 1.x nested `content` schema and legacy flat schema
                if isinstance(n, dict) and "content" in n and isinstance(n["content"], dict):
                    c = n["content"]
                    title = c.get("title") or ""
                    summary = c.get("summary") or c.get("description") or ""
                    canonical = c.get("canonicalUrl") or c.get("clickThroughUrl") or {}
                    url = canonical.get("url", "") if isinstance(canonical, dict) else ""
                    provider = c.get("provider") or {}
                    source = provider.get("displayName", "Yahoo Finance") if isinstance(provider, dict) else "Yahoo Finance"
                    pub_at = _parse_pub_date(c.get("pubDate") or c.get("displayTime"))
                else:
                    title = n.get("title") or ""
                    summary = n.get("summary") or ""
                    url = n.get("link") or ""
                    source = n.get("publisher") or "Yahoo Finance"
                    pub_at = _parse_pub_date(n.get("providerPublishTime"))

                if not title:
                    continue
                events.append(
                    {
                        "ticker": item.ticker,
                        "source": f"YF/{source}",
                        "title": title,
                        "summary": _clean_html(summary),
                        "url": url,
                        "published_at": pub_at,
                        "event_type": "news",
                    }
                )
        except Exception as exc:
            logger.debug("yfinance news error for %s: %s", item.ticker, exc)
    return events


def _collect_google_news_rss(cfg: AppConfig, client: httpx.Client) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for item in cfg.watchlist:
        query = quote_plus(f'"{item.ticker}" stock OR "{item.name}" earnings OR "{item.name}"')
        url = f"https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
        try:
            resp = client.get(url)
            resp.raise_for_status()
            feed = feedparser.parse(resp.text)
            for entry in feed.entries[:10]:
                title = entry.get("title", "").strip()
                link = entry.get("link", "").strip()
                summary = _clean_html(entry.get("summary", ""))
                source_obj = entry.get("source", {})
                source_name = source_obj.get("title", "Google News") if isinstance(source_obj, dict) else "Google News"
                pub_at = _parse_pub_date(entry.get("published") or entry.get("updated"))
                if not title:
                    continue
                events.append(
                    {
                        "ticker": item.ticker,
                        "source": f"GNews/{source_name}",
                        "title": title,
                        "summary": summary,
                        "url": link,
                        "published_at": pub_at,
                        "event_type": "news",
                    }
                )
        except Exception as exc:
            logger.debug("Google News RSS error for %s: %s", item.ticker, exc)
    return events


def _collect_global_rss(cfg: AppConfig, client: httpx.Client) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for feed_cfg in cfg.global_rss_feeds:
        feed_name = feed_cfg.get("name", "RSS")
        feed_url = feed_cfg.get("url", "")
        if not feed_url:
            continue
        try:
            resp = client.get(feed_url)
            resp.raise_for_status()
            feed = feedparser.parse(resp.text)
            for entry in feed.entries[:20]:
                title = entry.get("title", "").strip()
                summary = _clean_html(entry.get("summary", ""))
                link = entry.get("link", "").strip()
                pub_at = _parse_pub_date(entry.get("published") or entry.get("updated"))
                if not title:
                    continue
                matched = _match_tickers_from_text(f"{title} {summary}", cfg)
                if matched:
                    for t in matched:
                        events.append(
                            {
                                "ticker": t,
                                "source": feed_name,
                                "title": title,
                                "summary": summary,
                                "url": link,
                                "published_at": pub_at,
                                "event_type": "news",
                            }
                        )
                else:
                    # Keep macro/fed/tariff/rate-sensitive stories under MACRO
                    macro_kw = ("fed", "powell", "cpi", "inflation", "tariff", "treasury", "recession", "jobs", "gdp", "nasdaq", "s&p 500")
                    if any(k in f"{title} {summary}".lower() for k in macro_kw):
                        events.append(
                            {
                                "ticker": "MACRO",
                                "source": feed_name,
                                "title": title,
                                "summary": summary,
                                "url": link,
                                "published_at": pub_at,
                                "event_type": "macro",
                            }
                        )
        except Exception as exc:
            logger.debug("Global RSS error for %s: %s", feed_name, exc)
    return events


def _collect_finnhub_news(cfg: AppConfig, client: httpx.Client) -> list[dict[str, Any]]:
    if not cfg.finnhub_api_key:
        return []
    events: list[dict[str, Any]] = []
    today = datetime.now(timezone.utc).date()
    date_from = (today - timedelta(days=5)).isoformat()
    date_to = today.isoformat()
    for ticker in cfg.tickers:
        try:
            url = (
                f"https://finnhub.io/api/v1/company-news?symbol={ticker}"
                f"&from={date_from}&to={date_to}&token={cfg.finnhub_api_key}"
            )
            resp = client.get(url)
            resp.raise_for_status()
            for item in (resp.json() or [])[:15]:
                title = (item.get("headline") or "").strip()
                if not title:
                    continue
                events.append(
                    {
                        "ticker": ticker,
                        "source": f"Finnhub/{item.get('source', 'News')}",
                        "title": title,
                        "summary": _clean_html(item.get("summary", "")),
                        "url": item.get("url", ""),
                        "published_at": _parse_pub_date(item.get("datetime")),
                        "event_type": "news",
                    }
                )
        except Exception as exc:
            logger.debug("Finnhub news error for %s: %s", ticker, exc)
    return events


def collect_news_and_events(cfg: AppConfig, db: IntelDatabase) -> dict[str, Any]:
    """Run all configured news & RSS collectors and store deduplicated events."""
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/128.0 Safari/537.36"
    }
    all_events: list[dict[str, Any]] = []
    all_events.extend(_collect_yfinance_news(cfg))

    with httpx.Client(headers=headers, timeout=15.0, follow_redirects=True) as client:
        all_events.extend(_collect_google_news_rss(cfg, client))
        all_events.extend(_collect_global_rss(cfg, client))
        all_events.extend(_collect_finnhub_news(cfg, client))

    inserted = db.upsert_events(all_events)
    return {"fetched_total": len(all_events), "inserted_new": inserted}
