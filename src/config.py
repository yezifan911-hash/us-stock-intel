"""Configuration loader for US Stock Intelligence Network."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data"
CLOUD_CACHE_DIR = PROJECT_ROOT / "cloud_cache"
VAULT_DIR = PROJECT_ROOT / "vault"
TICKERS_VAULT_DIR = VAULT_DIR / "tickers"
BRIEFINGS_VAULT_DIR = VAULT_DIR / "briefings"

WATCHLIST_PATH = CONFIG_DIR / "watchlist.yaml"
ENV_PATH = PROJECT_ROOT / ".env"


@dataclass
class WatchlistItem:
    ticker: str
    name: str
    sector: str = "Unknown"
    aliases: list[str] = field(default_factory=list)
    competitors: list[str] = field(default_factory=list)
    thesis: str = ""


@dataclass
class AppConfig:
    gemini_api_key: str
    gemini_fast_model: str
    gemini_pro_model: str
    app_password: str
    sec_user_agent: str
    finnhub_api_key: str
    fred_api_key: str
    rsshub_base_url: str
    enable_rsshub: bool
    benchmark: str
    sector_etfs: list[str]
    watchlist: list[WatchlistItem]
    quant_params: dict[str, Any]
    global_rss_feeds: list[dict[str, str]]

    @property
    def tickers(self) -> list[str]:
        return [item.ticker.upper() for item in self.watchlist]

    def get_item(self, ticker: str) -> WatchlistItem | None:
        t = ticker.upper()
        for item in self.watchlist:
            if item.ticker.upper() == t:
                return item
        return None


def ensure_directories() -> None:
    for d in (DATA_DIR, VAULT_DIR, TICKERS_VAULT_DIR, BRIEFINGS_VAULT_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _get_setting(key: str, default: str = "") -> str:
    """Read setting from OS env / .env first, then fall back to Streamlit Cloud st.secrets."""
    val = os.getenv(key)
    if val is not None and str(val).strip() != "":
        return str(val).strip()
    try:
        import streamlit as st

        if key in st.secrets:
            sec_val = st.secrets[key]
            if sec_val is not None and str(sec_val).strip() != "":
                return str(sec_val).strip()
    except Exception:
        pass
    return default


def load_config() -> AppConfig:
    ensure_directories()
    if ENV_PATH.exists():
        load_dotenv(ENV_PATH, override=True)

    with open(WATCHLIST_PATH, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    watchlist = [
        WatchlistItem(
            ticker=str(item["ticker"]).upper().strip(),
            name=str(item.get("name", item["ticker"])),
            sector=str(item.get("sector", "Unknown")),
            aliases=list(item.get("aliases", [])),
            competitors=list(item.get("competitors", [])),
            thesis=str(item.get("thesis", "")),
        )
        for item in raw.get("watchlist", [])
    ]

    return AppConfig(
        gemini_api_key=_get_setting("GEMINI_API_KEY", ""),
        gemini_fast_model=_get_setting("GEMINI_FAST_MODEL", "gemini-3.5-flash-lite"),
        gemini_pro_model=_get_setting("GEMINI_PRO_MODEL", "gemini-3.5-flash"),
        app_password=_get_setting("APP_PASSWORD", ""),
        sec_user_agent=_get_setting("SEC_USER_AGENT", "USStockIntel/1.0 (research@localhost.local)"),
        finnhub_api_key=_get_setting("FINNHUB_API_KEY", ""),
        fred_api_key=_get_setting("FRED_API_KEY", ""),
        rsshub_base_url=_get_setting("RSSHUB_BASE_URL", "http://localhost:1200").rstrip("/"),
        enable_rsshub=_get_setting("ENABLE_RSSHUB", "false").lower() == "true",
        benchmark=str(raw.get("benchmark", "SPY")).upper(),
        sector_etfs=[str(x).upper() for x in raw.get("sector_etfs", ["QQQ"])],
        watchlist=watchlist,
        quant_params=raw.get("quant_params", {}),
        global_rss_feeds=raw.get("global_rss_feeds", []),
    )


def save_watchlist_ticker(
    ticker: str,
    name: str,
    sector: str,
    aliases: list[str],
    thesis: str = "",
) -> None:
    """Append or update a ticker in config/watchlist.yaml."""
    with open(WATCHLIST_PATH, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    wl = raw.get("watchlist", [])
    ticker_upper = ticker.upper().strip()
    entry = {
        "ticker": ticker_upper,
        "name": name.strip() or ticker_upper,
        "sector": sector.strip() or "Custom",
        "aliases": [a.strip() for a in aliases if a.strip()] or [ticker_upper, name.strip() or ticker_upper],
        "competitors": [],
        "thesis": thesis.strip(),
    }

    updated = False
    for idx, item in enumerate(wl):
        if str(item.get("ticker", "")).upper() == ticker_upper:
            wl[idx].update(entry)
            updated = True
            break
    if not updated:
        wl.append(entry)

    raw["watchlist"] = wl
    with open(WATCHLIST_PATH, "w", encoding="utf-8") as f:
        yaml.safe_dump(raw, f, allow_unicode=True, sort_keys=False)


def resolve_us_ticker(query: str) -> tuple[str, str] | None:
    """Resolve a user-typed US ticker or company name (e.g. 'ORACLE' -> ('ORCL', 'Oracle Corporation'))."""
    q = query.strip()
    if not q:
        return None
    q_upper = q.upper()

    # 1. Check SEC CIK cache for exact ticker match first, and try to enrich full company name via yfinance
    cik_cache = DATA_DIR / "sec_cik_cache.json"
    if cik_cache.exists():
        try:
            import json
            cik_map = json.loads(cik_cache.read_text(encoding="utf-8"))
            if q_upper in cik_map:
                full_name = q_upper
                try:
                    import yfinance as yf
                    info = yf.Ticker(q_upper).info or {}
                    full_name = str(info.get("longName") or info.get("shortName") or q_upper)
                except Exception:
                    pass
                return q_upper, full_name
        except Exception:
            pass

    # 2. Fallback to yfinance Search API (handles company names like 'ORACLE', 'Google', 'Broadcom')
    try:
        import yfinance as yf

        search = yf.Search(q, max_results=6)
        quotes = getattr(search, "quotes", None) or []
        us_exchanges = {"NMS", "NYQ", "NGM", "NCM", "ASE", "PCX", "BTS", "NAS", "NYSE", "NASDAQ"}
        # Prefer exact symbol match or US equity match
        for item in quotes:
            sym = str(item.get("symbol", "")).upper()
            qtype = str(item.get("quoteType", "")).upper()
            exch = str(item.get("exchange", "")).upper()
            name = str(item.get("longname") or item.get("shortname") or sym)
            if sym == q_upper and qtype in ("EQUITY", "ETF"):
                return sym, name
            if qtype in ("EQUITY", "ETF") and exch in us_exchanges and "." not in sym:
                return sym, name
        # Second pass: any plain US-style equity symbol
        for item in quotes:
            sym = str(item.get("symbol", "")).upper()
            qtype = str(item.get("quoteType", "")).upper()
            name = str(item.get("longname") or item.get("shortname") or sym)
            if qtype in ("EQUITY", "ETF") and "." not in sym and "^" not in sym:
                return sym, name
    except Exception:
        pass

    return None


def remove_watchlist_ticker(ticker: str) -> None:
    """Remove a ticker from config/watchlist.yaml."""
    with open(WATCHLIST_PATH, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    ticker_upper = ticker.upper().strip()
    raw["watchlist"] = [
        item for item in raw.get("watchlist", [])
        if str(item.get("ticker", "")).upper() != ticker_upper
    ]
    with open(WATCHLIST_PATH, "w", encoding="utf-8") as f:
        yaml.safe_dump(raw, f, allow_unicode=True, sort_keys=False)
