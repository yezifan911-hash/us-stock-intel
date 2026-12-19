"""Market data collector: adjusted OHLCV, fundamentals snapshot, and options sentiment via yfinance."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

from src.config import AppConfig
from src.db import IntelDatabase

logger = logging.getLogger(__name__)


def _safe_float(val: Any) -> float | None:
    try:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return None
        return float(val)
    except (TypeError, ValueError):
        return None


def _extract_next_earnings_date(ticker_obj: yf.Ticker, info: dict[str, Any]) -> str | None:
    try:
        cal = ticker_obj.calendar
        if isinstance(cal, dict) and "Earnings Date" in cal:
            ed = cal["Earnings Date"]
            if isinstance(ed, (list, tuple)):
                if ed:
                    return str(ed[0])[:10]
            elif ed is not None and str(ed).strip() not in ("", "[]", "None"):
                return str(ed)[:10]
    except Exception:
        pass

    ts = info.get("earningsTimestamp") or info.get("earningsTimestampStart")
    if ts:
        try:
            return datetime.fromtimestamp(float(ts), tz=timezone.utc).strftime("%Y-%m-%d")
        except Exception:
            pass
    return None


def _fetch_options_sentiment(ticker_obj: yf.Ticker, current_price: float | None) -> tuple[float | None, float | None, float | None]:
    """Compute near-term Put/Call Volume Ratio, OI Ratio, and ATM Implied Volatility."""
    try:
        expirations = ticker_obj.options
        if not expirations:
            return None, None, None
        # Pick the first expiration at least 2 days out when available
        exp = expirations[0]
        if len(expirations) > 1:
            today = datetime.now(timezone.utc).date()
            for candidate in expirations[:4]:
                d = datetime.strptime(candidate, "%Y-%m-%d").date()
                if (d - today).days >= 3:
                    exp = candidate
                    break

        chain = ticker_obj.option_chain(exp)
        calls, puts = chain.calls, chain.puts
        call_vol = float(calls["volume"].fillna(0).sum())
        put_vol = float(puts["volume"].fillna(0).sum())
        call_oi = float(calls["openInterest"].fillna(0).sum())
        put_oi = float(puts["openInterest"].fillna(0).sum())

        pcr_vol = round(put_vol / call_vol, 3) if call_vol > 0 else None
        pcr_oi = round(put_oi / call_oi, 3) if call_oi > 0 else None

        atm_iv = None
        if current_price and not calls.empty and "impliedVolatility" in calls.columns:
            idx = (calls["strike"] - current_price).abs().idxmin()
            iv_val = _safe_float(calls.loc[idx, "impliedVolatility"])
            if iv_val is not None and 0 < iv_val < 5:
                atm_iv = round(iv_val, 4)

        return pcr_vol, pcr_oi, atm_iv
    except Exception as exc:
        logger.debug("Options sentiment unavailable: %s", exc)
        return None, None, None


def collect_market_data(cfg: AppConfig, db: IntelDatabase) -> dict[str, Any]:
    """Fetch OHLCV for watchlist + benchmark + sector ETFs, plus fundamentals/options for watchlist."""
    lookback = int(cfg.quant_params.get("lookback_days", 365))
    period = "2y" if lookback >= 300 else "1y"

    all_price_tickers = list(dict.fromkeys(cfg.tickers + [cfg.benchmark] + cfg.sector_etfs))
    stats = {"ohlcv_rows": 0, "fundamentals_updated": 0, "errors": []}

    for symbol in all_price_tickers:
        try:
            tk = yf.Ticker(symbol)
            hist = tk.history(period=period, interval="1d", auto_adjust=True)
            if hist is not None and not hist.empty:
                df = hist.reset_index()
                date_col = "Date" if "Date" in df.columns else df.columns[0]
                df = df.rename(
                    columns={
                        date_col: "date",
                        "Open": "open",
                        "High": "high",
                        "Low": "low",
                        "Close": "close",
                        "Volume": "volume",
                    }
                )
                df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
                rows = db.upsert_ohlcv(symbol, df)
                stats["ohlcv_rows"] += rows
        except Exception as exc:
            msg = f"OHLCV failed for {symbol}: {exc}"
            logger.warning(msg)
            stats["errors"].append(msg)

    for item in cfg.watchlist:
        symbol = item.ticker
        try:
            tk = yf.Ticker(symbol)
            info = tk.info or {}
            current_price = _safe_float(
                info.get("currentPrice")
                or info.get("regularMarketPrice")
                or info.get("previousClose")
            )
            pcr_vol, pcr_oi, atm_iv = _fetch_options_sentiment(tk, current_price)
            next_earnings = _extract_next_earnings_date(tk, info)

            slim_raw = {
                "shortName": info.get("shortName"),
                "longBusinessSummary": (info.get("longBusinessSummary") or "")[:600],
                "fiftyTwoWeekHigh": _safe_float(info.get("fiftyTwoWeekHigh")),
                "fiftyTwoWeekLow": _safe_float(info.get("fiftyTwoWeekLow")),
                "beta": _safe_float(info.get("beta")),
                "shortPercentOfFloat": _safe_float(info.get("shortPercentOfFloat")),
                "heldPercentInstitutions": _safe_float(info.get("heldPercentInstitutions")),
                "numberOfAnalystOpinions": info.get("numberOfAnalystOpinions"),
                "targetHighPrice": _safe_float(info.get("targetHighPrice")),
                "targetLowPrice": _safe_float(info.get("targetLowPrice")),
            }

            record = {
                "ticker": symbol,
                "updated_at": datetime.now(timezone.utc),
                "company_name": info.get("longName") or info.get("shortName") or item.name,
                "sector": info.get("sector") or item.sector,
                "industry": info.get("industry") or "",
                "market_cap": _safe_float(info.get("marketCap")),
                "current_price": current_price,
                "pe_trailing": _safe_float(info.get("trailingPE")),
                "pe_forward": _safe_float(info.get("forwardPE")),
                "peg_ratio": _safe_float(info.get("trailingPegRatio") or info.get("pegRatio")),
                "price_to_sales": _safe_float(info.get("priceToSalesTrailing12Months")),
                "ev_to_ebitda": _safe_float(info.get("enterpriseToEbitda")),
                "revenue_growth": _safe_float(info.get("revenueGrowth")),
                "earnings_growth": _safe_float(info.get("earningsGrowth")),
                "gross_margin": _safe_float(info.get("grossMargins")),
                "operating_margin": _safe_float(info.get("operatingMargins")),
                "profit_margin": _safe_float(info.get("profitMargins")),
                "roe": _safe_float(info.get("returnOnEquity")),
                "debt_to_equity": _safe_float(info.get("debtToEquity")),
                "free_cashflow": _safe_float(info.get("freeCashflow")),
                "target_mean_price": _safe_float(info.get("targetMeanPrice")),
                "recommendation_key": str(info.get("recommendationKey") or ""),
                "next_earnings_date": next_earnings,
                "put_call_vol_ratio": pcr_vol,
                "put_call_oi_ratio": pcr_oi,
                "atm_iv": atm_iv,
                "raw_json": json.dumps(slim_raw, ensure_ascii=False),
            }
            db.upsert_fundamental(record)
            stats["fundamentals_updated"] += 1
        except Exception as exc:
            msg = f"Fundamental failed for {symbol}: {exc}"
            logger.warning(msg)
            stats["errors"].append(msg)

    return stats
