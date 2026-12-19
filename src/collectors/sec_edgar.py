"""SEC EDGAR official free API collector (10-K, 10-Q, 8-K, Form 4, SC 13D/G)."""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx

from src.config import AppConfig, DATA_DIR
from src.db import IntelDatabase

logger = logging.getLogger(__name__)

SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
CIK_CACHE_PATH = DATA_DIR / "sec_cik_cache.json"

IMPORTANT_FORMS = {
    "10-K": ("P0", "年度财报 (10-K)"),
    "10-Q": ("P0", "季度财报 (10-Q)"),
    "8-K": ("P0", "重大突发事件公告 (8-K)"),
    "6-K": ("P1", "外国发行人重大公告 (6-K)"),
    "20-F": ("P0", "外国发行人年报 (20-F)"),
    "4": ("P1", "内部人交易申报 (Form 4)"),
    "SC 13D": ("P0", "激进股东举牌 (SC 13D)"),
    "SC 13D/A": ("P1", "激进股东持仓变更 (SC 13D/A)"),
    "SC 13G": ("P1", "大股东持股披露 (SC 13G)"),
    "S-3": ("P1", "潜在增发注册 (S-3)"),
}


def _load_cik_map(client: httpx.Client) -> dict[str, str]:
    """Load Ticker -> 10-digit zero-padded CIK mapping with 7-day local cache."""
    if CIK_CACHE_PATH.exists():
        mtime = datetime.fromtimestamp(CIK_CACHE_PATH.stat().st_mtime, tz=timezone.utc)
        if datetime.now(timezone.utc) - mtime < timedelta(days=7):
            try:
                return json.loads(CIK_CACHE_PATH.read_text(encoding="utf-8"))
            except Exception:
                pass

    resp = client.get(SEC_TICKERS_URL)
    resp.raise_for_status()
    raw = resp.json()
    mapping: dict[str, str] = {}
    for entry in raw.values():
        t = str(entry.get("ticker", "")).upper().strip()
        cik = str(entry.get("cik_str", "")).zfill(10)
        if t and cik:
            mapping[t] = cik

    CIK_CACHE_PATH.write_text(json.dumps(mapping), encoding="utf-8")
    return mapping


def collect_sec_filings(cfg: AppConfig, db: IntelDatabase, max_per_ticker: int = 18) -> dict[str, Any]:
    """Fetch recent core SEC EDGAR filings for every ticker in watchlist."""
    headers = {
        "User-Agent": cfg.sec_user_agent,
        "Accept-Encoding": "gzip, deflate",
    }
    stats = {"filings_inserted": 0, "events_synced": 0, "errors": []}

    with httpx.Client(headers=headers, timeout=20.0, follow_redirects=True) as client:
        try:
            cik_map = _load_cik_map(client)
        except Exception as exc:
            msg = f"Failed to load SEC CIK map: {exc}"
            logger.warning(msg)
            stats["errors"].append(msg)
            return stats

        for ticker in cfg.tickers:
            cik = cik_map.get(ticker)
            if not cik:
                stats["errors"].append(f"CIK not found for {ticker}")
                continue
            try:
                url = SEC_SUBMISSIONS_URL.format(cik=cik)
                resp = client.get(url)
                resp.raise_for_status()
                data = resp.json()
                recent = data.get("filings", {}).get("recent", {})
                forms = recent.get("form", [])
                acc_nums = recent.get("accessionNumber", [])
                filing_dates = recent.get("filingDate", [])
                report_dates = recent.get("reportDate", [])
                primary_docs = recent.get("primaryDocument", [])
                descriptions = recent.get("primaryDocDescription", [])

                filings_batch: list[dict[str, Any]] = []
                events_batch: list[dict[str, Any]] = []
                cik_int = str(int(cik))

                for i, form in enumerate(forms):
                    if form not in IMPORTANT_FORMS:
                        continue
                    acc = acc_nums[i]
                    f_date = filing_dates[i] if i < len(filing_dates) else ""
                    r_date = report_dates[i] if i < len(report_dates) else ""
                    p_doc = primary_docs[i] if i < len(primary_docs) else ""
                    desc = descriptions[i] if i < len(descriptions) else ""
                    acc_nodash = acc.replace("-", "")
                    doc_url = (
                        f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nodash}/{p_doc}"
                        if p_doc
                        else f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nodash}/"
                    )
                    priority, label = IMPORTANT_FORMS[form]

                    filings_batch.append(
                        {
                            "accession_no": acc,
                            "ticker": ticker,
                            "cik": cik,
                            "form_type": form,
                            "filing_date": f_date,
                            "report_date": r_date,
                            "primary_doc": p_doc,
                            "description": desc or label,
                            "url": doc_url,
                            "priority": priority,
                        }
                    )

                    # Mirror high-value recent SEC filings into unified event stream
                    if form in ("8-K", "10-K", "10-Q", "SC 13D", "4") and len(events_batch) < 8:
                        events_batch.append(
                            {
                                "event_id": f"sec_{acc_nodash}",
                                "ticker": ticker,
                                "source": "SEC EDGAR",
                                "title": f"[SEC {form}] {ticker} 提交 {label}" + (f" - {desc}" if desc and desc != form else ""),
                                "summary": f"申报日期: {f_date} | 报告期: {r_date or 'N/A'} | 文件编号: {acc}",
                                "url": doc_url,
                                "published_at": f"{f_date}T21:00:00+00:00" if f_date else datetime.now(timezone.utc).isoformat(),
                                "event_type": "sec_filing",
                                "priority": priority,
                                "sentiment": "neutral",
                                "sentiment_score": 0.0,
                            }
                        )

                    if len(filings_batch) >= max_per_ticker:
                        break

                stats["filings_inserted"] += db.upsert_sec_filings(filings_batch)
                stats["events_synced"] += db.upsert_events(events_batch)
                # Respect SEC fair access rate limit
                time.sleep(0.2)
            except Exception as exc:
                msg = f"SEC EDGAR failed for {ticker}: {exc}"
                logger.warning(msg)
                stats["errors"].append(msg)

    return stats
