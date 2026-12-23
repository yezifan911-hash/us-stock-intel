"""Local storage engine: DuckDB for time-series/market data + SQLite for events/filings/reports."""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from src.config import CLOUD_CACHE_DIR, DATA_DIR, ensure_directories

DUCKDB_PATH = DATA_DIR / "market.duckdb"
SQLITE_PATH = DATA_DIR / "intel.db"
LOCAL_META_PATH = DATA_DIR / "meta.json"
CLOUD_META_PATH = CLOUD_CACHE_DIR / "meta.json"


class IntelDatabase:
    """Unified interface for DuckDB (OHLCV/fundamentals) and SQLite (events/SEC/signals)."""

    def __init__(self, duckdb_path: Path = DUCKDB_PATH, sqlite_path: Path = SQLITE_PATH) -> None:
        ensure_directories()
        self.duckdb_path = duckdb_path
        self.sqlite_path = sqlite_path
        self._sync_from_cloud_cache_if_newer()
        self._init_duckdb()
        self._init_sqlite()

    def _sync_from_cloud_cache_if_newer(self) -> None:
        """If GitHub Actions updated cloud_cache/ with newer data, hydrate local data/ automatically."""
        if self.sqlite_path != SQLITE_PATH or not CLOUD_META_PATH.exists():
            return
        try:
            cloud_meta = json.loads(CLOUD_META_PATH.read_text(encoding="utf-8"))
            cloud_ts = str(cloud_meta.get("synced_at", ""))
            if not cloud_ts:
                return

            local_ts = ""
            if LOCAL_META_PATH.exists():
                try:
                    local_meta = json.loads(LOCAL_META_PATH.read_text(encoding="utf-8"))
                    local_ts = str(local_meta.get("synced_at", ""))
                except Exception:
                    local_ts = ""

            need_sync = (not self.sqlite_path.exists()) or (not self.duckdb_path.exists()) or (cloud_ts > local_ts)
            if not need_sync:
                return

            cloud_sql = CLOUD_CACHE_DIR / "intel.db"
            if cloud_sql.exists():
                shutil.copy2(cloud_sql, self.sqlite_path)

            ohlcv_pq = CLOUD_CACHE_DIR / "ohlcv.parquet"
            fund_pq = CLOUD_CACHE_DIR / "fundamentals.parquet"
            if ohlcv_pq.exists() or fund_pq.exists():
                self._init_duckdb()
                with self._get_duck() as con:
                    if ohlcv_pq.exists():
                        con.execute("DELETE FROM ohlcv")
                        con.execute(
                            "INSERT INTO ohlcv SELECT * FROM read_parquet(?)",
                            [str(ohlcv_pq)],
                        )
                    if fund_pq.exists():
                        con.execute("DELETE FROM fundamentals_snapshot")
                        con.execute(
                            "INSERT INTO fundamentals_snapshot SELECT * FROM read_parquet(?)",
                            [str(fund_pq)],
                        )

            LOCAL_META_PATH.write_text(json.dumps(cloud_meta, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            # Never block startup if cloud cache sync encounters an issue
            pass

    def mark_local_updated(self, tickers: list[str] | None = None) -> dict[str, Any]:
        meta = {
            "synced_at": datetime.now(timezone.utc).isoformat(),
            "tickers": tickers or [],
        }
        LOCAL_META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return meta

    def export_cloud_cache(self, tickers: list[str] | None = None, keep_event_days: int = 30) -> dict[str, Any]:
        """Prune old events and export lightweight Parquet + SQLite snapshot to cloud_cache/ for GitHub Actions."""
        CLOUD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cutoff = (datetime.now(timezone.utc) - timedelta(days=keep_event_days)).isoformat()
        with self._get_sql() as con:
            con.execute("DELETE FROM events WHERE published_at < ?", (cutoff,))
        con_vac = sqlite3.connect(str(self.sqlite_path), isolation_level=None, timeout=30)
        try:
            con_vac.execute("VACUUM")
        finally:
            con_vac.close()

        shutil.copy2(self.sqlite_path, CLOUD_CACHE_DIR / "intel.db")

        ohlcv_pq = CLOUD_CACHE_DIR / "ohlcv.parquet"
        fund_pq = CLOUD_CACHE_DIR / "fundamentals.parquet"
        with self._get_duck() as con:
            con.execute(
                f"COPY (SELECT * FROM ohlcv ORDER BY ticker, date) TO '{ohlcv_pq.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)"
            )
            con.execute(
                f"COPY (SELECT * FROM fundamentals_snapshot ORDER BY ticker) TO '{fund_pq.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)"
            )

        meta = self.mark_local_updated(tickers=tickers)
        CLOUD_META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return meta

    def _get_duck(self) -> duckdb.DuckDBPyConnection:
        return duckdb.connect(str(self.duckdb_path))

    def _get_sql(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.sqlite_path), timeout=30)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_duckdb(self) -> None:
        with self._get_duck() as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS ohlcv (
                    ticker VARCHAR,
                    date DATE,
                    open DOUBLE,
                    high DOUBLE,
                    low DOUBLE,
                    close DOUBLE,
                    volume DOUBLE,
                    PRIMARY KEY (ticker, date)
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS fundamentals_snapshot (
                    ticker VARCHAR PRIMARY KEY,
                    updated_at TIMESTAMP,
                    company_name VARCHAR,
                    sector VARCHAR,
                    industry VARCHAR,
                    market_cap DOUBLE,
                    current_price DOUBLE,
                    pe_trailing DOUBLE,
                    pe_forward DOUBLE,
                    peg_ratio DOUBLE,
                    price_to_sales DOUBLE,
                    ev_to_ebitda DOUBLE,
                    revenue_growth DOUBLE,
                    earnings_growth DOUBLE,
                    gross_margin DOUBLE,
                    operating_margin DOUBLE,
                    profit_margin DOUBLE,
                    roe DOUBLE,
                    debt_to_equity DOUBLE,
                    free_cashflow DOUBLE,
                    target_mean_price DOUBLE,
                    recommendation_key VARCHAR,
                    next_earnings_date VARCHAR,
                    put_call_vol_ratio DOUBLE,
                    put_call_oi_ratio DOUBLE,
                    atm_iv DOUBLE,
                    raw_json VARCHAR
                )
                """
            )

    def _init_sqlite(self) -> None:
        with self._get_sql() as con:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY,
                    ticker TEXT,
                    source TEXT,
                    title TEXT,
                    summary TEXT,
                    url TEXT,
                    published_at TEXT,
                    fetched_at TEXT,
                    event_type TEXT DEFAULT 'news',
                    priority TEXT DEFAULT 'P2',
                    sentiment TEXT DEFAULT 'neutral',
                    sentiment_score REAL DEFAULT 0.0,
                    ai_analysis TEXT DEFAULT '',
                    is_read INTEGER DEFAULT 0
                );

                CREATE INDEX IF NOT EXISTS idx_events_ticker_pub
                ON events (ticker, published_at DESC);

                CREATE TABLE IF NOT EXISTS sec_filings (
                    accession_no TEXT PRIMARY KEY,
                    ticker TEXT,
                    cik TEXT,
                    form_type TEXT,
                    filing_date TEXT,
                    report_date TEXT,
                    primary_doc TEXT,
                    description TEXT,
                    url TEXT,
                    fetched_at TEXT,
                    priority TEXT DEFAULT 'P1',
                    ai_summary TEXT DEFAULT ''
                );

                CREATE INDEX IF NOT EXISTS idx_sec_ticker_date
                ON sec_filings (ticker, filing_date DESC);

                CREATE TABLE IF NOT EXISTS signal_snapshots (
                    ticker TEXT PRIMARY KEY,
                    updated_at TEXT,
                    close_price REAL,
                    change_1d_pct REAL,
                    change_5d_pct REAL,
                    fundamental_score REAL,
                    fundamental_grade TEXT,
                    event_score REAL,
                    event_bias TEXT,
                    quant_score REAL,
                    quant_action TEXT,
                    fusion_score REAL,
                    fusion_action TEXT,
                    entry_zone TEXT,
                    stop_loss REAL,
                    take_profit REAL,
                    rsi_14 REAL,
                    rs_vs_spy_20d REAL,
                    trend_state TEXT,
                    ai_brief TEXT,
                    details_json TEXT
                );

                CREATE TABLE IF NOT EXISTS run_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_at TEXT,
                    mode TEXT,
                    status TEXT,
                    summary TEXT
                );
                """
            )

    # ---------- DuckDB Operations ----------
    def upsert_ohlcv(self, ticker: str, df: pd.DataFrame) -> int:
        if df is None or df.empty:
            return 0
        work = df.copy()
        work["ticker"] = ticker.upper()
        work["date"] = pd.to_datetime(work["date"]).dt.date
        work = work[["ticker", "date", "open", "high", "low", "close", "volume"]].dropna(subset=["close"])
        if work.empty:
            return 0

        with self._get_duck() as con:
            con.register("tmp_ohlcv", work)
            con.execute(
                """
                INSERT OR REPLACE INTO ohlcv
                SELECT ticker, date, open, high, low, close, volume
                FROM tmp_ohlcv
                """
            )
            con.unregister("tmp_ohlcv")
        return len(work)

    def get_ohlcv(self, ticker: str, limit_days: int = 400) -> pd.DataFrame:
        with self._get_duck() as con:
            df = con.execute(
                """
                SELECT date, open, high, low, close, volume
                FROM ohlcv
                WHERE ticker = ?
                ORDER BY date DESC
                LIMIT ?
                """,
                [ticker.upper(), limit_days],
            ).df()
        if not df.empty:
            df = df.sort_values("date").reset_index(drop=True)
        return df

    def upsert_fundamental(self, record: dict[str, Any]) -> None:
        cols = [
            "ticker",
            "updated_at",
            "company_name",
            "sector",
            "industry",
            "market_cap",
            "current_price",
            "pe_trailing",
            "pe_forward",
            "peg_ratio",
            "price_to_sales",
            "ev_to_ebitda",
            "revenue_growth",
            "earnings_growth",
            "gross_margin",
            "operating_margin",
            "profit_margin",
            "roe",
            "debt_to_equity",
            "free_cashflow",
            "target_mean_price",
            "recommendation_key",
            "next_earnings_date",
            "put_call_vol_ratio",
            "put_call_oi_ratio",
            "atm_iv",
            "raw_json",
        ]
        vals = [record.get(c) for c in cols]
        placeholders = ", ".join(["?"] * len(cols))
        with self._get_duck() as con:
            con.execute(
                f"INSERT OR REPLACE INTO fundamentals_snapshot ({', '.join(cols)}) VALUES ({placeholders})",
                vals,
            )

    def get_fundamental(self, ticker: str) -> dict[str, Any] | None:
        with self._get_duck() as con:
            df = con.execute(
                "SELECT * FROM fundamentals_snapshot WHERE ticker = ?",
                [ticker.upper()],
            ).df()
        if df.empty:
            return None
        row = df.iloc[0].to_dict()
        for k, v in list(row.items()):
            if pd.isna(v):
                row[k] = None
        return row

    def get_all_fundamentals(self) -> pd.DataFrame:
        with self._get_duck() as con:
            return con.execute("SELECT * FROM fundamentals_snapshot ORDER BY ticker").df()

    # ---------- SQLite Operations ----------
    @staticmethod
    def make_event_id(ticker: str, title: str, url: str) -> str:
        norm = f"{ticker.upper()}|{title.strip().lower()[:120]}|{url.strip()}"
        return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:24]

    def upsert_events(self, events: list[dict[str, Any]]) -> int:
        if not events:
            return 0
        now_iso = datetime.now(timezone.utc).isoformat()
        inserted = 0
        with self._get_sql() as con:
            for ev in events:
                eid = ev.get("event_id") or self.make_event_id(
                    ev.get("ticker", "MARKET"), ev.get("title", ""), ev.get("url", "")
                )
                cur = con.execute(
                    """
                    INSERT OR IGNORE INTO events (
                        event_id, ticker, source, title, summary, url,
                        published_at, fetched_at, event_type, priority,
                        sentiment, sentiment_score, ai_analysis
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        eid,
                        ev.get("ticker", "MARKET").upper(),
                        ev.get("source", "RSS"),
                        ev.get("title", "").strip(),
                        ev.get("summary", "").strip(),
                        ev.get("url", "").strip(),
                        ev.get("published_at", now_iso),
                        now_iso,
                        ev.get("event_type", "news"),
                        ev.get("priority", "P2"),
                        ev.get("sentiment", "neutral"),
                        float(ev.get("sentiment_score", 0.0)),
                        ev.get("ai_analysis", ""),
                    ),
                )
                if cur.rowcount > 0:
                    inserted += 1
        return inserted

    def update_event_enrichment(
        self,
        event_id: str,
        priority: str,
        sentiment: str,
        sentiment_score: float,
        event_type: str,
        ai_analysis: str,
    ) -> None:
        with self._get_sql() as con:
            con.execute(
                """
                UPDATE events
                SET priority = ?, sentiment = ?, sentiment_score = ?, event_type = ?, ai_analysis = ?
                WHERE event_id = ?
                """,
                (priority, sentiment, sentiment_score, event_type, ai_analysis, event_id),
            )

    def get_events(
        self,
        ticker: str | None = None,
        limit: int = 100,
        priority: str | None = None,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM events WHERE 1=1"
        params: list[Any] = []
        if ticker and ticker.upper() != "ALL":
            query += " AND ticker = ?"
            params.append(ticker.upper())
        if priority and priority != "ALL":
            query += " AND priority = ?"
            params.append(priority)
        query += " ORDER BY published_at DESC LIMIT ?"
        params.append(limit)
        with self._get_sql() as con:
            rows = con.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def upsert_sec_filings(self, filings: list[dict[str, Any]]) -> int:
        if not filings:
            return 0
        now_iso = datetime.now(timezone.utc).isoformat()
        inserted = 0
        with self._get_sql() as con:
            for f in filings:
                cur = con.execute(
                    """
                    INSERT OR IGNORE INTO sec_filings (
                        accession_no, ticker, cik, form_type, filing_date,
                        report_date, primary_doc, description, url, fetched_at, priority
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f["accession_no"],
                        f["ticker"].upper(),
                        f.get("cik", ""),
                        f["form_type"],
                        f.get("filing_date", ""),
                        f.get("report_date", ""),
                        f.get("primary_doc", ""),
                        f.get("description", ""),
                        f.get("url", ""),
                        now_iso,
                        f.get("priority", "P1"),
                    ),
                )
                if cur.rowcount > 0:
                    inserted += 1
        return inserted

    def get_sec_filings(self, ticker: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        query = "SELECT * FROM sec_filings WHERE 1=1"
        params: list[Any] = []
        if ticker and ticker.upper() != "ALL":
            query += " AND ticker = ?"
            params.append(ticker.upper())
        query += " ORDER BY filing_date DESC, accession_no DESC LIMIT ?"
        params.append(limit)
        with self._get_sql() as con:
            rows = con.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def upsert_signal_snapshot(self, snap: dict[str, Any]) -> None:
        with self._get_sql() as con:
            con.execute(
                """
                INSERT OR REPLACE INTO signal_snapshots (
                    ticker, updated_at, close_price, change_1d_pct, change_5d_pct,
                    fundamental_score, fundamental_grade, event_score, event_bias,
                    quant_score, quant_action, fusion_score, fusion_action,
                    entry_zone, stop_loss, take_profit, rsi_14, rs_vs_spy_20d,
                    trend_state, ai_brief, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snap["ticker"].upper(),
                    snap["updated_at"],
                    snap.get("close_price"),
                    snap.get("change_1d_pct"),
                    snap.get("change_5d_pct"),
                    snap.get("fundamental_score"),
                    snap.get("fundamental_grade"),
                    snap.get("event_score"),
                    snap.get("event_bias"),
                    snap.get("quant_score"),
                    snap.get("quant_action"),
                    snap.get("fusion_score"),
                    snap.get("fusion_action"),
                    snap.get("entry_zone"),
                    snap.get("stop_loss"),
                    snap.get("take_profit"),
                    snap.get("rsi_14"),
                    snap.get("rs_vs_spy_20d"),
                    snap.get("trend_state"),
                    snap.get("ai_brief", ""),
                    json.dumps(snap.get("details", {}), ensure_ascii=False, default=str),
                ),
            )

    def get_signal_snapshots(self) -> list[dict[str, Any]]:
        with self._get_sql() as con:
            rows = con.execute(
                "SELECT * FROM signal_snapshots ORDER BY fusion_score DESC, ticker ASC"
            ).fetchall()
        result = []
        for r in rows:
            d = dict(r)
            try:
                d["details"] = json.loads(d.get("details_json") or "{}")
            except json.JSONDecodeError:
                d["details"] = {}
            result.append(d)
        return result

    def delete_ticker_data(self, ticker: str) -> None:
        """Remove a ticker's snapshot and cached records when removed from watchlist."""
        t = ticker.upper().strip()
        with self._get_sql() as con:
            con.execute("DELETE FROM signal_snapshots WHERE ticker = ?", (t,))
            con.execute("DELETE FROM events WHERE ticker = ?", (t,))
            con.execute("DELETE FROM sec_filings WHERE ticker = ?", (t,))
        with self._get_duck() as con:
            con.execute("DELETE FROM fundamentals_snapshot WHERE ticker = ?", [t])
            con.execute("DELETE FROM ohlcv WHERE ticker = ?", [t])

    def log_run(self, mode: str, status: str, summary: str) -> None:
        with self._get_sql() as con:
            con.execute(
                "INSERT INTO run_logs (run_at, mode, status, summary) VALUES (?, ?, ?, ?)",
                (datetime.now(timezone.utc).isoformat(), mode, status, summary),
            )

    def get_recent_runs(self, limit: int = 10) -> list[dict[str, Any]]:
        with self._get_sql() as con:
            rows = con.execute(
                "SELECT * FROM run_logs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]
