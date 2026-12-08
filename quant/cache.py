"""
Neon PostgreSQL cache layer.
Checks DB first; falls back to yfinance and writes results through.
TTL: OHLCV stale after 1h during market hours / next-day otherwise.
     ticker_info stale after 24h.
     backtest_results never expire.
"""
from __future__ import annotations

import os
import json
import logging
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, List, Optional

import psycopg2
import psycopg2.extras
from psycopg2.pool import ThreadedConnectionPool

_log = logging.getLogger(__name__)

# ── Connection pool ────────────────────────────────────────────────────────────
_DATABASE_URL = os.environ.get("DATABASE_URL", "")
_pool: Optional[ThreadedConnectionPool] = None


def _get_pool() -> Optional[ThreadedConnectionPool]:
    global _pool
    if _pool is not None:
        return _pool
    if not _DATABASE_URL:
        return None
    try:
        _pool = ThreadedConnectionPool(1, 5, _DATABASE_URL)
        _log.info("Neon pool connected")
    except Exception as e:
        _log.warning(f"Neon pool failed: {e}")
        _pool = None
    return _pool


def _conn():
    pool = _get_pool()
    if pool is None:
        raise RuntimeError("No DATABASE_URL configured")
    return pool.getconn()


def _put(conn):
    pool = _get_pool()
    if pool:
        pool.putconn(conn)


# ── Helpers ────────────────────────────────────────────────────────────────────
def _is_market_open() -> bool:
    now = datetime.now(timezone.utc)
    # NYSE: Mon–Fri 14:30–21:00 UTC
    if now.weekday() >= 5:
        return False
    t = now.time()
    from datetime import time
    return time(14, 30) <= t <= time(21, 0)


def _ohlcv_stale(fetched_at: datetime) -> bool:
    """OHLCV stale: 1h during market hours, 8h otherwise."""
    age = datetime.now(timezone.utc) - fetched_at.replace(tzinfo=timezone.utc)
    limit = timedelta(hours=1) if _is_market_open() else timedelta(hours=8)
    return age > limit


def _info_stale(fetched_at: datetime) -> bool:
    age = datetime.now(timezone.utc) - fetched_at.replace(tzinfo=timezone.utc)
    return age > timedelta(hours=24)


# ── OHLCV ──────────────────────────────────────────────────────────────────────
def get_ohlcv(ticker: str, period: str) -> Optional[List[Dict[str, Any]]]:
    """Return cached OHLCV bars or None if stale/missing."""
    try:
        conn = _conn()
        try:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(
                    "SELECT * FROM ticker_ohlcv WHERE ticker=%s AND period=%s ORDER BY bar_date",
                    (ticker.upper(), period),
                )
                rows = cur.fetchall()
            if not rows:
                return None
            if _ohlcv_stale(rows[-1]["fetched_at"]):
                return None
            return [dict(r) for r in rows]
        finally:
            _put(conn)
    except Exception as e:
        _log.warning(f"get_ohlcv error: {e}")
        return None


def save_ohlcv(ticker: str, period: str, df) -> None:
    """Write a yfinance DataFrame to ticker_ohlcv (upsert)."""
    try:
        import pandas as pd
        conn = _conn()
        try:
            with conn.cursor() as cur:
                for ts, row in df.iterrows():
                    bar_date = ts.date() if hasattr(ts, "date") else ts
                    cur.execute(
                        """INSERT INTO ticker_ohlcv (ticker, period, bar_date, open, high, low, close, volume)
                           VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
                           ON CONFLICT (ticker, period, bar_date) DO UPDATE
                           SET open=EXCLUDED.open, high=EXCLUDED.high, low=EXCLUDED.low,
                               close=EXCLUDED.close, volume=EXCLUDED.volume,
                               fetched_at=NOW()""",
                        (
                            ticker.upper(), period, bar_date,
                            float(row.get("Open", 0) or 0),
                            float(row.get("High", 0) or 0),
                            float(row.get("Low", 0) or 0),
                            float(row.get("Close", 0) or 0),
                            int(row.get("Volume", 0) or 0),
                        ),
                    )
            conn.commit()
        finally:
            _put(conn)
    except Exception as e:
        _log.warning(f"save_ohlcv error: {e}")


# ── Ticker info ────────────────────────────────────────────────────────────────
def get_ticker_info(ticker: str) -> Optional[Dict[str, Any]]:
    """Return cached ticker_info or None if stale/missing."""
    try:
        conn = _conn()
        try:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute("SELECT * FROM ticker_info WHERE ticker=%s", (ticker.upper(),))
                row = cur.fetchone()
            if not row:
                return None
            if _info_stale(row["fetched_at"]):
                return None
            return dict(row)
        finally:
            _put(conn)
    except Exception as e:
        _log.warning(f"get_ticker_info error: {e}")
        return None


def save_ticker_info(ticker: str, info: Dict[str, Any]) -> None:
    """Upsert ticker fundamentals."""
    try:
        conn = _conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """INSERT INTO ticker_info
                        (ticker, company_name, sector, industry, market_cap, pe_ratio, eps,
                         week52_high, week52_low, avg_volume, analyst_rating, target_price,
                         dividend_yield, beta, raw_json)
                       VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                       ON CONFLICT (ticker) DO UPDATE SET
                        company_name=EXCLUDED.company_name, sector=EXCLUDED.sector,
                        industry=EXCLUDED.industry, market_cap=EXCLUDED.market_cap,
                        pe_ratio=EXCLUDED.pe_ratio, eps=EXCLUDED.eps,
                        week52_high=EXCLUDED.week52_high, week52_low=EXCLUDED.week52_low,
                        avg_volume=EXCLUDED.avg_volume, analyst_rating=EXCLUDED.analyst_rating,
                        target_price=EXCLUDED.target_price, dividend_yield=EXCLUDED.dividend_yield,
                        beta=EXCLUDED.beta, raw_json=EXCLUDED.raw_json,
                        fetched_at=NOW()""",
                    (
                        ticker.upper(),
                        info.get("longName") or info.get("shortName"),
                        info.get("sector"),
                        info.get("industry"),
                        info.get("marketCap"),
                        info.get("trailingPE") or info.get("forwardPE"),
                        info.get("trailingEps"),
                        info.get("fiftyTwoWeekHigh"),
                        info.get("fiftyTwoWeekLow"),
                        info.get("averageVolume"),
                        info.get("recommendationKey"),
                        info.get("targetMeanPrice"),
                        info.get("dividendYield"),
                        info.get("beta"),
                        json.dumps(info),
                    ),
                )
            conn.commit()
        finally:
            _put(conn)
    except Exception as e:
        _log.warning(f"save_ticker_info error: {e}")


# ── Backtest results ───────────────────────────────────────────────────────────
def get_backtest(ticker: str, period: str, strategy: str = "default") -> Optional[Dict[str, Any]]:
    try:
        conn = _conn()
        try:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(
                    "SELECT * FROM backtest_results WHERE ticker=%s AND period=%s AND strategy=%s",
                    (ticker.upper(), period, strategy),
                )
                row = cur.fetchone()
            return dict(row) if row else None
        finally:
            _put(conn)
    except Exception as e:
        _log.warning(f"get_backtest error: {e}")
        return None


def save_backtest(ticker: str, period: str, result: Dict[str, Any], strategy: str = "default") -> None:
    try:
        conn = _conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """INSERT INTO backtest_results (ticker, period, strategy, score, regime, signal, metrics)
                       VALUES (%s,%s,%s,%s,%s,%s,%s)
                       ON CONFLICT (ticker, period, strategy) DO UPDATE SET
                        score=EXCLUDED.score, regime=EXCLUDED.regime,
                        signal=EXCLUDED.signal, metrics=EXCLUDED.metrics,
                        created_at=NOW()""",
                    (
                        ticker.upper(), period, strategy,
                        result.get("score"),
                        result.get("regime"),
                        result.get("signal"),
                        json.dumps(result.get("metrics", {})),
                    ),
                )
            conn.commit()
        finally:
            _put(conn)
    except Exception as e:
        _log.warning(f"save_backtest error: {e}")


# ── Price alerts ───────────────────────────────────────────────────────────────
def get_alerts(ticker: Optional[str] = None) -> List[Dict[str, Any]]:
    try:
        conn = _conn()
        try:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                if ticker:
                    cur.execute(
                        "SELECT * FROM price_alerts WHERE ticker=%s ORDER BY created_at",
                        (ticker.upper(),),
                    )
                else:
                    cur.execute("SELECT * FROM price_alerts WHERE triggered=FALSE ORDER BY created_at")
            return [dict(r) for r in cur.fetchall()]
        finally:
            _put(conn)
    except Exception as e:
        _log.warning(f"get_alerts error: {e}")
        return []


def save_alert(ticker: str, alert_type: str, target_price: float) -> Optional[int]:
    try:
        conn = _conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """INSERT INTO price_alerts (ticker, alert_type, target_price)
                       VALUES (%s,%s,%s)
                       ON CONFLICT (ticker, alert_type, target_price) DO NOTHING
                       RETURNING id""",
                    (ticker.upper(), alert_type, target_price),
                )
                row = cur.fetchone()
            conn.commit()
            return row[0] if row else None
        finally:
            _put(conn)
    except Exception as e:
        _log.warning(f"save_alert error: {e}")
        return None


def mark_alert_triggered(alert_id: int) -> None:
    try:
        conn = _conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE price_alerts SET triggered=TRUE, triggered_at=NOW() WHERE id=%s",
                    (alert_id,),
                )
            conn.commit()
        finally:
            _put(conn)
    except Exception as e:
        _log.warning(f"mark_alert_triggered error: {e}")


def delete_alert(alert_id: int) -> None:
    try:
        conn = _conn()
        try:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM price_alerts WHERE id=%s", (alert_id,))
            conn.commit()
        finally:
            _put(conn)
    except Exception as e:
        _log.warning(f"delete_alert error: {e}")
