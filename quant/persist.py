"""
Persistent storage for risk settings and trade journal.
Uses SQLite file under data/ (created automatically).
"""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

# On Render the filesystem is ephemeral except the service disk;
# still better than pure memory for a single running instance.
_DATA_DIR = Path(os.environ.get("MDA_DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
_DB_PATH = _DATA_DIR / "mda.sqlite3"


def _ensure_db() -> None:
    _DATA_DIR.mkdir(parents=True, exist_ok=True)
    with _conn() as cx:
        cx.executescript(
            """
            CREATE TABLE IF NOT EXISTS settings (
                key   TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS journal (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                ts         TEXT NOT NULL,
                symbol     TEXT NOT NULL,
                side       TEXT NOT NULL,
                qty        REAL NOT NULL,
                entry      REAL,
                stop       REAL,
                target     REAL,
                score      INTEGER,
                status     TEXT NOT NULL,
                exit_price REAL,
                pnl        REAL,
                reason     TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_journal_status ON journal(status);
            CREATE INDEX IF NOT EXISTS idx_journal_symbol ON journal(symbol);
            """
        )


@contextmanager
def _conn():
    _DATA_DIR.mkdir(parents=True, exist_ok=True)
    cx = sqlite3.connect(str(_DB_PATH), timeout=30)
    cx.row_factory = sqlite3.Row
    try:
        yield cx
        cx.commit()
    finally:
        cx.close()


def get_setting(key: str, default: Any = None) -> Any:
    _ensure_db()
    with _conn() as cx:
        row = cx.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    if not row:
        return default
    try:
        return json.loads(row["value"])
    except Exception:
        return row["value"]


def set_setting(key: str, value: Any) -> None:
    _ensure_db()
    payload = json.dumps(value)
    with _conn() as cx:
        cx.execute(
            "INSERT INTO settings(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, payload),
        )


def load_risk_settings() -> Dict[str, Any]:
    return get_setting("risk_config", {}) or {}


def save_risk_settings(cfg: Dict[str, Any]) -> None:
    set_setting("risk_config", cfg)


def load_auto_enabled() -> bool:
    return bool(get_setting("auto_trade_enabled", False))


def save_auto_enabled(enabled: bool) -> None:
    set_setting("auto_trade_enabled", bool(enabled))


def insert_journal(entry: Dict[str, Any]) -> int:
    _ensure_db()
    with _conn() as cx:
        cur = cx.execute(
            """
            INSERT INTO journal(ts, symbol, side, qty, entry, stop, target, score, status, exit_price, pnl, reason)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                entry.get("ts") or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                entry.get("symbol", "").upper(),
                entry.get("side", "").lower(),
                float(entry.get("qty") or 0),
                entry.get("entry"),
                entry.get("stop"),
                entry.get("target"),
                entry.get("score"),
                entry.get("status") or "open",
                entry.get("exit_price"),
                entry.get("pnl"),
                entry.get("reason") or "",
            ),
        )
        return int(cur.lastrowid)


def close_journal_symbol(symbol: str, exit_price: float) -> Optional[Dict[str, Any]]:
    _ensure_db()
    symbol = symbol.upper()
    with _conn() as cx:
        row = cx.execute(
            "SELECT * FROM journal WHERE symbol = ? AND status = 'open' ORDER BY id DESC LIMIT 1",
            (symbol,),
        ).fetchone()
        if not row:
            return None
        direction = 1 if row["side"] == "buy" else -1
        entry_px = float(row["entry"] or 0)
        qty = float(row["qty"] or 0)
        pnl = direction * (float(exit_price) - entry_px) * qty
        cx.execute(
            "UPDATE journal SET status = 'closed', exit_price = ?, pnl = ? WHERE id = ?",
            (float(exit_price), pnl, row["id"]),
        )
        return {
            "id": row["id"],
            "symbol": symbol,
            "side": row["side"],
            "qty": qty,
            "entry": entry_px,
            "exit_price": float(exit_price),
            "pnl": pnl,
            "status": "closed",
        }


def list_journal(limit: int = 200) -> List[Dict[str, Any]]:
    _ensure_db()
    with _conn() as cx:
        rows = cx.execute(
            "SELECT * FROM journal ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def performance_from_db() -> Dict[str, Any]:
    rows = list_journal(500)
    closed = [r for r in rows if r.get("status") == "closed" and r.get("pnl") is not None]
    open_n = sum(1 for r in rows if r.get("status") == "open")
    if not closed:
        return {
            "trades": 0,
            "win_rate": 0.0,
            "avg_pnl": 0.0,
            "total_pnl": 0.0,
            "best": 0.0,
            "worst": 0.0,
            "open": open_n,
        }
    pnls = [float(r["pnl"]) for r in closed]
    wins = [p for p in pnls if p > 0]
    return {
        "trades": len(closed),
        "win_rate": round(100.0 * len(wins) / len(closed), 1),
        "avg_pnl": round(sum(pnls) / len(pnls), 2),
        "total_pnl": round(sum(pnls), 2),
        "best": round(max(pnls), 2),
        "worst": round(min(pnls), 2),
        "open": open_n,
    }
