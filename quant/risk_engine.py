"""
Risk engine: position sizing, portfolio limits, entry filters, daily loss guard.
Settings + journal persisted via quant.persist (SQLite).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional
from datetime import datetime, date

from quant import persist


@dataclass
class RiskConfig:
    risk_per_trade_pct: float = 1.0
    max_position_pct: float = 10.0
    max_open_positions: int = 5
    max_daily_loss_pct: float = 3.0
    min_score_to_trade: int = 68
    allow_buy: bool = True
    allow_sell: bool = True
    only_market_hours: bool = True
    min_price: float = 2.0
    max_price: float = 2000.0


@dataclass
class JournalEntry:
    ts: str
    symbol: str
    side: str
    qty: float
    entry: float
    stop: Optional[float] = None
    target: Optional[float] = None
    score: Optional[int] = None
    status: str = "open"
    exit_price: Optional[float] = None
    pnl: Optional[float] = None
    reason: str = ""


@dataclass
class RiskState:
    config: RiskConfig = field(default_factory=RiskConfig)
    day: date = field(default_factory=date.today)
    realized_pnl_today: float = 0.0
    journal: List[JournalEntry] = field(default_factory=list)
    auto_trade_enabled: bool = False
    last_scan_ts: Optional[str] = None
    _loaded: bool = False

    def reset_if_new_day(self) -> None:
        today = date.today()
        if self.day != today:
            self.day = today
            self.realized_pnl_today = 0.0


_state = RiskState()


def _hydrate() -> None:
    """Load settings/auto flag from SQLite once per process."""
    if _state._loaded:
        return
    saved = persist.load_risk_settings() or {}
    for k, v in saved.items():
        if hasattr(_state.config, k) and v is not None:
            try:
                typ = type(getattr(_state.config, k))
                setattr(_state.config, k, typ(v))
            except Exception:
                pass
    _state.auto_trade_enabled = persist.load_auto_enabled()
    # Mirror recent journal into memory for UI snippets
    rows = persist.list_journal(50)
    _state.journal = [
        JournalEntry(
            ts=r.get("ts") or "",
            symbol=r.get("symbol") or "",
            side=r.get("side") or "",
            qty=float(r.get("qty") or 0),
            entry=float(r.get("entry") or 0),
            stop=r.get("stop"),
            target=r.get("target"),
            score=r.get("score"),
            status=r.get("status") or "open",
            exit_price=r.get("exit_price"),
            pnl=r.get("pnl"),
            reason=r.get("reason") or "",
        )
        for r in rows
    ]
    _state._loaded = True


def get_state() -> RiskState:
    _hydrate()
    _state.reset_if_new_day()
    return _state


def update_config(**kwargs) -> RiskConfig:
    st = get_state()
    for k, v in kwargs.items():
        if hasattr(st.config, k) and v is not None:
            try:
                typ = type(getattr(st.config, k))
                setattr(st.config, k, typ(v))
            except Exception:
                setattr(st.config, k, v)
    # Persist
    persist.save_risk_settings(asdict(st.config))
    return st.config


def set_auto_trade(enabled: bool) -> None:
    st = get_state()
    st.auto_trade_enabled = bool(enabled)
    persist.save_auto_enabled(st.auto_trade_enabled)


def market_is_open() -> bool:
    now = datetime.now()
    if now.weekday() >= 5:
        return False
    mins = now.hour * 60 + now.minute
    return 570 <= mins <= 960


def position_size(
    equity: float,
    entry: float,
    stop: float,
    config: Optional[RiskConfig] = None,
) -> int:
    cfg = config or get_state().config
    if entry <= 0 or stop <= 0 or equity <= 0:
        return 0
    risk_dollars = equity * (cfg.risk_per_trade_pct / 100.0)
    per_share_risk = abs(entry - stop)
    if per_share_risk <= 0:
        return 0
    shares = int(risk_dollars / per_share_risk)
    max_shares = int((equity * (cfg.max_position_pct / 100.0)) / entry)
    return max(0, min(shares, max_shares))


def can_open_trade(
    symbol: str,
    side: str,
    score: int,
    price: float,
    open_positions: List[Dict[str, Any]],
    equity: float,
) -> Dict[str, Any]:
    st = get_state()
    cfg = st.config
    st.reset_if_new_day()

    if cfg.only_market_hours and not market_is_open():
        return {"ok": False, "reason": "Market closed"}
    if side.lower() == "buy" and not cfg.allow_buy:
        return {"ok": False, "reason": "Buys disabled"}
    if side.lower() == "sell" and not cfg.allow_sell:
        return {"ok": False, "reason": "Sells disabled"}
    if score < cfg.min_score_to_trade:
        return {"ok": False, "reason": f"Score {score} < min {cfg.min_score_to_trade}"}
    if price < cfg.min_price or price > cfg.max_price:
        return {"ok": False, "reason": f"Price ${price:.2f} outside range"}

    if equity > 0 and st.realized_pnl_today < 0:
        loss_pct = abs(st.realized_pnl_today) / equity * 100
        if loss_pct >= cfg.max_daily_loss_pct:
            return {"ok": False, "reason": f"Daily loss limit hit ({loss_pct:.1f}%)"}

    if len(open_positions) >= cfg.max_open_positions:
        return {"ok": False, "reason": f"Max open positions ({cfg.max_open_positions})"}

    held = {p.get("symbol", "").upper() for p in open_positions}
    if symbol.upper() in held and side.lower() == "buy":
        return {"ok": False, "reason": f"Already holding {symbol}"}

    return {"ok": True, "reason": "OK"}


def record_trade(
    symbol: str,
    side: str,
    qty: float,
    entry: float,
    stop: Optional[float] = None,
    target: Optional[float] = None,
    score: Optional[int] = None,
    status: str = "open",
    reason: str = "",
) -> JournalEntry:
    st = get_state()
    entry_row = JournalEntry(
        ts=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        symbol=symbol.upper(),
        side=side.lower(),
        qty=qty,
        entry=entry,
        stop=stop,
        target=target,
        score=score,
        status=status,
        reason=reason,
    )
    st.journal.insert(0, entry_row)
    st.journal = st.journal[:200]
    # Durable write
    try:
        persist.insert_journal({
            "ts": entry_row.ts,
            "symbol": entry_row.symbol,
            "side": entry_row.side,
            "qty": entry_row.qty,
            "entry": entry_row.entry,
            "stop": entry_row.stop,
            "target": entry_row.target,
            "score": entry_row.score,
            "status": entry_row.status,
            "reason": entry_row.reason,
        })
    except Exception:
        pass
    return entry_row


def close_trade(symbol: str, exit_price: float) -> Optional[JournalEntry]:
    st = get_state()
    closed_mem = None
    for row in st.journal:
        if row.symbol == symbol.upper() and row.status == "open":
            row.status = "closed"
            row.exit_price = exit_price
            direction = 1 if row.side == "buy" else -1
            row.pnl = direction * (exit_price - row.entry) * row.qty
            st.realized_pnl_today += row.pnl or 0.0
            closed_mem = row
            break
    try:
        persist.close_journal_symbol(symbol, exit_price)
    except Exception:
        pass
    return closed_mem


def performance_summary() -> Dict[str, Any]:
    get_state()
    try:
        db = persist.performance_from_db()
        if db.get("trades", 0) > 0 or db.get("open", 0) > 0:
            return db
    except Exception:
        pass
    # Fallback to memory
    st = _state
    closed = [j for j in st.journal if j.status == "closed" and j.pnl is not None]
    if not closed:
        return {
            "trades": 0, "win_rate": 0.0, "avg_pnl": 0.0, "total_pnl": 0.0,
            "best": 0.0, "worst": 0.0,
            "open": sum(1 for j in st.journal if j.status == "open"),
        }
    wins = [j for j in closed if (j.pnl or 0) > 0]
    pnls = [j.pnl or 0 for j in closed]
    return {
        "trades": len(closed),
        "win_rate": round(100.0 * len(wins) / len(closed), 1),
        "avg_pnl": round(sum(pnls) / len(pnls), 2),
        "total_pnl": round(sum(pnls), 2),
        "best": round(max(pnls), 2),
        "worst": round(min(pnls), 2),
        "open": sum(1 for j in st.journal if j.status == "open"),
        "realized_today": round(st.realized_pnl_today, 2),
    }
