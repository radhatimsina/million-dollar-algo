"""
Risk engine: position sizing, portfolio limits, entry filters, daily loss guard.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from datetime import datetime, date


@dataclass
class RiskConfig:
    risk_per_trade_pct: float = 1.0          # % of equity risked per trade
    max_position_pct: float = 10.0           # max % of equity in one name
    max_open_positions: int = 5
    max_daily_loss_pct: float = 3.0          # stop trading for the day if hit
    min_score_to_trade: int = 68             # minimum signal score
    allow_buy: bool = True
    allow_sell: bool = True
    only_market_hours: bool = True
    min_price: float = 2.0                   # avoid extremely cheap names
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
    status: str = "open"          # open / closed / rejected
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

    def reset_if_new_day(self) -> None:
        today = date.today()
        if self.day != today:
            self.day = today
            self.realized_pnl_today = 0.0


_state = RiskState()


def get_state() -> RiskState:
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
    return st.config


def market_is_open() -> bool:
    now = datetime.now()
    if now.weekday() >= 5:
        return False
    mins = now.hour * 60 + now.minute
    return 570 <= mins <= 960  # rough 9:30–16:00 local; fine for filter


def position_size(
    equity: float,
    entry: float,
    stop: float,
    config: Optional[RiskConfig] = None,
) -> int:
    """Shares to buy so that loss at stop ≈ risk_per_trade_pct of equity."""
    cfg = config or get_state().config
    if entry <= 0 or stop <= 0 or equity <= 0:
        return 0
    risk_dollars = equity * (cfg.risk_per_trade_pct / 100.0)
    per_share_risk = abs(entry - stop)
    if per_share_risk <= 0:
        return 0
    shares = int(risk_dollars / per_share_risk)
    # Cap by max position %
    max_shares = int((equity * (cfg.max_position_pct / 100.0)) / entry)
    shares = max(0, min(shares, max_shares))
    return shares


def can_open_trade(
    symbol: str,
    side: str,
    score: int,
    price: float,
    open_positions: List[Dict[str, Any]],
    equity: float,
) -> Dict[str, Any]:
    """
    Entry filters + portfolio rules.
    Returns {ok: bool, reason: str}.
    """
    st = get_state()
    cfg = st.config
    st.reset_if_new_day()

    if st.auto_trade_enabled is False and False:
        pass  # manual path still allowed from UI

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

    # Daily loss circuit breaker
    if equity > 0 and st.realized_pnl_today < 0:
        loss_pct = abs(st.realized_pnl_today) / equity * 100
        if loss_pct >= cfg.max_daily_loss_pct:
            return {"ok": False, "reason": f"Daily loss limit hit ({loss_pct:.1f}%)"}

    # Max open positions
    if len(open_positions) >= cfg.max_open_positions:
        return {"ok": False, "reason": f"Max open positions ({cfg.max_open_positions})"}

    # Already holding?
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
    return entry_row


def close_trade(symbol: str, exit_price: float) -> Optional[JournalEntry]:
    st = get_state()
    for row in st.journal:
        if row.symbol == symbol.upper() and row.status == "open":
            row.status = "closed"
            row.exit_price = exit_price
            direction = 1 if row.side == "buy" else -1
            row.pnl = direction * (exit_price - row.entry) * row.qty
            st.realized_pnl_today += row.pnl or 0.0
            return row
    return None


def performance_summary() -> Dict[str, Any]:
    st = get_state()
    closed = [j for j in st.journal if j.status == "closed" and j.pnl is not None]
    if not closed:
        return {
            "trades": 0,
            "win_rate": 0.0,
            "avg_pnl": 0.0,
            "total_pnl": 0.0,
            "best": 0.0,
            "worst": 0.0,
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
