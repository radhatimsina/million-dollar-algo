"""
Broker trading layer.
Currently supports Alpaca (paper + live).
Designed so additional brokers can be added later behind the same interface.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# Optional Alpaca
try:
    from alpaca.trading.client import TradingClient
    from alpaca.trading.requests import MarketOrderRequest, GetOrdersRequest, LimitOrderRequest
    from alpaca.trading.enums import OrderSide, TimeInForce, QueryOrderStatus, OrderClass
    HAS_ALPACA = True
except ImportError:
    HAS_ALPACA = False


@dataclass
class BrokerAccount:
    name: str
    broker: str  # "alpaca"
    key: str
    secret: str
    paper: bool = True
    client: Any = field(default=None, repr=False)


_active: Optional[BrokerAccount] = None


def connect_alpaca(api_key: str, secret_key: str, paper: bool = True) -> Dict[str, Any]:
    """Connect to Alpaca and store as active account."""
    global _active
    if not HAS_ALPACA:
        return {"ok": False, "error": "alpaca-py not installed"}
    try:
        client = TradingClient(api_key, secret_key, paper=paper)
        acct = client.get_account()
        _active = BrokerAccount(
            name="Alpaca Paper" if paper else "Alpaca Live",
            broker="alpaca",
            key=api_key,
            secret=secret_key,
            paper=paper,
            client=client,
        )
        return {
            "ok": True,
            "broker": _active.name,
            "equity": float(acct.equity),
            "cash": float(acct.cash),
            "buying_power": float(acct.buying_power),
            "status": str(acct.status),
            "paper": paper,
        }
    except Exception as e:
        _active = None
        return {"ok": False, "error": str(e)}


def disconnect() -> None:
    global _active
    _active = None


def is_connected() -> bool:
    return _active is not None and _active.client is not None


def get_account_summary() -> Dict[str, Any]:
    if not is_connected():
        return {"ok": False, "error": "Not connected"}
    try:
        acct = _active.client.get_account()
        return {
            "ok": True,
            "broker": _active.name,
            "equity": float(acct.equity),
            "cash": float(acct.cash),
            "buying_power": float(acct.buying_power),
            "portfolio_value": float(acct.portfolio_value),
            "paper": _active.paper,
            "status": str(acct.status),
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}


def get_positions() -> List[Dict[str, Any]]:
    if not is_connected():
        return []
    try:
        positions = _active.client.get_all_positions()
        out = []
        for p in positions:
            out.append({
                "symbol": p.symbol,
                "qty": float(p.qty),
                "side": "long" if float(p.qty) > 0 else "short",
                "avg_entry": float(p.avg_entry_price),
                "current_price": float(p.current_price),
                "unrealized_pl": float(p.unrealized_pl),
                "unrealized_plpc": float(p.unrealized_plpc) * 100,
                "market_value": float(p.market_value),
            })
        return out
    except Exception:
        return []


def place_market_order(symbol: str, qty: float, side: str) -> Dict[str, Any]:
    """Place a market order. side = 'buy' or 'sell'."""
    if not is_connected():
        return {"ok": False, "error": "Not connected to broker"}
    try:
        order_side = OrderSide.BUY if side.lower() == "buy" else OrderSide.SELL
        req = MarketOrderRequest(
            symbol=symbol.upper(),
            qty=abs(qty),
            side=order_side,
            time_in_force=TimeInForce.DAY,
        )
        order = _active.client.submit_order(req)
        return {
            "ok": True,
            "id": str(order.id),
            "symbol": order.symbol,
            "side": side.lower(),
            "qty": float(order.qty),
            "status": str(order.status),
            "type": "market",
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}


def place_limit_order(symbol: str, qty: float, side: str, limit_price: float) -> Dict[str, Any]:
    if not is_connected():
        return {"ok": False, "error": "Not connected to broker"}
    try:
        order_side = OrderSide.BUY if side.lower() == "buy" else OrderSide.SELL
        req = LimitOrderRequest(
            symbol=symbol.upper(),
            qty=abs(qty),
            side=order_side,
            time_in_force=TimeInForce.DAY,
            limit_price=limit_price,
        )
        order = _active.client.submit_order(req)
        return {
            "ok": True,
            "id": str(order.id),
            "symbol": order.symbol,
            "side": side.lower(),
            "qty": float(order.qty),
            "limit_price": limit_price,
            "status": str(order.status),
            "type": "limit",
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}


def get_recent_orders(limit: int = 15) -> List[Dict[str, Any]]:
    if not is_connected():
        return []
    try:
        req = GetOrdersRequest(status=QueryOrderStatus.ALL, limit=limit)
        orders = _active.client.get_orders(req)
        out = []
        for o in orders:
            out.append({
                "id": str(o.id),
                "symbol": o.symbol,
                "side": str(o.side).lower(),
                "qty": float(o.qty) if o.qty else 0,
                "status": str(o.status),
                "type": str(o.type),
                "submitted": str(o.submitted_at)[:19] if o.submitted_at else "",
            })
        return out
    except Exception:
        return []
