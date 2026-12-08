"""Helpers for app.py autonomy UI (keeps app.py smaller)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from dash import html

from quant.analysis import analyze_ticker, perform_sltp_analysis
from quant import trading as broker
from quant import risk_engine as risk
from quant.autotrader import process_signals_for_autotrade
from quant.trending import get_trending
from ui.theme import COLORS


def positions_ui() -> Any:
    if not broker.is_connected():
        return html.Div("Connect Alpaca to see positions",
                        style={"color": COLORS["text_muted"], "fontSize": "11px"})
    positions = broker.get_positions()
    if not positions:
        return html.Div("No open positions",
                        style={"color": COLORS["text_muted"], "fontSize": "11px"})
    return html.Div([
        html.Div([
            html.Span(p["symbol"], style={"fontWeight": "600", "marginRight": "6px"}),
            html.Span(f"{p['qty']:.2f}", style={"fontFamily": "var(--mono)", "marginRight": "6px"}),
            html.Span(
                f"${p['unrealized_pl']:+.2f} ({p['unrealized_plpc']:+.1f}%)",
                style={"fontFamily": "var(--mono)",
                       "color": COLORS["green"] if p["unrealized_pl"] >= 0 else COLORS["red"]},
            ),
        ], style={"marginBottom": "3px", "fontSize": "11px"})
        for p in positions
    ])


def manual_order(symbol: str, qty: float, side: str) -> Dict[str, Any]:
    """Risk-sized bracket buy when possible; otherwise market."""
    symbol = symbol.strip().upper()
    summary = broker.get_account_summary()
    equity = float(summary["equity"]) if summary.get("ok") else 0.0
    stop = target = None
    entry = 0.0

    if side == "buy" and equity > 0:
        try:
            sltp = perform_sltp_analysis([symbol], 10, "long", 2.0)
            if sltp and "Error" not in sltp[0]:
                stop = float(sltp[0]["Stop Loss Price"])
                target = float(sltp[0]["Target Price"])
                entry = float(sltp[0]["Entry Price"])
                sized = risk.position_size(equity, entry, stop)
                if sized > 0:
                    qty = float(sized)
        except Exception:
            pass

    if side == "buy" and stop and target:
        res = broker.place_bracket_order(symbol, qty, "buy", take_profit=target, stop_loss=stop)
    else:
        res = broker.place_market_order(symbol, qty, side)

    if res.get("ok"):
        risk.record_trade(
            symbol, side, float(res.get("qty") or qty), entry or 0.0,
            stop=stop, target=target, status="open", reason="manual",
        )
    return res


def run_auto_cycle(period: str = "1y") -> List[Dict[str, Any]]:
    st = risk.get_state()
    if not st.auto_trade_enabled:
        return [{"action": "skip", "reason": "auto off"}]
    if not broker.is_connected():
        return [{"action": "skip", "reason": "no broker"}]
    try:
        trending = get_trending(include_wsb=True, include_news=True, top_n=12)
        tickers = [t["ticker"] for t in trending] or ["AAPL", "MSFT", "NVDA"]
    except Exception:
        tickers = ["AAPL", "MSFT", "NVDA"]
    results = [analyze_ticker(t, period or "1y") for t in tickers[:10]]
    return process_signals_for_autotrade(results, max_new_trades=2)


def perf_text() -> str:
    p = risk.performance_summary()
    return (
        f"Trades {p['trades']} · Win {p['win_rate']}% · "
        f"PnL ${p['total_pnl']} · Open {p['open']}"
    )
