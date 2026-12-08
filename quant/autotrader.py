"""
Auto-trade pipeline: take scan results → filter → size → bracket order.
Paper-first; respects risk_engine limits.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from quant.analysis import perform_sltp_analysis
from quant import trading as broker
from quant import risk_engine as risk


def process_signals_for_autotrade(
    results: List[Dict[str, Any]],
    max_new_trades: int = 2,
) -> List[Dict[str, Any]]:
    """
    From scan results, attempt auto trades on highest-score BUY signals.
    Returns list of action logs.
    """
    st = risk.get_state()
    if not st.auto_trade_enabled:
        return [{"action": "skip", "reason": "Auto-trade disabled"}]

    if not broker.is_connected():
        return [{"action": "skip", "reason": "Broker not connected"}]

    summary = broker.get_account_summary()
    if not summary.get("ok"):
        return [{"action": "skip", "reason": "Cannot read account"}]

    equity = float(summary["equity"])
    positions = broker.get_positions()
    cfg = st.config

    # Rank BUY signals by score
    candidates = [
        r for r in results
        if "error" not in r
        and r.get("algo_signal") == "BUY"
        and r.get("score", 0) >= cfg.min_score_to_trade
    ]
    candidates.sort(key=lambda x: x.get("score", 0), reverse=True)

    logs: List[Dict[str, Any]] = []
    placed = 0

    for r in candidates:
        if placed >= max_new_trades:
            break

        symbol = r["ticker"]
        price = float(r.get("current_price") or 0)
        score = int(r.get("score") or 0)

        gate = risk.can_open_trade(
            symbol=symbol,
            side="buy",
            score=score,
            price=price,
            open_positions=positions,
            equity=equity,
        )
        if not gate["ok"]:
            logs.append({"action": "reject", "symbol": symbol, "reason": gate["reason"]})
            risk.record_trade(symbol, "buy", 0, price, score=score, status="rejected", reason=gate["reason"])
            continue

        # Compute SL/TP via VaR helper
        sltp = perform_sltp_analysis([symbol], holding_days=10, position_type="long", reward_ratio=2.0)
        if not sltp or "Error" in sltp[0]:
            logs.append({"action": "reject", "symbol": symbol, "reason": "SL/TP calc failed"})
            continue

        stop = float(sltp[0]["Stop Loss Price"])
        target = float(sltp[0]["Target Price"])
        entry = float(sltp[0]["Entry Price"])

        qty = risk.position_size(equity, entry, stop, cfg)
        if qty < 1:
            logs.append({"action": "reject", "symbol": symbol, "reason": "Position size < 1"})
            continue

        # Place bracket order
        order = broker.place_bracket_order(symbol, qty, "buy", take_profit=target, stop_loss=stop)
        if order.get("ok"):
            placed += 1
            risk.record_trade(
                symbol, "buy", qty, entry,
                stop=stop, target=target, score=score,
                status="open", reason="auto",
            )
            logs.append({
                "action": "filled",
                "symbol": symbol,
                "qty": qty,
                "entry": entry,
                "stop": stop,
                "target": target,
                "score": score,
                "order_id": order.get("id"),
            })
            # Refresh positions snapshot
            positions = broker.get_positions()
        else:
            logs.append({
                "action": "error",
                "symbol": symbol,
                "reason": order.get("error") or order.get("bracket_error") or "order failed",
            })

    st.last_scan_ts = __import__("datetime").datetime.now().strftime("%H:%M:%S")
    return logs
