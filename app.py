"""
Million Dollar Algo — High-density quant terminal
Dark/light themes, Alpaca paper/live, trending, risk, auto-trade.
Collapsible sidebar sections + live activity feed. Real equity only.
"""
from __future__ import annotations

import threading
import time
from dataclasses import asdict
from datetime import datetime
from typing import Any, Dict, List
from zoneinfo import ZoneInfo

# Load .env early so DATABASE_URL is available before cache module initialises
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import dash
import json as _json
from dash import dcc, html, Input, Output, State, MATCH, ALL, no_update, callback_context, clientside_callback
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from quant.analysis import analyze_ticker, perform_sltp_analysis
from quant import trading as broker
from quant.trending import get_trending, fetch_news_headlines
from quant import risk_engine as risk
from quant.ui_bridge import manual_order, positions_ui, run_auto_cycle, perf_text
from quant import cache as db
from ui.theme import COLORS, CYBER_CSS, apply_theme

app = dash.Dash(__name__, suppress_callback_exceptions=True)
app.title = "Million Dollar Algo"
server = app.server

app.index_string = f"""
<!DOCTYPE html>
<html>
<head>
  {{%metas%}}
  <title>{{%title%}}</title>
  {{%favicon%}}
  {{%css%}}
  <style>{CYBER_CSS}</style>
</head>
<body class="theme-dark">
  {{%app_entry%}}
  <footer>
    {{%config%}}
    {{%scripts%}}
    {{%renderer%}}
  </footer>
</body>
</html>
"""

_AGENT_LOGS: List[Dict[str, str]] = []
_THEME = "dark"
_ET = ZoneInfo("America/New_York")
_mkt_cache: Dict[str, Any] = {}  # {open: bool, ts: float}


def _now() -> str:
    return datetime.now(_ET).strftime("%H:%M:%S")


def _market_open() -> bool:
    """Check NYSE market status via exchange_calendars; cache result for 60 s."""
    if time.time() - _mkt_cache.get("ts", 0) < 60:
        return _mkt_cache["open"]
    try:
        import exchange_calendars as xcals
        import pandas as pd
        cal = xcals.get_calendar("XNYS")
        is_open = bool(cal.is_open_on_minute(pd.Timestamp.now(tz="America/New_York")))
    except Exception:
        # Fallback: basic NYSE schedule (Mon–Fri 9:30–16:00 ET)
        et = datetime.now(_ET)
        wd, mins = et.weekday(), et.hour * 60 + et.minute
        is_open = wd < 5 and 570 <= mins <= 960
    _mkt_cache.update({"open": is_open, "ts": time.time()})
    return is_open


# ── Background scan state (thread-safe) ────────────────────────────────────────
_scan_lock = threading.Lock()
_scan_state: Dict[str, Any] = {
    "running": False, "done": False,
    "entries": [], "results": [], "banner": "",
}


def _bg_scan(tickers: list, period: str) -> None:
    """Run ticker analysis in a background thread; update _scan_state live."""
    global _scan_state
    n = len(tickers)
    with _scan_lock:
        _scan_state = {"running": True, "done": False, "entries": [], "results": [],
                       "banner": f"● SCANNING 0 / {n} tickers..."}
    for i, t in enumerate(tickers[:15], 1):
        r = analyze_ticker(t, period)
        with _scan_lock:
            if "error" not in r:
                sig = r.get("algo_signal", "NEUT")
                cls = "done" if sig == "BUY" else "err" if sig == "SELL" else "work"
                _push_log(f"SCAN {t} → {sig} score={r.get('score')} RSI={r.get('rsi')}",
                          sig.lower() if sig in ("BUY", "SELL") else "")
                _scan_state["entries"].append({
                    "tag": sig, "cls": cls,
                    "text": f"[{i}/{n}] {t} → score {r.get('score')}  RSI {r.get('rsi')}",
                    "time": _now(),
                })
            else:
                _push_log(f"SCAN {t} failed: {r.get('error')}", "sell")
                _scan_state["entries"].append({
                    "tag": "ERR", "cls": "err",
                    "text": f"[{i}/{n}] {t} → {r.get('error')}",
                    "time": _now(),
                })
            _scan_state["results"].append(r)
            _scan_state["banner"] = f"● SCANNING {i} / {n} tickers..."
    buy_c = sum(1 for r in _scan_state["results"] if r.get("algo_signal") == "BUY")
    sell_c = sum(1 for r in _scan_state["results"] if r.get("algo_signal") == "SELL")
    with _scan_lock:
        _scan_state["banner"] = (
            f"SCAN COMPLETE · {len(_scan_state['results'])} tickers · {buy_c} BUY · {sell_c} SELL"
        )
        _scan_state["running"] = False
        _scan_state["done"] = True


def _journal_to_json() -> list:
    """Serialize Python risk journal to a plain list of dicts for localStorage."""
    return [asdict(e) for e in risk.get_state().journal]


def _push_log(msg: str, side: str = "") -> None:
    global _AGENT_LOGS
    _AGENT_LOGS.insert(0, {"time": _now(), "msg": msg, "side": side})
    _AGENT_LOGS = _AGENT_LOGS[:50]


def _tape_children():
    return [
        html.Div([
            html.Span(row["time"], className="time"),
            html.Span(row["msg"], className="msg"),
            html.Span((row["side"] or "").upper(), className=f"side {row['side']}"),
        ], className="q-tape-row")
        for row in _AGENT_LOGS[:30]
    ]


def _src_abbrev(s: str) -> str:
    return {"reddit/wsb": "WSB", "news": "NEWS", "stocktwits": "ST", "finnhub": "FH"}.get(s, s.upper()[:3])


def _trending_rows(items: list) -> list:
    """Render trending tickers with source badges and +WL add buttons."""
    rows = []
    for i, it in enumerate(items[:15], 1):
        ticker = it["ticker"]
        sent = it.get("sentiment_label", "neutral")
        color = "var(--green)" if sent == "bullish" else "var(--red)" if sent == "bearish" else "var(--text-dim)"
        srcs = it.get("sources", [it.get("source", "")])
        if isinstance(srcs, str):
            srcs = [srcs]
        badge = " ".join(_src_abbrev(s) for s in srcs if s)
        rows.append(html.Div([
            html.Div([
                html.Span(f"{i:02d}", style={"color": "var(--text-muted)", "width": "20px",
                                             "display": "inline-block", "fontFamily": "var(--mono)", "fontSize": "10px"}),
                html.Span(ticker, style={"fontWeight": "600", "width": "50px", "display": "inline-block",
                                         "fontFamily": "var(--mono)", "color": "var(--text)"}),
                html.Span(str(it.get("buzz", 0)), style={"fontFamily": "var(--mono)", "width": "30px",
                                                          "display": "inline-block", "color": "var(--cyan)", "fontSize": "10px"}),
                html.Span(sent[:4].upper(), style={"color": color, "fontSize": "9px", "fontFamily": "var(--mono)",
                                                    "width": "30px", "display": "inline-block"}),
                html.Span(badge, style={"color": "var(--text-muted)", "fontSize": "9px"}),
            ], className="q-trend-info"),
            html.Button("+WL", id={"type": "wl-add-btn", "index": ticker},
                        className="q-wl-add", n_clicks=0, title=f"Add {ticker} to watchlist"),
        ], className="q-trend-row"))
    return rows


def _news_rows(articles: list) -> list:
    """Render CNBC news headlines with ticker chips that add to watchlist."""
    rows = []
    for i, a in enumerate(articles[:20]):
        chips = [
            html.Button(f"+ {t}",
                        id={"type": "wl-add-btn", "index": f"n{i}:{t}"},
                        className="q-news-chip", n_clicks=0, title=f"Add {t} to watchlist")
            for t in a.get("tickers", [])[:5]
        ]
        rows.append(html.Div([
            html.Div(a.get("title", "")[:130], className="q-news-title"),
            html.Div(chips, className="q-news-tickers") if chips else None,
            html.Span(a.get("source", ""), className="q-src-badge"),
        ], className="q-news-item"))
    return rows


def _coll(title: str, body, section_id: str, collapsed: bool = False):
    """Collapsible sidebar block — MATCH pattern keeps state across Dash re-renders."""
    cls = "q-coll collapsed" if collapsed else "q-coll"
    return html.Div([
        html.Button(
            [title, html.Span("▾", className="chev")],
            id={"type": "coll-btn", "index": section_id},
            className="q-coll-head",
            n_clicks=0,
        ),
        html.Div(body, className="q-coll-body"),
    ], className=cls, id={"type": "coll-wrap", "index": section_id})


def build_price_chart(result: Dict[str, Any]) -> go.Figure:
    data = result.get("data")
    if data is None or getattr(data, "empty", True):
        fig = go.Figure()
        fig.update_layout(template="plotly_dark" if _THEME == "dark" else "plotly_white",
                          paper_bgcolor=COLORS["surface2"], plot_bgcolor=COLORS["surface2"],
                          height=300, margin=dict(l=40, r=16, t=28, b=24))
        return fig
    close = data["Close"].squeeze()
    ema = close.ewm(span=50, adjust=False).mean()
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[0.72, 0.28], vertical_spacing=0.03)
    fig.add_trace(go.Candlestick(
        x=data.index, open=data["Open"], high=data["High"],
        low=data["Low"], close=data["Close"],
        increasing_line_color=COLORS["green"], decreasing_line_color=COLORS["red"],
        increasing_fillcolor=COLORS["green"], decreasing_fillcolor=COLORS["red"],
        name="Price",
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=data.index, y=ema, mode="lines",
        line=dict(color=COLORS["cyan"], width=1.2), name="EMA-50"
    ), row=1, col=1)
    colors = [COLORS["green"] if c >= o else COLORS["red"]
              for o, c in zip(data["Open"], data["Close"])]
    fig.add_trace(go.Bar(
        x=data.index, y=data["Volume"], marker_color=colors, opacity=0.55, name="Vol"
    ), row=2, col=1)
    fig.update_layout(
        template="plotly_dark" if _THEME == "dark" else "plotly_white",
        paper_bgcolor=COLORS["surface2"], plot_bgcolor=COLORS["surface2"], height=300,
        margin=dict(l=40, r=16, t=28, b=24), showlegend=False,
        xaxis_rangeslider_visible=False,
        font=dict(family="JetBrains Mono, monospace", size=10, color=COLORS["text_dim"]),
        title=dict(
            text=f"{result['ticker']}  ·  {result.get('algo_signal', '—')}  ·  score {result.get('score', '—')}",
            font=dict(size=12, color=COLORS["text"]), x=0.02, y=0.98),
    )
    fig.update_xaxes(gridcolor=COLORS["border"], showgrid=True)
    fig.update_yaxes(gridcolor=COLORS["border"], showgrid=True)
    return fig


def build_heatmap(results: List[Dict[str, Any]]) -> go.Figure:
    valid = [r for r in results if "error" not in r]
    if not valid:
        fig = go.Figure()
        fig.update_layout(template="plotly_dark" if _THEME == "dark" else "plotly_white",
                          paper_bgcolor=COLORS["surface2"], plot_bgcolor=COLORS["surface2"],
                          height=140, margin=dict(l=8, r=8, t=8, b=8))
        return fig
    ranked = sorted(valid, key=lambda x: x.get("score", 0))
    syms = [r["ticker"] for r in ranked]
    scores = [r.get("score", 0) for r in ranked]
    colors = [
        COLORS["green"] if s >= 65 else COLORS["red"] if s <= 40 else COLORS["yellow"]
        for s in scores
    ]
    fig = go.Figure(go.Bar(
        x=scores, y=syms, orientation="h",
        marker_color=colors, text=scores, textposition="inside",
        insidetextanchor="middle", textfont=dict(size=10, color=COLORS["bg"]),
    ))
    fig.update_layout(
        template="plotly_dark" if _THEME == "dark" else "plotly_white",
        paper_bgcolor=COLORS["surface2"], plot_bgcolor=COLORS["surface2"],
        height=max(140, 28 * len(syms)),
        margin=dict(l=50, r=12, t=8, b=8), showlegend=False,
        xaxis=dict(range=[0, 100], gridcolor=COLORS["border"], title="Score"),
        yaxis=dict(gridcolor=COLORS["border"]),
        font=dict(family="JetBrains Mono, monospace", size=10, color=COLORS["text_dim"]),
    )
    return fig


def header_bar():
    return html.Div([
        html.Div([
            html.Div(className="q-brand-dot"),
            html.Span("MILLION DOLLAR ALGO"),
            html.Span("// QUANT TERMINAL",
                      style={"color": "var(--text-muted)", "fontWeight": "400", "marginLeft": "8px"}),
        ], className="q-brand"),
        html.Div([
            html.Button("DARK", id="btn-theme", className="q-theme-btn", n_clicks=0),
            html.Div(id="broker-pill", className="q-status-pill", children="Broker: offline"),
            html.Div([
                html.Div(id="market-dot", className="q-status-dot open"),
                html.Span(id="market-label", children="Market status"),
            ], className="q-status-pill"),
            html.Div(id="clock", className="q-status-pill"),
        ], className="q-header-right"),
    ], className="q-header")


def left_panel():
    return html.Div([
        html.Div("WALLET / BROKER", className="q-panel-header"),

        # Always-visible wallet display
        html.Div([
            html.Div("EQUITY", className="q-wallet-label"),
            html.Div(id="wallet-value", children="—", className="q-wallet-value"),
            html.Div(id="wallet-delta", children="Connect broker", className="q-wallet-delta"),
        ], className="q-wallet", style={"padding": "10px 12px", "borderBottom": "1px solid var(--border)"}),

        _coll("ALPACA CONNECT", [
            dcc.Input(id="alpaca-key", className="q-input", type="password",
                      placeholder="API Key", style={"marginBottom": "4px"}),
            dcc.Input(id="alpaca-secret", className="q-input", type="password",
                      placeholder="Secret Key", style={"marginBottom": "4px"}),
            dcc.Dropdown(
                id="alpaca-mode",
                options=[{"label": "Paper", "value": "paper"},
                         {"label": "Live", "value": "live"}],
                value="paper", clearable=False,
                style={"marginBottom": "6px", "fontSize": "12px"},
            ),
            html.Button("CONNECT", id="btn-connect", className="q-btn primary",
                        style={"width": "100%", "marginBottom": "8px"}),
            html.Div(id="connect-status", className="q-hint"),
        ], section_id="alpaca"),

        _coll("TRENDING", [
            html.Button("REFRESH TRENDING", id="btn-trending", className="q-btn",
                        style={"width": "100%", "marginBottom": "4px"}),
            html.Button("SCAN TRENDING", id="btn-scan-trending", className="q-btn primary",
                        style={"width": "100%", "marginBottom": "6px"}),
            html.Div(id="trending-list", style={"maxHeight": "160px", "overflowY": "auto"}),
        ], section_id="trending"),

        _coll("WATCHLIST", [
            html.Div([
                dcc.Input(id="wl-input", className="q-input", placeholder="Add ticker...",
                          style={"flex": 1, "marginRight": "4px", "fontSize": "11px"}),
                html.Button("+", id="btn-wl-add-manual", className="q-btn",
                            style={"padding": "6px 10px", "flexShrink": 0}, n_clicks=0),
            ], style={"display": "flex", "marginBottom": "6px"}),
            html.Div(id="watchlist-display"),
        ], section_id="watchlist"),

        _coll("SCANNER", [
            dcc.Input(id="ticker-input", className="q-input",
                      placeholder="AAPL, MSFT, NVDA...",
                      value="AAPL, MSFT, NVDA, TSLA, META, AMD, GOOGL",
                      style={"marginBottom": "6px"}),
            dcc.Dropdown(
                id="period-select",
                options=[{"label": p, "value": p} for p in ["3mo", "6mo", "1y", "2y"]],
                value="1y", clearable=False,
                style={"marginBottom": "6px", "fontSize": "12px"},
            ),
            html.Button("RUN SCAN", id="run-scan", className="q-btn primary",
                        style={"width": "100%"}),
        ], section_id="scanner"),

        _coll("LIVE METRICS", [
            html.Div(id="metrics-grid", className="q-metrics"),
        ], section_id="metrics"),

        _coll("SCORE LADDER", [
            html.Div(id="score-ladder", className="q-ladder"),
        ], section_id="ladder"),
    ], className="q-panel")


def center_panel():
    return html.Div([
        html.Div([
            html.Div([
                html.Div("PRICE / VOLUME", className="q-panel-header"),
                html.Div(dcc.Graph(id="main-chart", config={"displayModeBar": False}),
                         className="q-panel-body", style={"padding": "4px"}),
            ], className="q-panel"),
            html.Div([
                html.Div("SCORE HEATMAP", className="q-panel-header"),
                html.Div(dcc.Graph(id="heatmap", config={"displayModeBar": False}),
                         className="q-panel-body", style={"padding": "4px"}),
                html.Div(id="signal-detail", className="q-panel-body"),
            ], className="q-panel"),
        ], className="q-center-top"),
        html.Div([
            html.Div("MULTI-TICKER OVERVIEW", className="q-panel-header"),
            html.Div(id="overview-table", className="q-panel-body"),
        ], className="q-panel", style={"height": "160px"}),
    ], className="q-center")


def right_panel():
    return html.Div([
        _coll("NEWS FEED", [
            html.Div(id="news-feed-display",
                     style={"maxHeight": "280px", "overflowY": "auto", "fontSize": "11px"}),
        ], section_id="news", collapsed=True),

        _coll("LIVE ACTIVITY", [
            html.Div(id="activity-feed", className="q-activity"),
        ], section_id="activity"),

        _coll("ORDER ENTRY", [
            dcc.Input(id="order-symbol", className="q-input", placeholder="Symbol",
                      style={"marginBottom": "4px"}),
            dcc.Input(id="order-qty", className="q-input", type="number",
                      placeholder="Qty (auto-sized if blank)", value=1, style={"marginBottom": "4px"}),
            html.Div([
                html.Button("BUY + SL/TP", id="btn-buy", className="q-btn primary",
                            style={"flex": 1, "marginRight": "4px"}),
                html.Button("SELL", id="btn-sell", className="q-btn danger", style={"flex": 1}),
            ], style={"display": "flex", "marginBottom": "6px"}),
            html.Div(id="order-result", className="q-hint"),
        ], section_id="orders"),

        _coll("POSITIONS", [
            html.Div(id="positions-panel"),
        ], section_id="positions"),

        _coll("AUTO-TRADE / RISK", [
            html.Button("AUTO OFF", id="btn-auto-toggle", className="q-btn danger",
                        style={"width": "100%", "marginBottom": "8px"}, n_clicks=0),
            html.Div(id="auto-status", className="q-hint",
                     children="Auto-trade: OFF · paper recommended"),
            html.Div("Risk % / trade", className="q-section"),
            dcc.Input(id="risk-pct", className="q-input", type="number", value=1.0, step=0.25,
                      style={"marginBottom": "4px"}),
            html.Div("Min score to trade", className="q-section"),
            dcc.Input(id="min-score", className="q-input", type="number", value=68, step=1,
                      style={"marginBottom": "4px"}),
            html.Div("Max open positions", className="q-section"),
            dcc.Input(id="max-pos", className="q-input", type="number", value=5, step=1,
                      style={"marginBottom": "8px"}),
            html.Div("PAPER PERFORMANCE", className="q-section"),
            html.Div(id="perf-panel", style={"fontFamily": "var(--mono)", "fontSize": "11px",
                                              "color": "var(--text-dim)"}),
        ], section_id="auto"),

        _coll("AGENT / TRADE TAPE", [
            html.Div(id="trade-tape", className="q-tape"),
        ], section_id="tape"),

        _coll("RISK / SL-TP", [
            html.Div(id="risk-panel"),
        ], section_id="risk", collapsed=True),

        _coll("ACTIONS", [
            html.Button("REFRESH ACCOUNT", id="btn-refresh-acct", className="q-btn",
                        style={"width": "100%", "marginBottom": "4px"}),
            html.Button("CLEAR LOGS", id="clear-logs", className="q-btn danger",
                        style={"width": "100%"}),
        ], section_id="actions", collapsed=True),
    ], className="q-panel")


def footer_bar():
    return html.Div([
        html.Span("MDA v0.5  ·  RESEARCH / PAPER / LIVE / AUTO"),
        html.Span(id="footer-status", children="Ready"),
        html.Span("Not financial advice · Trade at your own risk"),
    ], className="q-footer")


app.layout = html.Div([
    header_bar(),
    # Activity banner — full-width band between header and main grid
    html.Div(id="activity-banner", className="q-activity-banner"),
    html.Div([left_panel(), center_panel(), right_panel()], className="q-main"),
    footer_bar(),
    # ── Ticker detail drawer (slide-in overlay) ────────────────────────────
    html.Div([
        html.Div([
            html.Div([
                html.Span(id="drawer-ticker", style={"fontFamily": "var(--mono)", "fontWeight": "700",
                                                      "fontSize": "16px", "color": "var(--cyan)"}),
                html.Span(id="drawer-price", style={"fontFamily": "var(--mono)", "fontSize": "14px",
                                                     "marginLeft": "12px", "color": "var(--text)"}),
                html.Span(id="drawer-change", style={"fontFamily": "var(--mono)", "fontSize": "12px",
                                                      "marginLeft": "8px"}),
                html.Button("✕", id="btn-drawer-close", className="q-btn",
                            style={"marginLeft": "auto", "padding": "2px 8px", "fontSize": "14px"},
                            n_clicks=0),
            ], style={"display": "flex", "alignItems": "center", "marginBottom": "10px"}),
            dcc.Graph(id="drawer-chart", config={"displayModeBar": False},
                      style={"height": "180px", "marginBottom": "8px"}),
            html.Div(id="drawer-stats", style={"fontSize": "11px"}),
            html.Hr(style={"borderColor": "var(--border)", "margin": "10px 0"}),
            html.Div([
                html.Span("Alert when price goes", style={"fontSize": "11px", "color": "var(--text-dim)"}),
                dcc.Input(id="alert-price-input", type="number", placeholder="target $",
                          className="q-input", style={"width": "90px", "margin": "0 6px", "fontSize": "11px"}),
                dcc.Dropdown(id="alert-type-select",
                             options=[{"label": "above ↑", "value": "above"},
                                      {"label": "below ↓", "value": "below"}],
                             value="above", clearable=False,
                             style={"width": "100px", "fontSize": "11px", "display": "inline-block"}),
                html.Button("Set Alert", id="btn-set-alert", className="q-btn",
                            style={"marginLeft": "6px", "fontSize": "11px"}, n_clicks=0),
            ], style={"display": "flex", "alignItems": "center", "flexWrap": "wrap", "gap": "4px"}),
            html.Div(id="drawer-alerts", style={"marginTop": "8px", "fontSize": "10px"}),
        ], className="q-drawer-inner"),
    ], id="ticker-drawer", className="q-drawer q-drawer-hidden"),
    # Intervals
    dcc.Interval(id="tick", interval=3000, n_intervals=0),
    dcc.Interval(id="auto-tick", interval=15 * 60 * 1000, n_intervals=0),
    dcc.Interval(id="init-tick", interval=200, max_intervals=1, n_intervals=0),
    dcc.Interval(id="news-tick", interval=5 * 60 * 1000, n_intervals=0),
    dcc.Interval(id="quotes-tick", interval=15 * 1000, n_intervals=0),
    # Stores — memory
    dcc.Store(id="scan-store"),
    dcc.Store(id="selected-ticker"),
    dcc.Store(id="broker-store"),
    dcc.Store(id="trending-store"),
    dcc.Store(id="theme-store", data="dark"),
    dcc.Store(id="activity-store", data={"banner": "", "entries": []}),
    dcc.Store(id="news-store", data=[]),
    dcc.Store(id="wl-pending", data=None),
    dcc.Store(id="drawer-ticker-store", data=None),
    # Stores — persisted in browser localStorage
    dcc.Store(id="settings-store", storage_type="local"),
    dcc.Store(id="journal-store", storage_type="local", data=[]),
    dcc.Store(id="watchlist-store", storage_type="local", data=[]),
], className="q-shell", id="shell")


# ── Collapsible toggle — MATCH keeps state across Dash re-renders ──────────────
clientside_callback(
    """
    function(n, cls) {
        if (!n || !cls) return window.dash_clientside.no_update;
        return cls.includes('collapsed')
            ? cls.replace(/\\bcollapsed\\b/g, '').trim()
            : cls + ' collapsed';
    }
    """,
    Output({"type": "coll-wrap", "index": MATCH}, "className"),
    Input({"type": "coll-btn", "index": MATCH}, "n_clicks"),
    State({"type": "coll-wrap", "index": MATCH}, "className"),
    prevent_initial_call=True,
)

# ── Theme ──────────────────────────────────────────────────────────────────────
clientside_callback(
    """
    function(theme) {
        const body = document.body;
        if (!body) return window.dash_clientside.no_update;
        body.classList.remove('theme-dark', 'theme-light');
        body.classList.add(theme === 'light' ? 'theme-light' : 'theme-dark');
        return theme === 'light' ? 'LIGHT' : 'DARK';
    }
    """,
    Output("btn-theme", "children"),
    Input("theme-store", "data"),
)


@app.callback(
    Output("theme-store", "data"),
    Input("btn-theme", "n_clicks"),
    State("theme-store", "data"),
    prevent_initial_call=True,
)
def toggle_theme(n, current):
    global _THEME
    nxt = "light" if (current or "dark") == "dark" else "dark"
    _THEME = nxt
    apply_theme(nxt)
    return nxt


@app.callback(
    Output("clock", "children"),
    Output("market-label", "children"),
    Output("market-dot", "className"),
    Input("tick", "n_intervals"),
)
def update_clock(_):
    label = datetime.now(_ET).strftime("%H:%M:%S ET")
    if _market_open():
        return label, "Market open", "q-status-dot open"
    return label, "Market closed", "q-status-dot closed"


@app.callback(
    Output("wallet-value", "children"),
    Output("wallet-delta", "children"),
    Output("broker-pill", "children"),
    Input("tick", "n_intervals"),
    Input("broker-store", "data"),
)
def tick_wallet(n, broker_data):
    if broker.is_connected():
        summary = broker.get_account_summary()
        if summary.get("ok"):
            eq = summary["equity"]
            mode = "PAPER" if summary.get("paper") else "LIVE"
            return (f"${eq:,.2f}",
                    f"Cash ${summary['cash']:,.2f}  ·  BP ${summary['buying_power']:,.2f}",
                    f"Broker: Alpaca {mode}")
    return "—", "Connect Alpaca for live equity", "Broker: offline"


@app.callback(
    Output("broker-store", "data"),
    Output("connect-status", "children"),
    Output("trade-tape", "children", allow_duplicate=True),
    Input("btn-connect", "n_clicks"),
    State("alpaca-key", "value"),
    State("alpaca-secret", "value"),
    State("alpaca-mode", "value"),
    prevent_initial_call=True,
)
def connect_broker(n, key, secret, mode):
    if not key or not secret:
        return no_update, "Enter API key + secret", no_update
    paper = (mode or "paper") == "paper"
    res = broker.connect_alpaca(key.strip(), secret.strip(), paper=paper)
    if res.get("ok"):
        _push_log(f"Connected {res['broker']}  equity=${res['equity']:,.2f}", "buy")
        return res, f"Connected · {res['broker']} · ${res['equity']:,.2f}", _tape_children()
    _push_log(f"Connect failed: {res.get('error')}", "sell")
    return None, f"Error: {res.get('error')}", _tape_children()


@app.callback(
    Output("trending-store", "data"),
    Output("trending-list", "children"),
    Output("trade-tape", "children", allow_duplicate=True),
    Input("btn-trending", "n_clicks"),
    prevent_initial_call="initial_duplicate",
)
def refresh_trending(n):
    try:
        items = get_trending(include_wsb=True, include_news=True, top_n=18)
    except Exception as e:
        _push_log(f"Trending error: {e}", "sell")
        return [], html.Div("Failed to load trending", style={"color": "var(--red)"}), _tape_children()

    if not items:
        return [], html.Div("No trending data", className="q-hint"), _tape_children()

    _push_log(f"Trending refreshed · {len(items)} tickers", "")
    return items, html.Div(_trending_rows(items)), _tape_children()


# ── News feed ──────────────────────────────────────────────────────────────────
@app.callback(
    Output("news-store", "data"),
    Input("news-tick", "n_intervals"),
)
def refresh_news(n):
    try:
        articles = fetch_news_headlines(25)
        return articles
    except Exception:
        return []


@app.callback(
    Output("news-feed-display", "children"),
    Input("news-store", "data"),
)
def render_news_feed(articles):
    if not articles:
        return html.Div("Loading news...", className="q-hint")
    return html.Div(_news_rows(articles))


# ── Watchlist ──────────────────────────────────────────────────────────────────
@app.callback(
    Output("wl-pending", "data"),
    Input({"type": "wl-add-btn", "index": ALL}, "n_clicks"),
    Input("btn-wl-add-manual", "n_clicks"),
    State("wl-input", "value"),
    prevent_initial_call=True,
)
def queue_watchlist_add(all_clicks, manual_n, manual_val):
    ctx = callback_context
    if not ctx.triggered:
        return no_update
    prop = ctx.triggered[0]["prop_id"]
    val = ctx.triggered[0]["value"]
    if not val:
        return no_update
    if "btn-wl-add-manual" in prop:
        ticker = (manual_val or "").strip().upper()
    else:
        raw = _json.loads(prop.split(".")[0]).get("index", "")
        ticker = raw.split(":")[-1] if ":" in raw else raw
        ticker = ticker.upper().strip()
    if not ticker or len(ticker) > 5:
        return no_update
    return ticker


@app.callback(
    Output("watchlist-store", "data"),
    Output("wl-input", "value"),
    Input("wl-pending", "data"),
    State("watchlist-store", "data"),
    prevent_initial_call=True,
)
def update_watchlist(pending, current):
    if not pending:
        return no_update, no_update
    tickers = list(current or [])
    if pending not in tickers:
        tickers.append(pending)
    return tickers, ""


@app.callback(
    Output("watchlist-display", "children"),
    Input("watchlist-store", "data"),
    Input("quotes-tick", "n_intervals"),
)
def render_watchlist(tickers, _n):
    if not tickers:
        return html.Div("No tickers yet", className="q-hint",
                        style={"fontSize": "10px", "padding": "4px 0"})
    # Fetch live quotes for all tickers at once
    quotes: Dict[str, Any] = {}
    try:
        import yfinance as yf
        data = yf.download(tickers, period="2d", interval="1d",
                           progress=False, threads=True, auto_adjust=True)
        close = data.get("Close") if hasattr(data, "get") else data["Close"]
        for t in tickers:
            try:
                col = close[t] if t in close.columns else close
                prev, last = float(col.iloc[-2]), float(col.iloc[-1])
                chg = (last - prev) / prev * 100
                quotes[t] = (last, chg)
            except Exception:
                quotes[t] = (None, None)
    except Exception:
        pass

    rows = []
    for t in tickers:
        price, chg = quotes.get(t, (None, None))
        if price is not None:
            price_str = f"${price:,.2f}"
            chg_str = f"{chg:+.2f}%"
            chg_color = "var(--green)" if chg >= 0 else "var(--red)"
        else:
            price_str, chg_str, chg_color = "—", "", "var(--text-dim)"
        rows.append(html.Div([
            html.Span(t, className="q-wl-ticker"),
            html.Div([
                html.Span(price_str, style={"fontFamily": "var(--mono)", "fontSize": "11px",
                                            "color": "var(--text)", "marginRight": "4px"}),
                html.Span(chg_str, style={"fontFamily": "var(--mono)", "fontSize": "10px",
                                          "color": chg_color}),
            ], style={"flex": "1", "textAlign": "right"}),
            html.Div([
                html.Button("⤢", id={"type": "wl-detail-btn", "index": t},
                            className="q-wl-btn", n_clicks=0, title=f"Detail {t}"),
                html.Button("→", id={"type": "wl-select-btn", "index": t},
                            className="q-wl-btn", n_clicks=0, title=f"Load {t}"),
                html.Button("✕", id={"type": "wl-remove-btn", "index": t},
                            className="q-wl-btn", n_clicks=0, title=f"Remove {t}"),
            ], className="q-wl-actions"),
        ], className="q-wl-item"))
    return rows


@app.callback(
    Output("ticker-input", "value", allow_duplicate=True),
    Input({"type": "wl-select-btn", "index": ALL}, "n_clicks"),
    prevent_initial_call=True,
)
def select_from_watchlist(clicks):
    ctx = callback_context
    if not ctx.triggered or not any(clicks):
        return no_update
    prop = ctx.triggered[0]["prop_id"]
    val = ctx.triggered[0]["value"]
    if not val:
        return no_update
    ticker = _json.loads(prop.split(".")[0]).get("index", "")
    return ticker.upper() if ticker else no_update


@app.callback(
    Output("watchlist-store", "data", allow_duplicate=True),
    Input({"type": "wl-remove-btn", "index": ALL}, "n_clicks"),
    State("watchlist-store", "data"),
    prevent_initial_call=True,
)
def remove_from_watchlist(clicks, current):
    ctx = callback_context
    if not ctx.triggered or not any(clicks):
        return no_update
    prop = ctx.triggered[0]["prop_id"]
    val = ctx.triggered[0]["value"]
    if not val:
        return no_update
    ticker = _json.loads(prop.split(".")[0]).get("index", "").upper()
    tickers = [t for t in (current or []) if t != ticker]
    return tickers


# ── Ticker detail drawer ───────────────────────────────────────────────────────
@app.callback(
    Output("drawer-ticker-store", "data"),
    Input({"type": "wl-detail-btn", "index": ALL}, "n_clicks"),
    prevent_initial_call=True,
)
def open_drawer(clicks):
    ctx = callback_context
    if not ctx.triggered or not any(clicks):
        return no_update
    prop = ctx.triggered[0]["prop_id"]
    if not ctx.triggered[0]["value"]:
        return no_update
    return _json.loads(prop.split(".")[0]).get("index", "").upper() or no_update


@app.callback(
    Output("ticker-drawer", "className"),
    Output("drawer-ticker", "children"),
    Output("drawer-price", "children"),
    Output("drawer-change", "children"),
    Output("drawer-change", "style"),
    Output("drawer-chart", "figure"),
    Output("drawer-stats", "children"),
    Output("drawer-alerts", "children"),
    Input("drawer-ticker-store", "data"),
    Input("btn-drawer-close", "n_clicks"),
    prevent_initial_call=True,
)
def render_drawer(ticker, close_n):
    ctx = callback_context
    triggered = ctx.triggered[0]["prop_id"] if ctx.triggered else ""
    hidden_cls = "q-drawer q-drawer-hidden"
    visible_cls = "q-drawer"

    if "btn-drawer-close" in triggered or not ticker:
        return hidden_cls, no_update, no_update, no_update, no_update, no_update, no_update, no_update

    # Fetch info from cache → fallback yfinance
    info = db.get_ticker_info(ticker)
    if not info:
        try:
            import yfinance as yf
            raw = yf.Ticker(ticker).info
            db.save_ticker_info(ticker, raw)
            info = db.get_ticker_info(ticker)
            if not info:
                info = {"ticker": ticker}
        except Exception:
            info = {"ticker": ticker}

    # Fetch OHLCV for mini chart
    bars = db.get_ohlcv(ticker, "1mo")
    fig = go.Figure()
    if not bars:
        try:
            import yfinance as yf
            df = yf.download(ticker, period="1mo", interval="1d",
                             progress=False, auto_adjust=True)
            if not df.empty:
                db.save_ohlcv(ticker, "1mo", df)
                bars = db.get_ohlcv(ticker, "1mo")
        except Exception:
            pass
    if bars:
        dates = [b["bar_date"] for b in bars]
        closes = [float(b["close"]) for b in bars]
        color = "var(--green)" if closes[-1] >= closes[0] else "var(--red)"
        fig.add_trace(go.Scatter(x=dates, y=closes, mode="lines",
                                 line={"color": color, "width": 1.5},
                                 fill="tozeroy",
                                 fillcolor="rgba(0,229,255,0.07)" if color == "var(--green)" else "rgba(255,59,48,0.07)"))
        price = closes[-1]
        chg = (closes[-1] - closes[0]) / closes[0] * 100
    else:
        price, chg = None, None

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        xaxis={"showgrid": False, "showticklabels": False, "zeroline": False},
        yaxis={"showgrid": False, "showticklabels": True, "zeroline": False,
               "tickfont": {"size": 9}, "tickprefix": "$"},
        showlegend=False,
    )

    price_str = f"${price:,.2f}" if price else "—"
    chg_str = f"{chg:+.2f}%" if chg is not None else ""
    chg_style = {"color": "var(--green)" if (chg or 0) >= 0 else "var(--red)",
                 "fontFamily": "var(--mono)", "fontSize": "12px", "marginLeft": "8px"}

    # Stats grid
    def _stat(label, val):
        return html.Div([
            html.Span(label, style={"color": "var(--text-dim)", "marginRight": "4px"}),
            html.Span(str(val) if val else "—", style={"color": "var(--text)", "fontFamily": "var(--mono)"}),
        ], style={"marginBottom": "3px"})

    pe = info.get("pe_ratio")
    stats = html.Div([
        html.Div([
            _stat("Sector", info.get("sector")),
            _stat("P/E", f"{pe:.1f}" if pe else None),
            _stat("EPS", info.get("eps")),
            _stat("Beta", info.get("beta")),
        ], style={"flex": 1}),
        html.Div([
            _stat("52W H", f"${info.get('week52_high', 0):,.2f}" if info.get("week52_high") else None),
            _stat("52W L", f"${info.get('week52_low', 0):,.2f}" if info.get("week52_low") else None),
            _stat("Rating", (info.get("analyst_rating") or "").upper()),
            _stat("Target", f"${info.get('target_price', 0):,.2f}" if info.get("target_price") else None),
        ], style={"flex": 1}),
    ], style={"display": "flex", "gap": "8px"})

    # Active alerts
    alerts = db.get_alerts(ticker)
    alert_rows = []
    for a in alerts:
        if not a.get("triggered"):
            alert_rows.append(html.Div([
                html.Span(f"{a['alert_type'].upper()} ${float(a['target_price']):,.2f}",
                          style={"color": "var(--cyan)", "fontFamily": "var(--mono)"}),
                html.Button("✕", id={"type": "del-alert-btn", "index": str(a["id"])},
                            className="q-wl-btn", n_clicks=0,
                            style={"marginLeft": "6px", "fontSize": "10px"}),
            ], style={"marginBottom": "3px"}))
    alerts_div = html.Div(alert_rows) if alert_rows else html.Div("No active alerts",
                          style={"color": "var(--text-dim)", "fontSize": "10px"})

    return visible_cls, ticker, price_str, chg_str, chg_style, fig, stats, alerts_div


# ── Price alerts ───────────────────────────────────────────────────────────────
@app.callback(
    Output("drawer-alerts", "children", allow_duplicate=True),
    Input("btn-set-alert", "n_clicks"),
    State("drawer-ticker-store", "data"),
    State("alert-price-input", "value"),
    State("alert-type-select", "value"),
    prevent_initial_call=True,
)
def set_alert(n, ticker, price, atype):
    if not n or not ticker or price is None:
        return no_update
    db.save_alert(ticker, atype or "above", float(price))
    # Re-render alert list
    alerts = db.get_alerts(ticker)
    rows = []
    for a in alerts:
        if not a.get("triggered"):
            rows.append(html.Div([
                html.Span(f"{a['alert_type'].upper()} ${float(a['target_price']):,.2f}",
                          style={"color": "var(--cyan)", "fontFamily": "var(--mono)"}),
                html.Button("✕", id={"type": "del-alert-btn", "index": str(a["id"])},
                            className="q-wl-btn", n_clicks=0,
                            style={"marginLeft": "6px", "fontSize": "10px"}),
            ], style={"marginBottom": "3px"}))
    return html.Div(rows) if rows else html.Div("No active alerts",
                    style={"color": "var(--text-dim)", "fontSize": "10px"})


@app.callback(
    Output("drawer-alerts", "children", allow_duplicate=True),
    Input({"type": "del-alert-btn", "index": ALL}, "n_clicks"),
    State("drawer-ticker-store", "data"),
    prevent_initial_call=True,
)
def delete_alert_cb(clicks, ticker):
    ctx = callback_context
    if not ctx.triggered or not any(clicks):
        return no_update
    prop = ctx.triggered[0]["prop_id"]
    if not ctx.triggered[0]["value"]:
        return no_update
    alert_id = int(_json.loads(prop.split(".")[0]).get("index", 0))
    db.delete_alert(alert_id)
    alerts = db.get_alerts(ticker or "")
    rows = []
    for a in alerts:
        if not a.get("triggered"):
            rows.append(html.Div([
                html.Span(f"{a['alert_type'].upper()} ${float(a['target_price']):,.2f}",
                          style={"color": "var(--cyan)", "fontFamily": "var(--mono)"}),
                html.Button("✕", id={"type": "del-alert-btn", "index": str(a["id"])},
                            className="q-wl-btn", n_clicks=0,
                            style={"marginLeft": "6px", "fontSize": "10px"}),
            ], style={"marginBottom": "3px"}))
    return html.Div(rows) if rows else html.Div("No active alerts",
                    style={"color": "var(--text-dim)", "fontSize": "10px"})


@app.callback(
    Output("scan-store", "data"),
    Output("footer-status", "children"),
    Output("trade-tape", "children", allow_duplicate=True),
    Output("ticker-input", "value", allow_duplicate=True),
    Output("activity-store", "data"),
    Input("run-scan", "n_clicks"),
    Input("btn-scan-trending", "n_clicks"),
    State("ticker-input", "value"),
    State("period-select", "value"),
    State("trending-store", "data"),
    prevent_initial_call=True,
)
def run_scan_or_trending(scan_n, trend_n, tickers_raw, period, trending_data):
    ctx = callback_context
    if not ctx.triggered:
        return no_update, no_update, no_update, no_update, no_update
    triggered = ctx.triggered[0]["prop_id"]

    if "btn-scan-trending" in triggered:
        if not trending_data:
            _push_log("No trending data — click Refresh Trending first", "sell")
            return no_update, "No trending data", _tape_children(), no_update, no_update
        tickers = [t["ticker"] for t in trending_data[:12]]
        tickers_str = ", ".join(tickers)
    else:
        if not tickers_raw:
            return no_update, "No tickers", no_update, no_update, no_update
        tickers = [t.strip().upper() for t in tickers_raw.replace(",", " ").split() if t.strip()]
        tickers_str = tickers_raw

    # Start background scan; poll_scan_progress picks up results via tick
    threading.Thread(target=_bg_scan, args=(tickers, period or "1y"), daemon=True).start()
    init_activity = {"banner": f"● SCANNING 0 / {len(tickers)} tickers...", "entries": []}
    return no_update, f"Scanning {len(tickers)} tickers...", _tape_children(), tickers_str, init_activity


# ── Render activity banner + feed ──────────────────────────────────────────────
@app.callback(
    Output("activity-banner", "children"),
    Output("activity-feed", "children"),
    Input("activity-store", "data"),
)
def render_activity(data):
    if not data or not data.get("entries"):
        return [], []

    banner_text = data.get("banner", "")
    if banner_text:
        buy_color = "var(--green)" if "BUY" in banner_text else "var(--text-dim)"
        banner_children = [
            html.Span("● SCANNING", className="live"),
            html.Span(banner_text, className="sym",
                      style={"color": buy_color}),
        ]
    else:
        banner_children = []

    feed = [
        html.Div([
            html.Span(e["tag"], className="tag"),
            html.Span(f" [{e['time']}] {e['text']}"),
        ], className=f"q-activity-row {e['cls']}")
        for e in data.get("entries", [])[:20]
    ]
    return banner_children, feed


@app.callback(
    Output("scan-store", "data", allow_duplicate=True),
    Output("activity-store", "data", allow_duplicate=True),
    Output("footer-status", "children", allow_duplicate=True),
    Input("tick", "n_intervals"),
    prevent_initial_call=True,
)
def poll_scan_progress(_):
    """Drain _scan_state into the UI every tick during and after a background scan."""
    with _scan_lock:
        running = _scan_state.get("running", False)
        done = _scan_state.get("done", False)
        if not running and not done:
            return no_update, no_update, no_update
        entries = list(_scan_state.get("entries", []))
        banner = _scan_state.get("banner", "")
        activity = {"banner": banner, "entries": entries}
        if done:
            results = list(_scan_state.get("results", []))
            _scan_state["done"] = False   # consume so we don't re-push
            return results, activity, f"Scanned {len(results)} symbols"
    return no_update, activity, f"Scanning… {len(entries)} done"


@app.callback(
    Output("main-chart", "figure"),
    Output("heatmap", "figure"),
    Output("metrics-grid", "children"),
    Output("score-ladder", "children"),
    Output("signal-detail", "children"),
    Output("overview-table", "children"),
    Output("risk-panel", "children"),
    Output("selected-ticker", "data"),
    Output("order-symbol", "value"),
    Input("scan-store", "data"),
    Input("theme-store", "data"),
)
def render_results(store, theme):
    apply_theme(theme or "dark")
    empty = go.Figure()
    empty.update_layout(template="plotly_dark" if _THEME == "dark" else "plotly_white",
                        paper_bgcolor=COLORS["surface2"], plot_bgcolor=COLORS["surface2"],
                        height=280, margin=dict(l=20, r=20, t=20, b=20))

    if not store:
        return empty, empty, [], [], html.Div("Run a scan"), html.Div("—"), html.Div("—"), None, no_update

    valid = [r for r in store if "error" not in r]
    if not valid:
        return empty, empty, [], [], html.Div("All failed"), html.Div("—"), html.Div("—"), None, no_update

    primary = max(valid, key=lambda x: x.get("score", 0))
    main_fig = build_price_chart(primary)
    heat_fig = build_heatmap(valid)

    def metric(label, val, cls=""):
        return html.Div([
            html.Div(label, className="label"),
            html.Div(str(val), className=f"value {cls}"),
        ], className="q-metric")

    sig = primary.get("algo_signal", "NEUT")
    sig_cls = "bull" if sig == "BUY" else "bear" if sig == "SELL" else "neut"
    metrics = [
        metric("SIGNAL", sig, sig_cls),
        metric("HMM", primary.get("bull_bear_regime", "—"),
               "bull" if primary.get("bull_bear_regime") == "BULL" else "bear"),
        metric("HURST", f"{primary.get('hurst_exponent', 0):.3f}",
               "bull" if primary.get("hurst_exponent", 0.5) > 0.55
               else "bear" if primary.get("hurst_exponent", 0.5) < 0.45 else "neut"),
        metric("RSI", primary.get("rsi", "—"),
               "bull" if (primary.get("rsi") or 50) < 35
               else "bear" if (primary.get("rsi") or 50) > 70 else "neut"),
        metric("MACD", f"{primary.get('macd_hist', 0):.3f}",
               "bull" if (primary.get("macd_hist") or 0) > 0 else "bear"),
        metric("SCORE", primary.get("score", 0),
               "bull" if primary.get("score", 0) >= 65
               else "bear" if primary.get("score", 0) <= 40 else "neut"),
    ]

    ranked = sorted(valid, key=lambda x: x.get("score", 0), reverse=True)
    ladder = [
        html.Div([
            html.Span(f"{i:02d}", className="rank"),
            html.Span(r["ticker"], className="sym"),
            html.Span(str(r.get("score", 0)),
                      className=f"score {'high' if r.get('score',0)>=65 else 'low' if r.get('score',0)<=40 else 'mid'}"),
        ], className="q-ladder-row")
        for i, r in enumerate(ranked[:10], 1)
    ]

    detail = html.Div([
        html.Div([
            html.Span(primary["ticker"], style={"fontWeight": "700", "fontSize": "15px", "marginRight": "8px"}),
            html.Span(sig, className=f"q-badge {sig.lower()}"),
        ], style={"marginBottom": "8px"}),
        html.Div(
            f"${primary.get('current_price', 0):,.2f}  ·  EMA {primary.get('50_ema_status')}  ·  {primary.get('hurst_interpretation')}",
            style={"fontFamily": "var(--mono)", "color": "var(--text-dim)", "fontSize": "11px"}),
        html.Div(
            f"RSI {primary.get('rsi')}  ·  Mom {primary.get('momentum')}  ·  Vol {primary.get('volatility_regime')}",
            style={"fontFamily": "var(--mono)", "color": "var(--text-dim)", "fontSize": "11px", "marginTop": "3px"}),
    ])

    rows = [
        html.Div([
            html.Span(r["ticker"], style={"fontWeight": "600", "width": "58px", "display": "inline-block"}),
            html.Span(f"${r.get('current_price', 0):,.2f}",
                      style={"width": "78px", "display": "inline-block", "fontFamily": "var(--mono)"}),
            html.Span(r.get("algo_signal", "—"),
                      className=f"q-badge {(r.get('algo_signal') or 'neut').lower()}"),
            html.Span(f"  {r.get('score', 0)}", style={"fontFamily": "var(--mono)"}),
            html.Span(f"  RSI {r.get('rsi', '—')}",
                      style={"fontFamily": "var(--mono)", "color": "var(--text-muted)"}),
        ], style={"padding": "3px 0", "borderBottom": "1px solid var(--border)"})
        for r in ranked
    ]

    try:
        risk_rows = perform_sltp_analysis([primary["ticker"]], 10, "long", 2.0)
        if risk_rows and "Error" not in risk_rows[0]:
            rk = risk_rows[0]
            risk_ui = html.Div([
                html.Div(f"Entry  ${rk['Entry Price']}", style={"fontFamily": "var(--mono)", "marginBottom": "2px"}),
                html.Div(f"Stop   ${rk['Stop Loss Price']}  (VaR {rk['VaR %']}%)",
                         style={"fontFamily": "var(--mono)", "color": "var(--red)", "marginBottom": "2px"}),
                html.Div(f"Target ${rk['Target Price']}  (R:R {rk['Reward Ratio']})",
                         style={"fontFamily": "var(--mono)", "color": "var(--green)"}),
            ])
        else:
            risk_ui = html.Div("Risk unavailable", className="q-hint")
    except Exception:
        risk_ui = html.Div("Risk error", className="q-hint")

    return (main_fig, heat_fig, metrics, ladder, detail, html.Div(rows),
            risk_ui, primary["ticker"], primary["ticker"])


@app.callback(
    Output("order-result", "children"),
    Output("trade-tape", "children", allow_duplicate=True),
    Output("positions-panel", "children", allow_duplicate=True),
    Output("journal-store", "data", allow_duplicate=True),
    Input("btn-buy", "n_clicks"),
    Input("btn-sell", "n_clicks"),
    State("order-symbol", "value"),
    State("order-qty", "value"),
    prevent_initial_call=True,
)
def place_order(buy_n, sell_n, symbol, qty):
    ctx = callback_context
    if not ctx.triggered or not symbol:
        return no_update, no_update, no_update, no_update
    side = "buy" if "btn-buy" in ctx.triggered[0]["prop_id"] else "sell"
    try:
        qty = float(qty or 1)
    except Exception:
        qty = 1.0

    res = manual_order(symbol, qty, side)
    if res.get("ok"):
        extra = ""
        if res.get("type") == "bracket":
            extra = f" SL {res.get('stop_loss')} TP {res.get('take_profit')}"
        _push_log(f"ORDER {side.upper()} {res.get('qty', qty)} {symbol} → {res.get('status')}{extra}", side)
        msg = f"✓ {side.upper()} {res.get('qty', qty)} {symbol} ({res.get('type', 'market')})"
    else:
        _push_log(f"ORDER FAIL {side.upper()} {symbol}: {res.get('error')}", "sell")
        msg = f"✗ {res.get('error')}"
    return msg, _tape_children(), positions_ui(), _journal_to_json()


@app.callback(
    Output("positions-panel", "children"),
    Input("btn-refresh-acct", "n_clicks"),
    Input("broker-store", "data"),
    Input("tick", "n_intervals"),
)
def refresh_positions(n, broker_data, tick):
    return positions_ui()


@app.callback(
    Output("btn-auto-toggle", "children"),
    Output("btn-auto-toggle", "className"),
    Output("auto-status", "children"),
    Output("perf-panel", "children"),
    Input("btn-auto-toggle", "n_clicks"),
    Input("risk-pct", "value"),
    Input("min-score", "value"),
    Input("max-pos", "value"),
    Input("tick", "n_intervals"),
    prevent_initial_call=False,
)
def toggle_auto(n, risk_pct, min_score, max_pos, _tick):
    st = risk.get_state()
    ctx = callback_context
    triggered = ctx.triggered[0]["prop_id"] if ctx.triggered else ""
    if "btn-auto-toggle" in triggered and n:
        st.auto_trade_enabled = not st.auto_trade_enabled
    risk.update_config(
        risk_per_trade_pct=risk_pct or 1.0,
        min_score_to_trade=int(min_score or 68),
        max_open_positions=int(max_pos or 5),
    )
    if st.auto_trade_enabled:
        return ("AUTO ON", "q-btn primary",
                f"ON · score≥{st.config.min_score_to_trade} · risk {st.config.risk_per_trade_pct}% · max {st.config.max_open_positions}",
                perf_text())
    return ("AUTO OFF", "q-btn danger", "Auto-trade: OFF · paper recommended", perf_text())


@app.callback(
    Output("trade-tape", "children", allow_duplicate=True),
    Output("footer-status", "children", allow_duplicate=True),
    Output("journal-store", "data", allow_duplicate=True),
    Input("auto-tick", "n_intervals"),
    State("period-select", "value"),
    prevent_initial_call=True,
)
def auto_scan_and_trade(_, period):
    st = risk.get_state()
    if not st.auto_trade_enabled:
        return no_update, no_update, no_update
    logs = run_auto_cycle(period or "1y")
    for L in logs:
        if L.get("action") == "filled":
            _push_log(
                f"AUTO BUY {L['qty']} {L['symbol']} score={L.get('score')} SL={L.get('stop')} TP={L.get('target')}",
                "buy",
            )
        else:
            _push_log(f"AUTO {L.get('symbol', '')} {L.get('reason', L.get('action'))}", "sell")
    return _tape_children(), f"Auto cycle · {len(logs)} decisions", _journal_to_json()


@app.callback(
    Output("trade-tape", "children", allow_duplicate=True),
    Input("clear-logs", "n_clicks"),
    prevent_initial_call=True,
)
def clear_logs(_):
    global _AGENT_LOGS
    _AGENT_LOGS = []
    _push_log("Logs cleared")
    return _tape_children()


# ── Persist settings to localStorage ───────────────────────────────────────────
@app.callback(
    Output("settings-store", "data"),
    Input("risk-pct", "value"),
    Input("min-score", "value"),
    Input("max-pos", "value"),
    prevent_initial_call=True,
)
def save_settings(risk_pct, min_score, max_pos):
    return {
        "risk_pct": risk_pct if risk_pct is not None else 1.0,
        "min_score": min_score if min_score is not None else 68,
        "max_pos": max_pos if max_pos is not None else 5,
    }


@app.callback(
    Output("risk-pct", "value"),
    Output("min-score", "value"),
    Output("max-pos", "value"),
    Input("init-tick", "n_intervals"),
    State("settings-store", "data"),
    prevent_initial_call=False,
)
def restore_settings(_, data):
    if not data:
        return no_update, no_update, no_update
    return (
        data.get("risk_pct", no_update),
        data.get("min_score", no_update),
        data.get("max_pos", no_update),
    )


# ── Persist journal to localStorage ────────────────────────────────────────────
@app.callback(
    Output("perf-panel", "children", allow_duplicate=True),
    Input("init-tick", "n_intervals"),
    State("journal-store", "data"),
    prevent_initial_call="initial_duplicate",
)
def restore_journal(_, journal_data):
    """On page load restore journal from localStorage into Python risk state."""
    if journal_data:
        from quant.risk_engine import JournalEntry
        try:
            valid_keys = set(JournalEntry.__dataclass_fields__.keys())
            risk.get_state().journal = [
                JournalEntry(**{k: v for k, v in row.items() if k in valid_keys})
                for row in journal_data
            ]
        except Exception:
            pass
    return perf_text()


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=8050)
