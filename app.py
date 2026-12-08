"""
Million Dollar Algo — High-density quant terminal
Dark cyberpunk multi-panel dashboard.
"""
from __future__ import annotations

import random
from datetime import datetime
from typing import Any, Dict, List

import dash
from dash import dcc, html, Input, Output, State, no_update
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np

from quant.analysis import analyze_ticker, perform_sltp_analysis
from quant.data import get_stock_bars
from ui.theme import COLORS, CYBER_CSS

# ── App setup ───────────────────────────────────────────────────────────────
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
<body>
  {{%app_entry%}}
  <footer>
    {{%config%}}
    {{%scripts%}}
    {{%renderer%}}
  </footer>
</body>
</html>
"""

# Simulated session state for the "live" feel
_SIM_WALLET = 88420.0
_SIM_LOGS: List[Dict[str, str]] = []


def _now() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _push_log(msg: str, side: str = "") -> None:
    global _SIM_LOGS
    _SIM_LOGS.insert(0, {"time": _now(), "msg": msg, "side": side})
    _SIM_LOGS = _SIM_LOGS[:40]


# ── Chart builders ──────────────────────────────────────────────────────────

def build_price_chart(result: Dict[str, Any]) -> go.Figure:
    data = result.get("data")
    if data is None or data.empty:
        fig = go.Figure()
        fig.update_layout(template="plotly_dark", paper_bgcolor=COLORS["surface2"], plot_bgcolor=COLORS["surface2"], height=280, margin=dict(l=40, r=20, t=30, b=30))
        return fig

    close = data["Close"].squeeze()
    ema = close.ewm(span=50, adjust=False).mean()

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.03)

    fig.add_trace(
        go.Candlestick(
            x=data.index, open=data["Open"], high=data["High"], low=data["Low"], close=data["Close"],
            increasing_line_color=COLORS["green"], decreasing_line_color=COLORS["red"],
            increasing_fillcolor=COLORS["green"], decreasing_fillcolor=COLORS["red"],
            name="Price",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=data.index, y=ema, mode="lines", line=dict(color=COLORS["cyan"], width=1.2), name="EMA-50"),
        row=1, col=1,
    )

    # Volume
    colors = [COLORS["green"] if c >= o else COLORS["red"] for o, c in zip(data["Open"], data["Close"])]
    fig.add_trace(
        go.Bar(x=data.index, y=data["Volume"], marker_color=colors, opacity=0.55, name="Vol"),
        row=2, col=1,
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=COLORS["surface2"],
        plot_bgcolor=COLORS["surface2"],
        height=320,
        margin=dict(l=40, r=16, t=28, b=24),
        showlegend=False,
        xaxis_rangeslider_visible=False,
        font=dict(family="JetBrains Mono, monospace", size=10, color=COLORS["text_dim"]),
        title=dict(text=f"{result['ticker']}  ·  {result.get('algo_signal', '—')}", font=dict(size=12, color=COLORS["text"]), x=0.02, y=0.98),
    )
    fig.update_xaxes(gridcolor=COLORS["border"], showgrid=True)
    fig.update_yaxes(gridcolor=COLORS["border"], showgrid=True)
    return fig


def build_regime_spark(result: Dict[str, Any]) -> go.Figure:
    series = result.get("regime_series")
    fig = go.Figure()
    if series is not None and len(series) > 0:
        # Map states to 0/1 for coloring
        y = series.values.astype(float)
        fig.add_trace(go.Scatter(
            x=series.index, y=y, mode="lines",
            line=dict(color=COLORS["cyan"], width=1),
            fill="tozeroy", fillcolor="rgba(0,229,255,0.08)",
        ))
    fig.update_layout(
        template="plotly_dark", paper_bgcolor=COLORS["surface2"], plot_bgcolor=COLORS["surface2"],
        height=110, margin=dict(l=8, r=8, t=8, b=8), showlegend=False,
        xaxis=dict(visible=False), yaxis=dict(visible=False),
    )
    return fig


# ── Layout helpers ──────────────────────────────────────────────────────────

def header_bar():
    return html.Div([
        html.Div([
            html.Div(className="q-brand-dot"),
            html.Span("MILLION DOLLAR ALGO"),
            html.Span("// QUANT TERMINAL", style={"color": COLORS["text_muted"], "fontWeight": "400", "marginLeft": "8px"}),
        ], className="q-brand"),
        html.Div([
            html.Div([
                html.Div(id="market-dot", className="q-status-dot open"),
                html.Span(id="market-label", children="Market status"),
            ], className="q-status-pill"),
            html.Div(id="clock", className="q-status-pill", style={"fontFamily": "var(--mono)"}),
        ], className="q-header-right"),
    ], className="q-header")


def left_panel():
    return html.Div([
        html.Div("WALLET / SESSION", className="q-panel-header"),
        html.Div([
            html.Div([
                html.Div("EQUITY", className="q-wallet-label"),
                html.Div(id="wallet-value", children="$88,420.00", className="q-wallet-value"),
                html.Div(id="wallet-delta", children="+$0.00  (sim)", className="q-wallet-delta"),
            ], className="q-wallet", style={"marginBottom": "14px"}),

            html.Div("SCANNER", className="q-section"),
            dcc.Input(id="ticker-input", className="q-input", placeholder="AAPL, MSFT, NVDA...", value="AAPL, MSFT, NVDA, TSLA, META", style={"marginBottom": "8px"}),
            html.Div([
                dcc.Dropdown(
                    id="period-select",
                    options=[{"label": p, "value": p} for p in ["3mo", "6mo", "1y", "2y"]],
                    value="1y",
                    clearable=False,
                    style={"background": COLORS["surface3"], "color": COLORS["text"], "fontSize": "12px", "marginBottom": "8px"},
                ),
            ]),
            html.Button("RUN SCAN", id="run-scan", className="q-btn primary", style={"width": "100%", "marginBottom": "12px"}),

            html.Div("LIVE METRICS", className="q-section"),
            html.Div(id="metrics-grid", className="q-metrics"),

            html.Div("SCORE LADDER", className="q-section"),
            html.Div(id="score-ladder", className="q-ladder"),

            html.Div("REGIME ORB", className="q-section"),
            html.Div([
                html.Div([
                    html.Div(className="q-orb-core"),
                ], className="q-orb-ring"),
            ], className="q-orb"),
        ], className="q-panel-body"),
    ], className="q-panel")


def center_panel():
    return html.Div([
        html.Div([
            html.Div([
                html.Div("PRICE / VOLUME", className="q-panel-header"),
                html.Div(dcc.Graph(id="main-chart", config={"displayModeBar": False}, style={"height": "100%"}), className="q-panel-body", style={"padding": "4px"}),
            ], className="q-panel"),
            html.Div([
                html.Div("REGIME + SIGNAL DETAIL", className="q-panel-header"),
                html.Div([
                    html.Div(id="signal-detail"),
                    dcc.Graph(id="regime-spark", config={"displayModeBar": False}),
                ], className="q-panel-body"),
            ], className="q-panel"),
        ], className="q-center-top"),
        html.Div([
            html.Div("MULTI-TICKER OVERVIEW", className="q-panel-header"),
            html.Div(id="overview-table", className="q-panel-body"),
        ], className="q-panel", style={"height": "180px"}),
    ], className="q-center")


def right_panel():
    return html.Div([
        html.Div("AGENT / TRADE TAPE", className="q-panel-header"),
        html.Div(id="trade-tape", className="q-panel-body q-tape"),

        html.Div("RISK / SL-TP", className="q-panel-header"),
        html.Div(id="risk-panel", className="q-panel-body"),

        html.Div("QUICK ACTIONS", className="q-panel-header"),
        html.Div([
            html.Button("REFRESH", id="refresh-btn", className="q-btn", style={"width": "100%", "marginBottom": "6px"}),
            html.Button("CLEAR LOGS", id="clear-logs", className="q-btn danger", style={"width": "100%"}),
        ], className="q-panel-body"),
    ], className="q-panel")


def footer_bar():
    return html.Div([
        html.Span("MDA v0.2  ·  RESEARCH / PAPER"),
        html.Span(id="footer-status", children="Ready"),
        html.Span("Not financial advice"),
    ], className="q-footer")


# ── Full layout ─────────────────────────────────────────────────────────────
app.layout = html.Div([
    header_bar(),
    html.Div([
        left_panel(),
        center_panel(),
        right_panel(),
    ], className="q-main"),
    footer_bar(),
    dcc.Interval(id="tick", interval=2500, n_intervals=0),
    dcc.Store(id="scan-store"),
    dcc.Store(id="selected-ticker"),
], className="q-shell")


# ── Callbacks ───────────────────────────────────────────────────────────────

@app.callback(
    Output("clock", "children"),
    Output("market-label", "children"),
    Output("market-dot", "className"),
    Input("tick", "n_intervals"),
)
def update_clock(_):
    now = datetime.now()
    label = now.strftime("%H:%M:%S ET")
    # Simple market hours approximation (weekday 9:30-16:00 ET rough)
    wd = now.weekday()
    mins = now.hour * 60 + now.minute
    if wd < 5 and 570 <= mins <= 960:
        return label, "Market open", "q-status-dot open"
    return label, "Market closed", "q-status-dot closed"


@app.callback(
    Output("wallet-value", "children"),
    Output("wallet-delta", "children"),
    Input("tick", "n_intervals"),
    State("scan-store", "data"),
)
def tick_wallet(n, store):
    global _SIM_WALLET
    # Small simulated drift for visual life
    drift = random.uniform(-18, 42)
    _SIM_WALLET += drift
    delta = _SIM_WALLET - 88420.0
    sign = "+" if delta >= 0 else ""
    return f"${_SIM_WALLET:,.2f}", f"{sign}${delta:,.2f}  (sim session)"


@app.callback(
    Output("scan-store", "data"),
    Output("footer-status", "children"),
    Output("trade-tape", "children"),
    Input("run-scan", "n_clicks"),
    State("ticker-input", "value"),
    State("period-select", "value"),
    prevent_initial_call=True,
)
def run_scan(n, tickers_raw, period):
    if not tickers_raw:
        return no_update, "No tickers", no_update
    tickers = [t.strip().upper() for t in tickers_raw.replace(",", " ").split() if t.strip()]
    results = []
    for t in tickers[:12]:
        r = analyze_ticker(t, period or "1y")
        results.append(r)
        if "error" not in r:
            _push_log(f"SCAN {t} → {r.get('algo_signal')}  score={r.get('score')}", r.get("algo_signal", "").lower())
        else:
            _push_log(f"SCAN {t} failed: {r.get('error')}", "sell")

    tape = [
        html.Div([
            html.Span(row["time"], className="time"),
            html.Span(row["msg"], className="msg"),
            html.Span(row["side"].upper() if row["side"] else "", className=f"side {row['side']}"),
        ], className="q-tape-row")
        for row in _SIM_LOGS[:25]
    ]
    return results, f"Scanned {len(results)} symbols", tape


@app.callback(
    Output("main-chart", "figure"),
    Output("regime-spark", "figure"),
    Output("metrics-grid", "children"),
    Output("score-ladder", "children"),
    Output("signal-detail", "children"),
    Output("overview-table", "children"),
    Output("risk-panel", "children"),
    Output("selected-ticker", "data"),
    Input("scan-store", "data"),
)
def render_results(store):
    empty_fig = go.Figure()
    empty_fig.update_layout(template="plotly_dark", paper_bgcolor=COLORS["surface2"], plot_bgcolor=COLORS["surface2"], height=280, margin=dict(l=20, r=20, t=20, b=20))

    if not store:
        return empty_fig, empty_fig, [], [], html.Div("Run a scan to populate"), html.Div("—"), html.Div("—"), None

    valid = [r for r in store if "error" not in r]
    if not valid:
        return empty_fig, empty_fig, [], [], html.Div("All symbols failed"), html.Div("—"), html.Div("—"), None

    # Primary = highest score
    primary = max(valid, key=lambda x: x.get("score", 0))
    main_fig = build_price_chart(primary)
    regime_fig = build_regime_spark(primary)

    # Metrics
    def metric(label, val, cls=""):
        return html.Div([
            html.Div(label, className="label"),
            html.Div(str(val), className=f"value {cls}"),
        ], className="q-metric")

    sig = primary.get("algo_signal", "NEUT")
    sig_cls = "bull" if sig == "BUY" else "bear" if sig == "SELL" else "neut"
    metrics = [
        metric("SIGNAL", sig, sig_cls),
        metric("HMM", primary.get("bull_bear_regime", "—"), "bull" if primary.get("bull_bear_regime") == "BULL" else "bear"),
        metric("HURST", f"{primary.get('hurst_exponent', 0):.3f}", "bull" if primary.get("hurst_exponent", 0.5) > 0.55 else "bear" if primary.get("hurst_exponent", 0.5) < 0.45 else "neut"),
        metric("EMA-50", primary.get("50_ema_status", "—"), "bull" if primary.get("50_ema_status") == "ABOVE" else "bear"),
        metric("VOL", primary.get("volatility_regime", "—"), "bull" if primary.get("volatility_regime") == "LO_VOL" else "bear"),
        metric("SCORE", primary.get("score", 0), "bull" if primary.get("score", 0) >= 65 else "bear" if primary.get("score", 0) <= 40 else "neut"),
    ]

    # Score ladder
    ranked = sorted(valid, key=lambda x: x.get("score", 0), reverse=True)
    ladder = []
    for i, r in enumerate(ranked[:10], 1):
        sc = r.get("score", 0)
        cls = "high" if sc >= 65 else "low" if sc <= 40 else "mid"
        ladder.append(html.Div([
            html.Span(f"{i:02d}", className="rank"),
            html.Span(r["ticker"], className="sym"),
            html.Span(str(sc), className=f"score {cls}"),
        ], className="q-ladder-row"))

    # Signal detail
    detail = html.Div([
        html.Div([
            html.Span(primary["ticker"], style={"fontWeight": "700", "fontSize": "16px", "marginRight": "10px"}),
            html.Span(sig, className=f"q-badge {sig.lower()}"),
        ], style={"marginBottom": "10px"}),
        html.Div(f"Price  ${primary.get('current_price', 0):,.2f}", style={"fontFamily": "var(--mono)", "marginBottom": "4px"}),
        html.Div(f"EMA-50  {primary.get('50_ema_status')}  ({primary.get('50_ema')})", style={"fontFamily": "var(--mono)", "color": COLORS["text_dim"], "marginBottom": "4px"}),
        html.Div(f"Hurst  {primary.get('hurst_exponent')}  ·  {primary.get('hurst_interpretation')}", style={"fontFamily": "var(--mono)", "color": COLORS["text_dim"], "marginBottom": "4px"}),
        html.Div(f"Regime  {primary.get('bull_bear_regime')}  ·  Vol {primary.get('volatility_regime')}", style={"fontFamily": "var(--mono)", "color": COLORS["text_dim"]}),
    ])

    # Overview table
    rows = [
        html.Div([
            html.Span(r["ticker"], style={"fontWeight": "600", "width": "60px", "display": "inline-block"}),
            html.Span(f"${r.get('current_price', 0):,.2f}", style={"width": "80px", "display": "inline-block", "fontFamily": "var(--mono)"}),
            html.Span(r.get("algo_signal", "—"), className=f"q-badge {(r.get('algo_signal') or 'neut').lower()}"),
            html.Span(str(r.get("score", 0)), style={"marginLeft": "10px", "fontFamily": "var(--mono)"}),
        ], style={"padding": "4px 0", "borderBottom": f"1px solid {COLORS['border']}"})
        for r in ranked
    ]
    overview = html.Div(rows)

    # Risk panel for primary
    try:
        risk = perform_sltp_analysis([primary["ticker"]], holding_days=10, position_type="long", reward_ratio=2.0)
        if risk and "Error" not in risk[0]:
            rk = risk[0]
            risk_ui = html.Div([
                html.Div(f"Entry   ${rk['Entry Price']}", style={"fontFamily": "var(--mono)", "marginBottom": "3px"}),
                html.Div(f"Stop    ${rk['Stop Loss Price']}  (VaR {rk['VaR %']}%)", style={"fontFamily": "var(--mono)", "color": COLORS["red"], "marginBottom": "3px"}),
                html.Div(f"Target  ${rk['Target Price']}  (R:R {rk['Reward Ratio']})", style={"fontFamily": "var(--mono)", "color": COLORS["green"]}),
            ])
        else:
            risk_ui = html.Div("Risk calc unavailable", style={"color": COLORS["text_muted"]})
    except Exception:
        risk_ui = html.Div("Risk calc error", style={"color": COLORS["text_muted"]})

    return main_fig, regime_fig, metrics, ladder, detail, overview, risk_ui, primary["ticker"]


@app.callback(
    Output("trade-tape", "children", allow_duplicate=True),
    Input("clear-logs", "n_clicks"),
    prevent_initial_call=True,
)
def clear_logs(_):
    global _SIM_LOGS
    _SIM_LOGS = []
    _push_log("Logs cleared")
    return [html.Div([html.Span(_SIM_LOGS[0]["time"], className="time"), html.Span(_SIM_LOGS[0]["msg"], className="msg")], className="q-tape-row")]


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=8050)
