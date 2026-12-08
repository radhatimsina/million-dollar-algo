"""
Quant terminal theme — dark (default) + light modes via CSS variables.
Includes collapsible sidebar sections and live activity feed styles.
"""

COLORS = {
    "bg": "#0a0e14",
    "surface": "#111820",
    "surface2": "#161e28",
    "surface3": "#1c2633",
    "border": "#243041",
    "border_bright": "#2f3f55",
    "text": "#e6edf5",
    "text_dim": "#8b9bb4",
    "text_muted": "#5c6b82",
    "green": "#00e676",
    "green_dim": "#00c853",
    "green_soft": "rgba(0, 230, 118, 0.15)",
    "red": "#ff1744",
    "red_dim": "#d50000",
    "red_soft": "rgba(255, 23, 68, 0.15)",
    "yellow": "#ffea00",
    "yellow_dim": "#ffd600",
    "cyan": "#00e5ff",
    "cyan_dim": "#00b8d4",
    "purple": "#d500f9",
    "orange": "#ff9100",
    "blue": "#2979ff",
}

COLORS_DARK = dict(COLORS)

COLORS_LIGHT = {
    "bg": "#F7F8FA",
    "surface": "#FFFFFF",
    "surface2": "#FBFBFD",
    "surface3": "#F0F2F5",
    "border": "#E6E8EC",
    "border_bright": "#D4D8DF",
    "text": "#0E1116",
    "text_dim": "#2A3038",
    "text_muted": "#5A6473",
    "green": "#1F7A4D",
    "green_dim": "#16633d",
    "green_soft": "rgba(31, 122, 77, 0.12)",
    "red": "#B33A3A",
    "red_dim": "#8f2e2e",
    "red_soft": "rgba(179, 58, 58, 0.12)",
    "yellow": "#B5851F",
    "yellow_dim": "#947015",
    "cyan": "#1F4FB3",
    "cyan_dim": "#183f8f",
    "purple": "#7B2CBF",
    "orange": "#C45C12",
    "blue": "#1F4FB3",
}


def apply_theme(mode: str) -> dict:
    palette = COLORS_LIGHT if mode == "light" else COLORS_DARK
    COLORS.clear()
    COLORS.update(palette)
    return palette


CYBER_CSS = """
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;500;600;700&family=Inter:wght@300;400;500;600;700&display=swap');

:root, body.theme-dark {
  --bg: #0a0e14; --surface: #111820; --surface2: #161e28; --surface3: #1c2633;
  --border: #243041; --border-bright: #2f3f55;
  --text: #e6edf5; --text-dim: #8b9bb4; --text-muted: #5c6b82;
  --green: #00e676; --green-dim: #00c853; --green-soft: rgba(0, 230, 118, 0.15);
  --red: #ff1744; --red-dim: #d50000; --red-soft: rgba(255, 23, 68, 0.15);
  --yellow: #ffea00; --cyan: #00e5ff; --purple: #d500f9; --orange: #ff9100; --blue: #2979ff;
  --mono: "JetBrains Mono", ui-monospace, monospace;
  --sans: "Inter", -apple-system, system-ui, sans-serif;
  --shadow: 0 0 12px rgba(0,230,118,0.35);
  --btn-primary-bg: rgba(0,229,255,0.12);
  --btn-primary-border: var(--cyan);
  --btn-primary-color: var(--cyan);
}

body.theme-light {
  --bg: #F7F8FA; --surface: #FFFFFF; --surface2: #FBFBFD; --surface3: #F0F2F5;
  --border: #E6E8EC; --border-bright: #D4D8DF;
  --text: #0E1116; --text-dim: #2A3038; --text-muted: #5A6473;
  --green: #1F7A4D; --green-dim: #16633d; --green-soft: rgba(31, 122, 77, 0.12);
  --red: #B33A3A; --red-dim: #8f2e2e; --red-soft: rgba(179, 58, 58, 0.12);
  --yellow: #B5851F; --cyan: #1F4FB3; --purple: #7B2CBF; --orange: #C45C12; --blue: #1F4FB3;
  --shadow: none;
  --btn-primary-bg: #0E1116; --btn-primary-border: #0E1116; --btn-primary-color: #FFFFFF;
}

*, *::before, *::after { box-sizing: border-box; }
html, body { margin: 0; padding: 0; height: 100%; background: var(--bg); color: var(--text); font-family: var(--sans); font-size: 12px; line-height: 1.35; -webkit-font-smoothing: antialiased; }
button { font-family: inherit; cursor: pointer; }
input, select, textarea { font-family: inherit; }

::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-thumb { background: var(--border-bright); border-radius: 3px; }
::-webkit-scrollbar-track { background: transparent; }

.q-shell { display: flex; flex-direction: column; height: 100vh; overflow: hidden; background: var(--bg); }
.q-header { display: flex; align-items: center; justify-content: space-between; padding: 6px 14px; background: var(--surface); border-bottom: 1px solid var(--border); height: 42px; flex-shrink: 0; }
.q-brand { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 13px; letter-spacing: 0.04em; }
.q-brand-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--green); box-shadow: 0 0 8px var(--green); animation: pulse 2s infinite; }
@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.45} }
.q-header-right { display: flex; align-items: center; gap: 12px; }
.q-status-pill { display: flex; align-items: center; gap: 6px; font-family: var(--mono); font-size: 11px; color: var(--text-dim); }
.q-status-dot { width: 6px; height: 6px; border-radius: 50%; }
.q-status-dot.open { background: var(--green); box-shadow: 0 0 6px var(--green); }
.q-status-dot.closed { background: var(--red); }
.q-theme-btn { background: var(--surface3); border: 1px solid var(--border); color: var(--text-dim); border-radius: 4px; padding: 4px 10px; font-size: 10px; font-weight: 600; letter-spacing: 0.04em; }
.q-theme-btn:hover { border-color: var(--cyan); color: var(--cyan); }

.q-main { display: grid; grid-template-columns: 280px 1fr 300px; grid-template-rows: 1fr; flex: 1; overflow: hidden; gap: 1px; background: var(--border); }
.q-panel { background: var(--surface); overflow: auto; display: flex; flex-direction: column; }
.q-panel-header { padding: 8px 12px; font-size: 10px; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; color: var(--text-muted); border-bottom: 1px solid var(--border); background: var(--surface2); flex-shrink: 0; display: flex; align-items: center; justify-content: space-between; }
.q-panel-body { padding: 10px; flex: 1; overflow: auto; }

/* Collapsible sidebar blocks */
.q-coll { border-bottom: 1px solid var(--border); }
.q-coll-head {
  width: 100%; display: flex; align-items: center; justify-content: space-between;
  padding: 8px 12px; background: var(--surface2); border: none; color: var(--text-muted);
  font-size: 10px; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; text-align: left;
}
.q-coll-head:hover { color: var(--cyan); background: var(--surface3); }
.q-coll-head .chev { font-family: var(--mono); font-size: 10px; color: var(--text-muted); transition: transform 0.15s; }
.q-coll.collapsed .chev { transform: rotate(-90deg); }
.q-coll-body { padding: 10px 12px; display: block; }
.q-coll.collapsed .q-coll-body { display: none; }

.q-wallet { font-family: var(--mono); }
.q-wallet-label { font-size: 10px; color: var(--text-muted); letter-spacing: 0.06em; }
.q-wallet-value { font-size: 22px; font-weight: 700; color: var(--green); text-shadow: var(--shadow); letter-spacing: -0.02em; }
.q-wallet-delta { font-size: 12px; color: var(--green); margin-top: 2px; }

.q-metrics { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
.q-metric { background: var(--surface2); border: 1px solid var(--border); border-radius: 4px; padding: 8px 10px; }
.q-metric .label { font-size: 9px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.06em; }
.q-metric .value { font-family: var(--mono); font-size: 14px; font-weight: 600; margin-top: 2px; }
.q-metric .value.bull { color: var(--green); }
.q-metric .value.bear { color: var(--red); }
.q-metric .value.neut { color: var(--yellow); }

.q-ladder { display: flex; flex-direction: column; gap: 3px; }
.q-ladder-row { display: grid; grid-template-columns: 28px 1fr 50px; align-items: center; gap: 8px; padding: 4px 6px; border-radius: 3px; background: var(--surface2); font-family: var(--mono); font-size: 11px; }
.q-ladder-row .rank { color: var(--text-muted); font-weight: 600; }
.q-ladder-row .sym { color: var(--text); font-weight: 500; }
.q-ladder-row .score { text-align: right; font-weight: 700; }
.q-ladder-row .score.high { color: var(--green); }
.q-ladder-row .score.mid { color: var(--yellow); }
.q-ladder-row .score.low { color: var(--red); }

.q-badge { display: inline-flex; align-items: center; padding: 2px 8px; border-radius: 3px; font-family: var(--mono); font-size: 10px; font-weight: 700; letter-spacing: 0.04em; }
.q-badge.buy { background: var(--green-soft); color: var(--green); border: 1px solid rgba(0,230,118,0.3); }
body.theme-light .q-badge.buy { border-color: rgba(31,122,77,0.3); }
.q-badge.sell { background: var(--red-soft); color: var(--red); border: 1px solid rgba(255,23,68,0.3); }
body.theme-light .q-badge.sell { border-color: rgba(179,58,58,0.3); }
.q-badge.neut { background: rgba(255,234,0,0.12); color: var(--yellow); border: 1px solid rgba(255,234,0,0.25); }
body.theme-light .q-badge.neut { background: rgba(181,133,31,0.12); border-color: rgba(181,133,31,0.3); }

.q-tape { font-family: var(--mono); font-size: 11px; }
.q-tape-row { display: grid; grid-template-columns: 54px 1fr 60px; gap: 6px; padding: 3px 0; border-bottom: 1px solid var(--border); }
.q-tape-row .time { color: var(--text-muted); }
.q-tape-row .msg { color: var(--text-dim); }
.q-tape-row .side.buy { color: var(--green); }
.q-tape-row .side.sell { color: var(--red); }

/* Live activity feed */
.q-activity {
  font-family: var(--mono); font-size: 11px; max-height: 120px; overflow-y: auto;
  background: var(--surface2); border: 1px solid var(--border); border-radius: 4px; padding: 6px 8px;
}
.q-activity-row { padding: 2px 0; color: var(--text-dim); border-bottom: 1px solid var(--border); }
.q-activity-row .tag { color: var(--cyan); margin-right: 6px; }
.q-activity-row.work .tag { color: var(--yellow); }
.q-activity-row.done .tag { color: var(--green); }
.q-activity-row.err .tag { color: var(--red); }
.q-activity-banner {
  font-family: var(--mono); font-size: 11px; padding: 6px 12px;
  background: var(--surface2); border-bottom: 1px solid var(--border);
  color: var(--text-dim); display: flex; gap: 12px; align-items: center; flex-wrap: wrap;
}
.q-activity-banner .live { color: var(--cyan); font-weight: 600; }
.q-activity-banner .sym { color: var(--text); font-weight: 600; }

.q-input, .q-select { background: var(--surface3); border: 1px solid var(--border); color: var(--text); border-radius: 4px; padding: 6px 10px; font-size: 12px; width: 100%; outline: none; }
.q-input:focus, .q-select:focus { border-color: var(--cyan); box-shadow: 0 0 0 1px color-mix(in srgb, var(--cyan) 25%, transparent); }
.q-btn { background: var(--surface3); border: 1px solid var(--border-bright); color: var(--text); border-radius: 4px; padding: 7px 14px; font-size: 11px; font-weight: 600; letter-spacing: 0.04em; transition: all 0.15s; }
.q-btn:hover { background: var(--border); border-color: var(--cyan); color: var(--cyan); }
.q-btn.primary { background: var(--btn-primary-bg); border-color: var(--btn-primary-border); color: var(--btn-primary-color); }
.q-btn.primary:hover { filter: brightness(1.08); }
.q-btn.danger { background: var(--red-soft); border-color: var(--red); color: var(--red); }

.q-section { font-size: 10px; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; color: var(--text-muted); margin: 12px 0 6px; }
.q-hint { font-size: 10px; color: var(--text-muted); margin-bottom: 6px; }

.q-center { display: flex; flex-direction: column; overflow: hidden; }
.q-center-top { display: grid; grid-template-columns: 1fr 1fr; gap: 1px; background: var(--border); flex: 1; min-height: 0; }

.q-footer { height: 28px; background: var(--surface); border-top: 1px solid var(--border); display: flex; align-items: center; padding: 0 12px; font-family: var(--mono); font-size: 10px; color: var(--text-muted); flex-shrink: 0; gap: 16px; }

.Select-control, .Select-menu-outer { background: var(--surface3) !important; border-color: var(--border) !important; color: var(--text) !important; }
.Select-value-label, .Select-placeholder { color: var(--text) !important; }

/* Watchlist */
.q-wl-item { display:flex; align-items:center; justify-content:space-between; padding:4px 8px; border-radius:3px; background:var(--surface2); border:1px solid var(--border); margin-bottom:3px; }
.q-wl-ticker { font-family:var(--mono); font-size:12px; font-weight:600; color:var(--cyan); }
.q-wl-actions { display:flex; gap:2px; }
.q-wl-btn { background:none; border:none; color:var(--text-muted); cursor:pointer; padding:2px 5px; font-size:11px; border-radius:2px; }
.q-wl-btn:hover { color:var(--cyan); background:var(--surface3); }

/* News feed */
.q-news-item { padding:6px 0; border-bottom:1px solid var(--border); }
.q-news-item:last-child { border-bottom:none; }
.q-news-title { font-size:11px; color:var(--text); line-height:1.45; margin-bottom:4px; }
.q-news-tickers { display:flex; flex-wrap:wrap; gap:3px; }
.q-news-chip { background:rgba(0,229,255,0.07); border:1px solid rgba(0,229,255,0.25); color:var(--cyan); border-radius:3px; padding:1px 7px; font-family:var(--mono); font-size:9px; font-weight:600; cursor:pointer; }
.q-news-chip:hover { background:rgba(0,229,255,0.15); border-color:var(--cyan); }
body.theme-light .q-news-chip { background:rgba(31,79,179,0.07); border-color:rgba(31,79,179,0.3); }
.q-src-badge { font-size:9px; color:var(--text-muted); font-family:var(--mono); letter-spacing:0.03em; }

/* Trending row with +WL button */
.q-trend-row { display:flex; align-items:center; justify-content:space-between; padding:3px 0; border-bottom:1px solid var(--border); }
.q-trend-info { display:flex; align-items:center; gap:0; flex:1; min-width:0; }
.q-wl-add { background:var(--surface3); border:1px solid var(--border); color:var(--text-muted); border-radius:2px; padding:1px 5px; font-size:9px; cursor:pointer; white-space:nowrap; flex-shrink:0; margin-left:4px; }
.q-wl-add:hover { border-color:var(--cyan); color:var(--cyan); }

/* Ticker detail drawer */
.q-drawer { position:fixed; top:0; right:0; width:320px; height:100vh; background:var(--surface); border-left:1px solid var(--border); z-index:1000; padding:16px; overflow-y:auto; box-shadow:-4px 0 24px rgba(0,0,0,0.5); transition:transform 0.2s ease; }
.q-drawer-hidden { transform:translateX(100%); pointer-events:none; }
.q-drawer-inner { display:flex; flex-direction:column; gap:4px; }
"""
