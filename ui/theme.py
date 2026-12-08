"""
Cyberpunk / quant terminal theme for Million Dollar Algo.
Dark background, neon accents, dense information design.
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

# CSS injected into the Dash app
CYBER_CSS = """
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;500;600;700&family=Inter:wght@300;400;500;600;700&display=swap');

:root {
  --bg: #0a0e14;
  --surface: #111820;
  --surface2: #161e28;
  --surface3: #1c2633;
  --border: #243041;
  --border-bright: #2f3f55;
  --text: #e6edf5;
  --text-dim: #8b9bb4;
  --text-muted: #5c6b82;
  --green: #00e676;
  --green-dim: #00c853;
  --red: #ff1744;
  --red-dim: #d50000;
  --yellow: #ffea00;
  --cyan: #00e5ff;
  --purple: #d500f9;
  --orange: #ff9100;
  --blue: #2979ff;
  --mono: "JetBrains Mono", ui-monospace, monospace;
  --sans: "Inter", -apple-system, system-ui, sans-serif;
}

*, *::before, *::after { box-sizing: border-box; }
html, body { margin: 0; padding: 0; height: 100%; background: var(--bg); color: var(--text); font-family: var(--sans); font-size: 12px; line-height: 1.35; -webkit-font-smoothing: antialiased; }
button { font-family: inherit; cursor: pointer; }
input, select, textarea { font-family: inherit; }

::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-thumb { background: #2f3f55; border-radius: 3px; }
::-webkit-scrollbar-track { background: transparent; }

/* ── Layout shell ─────────────────────────────────────────── */
.q-shell { display: flex; flex-direction: column; height: 100vh; overflow: hidden; background: var(--bg); }
.q-header { display: flex; align-items: center; justify-content: space-between; padding: 6px 14px; background: var(--surface); border-bottom: 1px solid var(--border); height: 42px; flex-shrink: 0; }
.q-brand { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 13px; letter-spacing: 0.04em; }
.q-brand-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--green); box-shadow: 0 0 8px var(--green); animation: pulse 2s infinite; }
@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.45} }
.q-header-right { display: flex; align-items: center; gap: 16px; }
.q-status-pill { display: flex; align-items: center; gap: 6px; font-family: var(--mono); font-size: 11px; color: var(--text-dim); }
.q-status-dot { width: 6px; height: 6px; border-radius: 50%; }
.q-status-dot.open { background: var(--green); box-shadow: 0 0 6px var(--green); }
.q-status-dot.closed { background: var(--red); }
.q-status-dot.wait { background: var(--yellow); }

/* ── Main grid ────────────────────────────────────────────── */
.q-main { display: grid; grid-template-columns: 280px 1fr 300px; grid-template-rows: 1fr; flex: 1; overflow: hidden; gap: 1px; background: var(--border); }
.q-panel { background: var(--surface); overflow: auto; display: flex; flex-direction: column; }
.q-panel-header { padding: 8px 12px; font-size: 10px; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; color: var(--text-muted); border-bottom: 1px solid var(--border); background: var(--surface2); flex-shrink: 0; display: flex; align-items: center; justify-content: space-between; }
.q-panel-body { padding: 10px; flex: 1; overflow: auto; }

/* ── Wallet ticker ────────────────────────────────────────── */
.q-wallet { font-family: var(--mono); }
.q-wallet-label { font-size: 10px; color: var(--text-muted); letter-spacing: 0.06em; }
.q-wallet-value { font-size: 22px; font-weight: 700; color: var(--green); text-shadow: 0 0 12px rgba(0,230,118,0.35); letter-spacing: -0.02em; }
.q-wallet-delta { font-size: 12px; color: var(--green); margin-top: 2px; }

/* ── Metric chips ─────────────────────────────────────────── */
.q-metrics { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
.q-metric { background: var(--surface2); border: 1px solid var(--border); border-radius: 4px; padding: 8px 10px; }
.q-metric .label { font-size: 9px; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.06em; }
.q-metric .value { font-family: var(--mono); font-size: 14px; font-weight: 600; margin-top: 2px; }
.q-metric .value.bull { color: var(--green); }
.q-metric .value.bear { color: var(--red); }
.q-metric .value.neut { color: var(--yellow); }

/* ── Score ladder ─────────────────────────────────────────── */
.q-ladder { display: flex; flex-direction: column; gap: 3px; }
.q-ladder-row { display: grid; grid-template-columns: 28px 1fr 50px; align-items: center; gap: 8px; padding: 4px 6px; border-radius: 3px; background: var(--surface2); font-family: var(--mono); font-size: 11px; }
.q-ladder-row .rank { color: var(--text-muted); font-weight: 600; }
.q-ladder-row .sym { color: var(--text); font-weight: 500; }
.q-ladder-row .score { text-align: right; font-weight: 700; }
.q-ladder-row .score.high { color: var(--green); }
.q-ladder-row .score.mid { color: var(--yellow); }
.q-ladder-row .score.low { color: var(--red); }

/* ── Signal badge ─────────────────────────────────────────── */
.q-badge { display: inline-flex; align-items: center; padding: 2px 8px; border-radius: 3px; font-family: var(--mono); font-size: 10px; font-weight: 700; letter-spacing: 0.04em; }
.q-badge.buy { background: var(--green-soft); color: var(--green); border: 1px solid rgba(0,230,118,0.3); }
.q-badge.sell { background: var(--red-soft); color: var(--red); border: 1px solid rgba(255,23,68,0.3); }
.q-badge.neut { background: rgba(255,234,0,0.12); color: var(--yellow); border: 1px solid rgba(255,234,0,0.25); }

/* ── Trade tape ───────────────────────────────────────────── */
.q-tape { font-family: var(--mono); font-size: 11px; }
.q-tape-row { display: grid; grid-template-columns: 54px 1fr 60px; gap: 6px; padding: 3px 0; border-bottom: 1px solid rgba(36,48,65,0.6); }
.q-tape-row .time { color: var(--text-muted); }
.q-tape-row .msg { color: var(--text-dim); }
.q-tape-row .side.buy { color: var(--green); }
.q-tape-row .side.sell { color: var(--red); }

/* ── Controls ─────────────────────────────────────────────── */
.q-input, .q-select { background: var(--surface3); border: 1px solid var(--border); color: var(--text); border-radius: 4px; padding: 6px 10px; font-size: 12px; width: 100%; outline: none; }
.q-input:focus, .q-select:focus { border-color: var(--cyan); box-shadow: 0 0 0 1px rgba(0,229,255,0.2); }
.q-btn { background: var(--surface3); border: 1px solid var(--border-bright); color: var(--text); border-radius: 4px; padding: 7px 14px; font-size: 11px; font-weight: 600; letter-spacing: 0.04em; transition: all 0.15s; }
.q-btn:hover { background: var(--border); border-color: var(--cyan); color: var(--cyan); }
.q-btn.primary { background: rgba(0,229,255,0.12); border-color: var(--cyan); color: var(--cyan); }
.q-btn.primary:hover { background: rgba(0,229,255,0.22); }
.q-btn.danger { background: rgba(255,23,68,0.1); border-color: var(--red); color: var(--red); }

/* ── Section labels ───────────────────────────────────────── */
.q-section { font-size: 10px; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; color: var(--text-muted); margin: 12px 0 6px; }

/* ── Chart containers ─────────────────────────────────────── */
.q-chart-box { background: var(--surface2); border: 1px solid var(--border); border-radius: 4px; overflow: hidden; margin-bottom: 8px; }

/* ── Center column ────────────────────────────────────────── */
.q-center { display: flex; flex-direction: column; overflow: hidden; }
.q-center-top { display: grid; grid-template-columns: 1fr 1fr; gap: 1px; background: var(--border); flex: 1; min-height: 0; }
.q-center-bottom { height: 180px; border-top: 1px solid var(--border); overflow: hidden; }

/* ── Neural-ish orb placeholder ───────────────────────────── */
.q-orb { width: 100%; height: 160px; display: flex; align-items: center; justify-content: center; position: relative; }
.q-orb-ring { width: 120px; height: 120px; border-radius: 50%; border: 1px solid rgba(0,229,255,0.25); box-shadow: 0 0 40px rgba(0,229,255,0.08), inset 0 0 30px rgba(0,229,255,0.05); display: flex; align-items: center; justify-content: center; animation: spin 18s linear infinite; }
.q-orb-core { width: 48px; height: 48px; border-radius: 50%; background: radial-gradient(circle at 30% 30%, #00e5ff, #006064); box-shadow: 0 0 24px rgba(0,229,255,0.5); }
@keyframes spin { from{transform:rotate(0deg)} to{transform:rotate(360deg)} }

/* ── Footer bar ───────────────────────────────────────────── */
.q-footer { height: 28px; background: var(--surface); border-top: 1px solid var(--border); display: flex; align-items: center; padding: 0 12px; font-family: var(--mono); font-size: 10px; color: var(--text-muted); flex-shrink: 0; gap: 16px; }
"""
