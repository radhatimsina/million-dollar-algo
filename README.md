# Million Dollar Algo

**High-density quant research & paper/live trading terminal**

Dark multi-panel workspace with multi-factor signals, trending discovery, Alpaca trading, risk controls, and optional auto-trade.

> Research / paper-trading tool. Not financial advice. No profit guarantee.

## Features

### Signals
- Hurst exponent, HMM Bull/Bear regime, EMA-50, RSI, MACD, momentum
- Composite BUY / SELL / NEUT + 0–100 score

### Discovery
- **Trending panel** — Reddit WSB + News headlines → ranked tickers
- One-click **Scan Trending** through the signal engine

### Trading (Alpaca)
- Paper + Live connect
- Market orders + **bracket orders** (entry + stop-loss + take-profit)
- Positions with unrealized P&amp;L

### Risk engine
- Risk % per trade → position sizing
- Max position %, max open positions
- Min score to trade
- Daily loss circuit breaker
- Market-hours filter
- Already-holding check

### Autonomy (paper-first)
- Auto-trade toggle
- Scheduled scan pipeline (trending → filter → size → bracket)
- Trade journal + paper performance (win rate, avg PnL, etc.)

## Quick Start

```bash
git clone https://github.com/radhatimsina/million-dollar-algo.git
cd million-dollar-algo
python -m venv venv &amp;&amp; source venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open http://localhost:8050

### Render

Start command:

```bash
gunicorn app:server --workers 1 --threads 4 --timeout 120 --bind 0.0.0.0:$PORT
```

## Project layout

```
app.py                 # Dash terminal UI
quant/
  analysis.py          # Signal engine
  data.py              # Market data
  trading.py           # Alpaca + brackets
  risk_engine.py       # Sizing, limits, journal
  autotrader.py        # Auto-scan → trade pipeline
  trending.py          # Reddit + News trending
ui/theme.py            # Cyberpunk theme
```

## Safety

1. Start on **Alpaca Paper** only
2. Keep auto-trade **OFF** until you understand the signals
3. Use small risk % (0.5–1%) and low max positions
4. Review the journal / performance panel often

## Disclaimer

Educational use only. Trading involves substantial risk of loss.
