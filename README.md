# Million Dollar Algo

**High-density quant research & paper-trading terminal**

A dark, multi-panel trading workspace inspired by professional quant systems. Built with Dash + Plotly.

> This is a **research and paper-trading tool**. It is not financial advice and does not guarantee profits.

## Features

- **Dense cyberpunk-style UI** — multi-panel layout with live-updating metrics
- **Multi-factor signal engine**
  - Hurst exponent (trend vs mean-reversion)
  - Hidden Markov Model regime detection (Bull / Bear)
  - EMA-50 trend filter
  - Volatility regime
- **Risk tools** — VaR-based stop-loss, reward:risk targets, Black-Scholes options calculator
- **Stock discovery** — Finviz screeners (Momentum, Breakout, Reversal, Short, S&P 500, NASDAQ 100)
- **Live visuals**
  - Wallet / equity ticker
  - Score ladder
  - Regime heatmap
  - Multiple chart panels
  - Trade / agent log tape
- **Alpaca integration** — paper & live order placement (optional)
- **News panel** — Finviz + CNBC + optional Seeking Alpha

## Quick Start

```bash
git clone https://github.com/radhatimsina/million-dollar-algo.git
cd million-dollar-algo
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Then open **http://localhost:8050**

### Deploy on Render

The repo includes `render.yaml` and a `Procfile`. Connect the repo to Render and it will deploy automatically.

## Project Structure

```
million-dollar-algo/
├── app.py                 # Main entry point + layout
├── quant/
│   ├── analysis.py        # Signal engine (HMM, Hurst, VaR, etc.)
│   ├── data.py            # Data fetching (yfinance / Alpaca / Alpha Vantage)
│   └── risk.py            # Risk & options calculators
├── ui/
│   ├── components.py      # Reusable panels & cards
│   ├── theme.py           # Colors, CSS, cyberpunk theme
│   └── layout.py          # Full dashboard layout
├── requirements.txt
├── Procfile
├── render.yaml
└── README.md
```

## Disclaimer

This software is for educational and research purposes only. Trading involves substantial risk of loss. Past performance (including simulated results) is not indicative of future results. Use at your own risk.

## License

MIT
