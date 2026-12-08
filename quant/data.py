"""Data fetching layer: yfinance primary, optional Alpaca / Alpha Vantage."""
from __future__ import annotations

import os
from datetime import date, timedelta
from typing import Optional

import pandas as pd
import yfinance as yf
import requests

_PERIOD_DAYS = {"1mo": 30, "3mo": 90, "6mo": 180, "1y": 365, "2y": 730, "5y": 1825}
_av_key: str = os.environ.get("ALPHA_VANTAGE_KEY", "")
_alpaca_data_creds: dict = {}


def set_av_key(key: str) -> None:
    global _av_key
    _av_key = key


def set_alpaca_creds(key: str, secret: str) -> None:
    global _alpaca_data_creds
    _alpaca_data_creds = {"key": key, "secret": secret}


def _fix_yf(data: pd.DataFrame) -> pd.DataFrame:
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    for col in ["Close", "Open", "High", "Low", "Volume"]:
        if col in data.columns and isinstance(data[col], pd.DataFrame):
            data[col] = data[col].squeeze()
    return data


def _get_bars_yf(ticker: str, period: str) -> pd.DataFrame:
    data = yf.download(ticker, period=period, progress=False, auto_adjust=True)
    if data is None or data.empty:
        raise ValueError(f"No data for {ticker}")
    data = _fix_yf(data)
    return data[["Open", "High", "Low", "Close", "Volume"]].dropna()


def _get_bars_av(ticker: str, period: str) -> pd.DataFrame:
    if not _av_key:
        raise ValueError("Alpha Vantage key not set")
    outputsize = "full" if _PERIOD_DAYS.get(period, 365) > 100 else "compact"
    url = (
        f"https://www.alphavantage.co/query"
        f"?function=TIME_SERIES_DAILY_ADJUSTED&symbol={ticker}"
        f"&outputsize={outputsize}&apikey={_av_key}"
    )
    r = requests.get(url, timeout=10)
    r.raise_for_status()
    series = r.json().get("Time Series (Daily)", {})
    if not series:
        raise ValueError("No data from Alpha Vantage")
    cutoff = date.today() - timedelta(days=_PERIOD_DAYS.get(period, 365))
    rows = []
    for ds, v in series.items():
        d = date.fromisoformat(ds)
        if d < cutoff:
            continue
        rows.append(
            {
                "Date": pd.Timestamp(ds),
                "Open": float(v["1. open"]),
                "High": float(v["2. high"]),
                "Low": float(v["3. low"]),
                "Close": float(v["5. adjusted close"]),
                "Volume": float(v["6. volume"]),
            }
        )
    if not rows:
        raise ValueError("Empty Alpha Vantage result")
    df = pd.DataFrame(rows).set_index("Date").sort_index()
    return df[["Open", "High", "Low", "Close", "Volume"]].dropna()


def get_stock_bars(ticker: str, period: str = "1y") -> pd.DataFrame:
    """Return OHLCV DataFrame. Checks Neon cache first, then Alpha Vantage, then yfinance."""
    ticker = ticker.upper().strip()
    # Try DB cache
    try:
        from quant.cache import get_ohlcv, save_ohlcv
        cached = get_ohlcv(ticker, period)
        if cached:
            df = pd.DataFrame(cached)
            df["bar_date"] = pd.to_datetime(df["bar_date"])
            df = df.set_index("bar_date").rename(columns={
                "open": "Open", "high": "High", "low": "Low",
                "close": "Close", "volume": "Volume"
            })[["Open", "High", "Low", "Close", "Volume"]]
            return df
    except Exception:
        pass
    # Fetch from API and write to cache
    if _av_key:
        try:
            df = _get_bars_av(ticker, period)
            if not df.empty:
                try:
                    from quant.cache import save_ohlcv
                    save_ohlcv(ticker, period, df)
                except Exception:
                    pass
            return df
        except Exception:
            pass
    df = _get_bars_yf(ticker, period)
    if not df.empty:
        try:
            from quant.cache import save_ohlcv
            save_ohlcv(ticker, period, df)
        except Exception:
            pass
    return df


def get_latest_price(ticker: str) -> float:
    try:
        t = yf.Ticker(ticker)
        hist = t.history(period="1d")
        if not hist.empty:
            return float(hist["Close"].iloc[-1])
    except Exception:
        pass
    return 0.0
