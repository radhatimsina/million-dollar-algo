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

# Shared server-side Alpaca data credentials (data-only, not trading)
_SHARED_ALPACA_KEY: str = os.environ.get("APCA_API_KEY_ID", "")
_SHARED_ALPACA_SECRET: str = os.environ.get("APCA_API_SECRET_KEY", "")

_alpaca_data_creds: dict = {}
if _SHARED_ALPACA_KEY and _SHARED_ALPACA_SECRET:
    _alpaca_data_creds = {"key": _SHARED_ALPACA_KEY, "secret": _SHARED_ALPACA_SECRET}


def set_av_key(key: str) -> None:
    global _av_key
    _av_key = key


def set_alpaca_creds(key: str, secret: str) -> None:
    """Set per-user Alpaca creds (overrides shared env var creds for this process)."""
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


def _get_bars_alpaca(ticker: str, period: str) -> pd.DataFrame:
    """Fetch OHLCV bars from Alpaca Data API v2."""
    if not _alpaca_data_creds:
        raise ValueError("Alpaca creds not set")
    days = _PERIOD_DAYS.get(period, 365)
    start = (date.today() - timedelta(days=days)).isoformat()
    url = f"https://data.alpaca.markets/v2/stocks/{ticker}/bars"
    headers = {
        "APCA-API-KEY-ID": _alpaca_data_creds["key"],
        "APCA-API-SECRET-KEY": _alpaca_data_creds["secret"],
    }
    params = {"timeframe": "1Day", "start": start, "limit": 10000, "adjustment": "all"}
    rows = []
    next_token = None
    while True:
        if next_token:
            params["page_token"] = next_token
        r = requests.get(url, headers=headers, params=params, timeout=15)
        r.raise_for_status()
        data = r.json()
        for bar in data.get("bars", []):
            rows.append({
                "Date": pd.Timestamp(bar["t"]),
                "Open": bar["o"], "High": bar["h"],
                "Low": bar["l"], "Close": bar["c"], "Volume": bar["v"],
            })
        next_token = data.get("next_page_token")
        if not next_token:
            break
    if not rows:
        raise ValueError(f"No Alpaca data for {ticker}")
    df = pd.DataFrame(rows).set_index("Date").sort_index()
    return df[["Open", "High", "Low", "Close", "Volume"]].dropna()


def _get_latest_price_alpaca(ticker: str) -> float:
    """Fetch latest trade price from Alpaca."""
    if not _alpaca_data_creds:
        raise ValueError("Alpaca creds not set")
    url = f"https://data.alpaca.markets/v2/stocks/{ticker}/trades/latest"
    headers = {
        "APCA-API-KEY-ID": _alpaca_data_creds["key"],
        "APCA-API-SECRET-KEY": _alpaca_data_creds["secret"],
    }
    r = requests.get(url, headers=headers, timeout=10)
    r.raise_for_status()
    return float(r.json()["trade"]["p"])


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
    """Return OHLCV DataFrame. Checks Neon cache, then Alpaca, Alpha Vantage, yfinance."""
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
    # Fetch from API and write to cache (Alpaca → Alpha Vantage → yfinance)
    for fetcher in (
        (_alpaca_data_creds, _get_bars_alpaca),
        (_av_key, _get_bars_av),
        (True, _get_bars_yf),
    ):
        guard, fn = fetcher
        if not guard:
            continue
        try:
            df = fn(ticker, period)
            if not df.empty:
                try:
                    from quant.cache import save_ohlcv
                    save_ohlcv(ticker, period, df)
                except Exception:
                    pass
                return df
        except Exception:
            continue
    raise ValueError(f"Could not fetch data for {ticker}")


def get_latest_price(ticker: str) -> float:
    if _alpaca_data_creds:
        try:
            return _get_latest_price_alpaca(ticker)
        except Exception:
            pass
    try:
        t = yf.Ticker(ticker)
        hist = t.history(period="1d")
        if not hist.empty:
            return float(hist["Close"].iloc[-1])
    except Exception:
        pass
    return 0.0
