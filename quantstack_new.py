import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import dash
from dash import dcc, html, Input, Output, State, ALL, callback_context, no_update
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yfinance as yf
import pandas as pd
import numpy as np
from hurst import compute_Hc
from datetime import datetime
import warnings
from sklearn.preprocessing import StandardScaler
from hmmlearn.hmm import GaussianHMM
from scipy.stats import norm
import feedparser
import requests

try:
    from finvizfinance.screener.overview import Overview as FVOverview
    from finvizfinance.quote import finvizfinance as FVQuote
    HAS_FINVIZ = True
except ImportError:
    HAS_FINVIZ = False

SEEKING_ALPHA_API_KEY = os.environ.get("SEEKING_ALPHA_API_KEY", "")

try:
    from alpaca.trading.client import TradingClient
    from alpaca.trading.requests import MarketOrderRequest, GetOrdersRequest
    from alpaca.trading.enums import OrderSide, TimeInForce, QueryOrderStatus
    HAS_ALPACA = True
except ImportError:
    HAS_ALPACA = False

try:
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest, StockLatestQuoteRequest
    from alpaca.data.timeframe import TimeFrame
    HAS_ALPACA_DATA = True
except ImportError:
    HAS_ALPACA_DATA = False

# Populated by connect_alpaca callback when user enters valid keys
_alpaca_data_creds: dict = {}

# Populated by connect_av callback when user enters a valid Alpha Vantage key
_av_key: str = ""

_PERIOD_DAYS = {"1d":1,"1wk":7,"1mo":30,"3mo":90,"6mo":180,"1y":365,"2y":730,"5y":1825}

# Trade-style presets for autonomous agent
_TRADE_STYLES = {
    "day":   {"label":"Day Trade",  "period":"1wk", "hdays":1,  "rratio":1.5, "scan_interval":5},
    "swing": {"label":"Short Term", "period":"3mo", "hdays":10, "rratio":2.0, "scan_interval":15},
    "long":  {"label":"Long Term",  "period":"1y",  "hdays":30, "rratio":3.0, "scan_interval":60},
}


def _get_bars_alphavantage(ticker: str, period: str) -> "pd.DataFrame":
    """Fetch daily OHLCV from Alpha Vantage (free tier, 25 req/day)."""
    import datetime as _dt, requests as _req
    outputsize = "full" if _PERIOD_DAYS.get(period, 365) > 100 else "compact"
    url = (f"https://www.alphavantage.co/query"
           f"?function=TIME_SERIES_DAILY_ADJUSTED"
           f"&symbol={ticker}&outputsize={outputsize}"
           f"&apikey={_av_key}")
    r = _req.get(url, timeout=10)
    r.raise_for_status()
    data = r.json().get("Time Series (Daily)", {})
    if not data:
        raise ValueError("No data returned from Alpha Vantage")
    rows = []
    cutoff = _dt.date.today() - _dt.timedelta(days=_PERIOD_DAYS.get(period, 365))
    for date_str, v in data.items():
        d = _dt.date.fromisoformat(date_str)
        if d < cutoff:
            continue
        rows.append({
            "Date":   pd.Timestamp(date_str),
            "Open":   float(v["1. open"]),
            "High":   float(v["2. high"]),
            "Low":    float(v["3. low"]),
            "Close":  float(v["5. adjusted close"]),
            "Volume": float(v["6. volume"]),
        })
    if not rows:
        raise ValueError("Empty result from Alpha Vantage")
    df = pd.DataFrame(rows).set_index("Date").sort_index()
    return df[["Open","High","Low","Close","Volume"]].dropna()


def _get_latest_price_alphavantage(ticker: str) -> float:
    """Fetch latest quote from Alpha Vantage Global Quote endpoint."""
    import requests as _req
    url = (f"https://www.alphavantage.co/query"
           f"?function=GLOBAL_QUOTE&symbol={ticker}&apikey={_av_key}")
    r = _req.get(url, timeout=8)
    r.raise_for_status()
    price_str = r.json().get("Global Quote", {}).get("05. price", "")
    return float(price_str) if price_str else 0.0


def get_stock_bars(ticker: str, period: str = "1y") -> "pd.DataFrame":
    """Return OHLCV DataFrame. Priority: Alpaca RT → Alpha Vantage → yfinance."""
    import datetime as _dt
    if _alpaca_data_creds.get("key") and HAS_ALPACA_DATA:
        try:
            days  = _PERIOD_DAYS.get(period, 365)
            start = _dt.datetime.utcnow() - _dt.timedelta(days=days)
            dc    = StockHistoricalDataClient(
                        _alpaca_data_creds["key"], _alpaca_data_creds["secret"])
            req   = StockBarsRequest(symbol_or_symbols=ticker,
                                     timeframe=TimeFrame.Day, start=start)
            df = dc.get_stock_bars(req).df
            if isinstance(df.index, pd.MultiIndex):
                df = df.xs(ticker, level=0)
            df.index = pd.to_datetime(df.index, utc=True).tz_localize(None)
            df = df.rename(columns={"open":"Open","high":"High","low":"Low",
                                    "close":"Close","volume":"Volume"})
            return df[["Open","High","Low","Close","Volume"]].dropna()
        except Exception:
            pass  # fall through
    if _av_key:
        try:
            return _get_bars_alphavantage(ticker, period)
        except Exception:
            pass  # fall through to yfinance
    # Short periods need explicit date range + daily interval (yfinance returns
    # intraday data when period is "1d" or "5d" without an interval override).
    if period in ("1d", "1wk"):
        import datetime as _dt
        lookback = _PERIOD_DAYS[period] + 5  # +5 covers weekends / holidays
        start = (_dt.date.today() - _dt.timedelta(days=lookback)).isoformat()
        end   = _dt.date.today().isoformat()
        return _fix_yf(yf.download(ticker, start=start, end=end,
                                   interval="1d", progress=False))
    return _fix_yf(yf.download(ticker, period=period, progress=False))


def get_latest_price(ticker: str) -> float:
    """Return latest price. Priority: Alpaca RT → Alpha Vantage → yfinance."""
    if _alpaca_data_creds.get("key") and HAS_ALPACA_DATA:
        try:
            dc  = StockHistoricalDataClient(
                      _alpaca_data_creds["key"], _alpaca_data_creds["secret"])
            req = StockLatestQuoteRequest(symbol_or_symbols=ticker)
            q   = dc.get_stock_latest_quote(req)[ticker]
            bid, ask = float(q.bid_price or 0), float(q.ask_price or 0)
            if bid > 0 and ask > 0:
                return (bid + ask) / 2
            return ask or bid or 0.0
        except Exception:
            pass
    if _av_key:
        try:
            p = _get_latest_price_alphavantage(ticker)
            if p > 0:
                return p
        except Exception:
            pass
    try:
        return float(yf.Ticker(ticker).fast_info.last_price)
    except Exception:
        return 0.0


def data_source_label() -> str:
    """Return short label shown in the UI."""
    if _alpaca_data_creds.get("key") and HAS_ALPACA_DATA:
        return "Alpaca RT"
    if _av_key:
        return "AlphaVantage"
    return "Yahoo 15m"


def _data_source_pill():
    """Colored status pill for the agent bar showing active data source."""
    if _alpaca_data_creds.get("key") and HAS_ALPACA_DATA:
        return html.Span([
            html.Span("●", style={"color":"#22c55e","marginRight":4}),
            "Alpaca RT",
        ], className="qs-agent-pill", style={"color":"#22c55e"})
    if _av_key:
        return html.Span([
            html.Span("●", style={"color":"#818cf8","marginRight":4}),
            "AlphaVantage",
        ], className="qs-agent-pill",
           style={"color":"#818cf8",
                  "border":"1px solid rgba(129,140,248,.35)",
                  "borderRadius":"3px","padding":"1px 6px",
                  "background":"rgba(129,140,248,.08)"})
    return html.Span([
        html.Span("●", style={"color":"#f59e0b","marginRight":4}),
        "Yahoo 15m",
    ], className="qs-agent-pill", style={"color":"var(--muted)"})

warnings.filterwarnings("ignore")

# ── Persisted settings (survives app close/reopen) ────────────────────────────

SETTINGS_DIR  = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "MillionDollarAlgo")
SETTINGS_FILE = os.path.join(SETTINGS_DIR, "settings.json")

def load_settings():
    try:
        with open(SETTINGS_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return {}

def save_settings(data):
    try:
        os.makedirs(SETTINGS_DIR, exist_ok=True)
        with open(SETTINGS_FILE, "w") as f:
            json.dump(data, f)
    except Exception:
        pass

_saved_settings = load_settings()
_saved_tickers  = _saved_settings.get("tickers", "AAPL,MSFT,AMZN")

app = dash.Dash(__name__, suppress_callback_exceptions=True, serve_locally=False)
app.title = "Million Dollar Algo"
server = app.server  # for gunicorn / Railway

_scan_cache   = {}   # ticker -> full result dict (includes DataFrame)
_ticker_cache = {}   # (ticker, period) -> (result, timestamp)
_news_cache   = {}   # key -> (data, timestamp)
_TICKER_TTL   = 300  # 5 min — reuse yfinance data if same ticker scanned recently
_NEWS_TTL     = 600  # 10 min — CNBC/SA don't change every second


def _cached(store, key, ttl, fn):
    """Simple TTL cache: return stored value if fresh, else call fn() and store."""
    now = time.time()
    if key in store and now - store[key][1] < ttl:
        return store[key][0]
    result = fn()
    store[key] = (result, now)
    return result


# ── Market hours helper ───────────────────────────────────────────────────────

def market_status():
    """Return NYSE market status as a dict."""
    import datetime as _dt
    utc_now = _dt.datetime.utcnow()
    # Approximate ET (DST: Mar–Nov = UTC-4, else UTC-5)
    is_dst = 3 <= utc_now.month <= 10
    et_now  = utc_now + _dt.timedelta(hours=-4 if is_dst else -5)
    weekday = et_now.weekday()  # 0=Mon … 6=Sun

    def _fmt(td):
        s = int(td.total_seconds())
        return f"{s//3600}h {(s%3600)//60}m"

    if weekday >= 5:
        days = 7 - weekday
        nxt  = (et_now + _dt.timedelta(days=days)).replace(
                 hour=9, minute=30, second=0, microsecond=0)
        return {"is_open": False, "label": f"Weekend · opens Mon in {_fmt(nxt-et_now)}",
                "dot": "waiting", "et": et_now.strftime("%H:%M ET")}

    open_t  = et_now.replace(hour=9,  minute=30, second=0, microsecond=0)
    close_t = et_now.replace(hour=16, minute=0,  second=0, microsecond=0)

    if et_now < open_t:
        return {"is_open": False, "label": f"Pre-market · opens in {_fmt(open_t-et_now)}",
                "dot": "waiting", "et": et_now.strftime("%H:%M ET")}
    if et_now > close_t:
        nxt = et_now + _dt.timedelta(days=1)
        while nxt.weekday() >= 5:
            nxt += _dt.timedelta(days=1)
        nxt = nxt.replace(hour=9, minute=30, second=0, microsecond=0)
        return {"is_open": False, "label": f"After hours · opens in {_fmt(nxt-et_now)}",
                "dot": "waiting", "et": et_now.strftime("%H:%M ET")}

    return {"is_open": True, "label": f"Market open · closes in {_fmt(close_t-et_now)}",
            "dot": "open", "et": et_now.strftime("%H:%M ET")}


# ── Discover scan modes ───────────────────────────────────────────────────────

DISCOVER_MODES = {
    "momentum": {
        "label": "Momentum",
        "desc":  "Price > SMA20, volume > 500K, USA",
        "filters": {"Price": "Over $5", "Average Volume": "Over 500K",
                    "20-Day Simple Moving Average": "Price above SMA20", "Country": "USA"},
    },
    "breakout": {
        "label": "Breakout (52W High)",
        "desc":  "New 52-week high, strong volume",
        "filters": {"52-Week High/Low": "New High", "Price": "Over $10",
                    "Average Volume": "Over 300K", "Country": "USA"},
    },
    "reversal": {
        "label": "Reversal (Oversold)",
        "desc":  "RSI oversold, potential bounce",
        "filters": {"RSI (14)": "Oversold (30)", "Price": "Over $5",
                    "Average Volume": "Over 200K", "Country": "USA"},
    },
    "short": {
        "label": "Short Setup",
        "desc":  "Overbought RSI, below SMA20",
        "filters": {"20-Day Simple Moving Average": "Price below SMA20",
                    "RSI (14)": "Overbought (70)", "Average Volume": "Over 300K", "Country": "USA"},
    },
    "sp500": {
        "label": "S&P 500 Sweep",
        "desc":  "Full S&P 500 screener",
        "filters": {"Index": "S&P 500", "Average Volume": "Over 1M"},
    },
    "nasdaq": {
        "label": "NASDAQ 100",
        "desc":  "NASDAQ 100 stocks",
        "filters": {"Index": "NASDAQ 100", "Average Volume": "Over 500K"},
    },
}

REG_FILL = {"BULL": "rgba(31,122,77,0.20)", "BEAR": "rgba(179,58,58,0.18)"}
REG_LINE = {"BULL": "#1F7A4D",              "BEAR": "#B33A3A"}
REG_CHIP = {"BULL": "reg-bull", "BEAR": "reg-bear", "NEUT": "reg-neu"}
SIG_CHIP = {"BUY": "sig-buy",  "SELL": "sig-sell",  "NEUT": "sig-neut"}

# ── yfinance helpers ──────────────────────────────────────────────────────────

def _fix_yf(data):
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    for col in ['Close','Open','High','Low','Volume']:
        if col in data.columns and isinstance(data[col], pd.DataFrame):
            data[col] = data[col].squeeze()
    return data

def _dl(ticker, period):
    return get_stock_bars(ticker, period)

# ── Analysis engine ───────────────────────────────────────────────────────────

class StockRiskAnalyzer:
    def __init__(self, ticker):
        self.ticker = ticker
        self.data = get_stock_bars(ticker, "1y")
        self.data['LogReturn'] = np.log(self.data['Close'] / self.data['Close'].shift(1))
        self.data = self.data.dropna()

    def calculate_var_stop_loss(self, holding_days, position_type, confidence_level=0.95):
        daily_vol = float(self.data['LogReturn'].squeeze().std())
        z         = norm.ppf(confidence_level)
        var_pct   = z * daily_vol * np.sqrt(holding_days)
        entry     = float(np.squeeze(self.data['Close'].iloc[-1]))
        stop      = entry*(1-var_pct) if position_type.lower()=='long' else entry*(1+var_pct)
        return {"Stock": self.ticker, "Position": position_type, "Holding Days": holding_days,
                "Confidence Level": confidence_level, "VaR %": round(var_pct*100, 2),
                "Entry Price": round(entry,2), "Stop Loss Price": round(stop,2)}

    def calculate_target_price(self, stop_loss_price, position_type, reward_ratio=2.0):
        entry  = float(np.squeeze(self.data['Close'].iloc[-1]))
        risk   = entry-stop_loss_price if position_type.lower()=='long' else stop_loss_price-entry
        target = entry+reward_ratio*risk if position_type.lower()=='long' else entry-reward_ratio*risk
        return {"Entry Price": round(entry,2), "Stop Loss Price": round(stop_loss_price,2),
                "Risk per Unit": round(risk,2), "Reward Ratio": reward_ratio,
                "Target Price": round(target,2)}


def verify_ticker(ticker):
    try:
        return not get_stock_bars(ticker, "1mo").empty
    except Exception:
        return False


def hurst_exponent(prices):
    if isinstance(prices, (pd.Series, pd.DataFrame)):
        prices = prices.squeeze().values
    try:
        H, _, _ = compute_Hc(prices, kind='price', simplified=True)
        return H
    except:
        return 0.5


def interpret_hurst(h):
    if h < 0.45: return "MEAN-REV"
    if h > 0.55: return "TREND"
    return "RANDOM"


def ema_status(data):
    close = data['Close'].squeeze()
    price = float(close.iloc[-1])
    ema50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1])
    return ("ABOVE" if price > ema50 else "BELOW"), ema50


def volatility_regime(data):
    ret = data['Close'].squeeze().pct_change().dropna()
    vol = ret.rolling(15).std().dropna()
    cur = float(vol.iloc[-1])
    thr = float(vol.median())
    return ("LO_VOL" if cur < thr else "HI_VOL"), cur, thr


def hmm_regime(data):
    try:
        close  = data['Close'].squeeze()
        volume = data['Volume'].squeeze()
        df = pd.DataFrame(index=data.index)
        df['Close']         = close
        df['Return']        = df['Close'].pct_change()
        df['Volatility']    = df['Return'].rolling(10).std()
        df['Volume']        = volume
        df['Volume_Change'] = df['Volume'].pct_change()
        df_clean = df.dropna().replace([np.inf, -np.inf], np.nan).dropna()
        if len(df_clean) < 30:
            return "INSUFF", None, None
        X = StandardScaler().fit_transform(
            df_clean[['Return','Volatility','Volume_Change']])
        best_score, best_model, best_states = -np.inf, None, None
        for seed in range(3):
            m = GaussianHMM(n_components=2, covariance_type="tied",
                            n_iter=150, random_state=seed)
            try:
                m.fit(X); s = m.score(X)
                if s > best_score:
                    best_score, best_model, best_states = s, m, m.predict(X)
            except:
                continue
        if best_model is None:
            return "ERROR", None, None
        df_clean = df_clean.copy()
        df_clean['Regime'] = best_states
        reg_ret    = df_clean.groupby('Regime')['Return'].mean()
        if len(reg_ret) < 2:
            return "INSUFF", None, None
        bull_state = reg_ret.idxmax()
        last_state = df_clean['Regime'].iloc[-1]
        label      = "BULL" if last_state == bull_state else "BEAR"
        regime_labels = df_clean['Regime'].map(
            lambda x: "BULL" if x == bull_state else "BEAR")
        regime_full = regime_labels.reindex(data.index)
        return label, reg_ret[last_state], regime_full
    except:
        return "ERROR", None, None


def check_algo_signal(r):
    try:
        bull = sum([
            r.get("50_ema_status")    == "ABOVE",
            r.get("bull_bear_regime") == "BULL",
            r.get("hurst_exponent", 0) > 0.50,
            r.get("volatility_regime") == "LO_VOL",
        ])
        bear = sum([
            r.get("50_ema_status")    == "BELOW",
            r.get("bull_bear_regime") == "BEAR",
            r.get("hurst_exponent", 1) < 0.50,
            r.get("volatility_regime") == "HI_VOL",
        ])
        if bull >= 3: return "BUY"
        if bear >= 3: return "SELL"
        return "NEUT"
    except:
        return "NEUT"


def analyze_ticker(ticker, period="1y"):
    try:
        data = _dl(ticker, period)
        if len(data) < 2:
            return {"ticker": ticker, "error": "Insufficient data"}
        ema_pos, ema_val               = ema_status(data)
        h                              = hurst_exponent(data['Close'])
        try:
            vol_reg, cur_vol, vol_thr  = volatility_regime(data)
        except Exception:
            vol_reg, cur_vol, vol_thr  = "N/A", 0.0, 0.0
        bb_reg, avg_ret, regime_series = hmm_regime(data)
        price = float(np.squeeze(data['Close'].iloc[-1]))
        result = {
            "ticker": ticker, "current_price": price,
            "50_ema": round(ema_val,2), "50_ema_status": ema_pos,
            "hurst_exponent": round(h,3), "hurst_interpretation": interpret_hurst(h),
            "volatility_regime": vol_reg, "current_volatility": round(cur_vol,4),
            "vol_threshold": round(vol_thr,4), "bull_bear_regime": bb_reg,
            "avg_regime_return": None if avg_ret is None else round(float(avg_ret),4),
            "regime_series": regime_series, "data": data,
        }
        result["algo_signal"] = check_algo_signal(result)
        return result
    except Exception as e:
        return {"ticker": ticker, "error": str(e)}


def perform_sltp_analysis(tickers, holding_days=10, position_type='long', reward_ratio=2.0):
    out = []
    for t in tickers:
        try:
            a   = StockRiskAnalyzer(t)
            v   = a.calculate_var_stop_loss(holding_days, position_type)
            tgt = a.calculate_target_price(v['Stop Loss Price'], position_type, reward_ratio)
            out.append({**v, **tgt})
        except Exception as e:
            out.append({"Stock": t, "Error": str(e)})
    return out

# ── Black-Scholes ─────────────────────────────────────────────────────────────

def black_scholes(S, K, T_days, iv_pct, r_pct, opt_type):
    T     = max(T_days / 365.0, 1e-9)
    sigma = iv_pct / 100.0
    r     = r_pct  / 100.0
    if sigma <= 0 or S <= 0 or K <= 0:
        return None
    sq = np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * sq)
    d2 = d1 - sigma * sq
    disc = np.exp(-r * T)
    N, n = norm.cdf, norm.pdf
    if opt_type == 'call':
        price = S * N(d1) - K * disc * N(d2)
        delta = N(d1)
        theta = (-S * n(d1) * sigma / (2 * sq) - r * K * disc * N(d2)) / 365
        rho   =  K * T * disc * N(d2)  / 100
    else:
        price = K * disc * N(-d2) - S * N(-d1)
        delta = N(d1) - 1
        theta = (-S * n(d1) * sigma / (2 * sq) + r * K * disc * N(-d2)) / 365
        rho   = -K * T * disc * N(-d2) / 100
    gamma = n(d1) / (S * sigma * sq)
    vega  = S * n(d1) * sq / 100
    return dict(price=price, delta=delta, gamma=gamma, theta=theta, vega=vega, rho=rho)

# ── Finviz + News helpers ─────────────────────────────────────────────────────

def get_finviz_screener(mode, max_r=12):
    if not HAS_FINVIZ:
        return []
    try:
        cfg = DISCOVER_MODES.get(mode, DISCOVER_MODES["momentum"])
        fov = FVOverview()
        fov.set_filter(filters_dict=cfg["filters"])
        df = fov.screener_view()
        if df is None or len(df) == 0:
            return []
        return df['Ticker'].tolist()[:max_r]
    except Exception:
        return []


def get_finviz_quote(ticker):
    if not HAS_FINVIZ:
        return {}, []
    try:
        stock = FVQuote(ticker)
        fundament = stock.TickerFundament() or {}
        news_df   = stock.TickerNews()
        news = news_df.head(5).to_dict('records') if news_df is not None and len(news_df) > 0 else []
        return fundament, news
    except Exception:
        return {}, []


def _fetch_cnbc_news(limit=6):
    try:
        feed = feedparser.parse('https://www.cnbc.com/id/100003114/device/rss/rss.html')
        return [{'title': e.get('title', ''), 'link': e.get('link', ''),
                 'published': e.get('published', '')} for e in feed.entries[:limit]]
    except Exception:
        return []


def get_cnbc_news(limit=6):
    return _cached(_news_cache, f"cnbc_{limit}", _NEWS_TTL, lambda: _fetch_cnbc_news(limit))


def _fetch_seeking_alpha_news(ticker, limit=5):
    if not SEEKING_ALPHA_API_KEY:
        return []
    try:
        url = "https://seeking-alpha.p.rapidapi.com/news/v2/list-by-symbol"
        headers = {
            "X-RapidAPI-Key":  SEEKING_ALPHA_API_KEY,
            "X-RapidAPI-Host": "seeking-alpha.p.rapidapi.com",
        }
        params = {"id": ticker.lower(), "size": limit}
        resp = requests.get(url, headers=headers, params=params, timeout=8)
        resp.raise_for_status()
        items = resp.json().get("data", [])
        news = []
        for item in items:
            attr = item.get("attributes", {})
            news.append({
                "title":     attr.get("title", ""),
                "link":      f"https://seekingalpha.com{item.get('links', {}).get('self', '')}",
                "published": attr.get("publishOn", "")[:16],
            })
        return news
    except Exception:
        return []


def get_seeking_alpha_news(ticker, limit=5):
    return _cached(_news_cache, f"sa_{ticker}_{limit}", _NEWS_TTL,
                   lambda: _fetch_seeking_alpha_news(ticker, limit))


def build_news_panel(ticker, ticker_news, cnbc_news, fundament, sa_news=None):
    sections = []

    if fundament:
        fund_fields = [
            ("P/E",         fundament.get("P/E", "—")),
            ("EPS (ttm)",   fundament.get("EPS (ttm)", "—")),
            ("Sector",      fundament.get("Sector", "—")),
            ("Industry",    fundament.get("Industry", "—")),
            ("Analyst Tgt", fundament.get("Target Price", "—")),
            ("Recom",       fundament.get("Recom", "—")),
            ("Mkt Cap",     fundament.get("Market Cap", "—")),
            ("P/B",         fundament.get("P/B", "—")),
        ]
        sections.append(html.Div(f"Fundamentals · {ticker}", className="qs-section-h"))
        sections.append(html.Div([
            html.Div([html.Div(lbl, className="fk"), html.Div(str(val), className="fv")],
                     className="qs-fund-cell")
            for lbl, val in fund_fields
        ], className="qs-fund-grid"))

    if ticker_news:
        sections.append(html.Div(f"{ticker} News · Finviz", className="qs-section-h"))
        items = []
        for item in ticker_news[:5]:
            title = item.get('Title', item.get('title', ''))
            link  = item.get('Link', item.get('link', '#'))
            date  = str(item.get('Date', item.get('published', '')))[:16]
            items.append(html.Div([
                html.A(title, href=link, target="_blank", className="qs-news-title"),
                html.Div([html.Span("FV", className="qs-news-src finviz"),
                          html.Span(date, className="qs-news-meta")]),
            ], className="qs-news-item"))
        sections.append(html.Div(items, className="qs-news-panel"))

    if cnbc_news:
        sections.append(html.Div("Market News · CNBC", className="qs-section-h"))
        items = []
        for item in cnbc_news:
            items.append(html.Div([
                html.A(item['title'], href=item['link'], target="_blank",
                       className="qs-news-title"),
                html.Div([html.Span("CNBC", className="qs-news-src cnbc"),
                          html.Span(item['published'][:16] if item['published'] else '',
                                    className="qs-news-meta")]),
            ], className="qs-news-item"))
        sections.append(html.Div(items, className="qs-news-panel"))

    if sa_news:
        sections.append(html.Div(f"{ticker} Analysis · Seeking Alpha", className="qs-section-h"))
        items = []
        for item in sa_news:
            items.append(html.Div([
                html.A(item['title'], href=item['link'], target="_blank",
                       className="qs-news-title"),
                html.Div([html.Span("SA", className="qs-news-src sa"),
                          html.Span(item['published'], className="qs-news-meta")]),
            ], className="qs-news-item"))
        sections.append(html.Div(items, className="qs-news-panel"))

    if not sections:
        return html.Div("Select a ticker to load news.", className="qs-calc-hint")
    return html.Div(sections)


# ── Shared scan logic ─────────────────────────────────────────────────────────

def _do_scan(tickers, period, holding_days, position_type, reward_ratio):
    global _scan_cache

    with ThreadPoolExecutor(max_workers=min(len(tickers), 6)) as ex:
        validity = dict(zip(tickers, ex.map(verify_ticker, tickers)))
    valid_tickers = [t for t in tickers if validity.get(t)]
    invalid       = [t for t in tickers if not validity.get(t)]

    def _cached_analyze(t):
        return _cached(_ticker_cache, (t, period), _TICKER_TTL, lambda: analyze_ticker(t, period))

    with ThreadPoolExecutor(max_workers=min(len(valid_tickers), 6)) as ex:
        results = list(ex.map(_cached_analyze, valid_tickers))
    valid_results = [r for r in results if "error" not in r]

    _scan_cache = {r['ticker']: r for r in valid_results}

    sltp = perform_sltp_analysis(
        valid_tickers,
        holding_days=int(holding_days or 10),
        position_type=position_type,
        reward_ratio=float(reward_ratio or 2.0),
    ) if valid_tickers else []

    buys  = len([r for r in valid_results if r["algo_signal"] == "BUY"])
    sells = len([r for r in valid_results if r["algo_signal"] == "SELL"])
    neuts = len(valid_results) - buys - sells

    first   = valid_results[0] if valid_results else None
    sel_sym = first['ticker'] if first else None

    ticker_btns = [
        html.Button([
            html.Div([html.Div(r['ticker'], className="tsym"),
                      html.Div(f"{r['current_price']:.2f}", className="tpx")]),
            html.Span(r['algo_signal'],
                      className=f"sig-chip {SIG_CHIP.get(r['algo_signal'], 'sig-neut')}"),
        ],
        id={'type': 'ticker-btn', 'index': r['ticker']},
        n_clicks=0,
        className=f"qs-ticker-btn {'active' if r['ticker'] == sel_sym else ''}",
        ) for r in valid_results
    ]

    parts = []
    if invalid:
        parts.append(html.Div(f"⚠ Invalid: {', '.join(invalid)}", className="qs-banner"))
    if first:
        parts.append(chart_card(first))
    parts.append(build_scanner_table(valid_results, sel_sym))
    rt = build_risk_table(sltp)
    if rt:
        parts.append(rt)
    if not valid_results:
        parts.append(center_empty())

    sltp_clean = [{k: v for k, v in r.items() if isinstance(v, (str, int, float, type(None)))}
                  for r in sltp]

    return (
        {"display": "block"},
        ticker_btns,
        html.Div(parts, className="qs-center-inner"),
        right_panel_loaded(valid_results, sltp),
        subbar_loaded(valid_tickers, (buys, sells, neuts), sel_sym),
        statusbar(f"Scan complete · {len(valid_results)} analyzed · "
                  f"{datetime.now().strftime('%H:%M:%S')}"),
        sel_sym,
        sltp_clean,
    )


# ── Regime chart ──────────────────────────────────────────────────────────────

def build_regime_chart(result):
    data   = result['data']
    close  = data['Close'].squeeze()
    opens  = data['Open'].squeeze()
    highs  = data['High'].squeeze()
    lows   = data['Low'].squeeze()
    volume = data['Volume'].squeeze()
    ema50  = close.ewm(span=50, adjust=False).mean()
    regime = result.get('regime_series')

    fig = make_subplots(
        rows=3, cols=1,
        row_heights=[0.68, 0.10, 0.22],
        shared_xaxes=True,
        vertical_spacing=0.01,
    )

    # ── Regime background bands (behind candlesticks so they overlap) ──
    if regime is not None:
        filled   = regime.ffill()
        prev     = None
        seg_start = None
        items    = list(filled.items())
        for i, (dt, reg) in enumerate(items):
            if pd.isna(reg):
                continue
            if reg != prev:
                if prev and seg_start is not None:
                    fig.add_vrect(
                        x0=str(seg_start), x1=str(dt),
                        fillcolor=REG_FILL.get(prev, "rgba(148,160,173,0.12)"),
                        opacity=1, layer="below", line_width=0,
                        row=1, col=1,
                    )
                seg_start, prev = dt, reg
        if prev and seg_start is not None:
            fig.add_vrect(
                x0=str(seg_start), x1=str(items[-1][0]),
                fillcolor=REG_FILL.get(prev, "rgba(148,160,173,0.12)"),
                opacity=1, layer="below", line_width=0,
                row=1, col=1,
            )

    # ── Price line ──
    fig.add_trace(go.Scatter(
        x=close.index, y=close.values,
        mode='lines', name='Price',
        line=dict(color='#0E1116', width=1.6),
        hovertemplate='%{y:.2f}<extra>Price</extra>',
    ), row=1, col=1)

    # ── EMA-50 line ──
    fig.add_trace(go.Scatter(
        x=ema50.index, y=ema50.values,
        mode='lines', name='EMA 50',
        line=dict(color='#1F4FB3', width=1.4, dash='dot'),
        hovertemplate='%{y:.2f}<extra>EMA 50</extra>',
    ), row=1, col=1)

    # ── Regime ribbon (row 2) ──
    if regime is not None:
        filled = regime.ffill()
        rib_colors = [REG_LINE.get(r, '#94A0AD') if not pd.isna(r) else '#94A0AD'
                      for r in filled.values]
        fig.add_trace(go.Bar(
            x=filled.index, y=[1]*len(filled),
            marker_color=rib_colors, marker_line_width=0,
            showlegend=False, hoverinfo='skip',
        ), row=2, col=1)

    # ── Volume bars (row 3) — green/red matching candle direction ──
    c = close.values
    vol_colors = [
        'rgba(31,122,77,0.50)' if i==0 or c[i]>=c[i-1]
        else 'rgba(179,58,58,0.50)'
        for i in range(len(c))
    ]
    fig.add_trace(go.Bar(
        x=volume.index, y=volume.values,
        marker_color=vol_colors, marker_line_width=0,
        name='Volume', showlegend=False,
        hovertemplate='%{y:,.0f}<extra>Volume</extra>',
    ), row=3, col=1)

    fig.update_layout(
        height=420,
        margin=dict(l=4, r=4, t=4, b=4),
        paper_bgcolor='#FFFFFF',
        plot_bgcolor='#FFFFFF',
        font=dict(family='JetBrains Mono, monospace', size=10, color='#5A6473'),
        legend=dict(orientation='h', y=1.06, x=0, font=dict(size=10),
                    bgcolor='rgba(0,0,0,0)'),
        hovermode='x unified',
        bargap=0,
        xaxis_rangeslider_visible=False,
    )
    ax = dict(showgrid=False, zeroline=False, linecolor='#E6E8EC', showspikes=False)
    fig.update_xaxes(**ax, showticklabels=False, row=1, col=1)
    fig.update_xaxes(**ax, showticklabels=False, row=2, col=1)
    fig.update_xaxes(**ax, tickfont=dict(size=9), row=3, col=1)
    fig.update_yaxes(showgrid=True, gridcolor='#E6E8EC', zeroline=False,
                     linecolor='#E6E8EC', tickfont=dict(size=9), row=1, col=1)
    fig.update_yaxes(showgrid=False, zeroline=False, showticklabels=False,
                     range=[0,1.1], row=2, col=1)
    fig.update_yaxes(showgrid=False, zeroline=False,
                     tickfont=dict(size=9), row=3, col=1)
    return fig


def build_metrics_strip(result):
    sig  = result['algo_signal']
    h    = result['hurst_exponent']
    hi   = result['hurst_interpretation']
    ema  = result['50_ema_status']
    vr   = result['volatility_regime']
    bb   = result['bull_bear_regime']

    def m(label, val, cls=""):
        return html.Div([html.Div(label, className="mk"),
                         html.Div(val, className=f"mv {cls}")], className="qs-metric")

    return html.Div([
        m("Signal",     sig,        "bull" if sig=="BUY" else "bear" if sig=="SELL" else ""),
        m("HMM Regime", bb,         "bull" if bb=="BULL" else "bear"),
        m("Hurst",      f"{h:.3f}", "bull" if h>0.55 else "bear" if h<0.45 else ""),
        m("Mode",       hi),
        m("EMA-50",     ema,        "bull" if ema=="ABOVE" else "bear"),
        m("Vol Regime", vr,         "bull" if vr=="LO_VOL" else "bear"),
    ], className="qs-metric-grid", style={"gridTemplateColumns":"repeat(6,1fr)"})

# ── CSS ───────────────────────────────────────────────────────────────────────

app.index_string = '''
<!DOCTYPE html>
<html>
<head>
  {%metas%}
  <title>{%title%}</title>
  {%favicon%}
  {%css%}
  <link href="https://fonts.googleapis.com/css2?family=Inter+Tight:wght@300;400;500;600;700&family=JetBrains+Mono:wght@300;400;500;600;700&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg:#F7F8FA; --surface:#FFFFFF; --surface-2:#FBFBFD;
      --line:#E6E8EC; --line-strong:#D4D8DF;
      --ink:#0E1116; --ink-2:#2A3038; --muted:#5A6473; --muted-2:#8A93A1; --faint:#B6BCC7;
      --bull:#1F7A4D; --bull-soft:#E5F1EB;
      --bear:#B33A3A; --bear-soft:#F6E6E6;
      --warn:#B5851F; --accent:#1F4FB3; --accent-soft:#E8EEFA;
      --mono:"JetBrains Mono",ui-monospace,monospace;
      --sans:"Inter Tight","Inter",-apple-system,system-ui,sans-serif;
      --r1:2px;--r2:4px;--r3:6px;--r4:10px;
      --shadow-1:0 1px 0 rgba(14,17,22,.04),0 1px 2px rgba(14,17,22,.04);
    }
    *,*::before,*::after{box-sizing:border-box}
    html,body{margin:0;padding:0;height:100%}
    body{background:var(--bg);color:var(--ink);font-family:var(--sans);font-size:12px;line-height:1.4;-webkit-font-smoothing:antialiased}
    button{font-family:inherit;cursor:pointer}
    input,select,textarea{font-family:inherit}
    .mono{font-family:var(--mono)}
    ::-webkit-scrollbar{width:5px;height:5px}
    ::-webkit-scrollbar-thumb{background:#D4D8DF;border-radius:3px}
    ::-webkit-scrollbar-track{background:transparent}

    #root,._dash-loading{height:100%}
    .qs-app{display:grid;grid-template-rows:44px auto 36px 1fr 22px;height:100vh;width:100vw;overflow:hidden}

    /* Header */
    .qs-header{display:flex;align-items:center;background:var(--surface);border-bottom:1px solid var(--line);padding:0 14px;gap:12px;min-width:0}
    .qs-brand{display:flex;align-items:center;gap:8px;font-weight:600;font-size:13px;white-space:nowrap}
    .qs-brand-mark{width:22px;height:22px;display:grid;place-items:center;background:var(--ink);color:#fff;border-radius:var(--r2);font-family:var(--mono);font-size:11px;font-weight:700}
    .qs-brand-sub{color:var(--muted-2);font-weight:400;font-size:11px;padding-left:8px;margin-left:4px;border-left:1px solid var(--line)}
    .qs-tabs{display:flex}
    .qs-tab{font-size:11px;padding:6px 11px;color:var(--muted);border:none;background:transparent;letter-spacing:.02em;text-transform:uppercase;font-weight:500}
    .qs-tab.active{color:var(--ink);box-shadow:inset 0 -2px 0 var(--ink)}
    .qs-tab:hover:not(.active){color:var(--ink-2)}
    a.qs-tab-link{text-decoration:none;display:inline-flex;align-items:center}
    .qs-spacer{flex:1}
    .qs-pill{display:inline-flex;align-items:center;gap:6px;font-size:11px;padding:4px 9px;border:1px solid var(--line);border-radius:999px;color:var(--ink-2);background:var(--surface);white-space:nowrap}
    .qs-pill .dot{width:6px;height:6px;border-radius:50%}
    .qs-pill.ok .dot{background:var(--bull);box-shadow:0 0 0 3px rgba(31,122,77,.15)}
    .qs-pill .lbl{color:var(--muted)}
    .qs-pill .val{font-family:var(--mono)}
    .qs-icon-btn{width:26px;height:26px;display:grid;place-items:center;border:1px solid var(--line);background:var(--surface);border-radius:var(--r2);color:var(--muted)}

    /* Subbar */
    .qs-subbar{display:flex;align-items:center;background:var(--surface);border-bottom:1px solid var(--line);padding:0 14px;gap:12px;font-size:11px;min-width:0;overflow:hidden}
    .qs-subbar .sep{width:1px;height:18px;background:var(--line);flex-shrink:0}

    /* Main grid */
    .qs-main{display:grid;grid-template-columns:220px minmax(0,1fr) 280px;min-height:0}

    /* Left */
    .qs-left{background:var(--surface);border-right:1px solid var(--line);display:flex;flex-direction:column;overflow-y:auto;min-height:0}
    .qs-section-h{display:flex;align-items:center;justify-content:space-between;padding:7px 10px;border-bottom:1px solid var(--line);font-size:10px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);font-weight:600;flex-shrink:0}
    .qs-field-block{padding:8px 10px;display:flex;flex-direction:column;gap:4px;flex-shrink:0}
    .qs-field-block+.qs-field-block{border-top:1px solid var(--line)}
    .qs-label{font-size:10px;color:var(--muted-2);text-transform:uppercase;letter-spacing:.05em;font-weight:500}
    .qs-input,.qs-textarea{width:100%;border:1px solid var(--line);border-radius:var(--r2);background:var(--surface-2);color:var(--ink);font-family:var(--mono);font-size:12px;padding:5px 8px;outline:none}
    .qs-input:focus,.qs-textarea:focus{border-color:var(--accent);box-shadow:0 0 0 2px var(--accent-soft)}
    .qs-textarea{height:54px;resize:none}
    .qs-btn-primary{width:100%;padding:7px 0;background:var(--ink);color:#fff;border:none;border-radius:var(--r2);font-size:11px;font-weight:600;letter-spacing:.04em;text-transform:uppercase;cursor:pointer}
    .qs-btn-primary:hover{opacity:.85}
    .qs-status-row{display:flex;justify-content:space-between;padding:3px 0;font-size:11px}
    .qs-status-row .sk{color:var(--muted)}
    .qs-status-row .sv{font-family:var(--mono)}
    .ok-text{color:var(--bull)} .warn-text{color:var(--warn)} .err-text{color:var(--bear)}

    /* Ticker list */
    .qs-ticker-list{overflow-y:auto;flex:1;min-height:0}
    .qs-ticker-btn{width:100%;display:grid;grid-template-columns:1fr auto;align-items:center;gap:6px;padding:7px 10px;border:none;border-bottom:1px solid var(--line);background:var(--surface);text-align:left;cursor:pointer}
    .qs-ticker-btn:hover{background:var(--surface-2)}
    .qs-ticker-btn.active{background:var(--accent-soft);border-left:2px solid var(--accent);padding-left:8px}
    .qs-ticker-btn .tsym{font-family:var(--mono);font-weight:700;font-size:13px;color:var(--ink)}
    .qs-ticker-btn .tpx{font-family:var(--mono);font-size:11px;color:var(--muted)}

    /* Center */
    .qs-center{display:flex;flex-direction:column;min-height:0;overflow-y:auto;background:var(--bg)}
    .qs-center-inner{padding:10px;display:flex;flex-direction:column;gap:10px}

    /* Cards */
    .qs-card{background:var(--surface);border:1px solid var(--line);border-radius:var(--r3);box-shadow:var(--shadow-1);overflow:hidden}
    .qs-card-h{display:flex;align-items:center;gap:8px;padding:8px 12px;border-bottom:1px solid var(--line);font-size:10px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);font-weight:600;flex-wrap:wrap}
    .qs-card-h .badge{font-family:var(--mono);font-size:10px;padding:2px 7px;border-radius:999px;background:var(--surface-2);border:1px solid var(--line);color:var(--muted-2)}
    .qs-card-h .sym-big{font-family:var(--mono);font-size:15px;font-weight:700;color:var(--ink)}
    .qs-card-h .price-big{font-family:var(--mono);font-size:13px;font-weight:600;color:var(--ink-2)}
    .qs-card-h .spacer{flex:1}

    /* Table */
    .qs-table{width:100%;border-collapse:collapse;font-size:11px}
    .qs-table th{background:var(--surface-2);color:var(--muted-2);font-weight:600;font-size:10px;text-transform:uppercase;letter-spacing:.05em;padding:6px 12px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}
    .qs-table td{padding:6px 12px;border-bottom:1px solid var(--line);font-family:var(--mono);color:var(--ink-2);white-space:nowrap}
    .qs-table tr:last-child td{border-bottom:none}
    .qs-table tr:hover td{background:var(--surface-2)}
    .qs-table td.sym{font-weight:700;color:var(--ink);font-size:12px}
    .qs-table td.price{color:var(--ink);font-weight:500}
    .td-bull{color:var(--bull)!important} .td-bear{color:var(--bear)!important}

    /* Chips */
    .sig-chip{display:inline-flex;align-items:center;padding:2px 7px;border-radius:var(--r1);font-size:10px;font-weight:700;letter-spacing:.05em;text-transform:uppercase;font-family:var(--mono)}
    .sig-buy{background:rgba(31,122,77,.14);color:#145532}
    .sig-sell{background:rgba(179,58,58,.14);color:#7A1E1E}
    .sig-neut{background:rgba(148,160,173,.2);color:#4A5562}
    .reg-chip{display:inline-flex;align-items:center;font-family:var(--mono);font-size:9px;padding:1px 5px;border-radius:var(--r1);text-transform:uppercase;letter-spacing:.04em}
    .reg-bull{background:rgba(79,169,120,.18);color:#1F6A47}
    .reg-bear{background:rgba(208,139,106,.22);color:#8A4B2C}
    .reg-neu{background:rgba(148,160,173,.2);color:#4A5562}

    /* Empty */
    .qs-empty{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:8px;padding:40px 20px;color:var(--muted-2);font-size:12px;text-align:center}
    .qs-empty .big{font-size:28px;opacity:.35}
    .qs-empty .lbl{font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:var(--faint)}

    /* Right */
    .qs-right{background:var(--surface);border-left:1px solid var(--line);display:flex;flex-direction:column;overflow-y:auto;min-height:0}
    .qs-signals-grid{display:grid;grid-template-columns:1fr 1fr;border-bottom:1px solid var(--line)}
    .qs-sig-col{display:flex;flex-direction:column;min-height:0}
    .qs-sig-col:first-child{border-right:1px solid var(--line)}
    .qs-sig-head{display:flex;align-items:center;justify-content:space-between;padding:6px 8px;border-bottom:1px solid var(--line);font-size:10px;text-transform:uppercase;letter-spacing:.06em;font-weight:600}
    .qs-sig-head.buy{color:var(--bull)} .qs-sig-head.sell{color:var(--bear)}
    .qs-sig-head .cnt{font-family:var(--mono);color:var(--muted);font-weight:400}
    .qs-sig-item{display:flex;align-items:center;justify-content:space-between;padding:5px 8px;border-bottom:1px solid var(--line);font-size:11px}
    .qs-sig-item:hover{background:var(--surface-2)}
    .qs-sig-item .ticker{font-family:var(--mono);font-weight:600;color:var(--ink);font-size:12px}
    .qs-sig-item .conf{font-family:var(--mono);font-size:10px;color:var(--muted)}
    .qs-empty-col{padding:10px 8px;color:var(--muted-2);font-size:11px}

    /* Metrics */
    .qs-metric-grid{display:grid;grid-template-columns:1fr 1fr;gap:1px;background:var(--line)}
    .qs-metric{background:var(--surface);padding:10px 12px;display:flex;flex-direction:column;gap:2px}
    .qs-metric .mk{font-size:10px;color:var(--muted-2);text-transform:uppercase;letter-spacing:.05em}
    .qs-metric .mv{font-family:var(--mono);font-size:18px;font-weight:600;color:var(--ink);letter-spacing:-.01em}
    .qs-metric .mv.bull{color:var(--bull)} .qs-metric .mv.bear{color:var(--bear)} .qs-metric .mv.warn{color:var(--warn)}

    /* Banner */
    .qs-banner{display:flex;align-items:center;gap:8px;padding:8px 12px;border-radius:var(--r2);background:rgba(181,133,31,.1);border:1px solid rgba(181,133,31,.3);font-size:11px;color:var(--warn);font-family:var(--mono)}

    /* Status bar */
    .qs-statusbar{background:var(--surface);border-top:1px solid var(--line);display:flex;align-items:center;padding:0 14px;gap:14px;font-family:var(--mono);font-size:10px;color:var(--muted)}
    .qs-statusbar .sep{width:1px;height:12px;background:var(--line)}
    .qs-statusbar .right{margin-left:auto;display:flex;gap:14px}
    .qs-statusbar .ok{color:var(--bull)}

    @keyframes pulse{0%,100%{opacity:1}50%{opacity:.4}}
    .live-dot{animation:pulse 2s infinite}

    /* Trade calculator output */
    .qs-calc-grid{display:grid;grid-template-columns:1fr 1fr;gap:1px;background:var(--line);border-top:1px solid var(--line)}
    .qs-calc-cell{background:var(--surface-2);padding:7px 10px;display:flex;flex-direction:column;gap:1px}
    .qs-calc-cell .ck{font-size:9px;color:var(--muted-2);text-transform:uppercase;letter-spacing:.05em}
    .qs-calc-cell .cv{font-family:var(--mono);font-size:13px;font-weight:600;color:var(--ink)}
    .qs-calc-cell .cv.bull{color:var(--bull)} .qs-calc-cell .cv.bear{color:var(--bear)} .qs-calc-cell .cv.warn{color:var(--warn)}
    .qs-calc-hint{padding:8px 10px;font-size:10px;color:var(--muted-2);font-style:italic}

    /* ── Smooth theme transition ──────────────────────────────────────────────── */
    .qs-header,.qs-subbar,.qs-left,.qs-right,.qs-center,.qs-statusbar,.qs-card,
    .qs-metric,.qs-calc-cell,.qs-bs-greek,.qs-ticker-btn,.qs-btn-primary,.qs-icon-btn,
    .qs-pill,.qs-input,.qs-textarea,.qs-table th,.qs-table td,
    .sig-chip,.reg-chip{transition:background .18s,color .18s,border-color .18s,box-shadow .18s}

    /* ── Dark mode ─────────────────────────────────────────────────────────────── */
    .qs-app.dark{
      --bg:#0D1117;--surface:#161B22;--surface-2:#1C2430;
      --line:#2D333B;--line-strong:#3C444D;
      --ink:#E6EDF3;--ink-2:#C9D1D9;--muted:#8B949E;--muted-2:#6E7681;--faint:#2D333B;
      --bull:#3FB070;--bull-soft:rgba(63,176,112,.12);
      --bear:#F85149;--bear-soft:rgba(248,81,73,.12);
      --warn:#E3B341;--accent:#58A6FF;--accent-soft:rgba(88,166,255,.12);
      --shadow-1:0 1px 8px rgba(0,0,0,.55);
      background:var(--bg);color-scheme:dark
    }
    html:has(.qs-app.dark),html:has(.qs-app.dark) body{background:#0D1117}

    /* Layout areas */
    .qs-app.dark .qs-header,.qs-app.dark .qs-subbar,.qs-app.dark .qs-left,
    .qs-app.dark .qs-right,.qs-app.dark .qs-statusbar{background:var(--surface)}
    .qs-app.dark .qs-center{background:var(--bg)}
    .qs-app.dark .qs-card{background:var(--surface);border-color:var(--line)}

    /* Inputs & textareas */
    .qs-app.dark .qs-input,.qs-app.dark .qs-textarea,
    .qs-app.dark input[type=number],.qs-app.dark input[type=text]{
      background:var(--surface-2)!important;color:var(--ink)!important;border-color:var(--line)!important}
    .qs-app.dark .qs-input:focus,.qs-app.dark .qs-textarea:focus{
      border-color:var(--accent)!important;box-shadow:0 0 0 2px var(--accent-soft)!important}

    /* Buttons */
    .qs-app.dark .qs-btn-primary{background:var(--accent);color:#fff}
    .qs-app.dark .qs-btn-primary:hover{background:var(--accent);opacity:.85}
    .qs-app.dark .qs-icon-btn{background:var(--surface-2);border-color:var(--line);color:var(--muted-2)}
    .qs-app.dark .qs-icon-btn:hover{color:var(--ink);border-color:var(--muted)}

    /* Pills */
    .qs-app.dark .qs-pill{background:var(--surface-2);border-color:var(--line);color:var(--ink-2)}

    /* Ticker list */
    .qs-app.dark .qs-ticker-btn{background:var(--surface);border-color:var(--line)}
    .qs-app.dark .qs-ticker-btn:hover{background:var(--surface-2)}
    .qs-app.dark .qs-ticker-btn.active{background:var(--accent-soft);border-left-color:var(--accent)}
    .qs-app.dark .qs-ticker-btn .tsym{color:var(--ink)}
    .qs-app.dark .qs-ticker-btn .tpx{color:var(--muted)}

    /* Table */
    .qs-app.dark .qs-table th{background:var(--surface-2);color:var(--muted-2);border-color:var(--line)}
    .qs-app.dark .qs-table td{border-color:var(--line);color:var(--ink-2)}
    .qs-app.dark .qs-table td.sym,.qs-app.dark .qs-table td.price{color:var(--ink)}
    .qs-app.dark .qs-table tr:hover td{background:var(--surface-2)}

    /* Metrics */
    .qs-app.dark .qs-metric{background:var(--surface)}
    .qs-app.dark .qs-metric-grid{background:var(--line)}

    /* Chips — brighter for dark backgrounds */
    .qs-app.dark .sig-buy{background:rgba(63,176,112,.18);color:#3FB070}
    .qs-app.dark .sig-sell{background:rgba(248,81,73,.18);color:#F85149}
    .qs-app.dark .sig-neut{background:rgba(139,148,158,.2);color:#8B949E}
    .qs-app.dark .reg-bull{background:rgba(63,176,112,.15);color:#3FB070}
    .qs-app.dark .reg-bear{background:rgba(248,81,73,.15);color:#F85149}
    .qs-app.dark .reg-neu{background:rgba(139,148,158,.15);color:#8B949E}

    /* Trade calc & options */
    .qs-app.dark .qs-calc-cell{background:var(--surface-2)}
    .qs-app.dark .qs-calc-grid{background:var(--line)}
    .qs-app.dark .qs-bs-greek{background:var(--surface-2)}
    .qs-app.dark .qs-bs-greek-grid{background:var(--line)}
    .qs-app.dark .qs-bs-scen th{background:var(--surface-2);color:var(--muted-2)}
    .qs-app.dark .qs-bs-scen td{border-color:var(--line);color:var(--ink-2)}
    .qs-app.dark .qs-bs-be,.qs-app.dark .qs-bs-section{border-color:var(--line);color:var(--muted-2)}
    .qs-app.dark .qs-calc-hint{color:var(--muted-2)}

    /* Correlation */
    .qs-app.dark .qs-corr-bar-track{background:var(--surface-2)}
    .qs-app.dark .qs-corr-row .ck{color:var(--muted)}

    /* Banner */
    .qs-app.dark .qs-banner{background:rgba(227,179,65,.1);border-color:rgba(227,179,65,.3);color:var(--warn)}

    /* Scrollbar */
    .qs-app.dark ::-webkit-scrollbar-thumb{background:var(--line-strong)}
    .qs-app.dark ::-webkit-scrollbar-track{background:var(--surface-2)}

    /* Dash Dropdown (react-select v1) */
    .qs-app.dark .Select-control{background:var(--surface-2)!important;border-color:var(--line)!important;color:var(--ink)!important}
    .qs-app.dark .Select-value-label,.qs-app.dark .Select--single>.Select-control .Select-value{color:var(--ink)!important}
    .qs-app.dark .Select-placeholder{color:var(--muted)!important}
    .qs-app.dark .Select-input>input{color:var(--ink)!important;background:transparent!important}
    .qs-app.dark .Select-arrow-zone .Select-arrow{border-top-color:var(--muted-2)!important}
    .qs-app.dark .Select-menu-outer{background:var(--surface-2)!important;border-color:var(--line)!important;box-shadow:0 4px 16px rgba(0,0,0,.5)!important}
    .qs-app.dark .Select-option{background:var(--surface-2)!important;color:var(--ink-2)!important}
    .qs-app.dark .Select-option.is-focused{background:var(--surface)!important;color:var(--ink)!important}
    .qs-app.dark .Select-option.is-selected{background:var(--accent-soft)!important;color:var(--accent)!important}
    .qs-app.dark .VirtualizedSelectFocusedOption{background:var(--surface)!important}

    /* Plotly chart adaptation */
    .qs-app.dark .js-plotly-plot .bg{fill:var(--surface)!important}
    .qs-app.dark .js-plotly-plot .gridlayer path{stroke:#2D333B!important}
    .qs-app.dark .js-plotly-plot .zerolinelayer path{stroke:#3C444D!important}
    .qs-app.dark .js-plotly-plot .xtick text,.qs-app.dark .js-plotly-plot .ytick text{fill:#6E7681!important}
    .qs-app.dark .js-plotly-plot .legendtext{fill:var(--muted)!important}
    /* Price line: near-black → light gray in dark mode */
    .qs-app.dark .js-plotly-plot .scatterlayer .trace:first-child .js-line{stroke:#C9D1D9!important}

    /* Options panel */
    .qs-bs-grid{display:grid;grid-template-columns:1fr 1fr;gap:5px}
    .qs-bs-section{font-size:9px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted-2);font-weight:600;padding:6px 10px 2px;border-top:1px solid var(--line)}
    .qs-bs-greek-grid{display:grid;grid-template-columns:1fr 1fr 1fr;gap:1px;background:var(--line)}
    .qs-bs-greek{background:var(--surface-2);padding:6px 8px;display:flex;flex-direction:column;gap:1px}
    .qs-bs-greek .gk{font-size:9px;color:var(--muted-2);text-transform:uppercase;letter-spacing:.04em}
    .qs-bs-greek .gv{font-family:var(--mono);font-size:12px;font-weight:600;color:var(--ink)}
    .qs-bs-greek .gv.bull{color:var(--bull)} .qs-bs-greek .gv.bear{color:var(--bear)} .qs-bs-greek .gv.warn{color:var(--warn)}
    .qs-bs-scen{width:100%;border-collapse:collapse;font-size:10px}
    .qs-bs-scen th{background:var(--surface-2);color:var(--muted-2);font-size:9px;text-transform:uppercase;letter-spacing:.04em;padding:4px 8px;border-bottom:1px solid var(--line);text-align:left}
    .qs-bs-scen td{padding:4px 8px;border-bottom:1px solid var(--line);font-family:var(--mono)}
    .qs-bs-scen tr:last-child td{border-bottom:none}
    .qs-bs-be{padding:6px 10px;font-size:11px;color:var(--muted);border-top:1px solid var(--line);font-family:var(--mono)}

    /* Correlation output */
    .qs-corr-block{padding:8px 10px;display:flex;flex-direction:column;gap:6px}
    .qs-corr-bar-track{height:6px;background:var(--line);border-radius:3px;overflow:hidden}
    .qs-corr-bar-fill{height:100%;border-radius:3px;transition:width .3s}
    .qs-corr-row{display:flex;justify-content:space-between;font-size:11px}
    .qs-corr-row .ck{color:var(--muted)}
    .qs-corr-row .cv{font-family:var(--mono);font-weight:600}

    /* News panel */
    .qs-news-panel{display:flex;flex-direction:column;gap:4px;padding:4px 0}
    .qs-news-item{padding:6px 10px;border-bottom:1px solid var(--line)}
    .qs-news-item:last-child{border-bottom:none}
    .qs-news-title{display:block;font-size:11px;line-height:1.4;color:var(--ink-2);text-decoration:none}
    .qs-news-title:hover{color:var(--accent)}
    .qs-news-src{display:inline-block;font-size:9px;font-weight:700;padding:1px 4px;border-radius:var(--r1);margin-right:4px}
    .qs-news-src.cnbc{background:#cc0000;color:#fff}
    .qs-news-src.finviz{background:var(--accent);color:#fff}
    .qs-news-src.sa{background:#f58220;color:#fff}
    .qs-news-meta{font-size:9px;color:var(--muted-2);font-family:var(--mono)}
    .qs-fund-grid{display:grid;grid-template-columns:1fr 1fr;gap:4px;padding:4px 10px 8px}
    .qs-fund-cell{display:flex;flex-direction:column;gap:1px}
    .qs-fund-cell .fk{font-size:9px;color:var(--muted-2);text-transform:uppercase;letter-spacing:.04em}
    .qs-fund-cell .fv{font-size:11px;font-family:var(--mono);font-weight:600;color:var(--ink)}

    /* Discover controls */
    .qs-discover-label{font-size:10px;color:var(--muted);text-transform:uppercase;letter-spacing:.06em;padding:6px 0 2px;font-weight:600}
    .qs-add-btn{font-size:9px;font-family:var(--mono);padding:2px 7px;border-radius:var(--r1);border:1px solid var(--line);background:var(--surface-2);color:var(--muted);cursor:pointer;white-space:nowrap;transition:background .15s,color .15s,border-color .15s}
    .qs-add-btn:hover{background:var(--accent-soft);color:var(--accent);border-color:var(--accent)}
    .qs-add-btn.added{background:var(--bull-soft);color:var(--bull);border-color:var(--bull)}

    /* Trade (Alpaca) panel */
    .qs-trade-warning{font-size:9px;color:var(--warn);padding:4px 10px 2px;line-height:1.5;font-style:italic}
    .qs-trade-status{padding:7px 10px;border-radius:var(--r2);margin:4px 10px;font-size:11px}
    .qs-trade-status.connected{background:rgba(31,122,77,.1);border:1px solid rgba(31,122,77,.25)}
    .qs-trade-status.error{background:rgba(179,58,58,.1);border:1px solid rgba(179,58,58,.25)}
    .qs-trade-info{font-size:10px;font-family:var(--mono);color:var(--muted);margin-top:2px}
    .qs-order-flash{padding:7px 10px;border-radius:var(--r2);font-size:11px;font-family:var(--mono);margin-top:4px}
    .qs-order-flash.ok{background:rgba(31,122,77,.1);border:1px solid rgba(31,122,77,.25);color:var(--bull)}
    .qs-order-flash.err{background:rgba(179,58,58,.1);border:1px solid rgba(179,58,58,.25);color:var(--bear)}
    .qs-app.dark .qs-trade-status.connected{background:rgba(63,176,112,.12);border-color:rgba(63,176,112,.3)}
    .qs-app.dark .qs-trade-status.error{background:rgba(248,81,73,.12);border-color:rgba(248,81,73,.3)}
    .qs-app.dark .qs-order-flash.ok{background:rgba(63,176,112,.12);border-color:rgba(63,176,112,.3)}
    .qs-app.dark .qs-order-flash.err{background:rgba(248,81,73,.12);border-color:rgba(248,81,73,.3)}
    .qs-trade-acct{background:var(--surface);border:1px solid var(--line);border-radius:var(--r3);padding:10px 14px;margin-bottom:8px}
    .qs-acct-strip{padding:6px 10px;display:grid;grid-template-columns:1fr 1fr;gap:4px}
    .qs-acct-cell{display:flex;flex-direction:column;gap:1px}
    .qs-acct-cell .ak{font-size:9px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted-2);font-weight:600}
    .qs-acct-cell .av{font-size:12px;font-family:var(--mono);font-weight:700;color:var(--ink)}
    .autotrade-on{background:var(--bull)!important;color:#fff!important;border-color:var(--bull)!important}
    .qs-autolog-item{font-size:10px;font-family:var(--mono);padding:3px 10px;border-bottom:1px solid var(--line);display:flex;justify-content:space-between}
    .qs-autolog-item:last-child{border-bottom:none}
    .qs-autolog-item.ok{color:var(--bull)}
    .qs-autolog-item.skip{color:var(--muted)}
    .qs-autolog-item.err{color:var(--bear)}
    .qs-autolog-wrap{border:1px solid var(--line);border-radius:var(--r2);margin:4px 10px;overflow:hidden;max-height:120px;overflow-y:auto}

    /* ── Terminal trade panel ──────────────────────────────────────────────── */
    .qs-terminal-header{background:var(--surface);border:1px solid var(--line);border-radius:var(--r3);padding:10px 14px}
    .qs-terminal-metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:1px;background:var(--line);border-radius:var(--r2);overflow:hidden;margin-top:8px}
    .qs-terminal-cell{background:var(--surface-2);padding:7px 10px;display:flex;flex-direction:column;gap:2px}
    .qs-terminal-cell .tk{font-size:9px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted-2);font-weight:600}
    .qs-terminal-cell .tv{font-family:var(--mono);font-size:13px;font-weight:700;color:var(--ink)}
    .qs-terminal-cell .tv.bull{color:var(--bull)} .qs-terminal-cell .tv.bear{color:var(--bear)}
    .qs-terminal-card{background:var(--surface);border:1px solid var(--line);border-radius:var(--r3);overflow:hidden}
    .tc-header{display:flex;align-items:center;gap:8px;padding:7px 12px;border-bottom:1px solid var(--line)}
    .tc-title{font-size:10px;font-weight:700;font-family:var(--mono);color:var(--muted-2);text-transform:uppercase;letter-spacing:.08em}
    .tc-badge{font-size:9px;font-family:var(--mono);background:var(--line);color:var(--muted);padding:1px 5px;border-radius:var(--r1)}
    .tc-empty{padding:16px 12px;text-align:center;font-size:11px;color:var(--muted-2);font-family:var(--mono)}
    .qs-score-ladder{display:flex;flex-direction:column}
    .qs-score-head{display:grid;grid-template-columns:65px 1fr 42px 62px 76px;padding:4px 12px;font-size:9px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted-2);font-family:var(--mono);border-bottom:1px solid var(--line)}
    .qs-score-row{display:grid;grid-template-columns:65px 1fr 42px 62px 76px;padding:7px 12px;border-bottom:1px solid var(--line);align-items:center}
    .qs-score-row:last-child{border-bottom:none}
    .qs-score-row:hover{background:var(--faint)}
    .tl-sym{font-family:var(--mono);font-size:12px;font-weight:700;color:var(--ink)}
    .tl-side{font-family:var(--mono);font-size:9px;font-weight:700;text-align:center}
    .tl-side.bull{color:var(--bull)} .tl-side.bear{color:var(--bear)}
    .tl-pct{font-family:var(--mono);font-size:11px;font-weight:600;text-align:right}
    .tl-pct.bull{color:var(--bull)} .tl-pct.bear{color:var(--bear)}
    .tl-pl{font-family:var(--mono);font-size:11px;font-weight:600;text-align:right}
    .tl-pl.bull{color:var(--bull)} .tl-pl.bear{color:var(--bear)}
    .qs-trade-tape{display:flex;flex-direction:column}
    .qs-tape-row{display:grid;grid-template-columns:46px 14px 60px 36px 32px 1fr;gap:6px;padding:5px 12px;border-bottom:1px solid var(--line);align-items:center}
    .qs-tape-row:last-child{border-bottom:none}
    .qs-tape-row:hover{background:var(--faint)}
    .tt-time{font-family:var(--mono);font-size:9px;color:var(--muted-2)}
    .tt-dot{font-size:8px}
    .tt-dot.tt-ok{color:var(--bull)} .tt-dot.tt-err{color:var(--bear)} .tt-dot.tt-pend{color:var(--warn)}
    .tt-sym{font-family:var(--mono);font-size:11px;font-weight:700;color:var(--ink)}
    .tt-side{font-family:var(--mono);font-size:9px;font-weight:700}
    .tt-side.bull{color:var(--bull)} .tt-side.bear{color:var(--bear)}
    .tt-qty{font-family:var(--mono);font-size:10px;color:var(--muted)}
    .tt-status{font-family:var(--mono);font-size:9px;text-transform:uppercase;letter-spacing:.04em}
    .tt-status.tt-ok{color:var(--bull)} .tt-status.tt-err{color:var(--bear)} .tt-status.tt-pend{color:var(--warn)}
    .qs-app.dark .qs-terminal-header{background:var(--surface);border-color:var(--line)}
    .qs-app.dark .qs-terminal-cell{background:var(--surface-2)}
    .qs-app.dark .qs-terminal-card{background:var(--surface);border-color:var(--line)}
    .qs-autolog-h{font-size:9px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted-2);padding:4px 10px;font-weight:600;border-bottom:1px solid var(--line)}
    .qs-agent-bar{padding:4px 16px;border-bottom:1px solid var(--line);background:var(--surface-2);display:flex;align-items:center;gap:14px;font-family:var(--mono);font-size:10px;flex-wrap:wrap}
    .agent-dot{width:7px;height:7px;border-radius:50%;display:inline-block;margin-right:5px;vertical-align:middle}
    .agent-dot.open{background:#22c55e;box-shadow:0 0 6px #22c55e88}
    .agent-dot.scanning{background:#22c55e;animation:qdot 1s infinite}
    .agent-dot.waiting{background:#f59e0b}
    .agent-dot.idle{background:var(--muted)}
    @keyframes qdot{0%,100%{opacity:1}50%{opacity:.25}}
    .qs-agent-pill{color:var(--muted-2);letter-spacing:.04em}
    .qs-agent-pill b{color:var(--ink);font-weight:700}

    /* ── Row entry animations ───────────────────────────────────────────────── */
    @keyframes rowSlideIn{
      from{opacity:0;transform:translateX(-18px)}
      to  {opacity:1;transform:translateX(0)}
    }
    @keyframes rowFadeUp{
      from{opacity:0;transform:translateY(10px)}
      to  {opacity:1;transform:translateY(0)}
    }
    @keyframes flashBull{
      0%  {background:transparent}
      30% {background:rgba(34,197,94,.18)}
      100%{background:transparent}
    }
    @keyframes flashBear{
      0%  {background:transparent}
      30% {background:rgba(248,81,73,.15)}
      100%{background:transparent}
    }
    @keyframes flashWarn{
      0%  {background:transparent}
      30% {background:rgba(245,158,11,.15)}
      100%{background:transparent}
    }
    @keyframes pulseGlow{
      0%  {box-shadow:none}
      40% {box-shadow:0 0 0 2px var(--accent)}
      100%{box-shadow:none}
    }

    /* Score ladder rows — slide in from left, stagger via nth-child */
    .qs-score-row{
      animation: rowSlideIn .35s cubic-bezier(.22,.68,0,1.2) both;
    }
    .qs-score-row:nth-child(1){animation-delay:.04s}
    .qs-score-row:nth-child(2){animation-delay:.09s}
    .qs-score-row:nth-child(3){animation-delay:.14s}
    .qs-score-row:nth-child(4){animation-delay:.19s}
    .qs-score-row:nth-child(5){animation-delay:.24s}
    .qs-score-row:nth-child(6){animation-delay:.29s}
    .qs-score-row:nth-child(7){animation-delay:.34s}
    .qs-score-row:nth-child(8){animation-delay:.39s}

    /* Trade tape rows — fade up, stagger */
    .qs-tape-row{
      animation: rowFadeUp .3s cubic-bezier(.22,.68,0,1.2) both;
    }
    .qs-tape-row:nth-child(1){animation-delay:.02s}
    .qs-tape-row:nth-child(2){animation-delay:.07s}
    .qs-tape-row:nth-child(3){animation-delay:.12s}
    .qs-tape-row:nth-child(4){animation-delay:.17s}
    .qs-tape-row:nth-child(5){animation-delay:.22s}
    .qs-tape-row:nth-child(6){animation-delay:.27s}
    .qs-tape-row:nth-child(7){animation-delay:.32s}
    .qs-tape-row:nth-child(8){animation-delay:.37s}

    /* Color flash on tape rows by order status */
    .qs-tape-row.tt-row-ok  {animation: rowFadeUp .3s cubic-bezier(.22,.68,0,1.2) both, flashBull 1.4s .3s ease-out both}
    .qs-tape-row.tt-row-err {animation: rowFadeUp .3s cubic-bezier(.22,.68,0,1.2) both, flashBear 1.4s .3s ease-out both}
    .qs-tape-row.tt-row-pend{animation: rowFadeUp .3s cubic-bezier(.22,.68,0,1.2) both, flashWarn 1.4s .3s ease-out both}

    /* Auto-trade log items — fade up */
    .qs-autolog-item{
      animation: rowFadeUp .28s ease both;
    }
    .qs-autolog-item.ok  {animation: rowFadeUp .28s ease both, flashBull 1.6s .25s ease-out both}
    .qs-autolog-item.err {animation: rowFadeUp .28s ease both, flashBear 1.6s .25s ease-out both}

    /* Metric cell value change pulse */
    .qs-terminal-cell.updated{animation: pulseGlow .9s ease both}

    /* Scanner table rows — fade in staggered */
    .qs-table tbody tr{
      animation: rowFadeUp .28s cubic-bezier(.22,.68,0,1.2) both;
    }
    .qs-table tbody tr:nth-child(1){animation-delay:.03s}
    .qs-table tbody tr:nth-child(2){animation-delay:.07s}
    .qs-table tbody tr:nth-child(3){animation-delay:.11s}
    .qs-table tbody tr:nth-child(4){animation-delay:.15s}
    .qs-table tbody tr:nth-child(5){animation-delay:.19s}
    .qs-table tbody tr:nth-child(6){animation-delay:.23s}
    .qs-table tbody tr:nth-child(7){animation-delay:.27s}
    .qs-table tbody tr:nth-child(8){animation-delay:.31s}
    .qs-table tbody tr:nth-child(9){animation-delay:.35s}
    .qs-table tbody tr:nth-child(10){animation-delay:.39s}
    .qs-table tbody tr:nth-child(n+11){animation-delay:.43s}
  </style>
</head>
<body>
  {%app_entry%}
  <footer>{%config%}{%scripts%}{%renderer%}</footer>
</body>
</html>
'''

# ── Layout helpers ────────────────────────────────────────────────────────────

def header():
    return html.Div([
        html.Div([
            html.Div("M", className="qs-brand-mark"),
            html.Span("Million Dollar Algo"),
            html.Span("v3.2.0 · HMM + Hurst", className="qs-brand-sub"),
        ], className="qs-brand"),
        html.Div([
            html.Button("Scanner",  id="tab-scanner",  n_clicks=0,
                        className="qs-tab active"),
            html.Button("Discover", id="tab-discover", n_clicks=0,
                        className="qs-tab"),
            html.Button("Trade",    id="tab-trade",    n_clicks=0,
                        className="qs-tab"),
        ], className="qs-tabs"),
        html.Div(className="qs-spacer"),
        html.Div([html.Span(className="dot"),
                  html.Span("yfinance", className="lbl"),
                  html.Span("LIVE", className="val ok-text")], className="qs-pill ok"),
        html.Div([html.Span("Million Dollar Algo", className="lbl"),
                  html.Span(id="header-time", className="val")], className="qs-pill"),
        html.Button("⚙", className="qs-icon-btn", title="Settings"),
        html.Button("◑", id="theme-btn", n_clicks=0, className="qs-icon-btn",
                    title="Toggle dark/light mode",
                    style={"fontFamily":"var(--mono)","fontWeight":700}),
    ], className="qs-header")


def subbar_idle():
    return html.Div([
        html.Span("Enter tickers and press Execute Scan",
                  style={"color":"var(--muted)"}),
        html.Div(className="qs-spacer"),
        html.Span("Engine: HMM-2 · Hurst · EMA(50)",
                  style={"fontFamily":"var(--mono)","fontSize":10,"color":"var(--muted)"}),
    ], className="qs-subbar")


def subbar_loaded(tickers, counts, selected=None):
    buys, sells, neuts = counts
    parts = [
        html.Span(f"{len(tickers)} scanned",
                  style={"fontFamily":"var(--mono)","fontWeight":600}),
        html.Div(className="sep"),
        html.Span([html.Span("BUY ",  style={"color":"var(--muted-2)"}),
                   html.Span(str(buys),   style={"fontFamily":"var(--mono)","color":"var(--bull)","fontWeight":700})]),
        html.Span([html.Span("SELL ", style={"color":"var(--muted-2)"}),
                   html.Span(str(sells),  style={"fontFamily":"var(--mono)","color":"var(--bear)","fontWeight":700})]),
        html.Span([html.Span("NEUT ", style={"color":"var(--muted-2)"}),
                   html.Span(str(neuts),  style={"fontFamily":"var(--mono)","color":"var(--muted)","fontWeight":700})]),
    ]
    if selected:
        parts += [html.Div(className="sep"),
                  html.Span("Viewing:", style={"color":"var(--muted-2)"}),
                  html.Span(selected, style={"fontFamily":"var(--mono)","fontWeight":700,"color":"var(--accent)"})]
    parts.append(html.Div(className="qs-spacer"))
    parts.append(html.Span("Engine: HMM-2 · Hurst · EMA(50)",
                            style={"fontFamily":"var(--mono)","fontSize":10,"color":"var(--muted)"}))
    return html.Div(parts, className="qs-subbar")


def center_empty():
    return html.Div([
        html.Div("◈", className="big"),
        html.Div("Market Scanner", style={"fontWeight":600,"fontSize":14,"color":"var(--ink-2)"}),
        html.Div("Enter tickers in the left panel and click Execute Scan", className="lbl"),
    ], className="qs-empty")


def chart_card(result):
    ticker = result['ticker']
    price  = result['current_price']
    sig    = result['algo_signal']
    bb     = result['bull_bear_regime']
    return html.Div([
        html.Div([
            html.Span(ticker, className="sym-big"),
            html.Span(f"{price:.2f}", className="price-big"),
            html.Span(bb,  className=f"reg-chip {REG_CHIP.get(bb,'reg-neu')}"),
            html.Span(sig, className=f"sig-chip {SIG_CHIP.get(sig,'sig-neut')}"),
            html.Div(className="spacer"),
            html.Span("■ BULL", style={"color":"#1F7A4D","fontSize":10,"fontFamily":"var(--mono)"}),
            html.Span("■ BEAR", style={"color":"#B33A3A","fontSize":10,"fontFamily":"var(--mono)","marginLeft":10}),
            html.Span("Regime View · HMM-2",
                      style={"fontSize":10,"color":"var(--muted-2)","fontFamily":"var(--mono)","marginLeft":14}),
        ], className="qs-card-h"),
        dcc.Graph(figure=build_regime_chart(result),
                  config={"displayModeBar": False},
                  style={"height": 420}),
        build_metrics_strip(result),
    ], className="qs-card")


def build_scanner_table(valid_results, selected_ticker=None):
    rows = []
    for r in valid_results:
        sig    = r["algo_signal"]
        ema_cl = "td-bull" if r["50_ema_status"]=="ABOVE" else "td-bear"
        h_cl   = "td-bull" if r["hurst_exponent"]>0.5 else "td-bear"
        bb     = r["bull_bear_regime"]
        sel    = r['ticker'] == selected_ticker
        rows.append(html.Tr([
            html.Td(r["ticker"],              className="sym"),
            html.Td(f'{r["current_price"]:.2f}', className="price"),
            html.Td(r["50_ema_status"],       className=ema_cl),
            html.Td(f'{r["hurst_exponent"]:.3f}', className=h_cl),
            html.Td(r["hurst_interpretation"]),
            html.Td(r["volatility_regime"]),
            html.Td(html.Span(bb,  className=f"reg-chip {REG_CHIP.get(bb,'reg-neu')}")),
            html.Td(html.Span(sig, className=f"sig-chip {SIG_CHIP.get(sig,'sig-neut')}")),
            html.Td(html.Button(
                "+ Scanner",
                id={"type": "add-to-scanner", "index": r["ticker"]},
                n_clicks=0,
                className="qs-add-btn",
                title=f"Add {r['ticker']} to Scanner watchlist",
            )),
        ], style={"background":"var(--accent-soft)" if sel else ""}))
    buy_tickers  = [r["ticker"] for r in valid_results if r["algo_signal"] == "BUY"]
    sell_tickers = [r["ticker"] for r in valid_results if r["algo_signal"] == "SELL"]
    return html.Div([
        html.Div([
            html.Span("Scanner Output"),
            html.Span(f"{len(valid_results)}", className="badge"),
            html.Div(className="qs-spacer"),
            html.Button(
                f"+ All BUY ({len(buy_tickers)})",
                id={"type": "add-all-signals", "index": "BUY"},
                n_clicks=0,
                className="qs-add-btn",
                style={"color":"var(--bull)","borderColor":"var(--bull)","marginRight":4},
            ) if buy_tickers else html.Span(),
            html.Button(
                f"+ All SELL ({len(sell_tickers)})",
                id={"type": "add-all-signals", "index": "SELL"},
                n_clicks=0,
                className="qs-add-btn",
                style={"color":"var(--bear)","borderColor":"var(--bear)"},
            ) if sell_tickers else html.Span(),
        ], className="qs-card-h"),
        html.Div([html.Table([
            html.Thead(html.Tr([html.Th(h) for h in
                ["Sym","Price","EMA-50","Hurst","Mode","Vol","Regime","Signal",""]])),
            html.Tbody(rows),
        ], className="qs-table")], style={"overflowX":"auto"}),
    ], className="qs-card")


def build_risk_table(sltp_results):
    ok = [r for r in sltp_results if "Error" not in r]
    if not ok: return None
    rows = [html.Tr([
        html.Td(r["Stock"],                   className="sym"),
        html.Td(f'{r["Entry Price"]:.2f}',    className="price"),
        html.Td(f'{r["Stop Loss Price"]:.2f}',className="td-bear"),
        html.Td(f'{r["Target Price"]:.2f}',   className="td-bull"),
        html.Td(f'{r["VaR %"]:.1f}%'),
        html.Td(f'{r["Risk per Unit"]:.2f}'),
    ]) for r in ok]
    return html.Div([
        html.Div([html.Span("Risk Parameters · VaR Stop-Loss"),
                  html.Span(f"{len(ok)}", className="badge")], className="qs-card-h"),
        html.Div([html.Table([
            html.Thead(html.Tr([html.Th(h) for h in
                ["Sym","Entry","Stop","Target","VaR %","Risk/Unit"]])),
            html.Tbody(rows),
        ], className="qs-table")], style={"overflowX":"auto"}),
    ], className="qs-card")


def options_calc_section():
    def field(label, inp):
        return html.Div([html.Div(label, className="qs-label"), inp],
                        style={"display":"flex","flexDirection":"column","gap":3})
    return html.Div([
        html.Div("Options · Black-Scholes", className="qs-section-h"),
        html.Div([
            html.Div([
                field("Stock Px", dcc.Input(id="bs-s",  type="number", placeholder="150.00",
                                            className="qs-input", debounce=True)),
                field("Strike",   dcc.Input(id="bs-k",  type="number", placeholder="155.00",
                                            className="qs-input", debounce=True)),
                field("DTE (days)",dcc.Input(id="bs-t", type="number", placeholder="30",
                                            className="qs-input", debounce=True)),
                field("IV %",     dcc.Input(id="bs-iv", type="number", placeholder="25",
                                            className="qs-input", debounce=True)),
                field("Type", dcc.Dropdown(id="bs-type",
                    options=[{"label":"Call","value":"call"},{"label":"Put","value":"put"}],
                    value="call", clearable=False,
                    style={"fontFamily":"var(--mono)","fontSize":11})),
                field("Contracts", dcc.Input(id="bs-n", type="number", value=1, min=1,
                                            className="qs-input", debounce=True)),
            ], className="qs-bs-grid"),
            html.Div([
                html.Span("Risk-free r %", className="qs-label",
                          style={"whiteSpace":"nowrap","marginRight":6}),
                dcc.Input(id="bs-r", type="number", value=5.25, step=0.25,
                          className="qs-input", debounce=True),
            ], style={"display":"flex","alignItems":"center","gap":6,"marginTop":4}),
            html.Button("Calculate", id="bs-btn", n_clicks=0,
                        className="qs-btn-primary", style={"marginTop":8}),
        ], style={"padding":"8px 10px","display":"flex","flexDirection":"column","gap":4}),
        html.Div(id="bs-output"),
    ], style={"borderBottom":"2px solid var(--line-strong)"})


def right_panel_empty():
    return html.Div([
        html.Div("Algo Signals · Live", className="qs-section-h"),
        html.Div("No scan results yet.", className="qs-empty-col",
                 style={"padding":"16px 10px"}),
    ])


def right_panel_loaded(valid_results, sltp_results):
    buys  = [r for r in valid_results if r["algo_signal"]=="BUY"]
    sells = [r for r in valid_results if r["algo_signal"]=="SELL"]

    def sig_items(lst):
        if not lst:
            return [html.Div("—", className="qs-empty-col")]
        return [html.Div([html.Span(r["ticker"], className="ticker"),
                          html.Span(r["hurst_interpretation"], className="conf")],
                         className="qs-sig-item") for r in lst]

    ok      = [r for r in sltp_results if "Error" not in r]
    avg_var = sum(r["VaR %"] for r in ok)/len(ok) if ok else 0
    avg_rr  = ok[0]["Reward Ratio"] if ok else 2.0
    hold    = ok[0]["Holding Days"] if ok else "—"
    pos     = ok[0]["Position"].upper() if ok else "—"

    def m(lbl, val, cls=""):
        return html.Div([html.Div(lbl, className="mk"),
                         html.Div(val, className=f"mv {cls}")], className="qs-metric")

    return html.Div([
        html.Div([html.Span("Algo Signals · Live"),
                  html.Span([html.Span(className="dot live-dot",
                              style={"width":6,"height":6,"borderRadius":"50%",
                                     "background":"var(--bull)","display":"inline-block","marginRight":4}),
                             html.Span(str(len(valid_results)),
                                       style={"fontFamily":"var(--mono)","fontSize":10})])],
                 className="qs-section-h"),
        html.Div([
            html.Div([html.Div([html.Span("▲ BUY"),html.Span(str(len(buys)),className="cnt")],
                               className="qs-sig-head buy"),
                      html.Div(sig_items(buys))], className="qs-sig-col"),
            html.Div([html.Div([html.Span("▼ SELL"),html.Span(str(len(sells)),className="cnt")],
                               className="qs-sig-head sell"),
                      html.Div(sig_items(sells))], className="qs-sig-col"),
        ], className="qs-signals-grid"),
        html.Div("Risk Metrics", className="qs-section-h",
                 style={"borderTop":"1px solid var(--line)"}),
        html.Div([
            m("Avg VaR",      f"{avg_var:.1f}%",     "warn"),
            m("R : R",        f"{avg_rr:.1f}x",       "bull"),
            m("Hold",         f"{hold}d"),
            m("Position",     pos),
            m("Buy Signals",  str(len(buys)),          "bull"),
            m("Sell Signals", str(len(sells)),         "bear"),
        ], className="qs-metric-grid"),
    ])


def statusbar(msg="Ready"):
    return html.Div([
        html.Span("● LIVE", className="ok"),
        html.Div(className="sep"),
        html.Span("yfinance · 1-day delay"),
        html.Div(className="sep"),
        html.Span("Engine: HMM-2 · Hurst · EMA(50)"),
        html.Div(className="right", children=[
            html.Span(id="status-msg", children=msg),
            html.Span(id="status-time", className="mono"),
        ]),
    ], className="qs-statusbar")

# ── App layout ────────────────────────────────────────────────────────────────
# IMPORTANT: left panel inputs are STATIC (never re-rendered by callbacks).
# Only ticker-list-area is updated after scan, so the scan button always works.

app.layout = html.Div([
    dcc.Interval(id="tick", interval=1000),
    dcc.Store(id="selected-ticker", data=None,          storage_type="local"),
    dcc.Store(id="sltp-store",      data=None,          storage_type="local"),
    dcc.Store(id="theme",           data="light",       storage_type="local"),
    dcc.Store(id="active-tab",      data="scanner",     storage_type="local"),
    dcc.Store(id="ticker-store",    data=_saved_tickers, storage_type="local"),
    dcc.Store(id="alpaca-creds-store",   data={"key":"","secret":"","paper":True}, storage_type="local"),
    dcc.Store(id="av-creds-store",       data={"key":""},                          storage_type="local"),
    dcc.Store(id="scan-results-store",   data=None,                               storage_type="session"),
    dcc.Store(id="autotrade-store",      data={"enabled":False,"qty":1,"max_trades":3,"mode":"buy_sell",
                                               "trade_style":"swing",
                                               "scan_interval":15,"discover_mode":"momentum","discover_max":10,
                                               "max_alloc_pct":10,"max_positions":5,"use_sl":True,"use_tp":True},
                                                                                  storage_type="local"),
    dcc.Store(id="autotrade-log-store",  data=[],                                 storage_type="session"),
    dcc.Store(id="agent-status-store",   data={"state":"idle","label":"","cycle":0,
                                               "last_found":0,"last_buys":0,"last_sells":0},
                                                                                  storage_type="session"),
    dcc.Store(id="position-sl-store",    data={},                                 storage_type="local"),
    dcc.Interval(id="agent-interval",    interval=15*60*1000, disabled=True,  n_intervals=0),
    dcc.Interval(id="sltp-interval",     interval=60*1000,    disabled=True,  n_intervals=0),
    header(),
    html.Div(id="agent-status-bar"),
    html.Div(id="subbar-area", children=subbar_idle()),
    html.Div([
        # Left column — scanner controls or discover controls
        html.Div([
            # ── Scanner controls ──────────────────────────────────────
            html.Div(id="scanner-controls-wrapper", children=[
            html.Div("Input Parameters", className="qs-section-h"),
            html.Div([
                html.Span("Tickers", className="qs-label"),
                dcc.Textarea(id="ticker-input", value=None,
                             className="qs-textarea",
                             placeholder="e.g. AAPL, MSFT, TSLA"),
            ], className="qs-field-block"),
            html.Div([
                html.Span("Period", className="qs-label"),
                dcc.Dropdown(id="period-select",
                    options=[{"label":l,"value":v} for l,v in
                             [("1 Day","1d"),("1 Week","1wk"),
                              ("1 Month","1mo"),("3 Months","3mo"),("6 Months","6mo"),
                              ("1 Year","1y"),("2 Years","2y"),("5 Years","5y")]],
                    value="1y", clearable=False,
                    style={"fontFamily":"var(--mono)","fontSize":12}),
            ], className="qs-field-block"),
            html.Div([
                html.Span("Hold (days)", className="qs-label"),
                dcc.Input(id="holding-days", type="number", value=10,
                          min=1, max=365, className="qs-input"),
            ], className="qs-field-block"),
            html.Div([
                html.Span("Position", className="qs-label"),
                dcc.Dropdown(id="position-type",
                    options=[{"label":"Long","value":"long"},
                             {"label":"Short","value":"short"}],
                    value="long", clearable=False,
                    style={"fontFamily":"var(--mono)","fontSize":12}),
            ], className="qs-field-block"),
            html.Div([
                html.Span("Reward : Risk", className="qs-label"),
                dcc.Input(id="reward-ratio", type="number", value=2.0,
                          min=1.0, max=10.0, step=0.5, className="qs-input"),
            ], className="qs-field-block"),
            html.Div([
                html.Button("Execute Scan", id="analyze-button", n_clicks=0,
                            className="qs-btn-primary"),
            ], className="qs-field-block"),
            ]),  # end scanner-controls-wrapper

            # ── Discover controls ─────────────────────────────────────
            html.Div(id="discover-controls", style={"display":"none"}, children=[
                html.Div("Discover Signals", className="qs-section-h"),
                html.Div([
                    html.Span("Scan Mode", className="qs-label"),
                    dcc.Dropdown(id="discover-mode",
                        options=[{"label": v["label"], "value": k}
                                 for k, v in DISCOVER_MODES.items()],
                        value="momentum", clearable=False,
                        style={"fontFamily":"var(--mono)","fontSize":12}),
                ], className="qs-field-block"),
                html.Div([
                    html.Span("Max Results", className="qs-label"),
                    dcc.Input(id="discover-max", type="number", value=8,
                              min=3, max=20, className="qs-input"),
                ], className="qs-field-block"),
                html.Div([
                    html.Button("Run Discovery", id="discover-btn", n_clicks=0,
                                className="qs-btn-primary"),
                ], className="qs-field-block"),
                html.Div(id="discover-desc",
                         style={"fontSize":10,"color":"var(--muted)","padding":"4px 0"}),
            ]),

            # ── Alpaca Trade controls ─────────────────────────────────
            html.Div(id="trade-controls", style={"display":"none"}, children=[
                html.Div("Alpaca Connection", className="qs-section-h"),
                html.Div("⚠ Keys saved to your browser only. Use Paper Trading first.",
                         className="qs-trade-warning"),
                html.Div([
                    html.Span("API Key", className="qs-label"),
                    dcc.Input(id="alpaca-key", type="password",
                              placeholder="PKXXXXXXXXXXXXXXXX",
                              className="qs-input", debounce=True),
                ], className="qs-field-block"),
                html.Div([
                    html.Span("API Secret", className="qs-label"),
                    dcc.Input(id="alpaca-secret", type="password",
                              placeholder="••••••••••••••••••••••••••••••••••••••••",
                              className="qs-input", debounce=True),
                ], className="qs-field-block"),
                html.Div([
                    html.Span("Mode", className="qs-label"),
                    dcc.Dropdown(id="alpaca-mode",
                        options=[{"label":"Paper Trading (Safe)","value":"paper"},
                                 {"label":"Live Trading (Real Money)","value":"live"}],
                        value="paper", clearable=False,
                        style={"fontFamily":"var(--mono)","fontSize":11}),
                ], className="qs-field-block"),
                html.Div([
                    html.Button("Connect", id="alpaca-connect-btn", n_clicks=0,
                                className="qs-btn-primary"),
                ], className="qs-field-block"),
                html.Div(id="alpaca-connection-status"),

                # ── Alpha Vantage market data ─────────────────────────────
                html.Div("Alpha Vantage (Market Data)", className="qs-section-h",
                         style={"borderTop":"1px solid var(--line)","marginTop":10,"paddingTop":8}),
                html.Div("Free real-time & historical data (25 req/day on free tier).",
                         className="qs-trade-warning",
                         style={"background":"var(--accent-soft)","color":"var(--accent)","borderColor":"var(--accent)"}),
                html.Div([
                    html.Span("AV API Key", className="qs-label"),
                    dcc.Input(id="av-key", type="password",
                              placeholder="Enter Alpha Vantage API key",
                              className="qs-input", debounce=True),
                ], className="qs-field-block"),
                html.Div([
                    html.Button("Connect AV", id="av-connect-btn", n_clicks=0,
                                className="qs-btn-primary"),
                    html.Button("Disconnect", id="av-disconnect-btn", n_clicks=0,
                                className="qs-btn-secondary",
                                style={"marginLeft":6}),
                ], className="qs-field-block"),
                html.Div(id="av-connection-status"),

                # Account summary strip — populated after connect / tab switch
                html.Div(id="trade-account-strip"),
                html.Div("Quick Order", className="qs-section-h",
                         style={"borderTop":"2px solid var(--line)","marginTop":4}),
                html.Div([
                    html.Span("Ticker", className="qs-label"),
                    dcc.Input(id="trade-ticker", type="text", placeholder="e.g. AAPL",
                              className="qs-input",
                              style={"textTransform":"uppercase"}),
                ], className="qs-field-block"),
                html.Div([
                    html.Span("Shares", className="qs-label"),
                    dcc.Input(id="trade-qty", type="number", value=1, min=1,
                              className="qs-input"),
                ], className="qs-field-block"),
                html.Div([
                    html.Span("Side", className="qs-label"),
                    dcc.Dropdown(id="trade-side",
                        options=[{"label":"▲ Buy","value":"buy"},
                                 {"label":"▼ Sell / Short","value":"sell"}],
                        value="buy", clearable=False,
                        style={"fontFamily":"var(--mono)","fontSize":11}),
                ], className="qs-field-block"),
                html.Div([
                    html.Button("Place Market Order", id="trade-place-btn", n_clicks=0,
                                className="qs-btn-primary"),
                ], className="qs-field-block"),
                html.Div(id="trade-order-result"),
                # ── Auto-Trade ────────────────────────────────────────
                html.Div("Auto-Trade", className="qs-section-h",
                         style={"borderTop":"2px solid var(--line)","marginTop":4}),
                html.Div([
                    html.Button("AUTO OFF", id="autotrade-toggle-btn", n_clicks=0,
                                style={"width":"100%","padding":"8px","fontFamily":"var(--mono)",
                                       "fontWeight":700,"fontSize":12,"border":"2px solid var(--line)",
                                       "borderRadius":"var(--r2)","cursor":"pointer",
                                       "background":"var(--surface-2)","color":"var(--muted)",
                                       "letterSpacing":".06em"}),
                ], className="qs-field-block"),
                html.Div([
                    html.Span("Trade Style", className="qs-label"),
                    dcc.Dropdown(id="autotrade-trade-style",
                        options=[{"label":"Day Trade",  "value":"day"},
                                 {"label":"Short Term", "value":"swing"},
                                 {"label":"Long Term",  "value":"long"}],
                        value="swing", clearable=False,
                        style={"fontFamily":"var(--mono)","fontSize":11}),
                ], className="qs-field-block"),
                html.Div([
                    html.Span("Shares/Signal", className="qs-label"),
                    dcc.Input(id="autotrade-qty", type="number", value=1, min=1,
                              className="qs-input"),
                ], className="qs-field-block"),
                html.Div([
                    html.Span("Max signals/scan", className="qs-label"),
                    dcc.Input(id="autotrade-max", type="number", value=3, min=1, max=10,
                              className="qs-input"),
                ], className="qs-field-block"),
                html.Div([
                    html.Span("Signals to act on", className="qs-label"),
                    dcc.Dropdown(id="autotrade-mode",
                        options=[{"label":"Buy + Sell","value":"buy_sell"},
                                 {"label":"Buy only","value":"buy_only"},
                                 {"label":"Sell only","value":"sell_only"}],
                        value="buy_sell", clearable=False,
                        style={"fontFamily":"var(--mono)","fontSize":11}),
                ], className="qs-field-block"),
                # ── Agent Settings ────────────────────────────────────
                html.Div("Agent Settings", className="qs-section-h",
                         style={"borderTop":"1px solid var(--line)","marginTop":4}),
                html.Div([
                    html.Span("Scan every", className="qs-label"),
                    dcc.Dropdown(id="agent-scan-interval",
                        options=[{"label":"5 min","value":5},{"label":"15 min","value":15},
                                 {"label":"30 min","value":30},{"label":"1 hour","value":60}],
                        value=15, clearable=False,
                        style={"fontFamily":"var(--mono)","fontSize":11}),
                ], className="qs-field-block"),
                html.Div([
                    html.Span("Stock source", className="qs-label"),
                    dcc.Dropdown(id="agent-discover-mode",
                        options=[{"label":"Momentum","value":"momentum"},
                                 {"label":"Breakout","value":"breakout"},
                                 {"label":"Volume Surge","value":"volume"},
                                 {"label":"Reversal","value":"reversal"}],
                        value="momentum", clearable=False,
                        style={"fontFamily":"var(--mono)","fontSize":11}),
                ], className="qs-field-block"),
                html.Div([
                    html.Span("Max stocks/scan", className="qs-label"),
                    dcc.Input(id="agent-discover-max", type="number", value=10,
                              min=3, max=20, className="qs-input"),
                ], className="qs-field-block"),
                html.Div([
                    html.Span("Max alloc/stock %", className="qs-label"),
                    dcc.Input(id="agent-max-alloc", type="number", value=10,
                              min=1, max=100, className="qs-input"),
                ], className="qs-field-block"),
                html.Div([
                    html.Span("Max open positions", className="qs-label"),
                    dcc.Input(id="agent-max-positions", type="number", value=5,
                              min=1, max=20, className="qs-input"),
                ], className="qs-field-block"),
                html.Div([
                    dcc.Checklist(id="agent-sl-tp",
                        options=[{"label":" Auto Stop-Loss","value":"use_sl"},
                                 {"label":" Auto Take-Profit","value":"use_tp"}],
                        value=["use_sl","use_tp"],
                        style={"fontFamily":"var(--mono)","fontSize":11,"color":"var(--ink)"}),
                ], className="qs-field-block"),
                html.Div(id="autotrade-warn-live"),
                html.Div(id="autotrade-log-display"),
            ]),

            # ── Trade Calculator — always static ──
            html.Div("Trade Calculator", className="qs-section-h",
                     style={"borderTop":"2px solid var(--line)", "marginTop":4}),
            html.Div([
                html.Span("Entry Price", className="qs-label"),
                dcc.Input(id="calc-entry", type="number", placeholder="150.00",
                          className="qs-input", debounce=True),
            ], className="qs-field-block"),
            html.Div([
                html.Span("Target Price", className="qs-label"),
                dcc.Input(id="calc-target", type="number", placeholder="165.00",
                          className="qs-input", debounce=True),
            ], className="qs-field-block"),
            html.Div([
                html.Span("Stop Loss", className="qs-label"),
                dcc.Input(id="calc-stop", type="number", placeholder="143.00",
                          className="qs-input", debounce=True),
            ], className="qs-field-block"),
            html.Div([
                html.Span("Shares (optional)", className="qs-label"),
                dcc.Input(id="calc-size", type="number", placeholder="100",
                          className="qs-input", debounce=True),
            ], className="qs-field-block"),
            html.Div(id="trade-calc-output"),
            # ── Correlation vs SPY — always static ──
            html.Div("Correlation vs SPY", className="qs-section-h",
                     style={"borderTop":"2px solid var(--line)", "marginTop":4}),
            html.Div([
                html.Span("Ticker", className="qs-label"),
                html.Div([
                    dcc.Input(id="corr-ticker", type="text", placeholder="e.g. AAPL",
                              className="qs-input",
                              style={"textTransform":"uppercase", "flex":1}),
                    html.Button("Go", id="corr-btn", n_clicks=0,
                                style={"padding":"5px 10px","background":"var(--ink)","color":"#fff",
                                       "border":"none","borderRadius":"var(--r2)","fontFamily":"var(--mono)",
                                       "fontSize":11,"cursor":"pointer","marginLeft":4,"flexShrink":0}),
                ], style={"display":"flex","gap":4}),
            ], className="qs-field-block"),
            html.Div(id="corr-output"),
            # Dynamic ticker list lives here — hidden until first scan
            html.Div(id="ticker-section", style={"display":"none"}, children=[
                html.Div("Tickers — click to view", className="qs-section-h",
                         style={"borderTop":"1px solid var(--line)"}),
                html.Div(id="ticker-list-area", className="qs-ticker-list"),
            ]),
        ], className="qs-left"),

        html.Div(id="center-area",
                 children=html.Div(center_empty(), className="qs-center-inner"),
                 className="qs-center"),
        # Right column — static options calc on top, dynamic scan results below
        html.Div([
            options_calc_section(),
            html.Div(id="right-area", children=right_panel_empty(),
                     style={"flex":1,"overflowY":"auto","minHeight":0}),
            html.Div(id="news-area",
                     style={"overflowY":"auto","maxHeight":320,
                            "borderTop":"1px solid var(--line)"}),
        ], className="qs-right"),
    ], className="qs-main"),
    html.Div(id="statusbar-area", children=statusbar()),
], id="qs-app-root", className="qs-app")

# ── Callbacks ─────────────────────────────────────────────────────────────────

@app.callback(
    [Output("ticker-section",   "style",    allow_duplicate=True),
     Output("ticker-list-area", "children", allow_duplicate=True),
     Output("center-area",      "children", allow_duplicate=True),
     Output("right-area",       "children", allow_duplicate=True),
     Output("subbar-area",      "children", allow_duplicate=True),
     Output("statusbar-area",   "children", allow_duplicate=True),
     Output("selected-ticker",  "data",     allow_duplicate=True),
     Output("sltp-store",       "data",     allow_duplicate=True),
     Output("ticker-store",     "data",     allow_duplicate=True),
     Output("scan-results-store","data",    allow_duplicate=True)],
    Input("analyze-button", "n_clicks"),
    [State("ticker-input",  "value"),
     State("period-select", "value"),
     State("holding-days",  "value"),
     State("position-type", "value"),
     State("reward-ratio",  "value")],
    prevent_initial_call=True,
)
def run_scan(_, ticker_input, period, holding_days, position_type, reward_ratio):
    tickers = [t.strip().upper()
               for t in (ticker_input or "").replace(",", " ").split() if t.strip()]
    if not tickers:
        return ({"display":"none"}, [], html.Div(center_empty(), className="qs-center-inner"),
                right_panel_empty(), subbar_idle(),
                statusbar("Error: no tickers"), None, None, no_update, None)

    save_settings({"tickers": ticker_input})
    scan_tuple = _do_scan(tickers, period, holding_days, position_type, reward_ratio)
    scan_summary = [{"ticker": t, "signal": r.get("algo_signal",""), "price": r.get("current_price",0)}
                    for t, r in _scan_cache.items()]
    return scan_tuple + (ticker_input, scan_summary)


@app.callback(
    [Output("center-area",     "children", allow_duplicate=True),
     Output("ticker-list-area","children", allow_duplicate=True),
     Output("subbar-area",     "children", allow_duplicate=True),
     Output("selected-ticker", "data",     allow_duplicate=True)],
    Input({'type':'ticker-btn','index':ALL}, 'n_clicks'),
    [State({'type':'ticker-btn','index':ALL}, 'id'),
     State("sltp-store", "data")],
    prevent_initial_call=True,
)
def select_ticker(n_clicks_list, ids, sltp_clean):
    ctx = callback_context
    if not ctx.triggered or not any(n for n in n_clicks_list if n):
        return no_update, no_update, no_update, no_update

    try:
        id_dict = json.loads(ctx.triggered[0]['prop_id'].rsplit('.', 1)[0])
        ticker  = id_dict['index']
    except Exception:
        return no_update, no_update, no_update, no_update

    if ticker not in _scan_cache:
        return no_update, no_update, no_update, no_update

    result        = _scan_cache[ticker]
    valid_results = list(_scan_cache.values())
    buys  = len([r for r in valid_results if r["algo_signal"]=="BUY"])
    sells = len([r for r in valid_results if r["algo_signal"]=="SELL"])
    neuts = len(valid_results) - buys - sells

    # Rebuild ticker buttons with updated active state
    ticker_btns = [
        html.Button([
            html.Div([html.Div(r['ticker'], className="tsym"),
                      html.Div(f"{r['current_price']:.2f}", className="tpx")]),
            html.Span(r['algo_signal'],
                      className=f"sig-chip {SIG_CHIP.get(r['algo_signal'],'sig-neut')}"),
        ],
        id={'type':'ticker-btn','index':r['ticker']},
        n_clicks=0,
        className=f"qs-ticker-btn {'active' if r['ticker']==ticker else ''}",
        ) for r in valid_results
    ]

    parts = [
        chart_card(result),
        build_scanner_table(valid_results, ticker),
    ]
    if sltp_clean:
        rt = build_risk_table(sltp_clean)
        if rt: parts.append(rt)

    return (
        html.Div(parts, className="qs-center-inner"),
        ticker_btns,
        subbar_loaded(list(_scan_cache.keys()), (buys, sells, neuts), ticker),
        ticker,
    )


@app.callback(
    [Output("status-time", "children"),
     Output("header-time", "children")],
    Input("tick", "n_intervals"),
)
def update_time(n):
    t = datetime.now().strftime("%H:%M:%S ET")
    return t, t


@app.callback(
    Output("qs-app-root", "className"),
    Input("theme", "data"),
)
def apply_theme(theme):
    return "qs-app dark" if theme == "dark" else "qs-app"


@app.callback(
    Output("theme", "data"),
    Input("theme-btn", "n_clicks"),
    State("theme", "data"),
    prevent_initial_call=True,
)
def toggle_theme(_, current):
    return "dark" if current == "light" else "light"


@app.callback(
    Output("bs-output", "children"),
    Input("bs-btn", "n_clicks"),
    [State("bs-s",  "value"), State("bs-k",  "value"),
     State("bs-t",  "value"), State("bs-iv", "value"),
     State("bs-type","value"), State("bs-n", "value"),
     State("bs-r",  "value")],
    prevent_initial_call=True,
)
def options_calculator(_, S, K, T, iv, opt_type, n_contracts, r_pct):
    if any(v is None for v in [S, K, T, iv]):
        return html.Div("Fill in all fields and hit Calculate.", className="qs-calc-hint")
    try:
        S, K, T, iv = float(S), float(K), float(T), float(iv)
        n  = int(n_contracts or 1)
        r  = float(r_pct or 5.25)
    except (TypeError, ValueError):
        return html.Div("Invalid input.", className="qs-calc-hint")

    bs = black_scholes(S, K, T, iv, r, opt_type)
    if bs is None:
        return html.Div("Could not compute — check inputs.", className="qs-calc-hint")

    price  = bs['price']
    total  = price * 100 * n
    prem   = price  # cost per share

    def greek(lbl, val, fmt, cls=""):
        return html.Div([html.Div(lbl, className="gk"),
                         html.Div(fmt.format(val), className=f"gv {cls}")],
                        className="qs-bs-greek")

    delta_cls = "bull" if bs['delta'] > 0 else "bear"
    theta_cls = "bear"  # always negative cost of time

    greeks_section = html.Div([
        html.Div("Greeks", className="qs-bs-section"),
        html.Div([
            greek("Price",     prem,        "${:.2f}",  "bull" if opt_type=="call" else "bear"),
            greek("Total",     total,       "${:,.2f}", ""),
            greek("Delta",     bs['delta'], "{:+.3f}",  delta_cls),
            greek("Gamma",     bs['gamma'], "{:.4f}",   "warn"),
            greek("Theta/day", bs['theta'], "{:+.3f}",  theta_cls),
            greek("Vega/1%",   bs['vega'],  "{:.3f}",   ""),
        ], className="qs-bs-greek-grid"),
    ])

    # Scenarios: recompute price at ±5% and ±10% stock moves (same DTE, same IV)
    scenario_rows = []
    for chg_pct in [10, 5, 0, -5, -10]:
        s_new  = S * (1 + chg_pct / 100)
        bs_new = black_scholes(s_new, K, T, iv, r, opt_type)
        if bs_new is None:
            continue
        opt_new  = bs_new['price']
        pnl_unit = (opt_new - prem) * 100 * n
        chg_str  = f"{chg_pct:+d}%" if chg_pct != 0 else "  0%"
        pnl_str  = f"${pnl_unit:+,.0f}"
        pnl_col  = "#1F7A4D" if pnl_unit >= 0 else "#B33A3A"
        scenario_rows.append(html.Tr([
            html.Td(chg_str, style={"color":"#1F7A4D" if chg_pct>0 else "#B33A3A" if chg_pct<0 else ""}),
            html.Td(f"${opt_new:.2f}"),
            html.Td(pnl_str, style={"color": pnl_col}),
        ]))

    # Breakeven at expiry
    if opt_type == 'call':
        be = K + prem
        be_label = f"Breakeven at expiry: ${be:.2f}  (stock must be above {be:.2f})"
    else:
        be = K - prem
        be_label = f"Breakeven at expiry: ${be:.2f}  (stock must be below {be:.2f})"

    scenarios_section = html.Div([
        html.Div("Scenarios (current DTE, same IV)", className="qs-bs-section"),
        html.Table([
            html.Thead(html.Tr([html.Th("Stock Δ"), html.Th("Opt Px"), html.Th(f"P&L ({n}×)")])),
            html.Tbody(scenario_rows),
        ], className="qs-bs-scen"),
        html.Div(be_label, className="qs-bs-be"),
    ])

    return html.Div([greeks_section, scenarios_section])


@app.callback(
    Output("trade-calc-output", "children"),
    [Input("calc-entry",  "value"),
     Input("calc-target", "value"),
     Input("calc-stop",   "value"),
     Input("calc-size",   "value")],
)
def trade_calculator(entry, target, stop, size):
    if not entry or not target or not stop:
        return html.Div("Enter entry, target and stop to see metrics.",
                        className="qs-calc-hint")
    try:
        e, t, s = float(entry), float(target), float(stop)
    except (TypeError, ValueError):
        return html.Div("Invalid numbers.", className="qs-calc-hint")

    if e <= 0 or s <= 0 or t <= 0:
        return html.Div("Prices must be positive.", className="qs-calc-hint")
    if s >= e:
        return html.Div("Stop must be below entry.", className="qs-calc-hint")

    risk    = e - s
    reward  = t - e
    rr      = reward / risk if risk > 0 else 0
    pct_tgt = (t - e) / e * 100
    pct_stp = (e - s) / e * 100
    be      = e  # simple breakeven = entry (no fees)

    def cell(label, val, cls=""):
        return html.Div([
            html.Div(label, className="ck"),
            html.Div(val,   className=f"cv {cls}"),
        ], className="qs-calc-cell")

    cells = [
        cell("R : R",      f"{rr:.2f}x",      "bull" if rr >= 2 else "warn" if rr >= 1 else "bear"),
        cell("% to Target", f"+{pct_tgt:.2f}%","bull"),
        cell("% to Stop",   f"-{pct_stp:.2f}%","bear"),
        cell("Risk / Share",f"${risk:.2f}",    "warn"),
    ]

    if size:
        try:
            n = float(size)
            profit = reward * n
            loss   = risk   * n
            cells += [
                cell("Profit",  f"${profit:,.2f}", "bull"),
                cell("Max Loss",f"${loss:,.2f}",   "bear"),
            ]
        except (TypeError, ValueError):
            pass

    return html.Div(cells, className="qs-calc-grid")


@app.callback(
    Output("corr-output", "children"),
    Input("corr-btn", "n_clicks"),
    State("corr-ticker", "value"),
    prevent_initial_call=True,
)
def correlation_vs_spy(_, ticker_raw):
    if not ticker_raw or not ticker_raw.strip():
        return html.Div("Enter a ticker and press Go.", className="qs-calc-hint")

    ticker = ticker_raw.strip().upper()
    try:
        df_tick = get_stock_bars(ticker, "1y")[["Close"]]
        df_spy  = get_stock_bars("SPY",   "1y")[["Close"]]
        df_tick.columns = [ticker]
        df_spy.columns  = ["SPY"]
        closes = df_tick.join(df_spy, how="inner")

        if ticker not in closes.columns or "SPY" not in closes.columns:
            return html.Div(f"Ticker '{ticker}' not found.", className="qs-calc-hint")

        df = closes[[ticker, "SPY"]].dropna()
        if len(df) < 20:
            return html.Div("Not enough data.", className="qs-calc-hint")

        rets   = df.pct_change().dropna()
        corr1y = float(rets[ticker].corr(rets["SPY"]))
        corr3m = float(rets.tail(63)[ticker].corr(rets.tail(63)["SPY"]))
        corr1m = float(rets.tail(21)[ticker].corr(rets.tail(21)["SPY"]))
        beta   = float(rets[ticker].cov(rets["SPY"]) / rets["SPY"].var())

        def bar_color(c):
            if c >= 0.7:  return "#1F7A4D"
            if c >= 0.4:  return "#B5851F"
            if c >= 0:    return "#8A93A1"
            return "#B33A3A"

        def corr_cls(c):
            if c >= 0.7:  return "bull"
            if c >= 0.4:  return "warn"
            if c >= 0:    return ""
            return "bear"

        def row(label, val):
            pct = max(0, min(100, abs(val) * 100))
            return html.Div([
                html.Div([
                    html.Span(label, className="ck"),
                    html.Span(f"{val:+.3f}", className=f"cv {corr_cls(val)}"),
                ], className="qs-corr-row"),
                html.Div(html.Div(style={
                    "width": f"{pct}%", "height": "100%",
                    "background": bar_color(val), "borderRadius": "3px",
                }), className="qs-corr-bar-track"),
            ], style={"display":"flex","flexDirection":"column","gap":3})

        interp = ("Strong positive" if corr1y >= 0.7
                  else "Moderate positive" if corr1y >= 0.4
                  else "Weak/none" if corr1y >= 0
                  else "Negative")

        return html.Div([
            html.Div([
                html.Span(ticker, style={"fontFamily":"var(--mono)","fontWeight":700,"fontSize":13}),
                html.Span(" vs SPY", style={"color":"var(--muted)","fontSize":11}),
                html.Span(interp, style={
                    "marginLeft":"auto","fontFamily":"var(--mono)","fontSize":10,
                    "color": bar_color(corr1y),
                }),
            ], style={"display":"flex","alignItems":"center","gap":4,
                      "marginBottom":8,"paddingBottom":6,
                      "borderBottom":"1px solid var(--line)"}),
            row("1-Year Corr", corr1y),
            row("3-Month Corr", corr3m),
            row("1-Month Corr", corr1m),
            html.Div([
                html.Span("Beta (1Y)", className="ck"),
                html.Span(f"{beta:.2f}", className=f"cv {'bull' if 0<beta<1 else 'warn' if beta>=1 else 'bear'}"),
            ], className="qs-corr-row", style={"marginTop":4,
                                                "paddingTop":6,
                                                "borderTop":"1px solid var(--line)"}),
        ], className="qs-corr-block")

    except Exception as ex:
        return html.Div(f"Error: {ex}", className="qs-calc-hint")


# ── Discover callback ─────────────────────────────────────────────────────────

@app.callback(
    [Output("ticker-section",   "style",    allow_duplicate=True),
     Output("ticker-list-area", "children", allow_duplicate=True),
     Output("center-area",      "children", allow_duplicate=True),
     Output("right-area",       "children", allow_duplicate=True),
     Output("subbar-area",      "children", allow_duplicate=True),
     Output("statusbar-area",   "children", allow_duplicate=True),
     Output("selected-ticker",  "data",     allow_duplicate=True),
     Output("sltp-store",       "data",     allow_duplicate=True),
     Output("scan-results-store","data",    allow_duplicate=True)],
    Input("discover-btn", "n_clicks"),
    [State("discover-mode",  "value"),
     State("discover-max",   "value"),
     State("period-select",  "value"),
     State("holding-days",   "value"),
     State("position-type",  "value"),
     State("reward-ratio",   "value")],
    prevent_initial_call=True,
)
def run_discovery(n, mode, max_r, period, holding_days, position_type, reward_ratio):
    if not n:
        raise dash.exceptions.PreventUpdate
    tickers = get_finviz_screener(mode, int(max_r or 8))
    if not tickers:
        return ({"display":"none"}, [], html.Div(center_empty(), className="qs-center-inner"),
                right_panel_empty(), subbar_idle(),
                statusbar("Discovery: no results (Finviz unavailable or no matches)"),
                None, None, None)
    scan_tuple = _do_scan(tickers, period, holding_days, position_type, reward_ratio)
    scan_summary = [{"ticker": t, "signal": r.get("algo_signal",""), "price": r.get("current_price",0)}
                    for t, r in _scan_cache.items()]
    return scan_tuple + (scan_summary,)


# ── Alpaca trade view helpers ─────────────────────────────────────────────────

def build_trade_center(creds):
    if not creds or not creds.get("key"):
        return html.Div([
            html.Div("◈", style={"fontSize":40,"color":"var(--muted-2)","lineHeight":1}),
            html.Div("Alpaca Trading", style={"fontWeight":600,"fontSize":14,"color":"var(--ink-2)","marginTop":8}),
            html.Div("Enter your Alpaca API credentials in the left panel to connect.",
                     style={"fontSize":11,"color":"var(--muted)","marginTop":4}),
        ], className="qs-empty")
    if not HAS_ALPACA:
        return html.Div([
            html.Div("◈", style={"fontSize":40,"color":"var(--muted-2)","lineHeight":1}),
            html.Div("alpaca-py not installed", style={"fontWeight":600,"fontSize":13,"color":"var(--bear)","marginTop":8}),
            html.Div("Run: pip install alpaca-py", style={"fontFamily":"var(--mono)","fontSize":11,"color":"var(--muted)","marginTop":4}),
        ], className="qs-empty")
    try:
        client    = TradingClient(creds["key"], creds["secret"], paper=creds.get("paper", True))
        account   = client.get_account()
        positions = client.get_all_positions()
        orders    = list(client.get_orders(GetOrdersRequest(status=QueryOrderStatus.ALL)))[:15]

        mode       = "PAPER" if creds.get("paper", True) else "LIVE"
        mode_color = "#E3B341" if creds.get("paper", True) else "#F85149"

        portfolio_val = float(account.portfolio_value)
        buying_power  = float(account.buying_power)
        equity        = float(account.equity)
        last_equity   = float(account.last_equity)
        day_pl        = equity - last_equity
        day_pl_pct    = (day_pl / last_equity * 100) if last_equity else 0
        total_upl     = sum(float(p.unrealized_pl) for p in positions)

        # ── Terminal header metrics ──────────────────────────────────────
        metrics_data = [
            ("PORTFOLIO",  f"${portfolio_val:,.2f}", ""),
            ("BUYING PWR", f"${buying_power:,.2f}",  ""),
            ("DAY P&L",    f"${day_pl:+,.2f}",        "bull" if day_pl >= 0 else "bear"),
            ("UNREALIZED", f"${total_upl:+,.2f}",     "bull" if total_upl >= 0 else "bear"),
        ]
        terminal_header = html.Div([
            html.Div([
                html.Span("●", style={"color": mode_color, "marginRight": 5, "fontSize": 9}),
                html.Span(mode + " MODE", style={
                    "color": mode_color, "fontFamily": "var(--mono)",
                    "fontWeight": 700, "fontSize": 10, "letterSpacing": ".06em",
                }),
                html.Span(" · ALGO TRADING TERMINAL", style={
                    "color": "var(--muted-2)", "fontFamily": "var(--mono)",
                    "fontSize": 9, "letterSpacing": ".06em", "marginLeft": 6,
                }),
            ], style={"marginBottom": 8}),
            html.Div([
                html.Div([
                    html.Div(k, className="tk"),
                    html.Div(v, className=f"tv {c}".strip()),
                ], className="qs-terminal-cell")
                for k, v, c in metrics_data
            ], className="qs-terminal-metrics"),
        ], className="qs-terminal-header")

        # ── Score Ladder (positions) ──────────────────────────────────────
        def pos_bar(pl_pct):
            pct_abs = abs(pl_pct) * 100
            width   = min(pct_abs / 10 * 100, 100)
            color   = "#3FB070" if pl_pct >= 0 else "#F85149"
            return html.Div(
                html.Div(style={"width": f"{width:.1f}%", "height": "4px",
                                "background": color, "borderRadius": "2px",
                                "transition": "width .3s"}),
                style={"flex": 1, "background": "var(--line)", "borderRadius": "2px",
                       "height": "4px", "margin": "0 10px", "alignSelf": "center"},
            )

        pos_rows = []
        for p in positions:
            upl    = float(p.unrealized_pl)
            uplpc  = float(p.unrealized_plpc)
            bull   = upl >= 0
            side   = p.side.value.upper() if hasattr(p.side, "value") else str(p.side).upper()
            is_long = "LONG" in side or "BUY" in side
            pos_rows.append(html.Div([
                html.Div(p.symbol, className="tl-sym"),
                pos_bar(uplpc),
                html.Div(side[:4], className="tl-side bull" if is_long else "tl-side bear"),
                html.Div(f"{uplpc*100:+.2f}%", className="tl-pct bull" if bull else "tl-pct bear"),
                html.Div(f"${upl:+,.2f}",       className="tl-pl bull"  if bull else "tl-pl bear"),
            ], className="qs-score-row"))

        pos_card = html.Div([
            html.Div([
                html.Span("▸ POSITIONS", className="tc-title"),
                html.Span(str(len(positions)), className="tc-badge"),
            ], className="tc-header"),
            html.Div([
                html.Div(["SYMBOL", "", "SIDE", "P&L %", "P&L $"],
                         className="qs-score-head"),
            ] + (pos_rows if pos_rows else [html.Div("No open positions", className="tc-empty")]),
            className="qs-score-ladder"),
        ], className="qs-terminal-card")

        # ── Trade Tape (orders) ───────────────────────────────────────────
        tape_rows = []
        for o in orders:
            status = o.status.value if hasattr(o.status, "value") else str(o.status)
            side   = o.side.value.upper() if hasattr(o.side, "value") else str(o.side).upper()
            ts     = str(o.submitted_at)[11:16] if o.submitted_at else "——"
            is_buy = "BUY" in side
            s_cls  = ("tt-ok"   if status in ("filled", "partially_filled")
                      else "tt-err"  if status in ("canceled", "rejected", "expired")
                      else "tt-pend")
            row_flash = ("tt-row-ok"   if s_cls == "tt-ok"
                         else "tt-row-err"  if s_cls == "tt-err"
                         else "tt-row-pend")
            tape_rows.append(html.Div([
                html.Div(ts, className="tt-time"),
                html.Div("●", className=f"tt-dot {s_cls}"),
                html.Div(o.symbol, className="tt-sym"),
                html.Div(side[:4], className="tt-side bull" if is_buy else "tt-side bear"),
                html.Div(str(o.qty or "—"), className="tt-qty"),
                html.Div(status.upper(), className=f"tt-status {s_cls}"),
            ], className=f"qs-tape-row {row_flash}"))

        tape_card = html.Div([
            html.Div([
                html.Span("▸ TRADE TAPE", className="tc-title"),
                html.Span(str(len(tape_rows)), className="tc-badge"),
            ], className="tc-header"),
            html.Div(tape_rows if tape_rows else [
                html.Div("No recent orders", className="tc-empty")
            ], className="qs-trade-tape"),
        ], className="qs-terminal-card")

        return html.Div([terminal_header, pos_card, tape_card],
                        style={"display": "flex", "flexDirection": "column",
                               "gap": 6, "padding": 8})
    except Exception as e:
        return html.Div([
            html.Div("◈", style={"fontSize":40,"color":"var(--bear)","lineHeight":1}),
            html.Div("Connection Error", style={"fontWeight":600,"fontSize":14,"color":"var(--bear)","marginTop":8}),
            html.Div(str(e)[:120], style={"fontSize":10,"color":"var(--muted)","fontFamily":"var(--mono)","marginTop":4}),
        ], className="qs-empty")


def trade_subbar(creds):
    if not creds or not creds.get("key"):
        return html.Div([
            html.Span("Alpaca Trading · Not connected", style={"color":"var(--muted)"}),
            html.Div(className="qs-spacer"),
            html.Span("Market orders · Day TIF",
                      style={"fontFamily":"var(--mono)","fontSize":10,"color":"var(--muted)"}),
        ], className="qs-subbar")
    mode = "Paper" if creds.get("paper", True) else "LIVE"
    mode_color = "var(--accent)" if creds.get("paper", True) else "var(--bear)"
    return html.Div([
        html.Span([html.Span("● ", style={"color":mode_color}),
                   html.Span(f"Alpaca · {mode} Trading",
                             style={"fontFamily":"var(--mono)","fontWeight":600})]),
        html.Div(className="qs-spacer"),
        html.Span("Market orders · Day TIF",
                  style={"fontFamily":"var(--mono)","fontSize":10,"color":"var(--muted)"}),
    ], className="qs-subbar")


# ── Tab switching ──────────────────────────────────────────────────────────────

@app.callback(
    [Output("active-tab",     "data"),
     Output("tab-scanner",    "className"),
     Output("tab-discover",   "className"),
     Output("tab-trade",      "className")],
    [Input("tab-scanner",  "n_clicks"),
     Input("tab-discover", "n_clicks"),
     Input("tab-trade",    "n_clicks")],
    prevent_initial_call=True,
)
def switch_tab(n_scanner, n_discover, n_trade):
    tid = dash.ctx.triggered_id
    if tid == "tab-discover":
        return "discover", "qs-tab", "qs-tab active", "qs-tab"
    if tid == "tab-trade":
        return "trade", "qs-tab", "qs-tab", "qs-tab active"
    return "scanner", "qs-tab active", "qs-tab", "qs-tab"


@app.callback(
    [Output("scanner-controls-wrapper", "style"),
     Output("discover-controls",        "style"),
     Output("trade-controls",           "style")],
    Input("active-tab", "data"),
)
def switch_panel(tab):
    if tab == "discover":
        return {"display":"none"}, {"display":"block"}, {"display":"none"}
    if tab == "trade":
        return {"display":"none"}, {"display":"none"}, {"display":"block"}
    return {"display":"block"}, {"display":"none"}, {"display":"none"}


@app.callback(
    [Output("center-area", "children", allow_duplicate=True),
     Output("subbar-area", "children", allow_duplicate=True)],
    [Input("active-tab", "data"),
     Input("trade-order-result", "children")],
    State("alpaca-creds-store", "data"),
    prevent_initial_call=True,
)
def show_trade_view(tab, order_result, creds):
    if tab != "trade":
        return no_update, no_update
    return build_trade_center(creds), trade_subbar(creds)


@app.callback(
    [Output("alpaca-connection-status", "children", allow_duplicate=True),
     Output("alpaca-creds-store", "data", allow_duplicate=True)],
    Input("alpaca-connect-btn", "n_clicks"),
    [State("alpaca-key", "value"),
     State("alpaca-secret", "value"),
     State("alpaca-mode", "value"),
     State("alpaca-creds-store", "data")],
    prevent_initial_call=True,
)
def connect_alpaca(n, key, secret, mode, current_creds):
    if not n:
        return no_update, no_update
    if not key or not key.strip():
        return html.Div("Enter API Key and Secret.", className="qs-calc-hint"), no_update
    if not secret or not secret.strip():
        return html.Div("Enter API Secret.", className="qs-calc-hint"), no_update
    if not HAS_ALPACA:
        return html.Div("alpaca-py not installed. Add it to requirements.txt and redeploy.",
                        className="qs-calc-hint"), no_update
    global _alpaca_data_creds
    paper = (mode == "paper")
    try:
        client = TradingClient(key.strip(), secret.strip(), paper=paper)
        account = client.get_account()
        creds = {"key": key.strip(), "secret": secret.strip(), "paper": paper}
        _alpaca_data_creds = {"key": key.strip(), "secret": secret.strip()}
        status = html.Div([
            html.Div(f"✓ Connected · {'Paper' if paper else 'LIVE'}",
                     style={"color":"var(--bull)","fontWeight":600,"fontSize":11,
                            "fontFamily":"var(--mono)"}),
            html.Div(f"Buying Power: ${float(account.buying_power):,.2f}",
                     className="qs-trade-info"),
            html.Div(f"Portfolio: ${float(account.portfolio_value):,.2f}",
                     className="qs-trade-info"),
        ], className="qs-trade-status connected")
        return status, creds
    except Exception as e:
        status = html.Div([
            html.Div("✗ Connection failed",
                     style={"color":"var(--bear)","fontWeight":600,"fontSize":11}),
            html.Div(str(e)[:100], style={"fontSize":10,"color":"var(--muted)","marginTop":2}),
        ], className="qs-trade-status error")
        _alpaca_data_creds = {}
        return status, {"key":"","secret":"","paper":True}


@app.callback(
    Output("trade-order-result", "children"),
    Input("trade-place-btn", "n_clicks"),
    [State("trade-ticker", "value"),
     State("trade-qty", "value"),
     State("trade-side", "value"),
     State("alpaca-creds-store", "data")],
    prevent_initial_call=True,
)
def place_alpaca_order(n, ticker, qty, side, creds):
    if not n:
        return no_update
    if not creds or not creds.get("key"):
        return html.Div("Not connected. Connect to Alpaca first.",
                        className="qs-order-flash err")
    if not ticker or not ticker.strip():
        return html.Div("Enter a ticker symbol.", className="qs-order-flash err")
    if not HAS_ALPACA:
        return html.Div("alpaca-py not installed.", className="qs-order-flash err")
    ticker = ticker.strip().upper()
    qty = max(1, int(qty or 1))
    try:
        client = TradingClient(creds["key"], creds["secret"], paper=creds.get("paper", True))
        order_data = MarketOrderRequest(
            symbol=ticker,
            qty=qty,
            side=OrderSide.BUY if side == "buy" else OrderSide.SELL,
            time_in_force=TimeInForce.DAY,
        )
        order = client.submit_order(order_data)
        return html.Div([
            html.Div("✓ Order submitted",
                     style={"fontWeight":600,"color":"var(--bull)"}),
            html.Div(f"{side.upper()} {qty} × {ticker}  ·  Market  ·  DAY",
                     style={"marginTop":2}),
            html.Div(f"ID: {str(order.id)[:8]}…",
                     style={"color":"var(--muted)","marginTop":1}),
        ], className="qs-order-flash ok")
    except Exception as e:
        return html.Div([
            html.Div("✗ Order failed", style={"fontWeight":600}),
            html.Div(str(e)[:100], style={"marginTop":2}),
        ], className="qs-order-flash err")


@app.callback(
    [Output("alpaca-key",    "value"),
     Output("alpaca-secret", "value"),
     Output("alpaca-mode",   "value"),
     Output("alpaca-connection-status", "children", allow_duplicate=True)],
    Input("alpaca-creds-store", "data"),
    prevent_initial_call='initial_duplicate',
)
def restore_alpaca_fields(creds):
    if not creds or not creds.get("key"):
        return "", "", "paper", html.Div()
    mode = "paper" if creds.get("paper", True) else "live"
    hint = html.Div("🔑 Credentials restored — click Connect to verify.",
                    style={"fontSize":10,"color":"var(--muted)","padding":"4px 10px",
                           "fontFamily":"var(--mono)"})
    return creds.get("key",""), creds.get("secret",""), mode, hint


# ── Alpha Vantage connect / disconnect ───────────────────────────────────────

@app.callback(
    [Output("av-connection-status", "children", allow_duplicate=True),
     Output("av-creds-store", "data", allow_duplicate=True)],
    [Input("av-connect-btn", "n_clicks"),
     Input("av-disconnect-btn", "n_clicks")],
    State("av-key", "value"),
    prevent_initial_call=True,
)
def connect_av(n_conn, n_disc, key):
    global _av_key
    ctx = callback_context
    if not ctx.triggered:
        raise dash.exceptions.PreventUpdate
    trigger = ctx.triggered[0]["prop_id"].split(".")[0]
    if trigger == "av-disconnect-btn":
        _av_key = ""
        msg = html.Div("Disconnected.", style={"fontSize":10,"color":"var(--muted)",
                                               "fontFamily":"var(--mono)","padding":"4px 10px"})
        return msg, {"key": ""}
    if not key or not key.strip():
        return html.Div("Enter your Alpha Vantage API key.",
                        className="qs-calc-hint"), dash.no_update
    import requests as _req
    try:
        url = (f"https://www.alphavantage.co/query"
               f"?function=GLOBAL_QUOTE&symbol=IBM&apikey={key.strip()}")
        r = _req.get(url, timeout=8)
        r.raise_for_status()
        data = r.json()
        if "Global Quote" not in data:
            raise ValueError(data.get("Note") or data.get("Information") or "Invalid key or rate limit")
        price_str = data["Global Quote"].get("05. price", "")
        if not price_str:
            raise ValueError("Empty quote — key may be invalid or rate-limited")
        _av_key = key.strip()
        status = html.Div([
            html.Div("✓ Alpha Vantage connected",
                     style={"color":"var(--bull)","fontWeight":600,"fontSize":11,
                            "fontFamily":"var(--mono)"}),
            html.Div("Real-time & historical data active (25 req/day free tier)",
                     style={"fontSize":10,"color":"var(--muted)","marginTop":2}),
        ])
        return status, {"key": key.strip()}
    except Exception as e:
        _av_key = ""
        err = html.Div([
            html.Div("✗ Alpha Vantage connection failed",
                     style={"color":"var(--bear)","fontWeight":600,"fontSize":11}),
            html.Div(str(e)[:120], style={"fontSize":10,"color":"var(--muted)","marginTop":2}),
        ])
        return err, {"key": ""}


@app.callback(
    [Output("av-key",               "value"),
     Output("av-connection-status", "children", allow_duplicate=True)],
    Input("av-creds-store", "data"),
    prevent_initial_call='initial_duplicate',
)
def restore_av_fields(creds):
    global _av_key
    if not creds or not creds.get("key"):
        return "", html.Div()
    _av_key = creds["key"]
    hint = html.Div("🔑 AV key restored — data source: AlphaVantage",
                    style={"fontSize":10,"color":"var(--muted)","padding":"4px 10px",
                           "fontFamily":"var(--mono)"})
    return creds["key"], hint


@app.callback(
    Output("trade-ticker", "value"),
    Input("selected-ticker", "data"),
    prevent_initial_call=True,
)
def fill_trade_ticker(ticker):
    return ticker if ticker else no_update


# ── News panel ─────────────────────────────────────────────────────────────────

@app.callback(
    Output("news-area", "children"),
    Input("selected-ticker", "data"),
    prevent_initial_call=True,
)
def update_news(ticker):
    if not ticker:
        return html.Div()
    fundament, ticker_news = get_finviz_quote(ticker)
    cnbc_news  = get_cnbc_news(5)
    sa_news    = get_seeking_alpha_news(ticker, 5)
    return build_news_panel(ticker, ticker_news, cnbc_news, fundament, sa_news)


# ── Agent status bar ──────────────────────────────────────────────────────────

@app.callback(
    Output("agent-status-bar", "children"),
    [Input("tick",               "n_intervals"),
     Input("agent-status-store", "data"),
     Input("autotrade-store",    "data")],
    prevent_initial_call=False,
)
def render_agent_bar(_, agent, at):
    at    = at    or {}
    agent = agent or {}
    ms    = market_status()
    enabled = at.get("enabled", False)

    if not enabled:
        return html.Div([
            html.Span([html.Span(className="agent-dot idle"),
                       "AUTO TRADE OFF"], style={"color":"var(--muted)","fontWeight":700}),
            html.Span(f"{ms['et']}", className="qs-agent-pill"),
            html.Span(["● ",ms["label"]], className="qs-agent-pill",
                      style={"color": "#22c55e" if ms["is_open"] else "#f59e0b"}),
            _data_source_pill(),
        ], className="qs-agent-bar")

    state = agent.get("state", "idle")
    dot   = "scanning" if state == "scanning" else ("waiting" if not ms["is_open"] else "open")
    style_key   = at.get("trade_style", "swing")
    style_label = _TRADE_STYLES.get(style_key, _TRADE_STYLES["swing"])["label"]
    style_color = {"day":"#f59e0b","swing":"#818cf8","long":"#22c55e"}.get(style_key,"#818cf8")
    pills = [html.Span(["● ", style_label], className="qs-agent-pill",
                       style={"color": style_color, "fontWeight": 600})]
    if agent.get("label"):
        pills.append(html.Span(agent["label"], className="qs-agent-pill"))
    if agent.get("last_found"):
        pills.append(html.Span([html.B(str(agent["last_found"])), " stocks · ",
                                html.B(str(agent.get("last_buys",0))), " BUY · ",
                                html.B(str(agent.get("last_sells",0))), " SELL"],
                               className="qs-agent-pill"))
    if agent.get("cycle", 0) > 0:
        pills.append(html.Span(["Cycle #", html.B(str(agent["cycle"]))], className="qs-agent-pill"))
    pills.append(html.Span(ms["et"], className="qs-agent-pill"))
    pills.append(html.Span(["● ", ms["label"]], className="qs-agent-pill",
                           style={"color": "#22c55e" if ms["is_open"] else "#f59e0b"}))
    pills.append(_data_source_pill())

    label = {"idle":"IDLE","scanning":"SCANNING","waiting":"WAITING"}.get(state, state.upper())
    return html.Div([
        html.Span([html.Span(className=f"agent-dot {dot}"), label],
                  style={"fontWeight":700,"color":"var(--ink)"}),
        *pills,
    ], className="qs-agent-bar")


# ── Save agent settings → autotrade-store ─────────────────────────────────────

@app.callback(
    Output("autotrade-store", "data", allow_duplicate=True),
    [Input("agent-scan-interval",  "value"),
     Input("agent-discover-mode",  "value"),
     Input("agent-discover-max",   "value"),
     Input("agent-max-alloc",      "value"),
     Input("agent-max-positions",  "value"),
     Input("agent-sl-tp",          "value")],
    State("autotrade-store", "data"),
    prevent_initial_call=True,
)
def save_agent_settings(interval, dmode, dmax, alloc, maxpos, sl_tp, store):
    store = store or {}
    if interval:  store["scan_interval"]  = int(interval)
    if dmode:     store["discover_mode"]  = dmode
    if dmax:      store["discover_max"]   = int(dmax)
    if alloc:     store["max_alloc_pct"]  = int(alloc)
    if maxpos:    store["max_positions"]  = int(maxpos)
    sl_tp = sl_tp or []
    store["use_sl"] = "use_sl" in sl_tp
    store["use_tp"] = "use_tp" in sl_tp
    return store


# ── Enable / disable agent intervals when AUTO ON/OFF changes ─────────────────

@app.callback(
    [Output("agent-interval", "disabled"),
     Output("agent-interval", "interval"),
     Output("sltp-interval",  "disabled")],
    Input("autotrade-store", "data"),
    prevent_initial_call=False,
)
def toggle_intervals(store):
    store   = store or {}
    enabled = store.get("enabled", False)
    ms      = market_status()
    minutes = int(store.get("scan_interval", 15))
    use_sl  = store.get("use_sl", True)
    use_tp  = store.get("use_tp", True)
    agent_dis = not (enabled and ms["is_open"])
    sltp_dis  = not (enabled and ms["is_open"] and (use_sl or use_tp))
    return agent_dis, minutes * 60 * 1000, sltp_dis


# ── Auto-scan (fires on agent-interval) ───────────────────────────────────────

@app.callback(
    [Output("scan-results-store",  "data",     allow_duplicate=True),
     Output("agent-status-store",  "data",     allow_duplicate=True),
     Output("ticker-section",      "style",    allow_duplicate=True),
     Output("ticker-list-area",    "children", allow_duplicate=True),
     Output("center-area",         "children", allow_duplicate=True),
     Output("right-area",          "children", allow_duplicate=True),
     Output("subbar-area",         "children", allow_duplicate=True),
     Output("statusbar-area",      "children", allow_duplicate=True),
     Output("selected-ticker",     "data",     allow_duplicate=True),
     Output("sltp-store",          "data",     allow_duplicate=True)],
    Input("agent-interval", "n_intervals"),
    [State("autotrade-store",    "data"),
     State("alpaca-creds-store", "data"),
     State("agent-status-store", "data")],
    prevent_initial_call=True,
)
def auto_scan(n, at_store, creds, agent):
    import datetime as _dt
    at_store = at_store or {}
    agent    = agent    or {}

    ms = market_status()
    if not ms["is_open"]:
        new_agent = {**agent, "state": "waiting", "label": ms["label"]}
        return (no_update, new_agent) + (no_update,) * 8

    if not at_store.get("enabled"):
        raise dash.exceptions.PreventUpdate

    dmode     = at_store.get("discover_mode", "momentum")
    dmax      = int(at_store.get("discover_max", 10))
    style_key = at_store.get("trade_style", "swing")
    _st       = _TRADE_STYLES.get(style_key, _TRADE_STYLES["swing"])
    period    = _st["period"]
    hdays     = _st["hdays"]
    rratio    = _st["rratio"]
    ptype     = "long"
    cycle   = agent.get("cycle", 0) + 1
    ts      = _dt.datetime.utcnow().strftime("%H:%M UTC")

    new_agent = {**agent, "state": "scanning", "label": f"Scanning {dmax} stocks ({dmode})…",
                 "cycle": cycle}

    tickers = get_finviz_screener(dmode, dmax)
    if not tickers:
        new_agent = {**new_agent, "state": "idle",
                     "label": f"Scan #{cycle}: Finviz unavailable — {ts}"}
        return (None, new_agent) + (no_update,) * 8

    scan_tuple   = _do_scan(tickers, period, hdays, ptype, rratio)
    scan_summary = [{"ticker": t, "signal": r.get("algo_signal",""), "price": r.get("current_price",0)}
                    for t, r in _scan_cache.items()]
    buys  = sum(1 for x in scan_summary if x["signal"] == "BUY")
    sells = sum(1 for x in scan_summary if x["signal"] == "SELL")

    new_agent = {**new_agent, "state": "idle",
                 "label": f"Scan #{cycle} · {ts}",
                 "last_found": len(scan_summary),
                 "last_buys": buys, "last_sells": sells}

    return (scan_summary, new_agent) + scan_tuple


# ── SL/TP watcher (fires every 60 s when market open + auto ON) ───────────────

@app.callback(
    [Output("autotrade-log-store", "data",     allow_duplicate=True),
     Output("position-sl-store",   "data",     allow_duplicate=True)],
    Input("sltp-interval", "n_intervals"),
    [State("autotrade-store",    "data"),
     State("alpaca-creds-store", "data"),
     State("position-sl-store",  "data"),
     State("autotrade-log-store","data")],
    prevent_initial_call=True,
)
def sltp_watcher(n, at_store, creds, sl_store, log):
    import datetime as _dt
    at_store = at_store or {}
    creds    = creds    or {}
    sl_store = sl_store or {}
    log      = list(log or [])

    if not at_store.get("enabled") or not creds.get("key"):
        raise dash.exceptions.PreventUpdate
    if not sl_store:
        raise dash.exceptions.PreventUpdate
    if not HAS_ALPACA:
        raise dash.exceptions.PreventUpdate

    ms = market_status()
    if not ms["is_open"]:
        raise dash.exceptions.PreventUpdate

    ts = _dt.datetime.utcnow().strftime("%H:%M")
    try:
        client    = TradingClient(creds["key"], creds["secret"],
                                  paper=creds.get("paper", True))
        positions = {p.symbol: p for p in client.get_all_positions()}
        new_sl_store = dict(sl_store)

        for ticker, levels in list(sl_store.items()):
            if ticker not in positions:
                del new_sl_store[ticker]
                continue
            pos     = positions[ticker]
            cur     = float(pos.current_price)
            sl      = float(levels.get("sl", 0))
            tp      = float(levels.get("tp", 0))
            qty     = int(float(pos.qty))
            reason  = ""

            if at_store.get("use_sl") and sl > 0 and cur <= sl:
                reason = f"stop-loss hit @ ${cur:.2f} (SL ${sl:.2f})"
            elif at_store.get("use_tp") and tp > 0 and cur >= tp:
                reason = f"take-profit hit @ ${cur:.2f} (TP ${tp:.2f})"

            if reason:
                try:
                    req = MarketOrderRequest(symbol=ticker, qty=qty,
                                            side=OrderSide.SELL,
                                            time_in_force=TimeInForce.DAY)
                    client.submit_order(req)
                    log.append({"msg": f"SELL {qty}×{ticker} · {reason}",
                                "reason": reason, "status": "ok", "ts": ts})
                    del new_sl_store[ticker]
                except Exception as e:
                    log.append({"msg": f"ERR {ticker} SL/TP: {str(e)[:40]}",
                                "reason": "", "status": "err", "ts": ts})

        return log[-50:], new_sl_store
    except Exception as e:
        log.append({"msg": f"SL/TP watcher error: {str(e)[:60]}",
                    "reason": "", "status": "err", "ts": ts})
        return log[-50:], sl_store


# ── Restore ticker textarea from localStorage on page load ────────────────────

@app.callback(
    Output("ticker-input", "value"),
    Input("ticker-store", "data"),
    prevent_initial_call=False,
)
def restore_ticker_input(stored):
    return stored or _saved_tickers


# ── Add single ticker from Scanner to watchlist ───────────────────────────────

@app.callback(
    [Output("ticker-input", "value",  allow_duplicate=True),
     Output("ticker-store", "data",   allow_duplicate=True)],
    Input({"type": "add-to-scanner", "index": ALL}, "n_clicks"),
    [State({"type": "add-to-scanner", "index": ALL}, "id"),
     State("ticker-store", "data")],
    prevent_initial_call=True,
)
def add_ticker_to_scanner(n_clicks_list, ids, current_tickers):
    ctx = callback_context
    if not ctx.triggered or not any(n for n in (n_clicks_list or []) if n):
        raise dash.exceptions.PreventUpdate
    try:
        id_dict = json.loads(ctx.triggered[0]["prop_id"].rsplit(".", 1)[0])
        ticker = id_dict["index"].upper()
    except Exception:
        raise dash.exceptions.PreventUpdate
    existing = [t.strip().upper() for t in (current_tickers or "AAPL,MSFT,AMZN").split(",") if t.strip()]
    if ticker not in existing:
        existing.append(ticker)
    new_val = ",".join(existing)
    return new_val, new_val


# ── Add all BUY or SELL tickers from Scanner to watchlist ────────────────────

@app.callback(
    [Output("ticker-input", "value",  allow_duplicate=True),
     Output("ticker-store", "data",   allow_duplicate=True)],
    Input({"type": "add-all-signals", "index": ALL}, "n_clicks"),
    [State({"type": "add-all-signals", "index": ALL}, "id"),
     State("scan-results-store", "data"),
     State("ticker-store", "data")],
    prevent_initial_call=True,
)
def add_all_signal_tickers(n_clicks_list, ids, scan_results, current_tickers):
    ctx = callback_context
    if not ctx.triggered or not any(n for n in (n_clicks_list or []) if n):
        raise dash.exceptions.PreventUpdate
    try:
        id_dict = json.loads(ctx.triggered[0]["prop_id"].rsplit(".", 1)[0])
        signal_type = id_dict["index"].upper()  # "BUY" or "SELL"
    except Exception:
        raise dash.exceptions.PreventUpdate
    to_add = [item["ticker"] for item in (scan_results or []) if item.get("signal", "").upper() == signal_type]
    existing = [t.strip().upper() for t in (current_tickers or "").split(",") if t.strip()]
    for t in to_add:
        if t not in existing:
            existing.append(t)
    new_val = ",".join(existing)
    return new_val, new_val


# ── Auto-trade toggle ──────────────────────────────────────────────────────────

@app.callback(
    [Output("autotrade-store",      "data",     allow_duplicate=True),
     Output("autotrade-toggle-btn", "children", allow_duplicate=True),
     Output("autotrade-toggle-btn", "className",allow_duplicate=True)],
    Input("autotrade-toggle-btn", "n_clicks"),
    State("autotrade-store", "data"),
    prevent_initial_call=True,
)
def toggle_autotrade(n, store):
    if not n:
        raise dash.exceptions.PreventUpdate
    store = store or {"enabled": False, "qty": 1, "max_trades": 3, "mode": "buy_sell"}
    store["enabled"] = not store.get("enabled", False)
    if store["enabled"]:
        return store, "AUTO ON", "qs-btn autotrade-on"
    return store, "AUTO OFF", "qs-btn"


# ── Save auto-trade settings when qty/max/mode change ─────────────────────────

@app.callback(
    Output("autotrade-store", "data", allow_duplicate=True),
    [Input("autotrade-qty",          "value"),
     Input("autotrade-max",          "value"),
     Input("autotrade-mode",         "value"),
     Input("autotrade-trade-style",  "value")],
    State("autotrade-store", "data"),
    prevent_initial_call=True,
)
def save_autotrade_settings(qty, max_t, mode, style, store):
    store = store or {"enabled": False, "qty": 1, "max_trades": 3, "mode": "buy_sell",
                      "trade_style": "swing"}
    if qty:   store["qty"]        = int(qty)
    if max_t: store["max_trades"] = int(max_t)
    if mode:  store["mode"]       = mode
    if style:
        store["trade_style"] = style
        # auto-update scan interval from preset when style changes
        triggered = (callback_context.triggered or [{}])[0].get("prop_id", "")
        if "trade-style" in triggered:
            preset = _TRADE_STYLES.get(style, {})
            if preset:
                store["scan_interval"] = preset["scan_interval"]
    return store


# ── Account strip (left panel) ─────────────────────────────────────────────────

@app.callback(
    Output("trade-account-strip", "children", allow_duplicate=True),
    [Input("alpaca-creds-store", "data"),
     Input("active-tab",         "data")],
    prevent_initial_call=True,
)
def update_account_strip(creds, tab):
    if tab != "trade":
        return no_update
    if not creds or not creds.get("key"):
        return html.Div()
    if not HAS_ALPACA:
        return html.Div()
    try:
        client = TradingClient(creds["key"], creds["secret"],
                               paper=creds.get("paper", True))
        acct = client.get_account()
        pv  = float(acct.portfolio_value)
        bp  = float(acct.buying_power)
        mode_lbl = "PAPER" if creds.get("paper", True) else "LIVE"
        mode_color = "#888" if creds.get("paper", True) else "var(--bear)"
        return html.Div([
            html.Div(style={"fontSize":"9px","textTransform":"uppercase",
                            "letterSpacing":".06em","color":mode_color,
                            "fontWeight":"700","padding":"4px 10px 2px"},
                     children=f"● {mode_lbl} MODE"),
            html.Div(className="qs-acct-strip", children=[
                html.Div(className="qs-acct-cell", children=[
                    html.Span("Portfolio", className="ak"),
                    html.Span(f"${pv:,.2f}", className="av"),
                ]),
                html.Div(className="qs-acct-cell", children=[
                    html.Span("Buying Power", className="ak"),
                    html.Span(f"${bp:,.2f}", className="av"),
                ]),
            ]),
        ])
    except Exception:
        return html.Div()


# ── Live-mode warning when auto-trade is on ───────────────────────────────────

@app.callback(
    Output("autotrade-warn-live", "children", allow_duplicate=True),
    [Input("autotrade-store",    "data"),
     Input("alpaca-creds-store", "data")],
    prevent_initial_call=True,
)
def autotrade_warn_live(at_store, creds):
    at_store = at_store or {}
    creds    = creds    or {}
    if at_store.get("enabled") and not creds.get("paper", True):
        return html.Div("⚠ Live trading — real orders will be placed",
                        style={"color":"var(--bear)","fontSize":"10px",
                               "padding":"4px 10px","fontWeight":"600"})
    return html.Div()


# ── Auto-trade log display ─────────────────────────────────────────────────────

@app.callback(
    Output("autotrade-log-display", "children", allow_duplicate=True),
    Input("autotrade-log-store", "data"),
    prevent_initial_call=True,
)
def update_autotrade_log(log):
    if not log:
        return html.Div()
    items = []
    for entry in reversed(log[-20:]):
        cls = "qs-autolog-item " + entry.get("status", "skip")
        reason = entry.get("reason", "")
        items.append(html.Div(className=cls, children=[
            html.Div(style={"display":"flex","justifyContent":"space-between"}, children=[
                html.Span(entry.get("msg", ""), style={"fontWeight":"600"}),
                html.Span(entry.get("ts", ""), style={"opacity":".6"}),
            ]),
            html.Div(reason, style={"fontSize":"9px","opacity":".7","marginTop":"1px"}) if reason else None,
        ]))
    return html.Div([
        html.Div("Auto-Trade Log", className="qs-autolog-h"),
        html.Div(items),
    ], className="qs-autolog-wrap")


# ── Auto-trade executor ────────────────────────────────────────────────────────

@app.callback(
    [Output("autotrade-log-store", "data",  allow_duplicate=True),
     Output("position-sl-store",   "data",  allow_duplicate=True)],
    Input("scan-results-store", "data"),
    [State("autotrade-store",    "data"),
     State("alpaca-creds-store", "data"),
     State("autotrade-log-store","data"),
     State("position-sl-store",  "data"),
     State("sltp-store",         "data")],
    prevent_initial_call=True,
)
def auto_trade(scan_results, at_store, creds, existing_log, sl_store, sltp_data):
    import datetime as _dt
    at_store = at_store or {}
    creds    = creds    or {}
    log      = list(existing_log or [])
    sl_store = dict(sl_store or {})

    if not at_store.get("enabled"):
        raise dash.exceptions.PreventUpdate
    if not creds.get("key") or not scan_results:
        raise dash.exceptions.PreventUpdate
    if not HAS_ALPACA:
        raise dash.exceptions.PreventUpdate

    ms = market_status()
    if not ms["is_open"]:
        raise dash.exceptions.PreventUpdate

    qty          = int(at_store.get("qty", 1))
    max_trades   = int(at_store.get("max_trades", 3))
    mode         = at_store.get("mode", "buy_sell")
    max_alloc    = float(at_store.get("max_alloc_pct", 10)) / 100
    max_pos      = int(at_store.get("max_positions", 5))
    use_sl       = at_store.get("use_sl", True)
    use_tp       = at_store.get("use_tp", True)
    ts           = _dt.datetime.utcnow().strftime("%H:%M")

    try:
        client = TradingClient(creds["key"], creds["secret"],
                               paper=creds.get("paper", True))
        acct   = client.get_account()
        bp     = float(acct.buying_power)
        pv     = float(acct.portfolio_value)

        # build position map
        all_pos   = client.get_all_positions()
        positions = {p.symbol: float(p.qty) for p in all_pos}

        # don't trade if already at max open positions
        if len(positions) >= max_pos:
            log.append({"msg": f"SKIP — already at max {max_pos} positions",
                        "reason": "", "status": "skip", "ts": ts})
            return log[-50:], sl_store

        placed = 0
        for item in scan_results:
            if placed >= max_trades:
                break
            ticker = item.get("ticker", "")
            signal = item.get("signal", "").upper()
            price  = float(item.get("price", 0))

            # build reason string from cached analysis
            cached = _scan_cache.get(ticker, {})
            reason_parts = []
            bb  = cached.get("bull_bear_regime", "")
            vr  = cached.get("volatility_regime", "")
            hi  = cached.get("hurst_interpretation", "")
            ema = cached.get("50_ema_status", "")
            if bb:  reason_parts.append(bb)
            if vr:  reason_parts.append(vr)
            if hi:  reason_parts.append(hi)
            if ema: reason_parts.append(f"EMA {ema}")
            reason = " · ".join(reason_parts) if reason_parts else "HMM signal"

            if signal == "BUY" and mode in ("buy_sell", "buy_only"):
                # skip if already holding
                if ticker in positions:
                    log.append({"msg": f"SKIP {ticker} BUY — already holding {positions[ticker]:.0f} shares",
                                "reason": reason, "status": "skip", "ts": ts})
                    continue
                cost = price * qty
                # skip if insufficient buying power
                if bp < cost:
                    log.append({"msg": f"SKIP {ticker} BUY — bp ${bp:.0f} < ${cost:.0f}",
                                "reason": reason, "status": "skip", "ts": ts})
                    continue
                # skip if would exceed max allocation
                if pv > 0 and (cost / pv) > max_alloc:
                    log.append({"msg": f"SKIP {ticker} BUY — ${cost:.0f} exceeds {max_alloc*100:.0f}% alloc",
                                "reason": reason, "status": "skip", "ts": ts})
                    continue
                try:
                    req = MarketOrderRequest(symbol=ticker, qty=qty,
                                            side=OrderSide.BUY,
                                            time_in_force=TimeInForce.DAY)
                    client.submit_order(req)
                    bp -= cost
                    placed += 1
                    # store SL/TP from sltp-store (passed via State)
                    sl_lvl = 0
                    tp_lvl = 0
                    # sltp_data_ref is the sltp-store list — we get it via State below
                    for _sltp_row in (sltp_data or []):
                        if isinstance(_sltp_row, dict) and _sltp_row.get("ticker") == ticker:
                            if use_sl: sl_lvl = float(_sltp_row.get("Stop Loss Price") or 0)
                            if use_tp: tp_lvl = float(_sltp_row.get("Target Price")    or 0)
                            break
                    sl_store[ticker] = {"sl": sl_lvl, "tp": tp_lvl, "qty": qty, "entry": price}
                    sl_note = f" · SL ${sl_lvl:.2f} TP ${tp_lvl:.2f}" if (sl_lvl or tp_lvl) else ""
                    log.append({"msg": f"BUY {qty}×{ticker} @ ~${price:.2f}{sl_note}",
                                "reason": reason, "status": "ok", "ts": ts})
                except Exception as e:
                    log.append({"msg": f"ERR {ticker} BUY: {str(e)[:40]}",
                                "reason": reason, "status": "err", "ts": ts})

            elif signal == "SELL" and mode in ("buy_sell", "sell_only"):
                if ticker not in positions:
                    log.append({"msg": f"SKIP {ticker} SELL — no position",
                                "reason": reason, "status": "skip", "ts": ts})
                    continue
                sell_qty = min(qty, int(positions[ticker]))
                if sell_qty <= 0:
                    continue
                try:
                    req = MarketOrderRequest(symbol=ticker, qty=sell_qty,
                                            side=OrderSide.SELL,
                                            time_in_force=TimeInForce.DAY)
                    client.submit_order(req)
                    placed += 1
                    log.append({"msg": f"SELL {sell_qty}×{ticker} @ ~${price:.2f}",
                                "reason": reason, "status": "ok", "ts": ts})
                except Exception as e:
                    log.append({"msg": f"ERR {ticker} SELL: {str(e)[:40]}",
                                "reason": reason, "status": "err", "ts": ts})

    except Exception as e:
        log.append({"msg": f"Auto-trade error: {str(e)[:60]}", "status": "err", "ts": ts})

    return log[-50:], sl_store


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 8050))
    is_railway = bool(os.environ.get("RAILWAY_ENVIRONMENT"))
    if not is_railway:
        import threading, webbrowser
        threading.Timer(1.5, lambda: webbrowser.open(f"http://127.0.0.1:{port}")).start()
    app.run(debug=False, host="0.0.0.0", port=port)
