"""Core quant analysis: multi-factor signals, HMM, Hurst, scoring, VaR."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from hurst import compute_Hc
from hmmlearn.hmm import GaussianHMM
from scipy.stats import norm
from sklearn.preprocessing import StandardScaler

from quant.data import get_stock_bars


def hurst_exponent(prices) -> float:
    if isinstance(prices, (pd.Series, pd.DataFrame)):
        prices = prices.squeeze().values
    try:
        H, _, _ = compute_Hc(prices, kind="price", simplified=True)
        return float(H)
    except Exception:
        return 0.5


def interpret_hurst(h: float) -> str:
    if h < 0.45:
        return "MEAN-REV"
    if h > 0.55:
        return "TREND"
    return "RANDOM"


def ema_status(data: pd.DataFrame, span: int = 50) -> Tuple[str, float]:
    close = data["Close"].squeeze()
    price = float(close.iloc[-1])
    ema = float(close.ewm(span=span, adjust=False).mean().iloc[-1])
    return ("ABOVE" if price > ema else "BELOW"), ema


def rsi(series: pd.Series, period: int = 14) -> float:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    val = 100 - (100 / (1 + rs))
    return float(val.iloc[-1]) if not val.empty and pd.notna(val.iloc[-1]) else 50.0


def macd_hist(series: pd.Series) -> float:
    ema12 = series.ewm(span=12, adjust=False).mean()
    ema26 = series.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    hist = macd - signal
    return float(hist.iloc[-1]) if not hist.empty else 0.0


def volatility_regime(data: pd.DataFrame) -> Tuple[str, float, float]:
    ret = data["Close"].squeeze().pct_change().dropna()
    vol = ret.rolling(15).std().dropna()
    if len(vol) < 20:
        return "INSUFF", 0.0, 0.0
    cur = float(vol.iloc[-1])
    thr = float(vol.median())
    return ("HI_VOL" if cur > thr * 1.15 else "LO_VOL"), cur, thr


def momentum_score(data: pd.DataFrame) -> float:
    """Simple rate-of-change momentum 0-100 scale."""
    close = data["Close"].squeeze()
    if len(close) < 22:
        return 50.0
    roc = (close.iloc[-1] / close.iloc[-21] - 1) * 100
    # Map roughly -15%..+15% → 0..100
    return float(np.clip(50 + roc * 3.0, 0, 100))


def hmm_regime(data: pd.DataFrame) -> Tuple[str, Optional[float], Optional[pd.Series]]:
    try:
        close = data["Close"].squeeze()
        volume = data["Volume"].squeeze()
        df = pd.DataFrame(index=data.index)
        df["Close"] = close
        df["Return"] = df["Close"].pct_change()
        df["Volatility"] = df["Return"].rolling(10).std()
        df["Volume"] = volume
        df["Volume_Change"] = df["Volume"].pct_change()
        df_clean = df.dropna().replace([np.inf, -np.inf], np.nan).dropna()
        if len(df_clean) < 30:
            return "INSUFF", None, None

        X = StandardScaler().fit_transform(
            df_clean[["Return", "Volatility", "Volume_Change"]]
        )
        best_score, best_model, best_states = -np.inf, None, None
        for seed in range(3):
            m = GaussianHMM(
                n_components=2, covariance_type="tied", n_iter=150, random_state=seed
            )
            try:
                m.fit(X)
                s = m.score(X)
                if s > best_score:
                    best_score, best_model, best_states = s, m, m.predict(X)
            except Exception:
                continue
        if best_model is None or best_states is None:
            return "INSUFF", None, None

        state_rets = []
        for st in range(2):
            mask = best_states == st
            state_rets.append(df_clean["Return"].values[mask].mean() if mask.any() else 0)
        bull_state = int(np.argmax(state_rets))
        current = "BULL" if best_states[-1] == bull_state else "BEAR"
        series = pd.Series(best_states, index=df_clean.index)
        return current, float(state_rets[bull_state]), series
    except Exception:
        return "INSUFF", None, None


def compute_score(r: Dict[str, Any]) -> int:
    """Improved multi-factor score 0-100."""
    score = 50.0

    # Regime
    if r.get("bull_bear_regime") == "BULL":
        score += 12
    elif r.get("bull_bear_regime") == "BEAR":
        score -= 12

    # Trend (EMA)
    if r.get("50_ema_status") == "ABOVE":
        score += 10
    else:
        score -= 8

    # Hurst
    h = r.get("hurst_exponent", 0.5)
    if h > 0.58:
        score += 10
    elif h > 0.52:
        score += 5
    elif h < 0.42:
        score -= 6

    # Volatility preference (favor calmer for trend following)
    if r.get("volatility_regime") == "LO_VOL":
        score += 6
    elif r.get("volatility_regime") == "HI_VOL":
        score -= 4

    # RSI
    rsi_v = r.get("rsi", 50)
    if 40 <= rsi_v <= 65:
        score += 5
    elif rsi_v > 75:
        score -= 8
    elif rsi_v < 30:
        score += 3  # potential bounce

    # MACD histogram
    macd_h = r.get("macd_hist", 0)
    if macd_h > 0:
        score += 5
    else:
        score -= 4

    # Momentum
    mom = r.get("momentum", 50)
    score += (mom - 50) * 0.15

    return int(max(0, min(100, round(score))))


def check_algo_signal(r: Dict[str, Any]) -> str:
    """Stronger multi-factor signal."""
    score = r.get("score", 50)
    bull_votes = 0
    bear_votes = 0

    if r.get("50_ema_status") == "ABOVE":
        bull_votes += 1
    else:
        bear_votes += 1

    if r.get("bull_bear_regime") == "BULL":
        bull_votes += 1
    elif r.get("bull_bear_regime") == "BEAR":
        bear_votes += 1

    if r.get("hurst_exponent", 0.5) > 0.52:
        bull_votes += 1
    elif r.get("hurst_exponent", 0.5) < 0.48:
        bear_votes += 1

    if r.get("macd_hist", 0) > 0:
        bull_votes += 1
    else:
        bear_votes += 1

    if r.get("rsi", 50) < 35:
        bull_votes += 1  # oversold bounce bias
    elif r.get("rsi", 50) > 72:
        bear_votes += 1

    if score >= 68 and bull_votes >= 3:
        return "BUY"
    if score <= 35 and bear_votes >= 3:
        return "SELL"
    if bull_votes >= 4:
        return "BUY"
    if bear_votes >= 4:
        return "SELL"
    return "NEUT"


def analyze_ticker(ticker: str, period: str = "1y") -> Dict[str, Any]:
    try:
        data = get_stock_bars(ticker, period)
        if len(data) < 50:
            return {"ticker": ticker, "error": "Insufficient data"}

        close = data["Close"].squeeze()
        ema_pos, ema_val = ema_status(data)
        h = hurst_exponent(close)
        vol_reg, cur_vol, vol_thr = volatility_regime(data)
        bb_reg, avg_ret, regime_series = hmm_regime(data)
        rsi_v = rsi(close)
        macd_h = macd_hist(close)
        mom = momentum_score(data)
        price = float(close.iloc[-1])

        result = {
            "ticker": ticker.upper(),
            "current_price": price,
            "50_ema": round(ema_val, 2),
            "50_ema_status": ema_pos,
            "hurst_exponent": round(h, 3),
            "hurst_interpretation": interpret_hurst(h),
            "volatility_regime": vol_reg,
            "current_volatility": round(cur_vol, 4),
            "vol_threshold": round(vol_thr, 4),
            "bull_bear_regime": bb_reg,
            "avg_regime_return": None if avg_ret is None else round(float(avg_ret), 4),
            "regime_series": regime_series,
            "rsi": round(rsi_v, 1),
            "macd_hist": round(macd_h, 4),
            "momentum": round(mom, 1),
            "data": data,
        }
        result["score"] = compute_score(result)
        result["algo_signal"] = check_algo_signal(result)
        # Write-through cache for backtest results
        try:
            from quant.cache import save_backtest
            save_backtest(ticker, period, {
                "score": result["score"],
                "regime": result["bull_bear_regime"],
                "signal": result["algo_signal"],
                "metrics": {k: v for k, v in result.items()
                            if k not in ("data", "regime_series") and not hasattr(v, "shape")},
            })
        except Exception:
            pass
        return result
    except Exception as e:
        return {"ticker": ticker, "error": str(e)}


def perform_sltp_analysis(
    tickers: List[str],
    holding_days: int = 10,
    position_type: str = "long",
    reward_ratio: float = 2.0,
) -> List[Dict[str, Any]]:
    out = []
    for t in tickers:
        try:
            data = get_stock_bars(t, "1y")
            logret = np.log(data["Close"] / data["Close"].shift(1)).dropna()
            daily_vol = float(logret.std())
            z = norm.ppf(0.95)
            var_pct = z * daily_vol * np.sqrt(holding_days)
            entry = float(data["Close"].iloc[-1])
            if position_type.lower() == "long":
                stop = entry * (1 - var_pct)
                risk = entry - stop
                target = entry + reward_ratio * risk
            else:
                stop = entry * (1 + var_pct)
                risk = stop - entry
                target = entry - reward_ratio * risk
            out.append({
                "Stock": t.upper(),
                "Position": position_type,
                "Holding Days": holding_days,
                "VaR %": round(var_pct * 100, 2),
                "Entry Price": round(entry, 2),
                "Stop Loss Price": round(stop, 2),
                "Target Price": round(target, 2),
                "Reward Ratio": reward_ratio,
            })
        except Exception as e:
            out.append({"Stock": t, "Error": str(e)})
    return out
