"""Core quant analysis: Hurst, HMM regime, volatility, composite signal, VaR."""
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


def ema_status(data: pd.DataFrame) -> Tuple[str, float]:
    close = data["Close"].squeeze()
    price = float(close.iloc[-1])
    ema50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1])
    return ("ABOVE" if price > ema50 else "BELOW"), ema50


def volatility_regime(data: pd.DataFrame) -> Tuple[str, float, float]:
    ret = data["Close"].squeeze().pct_change().dropna()
    vol = ret.rolling(15).std().dropna()
    if len(vol) < 20:
        return "INSUFF", 0.0, 0.0
    cur = float(vol.iloc[-1])
    thr = float(vol.median())
    return ("HI_VOL" if cur > thr * 1.15 else "LO_VOL"), cur, thr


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

        # Map state with higher average return to BULL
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


def check_algo_signal(r: Dict[str, Any]) -> str:
    bull = sum(
        [
            r.get("50_ema_status") == "ABOVE",
            r.get("bull_bear_regime") == "BULL",
            r.get("hurst_exponent", 0) > 0.50,
            r.get("volatility_regime") == "LO_VOL",
        ]
    )
    bear = sum(
        [
            r.get("50_ema_status") == "BELOW",
            r.get("bull_bear_regime") == "BEAR",
            r.get("hurst_exponent", 1) < 0.50,
            r.get("volatility_regime") == "HI_VOL",
        ]
    )
    if bull >= 3:
        return "BUY"
    if bear >= 3:
        return "SELL"
    return "NEUT"


def analyze_ticker(ticker: str, period: str = "1y") -> Dict[str, Any]:
    try:
        data = get_stock_bars(ticker, period)
        if len(data) < 50:
            return {"ticker": ticker, "error": "Insufficient data"}

        ema_pos, ema_val = ema_status(data)
        h = hurst_exponent(data["Close"])
        vol_reg, cur_vol, vol_thr = volatility_regime(data)
        bb_reg, avg_ret, regime_series = hmm_regime(data)
        price = float(np.squeeze(data["Close"].iloc[-1]))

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
            "data": data,
        }
        result["algo_signal"] = check_algo_signal(result)

        # Simple composite score 0-100 for ladder
        score = 50
        if result["algo_signal"] == "BUY":
            score += 25
        elif result["algo_signal"] == "SELL":
            score -= 25
        if result["bull_bear_regime"] == "BULL":
            score += 10
        elif result["bull_bear_regime"] == "BEAR":
            score -= 10
        if result["hurst_exponent"] > 0.55:
            score += 8
        elif result["hurst_exponent"] < 0.45:
            score -= 5
        if result["volatility_regime"] == "LO_VOL":
            score += 5
        result["score"] = int(max(0, min(100, score)))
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
            out.append(
                {
                    "Stock": t.upper(),
                    "Position": position_type,
                    "Holding Days": holding_days,
                    "VaR %": round(var_pct * 100, 2),
                    "Entry Price": round(entry, 2),
                    "Stop Loss Price": round(stop, 2),
                    "Target Price": round(target, 2),
                    "Reward Ratio": reward_ratio,
                }
            )
        except Exception as e:
            out.append({"Stock": t, "Error": str(e)})
    return out
