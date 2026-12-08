"""
Social trending: StockTwits free API + extended Reddit sources.
No API keys required.
"""
from __future__ import annotations

import requests
from typing import Any, Dict, List


def fetch_stocktwits_trending(limit: int = 30) -> List[Dict[str, Any]]:
    """StockTwits trending symbols — no key, fully free endpoint."""
    out: List[Dict[str, Any]] = []
    try:
        r = requests.get(
            "https://api.stocktwits.com/api/2/trending/symbols.json",
            timeout=10,
            headers={"User-Agent": "MillionDollarAlgo/0.3"},
        )
        r.raise_for_status()
        symbols = r.json().get("symbols", [])
        for s in symbols[:limit]:
            ticker = str(s.get("symbol", "")).upper().strip()
            if not ticker or len(ticker) > 5:
                continue
            out.append({
                "ticker": ticker,
                "mentions": int(s.get("watchlist_count", 0)),
                "sentiment": 0.0,
                "sentiment_label": "neutral",
                "source": "stocktwits",
                "buzz": 8,  # moderate weight so it doesn't swamp WSB
                "name": s.get("title", ""),
            })
    except Exception:
        pass
    return out
