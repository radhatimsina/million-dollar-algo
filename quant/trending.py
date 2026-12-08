"""
Trending stock discovery from free / low-friction sources.
- Reddit WallStreetBets (Tradestie free JSON)
- StockTwits trending symbols (free, no key)
- CNBC / general market news headlines (RSS)
- Optional Finnhub news (if API key provided)
"""
from __future__ import annotations

import os
import re
from datetime import datetime
from typing import Any, Dict, List, Optional
from collections import Counter

import requests
import feedparser

from quant.social import fetch_stocktwits_trending

# Strict patterns: $AAPL or (AAPL) — how news/social actually formats tickers
_TICKER_STRICT_RE = re.compile(r'\$([A-Z]{1,5})\b|\(([A-Z]{1,5})\)')

# Looser fallback: bare uppercase 2-5 char word (used only for trending scoring, not display)
_TICKER_LOOSE_RE = re.compile(r'\b([A-Z]{2,5})\b')

_STOP = {
    "A", "AN", "THE", "AND", "OR", "BUT", "NOR", "SO", "YET", "FOR",
    "AT", "BY", "IN", "OF", "ON", "TO", "UP", "AS", "BE", "IS", "IT",
    "IF", "NO", "DO", "GO", "WE", "HE", "ME", "US", "OUT", "OFF",
    "AI", "US", "USA", "UK", "EU", "UN", "ECB", "FED", "IMF", "WTO",
    "CEO", "CFO", "CTO", "COO", "EVP", "SVP", "VP", "DR", "MR", "MS",
    "IPO", "ETF", "USD", "EUR", "GBP", "YEN", "GDP", "CPI", "PPI",
    "API", "EPS", "PE", "EV", "ROI", "ROE", "FCF",
    "ALL", "NEW", "TOP", "BIG", "LOW", "HIGH", "BUY", "SELL", "NOW",
    "OLD", "WAY", "DAY", "END", "SET", "CUT", "HIT", "RUN", "WIN",
    "PAY", "PAID", "BACK", "DOWN", "YEAR", "WEEK", "DAYS", "HOUR",
    "TIME", "RATE", "DEBT", "CASH", "COST", "FUND", "BOND", "BANK",
    "LOAN", "RISK", "FIRM", "UNIT", "DATA", "NEWS", "INFO", "HOME",
    "FOOD", "DRUG", "CARE", "TECH", "CHIP", "GOLD", "OIL", "GAS",
    "NEXT", "LAST", "SAYS", "SAID", "FALL", "RISE", "ROSE", "FELL",
    "MAKE", "MADE", "KEEP", "EARN", "LOSS", "GAIN", "GROW", "BEAT",
    "MISS", "POST", "FILE", "SIGN", "OPEN", "NEAR", "AMID",
    "STATE", "TRADE", "SHARE", "STOCK", "BOARD", "GROUP", "WORLD",
    "PRICE", "VALUE", "MONEY", "POWER", "TRUST", "COULD", "WOULD",
    "ABOUT", "AFTER", "THEIR", "THERE", "WHERE", "THESE", "THOSE",
    "WHICH", "WHILE", "MIGHT", "TOTAL", "UNDER", "ABOVE", "BELOW",
    "MAJOR", "CHIEF", "STAFF", "GLOBAL", "MARKET", "SHARES", "GROWTH",
    "REPORT", "RECORD", "PROFIT", "INCOME", "BUDGET", "POLICY", "ENERGY",
    "SUPPLY", "DEMAND", "CREDIT", "ASSETS", "INVEST", "RETURN", "ANNUAL",
    "SURVEY", "RATING", "REVIEW", "TARGET", "SOURCE", "LATEST", "UPDATE",
    "CHANGE", "IMPACT", "ACCESS", "SAFETY", "HEALTH", "TAXES", "SALES",
    "COSTS", "FUNDS", "BONDS", "LOANS", "RATES", "GAINS", "DEALS",
    "WARNS", "AIMS", "EYES", "SEES", "HITS", "WINS", "PAYS", "AHEAD",
}


def _extract_tickers(text: str, strict: bool = True) -> List[str]:
    """Extract tickers. strict=True: only $TICKER or (TICKER) patterns."""
    if strict:
        matches = _TICKER_STRICT_RE.findall(text)
        found = [m[0] or m[1] for m in matches]
    else:
        found = _TICKER_LOOSE_RE.findall(text.upper())
    return [t for t in found if t not in _STOP and len(t) >= 2]


def fetch_wsb_trending(limit: int = 20) -> List[Dict[str, Any]]:
    """
    Free WallStreetBets trending from Tradestie (no key required for basic).
    Returns list of {ticker, mentions, sentiment, source}.
    """
    out: List[Dict[str, Any]] = []
    try:
        r = requests.get(
            "https://api.tradestie.com/v1/apps/reddit",
            timeout=10,
            headers={"User-Agent": "MillionDollarAlgo/0.3"},
        )
        r.raise_for_status()
        data = r.json()
        if not isinstance(data, list):
            return out
        for row in data[:limit]:
            ticker = str(row.get("ticker") or row.get("symbol") or "").upper().strip()
            if not ticker or len(ticker) > 5:
                continue
            mentions = int(row.get("no_of_comments") or row.get("comments") or row.get("mentions") or 0)
            sent = row.get("sentiment") or row.get("sentiment_score") or 0
            try:
                sent_f = float(sent)
            except Exception:
                sent_f = 0.0
            label = "bullish" if sent_f > 0.05 else "bearish" if sent_f < -0.05 else "neutral"
            out.append({
                "ticker": ticker,
                "mentions": mentions,
                "sentiment": sent_f,
                "sentiment_label": label,
                "source": "reddit/wsb",
                "buzz": mentions,
            })
    except Exception:
        pass
    return out


def fetch_news_tickers(limit_headlines: int = 40) -> List[Dict[str, Any]]:
    """
    Pull recent market headlines from free RSS feeds and extract ticker mentions.
    """
    feeds = [
        "https://www.cnbc.com/id/100003114/device/rss/rss.html",       # CNBC Top News
        "https://www.cnbc.com/id/15839135/device/rss/rss.html",       # CNBC Finance
        "https://feeds.finance.yahoo.com/rss/2.0/headline?s=^GSPC&region=US&lang=en-US",
    ]
    counter: Counter = Counter()
    samples: Dict[str, str] = {}

    for url in feeds:
        try:
            parsed = feedparser.parse(url)
            for entry in parsed.entries[:limit_headlines]:
                title = entry.get("title") or ""
                summary = entry.get("summary") or entry.get("description") or ""
                text = f"{title} {summary}"
                # strict first, fall back to loose for trending scoring
                tickers_found = _extract_tickers(text, strict=True) or _extract_tickers(text, strict=False)
                for t in tickers_found:
                    counter[t] += 1
                    if t not in samples:
                        samples[t] = title[:120]
        except Exception:
            continue

    out = []
    for ticker, count in counter.most_common(25):
        if count < 2:  # skip words that only appear once — likely not a real ticker
            continue
        out.append({
            "ticker": ticker,
            "mentions": count,
            "sentiment": 0.0,
            "sentiment_label": "neutral",
            "source": "news",
            "buzz": count,
            "headline": samples.get(ticker, ""),
        })
    return out


def fetch_finnhub_news_tickers(api_key: Optional[str] = None, limit: int = 30) -> List[Dict[str, Any]]:
    """Optional Finnhub general news → ticker extraction."""
    key = api_key or os.environ.get("FINNHUB_API_KEY", "")
    if not key:
        return []
    out: List[Dict[str, Any]] = []
    try:
        r = requests.get(
            "https://finnhub.io/api/v1/news",
            params={"category": "general", "token": key},
            timeout=10,
        )
        r.raise_for_status()
        articles = r.json()
        counter: Counter = Counter()
        for a in articles[:80]:
            text = f"{a.get('headline', '')} {a.get('summary', '')}"
            related = a.get("related") or ""
            for t in related.split(","):
                t = t.strip().upper()
                if t and len(t) <= 5 and t not in _STOP:
                    counter[t] += 2
            for t in _extract_tickers(text, strict=True):
                counter[t] += 1
        for ticker, count in counter.most_common(limit):
            out.append({
                "ticker": ticker,
                "mentions": count,
                "sentiment": 0.0,
                "sentiment_label": "neutral",
                "source": "finnhub",
                "buzz": count,
            })
    except Exception:
        pass
    return out


def fetch_news_headlines(limit: int = 25) -> List[Dict[str, Any]]:
    """
    Return raw CNBC headlines with extracted tickers for the news feed panel.
    Each item: {title, link, tickers, source}.
    """
    feeds = [
        ("CNBC", "https://www.cnbc.com/id/100003114/device/rss/rss.html"),
        ("CNBC Finance", "https://www.cnbc.com/id/15839135/device/rss/rss.html"),
    ]
    articles: List[Dict[str, Any]] = []
    seen: set = set()
    for source, url in feeds:
        try:
            parsed = feedparser.parse(url)
            for entry in parsed.entries[:30]:
                title = (entry.get("title") or "").strip()
                if not title or title in seen:
                    continue
                seen.add(title)
                link = entry.get("link", "")
                summary = entry.get("summary") or entry.get("description") or ""
                # Strict mode: only $TICKER or (TICKER) format in title
                tickers = list(dict.fromkeys(_extract_tickers(title, strict=True)))[:4]
                articles.append({
                    "title": title,
                    "link": link,
                    "tickers": tickers,
                    "source": source,
                })
        except Exception:
            continue
        if len(articles) >= limit:
            break
    return articles[:limit]


def get_trending(
    include_wsb: bool = True,
    include_news: bool = True,
    include_stocktwits: bool = True,
    include_finnhub: bool = False,
    finnhub_key: Optional[str] = None,
    top_n: int = 20,
) -> List[Dict[str, Any]]:
    """
    Merge trending sources into a single ranked list.
    Ranking = combined buzz / mentions across sources.
    """
    merged: Dict[str, Dict[str, Any]] = {}

    sources = []
    if include_wsb:
        sources.append(fetch_wsb_trending(25))
    if include_stocktwits:
        sources.append(fetch_stocktwits_trending(25))
    if include_news:
        sources.append(fetch_news_tickers())
    if include_finnhub:
        sources.append(fetch_finnhub_news_tickers(finnhub_key))

    for batch in sources:
        for item in batch:
            t = item["ticker"]
            if t not in merged:
                merged[t] = {
                    "ticker": t,
                    "mentions": 0,
                    "buzz": 0,
                    "sources": set(),
                    "sentiment_sum": 0.0,
                    "sentiment_n": 0,
                    "headline": item.get("headline", ""),
                }
            m = merged[t]
            m["mentions"] += int(item.get("mentions") or 0)
            m["buzz"] += int(item.get("buzz") or item.get("mentions") or 0)
            m["sources"].add(item.get("source", "?"))
            if item.get("sentiment") is not None:
                m["sentiment_sum"] += float(item["sentiment"])
                m["sentiment_n"] += 1
            if not m["headline"] and item.get("headline"):
                m["headline"] = item["headline"]

    ranked = []
    for t, m in merged.items():
        sent = m["sentiment_sum"] / m["sentiment_n"] if m["sentiment_n"] else 0.0
        label = "bullish" if sent > 0.05 else "bearish" if sent < -0.05 else "neutral"
        ranked.append({
            "ticker": t,
            "mentions": m["mentions"],
            "buzz": m["buzz"],
            "sources": sorted(m["sources"]),
            "sentiment": round(sent, 3),
            "sentiment_label": label,
            "headline": m.get("headline", ""),
        })

    ranked.sort(key=lambda x: x["buzz"], reverse=True)
    return ranked[:top_n]
