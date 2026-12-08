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

# Non-ticker uppercase words that appear in financial news headlines
_STOP = {
    # Articles / conjunctions / prepositions
    "A", "AN", "THE", "AND", "OR", "BUT", "NOR", "SO", "YET", "FOR", "AT",
    "BY", "IN", "OF", "ON", "TO", "UP", "AS", "BE", "IS", "IT", "IF", "NO",
    "DO", "GO", "MY", "WE", "HE", "SH", "ME", "US", "HIM", "HER", "ITS",
    "OUR", "OUT", "OFF", "INTO", "ONTO", "OVER", "THAN", "THAT", "THEM",
    "THEY", "THIS", "UPON", "WITH", "FROM", "BOTH", "BEEN", "HAVE", "WILL",
    "WERE", "DOES", "ALSO", "EVEN", "JUST", "ONLY", "SUCH", "SOME", "MUCH",
    "MANY", "MORE", "MOST", "LESS", "VERY", "EACH", "WHAT", "WHEN", "THEN",
    "THAN", "WHOM", "ONCE", "ELSE", "EVER", "NEXT", "LAST", "COME", "CAME",
    "SAYS", "SAID", "SHOW", "TAKE", "GAVE", "GIVE", "CALL", "FALL", "RISE",
    "ROSE", "FELL", "MAKE", "MADE", "KEEP", "GETS", "GETS", "PUTS", "PULL",
    "PUSH", "MOVE", "STAY", "PLAY", "PLAN", "FIND", "SEEK", "LOOK", "WORK",
    "HELP", "NEED", "WANT", "HEAR", "SEEN", "KNEW", "KNOW", "HELD", "HOLD",
    "LEAD", "DEAL", "PART", "TURN", "EARN", "LOST", "LOSS", "GAIN", "GROW",
    "GREW", "JOIN", "BEAT", "MISS", "POST", "FILE", "SIGN", "OPEN", "SHUT",
    # Common financial/news words (not tickers)
    "AI", "US", "USA", "UK", "EU", "UN", "ECB", "FED", "IMF", "WTO",
    "CEO", "CFO", "CTO", "COO", "EVP", "SVP", "VP",
    "IPO", "ETF", "SPY", "USD", "EUR", "GBP", "YEN", "GDP", "CPI", "PPI",
    "API", "EPS", "PE", "PEG", "EV", "EBITDA", "FCF", "ROI", "ROE",
    "ALL", "NEW", "TOP", "BIG", "LOW", "HIGH", "BUY", "SELL", "OUT", "NOW",
    "OLD", "WAY", "DAY", "END", "SET", "CUT", "HIT", "RUN", "WIN", "PAY",
    "PAID", "MADE", "BACK", "DOWN", "YEAR", "WEEK", "MONTH", "DAYS", "HOUR",
    "TIME", "RATE", "RATE", "DEBT", "CASH", "COST", "FEES", "FUND", "BOND",
    "BANK", "LOAN", "RISK", "DEAL", "FIRM", "UNIT", "DATA", "NEWS", "INFO",
    "HOME", "LIFE", "FOOD", "DRUG", "CARE", "TECH", "CHIP", "COAL", "GOLD",
    "OIL", "GAS", "COAL", "IRON", "STEEL", "WOOD", "LAND", "FARM",
    "COURT", "STATE", "TRADE", "SHARE", "STOCK", "BOARD", "GROUP", "WORLD",
    "PRICE", "VALUE", "MONEY", "POWER", "PLANT", "PLANT", "PLANT", "TRUST",
    "TOTAL", "COULD", "WOULD", "ABOUT", "AFTER", "THEIR", "THERE", "WHERE",
    "THESE", "THOSE", "WHICH", "WHILE", "MIGHT", "OUGHT", "SHALL", "AMONG",
    "UNDER", "ABOVE", "BELOW", "LEGAL", "COURT", "CLAIM", "ORDER", "RULES",
    "BASIS", "SOLID", "MAJOR", "MINOR", "CHIEF", "BOARD", "STAFF", "STAFF",
    "GLOBAL", "MARKET", "SHARES", "GROWTH", "REPORT", "RECORD", "SECTOR",
    "LAUNCH", "PROFIT", "INCOME", "BUDGET", "POLICY", "AGENCY", "ENERGY",
    "OUTPUT", "EXPORT", "IMPORT", "SUPPLY", "DEMAND", "CREDIT", "ASSETS",
    "INVEST", "RETURN", "FISCAL", "ANNUAL", "FOURTH", "THIRD", "SECOND",
    "FIRST", "MULTI", "INTER", "ULTRA", "MEGA", "MICRO", "MACRO",
    "SURVEY", "RATING", "REVIEW", "TARGET", "SOURCE", "LATEST",
    "UPDATE", "CHANGE", "IMPACT", "ACCESS", "SAFETY", "HEALTH", "TAXES",
    "SALES", "COSTS", "FUNDS", "BONDS", "LOANS", "BILLS", "NOTES",
    "RATES", "GAINS", "DEALS", "UNITS", "PLANS", "WORKS", "TEAMS",
    "SAYS", "SHOWS", "LEADS", "BEATS", "POSTS", "FILES", "SIGNS",
    "MOVES", "FALLS", "RISES", "DROPS", "LIFTS", "CUTS", "HIKES",
    "WARNS", "VOWS", "AIMS", "EYES", "SEES", "HITS", "WINS", "PAYS",
    "NEAR", "AMID", "AHEAD", "AFTER", "UNTIL",
}

_TICKER_RE = re.compile(r"\b[A-Z]{2,5}\b")


def _extract_tickers(text: str) -> List[str]:
    found = _TICKER_RE.findall(text.upper())
    return [t for t in found if t not in _STOP]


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
                for t in _extract_tickers(text):
                    if len(t) <= 5:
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
            for t in _extract_tickers(text):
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
                # Only keep tickers mentioned in the title itself (more reliable)
                tickers = list(dict.fromkeys(_extract_tickers(title)))[:4]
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
