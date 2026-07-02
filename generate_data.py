"""
Synthetic Dataset Generator
============================
Smart Financial Market Analytics & Stock Prediction System
Generates three synthetic CSV datasets:
  1. data/stock_market.csv         — 5000 rows of OHLCV stock data
  2. data/financial_news.csv       — 2000 rows of news headlines with sentiment
  3. data/historical_trading.csv   — 3000 rows of aggregated trading activity
"""

import csv
import os
import random
import math
from datetime import date, timedelta

# ── Reproducibility ──────────────────────────────────────────────────────────
random.seed(42)

# ── Constants ────────────────────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA_DIR, exist_ok=True)

TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "META", "NVDA", "NFLX",
    "AMD",  "INTC", "JPM",  "GS",   "BAC",  "MS",   "WFC",  "C",
    "XOM",  "CVX",  "BP",   "SHEL", "JNJ",  "PFE",  "MRK",  "ABBV",
    "KO",   "PEP",  "MCD",  "NKE",  "DIS",  "V",
]

SECTORS = {
    "AAPL": "Technology", "MSFT": "Technology", "GOOGL": "Technology",
    "AMZN": "E-Commerce", "TSLA": "Automotive", "META":  "Technology",
    "NVDA": "Technology", "NFLX": "Entertainment", "AMD":  "Technology",
    "INTC": "Technology", "JPM":  "Finance",    "GS":   "Finance",
    "BAC":  "Finance",    "MS":   "Finance",    "WFC":  "Finance",
    "C":    "Finance",    "XOM":  "Energy",     "CVX":  "Energy",
    "BP":   "Energy",     "SHEL": "Energy",     "JNJ":  "Healthcare",
    "PFE":  "Healthcare", "MRK":  "Healthcare", "ABBV": "Healthcare",
    "KO":   "Consumer",   "PEP":  "Consumer",   "MCD":  "Consumer",
    "NKE":  "Consumer",   "DIS":  "Entertainment", "V":  "Finance",
}

BASE_PRICES = {
    "AAPL": 175, "MSFT": 380, "GOOGL": 145, "AMZN": 185, "TSLA": 250,
    "META": 480, "NVDA": 800, "NFLX": 450, "AMD": 150, "INTC": 35,
    "JPM":  195, "GS":   390, "BAC":   35,  "MS":  95,  "WFC":  55,
    "C":     50, "XOM":  115, "CVX":  155,  "BP":   35, "SHEL": 70,
    "JNJ":  155, "PFE":   28, "MRK":  120,  "ABBV": 175,"KO":   60,
    "PEP":  175, "MCD":  285, "NKE":   90,  "DIS":  90, "V":   270,
}

SOURCES = ["Reuters", "Bloomberg", "CNBC", "MarketWatch", "Yahoo Finance",
           "WSJ", "Financial Times", "The Economist", "Forbes", "Barrons"]

HEADLINE_TEMPLATES = {
    "positive": [
        "{ticker} reports record-breaking quarterly earnings, stock soars",
        "{ticker} beats analyst estimates; shares rally on strong guidance",
        "Investors cheer as {ticker} announces new AI product line",
        "{ticker} dividend hike signals strong cash flow confidence",
        "{ticker} secures $5B government contract, shares jump",
        "Wall Street upgrades {ticker} after impressive revenue growth",
    ],
    "negative": [
        "{ticker} misses revenue targets; stock tumbles in after-hours trading",
        "Regulatory probe hits {ticker}, sparking sell-off",
        "{ticker} cuts full-year outlook amid slowing demand",
        "Supply chain crisis deepens losses at {ticker}",
        "{ticker} faces $2B lawsuit over patent infringement",
        "Analysts downgrade {ticker} citing valuation concerns",
    ],
    "neutral": [
        "{ticker} announces executive leadership transition",
        "{ticker} to present at upcoming investor conference",
        "Analysts maintain hold rating on {ticker} amid market uncertainty",
        "{ticker} completes previously announced share buyback program",
        "{ticker} releases sustainability report for fiscal year",
        "Trading volume remains steady for {ticker} ahead of earnings",
    ],
}

START_DATE = date(2022, 1, 3)
TOTAL_TRADING_DAYS = 504   # ~2 years


# ──────────────────────────────────────────────────────────────────────────────
# Helper functions
# ──────────────────────────────────────────────────────────────────────────────

def generate_trading_dates(n: int) -> list:
    """Return a list of n business (Mon-Fri) dates starting from START_DATE."""
    dates, current = [], START_DATE
    while len(dates) < n:
        if current.weekday() < 5:          # Mon=0 … Fri=4
            dates.append(current)
        current += timedelta(days=1)
    return dates


def ohlcv_from_close(prev_close: float, volatility: float = 0.02) -> dict:
    """Simulate one trading day's OHLCV from the previous close price."""
    pct_change = random.gauss(0, volatility)
    close = max(1.0, round(prev_close * (1 + pct_change), 2))
    high  = round(max(prev_close, close) * (1 + abs(random.gauss(0, 0.005))), 2)
    low   = round(min(prev_close, close) * (1 - abs(random.gauss(0, 0.005))), 2)
    open_ = round(prev_close * (1 + random.gauss(0, 0.003)), 2)
    volume = int(random.lognormvariate(math.log(5_000_000), 0.8))
    market_cap = round(close * random.randint(800_000_000, 3_000_000_000) / 1e9, 2)
    daily_return = round((close - prev_close) / prev_close * 100, 4)
    return {
        "open": open_, "high": high, "low": low, "close": close,
        "volume": volume, "market_cap_B": market_cap,
        "daily_return_pct": daily_return,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Dataset 1 – Stock Market  (5 000 rows)
# ──────────────────────────────────────────────────────────────────────────────

def generate_stock_market(n_rows: int = 5000) -> str:
    path = os.path.join(DATA_DIR, "stock_market.csv")
    trading_dates = generate_trading_dates(TOTAL_TRADING_DAYS)

    fieldnames = [
        "date", "ticker", "sector", "open", "high", "low", "close",
        "volume", "market_cap_B", "daily_return_pct",
    ]

    prices = {t: BASE_PRICES[t] for t in TICKERS}   # running price state
    rows = []

    # Generate rows date × ticker, then sample to n_rows
    for d in trading_dates:
        for ticker in TICKERS:
            ohlcv = ohlcv_from_close(prices[ticker])
            prices[ticker] = ohlcv["close"]
            rows.append({
                "date":             d.isoformat(),
                "ticker":           ticker,
                "sector":           SECTORS[ticker],
                **ohlcv,
            })

    random.shuffle(rows)
    rows = rows[:n_rows]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[OK] stock_market.csv  -- {len(rows):,} rows  -> {path}")
    return path


# ──────────────────────────────────────────────────────────────────────────────
# Dataset 2 – Financial News  (2 000 rows)
# ──────────────────────────────────────────────────────────────────────────────

def generate_financial_news(n_rows: int = 2000) -> str:
    path = os.path.join(DATA_DIR, "financial_news.csv")
    trading_dates = generate_trading_dates(TOTAL_TRADING_DAYS)

    fieldnames = [
        "date", "ticker", "sector", "source", "sentiment_label",
        "sentiment_score", "headline",
    ]

    sentiments   = ["positive", "negative", "neutral"]
    sent_weights = [0.45, 0.30, 0.25]
    rows = []

    for _ in range(n_rows):
        ticker    = random.choice(TICKERS)
        d         = random.choice(trading_dates)
        sentiment = random.choices(sentiments, weights=sent_weights, k=1)[0]
        headline  = random.choice(HEADLINE_TEMPLATES[sentiment]).format(ticker=ticker)

        if sentiment == "positive":
            score = round(random.uniform(0.55, 1.00), 4)
        elif sentiment == "negative":
            score = round(random.uniform(0.00, 0.44), 4)
        else:
            score = round(random.uniform(0.40, 0.60), 4)

        rows.append({
            "date":            d.isoformat(),
            "ticker":          ticker,
            "sector":          SECTORS[ticker],
            "source":          random.choice(SOURCES),
            "sentiment_label": sentiment,
            "sentiment_score": score,
            "headline":        headline,
        })

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[OK] financial_news.csv -- {len(rows):,} rows  -> {path}")
    return path


# ──────────────────────────────────────────────────────────────────────────────
# Dataset 3 – Historical Trading  (3 000 rows)
# ──────────────────────────────────────────────────────────────────────────────

def generate_historical_trading(n_rows: int = 3000) -> str:
    path = os.path.join(DATA_DIR, "historical_trading.csv")
    trading_dates = generate_trading_dates(TOTAL_TRADING_DAYS)

    fieldnames = [
        "date", "ticker", "sector", "trade_count", "total_volume",
        "avg_price", "vwap", "buy_volume", "sell_volume",
        "net_flow_M", "is_anomaly",
    ]

    rows = []
    for _ in range(n_rows):
        ticker  = random.choice(TICKERS)
        d       = random.choice(trading_dates)
        price   = round(BASE_PRICES[ticker] * random.uniform(0.85, 1.15), 2)
        tot_vol = int(random.lognormvariate(math.log(4_000_000), 0.7))
        buy_vol = int(tot_vol * random.uniform(0.40, 0.60))
        sell_vol = tot_vol - buy_vol
        vwap    = round(price * random.uniform(0.995, 1.005), 2)
        net_flow = round((buy_vol - sell_vol) * price / 1e6, 2)

        # Inject ~5 % anomalies (unusual spikes)
        is_anomaly = 1 if random.random() < 0.05 else 0
        if is_anomaly:
            tot_vol  = tot_vol * random.randint(3, 8)
            buy_vol  = int(tot_vol * random.uniform(0.1, 0.9))
            sell_vol = tot_vol - buy_vol
            net_flow = round((buy_vol - sell_vol) * price / 1e6, 2)

        rows.append({
            "date":        d.isoformat(),
            "ticker":      ticker,
            "sector":      SECTORS[ticker],
            "trade_count": int(random.lognormvariate(math.log(50_000), 0.5)),
            "total_volume": tot_vol,
            "avg_price":   price,
            "vwap":        vwap,
            "buy_volume":  buy_vol,
            "sell_volume": sell_vol,
            "net_flow_M":  net_flow,
            "is_anomaly":  is_anomaly,
        })

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[OK] historical_trading.csv -- {len(rows):,} rows  -> {path}")
    return path


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  Synthetic Financial Dataset Generator")
    print("=" * 60)
    generate_stock_market()
    generate_financial_news()
    generate_historical_trading()
    print("=" * 60)
    print("  All 3 datasets generated successfully in ./data/")
    print("=" * 60)
