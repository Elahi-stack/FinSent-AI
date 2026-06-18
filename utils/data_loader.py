"""
FinSent AI - Data Loading & Stock Price Utilities
=================================================
Handles:
  - Loading the sample CSV dataset
  - Fetching live stock price data via yfinance
  - Computing technical features (volatility, returns, volume)
  - Merging news + price data into a combined feature matrix

Beginner Tip:
  We combine *text-based sentiment scores* from news headlines
  with *numeric stock features* (price, volume, volatility) to
  give the ML model a richer set of signals.
"""

import warnings
warnings.filterwarnings("ignore")

import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import List, Optional, Tuple

# ── Path constants ─────────────────────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_HERE)
SAMPLE_CSV   = os.path.join(PROJECT_ROOT, "data", "sample_financial_news.csv")

# Company ticker mapping
COMPANY_TICKERS = {
    "Apple":     "AAPL",
    "Microsoft": "MSFT",
    "Tesla":     "TSLA",
    "Google":    "GOOGL",
    "Amazon":    "AMZN",
    "Meta":      "META",
    "NVIDIA":    "NVDA",
    "Netflix":   "NFLX",
}


# ── Load Sample Dataset ────────────────────────────────────────────────────────

def load_sample_data(companies: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Load the bundled sample CSV of financial headlines + stock data.

    Args:
        companies: list of company names to filter (None = all companies)
    Returns:
        pandas DataFrame
    """
    df = pd.read_csv(SAMPLE_CSV, parse_dates=["date"])
    df.columns = df.columns.str.strip()

    # Filter by company if requested
    if companies:
        df = df[df["company"].isin(companies)].copy()

    # Compute derived columns
    df["return_pct"] = ((df["close_price"] - df["open_price"]) / df["open_price"] * 100).round(3)
    df["price_range"] = df["day_high"] - df["day_low"]
    df["volatility"]  = (df["price_range"] / df["open_price"] * 100).round(3)
    df["label_binary"] = (df["stock_movement"] == "up").astype(int)

    return df.reset_index(drop=True)


# ── Live Stock Data via yfinance ───────────────────────────────────────────────

def fetch_stock_history(ticker: str,
                         start: str = None,
                         end: str = None,
                         period: str = "6mo") -> pd.DataFrame:
    """
    Download historical OHLCV price data from Yahoo Finance.

    Args:
        ticker: stock symbol e.g. 'AAPL'
        start:  start date string 'YYYY-MM-DD' (overrides period)
        end:    end date string   'YYYY-MM-DD'
        period: yfinance period string '1mo','3mo','6mo','1y','2y'
    Returns:
        DataFrame with columns: Open, High, Low, Close, Volume, Returns, Volatility
    """
    try:
        import yfinance as yf
        if start and end:
            data = yf.download(ticker, start=start, end=end,
                               progress=False, auto_adjust=True)
        else:
            data = yf.download(ticker, period=period,
                               progress=False, auto_adjust=True)

        if data.empty:
            raise ValueError(f"No data returned for {ticker}")

        # Flatten multi-index columns if present
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        data = data.rename(columns=str.title)
        data.index = pd.to_datetime(data.index)
        data.index.name = "date"

        # Feature engineering
        data["returns"]    = data["Close"].pct_change() * 100
        data["volatility"] = (data["High"] - data["Low"]) / data["Open"] * 100
        data["vol_ma5"]    = data["Volume"].rolling(5).mean()
        data["price_ma5"]  = data["Close"].rolling(5).mean()
        data["price_ma20"] = data["Close"].rolling(20).mean()
        data["momentum"]   = data["Close"] - data["Close"].shift(5)
        data = data.dropna()
        return data

    except Exception as e:
        print(f"[yfinance] Error fetching {ticker}: {e}")
        return _generate_synthetic_prices(ticker)


def _generate_synthetic_prices(ticker: str, days: int = 180) -> pd.DataFrame:
    """
    Generate realistic synthetic OHLCV data when yfinance is unavailable.
    Uses geometric Brownian motion for price simulation.

    Args:
        ticker: ticker symbol (used as random seed label)
        days: number of trading days to generate
    """
    np.random.seed(hash(ticker) % (2**31))
    start_price = {"AAPL": 185.0, "MSFT": 380.0, "TSLA": 250.0,
                   "GOOGL": 140.0, "AMZN": 175.0, "META": 480.0,
                   "NVDA": 700.0, "NFLX": 600.0}.get(ticker, 150.0)

    # GBM parameters
    mu    = 0.0005    # daily drift
    sigma = 0.015     # daily volatility
    dt    = 1

    prices = [start_price]
    for _ in range(days - 1):
        shock = np.random.normal(mu, sigma) * np.sqrt(dt)
        prices.append(prices[-1] * np.exp(shock))

    dates = pd.date_range(end=datetime.today(), periods=days, freq="B")
    closes = np.array(prices)

    df = pd.DataFrame({
        "Open":       closes * (1 - np.abs(np.random.normal(0, 0.005, days))),
        "High":       closes * (1 + np.abs(np.random.normal(0, 0.008, days))),
        "Low":        closes * (1 - np.abs(np.random.normal(0, 0.008, days))),
        "Close":      closes,
        "Volume":     np.random.randint(20_000_000, 100_000_000, days).astype(float),
    }, index=dates)
    df.index.name = "date"
    df["returns"]    = df["Close"].pct_change() * 100
    df["volatility"] = (df["High"] - df["Low"]) / df["Open"] * 100
    df["vol_ma5"]    = df["Volume"].rolling(5).mean()
    df["price_ma5"]  = df["Close"].rolling(5).mean()
    df["price_ma20"] = df["Close"].rolling(20).mean()
    df["momentum"]   = df["Close"] - df["Close"].shift(5)
    return df.dropna()


# ── Feature Matrix Builder ─────────────────────────────────────────────────────

def build_feature_matrix(news_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build the numerical feature matrix X and label vector y.

    Features used:
      - vader_compound         (VADER sentiment score)
      - textblob_polarity      (TextBlob polarity)
      - ensemble_score         (combined sentiment score)
      - ensemble_confidence    (model agreement %)
      - volatility             (daily price range %)
      - return_pct             (open → close %)
      - token_count            (headline word count, if available)

    Args:
        news_df: DataFrame with sentiment columns already added
    Returns:
        (X array of shape [n, features], y array of shape [n])
    """
    feature_cols = []

    # Sentiment features (must be present)
    for col in ["vader_compound", "textblob_polarity", "ensemble_score",
                "ensemble_confidence"]:
        if col in news_df.columns:
            feature_cols.append(col)

    # Price features (may be present)
    for col in ["volatility", "return_pct", "token_count", "price_range"]:
        if col in news_df.columns:
            feature_cols.append(col)

    X = news_df[feature_cols].fillna(0).values.astype(np.float32)
    y = news_df["label_binary"].values.astype(np.int32)
    return X, y, feature_cols


# ── Summary Statistics ─────────────────────────────────────────────────────────

def compute_company_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-company summary statistics for the dashboard.

    Returns DataFrame with columns:
      company, total_news, pct_positive, pct_negative, pct_neutral,
      avg_sentiment, avg_return_pct, up_moves, down_moves
    """
    rows = []
    for company, grp in df.groupby("company"):
        n = len(grp)
        sentiment_counts = grp["sentiment_label"].value_counts(normalize=True)
        rows.append({
            "company":       company,
            "ticker":        grp["ticker"].iloc[0] if "ticker" in grp.columns else "",
            "total_news":    n,
            "pct_positive":  round(sentiment_counts.get("positive", 0) * 100, 1),
            "pct_negative":  round(sentiment_counts.get("negative", 0) * 100, 1),
            "pct_neutral":   round(sentiment_counts.get("neutral",  0) * 100, 1),
            "avg_return_pct": round(grp["return_pct"].mean(), 3) if "return_pct" in grp.columns else 0,
            "up_moves":      int((grp["stock_movement"] == "up").sum()),
            "down_moves":    int((grp["stock_movement"] == "down").sum()),
        })
    return pd.DataFrame(rows)
