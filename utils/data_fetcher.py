# utils/data_fetcher.py
# Fetches stock data from yfinance and engineers features for ML models

import logging

import yfinance as yf
import pandas as pd
from ta import add_all_ta_features
from ta.utils import dropna
import warnings

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


POPULAR_STOCKS = {
    "Apple (AAPL)": "AAPL",
    "Microsoft (MSFT)": "MSFT",
    "Google (GOOGL)": "GOOGL",
    "Amazon (AMZN)": "AMZN",
    "Tesla (TSLA)": "TSLA",
    "NVIDIA (NVDA)": "NVDA",
    "Meta (META)": "META",
    "Netflix (NFLX)": "NFLX",
}


def fetch_stock_data(ticker: str, period: str = "1y") -> pd.DataFrame:
    """
    Fetch historical stock data using yfinance.
    period options: 1mo, 3mo, 6mo, 1y, 2y

    Raises:
        ValueError: if the ticker is invalid or yfinance returns no data.
    """
    if not ticker or not ticker.strip():
        raise ValueError("Please provide a stock ticker symbol.")

    stock = yf.Ticker(ticker)
    df = stock.history(period=period)

    if df is None or df.empty:
        raise ValueError(
            f"No data found for ticker '{ticker}'. Check the symbol and try again."
        )

    df = df.reset_index()
    df.columns = [c.lower() for c in df.columns]
    df = df[["date", "open", "high", "low", "close", "volume"]]
    df = df.dropna()

    if len(df) < 30:
        raise ValueError(
            f"Only {len(df)} trading days available for '{ticker}'. "
            "Choose a longer historical period."
        )
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add technical indicators as ML features.
    Uses the `ta` library for 80+ technical indicators.
    Then selects the most useful ones.
    """
    df = df.copy()
    df = dropna(df)

    # Add all technical indicators
    df = add_all_ta_features(
        df, open="open", high="high", low="low",
        close="close", volume="volume", fillna=True
    )

    # Select key features for ML
    feature_cols = [
        # Price-based
        "close", "open", "high", "low", "volume",
        # Momentum
        "momentum_rsi", "momentum_stoch",
        "momentum_macd", "momentum_macd_signal",
        # Trend
        "trend_ema_fast", "trend_ema_slow",
        "trend_adx", "trend_adx_pos", "trend_adx_neg",
        # Volatility
        "volatility_bbh", "volatility_bbl", "volatility_bbm",
        "volatility_atr",
        # Volume
        "volume_obv", "volume_vwap",
    ]

    # Keep only available columns
    available = [c for c in feature_cols if c in df.columns]
    df_features = df[["date"] + available].copy()

    # Add lag features
    for lag in [1, 2, 3, 5]:
        df_features[f"close_lag_{lag}"] = df_features["close"].shift(lag)

    # Add return features
    df_features["return_1d"] = df_features["close"].pct_change(1)
    df_features["return_5d"] = df_features["close"].pct_change(5)

    # Target: next day price direction (1=up, 0=down)
    df_features["target"] = (df_features["close"].shift(-1) > df_features["close"]).astype(int)

    df_features = df_features.dropna()
    return df_features


def get_stock_info(ticker: str) -> dict:
    """Fetch company info. Returns a minimal dict on failure so the UI never crashes."""
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        return {
            "name": info.get("longName", ticker),
            "sector": info.get("sector", "N/A"),
            "market_cap": info.get("marketCap", 0),
            "pe_ratio": info.get("trailingPE", 0),
            "52w_high": info.get("fiftyTwoWeekHigh", 0),
            "52w_low": info.get("fiftyTwoWeekLow", 0),
            "analyst_target": info.get("targetMeanPrice", 0),
        }
    except Exception as exc:
        logger.warning("Could not fetch company info for %s: %s", ticker, exc)
        return {"name": ticker, "sector": "N/A"}
