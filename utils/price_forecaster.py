# utils/price_forecaster.py
# 30-day price forecasting using Bi-LSTM (PyTorch) + Prophet
# Seq2Seq-style architecture for sequence prediction

import logging
from typing import Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from prophet import Prophet
import warnings

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


# ── Bi-LSTM Model ──────────────────────────────────────────────────────────────
class BiLSTMForecaster(nn.Module):
    """
    Bidirectional LSTM for stock price forecasting.
    - Bi-directional: reads sequence forward AND backward → richer context
    - Seq2Seq style: encoder reads history, decoder predicts future
    - 2 stacked LSTM layers with dropout for regularization
    """
    def __init__(self, input_size=1, hidden_size=64, num_layers=2,
                 output_size=1, dropout=0.2):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,       # Bi-directional
            dropout=dropout if num_layers > 1 else 0
        )
        # *2 because bidirectional doubles the hidden size
        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, output_size)
        )

    def forward(self, x):
        # x: (batch, seq_len, input_size)
        out, _ = self.lstm(x)
        # Use last timestep output
        out = self.fc(out[:, -1, :])
        return out


class StockDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def create_sequences(data: np.ndarray, seq_len: int = 30):
    """Create sliding window sequences for LSTM."""
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i:i+seq_len])
        y.append(data[i+seq_len])
    return np.array(X), np.array(y)


def train_bilstm(prices: np.ndarray, seq_len: int = 20,
                  epochs: int = 30) -> tuple:
    """
    Train Bi-LSTM model on historical price data.
    Returns trained model + scaler.
    """
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(prices.reshape(-1, 1))

    X, y = create_sequences(scaled, seq_len)
    X = X.reshape(X.shape[0], X.shape[1], 1)

    dataset = StockDataset(X, y)
    loader = DataLoader(dataset, batch_size=16, shuffle=False)

    model = BiLSTMForecaster(input_size=1, hidden_size=64,
                              num_layers=2, output_size=1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()

    model.train()
    for epoch in range(epochs):
        for batch_X, batch_y in loader:
            optimizer.zero_grad()
            pred = model(batch_X).squeeze()
            loss = criterion(pred, batch_y.squeeze())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    return model, scaler, scaled, seq_len


def forecast_bilstm(model, scaler, scaled: np.ndarray,
                     seq_len: int, days: int = 30) -> np.ndarray:
    """
    Generate multi-step forecast using rolling prediction.
    Each prediction becomes input for the next step (autoregressive).
    """
    model.eval()
    preds = []
    current_seq = scaled[-seq_len:].reshape(1, seq_len, 1)

    with torch.no_grad():
        for _ in range(days):
            inp = torch.FloatTensor(current_seq)
            pred = model(inp).item()
            preds.append(pred)
            # Roll window forward
            current_seq = np.roll(current_seq, -1, axis=1)
            current_seq[0, -1, 0] = pred

    forecast = scaler.inverse_transform(np.array(preds).reshape(-1, 1)).flatten()
    return forecast


def forecast_prophet(df: pd.DataFrame, days: int = 30) -> pd.DataFrame:
    """
    Forecast using Facebook Prophet.
    Prophet handles seasonality, trend, and holiday effects automatically.
    """
    prophet_df = df[["date", "close"]].copy()
    prophet_df.columns = ["ds", "y"]
    prophet_df["ds"] = pd.to_datetime(prophet_df["ds"])
    if prophet_df["ds"].dt.tz is not None:
        prophet_df["ds"] = prophet_df["ds"].dt.tz_localize(None)

    model = Prophet(
        daily_seasonality=False,
        weekly_seasonality=True,
        yearly_seasonality=True,
        changepoint_prior_scale=0.05,
        interval_width=0.80
    )
    model.fit(prophet_df)

    future = model.make_future_dataframe(periods=days, freq="B")  # Business days
    forecast = model.predict(future)

    return forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(days + len(df))


def run_forecast_pipeline(df: pd.DataFrame, days: int = 30) -> dict:
    """
    Run both Bi-LSTM and Prophet forecasts.
    Returns combined results.
    """
    prices = df["close"].values

    if len(prices) < 25:
        raise ValueError(
            "Not enough historical data to run the forecast pipeline "
            "(need at least 25 trading days)."
        )

    # Bi-LSTM forecast
    try:
        model, scaler, scaled, seq_len = train_bilstm(prices, seq_len=20, epochs=25)
        bilstm_forecast = forecast_bilstm(model, scaler, scaled, seq_len, days)
    except Exception as exc:
        logger.warning("Bi-LSTM training failed, falling back to flat forecast: %s", exc)
        bilstm_forecast = np.full(days, prices[-1])

    # Prophet forecast
    prophet_forecast = forecast_prophet(df, days)
    prophet_future = prophet_forecast.tail(days)

    # Ensemble: average both forecasts
    prophet_vals = prophet_future["yhat"].values[:days]
    ensemble_forecast = (bilstm_forecast[:len(prophet_vals)] + prophet_vals) / 2

    # Build future dates
    last_date = pd.to_datetime(df["date"].iloc[-1])
    future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=days)

    forecast_df = pd.DataFrame({
        "date": future_dates,
        "bilstm": bilstm_forecast[:len(future_dates)],
        "prophet": prophet_vals[:len(future_dates)],
        "ensemble": ensemble_forecast[:len(future_dates)],
        "lower": prophet_future["yhat_lower"].values[:len(future_dates)],
        "upper": prophet_future["yhat_upper"].values[:len(future_dates)],
    })

    current_price = float(prices[-1])
    predicted_price = float(ensemble_forecast[days-1]) if len(ensemble_forecast) >= days else current_price
    expected_return = ((predicted_price - current_price) / current_price) * 100

    return {
        "forecast_df": forecast_df,
        "current_price": current_price,
        "predicted_price": predicted_price,
        "expected_return": expected_return,
        "direction": "📈 Upward" if expected_return > 0 else "📉 Downward"
    }
