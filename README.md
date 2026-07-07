# 📈 IntelliStock — AI Trading Engine

> AI-powered stock analysis system combining ensemble ML trading signals, Bi-LSTM price forecasting, FinBERT sentiment analysis, and RAG investment thesis generation — all running locally for free.

---

## 🏗️ Architecture

```
Stock Ticker Input (yfinance)
        ↓
Feature Engineering (80+ technical indicators via `ta`)
        ↓
┌─────────────────────────────────────────────────┐
│           Dimensionality Reduction               │
│   StandardScaler → PCA (15 components)          │
│             → LDA (class separation)            │
└─────────────────┬───────────────────────────────┘
                  ↓
┌─────────────────────────────────────────────────┐
│           Ensemble Signal Engine                 │
│   XGBoost + Random Forest + Logistic Regression │
│         Soft Voting → BUY / SELL / HOLD         │
│              SHAP Explainability                 │
└─────────────────┬───────────────────────────────┘
                  │
┌─────────────────▼───────────────────────────────┐
│           Price Forecasting                      │
│   Bi-LSTM (PyTorch) + Prophet → Ensemble         │
│         30-day price trajectory                  │
└─────────────────┬───────────────────────────────┘
                  │
┌─────────────────▼───────────────────────────────┐
│       FinBERT Sentiment + RAG Thesis             │
│  FinBERT → News sentiment scoring                │
│  FAISS + Flan-T5 → Investment thesis             │
└─────────────────┬───────────────────────────────┘
                  ↓
           PDF Report (fpdf2)
```

---

## 📁 Project Structure

```
intellistock/
├── app.py                      ← Main Streamlit app (run this)
├── requirements.txt            ← All dependencies
├── README.md                   ← This file
└── utils/
    ├── __init__.py
    ├── data_fetcher.py         ← yfinance + feature engineering (ta library)
    ├── signal_engine.py        ← PCA/LDA + XGBoost/RF/LR ensemble + SHAP
    ├── price_forecaster.py     ← Bi-LSTM (PyTorch) + Prophet forecasting
    ├── sentiment_rag.py        ← FinBERT sentiment + FAISS + Flan-T5 RAG
    └── report_generator.py     ← PDF report generation (fpdf2)
```

---

## ⚙️ Setup & Run

### 1. Create virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the app
```bash
streamlit run app.py
```

Opens at `http://localhost:8501`

---

## ✨ Features — 5 Pages

### 📊 Page 1 — Stock Overview
- Candlestick price chart with 20-day and 50-day moving averages
- Volume bar chart with green/red coloring
- Key metrics: current price, 52W high/low, average volume

### 🤖 Page 2 — ML Signal Engine
- Feature engineering: 80+ technical indicators (RSI, MACD, Bollinger Bands, ATR, OBV)
- PCA reduces to 15 components, LDA maximizes class separability
- Ensemble: XGBoost + Random Forest + Logistic Regression (soft voting)
- Output: BUY / SELL / HOLD signal with confidence score
- SHAP feature importance chart for explainability
- Individual model accuracy comparison

### 🔮 Page 3 — Price Forecast
- Bi-LSTM: Bidirectional LSTM with 2 stacked layers, dropout regularization
- Prophet: Handles weekly/yearly seasonality and trend changepoints
- Ensemble: Average of both models for robust predictions
- Confidence band visualization
- 10-day forecast table with all model values

### 📰 Page 4 — Sentiment + Thesis
- FinBERT: Fine-tuned BERT on financial text — positive/negative/neutral per headline
- Overall bullish/bearish/neutral sentiment score
- FAISS vector store from financial knowledge base
- Flan-T5 generates structured investment thesis using RAG context

### 📄 Page 5 — Full Report
- Combines all 4 analyses into a downloadable PDF
- Professional format with all signals, forecasts, sentiment, and thesis

---

## 🧠 Models Used

| Model | Purpose |
|---|---|
| `XGBoost` | Gradient boosting trading signal |
| `RandomForest` | Bagging ensemble for signal |
| `LogisticRegression` | Linear baseline for ensemble |
| `PCA + LDA` | Dimensionality reduction |
| `SHAP` | Model explainability |
| `Bi-LSTM (PyTorch)` | Price forecasting |
| `Facebook Prophet` | Seasonality-aware forecasting |
| `ProsusAI/finbert` | Financial news sentiment |
| `sentence-transformers/all-MiniLM-L6-v2` | RAG embeddings |
| `google/flan-t5-base` | Investment thesis generation |
| `FAISS` | Vector similarity search |

---

## 🚀 Deploy Free

1. Push to GitHub
2. Go to **share.streamlit.io**
3. Connect repo → select `app.py`
4. Deploy in 60 seconds

---

## 📢 How to Explain in Interview

> *"I built an AI trading engine called IntelliStock with 4 integrated modules. First, I fetch stock data from yfinance and engineer 80+ technical indicators. I then apply PCA for dimensionality reduction and LDA for class separability before training an ensemble of XGBoost, Random Forest, and Logistic Regression with soft voting to generate BUY, SELL, or HOLD signals — with SHAP values explaining each decision. Second, I use a Bidirectional LSTM in PyTorch combined with Facebook Prophet for 30-day price forecasting, averaging both models for a robust ensemble prediction. Third, I use FinBERT — a BERT model fine-tuned on financial text — to score news headline sentiment as bullish, bearish, or neutral. Finally, a RAG pipeline with FAISS and sentence-transformers retrieves relevant financial knowledge and passes it to Flan-T5 to generate a structured investment thesis. Everything runs locally with Streamlit as the UI."*

---

## ⚠️ Disclaimer

This project is built **for educational and research purposes only**. It does NOT constitute financial advice. Past performance does not guarantee future results. Always consult a certified financial advisor before making investment decisions.

---

## 👩‍💻 Built By
**Nisma** — Final Year AI/ML Engineer
Stack: Python · PyTorch · XGBoost · Prophet · HuggingFace · FAISS · Streamlit
