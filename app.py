# app.py
# IntelliStock — AI Trading Engine
# Run: streamlit run app.py

import logging
import os

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

from utils.data_fetcher import fetch_stock_data, engineer_features, get_stock_info, POPULAR_STOCKS
from utils.signal_engine import run_signal_pipeline
from utils.price_forecaster import run_forecast_pipeline
from utils.sentiment_rag import analyze_sentiment, generate_investment_thesis, build_knowledge_store
from utils.report_generator import generate_stock_report

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("intellistock")

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="IntelliStock AI",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CSS ────────────────────────────────────────────────────────────────────────
# Styling now lives entirely in assets/premium_style.css (premium dark /
# glassmorphism theme). Only the loader stays in app.py. If the stylesheet
# is ever missing, fall back gracefully instead of crashing the app.
def _load_css(path: str) -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    full_path = os.path.join(base_dir, path)
    try:
        with open(full_path, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        logger.warning("Stylesheet not found at %s — using default Streamlit theme.", full_path)


#_load_css("assets/premium_style.css")


# ── Cached data access ─────────────────────────────────────────────────────────
# Wrapping the pure utils functions here (rather than inside utils/) keeps
# utils framework-agnostic while still avoiding a refetch from Yahoo Finance
# on every Streamlit rerun for the same ticker/period.
@st.cache_data(ttl=900, show_spinner=False)
def _cached_fetch_stock_data(ticker: str, period: str) -> pd.DataFrame:
    return fetch_stock_data(ticker, period)


@st.cache_data(ttl=900, show_spinner=False)
def _cached_engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    return engineer_features(df)


@st.cache_data(ttl=900, show_spinner=False)
def _cached_get_stock_info(ticker: str) -> dict:
    return get_stock_info(ticker)


# ── Session State ──────────────────────────────────────────────────────────────
for key in ["stock_df", "features_df", "signal_result", "forecast_result",
            "sentiment_result", "thesis", "stock_info"]:
    if key not in st.session_state:
        st.session_state[key] = None


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📈 IntelliStock AI")
    st.markdown("*AI-Powered Trading Engine*")
    st.divider()

    st.markdown("### 🔍 Select Stock")
    stock_choice = st.selectbox("Popular Stocks", list(POPULAR_STOCKS.keys()))
    custom_ticker = st.text_input("Or enter custom ticker (e.g. AMZN)", "")
    ticker = custom_ticker.upper() if custom_ticker.strip() else POPULAR_STOCKS[stock_choice]

    period = st.selectbox("Historical Period", ["6mo", "1y", "2y"], index=1)
    forecast_days = st.slider("Forecast Days", 10, 60, 30)

    st.divider()

    st.markdown("### 📋 Navigate")
    page = st.radio("", [
        "📊 Stock Overview",
        "🤖 ML Signal Engine",
        "🔮 Price Forecast",
        "📰 Sentiment + Thesis",
        "📄 Full Report"
    ], label_visibility="collapsed")

    st.divider()

    if st.button("🚀 Load Stock Data", type="primary", use_container_width=True):
        with st.spinner(f"Fetching {ticker} data..."):
            try:
                df = _cached_fetch_stock_data(ticker, period)
                features_df = _cached_engineer_features(df)
                info = _cached_get_stock_info(ticker)
                st.session_state.stock_df = df
                st.session_state.features_df = features_df
                st.session_state.stock_info = info
                # Reset dependent results
                for k in ["signal_result", "forecast_result", "sentiment_result", "thesis"]:
                    st.session_state[k] = None
                st.success(f"✅ {ticker} loaded! {len(df)} trading days.")
            except ValueError as e:
                st.error(f"⚠️ {e}")
            except Exception as e:
                logger.exception("Unexpected error loading %s", ticker)
                st.error(f"❌ Something went wrong loading {ticker}: {e}")

    st.caption("Data: Yahoo Finance · Models: XGBoost, Bi-LSTM, FinBERT, Prophet")


# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("# 📈 IntelliStock — AI Trading Engine")
st.markdown("*Ensemble ML signals · Bi-LSTM forecasting · FinBERT sentiment · RAG thesis*")

st.markdown("""
<div class="disclaimer">
⚠️ <b>Disclaimer:</b> This tool is for educational and research purposes only.
It does NOT constitute financial advice. Always consult a certified financial advisor.
</div>
""", unsafe_allow_html=True)
st.divider()

if st.session_state.stock_df is None:
    st.info("👈 Select a stock and click **Load Stock Data** in the sidebar to begin.")
    col1, col2, col3, col4 = st.columns(4)
    col1.markdown("**🤖 ML Signals**\nXGBoost + RF + LR ensemble with PCA/LDA")
    col2.markdown("**🔮 Bi-LSTM**\nBidirectional LSTM + Prophet 30-day forecast")
    col3.markdown("**📰 FinBERT**\nFinancial news sentiment analysis via NLP")
    col4.markdown("**📚 RAG Thesis**\nFAISS + Flan-T5 investment thesis generation")
    st.stop()

df = st.session_state.stock_df
features_df = st.session_state.features_df
info = st.session_state.stock_info


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1: STOCK OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if page == "📊 Stock Overview":
    st.markdown(f"## 📊 {ticker} — Stock Overview")

    # Key metrics
    current = float(df["close"].iloc[-1])
    prev    = float(df["close"].iloc[-2])
    change  = current - prev
    pct     = (change / prev) * 100

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Current Price", f"${current:.2f}", f"{change:+.2f} ({pct:+.2f}%)")
    col2.metric("52W High", f"${df['high'].max():.2f}")
    col3.metric("52W Low",  f"${df['low'].min():.2f}")
    col4.metric("Avg Volume", f"{int(df['volume'].mean()):,}")

    # Candlestick chart
    fig = go.Figure(data=[go.Candlestick(
        x=df["date"], open=df["open"], high=df["high"],
        low=df["low"], close=df["close"],
        increasing_line_color="#22c55e",
        decreasing_line_color="#ef4444"
    )])
    fig.add_trace(go.Scatter(
        x=df["date"],
        y=df["close"].rolling(20).mean(),
        name="20-day MA", line=dict(color="#3b82f6", width=1.5)
    ))
    fig.add_trace(go.Scatter(
        x=df["date"],
        y=df["close"].rolling(50).mean(),
        name="50-day MA", line=dict(color="#f59e0b", width=1.5)
    ))
    fig.update_layout(
        title=f"{ticker} Price History",
        paper_bgcolor="#0a1628", plot_bgcolor="#0a1628",
        font=dict(color="#e2e8f0"),
        height=450, xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", y=1.02)
    )
    st.plotly_chart(fig, use_container_width=True)

    # Volume chart
    vol_colors = ["#22c55e" if df["close"].iloc[i] >= df["open"].iloc[i]
                  else "#ef4444" for i in range(len(df))]
    fig2 = go.Figure(go.Bar(x=df["date"], y=df["volume"], marker_color=vol_colors))
    fig2.update_layout(
        title="Volume", paper_bgcolor="#0a1628", plot_bgcolor="#0a1628",
        font=dict(color="#e2e8f0"), height=200,
        margin=dict(l=10, r=10, t=40, b=10)
    )
    st.plotly_chart(fig2, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2: ML SIGNAL ENGINE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 ML Signal Engine":
    st.markdown("## 🤖 Ensemble ML Signal Engine")
    st.markdown("PCA → LDA → XGBoost + Random Forest + Logistic Regression → SHAP")

    if st.button("⚡ Run Signal Engine", type="primary", use_container_width=True):
        with st.spinner("Training ensemble models (PCA → LDA → XGB + RF + LR)..."):
            try:
                result = run_signal_pipeline(features_df)
                st.session_state.signal_result = result
            except ValueError as e:
                st.error(f"⚠️ {e}")
            except Exception as e:
                logger.exception("Signal engine failed")
                st.error(f"❌ Could not run the signal engine: {e}")

    if st.session_state.signal_result:
        r = st.session_state.signal_result
        sig = r["signal"]

        col1, col2 = st.columns([1, 1])

        with col1:
            # Signal display
            color_map = {"green": "#22c55e", "red": "#ef4444", "orange": "#f59e0b"}
            c = color_map.get(sig["signal_color"], "#94a3b8")
            st.markdown(f"""
            <div class="signal-card">
                <div style="font-size:3rem">{sig['signal'].split()[1]}</div>
                <div style="font-size:1.8rem;font-weight:bold;color:{c}">{sig['signal'].split()[0]}</div>
                <div style="color:#94a3b8;margin-top:8px">Confidence: {sig['confidence']:.1%}</div>
                <div style="color:#94a3b8;font-size:12px;margin-top:4px">
                    Buy: {sig['buy_probability']:.1%} | Sell: {sig['sell_probability']:.1%}
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Ensemble accuracy
            st.markdown("### 📊 Model Accuracies")
            for model, acc in r["model_accuracies"].items():
                st.markdown(f"""
                <div class="metric-card" style="margin-bottom:6px">
                    <b>{model}</b> — {acc:.1%}
                    <div style="background:#1e3a5f;border-radius:999px;height:5px;margin-top:5px">
                        <div style="width:{acc*100:.0f}%;background:#3b82f6;height:5px;border-radius:999px"></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown(f"**Ensemble Accuracy:** `{r['accuracy']:.1%}`")

        with col2:
            # SHAP importance
            if r["shap_importance"]:
                st.markdown("### 🔍 SHAP Feature Importance (XGBoost)")
                shap_df = pd.DataFrame(
                    list(r["shap_importance"].items()),
                    columns=["Feature", "Importance"]
                ).head(8)
                fig = px.bar(
                    shap_df, x="Importance", y="Feature",
                    orientation="h", color="Importance",
                    color_continuous_scale="Blues"
                )
                fig.update_layout(
                    paper_bgcolor="#0a1628", plot_bgcolor="#0a1628",
                    font=dict(color="#e2e8f0"), height=320,
                    margin=dict(l=10, r=10, t=10, b=10),
                    showlegend=False, coloraxis_showscale=False
                )
                st.plotly_chart(fig, use_container_width=True)

            # PCA explained variance
            st.markdown("### 📐 PCA Explained Variance")
            ev = r["explained_variance"][:8]
            fig2 = go.Figure(go.Bar(
                x=[f"PC{i+1}" for i in range(len(ev))],
                y=[v * 100 for v in ev],
                marker_color="#6366f1"
            ))
            fig2.update_layout(
                paper_bgcolor="#0a1628", plot_bgcolor="#0a1628",
                font=dict(color="#e2e8f0"), height=220,
                yaxis_title="Variance %",
                margin=dict(l=10, r=10, t=10, b=10)
            )
            st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("Click **Run Signal Engine** to generate trading signals.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3: PRICE FORECAST
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔮 Price Forecast":
    st.markdown("## 🔮 Price Forecasting")
    st.markdown(f"Bi-LSTM (bidirectional) + Prophet ensemble → {forecast_days}-day forecast")

    if st.button("🔮 Run Forecast", type="primary", use_container_width=True):
        with st.spinner(f"Training Bi-LSTM and Prophet models..."):
            try:
                result = run_forecast_pipeline(df, days=forecast_days)
                st.session_state.forecast_result = result
            except ValueError as e:
                st.error(f"⚠️ {e}")
            except Exception as e:
                logger.exception("Forecast pipeline failed")
                st.error(f"❌ Could not generate a forecast: {e}")

    if st.session_state.forecast_result:
        r = st.session_state.forecast_result
        fc_df = r["forecast_df"]

        col1, col2, col3 = st.columns(3)
        col1.metric("Current Price", f"${r['current_price']:.2f}")
        col2.metric(f"Predicted ({forecast_days}d)",
                    f"${r['predicted_price']:.2f}",
                    f"{r['expected_return']:+.2f}%")
        col3.metric("Direction", r["direction"])

        # Forecast chart
        fig = go.Figure()

        # Historical prices
        fig.add_trace(go.Scatter(
            x=df["date"], y=df["close"],
            name="Historical", line=dict(color="#3b82f6", width=2)
        ))

        # Bi-LSTM forecast
        fig.add_trace(go.Scatter(
            x=fc_df["date"], y=fc_df["bilstm"],
            name="Bi-LSTM", line=dict(color="#a855f7", width=1.5, dash="dot")
        ))

        # Prophet forecast
        fig.add_trace(go.Scatter(
            x=fc_df["date"], y=fc_df["prophet"],
            name="Prophet", line=dict(color="#f59e0b", width=1.5, dash="dot")
        ))

        # Ensemble forecast
        fig.add_trace(go.Scatter(
            x=fc_df["date"], y=fc_df["ensemble"],
            name="Ensemble", line=dict(color="#22c55e", width=2.5)
        ))

        # Confidence band
        fig.add_trace(go.Scatter(
            x=list(fc_df["date"]) + list(fc_df["date"][::-1]),
            y=list(fc_df["upper"]) + list(fc_df["lower"][::-1]),
            fill="toself", fillcolor="rgba(34,197,94,0.08)",
            line=dict(color="rgba(0,0,0,0)"), name="Confidence Band"
        ))

        fig.update_layout(
            title=f"{ticker} — {forecast_days}-Day Price Forecast",
            paper_bgcolor="#0a1628", plot_bgcolor="#0a1628",
            font=dict(color="#e2e8f0"), height=480,
            legend=dict(orientation="h", y=1.02),
            xaxis_title="Date", yaxis_title="Price (USD)"
        )
        st.plotly_chart(fig, use_container_width=True)

        # Forecast table
        st.markdown("### 📋 Forecast Values (Next 10 Days)")
        display_df = fc_df.head(10)[["date", "bilstm", "prophet", "ensemble"]].copy()
        display_df.columns = ["Date", "Bi-LSTM", "Prophet", "Ensemble"]
        display_df["Date"] = display_df["Date"].dt.strftime("%d %b %Y")
        for col in ["Bi-LSTM", "Prophet", "Ensemble"]:
            display_df[col] = display_df[col].map(lambda x: f"${x:.2f}")
        st.dataframe(display_df, use_container_width=True, hide_index=True)
    else:
        st.info("Click **Run Forecast** to generate price predictions.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4: SENTIMENT + THESIS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📰 Sentiment + Thesis":
    st.markdown("## 📰 News Sentiment + Investment Thesis")
    st.markdown("FinBERT sentiment analysis + RAG-powered investment thesis (FAISS + Flan-T5)")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("📰 Analyze Sentiment", type="primary", use_container_width=True):
            with st.spinner("Running FinBERT sentiment analysis..."):
                try:
                    sentiment = analyze_sentiment(ticker)
                    st.session_state.sentiment_result = sentiment
                except Exception as e:
                    logger.exception("Sentiment analysis failed")
                    st.error(f"❌ Sentiment analysis failed: {e}")

    with col2:
        if st.button("🧠 Generate Thesis", type="primary", use_container_width=True,
                     disabled=(st.session_state.signal_result is None or
                               st.session_state.forecast_result is None or
                               st.session_state.sentiment_result is None)):
            with st.spinner("Building FAISS knowledge base + generating thesis..."):
                try:
                    build_knowledge_store()
                    thesis = generate_investment_thesis(
                        ticker,
                        st.session_state.signal_result["signal"],
                        st.session_state.sentiment_result,
                        st.session_state.forecast_result
                    )
                    st.session_state.thesis = thesis
                except Exception as e:
                    logger.exception("Thesis generation failed")
                    st.error(f"❌ Could not generate an investment thesis: {e}")

    if st.session_state.sentiment_result:
        sent = st.session_state.sentiment_result
        st.divider()

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Overall", sent["overall_sentiment"])
        col2.metric("Positive", sent["positive"])
        col3.metric("Negative", sent["negative"])
        col4.metric("Neutral",  sent["neutral"])

        # Headlines
        st.markdown("### 📰 News Headlines & Sentiment")
        for item in sent["headlines"]:
            s = item["sentiment"]
            icon = {"positive": "📈", "negative": "📉", "neutral": "➡️"}[s]
            st.markdown(f"""
            <div class="metric-card" style="margin-bottom:6px">
                {icon} {item['headline']}<br/>
                <span class="sentiment-pill {s}">{s.upper()} ({item['score']:.0%})</span>
            </div>
            """, unsafe_allow_html=True)

    if st.session_state.thesis:
        st.divider()
        st.markdown("### 💡 AI Investment Thesis")
        st.markdown(f'<div class="thesis-box">{st.session_state.thesis}</div>',
                    unsafe_allow_html=True)

    if st.session_state.signal_result is None or st.session_state.forecast_result is None:
        st.info("⚠️ Run **ML Signal Engine** and **Price Forecast** first to enable thesis generation.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5: FULL REPORT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📄 Full Report":
    st.markdown("## 📄 Full Investment Report")

    signal_done   = st.session_state.signal_result is not None
    forecast_done = st.session_state.forecast_result is not None
    sentiment_done = st.session_state.sentiment_result is not None
    thesis_done   = st.session_state.thesis is not None

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("ML Signal", "✅" if signal_done else "❌")
    col2.metric("Forecast",  "✅" if forecast_done else "❌")
    col3.metric("Sentiment", "✅" if sentiment_done else "❌")
    col4.metric("Thesis",    "✅" if thesis_done else "❌")

    if not (signal_done and forecast_done and sentiment_done):
        st.warning("Complete ML Signal, Forecast, and Sentiment pages first.")
    else:
        if st.button("📥 Generate & Download PDF Report", type="primary", use_container_width=True):
            with st.spinner("Generating PDF report..."):
                thesis = st.session_state.thesis or "Analysis pending."
                path = None
                try:
                    path = generate_stock_report(
                        ticker,
                        st.session_state.signal_result["signal"],
                        st.session_state.sentiment_result,
                        st.session_state.forecast_result,
                        thesis,
                        st.session_state.signal_result["model_accuracies"]
                    )
                    with open(path, "rb") as f:
                        st.download_button(
                            "⬇️ Download Investment Report PDF",
                            data=f,
                            file_name=f"intellistock_{ticker}_report.pdf",
                            mime="application/pdf",
                            use_container_width=True
                        )
                except Exception as e:
                    logger.exception("PDF report generation failed")
                    st.error(f"❌ Could not generate the PDF report: {e}")
                finally:
                    if path and os.path.exists(path):
                        os.unlink(path)
