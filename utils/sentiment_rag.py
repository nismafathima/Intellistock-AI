# utils/sentiment_rag.py
# FinBERT sentiment analysis on financial news + RAG investment thesis generation

import logging

import streamlit as st
from transformers import pipeline
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.schema import Document
import warnings

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


# ── Sample financial news (replace with NewsAPI / RSS in production) ────────────
SAMPLE_NEWS = {
    "AAPL": [
        "Apple reports record quarterly revenue driven by iPhone 15 and services growth.",
        "Apple Vision Pro launch generates massive consumer interest and developer adoption.",
        "Apple increases dividend and announces $90 billion stock buyback program.",
        "Supply chain concerns in China raise questions about Apple's production capacity.",
        "Apple Intelligence AI features rollout boosts iPhone upgrade cycle expectations.",
    ],
    "MSFT": [
        "Microsoft Azure cloud revenue surges 28% year-over-year beating analyst estimates.",
        "Microsoft Copilot integration across Office suite drives enterprise subscription growth.",
        "Microsoft and OpenAI partnership deepens with $10 billion additional investment.",
        "Microsoft gaming division faces regulatory scrutiny post Activision acquisition.",
        "Microsoft reports strong earnings with cloud and AI as primary growth drivers.",
    ],
    "TSLA": [
        "Tesla cuts EV prices globally to stimulate demand amid rising competition.",
        "Tesla Full Self-Driving software reaches version 12 with significant improvements.",
        "Tesla Cybertruck production ramps up but faces early delivery challenges.",
        "Tesla energy storage business hits record deployments in latest quarter.",
        "Elon Musk distractions raise concerns about Tesla focus and execution.",
    ],
    "NVDA": [
        "NVIDIA reports record data center revenue as AI chip demand remains insatiable.",
        "NVIDIA H100 GPU backlog extends to 12 months due to overwhelming demand.",
        "NVIDIA announces next-gen Blackwell architecture for AI training workloads.",
        "Export restrictions on NVIDIA chips to China create revenue uncertainty.",
        "NVIDIA stock becomes most valuable company globally on AI boom.",
    ],
    "DEFAULT": [
        "Markets rally on strong economic data and cooling inflation numbers.",
        "Federal Reserve signals potential rate cuts as inflation approaches 2% target.",
        "Corporate earnings season shows resilience despite macro headwinds.",
        "Tech sector leads market gains as AI investment continues to accelerate.",
        "Global supply chains normalize contributing to improved profit margins.",
    ]
}

# ── Financial knowledge base for RAG ──────────────────────────────────────────
FINANCIAL_KNOWLEDGE = """
Technical Analysis Signals:
RSI above 70 indicates overbought conditions. RSI below 30 indicates oversold.
MACD crossover above signal line is bullish. Below is bearish.
Price above 200-day moving average indicates long-term uptrend.
Bollinger Band breakout indicates high volatility and potential trend change.

Fundamental Analysis:
P/E ratio below industry average suggests undervaluation.
Revenue growth above 15% year-over-year is considered strong.
Debt-to-equity below 1.0 indicates financial stability.
Free cash flow positive is essential for sustainable growth.

Risk Management:
Diversification across sectors reduces portfolio risk.
Stop-loss orders protect against catastrophic losses.
Position sizing: never allocate more than 5-10% to single stock.
Volatility (beta) above 1.5 indicates high-risk stock.

Market Sentiment:
Positive earnings surprise typically leads to 3-5% stock appreciation.
Analyst upgrades correlate with 15-day positive price momentum.
Institutional buying indicates smart money confidence in the stock.
Short interest above 20% may indicate high bearish sentiment or short squeeze potential.
"""

@st.cache_resource(show_spinner=False)
def get_sentiment_pipe():
    logger.info("Loading FinBERT sentiment model (first call only)...")
    # FinBERT - fine-tuned on financial text for positive/negative/neutral
    return pipeline(
        "text-classification",
        model="ProsusAI/finbert",
        device=-1
    )


@st.cache_resource(show_spinner=False)
def get_embeddings():
    logger.info("Loading sentence-transformer embeddings (first call only)...")
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )


@st.cache_resource(show_spinner=False)
def build_knowledge_store():
    splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
    chunks = splitter.split_text(FINANCIAL_KNOWLEDGE)
    docs = [Document(page_content=c, metadata={"source": "financial_knowledge"})
            for c in chunks]
    return FAISS.from_documents(docs, get_embeddings())


@st.cache_resource(show_spinner=False)
def get_llm():
    logger.info("Loading Flan-T5 generation model (first call only)...")
    return pipeline(
        "text2text-generation",
        model="google/flan-t5-base",
        max_new_tokens=300,
        device=-1
    )


def analyze_sentiment(ticker: str) -> dict:
    """
    Run FinBERT sentiment analysis on news headlines for a ticker.
    Returns sentiment scores and overall market sentiment.
    """
    pipe = get_sentiment_pipe()
    news = SAMPLE_NEWS.get(ticker, SAMPLE_NEWS["DEFAULT"])

    results = []
    for headline in news:
        result = pipe(headline[:512])[0]
        results.append({
            "headline": headline,
            "sentiment": result["label"],
            "score": result["score"]
        })

    # Aggregate
    positive = sum(1 for r in results if r["sentiment"] == "positive")
    negative = sum(1 for r in results if r["sentiment"] == "negative")
    neutral  = sum(1 for r in results if r["sentiment"] == "neutral")
    total    = len(results)

    overall_score = (positive - negative) / total if total > 0 else 0

    if overall_score > 0.2:
        overall = "Bullish 📈"
        overall_color = "green"
    elif overall_score < -0.2:
        overall = "Bearish 📉"
        overall_color = "red"
    else:
        overall = "Neutral ➡️"
        overall_color = "orange"

    return {
        "headlines": results,
        "positive": positive,
        "negative": negative,
        "neutral": neutral,
        "overall_sentiment": overall,
        "overall_color": overall_color,
        "sentiment_score": overall_score,
    }


def generate_investment_thesis(ticker: str, signal: dict,
                                sentiment: dict, forecast: dict) -> str:
    """
    RAG-powered investment thesis generation.
    Retrieves relevant financial knowledge and generates a structured thesis.
    """
    llm = get_llm()

    # Retrieve relevant context from knowledge base
    query = f"{signal['signal']} signal stock analysis {sentiment['overall_sentiment']}"
    store = build_knowledge_store()
    docs = store.similarity_search(query, k=3)
    context = "\n".join([d.page_content for d in docs])

    prompt = f"""You are an expert financial analyst. Write a brief investment thesis.

Stock: {ticker}
ML Signal: {signal['signal']} (Confidence: {signal['confidence']:.0%})
News Sentiment: {sentiment['overall_sentiment']} (Score: {sentiment['sentiment_score']:.2f})
30-Day Price Forecast: {forecast['direction']} ({forecast['expected_return']:+.1f}%)
Current Price: ${forecast['current_price']:.2f}
Predicted Price: ${forecast['predicted_price']:.2f}

Financial Context:
{context}

Write a 3-4 sentence investment thesis covering the signal, sentiment, and outlook.
Be specific and professional. Include a risk note."""

    result = llm(prompt, max_new_tokens=200, do_sample=False)
    return result[0]["generated_text"].strip()
