# utils/report_generator.py
# Generates downloadable PDF investment report using fpdf2

import logging
import re
import tempfile
from datetime import datetime
from typing import Dict

from fpdf import FPDF

logger = logging.getLogger(__name__)

# Core Helvetica/Arial fonts only support latin-1. Model-generated text
# (thesis, headlines) and emoji/typography in our own strings can contain
# characters outside that range (em-dashes, curly quotes, arrows, emoji),
# which raises a UnicodeEncodeError deep inside fpdf2. Map the common ones
# to ASCII equivalents and drop anything else that still can't encode.
_CHAR_MAP = {
    "\u2014": "-", "\u2013": "-",      # em dash, en dash
    "\u2018": "'", "\u2019": "'",      # curly single quotes
    "\u201c": '"', "\u201d": '"',      # curly double quotes
    "\u2026": "...",                    # ellipsis
    "\u2192": "->", "\u2190": "<-",    # arrows
    "\u00a0": " ",                       # non-breaking space
    "\u2022": "-",                       # bullet
}
_EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF]+",
    flags=re.UNICODE,
)


def _sanitize(text: str) -> str:
    """Make arbitrary text safe to render with fpdf2's core latin-1 fonts."""
    if not text:
        return ""
    text = str(text)
    for bad, good in _CHAR_MAP.items():
        text = text.replace(bad, good)
    text = _EMOJI_RE.sub("", text)
    # Final safety net: drop any remaining character the core font can't encode.
    return text.encode("latin-1", "ignore").decode("latin-1")


class StockReport(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(20, 60, 120)
        self.cell(0, 10, _sanitize("IntelliStock - AI Investment Analysis Report"),
                  align="C", new_x="LMARGIN", new_y="NEXT")
        self.set_font("Helvetica", "", 9)
        self.set_text_color(120, 120, 120)
        self.cell(0, 6, _sanitize(
            f"Generated: {datetime.now().strftime('%d %b %Y %I:%M %p')} | For educational purposes only"),
                  align="C", new_x="LMARGIN", new_y="NEXT")
        self.ln(2)
        self.set_draw_color(20, 60, 120)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(150, 150, 150)
        self.cell(0, 10, _sanitize(f"Page {self.page_no()} | IntelliStock AI - Not financial advice"), align="C")


def generate_stock_report(ticker: str, signal: Dict, sentiment: Dict,
                           forecast: Dict, thesis: str,
                           model_accuracies: Dict) -> str:
    """
    Generate full PDF investment report and return the path to a temp file.
    Raises RuntimeError with a friendly message if PDF generation fails.
    """
    pdf = StockReport()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Stock header
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(20, 20, 20)
    pdf.cell(0, 10, _sanitize(f"Stock Analysis: {ticker}"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(80, 80, 80)
    pdf.cell(0, 6, f"Analysis Date: {datetime.now().strftime('%d %B %Y')}",
             new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    # Signal section
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(20, 60, 120)
    pdf.cell(0, 8, "ML Trading Signal (Ensemble: XGBoost + Random Forest + LR)",
             new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(40, 40, 40)
    rows = [
        ("Signal", _sanitize(signal.get("signal", "N/A"))),
        ("Confidence", f"{signal.get('confidence', 0):.1%}"),
        ("Buy Probability", f"{signal.get('buy_probability', 0):.1%}"),
        ("Sell Probability", f"{signal.get('sell_probability', 0):.1%}"),
    ]
    for label, val in rows:
        pdf.cell(70, 6, f"  {label}:", border=0)
        pdf.cell(0, 6, val, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    # Model accuracies
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(20, 60, 120)
    pdf.cell(0, 8, "Individual Model Accuracies", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(40, 40, 40)
    for model, acc in model_accuracies.items():
        pdf.cell(70, 6, f"  {model}:")
        pdf.cell(0, 6, f"{acc:.1%}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    # Price forecast
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(20, 60, 120)
    pdf.cell(0, 8, "30-Day Price Forecast (Bi-LSTM + Prophet Ensemble)",
             new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(40, 40, 40)
    fc_rows = [
        ("Current Price", f"${forecast.get('current_price', 0):.2f}"),
        ("Predicted Price (30d)", f"${forecast.get('predicted_price', 0):.2f}"),
        ("Expected Return", f"{forecast.get('expected_return', 0):+.2f}%"),
        ("Direction", _sanitize(forecast.get("direction", "N/A"))),
    ]
    for label, val in fc_rows:
        pdf.cell(70, 6, f"  {label}:")
        pdf.cell(0, 6, val, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    # Sentiment
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(20, 60, 120)
    pdf.cell(0, 8, "News Sentiment Analysis (FinBERT)", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(40, 40, 40)
    sent_rows = [
        ("Overall Sentiment", _sanitize(sentiment.get("overall_sentiment", "N/A"))),
        ("Positive Headlines", str(sentiment.get("positive", 0))),
        ("Negative Headlines", str(sentiment.get("negative", 0))),
        ("Neutral Headlines", str(sentiment.get("neutral", 0))),
    ]
    for label, val in sent_rows:
        pdf.cell(70, 6, f"  {label}:")
        pdf.cell(0, 6, val, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    # Investment thesis
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(20, 60, 120)
    pdf.cell(0, 8, "AI Investment Thesis (RAG - FAISS + Flan-T5)",
             new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(40, 40, 40)
    pdf.multi_cell(0, 6, _sanitize(thesis))
    pdf.ln(4)

    # Disclaimer
    pdf.set_font("Helvetica", "I", 9)
    pdf.set_text_color(150, 60, 60)
    pdf.multi_cell(0, 5,
        "DISCLAIMER: This report is generated by AI for educational and research purposes only. "
        "It does NOT constitute financial advice. Past performance does not guarantee future results. "
        "Always consult a certified financial advisor before making investment decisions.")

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        path = tmp.name
    try:
        pdf.output(path)
    except Exception as exc:
        logger.error("PDF generation failed: %s", exc)
        raise RuntimeError(f"Could not generate the PDF report: {exc}") from exc
    return path
