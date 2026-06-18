"""
FinSent AI - Sentiment Analysis Module
=======================================
Provides multiple sentiment scoring approaches:

  1. VADER  - Rule-based lexicon model (fast, no training needed)
  2. TextBlob - Pattern-based polarity scoring
  3. FinBERT - Fine-tuned BERT model for financial text (most accurate)
  4. Ensemble - Combines all three for robust predictions

Beginner Tip:
  Sentiment analysis tells us whether a news headline is positive,
  negative, or neutral about a company — which is a strong signal
  for stock price movement. Positive news → stock likely goes up.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple

# ── VADER (rule-based, very fast) ─────────────────────────────────────────────
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    _vader = SentimentIntensityAnalyzer()
    VADER_AVAILABLE = True
except ImportError:
    VADER_AVAILABLE = False
    print("[Warning] vaderSentiment not installed. Run: pip install vaderSentiment")

# ── TextBlob (pattern-based) ───────────────────────────────────────────────────
try:
    from textblob import TextBlob
    TEXTBLOB_AVAILABLE = True
except ImportError:
    TEXTBLOB_AVAILABLE = False
    print("[Warning] textblob not installed. Run: pip install textblob")

# ── FinBERT (transformer-based, most accurate for finance) ────────────────────
FINBERT_AVAILABLE = False
_finbert_tokenizer = None
_finbert_model = None

def load_finbert():
    """
    Load FinBERT model from HuggingFace Hub.
    Model: ProsusAI/finbert (fine-tuned BERT on financial text)
    NOTE: Requires internet + ~500MB download on first run.
    """
    global FINBERT_AVAILABLE, _finbert_tokenizer, _finbert_model
    try:
        from transformers import (AutoTokenizer, AutoModelForSequenceClassification)
        import torch

        model_name = "ProsusAI/finbert"
        _finbert_tokenizer = AutoTokenizer.from_pretrained(model_name)
        _finbert_model = AutoModelForSequenceClassification.from_pretrained(model_name)
        _finbert_model.eval()
        FINBERT_AVAILABLE = True
        print("[FinBERT] Model loaded successfully!")
    except Exception as e:
        print(f"[FinBERT] Could not load model: {e}")
        FINBERT_AVAILABLE = False


# ── VADER Sentiment ────────────────────────────────────────────────────────────

def vader_sentiment(text: str) -> Dict:
    """
    Score text with VADER. Returns compound score and label.

    Compound score range: -1 (very negative) to +1 (very positive)
    Threshold: >=0.05 → positive, <=-0.05 → negative, else neutral

    Args:
        text: input headline string
    Returns:
        dict with 'compound', 'positive', 'negative', 'neutral', 'label'
    """
    if not VADER_AVAILABLE:
        return {"compound": 0.0, "positive": 0.0, "negative": 0.0,
                "neutral": 1.0, "label": "neutral"}
    scores = _vader.polarity_scores(text)
    compound = scores["compound"]
    if compound >= 0.05:
        label = "positive"
    elif compound <= -0.05:
        label = "negative"
    else:
        label = "neutral"
    return {
        "compound": compound,
        "positive": scores["pos"],
        "negative": scores["neg"],
        "neutral": scores["neu"],
        "label": label,
    }


# ── TextBlob Sentiment ─────────────────────────────────────────────────────────

def textblob_sentiment(text: str) -> Dict:
    """
    Score text with TextBlob.

    Polarity: -1 (negative) to +1 (positive)
    Subjectivity: 0 (objective) to 1 (subjective)

    Args:
        text: input headline string
    Returns:
        dict with 'polarity', 'subjectivity', 'label'
    """
    if not TEXTBLOB_AVAILABLE:
        return {"polarity": 0.0, "subjectivity": 0.5, "label": "neutral"}
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity
    subjectivity = blob.sentiment.subjectivity
    if polarity > 0.05:
        label = "positive"
    elif polarity < -0.05:
        label = "negative"
    else:
        label = "neutral"
    return {"polarity": polarity, "subjectivity": subjectivity, "label": label}


# ── FinBERT Sentiment ──────────────────────────────────────────────────────────

def finbert_sentiment(text: str) -> Dict:
    """
    Score text with FinBERT (ProsusAI/finbert).
    Labels: positive, negative, neutral (trained on financial phrases)

    Args:
        text: input headline string
    Returns:
        dict with 'label', 'positive_prob', 'negative_prob', 'neutral_prob', 'confidence'
    """
    if not FINBERT_AVAILABLE:
        return {
            "label": "neutral",
            "positive_prob": 0.33,
            "negative_prob": 0.33,
            "neutral_prob": 0.34,
            "confidence": 0.34,
        }
    try:
        import torch
        inputs = _finbert_tokenizer(text, return_tensors="pt",
                                    truncation=True, max_length=512)
        with torch.no_grad():
            logits = _finbert_model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).squeeze().tolist()
        # FinBERT label order: positive(0), negative(1), neutral(2)
        labels = ["positive", "negative", "neutral"]
        idx = int(np.argmax(probs))
        return {
            "label": labels[idx],
            "positive_prob": probs[0],
            "negative_prob": probs[1],
            "neutral_prob": probs[2],
            "confidence": probs[idx],
        }
    except Exception as e:
        return {
            "label": "neutral",
            "positive_prob": 0.33,
            "negative_prob": 0.33,
            "neutral_prob": 0.34,
            "confidence": 0.34,
        }


# ── Ensemble Sentiment ─────────────────────────────────────────────────────────

def ensemble_sentiment(text: str, use_finbert: bool = False) -> Dict:
    """
    Combine VADER + TextBlob (+ optionally FinBERT) into one consensus score.

    Strategy:
      - Average the numeric scores
      - Take majority vote for the label
      - Compute overall confidence from agreement fraction

    Args:
        text: financial headline
        use_finbert: if True and FinBERT is loaded, include it in ensemble
    Returns:
        dict with 'label', 'score', 'confidence', 'method_scores'
    """
    results = {}
    labels = []

    # VADER score
    v = vader_sentiment(text)
    results["vader"] = v
    labels.append(v["label"])

    # TextBlob score
    tb = textblob_sentiment(text)
    results["textblob"] = tb
    labels.append(tb["label"])

    # FinBERT score (optional)
    if use_finbert and FINBERT_AVAILABLE:
        fb = finbert_sentiment(text)
        results["finbert"] = fb
        labels.append(fb["label"])

    # Majority vote for final label
    from collections import Counter
    vote = Counter(labels)
    final_label = vote.most_common(1)[0][0]
    confidence = vote[final_label] / len(labels)

    # Unified numeric score (positive = +1, neutral = 0, negative = -1)
    label_to_score = {"positive": 1, "neutral": 0, "negative": -1}
    avg_score = np.mean([label_to_score[l] for l in labels])

    return {
        "label": final_label,
        "score": float(avg_score),
        "confidence": float(confidence),
        "method_scores": results,
    }


# ── Batch Processing ───────────────────────────────────────────────────────────

def analyze_dataframe(df: pd.DataFrame,
                       text_col: str = "headline",
                       use_finbert: bool = False) -> pd.DataFrame:
    """
    Run full sentiment analysis on every row in a DataFrame.

    Creates columns:
      - vader_compound
      - vader_label
      - textblob_polarity
      - textblob_label
      - ensemble_label
      - ensemble_score
      - ensemble_confidence

    Args:
        df: DataFrame with text column
        text_col: column name containing headlines
        use_finbert: include FinBERT in ensemble (slower but more accurate)
    Returns:
        enriched DataFrame
    """
    df = df.copy()
    results = df[text_col].apply(
        lambda txt: ensemble_sentiment(str(txt), use_finbert=use_finbert)
    )
    df["vader_compound"] = results.apply(
        lambda r: r["method_scores"].get("vader", {}).get("compound", 0.0))
    df["vader_label"] = results.apply(
        lambda r: r["method_scores"].get("vader", {}).get("label", "neutral"))
    df["textblob_polarity"] = results.apply(
        lambda r: r["method_scores"].get("textblob", {}).get("polarity", 0.0))
    df["textblob_label"] = results.apply(
        lambda r: r["method_scores"].get("textblob", {}).get("label", "neutral"))
    df["ensemble_label"] = results.apply(lambda r: r["label"])
    df["ensemble_score"] = results.apply(lambda r: r["score"])
    df["ensemble_confidence"] = results.apply(lambda r: r["confidence"])
    return df


def sentiment_to_numeric(label: str) -> int:
    """Convert string label to integer for ML models. positive=1, neutral=0, negative=-1."""
    mapping = {"positive": 1, "neutral": 0, "negative": -1}
    return mapping.get(str(label).lower(), 0)


def sentiment_to_binary(label: str) -> int:
    """Convert string label to binary for up/down classification. positive=1, else=0."""
    return 1 if str(label).lower() == "positive" else 0
