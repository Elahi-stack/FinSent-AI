"""
FinSent AI - Text Preprocessing Utilities
==========================================
This module handles all NLP preprocessing steps:
  - Tokenization
  - Stopword removal
  - Lemmatization
  - Cleaning / normalization

Beginner Tip:
  Preprocessing converts raw noisy text into clean tokens
  that machine learning models can work with.
"""

import re
import string
import warnings
warnings.filterwarnings("ignore")

import nltk
import pandas as pd
import numpy as np
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# ── Download required NLTK assets (runs once) ─────────────────────────────────
_NLTK_DOWNLOADS = ["punkt", "stopwords", "wordnet", "averaged_perceptron_tagger",
                   "punkt_tab"]

def download_nltk_resources():
    """Download required NLTK corpora silently."""
    for resource in _NLTK_DOWNLOADS:
        try:
            nltk.download(resource, quiet=True)
        except Exception:
            pass

download_nltk_resources()

# ── Constants ──────────────────────────────────────────────────────────────────
STOP_WORDS = set(stopwords.words("english"))

# Financial domain-specific words to KEEP (not remove as stopwords)
FINANCIAL_KEEP_WORDS = {
    "up", "down", "high", "low", "not", "no", "never", "above", "below",
    "more", "less", "increase", "decrease", "rise", "fall", "gain", "loss",
    "bull", "bear", "rally", "crash", "surge", "plunge", "beat", "miss",
}
STOP_WORDS -= FINANCIAL_KEEP_WORDS   # preserve financial signal words

# Lemmatizer instance (shared)
_lemmatizer = WordNetLemmatizer()


# ── Core Preprocessing Functions ───────────────────────────────────────────────

def remove_urls(text: str) -> str:
    """Remove HTTP/HTTPS URLs from text."""
    return re.sub(r"https?://\S+|www\.\S+", "", text)


def remove_html_tags(text: str) -> str:
    """Strip HTML tags like <p>, <br>, etc."""
    return re.sub(r"<[^>]+>", "", text)


def remove_special_characters(text: str) -> str:
    """Remove non-alphabetic characters, keeping spaces."""
    # Keep letters, spaces, and basic punctuation relevant to finance (%, $, +, -)
    text = re.sub(r"[^a-zA-Z0-9\s%\$\+\-]", " ", text)
    return text


def normalize_whitespace(text: str) -> str:
    """Collapse multiple spaces/tabs/newlines into a single space."""
    return re.sub(r"\s+", " ", text).strip()


def to_lowercase(text: str) -> str:
    return text.lower()


def tokenize(text: str) -> list:
    """Split text into word tokens using NLTK."""
    return word_tokenize(text)


def remove_stopwords(tokens: list) -> list:
    """
    Remove common English stopwords while preserving financial signal words.

    Args:
        tokens: list of word strings
    Returns:
        filtered list of tokens
    """
    return [t for t in tokens if t.lower() not in STOP_WORDS]


def lemmatize(tokens: list) -> list:
    """
    Reduce each token to its dictionary root form.
    e.g. 'surging' → 'surge', 'rallied' → 'rally'
    """
    return [_lemmatizer.lemmatize(t) for t in tokens]


def clean_text(text: str, return_tokens: bool = False):
    """
    Full preprocessing pipeline for a single text string.

    Steps:
      1. Lowercase
      2. Remove URLs & HTML
      3. Remove special characters
      4. Normalize whitespace
      5. Tokenize
      6. Remove stopwords
      7. Lemmatize

    Args:
        text: raw headline / article text
        return_tokens: if True returns list of tokens, else joined string
    Returns:
        cleaned string or list of tokens
    """
    if not isinstance(text, str) or len(text.strip()) == 0:
        return [] if return_tokens else ""

    text = to_lowercase(text)
    text = remove_urls(text)
    text = remove_html_tags(text)
    text = remove_special_characters(text)
    text = normalize_whitespace(text)

    tokens = tokenize(text)
    tokens = [t for t in tokens if t.isalpha() or t in {"%", "$"}]  # keep alpha
    tokens = remove_stopwords(tokens)
    tokens = lemmatize(tokens)
    tokens = [t for t in tokens if len(t) > 1]  # drop single chars

    if return_tokens:
        return tokens
    return " ".join(tokens)


def preprocess_dataframe(df: pd.DataFrame,
                          text_col: str = "headline",
                          label_col: str = "sentiment_label") -> pd.DataFrame:
    """
    Apply clean_text to every row of a DataFrame.

    Args:
        df: pandas DataFrame with a text column
        text_col: name of the column containing raw text
        label_col: name of the label column (for verification)
    Returns:
        DataFrame with new column 'cleaned_text' and 'tokens'
    """
    df = df.copy()
    df["cleaned_text"] = df[text_col].apply(clean_text)
    df["tokens"] = df[text_col].apply(lambda x: clean_text(x, return_tokens=True))
    df["token_count"] = df["tokens"].apply(len)
    return df


def build_vocabulary(token_lists: list, min_freq: int = 2) -> dict:
    """
    Build a word → index vocabulary from a list of token lists.

    Args:
        token_lists: list of lists of tokens
        min_freq: minimum frequency to include a word
    Returns:
        dict mapping word to integer index (0=PAD, 1=UNK)
    """
    from collections import Counter
    all_tokens = [t for tokens in token_lists for t in tokens]
    freq = Counter(all_tokens)
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for word, count in freq.most_common():
        if count >= min_freq:
            vocab[word] = len(vocab)
    return vocab


def texts_to_sequences(token_lists: list, vocab: dict, maxlen: int = 50) -> np.ndarray:
    """
    Convert token lists to padded integer sequences for LSTM/GRU input.

    Args:
        token_lists: list of lists of tokens
        vocab: word → index mapping
        maxlen: maximum sequence length (truncate/pad)
    Returns:
        numpy array of shape (n_samples, maxlen)
    """
    sequences = []
    for tokens in token_lists:
        seq = [vocab.get(t, 1) for t in tokens[:maxlen]]   # 1 = <UNK>
        # Pad with zeros on the LEFT (pre-padding, standard for LSTM)
        padded = [0] * (maxlen - len(seq)) + seq
        sequences.append(padded)
    return np.array(sequences, dtype=np.int32)


# ── Feature Engineering ────────────────────────────────────────────────────────

def extract_text_features(df: pd.DataFrame,
                           cleaned_col: str = "cleaned_text") -> pd.DataFrame:
    """
    Add bag-of-words style numeric features from text.

    Features:
      - text_length: character count
      - word_count: word count
      - has_numbers: 1 if headline contains digits
      - exclamation: 1 if contains '!'
      - question: 1 if contains '?'
      - uppercase_ratio: fraction of uppercase letters in original
    """
    df = df.copy()
    df["text_length"] = df[cleaned_col].str.len()
    df["word_count"] = df[cleaned_col].str.split().str.len()
    df["has_numbers"] = df[cleaned_col].str.contains(r"\d", regex=True).astype(int)
    df["exclamation"] = df[cleaned_col].str.contains(r"!", regex=False).astype(int)
    df["question"] = df[cleaned_col].str.contains(r"\?", regex=False).astype(int)
    return df


def get_tfidf_features(train_texts: list, test_texts: list = None,
                        max_features: int = 5000, ngram_range: tuple = (1, 2)):
    """
    Fit TF-IDF vectorizer on train set and transform both splits.

    Args:
        train_texts: list of cleaned strings for training
        test_texts: list of cleaned strings for testing (optional)
        max_features: vocabulary size
        ngram_range: unigrams and bigrams by default
    Returns:
        (train_matrix, test_matrix or None, fitted vectorizer)
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    tfidf = TfidfVectorizer(max_features=max_features,
                            ngram_range=ngram_range,
                            sublinear_tf=True)
    X_train = tfidf.fit_transform(train_texts)
    X_test = tfidf.transform(test_texts) if test_texts is not None else None
    return X_train, X_test, tfidf
