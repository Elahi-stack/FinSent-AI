# FinSent AI — Financial News Driven Stock Prediction

> **End-to-end NLP + ML/DL pipeline** that analyses financial news sentiment and predicts stock price movement direction.

---

## 📁 Project Structure

```
FinSentV2/
├── app.py                        ← Streamlit dashboard (main entry point)
├── requirements.txt              ← All Python dependencies
├── README.md                     ← This file
│
├── data/
│   ├── sample_financial_news.csv ← Bundled demo dataset (5 companies, 80+ rows)
│   └── processed_news.csv        ← Generated after running the notebook
│
├── notebooks/
│   └── FinSentAI.ipynb           ← Full training + evaluation notebook
│
├── utils/
│   ├── __init__.py
│   ├── preprocessing.py          ← Tokenization, stopwords, lemmatization, TF-IDF
│   ├── sentiment.py              ← VADER, TextBlob, FinBERT, Ensemble
│   ├── data_loader.py            ← CSV loader, yfinance integration, feature builder
│   └── models.py                 ← Logistic Regression, RF, XGBoost, LSTM, GRU, CNN
│
├── models/                       ← Saved model files (created after training)
└── .streamlit/
    └── config.toml               ← Dark theme configuration
```

---

## 🚀 Quick Start

### 1. Create & Activate Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

> **Note:** For FinBERT support, a ~500 MB model is downloaded on first use from HuggingFace Hub. Requires internet access.

### 3. Download NLTK Resources (one-time)

```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('punkt_tab')
```

### 4. Run the Streamlit Dashboard

```bash
streamlit run app.py
```

Then open **http://localhost:8501** in your browser.

### 5. Run the Jupyter Notebook

```bash
cd notebooks
jupyter lab FinSentAI.ipynb
# or: jupyter notebook FinSentAI.ipynb
```

---

## 📊 Features

### 🔍 Live Headline Analyser
- Paste any financial headline for instant analysis
- Generates VADER, TextBlob, and Ensemble sentiment scores
- Predicts stock direction (UP / DOWN) with probability gauge

### 📊 Sentiment Dashboard
- Distribution charts per company (grouped bar, pie)
- Sentiment score timeline (VADER & Ensemble)
- Company statistics table with colour-coded metrics
- Sentiment confidence heatmap

### 📈 Stock Charts
- Normalised price comparison across companies
- Candlestick chart with MA5 / MA20 overlays
- Volume bars (green = price up, red = price down)
- Volatility box plots

### 🤖 Model Arena
- Train Logistic Regression, Random Forest, Gradient Boosting, XGBoost
- View accuracy, precision, recall, F1, ROC-AUC side by side
- ROC curves, confusion matrices, and feature importance charts

### 🌐 Word Cloud
- Generate word clouds filtered by company and sentiment
- Top-20 keyword frequency bar charts

### 📥 Export Data
- Download enriched news + predictions as CSV
- Download company statistics as CSV
- Download live stock price history as CSV

---

## 🧠 Models Explained

| Model | Type | Input | Strengths |
|-------|------|-------|-----------|
| Logistic Regression | ML | TF-IDF + numeric | Fast, interpretable |
| Random Forest | ML | Numeric features | Robust, feature importance |
| Gradient Boosting | ML | Numeric features | Strong baseline |
| XGBoost | ML | Numeric features | Usually best on tabular data |
| LSTM (BiDir) | DL | Token sequences | Captures word order & context |
| GRU (BiDir) | DL | Token sequences | Faster than LSTM, similar accuracy |

---

## 📦 Key Dependencies

| Package | Purpose |
|---------|---------|
| `streamlit` | Interactive web dashboard |
| `nltk` | Tokenization, stopwords, lemmatization |
| `vaderSentiment` | Rule-based sentiment scoring |
| `textblob` | Pattern-based sentiment scoring |
| `transformers` | FinBERT (optional, HuggingFace) |
| `scikit-learn` | ML models, TF-IDF, evaluation |
| `xgboost` | Gradient boosted trees |
| `tensorflow` | LSTM / GRU deep learning |
| `yfinance` | Live stock price data |
| `plotly` | Interactive charts |
| `wordcloud` | Word cloud visualizations |

---

## 🔌 Fetching Real News Data

### Option A — News API (recommended)
```python
import requests
url = 'https://newsapi.org/v2/everything'
params = {'q': 'Apple stock', 'apiKey': 'YOUR_KEY', 'language': 'en', 'pageSize': 50}
r = requests.get(url, params=params).json()
headlines = [a['title'] for a in r['articles']]
```

### Option B — RSS Feeds (free)
```python
import feedparser
feed = feedparser.parse('https://feeds.finance.yahoo.com/rss/2.0/headline?s=AAPL')
headlines = [e.title for e in feed.entries]
```

### Option C — Add rows to the sample CSV
Simply add rows to `data/sample_financial_news.csv` following the existing column format.

---

## ⚙️ Configuration

Edit `.streamlit/config.toml` to change the theme colours.  
Edit `utils/data_loader.py → COMPANY_TICKERS` to add more companies.

---

## 📜 License

MIT License — free for personal and educational use.

---

*Built with ❤️ using Streamlit, NLTK, scikit-learn, TensorFlow, and yfinance.*
