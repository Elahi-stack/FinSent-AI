"""
FinSent AI — Financial News Driven Stock Prediction Dashboard
=============================================================
Run with:  streamlit run app.py
"""

import warnings, os, io, sys
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
try:
    from wordcloud import WordCloud
    WORDCLOUD_AVAILABLE = True
except ImportError:
    WORDCLOUD_AVAILABLE = False
import matplotlib.pyplot as plt
from collections import Counter
from datetime import datetime, timedelta

# ── Project utilities ──────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from utils.preprocessing import clean_text, preprocess_dataframe, get_tfidf_features
from utils.sentiment import (vader_sentiment, textblob_sentiment,
                              ensemble_sentiment, analyze_dataframe)
from utils.data_loader import (load_sample_data, fetch_stock_history,
                                compute_company_stats, COMPANY_TICKERS)
from utils.models import BaselineModels, quick_predict_from_sentiment

# ══════════════════════════════════════════════════════════════════════════════
#  PAGE CONFIG & GLOBAL CSS
# ══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="FinSent AI — Stock Prediction",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Space+Grotesk:wght@400;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── Light gradient background ── */
.stApp {
    background: linear-gradient(135deg, #f0f4f8 0%, #e2e8f0 50%, #edf2f7 100%);
    color: #1a202c;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #edf2f7 0%, #e2e8f0 100%) !important;
    border-right: 1px solid rgba(49,130,206,0.15);
}
[data-testid="stSidebar"] .stMarkdown h1,
[data-testid="stSidebar"] .stMarkdown h2,
[data-testid="stSidebar"] .stMarkdown p { color: #2d3748 !important; }

/* ── Metric cards ── */
[data-testid="stMetric"] {
    background: linear-gradient(135deg, rgba(255,255,255,0.8), rgba(237,242,247,0.7));
    border: 1px solid rgba(49,130,206,0.2);
    border-radius: 12px;
    padding: 1rem;
    backdrop-filter: blur(10px);
}
[data-testid="stMetricValue"] { color: #2b6cb0 !important; font-weight: 700 !important; }
[data-testid="stMetricLabel"] { color: #4a5568 !important; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: rgba(237,242,247,0.8);
    border-radius: 10px;
    gap: 4px;
    padding: 4px;
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    color: #4a5568;
    border-radius: 8px;
    font-weight: 500;
    border: none;
    padding: 8px 18px;
    transition: all 0.2s;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #3182ce, #2b6cb0) !important;
    color: #fff !important;
    box-shadow: 0 2px 8px rgba(43,108,176,0.4);
}

/* ── Input widgets ── */
.stSelectbox > div > div, .stMultiSelect > div > div,
.stTextInput > div > div { background: rgba(255,255,255,0.7) !important; border: 1px solid rgba(49,130,206,0.3) !important; border-radius: 8px !important; color: #1a202c !important; }
.stTextArea textarea { background: rgba(255,255,255,0.7) !important; border: 1px solid rgba(49,130,206,0.3) !important; color: #1a202c !important; border-radius: 8px !important; }

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #2b6cb0, #2c5282);
    color: white; border: none; border-radius: 10px;
    padding: 0.55rem 1.5rem; font-weight: 600;
    transition: all 0.25s; box-shadow: 0 4px 12px rgba(43,108,176,0.3);
}
.stButton > button:hover {
    background: linear-gradient(135deg, #3182ce, #2b6cb0);
    transform: translateY(-1px); box-shadow: 0 6px 18px rgba(43,108,176,0.5);
}

/* ── Data frames ── */
[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }

/* ── Expanders ── */
.streamlit-expanderHeader {
    background: rgba(237,242,247,0.8) !important;
    border-radius: 8px !important; color: #2b6cb0 !important;
}

/* ── Alerts ── */
.stSuccess { background: rgba(198,246,213,0.5) !important; border-left: 4px solid #48bb78 !important; color: #22543d !important; }
.stInfo    { background: rgba(190,227,248,0.5) !important; border-left: 4px solid #3182ce !important; color: #2a4365 !important; }
.stWarning { background: rgba(254,235,200,0.5) !important; border-left: 4px solid #dd6b20 !important; color: #7b341e !important; }

/* ── Hero header ── */
.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.6rem; font-weight: 700;
    color: #000000;
    text-align: center;
    letter-spacing: -0.5px; margin-bottom: 0.2rem;
}
.hero-sub {
    text-align: center; color: #4a5568; font-size: 1rem;
    margin-bottom: 1.5rem;
}
.card {
    background: linear-gradient(135deg, rgba(255,255,255,0.8), rgba(237,242,247,0.7));
    border: 1px solid rgba(49,130,206,0.15); border-radius: 14px;
    padding: 1.2rem 1.5rem; margin-bottom: 1rem; backdrop-filter: blur(8px);
}
.badge-pos { background: rgba(198,246,213,0.5); color: #2f855a; padding: 2px 10px; border-radius: 20px; font-size: 0.8rem; font-weight: 600; }
.badge-neg { background: rgba(254,215,215,0.5); color: #c53030; padding: 2px 10px; border-radius: 20px; font-size: 0.8rem; font-weight: 600; }
.badge-neu { background: rgba(254,235,200,0.5); color: #c05621; padding: 2px 10px; border-radius: 20px; font-size: 0.8rem; font-weight: 600; }
div[data-testid="stHorizontalBlock"] { gap: 1rem; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
#  PLOTLY THEME
# ══════════════════════════════════════════════════════════════════════════════

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(255,255,255,0)",
    plot_bgcolor="rgba(255,255,255,0)",
    font=dict(family="Inter", color="#1a202c"),
    xaxis=dict(gridcolor="rgba(0,0,0,0.08)", showline=False, zeroline=False),
    yaxis=dict(gridcolor="rgba(0,0,0,0.08)", showline=False, zeroline=False),
    margin=dict(l=20, r=20, t=40, b=20),
    legend=dict(bgcolor="rgba(255,255,255,0.7)", bordercolor="rgba(0,0,0,0.1)", borderwidth=1),
)
COLOURS = ["#63b3ed","#68d391","#fc8181","#f6ad55","#b794f4","#76e4f7","#f687b3","#fbd38d"]

# ══════════════════════════════════════════════════════════════════════════════
#  CACHED DATA LOADERS
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False)
def cached_load_data(companies_tuple):
    companies = list(companies_tuple) if companies_tuple else None
    df = load_sample_data(companies)
    df = preprocess_dataframe(df, "headline")
    df = analyze_dataframe(df, "headline")
    return df

@st.cache_data(show_spinner=False)
def cached_stock_history(ticker: str):
    return fetch_stock_history(ticker, period="6mo")

@st.cache_resource(show_spinner=False)
def cached_train_models(features_hash: str, X_bytes: bytes, y_bytes: bytes):
    X = np.frombuffer(X_bytes, dtype=np.float32).reshape(-1, int(features_hash.split("|")[0]))
    y = np.frombuffer(y_bytes, dtype=np.int32)
    bm = BaselineModels()
    bm.train(X, y)
    return bm

# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding:1rem 0 0.5rem'>
      <span style='font-size:2.5rem'>📈</span>
      <div style='font-family:Space Grotesk;font-size:1.3rem;font-weight:700;color:#2b6cb0'>FinSent AI</div>
      <div style='color:#4a5568;font-size:0.78rem'>Financial Sentiment + Stock Prediction</div>
    </div>
    <hr style='border-color:rgba(49,130,206,0.15);margin:0.8rem 0'>
    """, unsafe_allow_html=True)

    ALL_COMPANIES = list(COMPANY_TICKERS.keys())
    selected_companies = st.multiselect(
        "🏢 Select Companies",
        options=ALL_COMPANIES,
        default=["Apple", "Microsoft", "Tesla", "Google", "Amazon"],
        help="Choose one or more companies for analysis"
    )
    if not selected_companies:
        selected_companies = ALL_COMPANIES[:5]

    st.markdown("---")
    st.markdown("**⚙️ Model Settings**")
    ml_model_choice = st.selectbox(
        "ML Model",
        ["Logistic Regression", "Random Forest", "Gradient Boosting"],
        index=1
    )
    dl_model_choice = st.selectbox("DL Model", ["LSTM", "GRU", "CNN"], index=0)
    use_finbert = st.checkbox("Use FinBERT (slower, more accurate)", value=False,
                               help="Requires internet + ~500MB download on first use")

    st.markdown("---")
    st.markdown("**📅 Date Range**")
    date_period = st.selectbox("Price History Period",
                                ["1mo","3mo","6mo","1y","2y"], index=2)

    st.markdown("---")
    st.markdown("""
    <div style='color:#4a5568;font-size:0.75rem;text-align:center'>
      FinSent AI v2.0 · Built with Streamlit<br>
      Data: Sample + yfinance
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
#  LOAD & PROCESS DATA
# ══════════════════════════════════════════════════════════════════════════════

with st.spinner("Loading and processing financial data…"):
    df = cached_load_data(tuple(sorted(selected_companies)))
    df_filtered = df[df["company"].isin(selected_companies)].copy()
    company_stats = compute_company_stats(df_filtered)

# ══════════════════════════════════════════════════════════════════════════════
#  HERO HEADER
# ══════════════════════════════════════════════════════════════════════════════

st.markdown('<div class="hero-title">📈 FinSent AI</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Financial News · Sentiment Analysis · Stock Movement Prediction</div>',
            unsafe_allow_html=True)

# ── KPI row ────────────────────────────────────────────────────────────────────
k1, k2, k3, k4, k5 = st.columns(5)
total_news = len(df_filtered)
pos_pct    = (df_filtered["sentiment_label"] == "positive").mean() * 100
neg_pct    = (df_filtered["sentiment_label"] == "negative").mean() * 100
avg_conf   = df_filtered["ensemble_confidence"].mean() * 100
up_pct     = (df_filtered["stock_movement"] == "up").mean() * 100

k1.metric("📰 Total Headlines",   f"{total_news:,}")
k2.metric("😊 Positive News",     f"{pos_pct:.1f}%")
k3.metric("😟 Negative News",     f"{neg_pct:.1f}%")
k4.metric("🎯 Avg Confidence",    f"{avg_conf:.1f}%")
k5.metric("📈 Up Movements",      f"{up_pct:.1f}%")

st.markdown("<br>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
#  MAIN TABS
# ══════════════════════════════════════════════════════════════════════════════

tabs = st.tabs([
    "🔍 Live Analyser",
    "📊 Sentiment Dashboard",
    "📈 Stock Charts",
    "🤖 Model Arena",
    "🌐 Word Cloud",
    "📥 Export Data",
])

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — LIVE HEADLINE ANALYSER
# ─────────────────────────────────────────────────────────────────────────────
with tabs[0]:
    st.markdown("### 🔍 Live Headline Sentiment Analyser")
    st.info("Paste any financial headline below and get an instant sentiment score + stock direction prediction.")

    col_in, col_sel = st.columns([3, 1])
    with col_in:
        user_headline = st.text_area(
            "📰 Enter a financial headline",
            placeholder="e.g. Apple reports record quarterly revenue, beating analyst estimates by 15%",
            height=100
        )
    with col_sel:
        company_for_pred = st.selectbox("🏢 Company context", selected_companies)
        st.markdown("<br>", unsafe_allow_html=True)
        analyse_btn = st.button("🚀 Analyse Headline", use_container_width=True)

    if analyse_btn and user_headline.strip():
        with st.spinner("Running sentiment models…"):
            vader  = vader_sentiment(user_headline)
            textbl = textblob_sentiment(user_headline)
            ens    = ensemble_sentiment(user_headline, use_finbert=use_finbert)
            pred   = quick_predict_from_sentiment(
                ens["score"], ens["confidence"]
            )

        st.markdown("<br>", unsafe_allow_html=True)
        r1, r2, r3, r4 = st.columns(4)

        label_html = {
            "positive": '<span class="badge-pos">POSITIVE</span>',
            "negative": '<span class="badge-neg">NEGATIVE</span>',
            "neutral":  '<span class="badge-neu">NEUTRAL</span>',
        }

        r1.markdown(f"""<div class='card'>
            <div style='color:#4a5568;font-size:0.8rem'>VADER Score</div>
            <div style='font-size:1.8rem;font-weight:700;color:#2b6cb0'>{vader['compound']:.3f}</div>
            {label_html.get(vader['label'],'')}</div>""", unsafe_allow_html=True)

        r2.markdown(f"""<div class='card'>
            <div style='color:#4a5568;font-size:0.8rem'>TextBlob Polarity</div>
            <div style='font-size:1.8rem;font-weight:700;color:#2f855a'>{textbl['polarity']:.3f}</div>
            {label_html.get(textbl['label'],'')}</div>""", unsafe_allow_html=True)

        r3.markdown(f"""<div class='card'>
            <div style='color:#4a5568;font-size:0.8rem'>Ensemble Score</div>
            <div style='font-size:1.8rem;font-weight:700;color:#c05621'>{ens['score']:.3f}</div>
            {label_html.get(ens['label'],'')}</div>""", unsafe_allow_html=True)

        dir_col = "#2f855a" if "UP" in pred["direction"] else "#c53030"
        r4.markdown(f"""<div class='card'>
            <div style='color:#4a5568;font-size:0.8rem'>Stock Prediction</div>
            <div style='font-size:1.6rem;font-weight:700;color:{dir_col}'>{pred['direction']}</div>
            <div style='color:#4a5568;font-size:0.85rem'>↑ {pred['probability_up']}% | ↓ {pred['probability_down']}%</div>
        </div>""", unsafe_allow_html=True)

        # Gauge chart for probability
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=pred["probability_up"],
            title={"text": "Probability of Stock Going UP (%)", "font": {"color": "#1a202c"}},
            delta={"reference": 50},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#a0aec0"},
                "bar": {"color": "#3182ce"},
                "bgcolor": "rgba(226,232,240,0.5)",
                "steps": [
                    {"range": [0, 40],   "color": "rgba(252,129,129,0.5)"},
                    {"range": [40, 60],  "color": "rgba(246,173,85,0.4)"},
                    {"range": [60, 100], "color": "rgba(72,187,120,0.5)"},
                ],
                "threshold": {"line": {"color": "#2b6cb0", "width": 3},
                              "value": pred["probability_up"]},
            }
        ))
        fig_gauge.update_layout(**PLOTLY_LAYOUT, height=300)
        st.plotly_chart(fig_gauge, use_container_width=True)

        # Cleaned tokens
        with st.expander("🔤 Preprocessing Details"):
            cleaned = clean_text(user_headline)
            st.markdown(f"**Cleaned text:** `{cleaned}`")
            tokens = clean_text(user_headline, return_tokens=True)
            st.markdown(f"**Tokens ({len(tokens)}):** {', '.join(tokens)}")

    elif analyse_btn:
        st.warning("Please enter a headline first.")

# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — SENTIMENT DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────
with tabs[1]:
    st.markdown("### 📊 Sentiment Analysis Dashboard")

    # Sentiment distribution per company (grouped bar)
    chart_data = []
    for _, row in company_stats.iterrows():
        for s, col in [("Positive","pct_positive"),("Negative","pct_negative"),("Neutral","pct_neutral")]:
            chart_data.append({"Company": row["company"], "Sentiment": s, "Percentage": row[col]})
    chart_df = pd.DataFrame(chart_data)

    colour_map = {"Positive":"#68d391","Negative":"#fc8181","Neutral":"#f6ad55"}
    fig_bar = px.bar(
        chart_df, x="Company", y="Percentage", color="Sentiment",
        barmode="group", color_discrete_map=colour_map,
        title="Sentiment Distribution per Company (%)"
    )
    fig_bar.update_layout(**PLOTLY_LAYOUT, height=380)
    st.plotly_chart(fig_bar, use_container_width=True)

    col_left, col_right = st.columns(2)

    # Pie charts per company
    with col_left:
        pie_company = st.selectbox("Company for pie chart", selected_companies, key="pie_sel")
        sub = df_filtered[df_filtered["company"] == pie_company]
        cnt = sub["sentiment_label"].value_counts()
        fig_pie = px.pie(
            values=cnt.values, names=cnt.index,
            color=cnt.index, color_discrete_map=colour_map,
            title=f"{pie_company} — Sentiment Breakdown",
            hole=0.4,
        )
        fig_pie.update_layout(**PLOTLY_LAYOUT, height=340)
        st.plotly_chart(fig_pie, use_container_width=True)

    # Sentiment score timeline
    with col_right:
        tl_company = st.selectbox("Company for timeline", selected_companies, key="tl_sel")
        sub_tl = df_filtered[df_filtered["company"] == tl_company].copy()
        sub_tl = sub_tl.sort_values("date")
        fig_line = go.Figure()
        fig_line.add_trace(go.Scatter(
            x=sub_tl["date"], y=sub_tl["vader_compound"],
            name="VADER", line=dict(color="#63b3ed", width=2),
            mode="lines+markers", marker=dict(size=5)
        ))
        fig_line.add_trace(go.Scatter(
            x=sub_tl["date"], y=sub_tl["ensemble_score"],
            name="Ensemble", line=dict(color="#f6ad55", width=2, dash="dot"),
            mode="lines+markers", marker=dict(size=5)
        ))
        fig_line.add_hline(y=0, line_dash="solid",
                            line_color="rgba(255,255,255,0.15)", line_width=1)
        fig_line.update_layout(**PLOTLY_LAYOUT, height=340,
                                title=f"{tl_company} — Sentiment Score Over Time",
                                yaxis_title="Sentiment Score")
        st.plotly_chart(fig_line, use_container_width=True)

    # Company metrics table
    st.markdown("#### 📋 Company Statistics")
    display_stats = company_stats[["company","total_news","pct_positive","pct_negative",
                                    "avg_return_pct","up_moves","down_moves"]].copy()
    display_stats.columns = ["Company","Headlines","Positive %","Negative %",
                              "Avg Return %","Up Days","Down Days"]
    st.dataframe(display_stats.style
                 .background_gradient(subset=["Positive %"], cmap="Greens")
                 .background_gradient(subset=["Negative %"], cmap="Reds")
                 .format({"Positive %":"{:.1f}","Negative %":"{:.1f}","Avg Return %":"{:.3f}"}),
                 use_container_width=True, hide_index=True)

    # Ensemble confidence heatmap
    st.markdown("#### 🌡️ Sentiment Confidence Heatmap")
    pivot = df_filtered.pivot_table(
        index="company", columns="sentiment_label",
        values="ensemble_confidence", aggfunc="mean"
    ).fillna(0)
    fig_heat = px.imshow(
        pivot, color_continuous_scale="Blues", aspect="auto",
        title="Average Ensemble Confidence by Company × Sentiment",
        text_auto=".2f"
    )
    fig_heat.update_layout(**PLOTLY_LAYOUT, height=300)
    st.plotly_chart(fig_heat, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — STOCK CHARTS
# ─────────────────────────────────────────────────────────────────────────────
with tabs[2]:
    st.markdown("### 📈 Stock Price Charts")
    st.info("Charts use yfinance live data. A synthetic fallback activates if offline.")

    chart_companies = st.multiselect(
        "Select companies to chart",
        selected_companies, default=selected_companies[:3], key="stock_chart_sel"
    )

    if chart_companies:
        # Price comparison (normalised to 100)
        fig_price = go.Figure()
        for i, company in enumerate(chart_companies):
            ticker = COMPANY_TICKERS.get(company, company)
            with st.spinner(f"Loading {ticker}…"):
                hist = cached_stock_history(ticker)
            norm = hist["Close"] / hist["Close"].iloc[0] * 100
            fig_price.add_trace(go.Scatter(
                x=hist.index, y=norm,
                name=company, line=dict(color=COLOURS[i % len(COLOURS)], width=2),
                mode="lines", hovertemplate=f"{company}: %{{y:.2f}}<extra></extra>"
            ))
        fig_price.add_hline(y=100, line_dash="dot",
                             line_color="rgba(255,255,255,0.2)")
        fig_price.update_layout(**PLOTLY_LAYOUT, height=400,
                                 title="Normalised Price Performance (Base = 100)",
                                 yaxis_title="Indexed Price")
        st.plotly_chart(fig_price, use_container_width=True)

        # Candlestick for selected company
        st.markdown("#### 🕯️ Candlestick Chart")
        candle_company = st.selectbox("Company for candlestick",
                                       chart_companies, key="candle_sel")
        ticker_c = COMPANY_TICKERS.get(candle_company, candle_company)
        hist_c   = cached_stock_history(ticker_c)

        fig_candle = make_subplots(rows=2, cols=1, shared_xaxes=True,
                                    row_heights=[0.7, 0.3], vertical_spacing=0.03)
        fig_candle.add_trace(go.Candlestick(
            x=hist_c.index, open=hist_c["Open"], high=hist_c["High"],
            low=hist_c["Low"], close=hist_c["Close"],
            name=candle_company,
            increasing_line_color="#68d391", decreasing_line_color="#fc8181",
        ), row=1, col=1)
        fig_candle.add_trace(go.Scatter(
            x=hist_c.index, y=hist_c["price_ma5"],
            name="MA5", line=dict(color="#f6ad55", width=1.5)
        ), row=1, col=1)
        fig_candle.add_trace(go.Scatter(
            x=hist_c.index, y=hist_c["price_ma20"],
            name="MA20", line=dict(color="#b794f4", width=1.5, dash="dot")
        ), row=1, col=1)
        bar_colors = ["#68d391" if v >= 0 else "#fc8181"
                       for v in hist_c["returns"]]
        fig_candle.add_trace(go.Bar(
            x=hist_c.index, y=hist_c["Volume"],
            name="Volume", marker_color=bar_colors, opacity=0.6
        ), row=2, col=1)
        fig_candle.update_layout(**PLOTLY_LAYOUT, height=550,
                                  title=f"{candle_company} ({ticker_c}) — {date_period} Price History",
                                  xaxis_rangeslider_visible=False, showlegend=True)
        st.plotly_chart(fig_candle, use_container_width=True)

        # Volatility comparison
        st.markdown("#### 📉 Volatility Comparison")
        fig_vol = go.Figure()
        for i, company in enumerate(chart_companies):
            ticker = COMPANY_TICKERS.get(company, company)
            hist   = cached_stock_history(ticker)
            fig_vol.add_trace(go.Box(
                y=hist["volatility"], name=company,
                marker_color=COLOURS[i % len(COLOURS)],
                boxmean=True,
            ))
        fig_vol.update_layout(**PLOTLY_LAYOUT, height=360,
                               title="Daily Volatility Distribution (%)",
                               yaxis_title="Volatility %")
        st.plotly_chart(fig_vol, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 4 — MODEL ARENA
# ─────────────────────────────────────────────────────────────────────────────
with tabs[3]:
    st.markdown("### 🤖 Model Training & Evaluation Arena")
    st.info("Train ML models on the loaded data and compare their performance metrics.")

    col_trn, col_info = st.columns([1, 2])
    with col_trn:
        st.markdown("**Training Configuration**")
        test_size   = st.slider("Test split %", 10, 40, 20) / 100
        train_btn   = st.button("🏋️ Train All ML Models", use_container_width=True)

    with col_info:
        st.markdown("**Features used for training:**")
        st.markdown("""
        - VADER compound score
        - TextBlob polarity
        - Ensemble sentiment score
        - Ensemble confidence
        - Price volatility %
        - Return % (open → close)
        - Headline token count
        """)

    if train_btn:
        from utils.data_loader import build_feature_matrix
        from sklearn.model_selection import train_test_split

        with st.spinner("Training models… this may take ~30 seconds"):
            X, y, feat_cols = build_feature_matrix(df_filtered)
            if len(X) < 10:
                st.error("Not enough data to train. Select more companies.")
            else:
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=42, stratify=y
                )
                bm = BaselineModels()
                bm.train(X_train, y_train)
                eval_results = bm.evaluate(X_test, y_test)
                st.session_state["eval_results"] = eval_results
                st.session_state["bm"]           = bm
                st.session_state["feat_cols"]    = feat_cols
                st.session_state["X_test"]       = X_test
                st.session_state["y_test"]       = y_test
                st.success("✅ All models trained successfully!")

    if "eval_results" in st.session_state:
        results    = st.session_state["eval_results"]
        feat_cols  = st.session_state["feat_cols"]
        bm         = st.session_state["bm"]

        # Metrics comparison table
        st.markdown("#### 📊 Performance Metrics Comparison")
        metrics_rows = []
        for model_name, m in results.items():
            metrics_rows.append({
                "Model":     model_name,
                "Accuracy":  f"{m['accuracy']*100:.1f}%",
                "Precision": f"{m['precision']*100:.1f}%",
                "Recall":    f"{m['recall']*100:.1f}%",
                "F1 Score":  f"{m['f1']*100:.1f}%",
                "ROC-AUC":   f"{m['roc_auc']:.3f}",
            })
        metrics_df = pd.DataFrame(metrics_rows)
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)

        # ROC curves
        st.markdown("#### 📈 ROC Curves")
        fig_roc = go.Figure()
        for i, (model_name, m) in enumerate(results.items()):
            fig_roc.add_trace(go.Scatter(
                x=m["fpr"], y=m["tpr"],
                name=f"{model_name} (AUC={m['roc_auc']:.3f})",
                line=dict(color=COLOURS[i], width=2)
            ))
        fig_roc.add_trace(go.Scatter(
            x=[0,1], y=[0,1], mode="lines",
            line=dict(color="gray", dash="dash", width=1), name="Random"
        ))
        fig_roc.update_layout(**PLOTLY_LAYOUT, height=400,
                               title="ROC Curves — All Models",
                               xaxis_title="False Positive Rate",
                               yaxis_title="True Positive Rate")
        st.plotly_chart(fig_roc, use_container_width=True)

        # Confusion matrix side by side
        st.markdown("#### 🔲 Confusion Matrices")
        model_names = list(results.keys())
        ncols = min(len(model_names), 2)
        cm_cols = st.columns(ncols)
        for i, model_name in enumerate(model_names):
            cm = np.array(results[model_name]["confusion_matrix"])
            fig_cm = px.imshow(
                cm, text_auto=True, aspect="equal",
                x=["Pred Down","Pred Up"], y=["Actual Down","Actual Up"],
                color_continuous_scale="Blues",
                title=model_name,
            )
            fig_cm.update_layout(**PLOTLY_LAYOUT, height=280,
                                  coloraxis_showscale=False)
            cm_cols[i % ncols].plotly_chart(fig_cm, use_container_width=True)

        # Feature importance
        st.markdown("#### 🔑 Feature Importance")
        fi_model = st.selectbox("Select model for feature importance",
                                 [n for n in model_names if n != "Logistic Regression"])
        if fi_model:
            fi_df = bm.get_feature_importance(fi_model, feat_cols)
            fig_fi = px.bar(
                fi_df, x="importance", y="feature", orientation="h",
                color="importance", color_continuous_scale="Blues",
                title=f"{fi_model} — Feature Importances"
            )
            fig_fi.update_layout(**PLOTLY_LAYOUT, height=300,
                                  coloraxis_showscale=False)
            st.plotly_chart(fig_fi, use_container_width=True)

        # Accuracy bar comparison
        acc_data = {"Model": list(results.keys()),
                     "Accuracy": [m["accuracy"]*100 for m in results.values()]}
        fig_acc = px.bar(acc_data, x="Model", y="Accuracy",
                          color="Accuracy", color_continuous_scale="Blues",
                          title="Model Accuracy Comparison (%)")
        fig_acc.add_hline(y=50, line_dash="dot", line_color="gray",
                           annotation_text="Random Baseline")
        fig_acc.update_layout(**PLOTLY_LAYOUT, height=320,
                               coloraxis_showscale=False)
        st.plotly_chart(fig_acc, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 5 — WORD CLOUD
# ─────────────────────────────────────────────────────────────────────────────
with tabs[4]:
    st.markdown("### 🌐 Word Cloud of Financial Headlines")

    wc_col1, wc_col2 = st.columns([1, 3])
    with wc_col1:
        wc_company  = st.selectbox("Company", ["All"] + selected_companies, key="wc_company")
        wc_sentiment = st.selectbox("Filter by sentiment",
                                     ["All","positive","negative","neutral"], key="wc_sent")
        wc_max_words = st.slider("Max words", 50, 300, 150)
        wc_btn = st.button("🎨 Generate Word Cloud", use_container_width=True)

    with wc_col2:
        if wc_btn:
            mask_df = df_filtered.copy()
            if wc_company != "All":
                mask_df = mask_df[mask_df["company"] == wc_company]
            if wc_sentiment != "All":
                mask_df = mask_df[mask_df["sentiment_label"] == wc_sentiment]

            all_text = " ".join(mask_df["cleaned_text"].dropna().tolist())
            if len(all_text.strip()) < 10:
                st.warning("Not enough text to generate word cloud. Adjust filters.")
            elif not WORDCLOUD_AVAILABLE:
                st.warning("Install `wordcloud` package to enable this feature: `pip install wordcloud`")
                # Fallback: show top keywords as a bar chart instead
                from collections import Counter as _Counter
                _tokens = [t for tlist in mask_df["tokens"].dropna() for t in tlist]
                _freq   = _Counter(_tokens).most_common(wc_max_words)
                if _freq:
                    _w, _c = zip(*_freq[:40])
                    _fig = px.bar(x=list(_c), y=list(_w), orientation="h",
                                  color=list(_c), color_continuous_scale="Blues",
                                  title="Top Keywords (wordcloud package not installed)")
                    _fig.update_layout(**PLOTLY_LAYOUT, height=600,
                                       coloraxis_showscale=False)
                    _fig.update_yaxes(autorange="reversed")
                    st.plotly_chart(_fig, use_container_width=True)
            else:
                wc = WordCloud(
                    width=800, height=400, max_words=wc_max_words,
                    background_color=None, mode="RGBA",
                    colormap="Blues", prefer_horizontal=0.7,
                    collocations=False,
                ).generate(all_text)

                fig_wc, ax = plt.subplots(figsize=(10, 5))
                fig_wc.patch.set_alpha(0)
                ax.imshow(wc, interpolation="bilinear")
                ax.axis("off")
                st.pyplot(fig_wc, use_container_width=True)

    st.markdown("---")
    st.markdown("#### 📊 Top 20 Keywords")
    top_company = st.selectbox("Company", selected_companies, key="top_kw_company")
    kw_df = df_filtered[df_filtered["company"] == top_company].copy()
    all_tokens = [t for tlist in kw_df["tokens"].dropna() for t in tlist]
    freq = Counter(all_tokens).most_common(20)
    if freq:
        words, counts = zip(*freq)
        fig_kw = px.bar(x=list(counts), y=list(words), orientation="h",
                         color=list(counts), color_continuous_scale="Blues",
                         title=f"Top 20 Keywords — {top_company}")
        fig_kw.update_layout(**PLOTLY_LAYOUT, height=480,
                              coloraxis_showscale=False)
        fig_kw.update_yaxes(autorange="reversed")
        st.plotly_chart(fig_kw, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 6 — EXPORT DATA
# ─────────────────────────────────────────────────────────────────────────────
with tabs[5]:
    st.markdown("### 📥 Export & Download")

    col_ex1, col_ex2 = st.columns(2)

    with col_ex1:
        st.markdown("#### Processed News Dataset")
        export_cols = ["date","company","ticker","headline","cleaned_text",
                        "sentiment_label","vader_compound","textblob_polarity",
                        "ensemble_score","ensemble_confidence","stock_movement",
                        "return_pct","volatility"]
        export_df = df_filtered[[c for c in export_cols if c in df_filtered.columns]]
        csv_bytes = export_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Predictions CSV",
            data=csv_bytes,
            file_name=f"finsentai_predictions_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.dataframe(export_df.head(10), use_container_width=True, hide_index=True)

    with col_ex2:
        st.markdown("#### Company Summary Statistics")
        stats_csv = company_stats.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Company Stats CSV",
            data=stats_csv,
            file_name=f"finsentai_company_stats_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.dataframe(company_stats, use_container_width=True, hide_index=True)

        st.markdown("#### Stock Price Data")
        price_company = st.selectbox("Company", selected_companies, key="export_price")
        ticker_exp    = COMPANY_TICKERS.get(price_company, price_company)
        hist_exp      = cached_stock_history(ticker_exp)
        price_csv     = hist_exp.reset_index().to_csv(index=False).encode("utf-8")
        st.download_button(
            f"⬇️ Download {price_company} Price History",
            data=price_csv,
            file_name=f"{ticker_exp}_price_history.csv",
            mime="text/csv",
            use_container_width=True,
        )
