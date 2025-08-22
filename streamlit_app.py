import os
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import date, timedelta
from dotenv import load_dotenv
import streamlit as st
import nltk

# ----------------------------
# Streamlit Config - MOVED TO THE TOP
# ----------------------------
# This MUST be the first Streamlit command.
st.set_page_config(
    page_title="Explainable Credit Intelligence",
    page_icon="📊",
    layout="wide"
)

# ----------------------------
# Imports from your project (assuming they are in the python path)
# ----------------------------
# These are placeholders since the actual source code isn't provided.
# The app will use dummy functions defined below if imports fail.
try:
    from src.ingestion.structured import get_structured_prices
    from src.ingestion.unstructured import get_unstructured_news
    from src.features.feature_engineering import (
        compute_price_features, aggregate_news, join_features
    )
    from src.scoring.scoring_engine import add_scores
    from src.explain.rationale import build_plain_explanation
    from src.alerts.rules import compute_alerts
except ImportError:
    print("Warning: 'src' modules not found. Using dummy functions for demonstration.")
    # --- Dummy function definitions for standalone execution ---
    def get_structured_prices(issuers, sample_path):
        return pd.read_csv(sample_path, parse_dates=["date"])
    def get_unstructured_news(feeds, issuers, sample_path):
        return pd.read_csv(sample_path)
    def compute_price_features(prices_df):
        prices_df['ret_30d'] = prices_df.groupby('ticker')['close'].pct_change(30)
        prices_df['vol_30d'] = prices_df.groupby('ticker')['close'].pct_change().rolling(30).std()
        return prices_df.fillna(0)
    def aggregate_news(news_df):
        news_df['date'] = pd.to_datetime(news_df['date'])
        agg = news_df.groupby(['date', 'issuer']).agg(
            sentiment_mean=('sentiment', 'mean'),
            event_flags=('events', lambda x: ', '.join(x.dropna().unique()))
        ).reset_index()
        agg.rename(columns={'issuer': 'ticker'}, inplace=True)
        return agg
    def join_features(prices, news):
        return pd.merge(prices, news, on=['date', 'ticker'], how='left')
    def add_scores(df):
        df['score'] = np.random.randint(300, 850, size=len(df))
        df['rating'] = pd.cut(df['score'], bins=[299, 579, 669, 739, 799, 851], labels=['Very Poor', 'Fair', 'Good', 'Very Good', 'Excellent'])
        def create_contribs(row):
            return {
                '30D Return': row['ret_30d'] * 150,
                '30D Volatility': row['vol_30d'] * -200,
                'Sentiment': row.get('sentiment_mean', 0) * 100,
                'Events': len(row.get('event_flags', '').split(',')) * 5
            }
        df['contribs'] = df.apply(create_contribs, axis=1)
        return df
    def build_plain_explanation(contribs, events):
        explanation = "The current credit score is primarily driven by: \n\n"
        pos_contribs = {k: v for k, v in contribs.items() if v > 0}
        neg_contribs = {k: v for k, v in contribs.items() if v < 0}
        if pos_contribs:
            explanation += f"✅ **Positive Factors**: Strong performance in `{', '.join(pos_contribs.keys())}`. \n"
        if neg_contribs:
            explanation += f"❌ **Negative Factors**: Concerns arising from `{', '.join(neg_contribs.keys())}`. \n"
        if events and events != '—':
            explanation += f"\nRecent noteworthy events include: **{events}**."
        return explanation
    def compute_alerts(df):
        alerts = []
        for ticker in df['ticker'].unique():
            subset = df[df['ticker'] == ticker].sort_values('date').tail(10)
            if not subset.empty and subset.iloc[-1]['score'] < 400:
                alerts.append({'date': subset.iloc[-1]['date'], 'issuer': ticker, 'alert': 'Critical Score Drop: Score is below 400.'})
            if not subset.empty and subset.iloc[-1]['vol_30d'] > 0.05:
                 alerts.append({'date': subset.iloc[-1]['date'], 'issuer': ticker, 'alert': 'High Volatility Detected.'})
        return pd.DataFrame(alerts)

# ----------------------------
# NLTK setup
# ----------------------------
@st.cache_resource
def setup_nltk():
    try:
        nltk.data.find('sentiment/vader_lexicon.zip')
    except LookupError:
        nltk.download('vader_lexicon')
setup_nltk()

# ----------------------------
# Helper function to create dummy data if not present
# ----------------------------
def create_dummy_data_if_needed(price_path, news_path, issuers):
    if not os.path.exists("data"):
        os.makedirs("data")
    if not os.path.exists(price_path):
        dates = pd.to_datetime(pd.date_range(end=date.today(), periods=730, freq='D'))
        df_prices = pd.DataFrame()
        for issuer in issuers:
            price_data = np.random.normal(loc=150, scale=20, size=730).cumsum() + 50
            temp_df = pd.DataFrame({'date': dates, 'ticker': issuer, 'close': price_data})
            df_prices = pd.concat([df_prices, temp_df])
        df_prices.to_csv(price_path, index=False)
        print(f"Created dummy price data at {price_path}")

    if not os.path.exists(news_path):
        dates = pd.to_datetime(pd.date_range(end=date.today(), periods=100, freq='D'))
        issuers_with_general = issuers + ['GENERAL']
        df_news = pd.DataFrame({
            'date': np.random.choice(dates, 500),
            'issuer': np.random.choice(issuers_with_general, 500),
            'title': [f"Sample news title {i}" for i in range(500)],
            'sentiment': np.random.uniform(-0.8, 0.8, 500),
            'events': np.random.choice(['Earnings', 'M&A', 'Product Launch', np.nan], 500),
            'link': ['https://www.google.com'] * 500
        })
        df_news.to_csv(news_path, index=False)
        print(f"Created dummy news data at {news_path}")

# ----------------------------
# Load Environment
# ----------------------------
load_dotenv()
ISSUERS = [s.strip() for s in os.getenv("ISSUERS","AAPL,MSFT,TSLA").split(",") if s.strip()]
NEWS_FEEDS = [s.strip() for s in os.getenv("NEWS_FEEDS","https://feeds.reuters.com/reuters/businessNews").split(",") if s.strip()]
SAMPLE_PRICE_CSV = os.path.join("data","sample_prices.csv")
SAMPLE_NEWS_CSV = os.path.join("data","sample_news.csv")

# Create dummy data if sample files don't exist
create_dummy_data_if_needed(SAMPLE_PRICE_CSV, SAMPLE_NEWS_CSV, ISSUERS)


# ----------------------------
# Data Loading with Caching
# ----------------------------
@st.cache_data
def load_data(end_date_str, lookback_days):
    end_date = pd.to_datetime(end_date_str).date()
    start_date = end_date - timedelta(days=int(lookback_days))

    # Ingestion
    prices = get_structured_prices(ISSUERS, SAMPLE_PRICE_CSV)
    prices = prices[(prices["date"].dt.date >= start_date) & (prices["date"].dt.date <= end_date)].copy()

    news = get_unstructured_news(NEWS_FEEDS, ISSUERS, SAMPLE_NEWS_CSV)
    news["date"] = pd.to_datetime(news["date"]).dt.date
    news = news[(news["date"] >= start_date) & (news["date"] <= end_date)].copy()

    # Feature engineering & scoring
    feat_prices = compute_price_features(prices)
    news_agg = aggregate_news(news)
    joined = join_features(feat_prices, news_agg)
    scored = add_scores(joined)
    return scored, news

def main():
    # Custom CSS
    st.markdown("""
    <style>
        .stApp {
            background: #f0f4f8;
        }
        h1, h2, h3 {
            color: #1a1a2e;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 24px;
        }
        .stTabs [data-baseweb="tab"] {
            height: 50px;
            white-space: pre-wrap;
            background-color: transparent;
            border-radius: 4px 4px 0px 0px;
            gap: 1px;
            padding-top: 10px;
            padding-bottom: 10px;
        }
        .stTabs [aria-selected="true"] {
            background-color: #ffffff;
        }
        [data-testid="stMetricValue"] {
            font-size: 2.2rem;
            font-weight: 700;
            color: #0f4c81;
        }
        [data-testid="stMetricLabel"] {
            font-size: 1rem;
            font-weight: 500;
            color: #444;
        }
        [data-testid="stMetricDelta"] {
            font-size: 1rem !important;
        }
        [data-testid="stDataFrame"] {
            border-radius: 12px;
            overflow: hidden;
            border: 1px solid #e0e0e0;
        }
        .st-emotion-cache-1fplaw9 { /* Main container for cards */
            border-radius: 12px;
            border: 1px solid #e0e0e0;
            padding: 20px !important;
            box-shadow: 0 4px 6px rgba(0,0,0,0.04);
            background-color: #ffffff;
        }
    </style>
    """, unsafe_allow_html=True)

    # ----------------------------
    # Header
    # ----------------------------
    st.title("📊 Explainable Credit Intelligence Platform")
    st.caption("🚀 Programming Club, IITK • Powered by Deep Root Investments — Demo by **EdgeX Coders**")

    # ----------------------------
    # Sidebar Controls
    # ----------------------------
    with st.sidebar:
        st.image("https://media.licdn.com/dms/image/D560BAQFm8x--g0Y6Yw/company-logo_200_200/0/1690553754687/programming_club_iitk_logo?e=1751414400&v=beta&t=_bS9eQ-uY4k9yU_q9f1J8q0j-Yq_K1V2b8qZJ2s9f3w", width=80)
        st.header("⚙️ Controls")
        issuer = st.selectbox("🏢 Select Issuer", ISSUERS, index=0)
        end_date = st.date_input("📅 End Date", value=date.today())
        days = st.number_input("⏳ Lookback Days", min_value=60, max_value=730, value=220, step=10)

    # ----------------------------
    # Data Loading & Processing
    # ----------------------------
    # Pass string to date_input value to satisfy cache hashing
    scored, news = load_data(end_date.strftime('%Y-%m-%d'), days)

    subset = scored[scored["ticker"] == issuer].sort_values("date").copy()
    if subset.empty:
        st.warning("⚠️ No data available for the selected issuer and timeframe. Please adjust the controls.")
        st.stop()

    latest = subset.iloc[-1]
    # Get previous day's data for delta calculation
    try:
        previous = subset.iloc[-2]
    except IndexError:
        previous = latest # If no previous data, delta is zero

    # ----------------------------
    # KPI Cards
    # ----------------------------
    st.subheader(f"📌 Current Snapshot for {issuer}")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(
            "Credit Score",
            f"{latest['score']:.0f}",
            delta=f"{latest['score'] - previous['score']:.0f} vs yesterday",
            delta_color="normal"
        )
    with col2:
        st.metric("Rating", latest["rating"])
    with col3:
        st.metric(
            "30D Return",
            f"{latest['ret_30d']*100:.1f}%",
             delta=f"{(latest['ret_30d'] - previous['ret_30d'])*100:.2f}%",
        )
    with col4:
        st.metric(
            "30D Volatility",
            f"{latest['vol_30d']*100:.1f}%",
            delta=f"{(latest['vol_30d'] - previous['vol_30d'])*100:.2f}%",
            delta_color="inverse" # Higher volatility is bad
        )

    st.write("") # Spacer

    # ----------------------------
    # Main Content Tabs
    # ----------------------------
    tab1, tab2, tab3 = st.tabs(["📈 Overview", "📊 Feature Deep-Dive", "📰 News & Events"])

    with tab1:
        # --- Combined Score and Sentiment Chart ---
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=subset['date'], y=subset['score'], name='Credit Score',
            line=dict(color='#0f4c81', width=3), mode='lines+markers'
        ))
        fig.add_trace(go.Scatter(
            x=subset['date'], y=subset['sentiment_mean'], name='Sentiment',
            yaxis='y2', line=dict(color='#ff6b6b', width=2, dash='dot')
        ))
        fig.update_layout(
            title=f'Score and Sentiment Trend for {issuer}',
            yaxis=dict(title='Credit Score'),
            yaxis2=dict(title='Sentiment', overlaying='y', side='right', showgrid=False),
            legend=dict(x=0.01, y=0.99)
        )
        st.plotly_chart(fig, use_container_width=True)

        # --- Explanation ---
        st.subheader("📝 Plain-language Explanation")
        with st.container(border=True):
             st.info(build_plain_explanation(latest["contribs"], latest.get("event_flags","")), icon="💡")

    with tab2:
        # --- Feature Contributions ---
        st.subheader(f"Drivers of Latest Score ({latest['date'].date()})")
        contribs = latest["contribs"]
        bar_df = pd.DataFrame({
            "feature": list(contribs.keys()),
            "contribution": list(contribs.values())
        }).sort_values("contribution")
        bar_df['color'] = ['#0f4c81' if x > 0 else '#ff6b6b' for x in bar_df['contribution']]

        fig2 = px.bar(bar_df, x="contribution", y="feature", orientation="h", title="Feature Contributions to Score")
        fig2.update_traces(marker_color=bar_df['color'])
        fig2.update_layout(yaxis=dict(title=""), xaxis=dict(title="Impact on Score"))
        st.plotly_chart(fig2, use_container_width=True)

        with st.expander("Show Raw Contribution Data"):
            st.json(contribs)

    with tab3:
        # --- News & Events ---
        st.subheader("Recent News and Event Flags")
        st.write(f"**Event Flags on {latest['date'].date()}:** `{latest.get('event_flags','—')}`")

        news_for_issuer = news[
            (news["issuer"].isin([issuer,"GENERAL"])) &
            (news["date"] >= (end_date - timedelta(days=30)))
        ].sort_values("date", ascending=False).head(20)

        st.dataframe(
            news_for_issuer,
            column_config={
                "link": st.column_config.LinkColumn("Article Link", display_text="🔗 Read"),
                "sentiment": st.column_config.ProgressColumn(
                    "Sentiment", format="%.2f", min_value=-1, max_value=1,
                ),
            },
            hide_index=True,
            use_container_width=True
        )

    # ----------------------------
    # Alerts
    # ----------------------------
    st.subheader("🚨 System-wide Alerts")
    alerts = compute_alerts(scored)
    if alerts.empty:
        st.success("✅ No system-wide alerts triggered in the selected timeframe.")
    else:
        for index, row in alerts.iterrows():
            st.warning(f"**{row['issuer']}** on {row['date'].date()}: {row['alert']}", icon="⚠️")

    st.caption("💡 Note: Uses bundled sample datasets when live feeds are unavailable.")


if __name__ == "__main__":
    main()