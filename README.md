# Explainable Credit Intelligence Platform (CredTech Hackathon)

**Organizer:** Programming Club, IIT Kanpur • **Powered by:** Deep Root Investments  
**Focus:** Real-time, explainable creditworthiness scoring with structured + unstructured data

## ✨ What this repo delivers
- ✅ **Data pipeline**: market prices (yfinance) + **unstructured news** (RSS) with fallbacks
- ✅ **Deterministic scoring engine** with **feature-level contributions** (transparent & auditable)
- ✅ **Event integration**: rule-based keyword detection + VADER sentiment → risk adjustments
- ✅ **Interactive dashboard**: trends, contributions, events, filters, and alerts (Streamlit)
- ✅ **Deployment-ready**: Dockerfile, single-command run; works offline with sample data
- ✅ **MLOps-ready hooks**: modular code structure for cron/CI automation

> ⚠️ No LLM-based explanations. All explanations are **model-grounded** using deterministic per-feature attributions.

---

## 🧱 Architecture
```
streamlit_app.py        # UI + orchestration
src/
  ingestion/
    structured.py       # yfinance (prices, fallback to sample)
    unstructured.py     # RSS ingestion, sentiment, event extraction
  features/
    feature_engineering.py  # price features, joins, transformations
  scoring/
    scoring_engine.py   # transparent weighted scoring + mapping to rating
  explain/
    rationale.py        # human-readable, model-grounded explanations
  alerts/
    rules.py            # alert generation based on score deltas & events
data/
  sample_prices.csv     # fallback structured data
  sample_news.csv       # fallback unstructured data
.env.example
Dockerfile
requirements.txt
README.md
```

## 🔧 Local setup
```bash
# 1) clone and cd
pip install -r requirements.txt

# 2) (optional) create .env
cp .env.example .env
# edit ISSUERS, NEWS_FEEDS, etc.

# 3) run
python -c "import nltk; nltk.download('vader_lexicon')"
streamlit run streamlit_app.py
```

## 🐳 Docker
```bash
docker build -t credtech-xai .
docker run --rm -p 8501:8501 --env-file .env credtech-xai
```

## 🚀 Deploy (examples)
- **Render/Heroku/Fly.io/VM**: build Docker image, run container
- **Cron for refresh**: hit the app endpoint or run a small scheduled script to pull data and cache

## 📈 Scoring (interpretable by design)
We compute normalized features such as:
- **30D Return**, **7D Return**, **30D Volatility**, **90D Max Drawdown**
- **Price vs 200D SMA (momentum)**
- **News sentiment (last 7–14 days)** and **Event flags** (e.g., “restructuring”, “default”, “downgrade”)

Score = **weighted sum of standardized features** + **event adjustments**.  
Per-feature contributions are shown on the dashboard. Rating buckets map to AAA–D-like grades.

## 📜 Explainability
- Feature contributions (numerical & chart)
- Event-derived reasoning (sentiment + keyword class)
- Plain-language rationale grounded strictly on model inputs/weights

## 🔔 Alerts
- Sudden **score changes**
- **New negative events** with high impact
- **Momentum flips** (price crosses long-term SMA)

## 📂 Deliverables mapping
- **Public URL**: Deploy this Streamlit app
- **Code Repo**: This repository (keep private until deadline)
- **Deck**: Use `notebooks/` or your own slides. Suggested structure included below.
- **Video (5–7 min)**: Walk through pipeline, scoring, dashboard, and trade-offs

## 🧪 Trade-offs
- Deterministic scoring = maximal transparency; quick to audit  
- Can be upgraded to **tree models + SHAP** later; the UI already supports per-feature attribution display

## 🗂️ Suggested deck outline
1. Problem framing & data sources
2. System architecture & pipeline
3. Scoring design & explainability
4. Unstructured event integration
5. Dashboard & user flows
6. Deployment & MLOps
7. Benchmarks & ablations
8. Roadmap

---

© 2025 EdgeX Coders. MIT License.
