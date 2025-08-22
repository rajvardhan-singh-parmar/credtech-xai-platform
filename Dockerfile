# Simple Dockerfile for deployment
FROM python:3.11-slim

WORKDIR /app

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl ca-certificates && \
    rm -rf /var/lib/apt/lists/*

# Copy repo
COPY . .

# Install requirements
RUN pip install --no-cache-dir -r requirements.txt && \
    python -c "import nltk; nltk.download('vader_lexicon')"

# Expose Streamlit port
EXPOSE 8501

# Default streamlit config (optional)
ENV STREAMLIT_SERVER_HEADLESS=true
ENV STREAMLIT_SERVER_PORT=8501

CMD [ "streamlit", "run", "streamlit_app.py" ]
