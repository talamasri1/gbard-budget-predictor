# Container for the GBARD budget predictor (used for the Hugging Face Spaces cloud deployment, Module 6.8)
FROM python:3.13-slim

# Don't write .pyc files, show logs right away, no Gradio usage data
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GRADIO_ANALYTICS_ENABLED=False

# libgomp is needed by XGBoost
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

# Run as a normal user, not root (safer, and required by Hugging Face Spaces)
RUN useradd -m -u 1000 user
USER user
WORKDIR /home/user/app

# Install the dependencies first, so Docker can reuse this layer when only the code changes
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt
ENV PATH=/home/user/.local/bin:$PATH

# Copy only what the service needs (the saved model, not the raw data)
COPY --chown=user app ./app
COPY --chown=user models ./models

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s CMD curl -f http://localhost:7860/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860", "--proxy-headers", "--forwarded-allow-ips", "*"]
