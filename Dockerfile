# TalentAI — API image
FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app

# System deps for spaCy + OCR tooling
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Python deps first (better layer caching)
# Default PyPI torch pulls huge CUDA/nvidia packages; CPU-only wheels are enough for screening
COPY requirements.txt .
RUN pip install --no-cache-dir --timeout 600 --retries 10 torch==2.5.1 \
        --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir --timeout 600 --retries 10 -r requirements.txt \
    && python -m spacy download en_core_web_sm

# App code
COPY . .

# Pre-warm model cache into the image (build arg lets you skip if models are mounted)
ARG PRELOAD_MODELS=false
RUN if [ "$PRELOAD_MODELS" = "true" ]; then \
        python -c "from core.resources import Resources; Resources.preload_all()"; \
    fi

EXPOSE 8000

# Default command — override to "worker" in compose for Celery workers
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
