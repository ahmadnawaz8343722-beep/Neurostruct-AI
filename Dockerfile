# Production Dockerfile for NeuroStruct-AI FastAPI Backend on Hugging Face Spaces
# Exposed on port 7860 and runs as non-root UID 1000 per HF Spaces requirements.

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=42 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860

# System libraries required by OpenCV, FAISS, XGBoost, PyTorch, and healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user (UID 1000 required by Hugging Face Spaces)
RUN useradd -m -u 1000 user
USER user

ENV HOME=/home/user \
    PATH="/home/user/.local/bin:${PATH}" \
    HF_HOME=/home/user/.cache/huggingface \
    MPLCONFIGDIR=/home/user/.cache/matplotlib

WORKDIR /home/user/app

# Install CPU-only PyTorch and production dependencies first for better layer caching
COPY --chown=user:user requirements-deploy.txt ./
RUN pip install --user --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements-deploy.txt

# Copy backend code, config, trained models, static web files, and lightweight data assets
COPY --chown=user:user config.yaml ./
COPY --chown=user:user api/ ./api/
COPY --chown=user:user src/ ./src/
COPY --chown=user:user models/ ./models/
COPY --chown=user:user web/ ./web/
COPY --chown=user:user data/ ./data/

# Ensure runtime writable directories exist for uploads, overlays, PDF reports, and RAG index
RUN mkdir -p \
    data/processed/uploads \
    data/processed/overlays \
    data/processed/reports \
    data/processed/ablation \
    data/processed/faiss_index \
    /home/user/.cache/huggingface \
    /home/user/.cache/matplotlib

# Pre-warm SentenceTransformer embedding cache if reachable (gracefully falls back if offline)
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')" || true

# Rebuild FAISS/BM25 index so vectors match the container's embedder and faiss/bm25 versions
RUN if [ -d data/raw/aci_codes ]; then \
      python -m src.nlp_rag.ingest_codes; \
    fi

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=45s --retries=3 \
    CMD curl -fsS http://localhost:7860/health || exit 1

CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
