# ==============================================================================
# HQ-MedVision: Quantum-Enhanced Brain Tumor MRI Diagnostic Suite
# Production-ready Dockerfile for Containerized Deployment
# ==============================================================================

FROM python:3.12-slim AS base

# Prevent Python from writing .pyc files and enable unbuffered streaming logs
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# Install minimal OS dependencies needed for PyTorch, OpenCV-headless & Healthchecks
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Create dedicated non-root user for security compliance
RUN useradd -m -u 10001 -s /bin/bash appuser

# Set working directory
WORKDIR /app

# Copy requirements first to leverage Docker layer caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy project source code and assets
COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser scripts/ ./scripts/
COPY --chown=appuser:appuser docs/ ./docs/
COPY --chown=appuser:appuser .streamlit/ ./.streamlit/
COPY --chown=appuser:appuser pyproject.toml ./

# Ensure volume mount directories exist and have proper permissions
RUN mkdir -p /app/checkpoints /app/data/processed /app/data/raw \
    && chown -R appuser:appuser /app

# Copy existing pre-trained model weights if present
COPY --chown=appuser:appuser checkpoints/ ./checkpoints/

# Switch to non-root execution
USER appuser

# Expose Streamlit dashboard port
EXPOSE 8501

# Healthcheck probe to guarantee pod/container readiness
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

# Default entrypoint
ENTRYPOINT ["streamlit", "run", "src/app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
