# Use Python 3.10 as the base image
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OLLAMA_API_URL=http://host.docker.internal:11434/api

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    poppler-utils \
    tesseract-ocr \
    tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY setup.py ./
COPY README.md ./

# Install Python dependencies
RUN pip install --upgrade pip && \
    pip install -e . && \
    pip install spacy

# Download spaCy models
RUN python -m spacy download en_core_web_sm && \
    python -m spacy download en_core_sci_md || echo "Warning: en_core_sci_md download failed, using en_core_web_sm as fallback"

# Copy the rest of the application
COPY clinical_rag/ ./clinical_rag/

# Create necessary directories
RUN mkdir -p /app/clinical_rag/data/raw /app/clinical_rag/data/processed /app/clinical_rag/data/vector_db

# Expose ports for API and UI
EXPOSE 8000 8501

# Set entrypoint
ENTRYPOINT ["python", "-m", "clinical_rag.main"]

# Default command
CMD ["--skip-checks"]
