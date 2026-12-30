FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# ffmpeg is required for mono 16kHz audio preprocessing and torchcodec decoding
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Optionally install heavy ML packages at build time when deploying real inference:
# docker build --build-arg INSTALL_ML=true .
ARG INSTALL_ML=false
RUN if [ "$INSTALL_ML" = "true" ]; then \
      pip install --index-url https://download.pytorch.org/whl/cpu torch torchaudio && \
      pip install "pyannote.audio>=4.0.0" "speechbrain>=1.0.0" "openai-whisper>=20231117"; \
    fi

COPY app ./app

EXPOSE 8000

# Railway injects $PORT dynamically
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
