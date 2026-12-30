# Voice Recognition & Multi-Speaker Detection

Full-stack **Speaker Diarization + Voiceprint Identification** platform built with **Next.js 15**, **React 19**, **TypeScript 5**, **FastAPI**, **PostgreSQL**, **pyannote.audio (`speaker-diarization-community-1`)**, and **SpeechBrain (`ECAPA-TDNN`)**.

## Architecture

1. **Audio Preprocessing (`ffmpeg`)** — Converts any uploaded or browser-recorded clip (WAV/MP3/WebM/M4A) to mono 16 kHz PCM16 WAV and RMS-normalizes volume.
2. **Multi-Voice Segmentation (`pyannote/speaker-diarization-community-1`)** — Detects speech turns, speaker changes, and overlapping speech (`speaker_diarization`) plus non-overlapping turns (`exclusive_speaker_diarization`) for clean Whisper alignment.
3. **Embedding Extraction (`speechbrain/spkrec-ecapa-voxceleb`)** — Encodes each clip or speaker segment into a 192-dim L2-normalized vector.
4. **Identity Matching** — Cosine similarity for 1:1 verification (`/verify`) and 1:N identification (`/identify`), tagging voices below threshold as `Unknown Speaker`.
5. **Timeline Aggregation & Optional Whisper** — Flags overlapping turns, merges consecutive same-speaker chunks, summarizes speaking time, and optionally transcribes each segment.

## Quick Start

### 1. Start PostgreSQL
```bash
docker compose up -d
```

### 2. Run Phase 1 ML Prototype (CLI)
```bash
pip install -r ml/requirements.txt
export HF_TOKEN=hf_your_token_here
# Accept model terms at https://huggingface.co/pyannote/speaker-diarization-community-1
python ml/prototype.py \
  --audio samples/meeting.wav \
  --enroll "Sai Kiran=samples/sai_1.wav,samples/sai_2.wav" \
  --threshold 0.70 \
  --transcribe
```

### 3. Run FastAPI Backend
```bash
cd backend
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# Tip: set MOCK_ML=true in .env to test UI/API without downloading PyTorch models
uvicorn app.main:app --reload --port 8000
```

API endpoints:
- `GET /health`
- `GET /speakers` · `DELETE /speakers/{id}`
- `POST /enroll` (multipart: `name`, `files[]`)
- `POST /verify` (multipart: `name`, `file`, optional `threshold`)
- `POST /identify` (multipart: `file`, optional `threshold`)
- `POST /diarize` (multipart: `file`, optional `threshold`, `min_speakers`, `max_speakers`, `transcribe`)

### 4. Run Next.js 15 Frontend
```bash
cd frontend
cp .env.example .env.local
npm install
npm run dev
```
Open `http://localhost:3000` (Analyze & Timeline) and `http://localhost:3000/enroll` (Voice Enrollment).

## Evaluation Metrics (`ml/evaluate.py`)
Run `python ml/evaluate.py` for EER, ROC-AUC, and threshold tuning helpers. Add your measured DER/EER/ROC-AUC numbers comparing clean vs. noisy audio (fan, street, phone replay) here before pushing to GitHub.
