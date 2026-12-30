# Railway Deployment Guide

Deploy this monorepo as **3 services** inside one Railway project: **PostgreSQL**, **FastAPI Backend**, and **Next.js 15 Frontend**.

## 1. Provision PostgreSQL
1. In your Railway project, click **+ New → Database → Add PostgreSQL**.
2. Railway automatically exposes `DATABASE_URL` inside the project.

## 2. Deploy FastAPI Backend (`backend/`)
1. Click **+ New → GitHub Repo** and select this repository.
2. Open **Settings → Root Directory** and set it to `backend` (Railway automatically detects `backend/Dockerfile` and `backend/railway.toml`).
3. Add these **Variables**:
   - `DATABASE_URL`: `${{Postgres.DATABASE_URL}}`
   - `HF_TOKEN`: your Hugging Face access token (after accepting `pyannote/speaker-diarization-community-1` terms)
   - `SIMILARITY_THRESHOLD`: `0.70`
   - `MOCK_ML`: `true` (for lightweight demo deploy without heavy PyTorch models) or `false` (for real inference)
   - `ENABLE_WHISPER`: `false` (set `true` only with sufficient RAM/CPU)
   - `CORS_ORIGINS`: `https://<your-frontend-domain>.up.railway.app`
4. *(Real ML inference only)* Under **Build Args**, add `INSTALL_ML=true` so Docker installs PyTorch CPU, `pyannote.audio`, `SpeechBrain`, and Whisper.
5. Verify health check at `https://<your-backend-domain>.up.railway.app/health`.

## 3. Deploy Next.js 15 Frontend (`frontend/`)
1. Click **+ New → GitHub Repo** and select this same repository.
2. Open **Settings → Root Directory** and set it to `frontend` (uses `frontend/Dockerfile` and `frontend/railway.toml`).
3. Add these **Variables**:
   - `NEXT_PUBLIC_API_URL`: `https://<your-backend-domain>.up.railway.app` (must be set before build so Next.js bakes it into the client bundle)
   - `DATABASE_URL`: `${{Postgres.DATABASE_URL}}`
4. Deploy and copy your generated frontend domain back into the backend's `CORS_ORIGINS` variable, then redeploy the backend if changed.

## Local Full-Stack Docker Test
```bash
# Quick demo mode (no PyTorch download)
docker compose up --build

# Real ML inference mode
INSTALL_ML=true MOCK_ML=false HF_TOKEN=hf_your_token docker compose up --build
```
