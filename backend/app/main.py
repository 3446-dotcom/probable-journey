"""FastAPI application for Voice Recognition & Multi-Speaker Detection."""

from __future__ import annotations

import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.database import get_db, init_db
from app.models import AnalysisRun, Speaker, VoiceSample
from app.schemas import (
    DiarizeResponse,
    EnrollResponse,
    IdentifyResponse,
    SpeakerOut,
    VerifyResponse,
)
from app.services.audio import preprocess_to_wav16k, slice_wav
from app.services.diarization import get_diarization_service
from app.services.embedding import get_embedding_service
from app.services.matcher import average_voiceprints, cosine_similarity, match_speaker
from app.services.timeline import summarize_timeline
from app.services.transcription import TranscriptionService

settings = get_settings()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="Voice Recognition & Multi-Speaker Detection API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _save_upload(upload: UploadFile, target: Path) -> Path:
    suffix = Path(upload.filename or "audio.wav").suffix or ".wav"
    dest = target.with_suffix(suffix)
    dest.write_bytes(upload.file.read())
    return dest


def _speaker_to_out(speaker: Speaker) -> SpeakerOut:
    return SpeakerOut(
        id=speaker.id,
        name=speaker.name,
        sample_count=speaker.sample_count,
        embedding_dim=len(speaker.embedding),
        created_at=speaker.created_at,
    )


def _load_enrolled(db: Session):
    speakers = db.query(Speaker).all()
    return [(s.id, s.name, np.asarray(s.embedding, dtype=np.float32)) for s in speakers]


@app.get("/health")
def health(cfg: Settings = Depends(get_settings)):
    return {
        "status": "ok",
        "mock_ml": cfg.mock_ml,
        "whisper_enabled": cfg.enable_whisper,
        "similarity_threshold": cfg.similarity_threshold,
    }


@app.get("/speakers", response_model=List[SpeakerOut])
def list_speakers(db: Session = Depends(get_db)):
    speakers = db.query(Speaker).order_by(Speaker.name.asc()).all()
    return [_speaker_to_out(s) for s in speakers]


@app.delete("/speakers/{speaker_id}")
def delete_speaker(speaker_id: str, db: Session = Depends(get_db)):
    speaker = db.query(Speaker).filter(Speaker.id == speaker_id).first()
    if not speaker:
        raise HTTPException(status_code=404, detail="Speaker not found.")
    db.delete(speaker)
    db.commit()
    return {"deleted": True, "speaker_id": speaker_id}


@app.post("/enroll", response_model=EnrollResponse)
def enroll_speaker(
    name: str = Form(...),
    files: List[UploadFile] = File(...),
    db: Session = Depends(get_db),
    cfg: Settings = Depends(get_settings),
):
    clean_name = name.strip()
    if not clean_name:
        raise HTTPException(status_code=400, detail="Speaker name is required.")
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one audio sample.")

    embedder = get_embedding_service(cfg)
    extracted_embs: List[np.ndarray] = []
    sample_names: List[str] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for idx, upload in enumerate(files):
            raw_path = _save_upload(upload, tmp_dir / f"raw_{idx}")
            wav_path = tmp_dir / f"clean_{idx}.wav"
            preprocess_to_wav16k(raw_path, wav_path)
            extracted_embs.append(embedder.extract(wav_path))
            sample_names.append(upload.filename or f"sample_{idx}.wav")

    existing = db.query(Speaker).filter(Speaker.name == clean_name).first()
    if existing:
        prior_embs = [np.asarray(s.embedding, dtype=np.float32) for s in existing.samples]
        all_embs = prior_embs + extracted_embs
        existing.embedding = average_voiceprints(all_embs).tolist()
        existing.sample_count = len(all_embs)
        for fname, emb in zip(sample_names, extracted_embs):
            db.add(VoiceSample(speaker_id=existing.id, filename=fname, embedding=emb.tolist()))
        db.commit()
        db.refresh(existing)
        speaker = existing
        msg = f"Updated voiceprint for {clean_name} with {len(extracted_embs)} new sample(s)."
    else:
        averaged = average_voiceprints(extracted_embs).tolist()
        speaker = Speaker(name=clean_name, embedding=averaged, sample_count=len(extracted_embs))
        db.add(speaker)
        db.flush()
        for fname, emb in zip(sample_names, extracted_embs):
            db.add(VoiceSample(speaker_id=speaker.id, filename=fname, embedding=emb.tolist()))
        db.commit()
        db.refresh(speaker)
        msg = f"Enrolled {clean_name} with {len(extracted_embs)} sample(s)."

    return EnrollResponse(
        speaker=_speaker_to_out(speaker),
        samples_processed=len(extracted_embs),
        message=msg,
    )


@app.post("/verify", response_model=VerifyResponse)
def verify_speaker(
    name: str = Form(...),
    file: UploadFile = File(...),
    threshold: Optional[float] = Form(None),
    db: Session = Depends(get_db),
    cfg: Settings = Depends(get_settings),
):
    speaker = db.query(Speaker).filter(Speaker.name == name.strip()).first()
    if not speaker:
        raise HTTPException(status_code=404, detail=f"Speaker '{name}' is not enrolled.")

    thr = cfg.similarity_threshold if threshold is None else float(threshold)
    embedder = get_embedding_service(cfg)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        raw_path = _save_upload(file, tmp_dir / "probe_raw")
        wav_path = tmp_dir / "probe.wav"
        preprocess_to_wav16k(raw_path, wav_path)
        probe_emb = embedder.extract(wav_path)

    score = round(cosine_similarity(probe_emb, np.asarray(speaker.embedding, dtype=np.float32)), 4)
    return VerifyResponse(
        claimed_speaker=speaker.name,
        matched=score >= thr,
        score=score,
        threshold=thr,
    )


@app.post("/identify", response_model=IdentifyResponse)
def identify_speaker(
    file: UploadFile = File(...),
    threshold: Optional[float] = Form(None),
    db: Session = Depends(get_db),
    cfg: Settings = Depends(get_settings),
):
    thr = cfg.similarity_threshold if threshold is None else float(threshold)
    enrolled = _load_enrolled(db)
    embedder = get_embedding_service(cfg)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        raw_path = _save_upload(file, tmp_dir / "id_raw")
        wav_path = tmp_dir / "id.wav"
        preprocess_to_wav16k(raw_path, wav_path)
        probe_emb = embedder.extract(wav_path)

    spk_id, spk_name, score, candidates = match_speaker(probe_emb, enrolled, thr)
    return IdentifyResponse(
        identified=spk_id is not None,
        speaker_name=spk_name or "Unknown Speaker",
        speaker_id=spk_id,
        score=score,
        threshold=thr,
        top_matches=candidates,
    )


@app.post("/diarize", response_model=DiarizeResponse)
def diarize_audio(
    file: UploadFile = File(...),
    threshold: Optional[float] = Form(None),
    min_speakers: Optional[int] = Form(None),
    max_speakers: Optional[int] = Form(None),
    transcribe: bool = Form(False),
    db: Session = Depends(get_db),
    cfg: Settings = Depends(get_settings),
):
    thr = cfg.similarity_threshold if threshold is None else float(threshold)
    enrolled = _load_enrolled(db)
    embedder = get_embedding_service(cfg)
    diarizer = get_diarization_service(cfg)
    effective_cfg = cfg
    if transcribe and not cfg.enable_whisper:
        effective_cfg = Settings(
            database_url=cfg.database_url,
            hf_token=cfg.hf_token,
            similarity_threshold=cfg.similarity_threshold,
            min_segment_sec=cfg.min_segment_sec,
            mock_ml=cfg.mock_ml,
            enable_whisper=True,
            whisper_model=cfg.whisper_model,
            cors_origins=cfg.cors_origins,
        )
    transcriber = TranscriptionService(effective_cfg)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        raw_path = _save_upload(file, tmp_dir / "diar_raw")
        clean_wav = tmp_dir / "clean.wav"
        duration_sec = preprocess_to_wav16k(raw_path, clean_wav)

        diar_result = diarizer.diarize(
            clean_wav,
            duration_sec=duration_sec,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
        )

        raw_segments: List[dict] = []
        for idx, (start, end, diar_label) in enumerate(diar_result["diarization"]):
            seg_dur = end - start
            spk_id: Optional[str] = None
            spk_name: Optional[str] = None
            confidence = 0.0
            seg_wav: Optional[Path] = None

            if seg_dur >= 0.25:
                seg_wav = slice_wav(clean_wav, start, end, tmp_dir / f"seg_{idx}.wav")

            if enrolled and seg_wav is not None and seg_dur >= cfg.min_segment_sec:
                seg_emb = embedder.extract(seg_wav)
                spk_id, spk_name, confidence, _ = match_speaker(seg_emb, enrolled, thr)

            is_unknown = spk_id is None
            display_name = spk_name if spk_name else f"Unknown Speaker ({diar_label})"
            text = (
                transcriber.transcribe_segment(seg_wav)
                if (effective_cfg.enable_whisper and seg_wav is not None and seg_dur >= 0.35)
                else None
            )

            raw_segments.append(
                {
                    "start": start,
                    "end": end,
                    "duration": round(seg_dur, 3),
                    "diar_label": diar_label,
                    "speaker": display_name,
                    "speaker_id": spk_id,
                    "confidence": round(confidence, 4),
                    "is_unknown": is_unknown,
                    "text": text,
                }
            )

    summary = summarize_timeline(raw_segments)
    run = AnalysisRun(
        filename=file.filename or "audio.wav",
        duration_sec=duration_sec,
        speaker_count=int(summary["speaker_count"]),
        overlap_detected=bool(summary["overlap_detected"]),
        segments_json=summary["segments"],
    )
    db.add(run)
    db.commit()
    db.refresh(run)

    return DiarizeResponse(
        analysis_id=run.id,
        filename=run.filename,
        duration_sec=duration_sec,
        speaker_count=int(summary["speaker_count"]),
        overlap_detected=bool(summary["overlap_detected"]),
        threshold=thr,
        speaking_time_by_speaker=summary["speaking_time_by_speaker"],
        segments=summary["segments"],
        mock_mode=cfg.mock_ml,
    )
