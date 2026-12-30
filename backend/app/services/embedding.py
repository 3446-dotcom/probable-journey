"""Speaker embedding service using SpeechBrain ECAPA-TDNN (with deterministic mock mode for testing)."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Optional

import numpy as np

from app.config import Settings
from app.services.matcher import l2_normalize

EMBEDDING_DIM = 192


def _mock_embedding_from_wav(wav_path: Path, dim: int = EMBEDDING_DIM) -> np.ndarray:
    """Deterministic spectral-summary embedding for offline API/UI testing without downloading weights."""
    with wave.open(str(wav_path), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if samples.size == 0:
        vec = np.zeros(dim, dtype=np.float32)
        vec[0] = 1.0
        return vec

    window = min(samples.size, 16000)
    spectrum = np.abs(np.fft.rfft(samples[:window]))
    bins = np.array_split(spectrum, dim)
    vec = np.array([float(np.mean(b)) if b.size else 0.0 for b in bins], dtype=np.float32)
    if float(np.linalg.norm(vec)) < 1e-12:
        vec[0] = 1.0
    return l2_normalize(vec)


class EmbeddingService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._classifier = None

    def _load(self):
        if self._classifier is None:
            import torch
            from speechbrain.inference.speaker import EncoderClassifier

            device = "cuda" if torch.cuda.is_available() else "cpu"
            self._classifier = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                run_opts={"device": device},
            )
        return self._classifier

    def extract(self, wav_path: Path) -> np.ndarray:
        if self.settings.mock_ml:
            return _mock_embedding_from_wav(wav_path)

        import torchaudio

        classifier = self._load()
        signal, sr = torchaudio.load(str(wav_path))
        if sr != 16000:
            signal = torchaudio.functional.resample(signal, sr, 16000)
        if signal.shape[0] > 1:
            signal = signal.mean(dim=0, keepdim=True)
        emb = classifier.encode_batch(signal).squeeze().detach().cpu().numpy().astype(np.float32)
        return l2_normalize(emb)


_embedding_service: Optional[EmbeddingService] = None


def get_embedding_service(settings: Settings) -> EmbeddingService:
    global _embedding_service
    if _embedding_service is None or _embedding_service.settings.mock_ml != settings.mock_ml:
        _embedding_service = EmbeddingService(settings)
    return _embedding_service
