"""Optional Whisper transcription aligned per speaker segment."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from app.config import Settings


class TranscriptionService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._model = None

    def _load(self):
        if self._model is None:
            import whisper

            self._model = whisper.load_model(self.settings.whisper_model)
        return self._model

    def transcribe_segment(self, wav_path: Path) -> Optional[str]:
        if not self.settings.enable_whisper:
            return None
        if self.settings.mock_ml:
            return "[mock transcript segment]"
        model = self._load()
        result = model.transcribe(str(wav_path))
        return result.get("text", "").strip() or None
