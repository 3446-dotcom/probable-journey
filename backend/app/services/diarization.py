"""Speaker diarization service wrapping pyannote.audio (speaker-diarization-community-1)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

from app.config import Settings

DiarTurn = Tuple[float, float, str]


class DiarizationService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._pipeline = None

    def _load(self):
        if self._pipeline is None:
            if not self.settings.hf_token:
                raise RuntimeError(
                    "HF_TOKEN is required to load pyannote/speaker-diarization-community-1. "
                    "Accept the model terms on Hugging Face or set MOCK_ML=true for local UI testing."
                )
            import torch
            from pyannote.audio import Pipeline

            device = "cuda" if torch.cuda.is_available() else "cpu"
            pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-community-1",
                token=self.settings.hf_token,
            )
            pipeline.to(torch.device(device))
            self._pipeline = pipeline
        return self._pipeline

    def diarize(
        self,
        wav_path: Path,
        duration_sec: float,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
    ) -> Dict[str, List[DiarTurn]]:
        """Return both overlapping turns and exclusive turns (for Whisper alignment)."""
        if self.settings.mock_ml:
            mid = round(duration_sec * 0.5, 3)
            overlap_start = round(max(0.0, mid - 0.6), 3)
            overlap_end = round(min(duration_sec, mid + 0.6), 3)
            if duration_sec < 1.5:
                turns = [(0.0, round(duration_sec, 3), "SPEAKER_00")]
                return {"diarization": turns, "exclusive": turns}
            return {
                "diarization": [
                    (0.0, overlap_end, "SPEAKER_00"),
                    (overlap_start, round(duration_sec, 3), "SPEAKER_01"),
                ],
                "exclusive": [
                    (0.0, mid, "SPEAKER_00"),
                    (mid, round(duration_sec, 3), "SPEAKER_01"),
                ],
            }

        pipeline = self._load()
        kwargs = {}
        if min_speakers is not None:
            kwargs["min_speakers"] = min_speakers
        if max_speakers is not None:
            kwargs["max_speakers"] = max_speakers

        output = pipeline(str(wav_path), **kwargs)
        diar_turns: List[DiarTurn] = [
            (round(float(turn.start), 3), round(float(turn.end), 3), str(label))
            for turn, label in output.speaker_diarization
            if (turn.end - turn.start) >= 0.2
        ]
        excl_source = getattr(output, "exclusive_speaker_diarization", output.speaker_diarization)
        exclusive_turns: List[DiarTurn] = [
            (round(float(turn.start), 3), round(float(turn.end), 3), str(label))
            for turn, label in excl_source
            if (turn.end - turn.start) >= 0.2
        ]
        return {"diarization": diar_turns, "exclusive": exclusive_turns}


_diar_service: Optional[DiarizationService] = None


def get_diarization_service(settings: Settings) -> DiarizationService:
    global _diar_service
    if _diar_service is None or _diar_service.settings.mock_ml != settings.mock_ml:
        _diar_service = DiarizationService(settings)
    return _diar_service
