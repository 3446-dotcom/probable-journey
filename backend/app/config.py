"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    database_url: str = field(
        default_factory=lambda: os.getenv("DATABASE_URL", "sqlite:///./voice_recognition.db")
    )
    hf_token: str = field(default_factory=lambda: os.getenv("HF_TOKEN", ""))
    similarity_threshold: float = field(
        default_factory=lambda: float(os.getenv("SIMILARITY_THRESHOLD", "0.70"))
    )
    min_segment_sec: float = field(
        default_factory=lambda: float(os.getenv("MIN_SEGMENT_SEC", "0.80"))
    )
    mock_ml: bool = field(default_factory=lambda: _parse_bool(os.getenv("MOCK_ML"), default=False))
    enable_whisper: bool = field(
        default_factory=lambda: _parse_bool(os.getenv("ENABLE_WHISPER"), default=False)
    )
    whisper_model: str = field(default_factory=lambda: os.getenv("WHISPER_MODEL", "base"))
    cors_origins: List[str] = field(
        default_factory=lambda: [
            origin.strip()
            for origin in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",")
            if origin.strip()
        ]
    )


def get_settings() -> Settings:
    return Settings()
