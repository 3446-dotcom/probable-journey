"""Pydantic request and response schemas for the Voice Recognition API."""

from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Optional

from pydantic import BaseModel, ConfigDict


class SpeakerOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    sample_count: int
    embedding_dim: int
    created_at: datetime


class EnrollResponse(BaseModel):
    speaker: SpeakerOut
    samples_processed: int
    message: str


class CandidateScore(BaseModel):
    speaker_id: str
    name: str
    score: float


class VerifyResponse(BaseModel):
    claimed_speaker: str
    matched: bool
    score: float
    threshold: float


class IdentifyResponse(BaseModel):
    identified: bool
    speaker_name: str
    speaker_id: Optional[str] = None
    score: float
    threshold: float
    top_matches: List[CandidateScore]


class TimelineSegment(BaseModel):
    start: float
    end: float
    duration: float
    diar_label: str
    speaker: str
    speaker_id: Optional[str] = None
    confidence: float
    is_unknown: bool
    overlap: bool
    overlapping_with: List[str]
    text: Optional[str] = None


class DiarizeResponse(BaseModel):
    analysis_id: str
    filename: str
    duration_sec: float
    speaker_count: int
    overlap_detected: bool
    threshold: float
    speaking_time_by_speaker: Dict[str, float]
    segments: List[TimelineSegment]
    mock_mode: bool = False
