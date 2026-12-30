"""Voiceprint normalization, averaging, and cosine similarity matching (1:1 & 1:N)."""

from __future__ import annotations

from typing import Iterable, List, Optional, Tuple

import numpy as np


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        return arr
    return arr / norm


def average_voiceprints(embeddings: Iterable[np.ndarray]) -> np.ndarray:
    items = [l2_normalize(e) for e in embeddings]
    if not items:
        raise ValueError("At least one embedding is required to compute an averaged voiceprint.")
    stacked = np.stack(items, axis=0)
    return l2_normalize(np.mean(stacked, axis=0))


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = l2_normalize(a)
    nb = l2_normalize(b)
    return float(np.dot(na, nb))


def rank_candidates(
    probe: np.ndarray,
    enrolled: List[Tuple[str, str, np.ndarray]],
    top_k: int = 5,
) -> List[dict]:
    scored = [
        {
            "speaker_id": spk_id,
            "name": name,
            "score": round(cosine_similarity(probe, emb), 4),
        }
        for spk_id, name, emb in enrolled
    ]
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


def match_speaker(
    probe: np.ndarray,
    enrolled: List[Tuple[str, str, np.ndarray]],
    threshold: float,
) -> Tuple[Optional[str], Optional[str], float, List[dict]]:
    candidates = rank_candidates(probe, enrolled, top_k=5)
    if not candidates:
        return None, None, 0.0, []
    best = candidates[0]
    if best["score"] >= threshold:
        return best["speaker_id"], best["name"], best["score"], candidates
    return None, None, best["score"], candidates
