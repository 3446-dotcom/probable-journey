"""Timeline aggregation: overlap detection, consecutive segment merging, and speaking time stats."""

from __future__ import annotations

from typing import Dict, List


def annotate_overlaps(segments: List[dict]) -> List[dict]:
    annotated = [dict(s) for s in segments]
    for i, seg in enumerate(annotated):
        overlaps = []
        for j, other in enumerate(annotated):
            if i == j:
                continue
            if seg["start"] < other["end"] and other["start"] < seg["end"]:
                overlaps.append(other["speaker"])
        seg["overlap"] = len(overlaps) > 0
        seg["overlapping_with"] = sorted(set(overlaps))
    return annotated


def merge_consecutive_segments(segments: List[dict], max_gap_sec: float = 0.25) -> List[dict]:
    if not segments:
        return []
    ordered = sorted(segments, key=lambda s: (s["start"], s["end"]))
    merged: List[dict] = [dict(ordered[0])]

    for seg in ordered[1:]:
        prev = merged[-1]
        same_speaker = prev["speaker"] == seg["speaker"]
        close_gap = (seg["start"] - prev["end"]) <= max_gap_sec
        if same_speaker and close_gap:
            prev["end"] = round(max(prev["end"], seg["end"]), 3)
            prev["duration"] = round(prev["end"] - prev["start"], 3)
            prev["confidence"] = round(max(prev["confidence"], seg["confidence"]), 4)
            prev["overlap"] = bool(prev.get("overlap") or seg.get("overlap"))
            prev["overlapping_with"] = sorted(
                set(prev.get("overlapping_with", [])) | set(seg.get("overlapping_with", []))
            )
            if seg.get("text"):
                prev["text"] = f"{prev.get('text', '')} {seg['text']}".strip()
        else:
            merged.append(dict(seg))

    return merged


def summarize_timeline(segments: List[dict]) -> Dict[str, object]:
    annotated = annotate_overlaps(segments)
    merged = merge_consecutive_segments(annotated)

    speaking_time: Dict[str, float] = {}
    for seg in merged:
        dur = round(float(seg["end"]) - float(seg["start"]), 3)
        seg["duration"] = dur
        speaking_time[seg["speaker"]] = round(speaking_time.get(seg["speaker"], 0.0) + dur, 3)

    return {
        "segments": merged,
        "speaker_count": len(speaking_time),
        "overlap_detected": any(s.get("overlap", False) for s in merged),
        "speaking_time_by_speaker": speaking_time,
    }
