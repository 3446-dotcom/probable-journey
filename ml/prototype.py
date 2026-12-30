"""Phase 1 standalone prototype: multi-speaker diarization + ECAPA-TDNN identification + optional Whisper.

Usage:
    python ml/prototype.py \
        --audio samples/meeting.wav \
        --enroll "Sai Kiran=samples/sai_1.wav,samples/sai_2.wav" \
        --threshold 0.70 \
        --transcribe
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Dict, List

import numpy as np

from preprocess import preprocess_audio, slice_wav_segment


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return vec if norm < 1e-12 else vec / norm


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(l2_normalize(a), l2_normalize(b)))


def extract_embedding(classifier, wav_path: Path) -> np.ndarray:
    import torchaudio

    signal, sr = torchaudio.load(str(wav_path))
    if sr != 16000:
        signal = torchaudio.functional.resample(signal, sr, 16000)
    if signal.shape[0] > 1:
        signal = signal.mean(dim=0, keepdim=True)
    emb = classifier.encode_batch(signal).squeeze().detach().cpu().numpy().astype(np.float32)
    return l2_normalize(emb)


def merge_consecutive_segments(segments: List[dict], max_gap: float = 0.25) -> List[dict]:
    if not segments:
        return []
    ordered = sorted(segments, key=lambda s: (s["start"], s["end"]))
    merged: List[dict] = [dict(ordered[0])]
    for seg in ordered[1:]:
        prev = merged[-1]
        if prev["speaker"] == seg["speaker"] and (seg["start"] - prev["end"]) <= max_gap:
            prev["end"] = max(prev["end"], seg["end"])
            prev["confidence"] = round(max(prev.get("confidence", 0.0), seg.get("confidence", 0.0)), 4)
        else:
            merged.append(dict(seg))
    return merged


def run_pipeline(
    audio_path: Path,
    enroll_specs: List[str],
    hf_token: str,
    threshold: float = 0.70,
    min_segment_sec: float = 0.8,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
    transcribe: bool = False,
) -> dict:
    import torch
    from pyannote.audio import Pipeline
    from speechbrain.inference.speaker import EncoderClassifier

    device = "cuda" if torch.cuda.is_available() else "cpu"
    diar_pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-community-1",
        token=hf_token,
    )
    diar_pipeline.to(torch.device(device))

    classifier = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        run_opts={"device": device},
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        voiceprints: Dict[str, np.ndarray] = {}

        for spec in enroll_specs:
            name, paths_csv = spec.split("=", 1)
            embs = []
            for idx, raw_p in enumerate(paths_csv.split(",")):
                clean_p = preprocess_audio(raw_p.strip(), tmp_dir / f"enroll_{name}_{idx}.wav")
                embs.append(extract_embedding(classifier, clean_p))
            voiceprints[name.strip()] = l2_normalize(np.mean(np.stack(embs, axis=0), axis=0))

        clean_audio = preprocess_audio(audio_path, tmp_dir / "input.wav")
        kwargs = {}
        if min_speakers is not None:
            kwargs["min_speakers"] = min_speakers
        if max_speakers is not None:
            kwargs["max_speakers"] = max_speakers

        diar_output = diar_pipeline(str(clean_audio), **kwargs)

        raw_segments: List[dict] = []
        for idx, (turn, diar_label) in enumerate(diar_output.speaker_diarization):
            duration = turn.end - turn.start
            if duration < 0.2:
                continue

            matched_name = f"Unknown Speaker ({diar_label})"
            best_score = 0.0
            if voiceprints and duration >= min_segment_sec:
                seg_wav = slice_wav_segment(
                    clean_audio,
                    turn.start,
                    turn.end,
                    tmp_dir / f"seg_{idx}.wav",
                )
                seg_emb = extract_embedding(classifier, seg_wav)
                for user_name, vp in voiceprints.items():
                    score = cosine_similarity(seg_emb, vp)
                    if score > best_score:
                        best_score = score
                        if score >= threshold:
                            matched_name = user_name

            raw_segments.append(
                {
                    "start": round(float(turn.start), 3),
                    "end": round(float(turn.end), 3),
                    "diar_label": diar_label,
                    "speaker": matched_name,
                    "confidence": round(best_score, 4),
                }
            )

        for i, seg in enumerate(raw_segments):
            overlaps = []
            for j, other in enumerate(raw_segments):
                if i == j:
                    continue
                if seg["start"] < other["end"] and other["start"] < seg["end"]:
                    overlaps.append(other["speaker"])
            seg["overlap"] = len(overlaps) > 0
            seg["overlapping_with"] = sorted(set(overlaps))

        merged = merge_consecutive_segments(raw_segments)

        if transcribe:
            import whisper

            w_model = whisper.load_model("base")
            for seg in merged:
                if seg["end"] - seg["start"] < 0.35:
                    seg["text"] = ""
                    continue
                seg_wav = slice_wav_segment(
                    clean_audio,
                    seg["start"],
                    seg["end"],
                    tmp_dir / f"tx_{seg['start']:.2f}.wav",
                )
                result = w_model.transcribe(str(seg_wav), fp16=(device == "cuda"))
                seg["text"] = result.get("text", "").strip()

        return {
            "audio": str(audio_path),
            "threshold": threshold,
            "device": device,
            "enrolled_speakers": list(voiceprints.keys()),
            "segments": merged,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-speaker diarization + identification prototype")
    parser.add_argument("--audio", required=True, help="Path to input audio file")
    parser.add_argument(
        "--enroll",
        action="append",
        default=[],
        help='Format: "Name=clip1.wav,clip2.wav"',
    )
    parser.add_argument("--threshold", type=float, default=0.70, help="Cosine similarity threshold")
    parser.add_argument("--min-speakers", type=int, default=None)
    parser.add_argument("--max-speakers", type=int, default=None)
    parser.add_argument("--transcribe", action="store_true", help="Run optional Whisper transcription")
    parser.add_argument("--out", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    hf_token = os.getenv("HF_TOKEN", "")
    if not hf_token:
        raise SystemExit(
            "Set HF_TOKEN environment variable after accepting pyannote/speaker-diarization-community-1 conditions."
        )

    result = run_pipeline(
        audio_path=Path(args.audio),
        enroll_specs=args.enroll,
        hf_token=hf_token,
        threshold=args.threshold,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
        transcribe=args.transcribe,
    )
    text = json.dumps(result, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
