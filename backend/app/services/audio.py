"""Audio preprocessing and segment extraction using ffmpeg."""

from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np

TARGET_SAMPLE_RATE = 16000


def ensure_ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise RuntimeError("ffmpeg is required on PATH to decode and resample audio.")
    return path


def preprocess_to_wav16k(
    input_path: Path,
    output_path: Path,
    sample_rate: int = TARGET_SAMPLE_RATE,
    normalize_rms_db: float = -20.0,
) -> float:
    """Convert audio to mono 16 kHz PCM16 WAV, RMS-normalize, and return duration in seconds."""
    ffmpeg = ensure_ffmpeg()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_wav = output_path.with_suffix(".raw.wav")

    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(input_path),
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-sample_fmt",
        "s16",
        "-vn",
        str(temp_wav),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    with wave.open(str(temp_wav), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
        sr = wf.getframerate()
        n_frames = wf.getnframes()

    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if samples.size > 0:
        rms = float(np.sqrt(np.mean(samples ** 2)))
        if rms > 1e-6:
            target_rms = 10.0 ** (normalize_rms_db / 20.0)
            samples = np.clip(samples * (target_rms / rms), -0.99, 0.99)

    pcm16 = (samples * 32767.0).astype(np.int16)
    with wave.open(str(output_path), "wb") as out_wf:
        out_wf.setnchannels(1)
        out_wf.setsampwidth(2)
        out_wf.setframerate(sr)
        out_wf.writeframes(pcm16.tobytes())

    if temp_wav.exists():
        temp_wav.unlink()

    return round(float(n_frames) / float(max(1, sr)), 3)


def slice_wav(src_wav: Path, start_sec: float, end_sec: float, dst_wav: Path) -> Path:
    """Slice mono PCM16 WAV file into [start_sec, end_sec]."""
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(src_wav), "rb") as wf:
        sr = wf.getframerate()
        n_ch = wf.getnchannels()
        sw = wf.getsampwidth()
        total = wf.getnframes()
        start_f = max(0, int(start_sec * sr))
        end_f = min(total, int(end_sec * sr))
        if end_f <= start_f:
            raise ValueError(f"Empty slice requested: {start_sec:.3f}s - {end_sec:.3f}s")
        wf.setpos(start_f)
        frames = wf.readframes(end_f - start_f)

    with wave.open(str(dst_wav), "wb") as out_wf:
        out_wf.setnchannels(n_ch)
        out_wf.setsampwidth(sw)
        out_wf.setframerate(sr)
        out_wf.writeframes(frames)

    return dst_wav
