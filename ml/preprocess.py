"""Audio preprocessing utilities: mono conversion, 16 kHz resampling, volume normalization."""

from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np

TARGET_SAMPLE_RATE = 16000
TARGET_CHANNELS = 1


def ensure_ffmpeg() -> str:
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        raise RuntimeError(
            "ffmpeg is not installed or not on PATH. Install ffmpeg before running audio preprocessing."
        )
    return ffmpeg_path


def preprocess_audio(
    input_path: str | Path,
    output_path: str | Path,
    sample_rate: int = TARGET_SAMPLE_RATE,
    normalize_rms_db: float = -20.0,
) -> Path:
    """Convert any audio format to mono 16 kHz PCM16 WAV and RMS-normalize volume."""
    ffmpeg = ensure_ffmpeg()
    src = Path(input_path)
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    temp_wav = dst.with_suffix(".raw.wav")
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(src),
        "-ac",
        str(TARGET_CHANNELS),
        "-ar",
        str(sample_rate),
        "-sample_fmt",
        "s16",
        "-vn",
        str(temp_wav),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    with wave.open(str(temp_wav), "rb") as wf:
        raw_frames = wf.readframes(wf.getnframes())
        sr = wf.getframerate()

    samples = np.frombuffer(raw_frames, dtype=np.int16).astype(np.float32) / 32768.0
    if samples.size > 0:
        rms = float(np.sqrt(np.mean(samples ** 2)))
        if rms > 1e-6:
            target_rms = 10.0 ** (normalize_rms_db / 20.0)
            gain = target_rms / rms
            samples = np.clip(samples * gain, -0.99, 0.99)

    pcm16 = (samples * 32767.0).astype(np.int16)
    with wave.open(str(dst), "wb") as wf:
        wf.setnchannels(TARGET_CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())

    if temp_wav.exists():
        temp_wav.unlink()

    return dst


def slice_wav_segment(
    wav_path: str | Path,
    start_sec: float,
    end_sec: float,
    output_path: str | Path,
) -> Path:
    """Slice a mono PCM16 WAV file into [start_sec, end_sec] seconds."""
    src = Path(wav_path)
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    with wave.open(str(src), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        total_frames = wf.getnframes()

        start_frame = max(0, int(start_sec * sr))
        end_frame = min(total_frames, int(end_sec * sr))
        if end_frame <= start_frame:
            raise ValueError(f"Invalid slice window: {start_sec:.3f}s to {end_sec:.3f}s")

        wf.setpos(start_frame)
        frames = wf.readframes(end_frame - start_frame)

    with wave.open(str(dst), "wb") as out_wf:
        out_wf.setnchannels(n_channels)
        out_wf.setsampwidth(sampwidth)
        out_wf.setframerate(sr)
        out_wf.writeframes(frames)

    return dst
