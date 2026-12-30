"""Unit tests verifying preprocessing (ffmpeg), matching, timeline aggregation, evaluation, and core logic."""

from __future__ import annotations

import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "backend"))

from evaluate import compute_der_simple, evaluate_verification_suite  # noqa: E402
from preprocess import preprocess_audio, slice_wav_segment  # noqa: E402
from app.services.matcher import average_voiceprints, cosine_similarity, match_speaker  # noqa: E402
from app.services.timeline import summarize_timeline  # noqa: E402


def _make_tone_wav(path: Path, freq_hz: float, duration_sec: float = 2.0, sr: int = 44100, channels: int = 2):
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    sig = 0.25 * np.sin(2 * np.pi * freq_hz * t)
    pcm = (sig * 32767.0).astype(np.int16)
    if channels == 2:
        pcm = np.column_stack([pcm, pcm]).ravel()
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


class TestVoicePipeline(unittest.TestCase):
    def test_preprocess_and_slice_wav(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src = tmp_dir / "stereo_44k.wav"
            out = tmp_dir / "mono_16k.wav"
            seg = tmp_dir / "seg.wav"
            _make_tone_wav(src, freq_hz=440.0, duration_sec=2.0, sr=44100, channels=2)

            preprocess_audio(src, out)
            with wave.open(str(out), "rb") as wf:
                self.assertEqual(wf.getnchannels(), 1)
                self.assertEqual(wf.getframerate(), 16000)
                self.assertAlmostEqual(wf.getnframes() / wf.getframerate(), 2.0, places=2)

            slice_wav_segment(out, 0.5, 1.5, seg)
            with wave.open(str(seg), "rb") as wf:
                self.assertAlmostEqual(wf.getnframes() / wf.getframerate(), 1.0, places=2)

    def test_matcher_averaging_and_threshold(self):
        v1 = np.array([1.0, 0.1, 0.0], dtype=np.float32)
        v2 = np.array([1.0, 0.2, 0.0], dtype=np.float32)
        avg = average_voiceprints([v1, v2])
        self.assertAlmostEqual(float(np.linalg.norm(avg)), 1.0, places=5)
        self.assertGreater(cosine_similarity(avg, v1), 0.99)

        enrolled = [("id-1", "Sai Kiran", avg), ("id-2", "Alex", np.array([0.0, 0.0, 1.0], dtype=np.float32))]
        sid, name, score, _ = match_speaker(v1, enrolled, threshold=0.70)
        self.assertEqual((sid, name), ("id-1", "Sai Kiran"))
        self.assertGreater(score, 0.95)

        unknown_probe = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        sid2, name2, _, _ = match_speaker(unknown_probe, enrolled, threshold=0.70)
        self.assertIsNone(sid2)
        self.assertIsNone(name2)

    def test_timeline_overlap_and_merge(self):
        raw = [
            {"start": 0.0, "end": 2.0, "diar_label": "SPEAKER_00", "speaker": "Sai Kiran", "confidence": 0.88},
            {"start": 2.1, "end": 4.2, "diar_label": "SPEAKER_00", "speaker": "Sai Kiran", "confidence": 0.91},
            {"start": 3.5, "end": 5.5, "diar_label": "SPEAKER_01", "speaker": "Unknown Speaker (SPEAKER_01)", "confidence": 0.42},
        ]
        summary = summarize_timeline(raw)
        self.assertEqual(summary["speaker_count"], 2)
        self.assertTrue(summary["overlap_detected"])
        self.assertEqual(len(summary["segments"]), 2)
        self.assertAlmostEqual(summary["segments"][0]["end"], 4.2, places=3)
        self.assertTrue(summary["segments"][0]["overlap"])
        self.assertTrue(summary["segments"][1]["overlap"])

    def test_evaluation_metrics(self):
        y_true = [1, 1, 1, 1, 0, 0, 0, 0]
        y_scores = [0.91, 0.84, 0.78, 0.72, 0.41, 0.33, 0.25, 0.18]
        res = evaluate_verification_suite(y_true, y_scores)
        self.assertEqual(res["roc_auc"], 1.0)
        self.assertEqual(res["eer"], 0.0)

        der = compute_der_simple(
            [(0.0, 2.0, "A"), (2.0, 4.0, "B")],
            [(0.0, 2.0, "A"), (2.0, 4.0, "B")],
        )
        self.assertEqual(der["der"], 0.0)


if __name__ == "__main__":
    unittest.main()
