"use client";

import { useState } from "react";
import { AudioRecorder } from "@/components/AudioRecorder";
import { SpeakerTimeline } from "@/components/SpeakerTimeline";
import {
  diarizeAudio,
  identifyAudio,
  type DiarizeResponse,
  type IdentifyResponse,
} from "@/lib/api";

export default function AnalyzePage() {
  const [file, setFile] = useState<File | null>(null);
  const [threshold, setThreshold] = useState(0.7);
  const [transcribe, setTranscribe] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [diarResult, setDiarResult] = useState<DiarizeResponse | null>(null);
  const [idResult, setIdResult] = useState<IdentifyResponse | null>(null);

  const runDiarize = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    setIdResult(null);
    try {
      const data = await diarizeAudio(file, { threshold, transcribe });
      setDiarResult(data);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Diarization failed.");
    } finally {
      setLoading(false);
    }
  };

  const runIdentify = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    setDiarResult(null);
    try {
      const data = await identifyAudio(file, threshold);
      setIdResult(data);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Identification failed.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-8">
      <section className="space-y-2">
        <h1 className="text-2xl font-bold tracking-tight text-white">
          Multi-Speaker Diarization & Identification
        </h1>
        <p className="text-sm text-slate-400">
          Upload a meeting clip or record live audio to separate speakers, flag overlapping speech, and match enrolled voiceprints.
        </p>
      </section>

      <section className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-6">
        <div className="grid gap-4 sm:grid-cols-2">
          <label className="flex cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed border-slate-700 bg-slate-950/60 px-4 py-6 text-center transition hover:border-indigo-500">
            <span className="text-sm font-medium text-slate-200">
              {file ? file.name : "Upload audio (WAV, MP3, WebM, M4A)"}
            </span>
            <span className="mt-1 text-xs text-slate-500">Auto-converted to 16 kHz mono WAV</span>
            <input
              type="file"
              accept="audio/*"
              className="hidden"
              onChange={(e) => setFile(e.target.files?.[0] ?? null)}
            />
          </label>
          <div className="flex flex-col justify-center gap-3 rounded-xl border border-slate-800 bg-slate-950/60 p-4">
            <AudioRecorder label="Record Live Clip" onAudioReady={setFile} />
            <div className="flex items-center justify-between text-xs text-slate-400">
              <span>Cosine threshold: {threshold.toFixed(2)}</span>
              <input
                type="range"
                min={0.3}
                max={0.95}
                step={0.01}
                value={threshold}
                onChange={(e) => setThreshold(Number(e.target.value))}
                className="w-36 accent-indigo-500"
              />
            </div>
            <label className="flex items-center gap-2 text-xs text-slate-300">
              <input
                type="checkbox"
                checked={transcribe}
                onChange={(e) => setTranscribe(e.target.checked)}
                className="accent-indigo-500"
              />
              Include Whisper transcript (optional)
            </label>
          </div>
        </div>

        <div className="flex flex-wrap gap-3">
          <button
            type="button"
            disabled={!file || loading}
            onClick={runDiarize}
            className="rounded-lg bg-indigo-600 px-5 py-2.5 text-sm font-medium text-white transition hover:bg-indigo-500 disabled:opacity-40"
          >
            {loading ? "Analyzing..." : "Detect Multiple Speakers"}
          </button>
          <button
            type="button"
            disabled={!file || loading}
            onClick={runIdentify}
            className="rounded-lg border border-slate-700 bg-slate-800 px-5 py-2.5 text-sm font-medium text-slate-100 transition hover:bg-slate-700 disabled:opacity-40"
          >
            Identify Single Voice (1:N)
          </button>
        </div>

        {error && (
          <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-sm text-rose-300">
            {error}
          </div>
        )}
      </section>

      {idResult && (
        <section className="space-y-3 rounded-2xl border border-slate-800 bg-slate-900/60 p-6">
          <div className="flex items-center justify-between">
            <h2 className="text-lg font-semibold text-white">{idResult.speaker_name}</h2>
            <span className="rounded-full bg-indigo-600/20 px-3 py-1 text-xs font-medium text-indigo-300">
              Score {idResult.score.toFixed(3)} / thr {idResult.threshold.toFixed(2)}
            </span>
          </div>
          {idResult.top_matches.length > 0 && (
            <ul className="space-y-1 text-sm text-slate-300">
              {idResult.top_matches.map((m) => (
                <li key={m.speaker_id} className="flex justify-between rounded bg-slate-950/60 px-3 py-2">
                  <span>{m.name}</span>
                  <span className="text-slate-400">{m.score.toFixed(4)}</span>
                </li>
              ))}
            </ul>
          )}
        </section>
      )}

      {diarResult && (
        <section className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-6">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-lg font-semibold text-white">
              Speaker Timeline ({diarResult.speaker_count} speaker{diarResult.speaker_count === 1 ? "" : "s"})
            </h2>
            <div className="flex items-center gap-2 text-xs">
              {diarResult.overlap_detected && (
                <span className="rounded-full bg-amber-500/20 px-2.5 py-1 text-amber-300">
                  Overlapping Speech Detected
                </span>
              )}
              {diarResult.mock_mode && (
                <span className="rounded-full bg-slate-700 px-2.5 py-1 text-slate-300">
                  Mock ML Mode
                </span>
              )}
            </div>
          </div>
          <SpeakerTimeline
            durationSec={diarResult.duration_sec}
            segments={diarResult.segments}
            speakingTime={diarResult.speaking_time_by_speaker}
          />
        </section>
      )}
    </div>
  );
}
