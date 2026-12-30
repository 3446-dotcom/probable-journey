"use client";

import { useEffect, useState } from "react";
import { AudioRecorder } from "@/components/AudioRecorder";
import { deleteSpeaker, enrollSpeaker, listSpeakers, type Speaker } from "@/lib/api";

export default function EnrollPage() {
  const [name, setName] = useState("");
  const [clips, setClips] = useState<File[]>([]);
  const [speakers, setSpeakers] = useState<Speaker[]>([]);
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const refresh = async () => {
    try {
      setSpeakers(await listSpeakers());
    } catch {
      // Backend might be offline during first view
    }
  };

  useEffect(() => {
    refresh();
  }, []);

  const handleEnroll = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!name.trim() || clips.length === 0) return;
    setBusy(true);
    setError(null);
    setStatus(null);
    try {
      const res = await enrollSpeaker(name.trim(), clips);
      setStatus(res.message);
      setName("");
      setClips([]);
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Enrollment failed.");
    } finally {
      setBusy(false);
    }
  };

  const handleDelete = async (id: string) => {
    try {
      await deleteSpeaker(id);
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete speaker.");
    }
  };

  return (
    <div className="space-y-8">
      <section className="space-y-2">
        <h1 className="text-2xl font-bold tracking-tight text-white">Enroll Voiceprints</h1>
        <p className="text-sm text-slate-400">
          Add 2–3 short voice clips (5–10 seconds each). Embeddings are averaged into one normalized speaker voiceprint.
        </p>
      </section>

      <form
        onSubmit={handleEnroll}
        className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-6"
      >
        <div>
          <label className="mb-1.5 block text-xs font-medium text-slate-300">Speaker Name</label>
          <input
            type="text"
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="e.g., Sai Kiran"
            className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3.5 py-2.5 text-sm text-white placeholder-slate-500 outline-none focus:border-indigo-500"
          />
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <AudioRecorder
            label="Record Sample Clip"
            onAudioReady={(f) => setClips((prev) => [...prev, f])}
          />
          <label className="cursor-pointer rounded-lg border border-slate-700 bg-slate-800 px-4 py-2.5 text-sm font-medium text-slate-100 hover:bg-slate-700">
            Upload Audio File(s)
            <input
              type="file"
              accept="audio/*"
              multiple
              className="hidden"
              onChange={(e) => {
                if (e.target.files) setClips((prev) => [...prev, ...Array.from(e.target.files!)]);
              }}
            />
          </label>
        </div>

        {clips.length > 0 && (
          <ul className="space-y-1.5 text-xs text-slate-300">
            {clips.map((c, idx) => (
              <li
                key={`${c.name}-${idx}`}
                className="flex items-center justify-between rounded-lg bg-slate-950/70 px-3 py-2"
              >
                <span>{c.name}</span>
                <button
                  type="button"
                  onClick={() => setClips((prev) => prev.filter((_, i) => i !== idx))}
                  className="text-rose-400 hover:text-rose-300"
                >
                  Remove
                </button>
              </li>
            ))}
          </ul>
        )}

        <button
          type="submit"
          disabled={busy || !name.trim() || clips.length === 0}
          className="rounded-lg bg-indigo-600 px-5 py-2.5 text-sm font-medium text-white transition hover:bg-indigo-500 disabled:opacity-40"
        >
          {busy ? "Enrolling..." : `Save Voiceprint (${clips.length} clip${clips.length === 1 ? "" : "s"})`}
        </button>

        {status && <p className="text-sm text-emerald-400">{status}</p>}
        {error && <p className="text-sm text-rose-400">{error}</p>}
      </form>

      <section className="space-y-3">
        <h2 className="text-lg font-semibold text-white">Enrolled Speakers ({speakers.length})</h2>
        {speakers.length === 0 ? (
          <p className="rounded-xl border border-slate-800 bg-slate-900/40 p-4 text-sm text-slate-400">
            No speakers enrolled yet.
          </p>
        ) : (
          <div className="grid gap-3 sm:grid-cols-2">
            {speakers.map((s) => (
              <div
                key={s.id}
                className="flex items-center justify-between rounded-xl border border-slate-800 bg-slate-900/60 p-4"
              >
                <div>
                  <div className="font-medium text-white">{s.name}</div>
                  <div className="text-xs text-slate-400">
                    {s.sample_count} sample{s.sample_count === 1 ? "" : "s"} · {s.embedding_dim}-dim vector
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => handleDelete(s.id)}
                  className="text-xs text-rose-400 hover:text-rose-300"
                >
                  Delete
                </button>
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
