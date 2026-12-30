"use client";

import { useMemo } from "react";
import type { TimelineSegment } from "@/lib/api";

const PALETTE = [
  "bg-indigo-500",
  "bg-emerald-500",
  "bg-amber-500",
  "bg-cyan-500",
  "bg-fuchsia-500",
  "bg-rose-500",
];

function formatTime(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = (sec % 60).toFixed(1).padStart(4, "0");
  return `${m}:${s}`;
}

export function SpeakerTimeline({
  durationSec,
  segments,
  speakingTime,
}: {
  durationSec: number;
  segments: TimelineSegment[];
  speakingTime: Record<string, number>;
}) {
  const colorMap = useMemo(() => {
    const map = new Map<string, string>();
    let idx = 0;
    segments.forEach((seg) => {
      if (!map.has(seg.speaker)) {
        map.set(seg.speaker, seg.is_unknown ? "bg-slate-500" : PALETTE[idx++ % PALETTE.length]);
      }
    });
    return map;
  }, [segments]);

  const safeDuration = Math.max(durationSec, 0.1);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap gap-3">
        {Object.entries(speakingTime).map(([speaker, secs]) => (
          <div
            key={speaker}
            className="flex items-center gap-2 rounded-full border border-slate-800 bg-slate-900 px-3 py-1.5 text-xs"
          >
            <span className={`h-2.5 w-2.5 rounded-full ${colorMap.get(speaker) ?? "bg-slate-500"}`} />
            <span className="font-medium text-slate-100">{speaker}</span>
            <span className="text-slate-400">{secs.toFixed(1)}s</span>
          </div>
        ))}
      </div>

      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
        <div className="mb-2 flex justify-between text-xs text-slate-400">
          <span>0:00.0</span>
          <span>{formatTime(safeDuration)}</span>
        </div>
        <div className="relative h-14 w-full overflow-hidden rounded-lg bg-slate-950">
          {segments.map((seg, i) => {
            const left = `${(seg.start / safeDuration) * 100}%`;
            const width = `${Math.max(1.2, ((seg.end - seg.start) / safeDuration) * 100)}%`;
            const bg = colorMap.get(seg.speaker) ?? "bg-slate-500";
            return (
              <div
                key={`${seg.diar_label}-${i}`}
                title={`${seg.speaker}: ${formatTime(seg.start)} - ${formatTime(seg.end)} (${seg.confidence})`}
                style={{ left, width }}
                className={`absolute ${seg.overlap ? "top-1 h-5 ring-2 ring-amber-300/80" : "top-2 h-10"} rounded ${bg} opacity-90 transition hover:opacity-100`}
              />
            );
          })}
        </div>
      </div>

      <div className="space-y-2.5">
        {segments.map((seg, i) => (
          <div
            key={`${seg.start}-${seg.end}-${i}`}
            className="flex flex-col gap-1.5 rounded-xl border border-slate-800 bg-slate-900/60 p-3.5 sm:flex-row sm:items-start sm:justify-between"
          >
            <div className="space-y-1">
              <div className="flex flex-wrap items-center gap-2">
                <span className={`h-2.5 w-2.5 rounded-full ${colorMap.get(seg.speaker) ?? "bg-slate-500"}`} />
                <span className="text-sm font-semibold text-white">{seg.speaker}</span>
                {seg.overlap && (
                  <span className="rounded bg-amber-500/20 px-1.5 py-0.5 text-[11px] font-medium text-amber-300">
                    Overlap
                  </span>
                )}
              </div>
              {seg.text && <p className="text-sm text-slate-300">{seg.text}</p>}
            </div>
            <div className="shrink-0 text-right text-xs text-slate-400">
              <div>
                {formatTime(seg.start)} – {formatTime(seg.end)}
              </div>
              <div>score: {seg.confidence.toFixed(3)}</div>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
