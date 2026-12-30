export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export interface Speaker {
  id: string;
  name: string;
  sample_count: number;
  embedding_dim: number;
  created_at: string;
}

export interface TimelineSegment {
  start: number;
  end: number;
  duration: number;
  diar_label: string;
  speaker: string;
  speaker_id: string | null;
  confidence: number;
  is_unknown: boolean;
  overlap: boolean;
  overlapping_with: string[];
  text?: string | null;
}

export interface DiarizeResponse {
  analysis_id: string;
  filename: string;
  duration_sec: number;
  speaker_count: number;
  overlap_detected: boolean;
  threshold: number;
  speaking_time_by_speaker: Record<string, number>;
  segments: TimelineSegment[];
  mock_mode: boolean;
}

export interface IdentifyResponse {
  identified: boolean;
  speaker_name: string;
  speaker_id: string | null;
  score: number;
  threshold: number;
  top_matches: Array<{ speaker_id: string; name: string; score: number }>;
}

export async function listSpeakers(): Promise<Speaker[]> {
  const res = await fetch(`${API_URL}/speakers`, { cache: "no-store" });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function deleteSpeaker(speakerId: string): Promise<void> {
  const res = await fetch(`${API_URL}/speakers/${speakerId}`, { method: "DELETE" });
  if (!res.ok) throw new Error(await res.text());
}

export async function enrollSpeaker(name: string, files: File[]) {
  const form = new FormData();
  form.append("name", name);
  files.forEach((f) => form.append("files", f));
  const res = await fetch(`${API_URL}/enroll`, { method: "POST", body: form });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function identifyAudio(file: File, threshold: number): Promise<IdentifyResponse> {
  const form = new FormData();
  form.append("file", file);
  form.append("threshold", String(threshold));
  const res = await fetch(`${API_URL}/identify`, { method: "POST", body: form });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function diarizeAudio(
  file: File,
  options: { threshold: number; transcribe: boolean; minSpeakers?: number; maxSpeakers?: number }
): Promise<DiarizeResponse> {
  const form = new FormData();
  form.append("file", file);
  form.append("threshold", String(options.threshold));
  form.append("transcribe", String(options.transcribe));
  if (options.minSpeakers) form.append("min_speakers", String(options.minSpeakers));
  if (options.maxSpeakers) form.append("max_speakers", String(options.maxSpeakers));
  const res = await fetch(`${API_URL}/diarize`, { method: "POST", body: form });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}
