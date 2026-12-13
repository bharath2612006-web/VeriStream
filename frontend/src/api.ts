const base = import.meta.env.VITE_API_URL || "/api/v1";
export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(base + path, { ...init, credentials: "same-origin" });
  if (!res.ok)
    throw Error((await res.json().catch(() => ({}))).detail || res.statusText);
  return res.json();
}
export interface Job {
  id: string;
  name: string;
  status: string;
  created: number;
  media_type?: string;
}
export function mediaUrl(id: string) {
  return base + "/jobs/" + encodeURIComponent(id) + "/media";
}
export function frameImageUrl(id: string, index: number) {
  return base + "/jobs/" + encodeURIComponent(id) + "/frames/" + index + "/image";
}
export interface Certificate {
  key_id: string;
  signature: string;
  manifest: {
    sha256: string;
    merkle_root: string;
    leaf_count: number;
    size: number;
    media_type?: string;
  };
}
export interface Detail extends Job {
  certificate: Certificate;
  result: {
    source: string;
    description: string;
    is_mock?: boolean;
    inference_status?: "queued" | "complete" | "failed" | "unavailable";
    assessment?: string;
    model_version?: string;
    video_fake_score?: number | null;
    audio_fake_score?: number | null;
    audio_status?: "no_track" | "present_unanalyzed";
    prediction?: string | null;
    error_code?: string;
    frame_status?: string;
    frames?: { certificate: Certificate; leaves: string[] };
  } | null;
}
export function download(name: string, data: unknown) {
  const url = URL.createObjectURL(
    new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }),
  );
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function singleUpload(
  file: File,
  onProgress: (percent: number) => void,
): Promise<{ id: string }> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest(),
      form = new FormData();
    form.append("media", file);
    xhr.open("POST", base + "/jobs");
    xhr.responseType = "json";
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable)
        onProgress(Math.round((e.loaded / e.total) * 100));
    };
    xhr.onload = () =>
      xhr.status === 202
        ? resolve(xhr.response)
        : reject(Error(xhr.response?.detail || "Upload failed"));
    xhr.onerror = () => reject(Error("Connection interrupted"));
    xhr.send(form);
  });
}

export async function upload(
  file: File,
  onProgress: (pct: number) => void,
): Promise<{ id: string }> {
  if (file.size <= 4 * 1024 * 1024) return singleUpload(file, onProgress);
  const plan = await request<{ id: string; chunk_size: number }>("/uploads", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name: file.name, size: file.size }),
  });
  for (let start = 0; start < file.size; start += plan.chunk_size) {
    const form = new FormData(),
      end = Math.min(file.size, start + plan.chunk_size);
    form.append("part", file.slice(start, end), "chunk");
    const send = () =>
      request("/uploads/" + plan.id + "/" + start / plan.chunk_size, {
        method: "PUT",
        body: form,
      });
    try {
      await send();
    } catch {
      await send();
    }
    onProgress(Math.round((100 * end) / file.size));
  }
  return request("/uploads/" + plan.id + "/finish", { method: "POST" });
}
