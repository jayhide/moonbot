import type { ModelRun } from "../types/models";
import type { Sample } from "../types/inference";

class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function fetchJson<T>(url: string): Promise<T> {
  const res = await fetch(url);
  if (!res.ok) {
    throw new ApiError(res.status, `API error: ${res.status} ${res.statusText}`);
  }
  return res.json();
}

export async function getModels(): Promise<ModelRun[]> {
  return fetchJson<ModelRun[]>("/api/models");
}

export async function getSamples(n: number = 20): Promise<Sample[]> {
  return fetchJson<Sample[]>(`/api/samples?n=${n}`);
}

export async function getUnseenSamples(n: number = 20): Promise<Sample[]> {
  return fetchJson<Sample[]>(`/api/unseen-samples?n=${n}`);
}

export async function unloadModel(): Promise<void> {
  await fetch("/api/unload", { method: "POST" });
}
