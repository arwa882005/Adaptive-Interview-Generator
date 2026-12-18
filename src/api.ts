import type { Difficulty, Health, Report, SessionSummary, SessionView } from "./types";

export class ApiError extends Error {
  constructor(message: string, public status: number) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`/api${path}`, init);
  } catch {
    throw new ApiError("Can't reach the interview server. Check that the backend is running on port 8000.", 0);
  }
  if (res.status === 204) return undefined as T;
  const body = await res.json().catch(() => null);
  if (!res.ok) {
    const detail = body?.detail;
    const msg = typeof detail === "string" ? detail
      : Array.isArray(detail) ? detail.map((d: { loc?: string[]; msg: string }) => `${d.loc?.at(-1) ?? "field"}: ${d.msg}`).join("; ")
      : `Request failed (${res.status}).`;
    throw new ApiError(msg, res.status);
  }
  return body as T;
}

const json = (method: string, body?: unknown): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: body === undefined ? undefined : JSON.stringify(body),
});

export interface NewSession {
  cv: File;
  job_role: string;
  job_description: string;
  candidate_name: string;
  difficulty: Difficulty;
  num_topics: number;
}

export const api = {
  health: () => request<Health>("/health"),
  sessions: () => request<SessionSummary[]>("/sessions"),
  session: (id: string) => request<SessionView>(`/sessions/${id}`),
  create: (s: NewSession) => {
    const f = new FormData();
    f.append("cv", s.cv);
    f.append("job_role", s.job_role);
    f.append("job_description", s.job_description);
    if (s.candidate_name.trim()) f.append("candidate_name", s.candidate_name.trim());
    f.append("difficulty", s.difficulty);
    f.append("num_topics", String(s.num_topics));
    return request<SessionView>("/sessions", { method: "POST", body: f });
  },
  updateProfile: (id: string, edits: Partial<{ candidate_name: string; job_role: string; job_description: string; skills: string[]; projects: string[]; topics: string[]; difficulty: Difficulty }>) =>
    request<SessionView>(`/sessions/${id}/profile`, json("PUT", edits)),
  start: (id: string) => request<SessionView>(`/sessions/${id}/start`, json("POST")),
  answer: (id: string, text: string) => request<SessionView>(`/sessions/${id}/answers`, json("POST", { text })),
  end: (id: string) => request<SessionView>(`/sessions/${id}/end`, json("POST")),
  retry: (id: string) => request<SessionView>(`/sessions/${id}/retry`, json("POST")),
  report: (id: string) => request<Report>(`/sessions/${id}/report`),
  remove: (id: string) => request<void>(`/sessions/${id}`, { method: "DELETE" }),
};
