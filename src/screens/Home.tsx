import { useEffect, useRef, useState, type FormEvent } from "react";
import { api } from "../api";
import { fmtDate, go } from "../hooks";
import type { Difficulty, SessionSummary } from "../types";

const STATUS_LABEL: Record<string, string> = {
  extracting: "Reading CV", review: "Ready to review", in_progress: "In progress", completed: "Completed", failed: "Failed",
};
const ACCEPT = ".pdf,.docx,.txt";
const MAX_MB = 5;

export default function Home() {
  const [file, setFile] = useState<File | null>(null);
  const [role, setRole] = useState("");
  const [jd, setJd] = useState("");
  const [name, setName] = useState("");
  const [difficulty, setDifficulty] = useState<Difficulty>("intermediate");
  const [topics, setTopics] = useState(3);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [sessions, setSessions] = useState<SessionSummary[] | null>(null);
  const input = useRef<HTMLInputElement>(null);

  useEffect(() => { api.sessions().then(setSessions).catch(() => setSessions([])); }, []);

  const pick = (f: File | undefined) => {
    setError(null);
    if (!f) return;
    if (!/\.(pdf|docx|txt)$/i.test(f.name)) { setError("Choose a PDF, DOCX or TXT file."); return; }
    if (f.size > MAX_MB * 1024 * 1024) { setError(`The CV must be smaller than ${MAX_MB} MB.`); return; }
    setFile(f);
  };

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    if (!file) { setError("Add the candidate's CV first."); return; }
    setBusy(true); setError(null);
    try {
      const s = await api.create({ cv: file, job_role: role.trim(), job_description: jd.trim(), candidate_name: name, difficulty, num_topics: topics });
      go(`/s/${s.id}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setBusy(false);
    }
  };

  return (
    <main className="home">
      <section>
        <h1>Set up a technical interview</h1>
        <p className="lede">
          Upload the candidate's CV and describe the role. The interviewer asks in Egyptian Arabic, adapts each
          question to the last answer, and two separate evaluators score every answer.
        </p>
        <form className="form" onSubmit={submit} noValidate>
          <label
            className={`drop ${file ? "has-file" : ""}`}
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => { e.preventDefault(); pick(e.dataTransfer.files[0]); }}
          >
            <input ref={input} type="file" accept={ACCEPT} className="sr-only" onChange={(e) => pick(e.target.files?.[0])} />
            {file ? (
              <>
                <strong>{file.name}</strong>
                <span className="faint">{file.size < 1024 ? `${file.size} bytes` : `${Math.round(file.size / 1024)} KB`} · click to choose another file</span>
              </>
            ) : (
              <>
                <strong>Drop the CV here or click to choose</strong>
                <span className="faint">PDF, DOCX or TXT, up to {MAX_MB} MB. The file is read once and not stored.</span>
              </>
            )}
          </label>

          <div className="row">
            <label className="field">
              <span>Job role</span>
              <input type="text" required minLength={2} maxLength={120} value={role} onChange={(e) => setRole(e.target.value)} placeholder="Junior Data Analyst" />
            </label>
            <label className="field">
              <span>Candidate name</span>
              <input type="text" maxLength={120} value={name} onChange={(e) => setName(e.target.value)} placeholder="Taken from the CV if empty" />
            </label>
          </div>

          <label className="field">
            <span>Job description</span>
            <textarea rows={4} maxLength={5000} value={jd} onChange={(e) => setJd(e.target.value)} dir="auto"
              placeholder="Responsibilities and required skills. Skills mentioned here are asked about first." />
          </label>

          <div className="row">
            <div className="field">
              <span>Starting difficulty</span>
              <div className="segmented" role="group" aria-label="Starting difficulty">
                {(["beginner", "intermediate", "advanced"] as Difficulty[]).map((d) => (
                  <button type="button" key={d} aria-pressed={difficulty === d} onClick={() => setDifficulty(d)}>
                    {d[0].toUpperCase() + d.slice(1)}
                  </button>
                ))}
              </div>
              <small>It moves up or down after two strong or two weak answers in a row.</small>
            </div>
            <label className="field" style={{ maxWidth: "10rem" }}>
              <span>Topics</span>
              <input type="number" min={1} max={6} value={topics} onChange={(e) => setTopics(Math.min(6, Math.max(1, Number(e.target.value) || 1)))} />
            </label>
          </div>

          {error && <p className="notice error" role="alert">{error}</p>}
          <div className="actions">
            <button className="btn" disabled={busy || !file || role.trim().length < 2}>
              {busy ? "Uploading…" : "Read CV and continue"}
            </button>
            <span className="faint">You can review and edit what was extracted before the interview starts.</span>
          </div>
        </form>
      </section>

      <aside className="sessions" aria-label="Previous interviews">
        <h2>Interviews</h2>
        {sessions === null ? <p className="faint">Loading…</p>
          : sessions.length === 0 ? <p className="faint">No interviews yet. The first one you set up appears here.</p>
          : sessions.map((s) => (
            <a key={s.id} className="session-link" href={s.status === "completed" ? `#/s/${s.id}/report` : `#/s/${s.id}`}>
              <span className="who" dir="auto">{s.candidate_name || "Unnamed candidate"}, {s.job_role}</span>
              <span className={`badge ${s.status}`}>{STATUS_LABEL[s.status] ?? s.status}</span>
              <span className="when">{fmtDate(s.created_at)}</span>
            </a>
          ))}
      </aside>
    </main>
  );
}
