import { useState, type KeyboardEvent } from "react";
import { api } from "../api";
import { useElapsed } from "../hooks";
import type { Difficulty, SessionView } from "../types";

function ChipList({ items, onChange, label, placeholder }: { items: string[]; onChange: (v: string[]) => void; label: string; placeholder: string }) {
  const [draft, setDraft] = useState("");
  const add = () => {
    const v = draft.trim();
    if (v && !items.some((i) => i.toLowerCase() === v.toLowerCase())) onChange([...items, v]);
    setDraft("");
  };
  const key = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Enter" || e.key === ",") { e.preventDefault(); add(); }
  };
  return (
    <div className="chips" aria-label={label}>
      {items.map((it) => (
        <span className="chip" key={it} dir="auto">
          {it}
          <button type="button" aria-label={`Remove ${it}`} onClick={() => onChange(items.filter((x) => x !== it))}>×</button>
        </span>
      ))}
      <span className="chip add">
        <input type="text" value={draft} onChange={(e) => setDraft(e.target.value)} onKeyDown={key} onBlur={add}
          placeholder={placeholder} aria-label={`Add to ${label}`} maxLength={80} dir="auto" />
      </span>
    </div>
  );
}

const SOURCE_NOTE: Record<string, string> = {
  llm: "Extracted from the CV by the base language model.",
  "llm+rules": "Extracted by the base language model; missing fields were filled from the CV's sections.",
  rules: "Extracted from the CV's sections and keywords.",
};

export default function Review({ s, onChange }: { s: SessionView; onChange: (s: SessionView) => void }) {
  const extracting = s.status === "extracting";
  const elapsed = useElapsed(extracting);
  const [name, setName] = useState(s.candidate_name ?? "");
  const [role, setRole] = useState(s.job_role);
  const [skills, setSkills] = useState(s.profile.skills ?? []);
  const [projects, setProjects] = useState(s.profile.projects ?? []);
  const [topics, setTopics] = useState(s.plan.topics);
  const [difficulty, setDifficulty] = useState<Difficulty>(s.plan.difficulty);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [synced, setSynced] = useState(s.status);

  // When extraction finishes, take the extracted values.
  if (synced !== s.status) {
    setSynced(s.status);
    setName(s.candidate_name ?? ""); setRole(s.job_role);
    setSkills(s.profile.skills ?? []); setProjects(s.profile.projects ?? []); setTopics(s.plan.topics);
  }

  if (extracting) {
    return (
      <main className="narrow review">
        <header>
          <h1>Reading the CV</h1>
          <p>{s.models.ready ? "The language model is pulling out skills and projects. This usually takes under a minute." :
            "Waiting for the models to finish loading first, about 2 minutes after the server starts."}</p>
        </header>
        <div className="writing"><span className="bars"><i /><i /><i /></span>{elapsed}s</div>
      </main>
    );
  }

  const move = (i: number, d: -1 | 1) => {
    const t = [...topics];
    [t[i], t[i + d]] = [t[i + d], t[i]];
    setTopics(t);
  };
  const unused = [...skills, ...projects].filter((x) => !topics.includes(x));

  const start = async () => {
    setBusy(true); setError(null);
    try {
      await api.updateProfile(s.id, { candidate_name: name.trim(), job_role: role.trim(), skills, projects, topics, difficulty });
      onChange(await api.start(s.id));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      setBusy(false);
    }
  };

  return (
    <main className="narrow review">
      <header>
        <h1>Check the profile before starting</h1>
        <p>The interviewer only uses what is listed here. Remove anything wrong and add anything missing.</p>
      </header>

      <section className="panel">
        <div className="row">
          <label className="field"><span>Candidate name</span>
            <input type="text" value={name} onChange={(e) => setName(e.target.value)} maxLength={120} dir="auto" /></label>
          <label className="field"><span>Job role</span>
            <input type="text" value={role} onChange={(e) => setRole(e.target.value)} maxLength={120} /></label>
        </div>
        <div className="field"><span>Skills</span>
          <ChipList items={skills} onChange={setSkills} label="skills" placeholder="Add a skill" /></div>
        <div className="field"><span>Projects</span>
          <ChipList items={projects} onChange={setProjects} label="projects" placeholder="Add a project" /></div>
        {s.profile_source && <p className="source-note">{SOURCE_NOTE[s.profile_source]}
          {s.profile_notes.dropped_ungrounded?.length ? ` Left out because they are not in the CV: ${s.profile_notes.dropped_ungrounded.join(", ")}.` : ""}</p>}
      </section>

      <section className="panel">
        <h2>Interview topics, in order</h2>
        {topics.length === 0 ? <p className="faint">Add at least one topic from the skills below.</p> : (
          <ol className="topics">
            {topics.map((t, i) => (
              <li key={t}>
                <span dir="auto">{t}</span>
                <button type="button" aria-label={`Move ${t} up`} disabled={i === 0} onClick={() => move(i, -1)}>↑</button>
                <button type="button" aria-label={`Move ${t} down`} disabled={i === topics.length - 1} onClick={() => move(i, 1)}>↓</button>
                <button type="button" aria-label={`Remove ${t}`} onClick={() => setTopics(topics.filter((x) => x !== t))}>×</button>
              </li>
            ))}
          </ol>
        )}
        {unused.length > 0 && topics.length < 6 && (
          <div className="field"><small>Add a topic</small>
            <div className="suggest">{unused.map((u) => <button type="button" key={u} dir="auto" onClick={() => setTopics([...topics, u])}>+ {u}</button>)}</div>
          </div>
        )}
        <div className="field"><span>Starting difficulty</span>
          <div className="segmented" role="group" aria-label="Starting difficulty">
            {(["beginner", "intermediate", "advanced"] as Difficulty[]).map((d) => (
              <button type="button" key={d} aria-pressed={difficulty === d} onClick={() => setDifficulty(d)}>{d[0].toUpperCase() + d.slice(1)}</button>
            ))}
          </div>
        </div>
      </section>

      {error && <p className="notice error" role="alert">{error}</p>}
      {!s.models.ready && <p className="notice">The models are still loading. You can start now; the first question appears once they are ready.</p>}
      <div className="actions">
        <button className="btn" onClick={start} disabled={busy || topics.length === 0 || role.trim().length < 2}>
          {busy ? "Starting…" : "Start interview"}
        </button>
        <a className="btn quiet" href="#/">Back</a>
      </div>
    </main>
  );
}
