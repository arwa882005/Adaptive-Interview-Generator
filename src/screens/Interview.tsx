import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { api } from "../api";
import { useElapsed } from "../hooks";
import type { SessionView } from "../types";

const KIND: Record<string, string> = {
  initial_question: "Opening question",
  follow_up: "Follow-up",
  deeper_exploration: "Going deeper",
  next_topic: "New topic",
  move_to_next_topic: "New topic",
  rephrase_question: "Same question, asked differently",
  redirect_to_question: "Back to the question",
  provide_hint: "A hint",
  request_retry: "Could you say more?",
  clarification: "Clarification",
  ask_clarification: "Clarification",
  answer_candidate_question: "Answer to your question",
  end_interview: "Closing",
};

export default function Interview({ s, onChange, connectionError }: { s: SessionView; onChange: (s: SessionView) => void; connectionError: string | null }) {
  const draftKey = `draft:${s.id}`;
  const [draft, setDraft] = useState(() => sessionStorage.getItem(draftKey) ?? "");
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const waiting = s.awaiting === "interviewer";
  const elapsed = useElapsed(waiting);
  const logRef = useRef<HTMLDivElement>(null);
  const boxRef = useRef<HTMLTextAreaElement>(null);
  const done = s.status === "completed";

  useEffect(() => { sessionStorage.setItem(draftKey, draft); }, [draft, draftKey]);
  useEffect(() => { logRef.current?.scrollTo({ top: logRef.current.scrollHeight }); }, [s.messages.length]);
  useEffect(() => { if (s.awaiting === "candidate") boxRef.current?.focus(); }, [s.awaiting]);

  const last = [...s.messages].reverse().find((m) => m.role === "interviewer");
  const earlier = last && !waiting ? s.messages.filter((m) => m.id !== last.id) : s.messages;
  const ti = s.progress.topic_index ?? 0;

  const send = async () => {
    const text = draft.trim();
    if (!text || sending || s.awaiting !== "candidate") return;
    setSending(true); setError(null);
    try {
      const v = await api.answer(s.id, text);
      setDraft(""); sessionStorage.removeItem(draftKey);
      onChange(v);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setSending(false);
    }
  };
  const key = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); send(); }
  };
  const end = async () => {
    if (!window.confirm("End the interview now? The interviewer will close the conversation and the report will be prepared.")) return;
    try { onChange(await api.end(s.id)); } catch (e) { setError(e instanceof Error ? e.message : String(e)); }
  };
  const retry = async () => {
    try { onChange(await api.retry(s.id)); } catch (e) { setError(e instanceof Error ? e.message : String(e)); }
  };

  return (
    <main className="interview">
      <aside className="track" aria-label="Interview progress">
        <div>
          <p className="role" dir="auto">{s.candidate_name || "Candidate"}</p>
          <p className="muted">{s.job_role}</p>
        </div>
        <ol className="topic-path" aria-label="Topics">
          {s.plan.topics.map((t, i) => (
            <li key={t} dir="auto" className={done || i < ti ? "done" : i === ti ? "current" : ""} aria-current={!done && i === ti ? "step" : undefined}>{t}</li>
          ))}
        </ol>
        <p className="meter">
          Question {s.progress.questions_asked} of up to {s.progress.max_questions}
          {s.progress.difficulty ? `, ${s.progress.difficulty} level` : ""}
        </p>
        {earlier.length > 0 && (
          <div className="log" ref={logRef} aria-label="Conversation so far">
            {earlier.map((m) => (
              <div key={m.id} className={`turn ${m.role}`}>
                <b>{m.role === "interviewer" ? "Interviewer" : "You"}</b>
                <p dir="auto">{m.text}</p>
              </div>
            ))}
          </div>
        )}
      </aside>

      <section className="stage">
        {waiting ? (
          <div className="prompt waiting" aria-live="polite">
            <p className="kind">The interviewer is preparing the next message.</p>
            <div className="writing">
              <span className="bars" aria-hidden="true"><i /><i /><i /></span>
              {!s.models.ready ? "Waiting for the models to finish loading…"
                : `Writing… ${elapsed}s${s.queue_position ? `, after ${s.queue_position} background task${s.queue_position > 1 ? "s" : ""}` : ""}`}
            </div>
            <p className="faint">This usually takes 20 to 60 seconds on this machine.</p>
          </div>
        ) : last ? (
          <div className="prompt reveal" key={last.id} aria-live="polite">
            <p className="kind">{KIND[last.action ?? ""] ?? "Interviewer"}</p>
            <p className="question" dir="auto">{last.text}</p>
          </div>
        ) : null}

        {(s.error || connectionError) && (
          <div className="notice error" role="alert">
            {s.error ? <>The last step failed: {s.error} <button className="btn quiet" onClick={retry}>Try again</button></> : connectionError}
          </div>
        )}
        {error && <p className="notice error" role="alert">{error}</p>}

        {done ? (
          <div className="done-card">
            <p className="muted">The interview is over. {s.evaluations_pending > 0
              ? `${s.evaluations_pending} answer${s.evaluations_pending > 1 ? "s are" : " is"} still being evaluated; the report fills in as they finish.`
              : "Every answer has been evaluated."}</p>
            <div className="actions"><a className="btn" href={`#/s/${s.id}/report`}>Open the report</a><a className="btn quiet" href="#/">All interviews</a></div>
          </div>
        ) : (
          <div className="composer">
            <label className="sr-only" htmlFor="answer">Your answer</label>
            <textarea id="answer" ref={boxRef} dir="auto" value={draft} maxLength={4000}
              onChange={(e) => setDraft(e.target.value)} onKeyDown={key} disabled={waiting}
              placeholder="اكتب إجابتك هنا… Write in Arabic, English or both." />
            <div className="bar">
              <span className="faint">{draft.length > 3500 ? `${4000 - draft.length} characters left` : "Ctrl + Enter sends your answer"}</span>
              <div className="actions">
                <button className="btn quiet" onClick={end} disabled={waiting}>End interview</button>
                <button className="btn" onClick={send} disabled={waiting || sending || !draft.trim()}>{sending ? "Sending…" : "Send answer"}</button>
              </div>
            </div>
          </div>
        )}
      </section>
    </main>
  );
}
