import { useState } from "react";
import { api } from "../api";
import { fmtDate, go, usePolling } from "../hooks";
import type { Report, ReportAnswer } from "../types";

const VERDICT: Record<string, string> = {
  correct: "Correct", partially_correct: "Partially correct", incorrect: "Incorrect", irrelevant: "Irrelevant",
};
const CATEGORY: Record<string, string> = {
  unknown: "Said they did not know",
  unclear: "Very short or unclear reply",
  repeat_request: "Asked to repeat the question (not evaluated)",
  candidate_question: "Asked the interviewer a question (not evaluated)",
};
const NEXT: Record<string, string> = {
  interview_opening: "Opening", follow_up_generation: "Follow-up", deeper_exploration_generation: "Went deeper",
  topic_transition_generation: "Moved to the next topic", question_rephrasing: "Rephrased the question",
  off_topic_handling: "Redirected to the question", unknown_answer_handling: "Gave a hint",
  unclear_response_handling: "Asked for more", candidate_question_handling: "Answered the candidate",
  interview_closing: "Closed the interview",
};

function Score({ label, v }: { label: string; v: number }) {
  return (
    <div className="score">
      <span>{label}</span>
      <span className="track-bar" role="img" aria-label={`${label} ${v.toFixed(2)}`}><i style={{ width: `${Math.round(v * 100)}%` }} /></span>
      <span>{v.toFixed(2)}</span>
    </div>
  );
}

function Structured({ a }: { a: ReportAnswer }) {
  const e = a.evaluation;
  return (
    <div className="verdict structured">
      <h4>Structured evaluator</h4>
      {e ? (
        <>
          <p className="label">{VERDICT[e.verdict]}</p>
          <div className="scores">
            <Score label="Overall score" v={e.score} />
            <Score label="Technical correctness" v={e.technical_correctness} />
            <Score label="Relevance" v={e.relevance} />
            <Score label="Completeness" v={e.completeness} />
          </div>
          <p dir="auto">{e.reason}</p>
          {e.missing_points.length > 0 && <div><p className="faint">Missing points</p><ul>{e.missing_points.map((m) => <li key={m} dir="auto">{m}</li>)}</ul></div>}
          {a.evaluation_repaired && <span className="flag" title="The model left its JSON unterminated or added a stray character; only that was fixed, no value was changed.">Output format repaired</span>}
        </>
      ) : a.evaluation_status === "pending" ? <p className="faint">Evaluating…</p>
        : a.evaluation_status === "skipped" ? <p className="faint">Not evaluated</p>
        : <p className="faint">Evaluation failed{a.evaluation_error ? `: ${a.evaluation_error}` : ""}</p>}
    </div>
  );
}

function Binary({ a }: { a: ReportAnswer }) {
  const b = a.binary;
  return (
    <div className="verdict binary">
      <h4>Binary classifier</h4>
      {b ? (
        <>
          <p className="label">{b.display_label}</p>
          {b.rule ? <p className="faint">Decided by rule: empty answer.</p>
            : b.prob_correct_uncalibrated !== null && <p className="faint">Model confidence for "Correct": {b.prob_correct_uncalibrated.toFixed(2)} (uncalibrated)</p>}
          {b.needs_review && <p className="faint">Marked for human review, as in the original model.</p>}
        </>
      ) : a.binary_status === "skipped" ? <p className="faint">Not evaluated</p>
        : a.binary_status === "pending" ? <p className="faint">Waiting…</p>
        : <p className="faint">Classification failed</p>}
    </div>
  );
}

export default function ReportScreen({ id }: { id: string }) {
  const { data: r, error } = usePolling<Report>(() => api.report(id), (d) => !d || !d.complete, 4000);
  const [deleting, setDeleting] = useState(false);

  if (!r) return <main className="narrow">{error ? <p className="notice error">{error}</p> : <p className="faint">Loading report…</p>}</main>;
  const s = r.summary;
  const compared = r.items.flatMap((i) => i.answers).filter((a) => a.agreement).length;

  const remove = async () => {
    if (!window.confirm("Delete this interview and every answer and evaluation stored for it? This cannot be undone.")) return;
    setDeleting(true);
    try { await api.remove(id); go("/"); } catch (e) { window.alert(e instanceof Error ? e.message : String(e)); setDeleting(false); }
  };

  return (
    <main className="report">
      <div className="report-head">
        <div>
          <h1 dir="auto">{r.session.candidate_name || "Candidate"}, {r.session.job_role}</h1>
          <p>{fmtDate(r.session.created_at)}. {r.complete ? "All answers evaluated." :
            r.session.status !== "completed" ? "Interview still in progress." : `${s.evaluations_pending} evaluation${s.evaluations_pending === 1 ? "" : "s"} still running; this page updates by itself.`}</p>
        </div>
        <div className="actions no-print">
          <button className="btn quiet" onClick={() => window.print()}>Print</button>
          <button className="btn danger" onClick={remove} disabled={deleting}>Delete interview</button>
        </div>
      </div>

      <div className="tally">
        <section className="structured">
          <h3>Structured evaluator</h3>
          <p className="big">{s.structured_mean_score === null ? "–" : s.structured_mean_score.toFixed(2)}</p>
          <p className="faint">mean score (0 to 1) over {s.answers_evaluated} answer{s.answers_evaluated === 1 ? "" : "s"}</p>
          <ul>{Object.entries(s.structured_verdicts).map(([k, v]) => <li key={k}>{VERDICT[k]}: {v}</li>)}</ul>
        </section>
        <section className="binary">
          <h3>Binary classifier</h3>
          <p className="big">{s.binary_correct} / {s.binary_correct + s.binary_not_fully_correct}</p>
          <p className="faint">answers classified Correct; the rest Not Fully Correct</p>
        </section>
        <section className="agreement">
          <h3>Agreement</h3>
          <p className="big">{s.disagreements}</p>
          <p className="faint">disagreement{s.disagreements === 1 ? "" : "s"} out of {compared} answer{compared === 1 ? "" : "s"} scored by both. Neither model overrides the other.</p>
          {s.evaluations_failed > 0 && <p className="faint">{s.evaluations_failed} evaluation{s.evaluations_failed === 1 ? "" : "s"} failed.</p>}
        </section>
      </div>

      <div className="legend" aria-hidden="true">
        <span className="l-s">Structured evaluator</span><span className="l-b">Binary classifier</span><span className="l-d">The two disagree</span>
      </div>

      {r.items.map((it) => {
        const dis = it.answers.some((a) => a.agreement === "disagree");
        const agree = !dis && it.answers.some((a) => a.agreement === "agree");
        return (
          <article key={it.question_id} className={`q ${dis ? "disagree" : agree ? "agree" : ""}`}>
            <p className="q-meta">Question {it.seq}, {it.topic}, {it.difficulty} level</p>
            <p className="q-text" dir="auto">{it.question}</p>
            <details className="ref">
              <summary>Reference answer and criteria</summary>
              {it.reference_status === "ready" ? (
                <div>
                  <p dir="auto">{it.reference_answer}</p>
                  <ul>{it.evaluation_criteria?.map((c) => <li key={c} dir="auto">{c}</li>)}</ul>
                  <p className="faint">Written by the base model with both adapters disabled.</p>
                </div>
              ) : <div><p className="faint">{it.reference_status === "pending" ? "Being written…" : "Could not be generated."}</p></div>}
            </details>
            {it.answers.length === 0 && <p className="faint">No answer.</p>}
            {it.answers.map((a) => (
              <div className="answer" key={a.answer_id}>
                <div className="answer-text" dir="auto">
                  <small>{CATEGORY[a.category] ?? "Answer"}</small>
                  {a.text}
                </div>
                {a.evaluable && (
                  <div className="verdicts">
                    <Structured a={a} />
                    <span className={`versus ${a.agreement === "disagree" ? "disagree" : ""}`}>
                      {a.agreement === "disagree" ? "Disagree" : a.agreement === "agree" ? "Agree" : ""}
                    </span>
                    <Binary a={a} />
                  </div>
                )}
                {a.decision && <p className="decision">Next step: {NEXT[a.decision.task_type] ?? a.decision.task_type} ({a.decision.reason}).</p>}
              </div>
            ))}
          </article>
        );
      })}

      {r.closing_message && (
        <section className="q"><p className="q-meta">Closing message</p><p dir="auto">{r.closing_message}</p></section>
      )}

      <details>
        <summary>Full transcript</summary>
        <div className="transcript">
          {r.transcript.map((t, i) => <p key={i} dir="auto"><b>{t.role === "interviewer" ? "Interviewer" : "Candidate"}</b>{t.text}</p>)}
        </div>
      </details>
      <ul className="faint">{r.notes.map((n) => <li key={n}>{n}</li>)}</ul>
    </main>
  );
}
