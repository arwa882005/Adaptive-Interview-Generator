// Mirrors the backend contract in app/backend/README.md.
export type Difficulty = "beginner" | "intermediate" | "advanced";
export type Status = "extracting" | "review" | "in_progress" | "completed" | "failed";

export interface Profile {
  candidate_name: string | null;
  skills: string[];
  projects: string[];
  experience_years: number | null;
  summary: string | null;
}

export interface Message {
  id: number;
  role: "interviewer" | "candidate";
  text: string;
  created_at: number;
  action: string | null;
  task_type: string | null;
}

export interface SessionView {
  id: string;
  status: Status;
  created_at: number;
  updated_at: number;
  candidate_name: string | null;
  job_role: string;
  job_description: string;
  cv_filename: string;
  profile: Profile;
  profile_source: "llm" | "llm+rules" | "rules" | null;
  profile_notes: { fields_from_rules?: string[] | null; dropped_ungrounded?: string[] | null; error?: string | null };
  plan: { difficulty: Difficulty; num_topics: number; topics: string[] };
  progress: { topic_index: number | null; questions_asked: number; max_questions: number; difficulty: Difficulty | null };
  messages: Message[];
  awaiting: "profile" | "interviewer" | "candidate" | null;
  queue_position: number | null;
  evaluations_pending: number;
  error: string | null;
  closing_message: string | null;
  models: { ready: boolean; mock: boolean };
}

export interface SessionSummary {
  id: string;
  created_at: number;
  updated_at: number;
  status: Status;
  candidate_name: string | null;
  job_role: string;
}

export interface BinaryResult {
  label: "correct" | "not_fully_correct";
  display_label: "Correct" | "Not Fully Correct";
  is_fully_correct: boolean;
  prob_correct_uncalibrated: number | null;
  rule: string | null;
  needs_review: boolean;
}

export interface Evaluation {
  score: number;
  verdict: "correct" | "partially_correct" | "incorrect" | "irrelevant";
  technical_correctness: number;
  relevance: number;
  completeness: number;
  reason: string;
  missing_points: string[];
}

export type JobStatus = "pending" | "done" | "failed" | "skipped";

export interface ReportAnswer {
  answer_id: number;
  text: string;
  category: string;
  evaluable: boolean;
  binary: BinaryResult | null;
  binary_status: JobStatus;
  evaluation: Evaluation | null;
  evaluation_status: JobStatus;
  evaluation_repaired: boolean;
  evaluation_error: string | null;
  agreement: "agree" | "disagree" | null;
  decision: { task_type: string; reason: string; signal: string | null } | null;
}

export interface ReportItem {
  question_id: number;
  seq: number;
  topic: string;
  difficulty: Difficulty;
  question: string;
  action: string;
  reference_answer: string | null;
  evaluation_criteria: string[] | null;
  reference_status: "pending" | "ready" | "failed";
  answers: ReportAnswer[];
}

export interface Report {
  session: { id: string; status: Status; candidate_name: string | null; job_role: string; created_at: number; updated_at: number };
  profile: Profile;
  plan: SessionView["plan"];
  closing_message: string | null;
  complete: boolean;
  summary: {
    questions_asked: number;
    answers: number;
    answers_evaluated: number;
    evaluations_pending: number;
    evaluations_failed: number;
    evaluations_repaired: number;
    structured_mean_score: number | null;
    structured_verdicts: Record<Evaluation["verdict"], number>;
    binary_correct: number;
    binary_not_fully_correct: number;
    disagreements: number;
  };
  items: ReportItem[];
  transcript: { role: "interviewer" | "candidate"; text: string; created_at: number }[];
  notes: string[];
}

export interface Health {
  status: string;
  evaluation_timing: string;
  models: {
    qwen: "not_loaded" | "loading" | "ready" | "failed";
    binary: "not_loaded" | "loading" | "ready" | "failed";
    error: string | null;
    mock: boolean;
    memory?: { device: string; allocated_gb?: number; free_gb?: number; total_gb?: number };
  };
  worker: { busy: boolean; current_kind: string | null };
}
