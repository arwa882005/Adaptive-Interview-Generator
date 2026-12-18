"""SQLite storage for sessions, the full conversation, questions, answers, both evaluators'
results and the background job queue. One connection, serialized with a lock."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    status TEXT NOT NULL,              -- extracting | review | in_progress | completed | failed
    candidate_name TEXT,
    job_role TEXT,
    job_description TEXT,
    cv_text TEXT,                      -- cleared as soon as the profile is extracted
    cv_filename TEXT,
    profile_json TEXT,
    profile_meta_json TEXT,
    plan_json TEXT,
    state_json TEXT,
    closing_message TEXT,
    error TEXT
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    created_at REAL NOT NULL,
    role TEXT NOT NULL,                -- interviewer | candidate
    text TEXT NOT NULL,
    question_id INTEGER,
    task_type TEXT,
    action TEXT,
    response_type TEXT,
    meta_json TEXT
);
CREATE TABLE IF NOT EXISTS questions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    created_at REAL NOT NULL,
    seq INTEGER NOT NULL,
    topic TEXT,
    difficulty TEXT,
    text TEXT NOT NULL,
    action TEXT,
    reference_answer TEXT,
    evaluation_criteria_json TEXT,
    reference_status TEXT NOT NULL,    -- pending | ready | failed
    reference_meta_json TEXT
);
CREATE TABLE IF NOT EXISTS answers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    created_at REAL NOT NULL,
    question_id INTEGER NOT NULL,
    message_id INTEGER NOT NULL,
    text TEXT NOT NULL,
    category TEXT NOT NULL,            -- answer | unknown | unclear | off_topic | repeat_request | candidate_question
    evaluable INTEGER NOT NULL,
    history_json TEXT,                 -- exchanges before this answer (evaluation context)
    binary_json TEXT,
    binary_status TEXT NOT NULL,       -- pending | done | failed | skipped
    evaluation_json TEXT,
    evaluation_meta_json TEXT,
    evaluation_status TEXT NOT NULL,   -- pending | done | failed | skipped
    agreement TEXT,                    -- agree | disagree | NULL (not both available)
    decision_json TEXT                 -- how the next step was chosen
);
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    priority INTEGER NOT NULL,
    status TEXT NOT NULL,              -- queued | running | done | failed
    payload_json TEXT,
    error TEXT,
    created_at REAL NOT NULL,
    started_at REAL,
    finished_at REAL
);
CREATE INDEX IF NOT EXISTS ix_messages_session ON messages(session_id, id);
CREATE INDEX IF NOT EXISTS ix_questions_session ON questions(session_id, id);
CREATE INDEX IF NOT EXISTS ix_answers_session ON answers(session_id, id);
CREATE INDEX IF NOT EXISTS ix_jobs_status ON jobs(status, priority, id);
"""

_JSON_COLS = {"profile_json", "profile_meta_json", "plan_json", "state_json", "meta_json",
              "evaluation_criteria_json", "reference_meta_json", "history_json", "binary_json",
              "evaluation_json", "evaluation_meta_json", "decision_json", "payload_json"}


def _dump(v: Any) -> str | None:
    return None if v is None else json.dumps(v, ensure_ascii=False)


def _row(r: sqlite3.Row | None) -> dict[str, Any] | None:
    if r is None:
        return None
    out = {}
    for k in r.keys():
        v = r[k]
        if k in _JSON_COLS:
            out[k[:-5]] = json.loads(v) if v is not None else None
        else:
            out[k] = v
    return out


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.executescript(SCHEMA)

    # ------------------------------------------------------------------ helpers
    def _exec(self, sql: str, args: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            return self.conn.execute(sql, args)

    def _insert(self, table: str, values: dict[str, Any]) -> int:
        cols, vals = [], []
        for k, v in values.items():
            if k + "_json" in _JSON_COLS:
                cols.append(k + "_json")
                vals.append(_dump(v))
            else:
                cols.append(k)
                vals.append(v)
        sql = f"INSERT INTO {table} ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})"
        return self._exec(sql, tuple(vals)).lastrowid

    def _update(self, table: str, key: Any, values: dict[str, Any]) -> None:
        sets, vals = [], []
        for k, v in values.items():
            if k + "_json" in _JSON_COLS:
                sets.append(f"{k}_json=?")
                vals.append(_dump(v))
            else:
                sets.append(f"{k}=?")
                vals.append(v)
        self._exec(f"UPDATE {table} SET {','.join(sets)} WHERE id=?", (*vals, key))

    def _one(self, sql: str, args: tuple = ()) -> dict[str, Any] | None:
        with self._lock:
            return _row(self.conn.execute(sql, args).fetchone())

    def _all(self, sql: str, args: tuple = ()) -> list[dict[str, Any]]:
        with self._lock:
            return [_row(r) for r in self.conn.execute(sql, args).fetchall()]

    # ------------------------------------------------------------------ sessions
    def create_session(self, **values: Any) -> str:
        sid = uuid.uuid4().hex
        now = time.time()
        self._insert("sessions", {"id": sid, "created_at": now, "updated_at": now, **values})
        return sid

    def update_session(self, sid: str, **values: Any) -> None:
        self._update("sessions", sid, {**values, "updated_at": time.time()})

    def get_session(self, sid: str) -> dict[str, Any] | None:
        return self._one("SELECT * FROM sessions WHERE id=?", (sid,))

    def list_sessions(self) -> list[dict[str, Any]]:
        return self._all("SELECT id, created_at, updated_at, status, candidate_name, job_role "
                         "FROM sessions ORDER BY created_at DESC")

    def delete_session(self, sid: str) -> None:
        self._exec("DELETE FROM sessions WHERE id=?", (sid,))

    # ------------------------------------------------------------------ conversation
    def add_message(self, sid: str, role: str, text: str, **values: Any) -> int:
        return self._insert("messages", {"session_id": sid, "created_at": time.time(),
                                         "role": role, "text": text, **values})

    def messages(self, sid: str) -> list[dict[str, Any]]:
        return self._all("SELECT * FROM messages WHERE session_id=? ORDER BY id", (sid,))

    def add_question(self, sid: str, **values: Any) -> int:
        seq = (self._one("SELECT COUNT(*) AS n FROM questions WHERE session_id=?", (sid,)) or {"n": 0})["n"] + 1
        return self._insert("questions", {"session_id": sid, "created_at": time.time(), "seq": seq,
                                          "reference_status": "pending", **values})

    def update_question(self, qid: int, **values: Any) -> None:
        self._update("questions", qid, values)

    def get_question(self, qid: int) -> dict[str, Any] | None:
        return self._one("SELECT * FROM questions WHERE id=?", (qid,))

    def questions(self, sid: str) -> list[dict[str, Any]]:
        return self._all("SELECT * FROM questions WHERE session_id=? ORDER BY id", (sid,))

    def add_answer(self, sid: str, **values: Any) -> int:
        return self._insert("answers", {"session_id": sid, "created_at": time.time(), **values})

    def update_answer(self, aid: int, **values: Any) -> None:
        self._update("answers", aid, values)

    def get_answer(self, aid: int) -> dict[str, Any] | None:
        return self._one("SELECT * FROM answers WHERE id=?", (aid,))

    def answers(self, sid: str) -> list[dict[str, Any]]:
        return self._all("SELECT * FROM answers WHERE session_id=? ORDER BY id", (sid,))

    # ------------------------------------------------------------------ jobs
    def add_job(self, sid: str, kind: str, priority: int, payload: dict[str, Any]) -> int:
        return self._insert("jobs", {"session_id": sid, "kind": kind, "priority": priority,
                                     "status": "queued", "payload": payload, "created_at": time.time()})

    def update_job(self, jid: int, **values: Any) -> None:
        self._update("jobs", jid, values)

    def get_job(self, jid: int) -> dict[str, Any] | None:
        return self._one("SELECT * FROM jobs WHERE id=?", (jid,))

    def jobs(self, sid: str, statuses: tuple[str, ...] = ("queued", "running")) -> list[dict[str, Any]]:
        q = ",".join("?" * len(statuses))
        return self._all(f"SELECT * FROM jobs WHERE session_id=? AND status IN ({q}) ORDER BY id",
                         (sid, *statuses))

    def unfinished_jobs(self) -> list[dict[str, Any]]:
        return self._all("SELECT * FROM jobs WHERE status IN ('queued','running') ORDER BY priority, id")

    def queued_ahead(self, jid: int, priority: int) -> int:
        r = self._one("SELECT COUNT(*) AS n FROM jobs WHERE status IN ('queued','running') AND "
                      "(priority < ? OR (priority = ? AND id < ?))", (priority, priority, jid))
        return r["n"] if r else 0
