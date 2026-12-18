"""Interview orchestration.

Per candidate answer (job "next_turn", highest priority because the candidate is waiting):
  1. make sure the active question has its reference answer + criteria (base model),
  2. Model 3 (binary classifier, CPU) scores the answer,
  3. optionally Model 2 (structured evaluator) scores it first (EVALUATION_TIMING),
  4. the policy picks the generator task type, Model 1 writes the next message,
  5. remaining work is queued: reference for a new question, structured evaluation.

Both evaluators' outputs are stored separately; disagreements are recorded, never resolved
by overriding one model with the other.
"""
from __future__ import annotations

import logging
import re
import time
from typing import Any

from ais_core import prompts
from ais_core.config import CONFIG
from ais_core.llm import EVALUATION, GENERATION

from . import aux_prompts
from .cv_parser import CVParseError, rule_profile, validate_and_extract
from .db import Store
from .models import EXPECTED_ACTION, JobWorker, ModelHub
from .settings import DIFFICULTIES, AppSettings

log = logging.getLogger("ais.engine")

P_TURN, P_PROFILE, P_REFERENCE, P_EVALUATE = 0, 1, 2, 3
NEW_QUESTION_ACTIONS = {"initial_question", "deeper_exploration", "next_topic", "follow_up", "move_to_next_topic"}
SAME_QUESTION_ACTIONS = {"rephrase_question", "redirect_to_question", "provide_hint", "request_retry",
                         "answer_candidate_question", "clarification", "ask_clarification"}
NON_EVALUABLE = {"repeat_request", "candidate_question"}
CLOSING_TOPIC = "Interview Closing"  # the topic value used by the closing records in training
FALLBACK_TEXT = "ممكن توضح إجابتك أكتر شوية؟"


def _recover_python_dict(raw: str, parsed: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    """The generator occasionally writes its JSON as a Python dict (single quotes). The
    notebook parser (kept unchanged) rejects that, so recover it here with
    ast.literal_eval, which only evaluates literals, and flag it."""
    import ast
    m = re.search(r"\{.*\}", str(raw), flags=re.S)
    if not m:
        return parsed, None
    try:
        obj = ast.literal_eval(m.group())
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return parsed, None
    if not isinstance(obj, dict) or not isinstance(obj.get("response"), str) or not obj["response"].strip():
        return parsed, None
    return {"valid_json": False, "response_type": obj.get("response_type"),
            "action": obj.get("action", "unknown"), "response": obj["response"].strip()}, "python_dict_literal"


class EngineError(Exception):
    """A request that cannot be served in the session's current state (HTTP 409/422)."""

    def __init__(self, message: str, status: int = 409):
        super().__init__(message)
        self.status = status


# ------------------------------------------------------------------------ message rules
def _norm_ar(text: str) -> str:
    t = text.lower()
    t = re.sub("[أإآ]", "ا", t)
    t = t.replace("ى", "ي").replace("ة", "ه").replace("’", "'")
    t = re.sub(r"[ً-ْـ]", "", t)  # harakat, tatweel
    return re.sub(r"\s+", " ", t).strip()


_REPEAT = ["ممكن تعيد", "عيد السؤال", "تعيد السؤال", "اعد السؤال", "مش فاهم السؤال", "مش فاهمه السؤال",
           "وضح السؤال", "توضح السؤال", "يعني ايه السؤال", "قصدك ايه", "تقصد ايه", "مش واضح", "repeat",
           "say that again", "rephrase", "understand the question", "what do you mean", "can you clarify",
           "could you clarify", "explain the question"]
_UNKNOWN = ["مش عارف", "مش عارفه", "معرفش", "ماعرفش", "مش فاكر", "مش متاكد", "لا اعرف", "معنديش فكره",
            "ماليش فكره", "مليش فكره", "معنديش اجابه", "i don't know", "i dont know", "idk", "no idea",
            "not sure", "don't remember", "dont remember", "i have no clue", "no clue"]
_CANDIDATE_Q = ["مرتب", "راتب", "salary", "الشركه", "company", "الوظيفه", "the role", "position", "remote",
                "ريموت", "الفريق", "team", "benefits", "مميزات", "المقابله", "interview", "next step",
                "الخطوه الجايه", "مواعيد", "ساعات العمل", "working hours", "office", "المكتب", "contract", "عقد"]


def classify_message(text: str) -> str:
    t = _norm_ar(text)
    words = t.split()
    if not re.search(r"\w", t):
        return "unclear"
    if len(words) <= 15 and any(p in t for p in _REPEAT):
        return "repeat_request"
    if len(words) <= 10 and any(p in t for p in _UNKNOWN):
        return "unknown"
    if t.rstrip().endswith(("?", "؟")) and len(words) <= 25 and any(p in t for p in _CANDIDATE_Q):
        return "candidate_question"
    if len(words) <= 2:
        return "unclear"
    return "answer"


# ------------------------------------------------------------------------ policy
def decide_next(*, category: str, signal: str | None, state: dict[str, Any], plan: dict[str, Any],
                settings: AppSettings, force_close: bool = False) -> dict[str, Any]:
    """Pick the generator task type. Pure function of the current state (unit-tested)."""
    topics = plan.get("topics") or []
    qid = str(state.get("active_question_id"))
    c = state.get("counters", {}).get(qid, {})
    last_topic = state["topic_index"] >= len(topics) - 1
    budget_left = state["total_questions"] < settings.max_questions_total
    room_in_topic = state["questions_in_topic"] < settings.max_questions_per_topic

    def move_on(reason: str) -> dict[str, Any]:
        if not last_topic and budget_left:
            return {"task_type": "topic_transition_generation", "reason": reason, "advance_topic": True}
        return {"task_type": "interview_closing", "reason": reason + "; no topics or question budget left"}

    if force_close:
        return {"task_type": "interview_closing", "reason": "ended by user"}
    if category == "repeat_request":
        return ({"task_type": "question_rephrasing", "reason": "candidate asked to repeat/rephrase"}
                if c.get("rephrase", 0) < 2 else move_on("question already rephrased twice"))
    if category == "candidate_question":
        return ({"task_type": "candidate_question_handling", "reason": "candidate asked a question"}
                if c.get("candidate_question", 0) < 2 else move_on("two candidate questions on this question"))
    if category == "unknown":
        return ({"task_type": "unknown_answer_handling", "reason": "candidate does not know; offer a hint"}
                if c.get("hint", 0) < 1 else move_on("still unknown after a hint"))
    if category == "unclear":
        return ({"task_type": "unclear_response_handling", "reason": "answer too short or unclear"}
                if c.get("retry", 0) < 1 else move_on("still unclear after a retry"))
    if signal == "irrelevant":
        return ({"task_type": "off_topic_handling", "reason": "structured evaluator: irrelevant answer"}
                if c.get("redirect", 0) < 1 else move_on("irrelevant again after a redirect"))
    if not budget_left:
        return {"task_type": "interview_closing", "reason": "question budget reached"}
    if signal == "correct":
        return ({"task_type": "deeper_exploration_generation", "reason": "answer judged correct; go deeper"}
                if room_in_topic else move_on("topic question limit reached"))
    # not fully correct, or no signal available
    return ({"task_type": "follow_up_generation", "reason": "answer not fully correct; follow up"}
            if room_in_topic and c.get("follow_up", 0) < 1 else move_on("already followed up / topic limit"))


COUNTER_FOR_TASK = {"question_rephrasing": "rephrase", "candidate_question_handling": "candidate_question",
                    "unknown_answer_handling": "hint", "unclear_response_handling": "retry",
                    "off_topic_handling": "redirect", "follow_up_generation": "follow_up"}


class InterviewEngine:
    def __init__(self, store: Store, hub: ModelHub, worker: JobWorker, settings: AppSettings):
        self.store, self.hub, self.worker, self.s = store, hub, worker, settings
        worker.handlers.update({"extract_profile": self._job_extract_profile, "next_turn": self._job_next_turn,
                                "reference": self._job_reference, "evaluate": self._job_evaluate})
        worker.on_failure = self._on_job_failure

    # ================================================================== session setup
    def create_session(self, *, filename: str, data: bytes, job_role: str, job_description: str,
                       candidate_name: str | None, difficulty: str | None, num_topics: int | None) -> str:
        text = validate_and_extract(filename, data, max_mb=self.s.max_upload_mb, max_chars=self.s.max_cv_chars)
        difficulty = difficulty or self.s.default_difficulty
        if difficulty not in DIFFICULTIES:
            raise EngineError(f"difficulty must be one of {DIFFICULTIES}", 422)
        n = num_topics or self.s.default_num_topics
        if not 1 <= n <= 6:
            raise EngineError("num_topics must be between 1 and 6", 422)
        rules = rule_profile(text)
        use_llm = self.s.llm_profile_extraction
        plan = {"difficulty": difficulty, "num_topics": n,
                "topics": aux_prompts.suggest_topics(rules["skills"], rules["projects"], job_description, n)}
        sid = self.store.create_session(
            status="extracting" if use_llm else "review", candidate_name=candidate_name or rules["candidate_name"],
            job_role=job_role, job_description=job_description, cv_text=text if use_llm else None,
            cv_filename=(filename or "")[-120:], profile=rules,
            profile_meta={"source": "rules", "user_supplied_name": bool(candidate_name)}, plan=plan)
        if use_llm:
            self.worker.submit(sid, "extract_profile", P_PROFILE, {})
        log.info("session %s created", sid)
        return sid

    def _job_extract_profile(self, job: dict[str, Any]) -> None:
        s = self._session(job["session_id"])
        if s["status"] != "extracting":
            return
        cv = s["cv_text"] or ""
        r = self.hub.qwen.generate(aux_prompts.build_profile_prompt(cv[: self.s.profile_cv_chars]), adapter=None,
                                   max_new_tokens=self.s.profile_max_new_tokens)
        llm, meta = aux_prompts.parse_profile_output(r.text, cv)
        rules = s["profile"]
        merged, from_rules = {}, []
        for key in ("candidate_name", "skills", "projects", "experience_years", "summary"):
            v = (llm or {}).get(key)
            if v in (None, [], ""):
                v = rules.get(key)
                if v not in (None, [], ""):
                    from_rules.append(key)
            merged[key] = v
        from_llm = [k for k in merged if llm and llm.get(k) not in (None, [], "")]
        source = ("llm" if not from_rules else "llm+rules") if from_llm else "rules"
        profile_meta = {"source": source, "fields_from_rules": from_rules,
                        "dropped_ungrounded": meta.get("dropped_ungrounded", []), "error": meta.get("error"),
                        "model": self.hub.model_label, "seconds": round(r.seconds, 1),
                        "user_supplied_name": s["profile_meta"].get("user_supplied_name")}
        plan = {**s["plan"], "topics": aux_prompts.suggest_topics(
            merged["skills"] or [], merged["projects"] or [], s["job_description"], s["plan"]["num_topics"])}
        name = s["candidate_name"] if s["profile_meta"].get("user_supplied_name") else (merged["candidate_name"] or s["candidate_name"])
        self.store.update_session(s["id"], status="review", cv_text=None, profile=merged,
                                  profile_meta=profile_meta, plan=plan, candidate_name=name)

    def update_profile(self, sid: str, edits: dict[str, Any]) -> None:
        s = self._session(sid)
        if s["status"] != "review":
            raise EngineError("The profile can only be edited before the interview starts.")
        profile, plan, cols = dict(s["profile"]), dict(s["plan"]), {}
        for key in ("skills", "projects"):
            if key in edits and edits[key] is not None:
                profile[key] = edits[key]
        if edits.get("topics") is not None:
            if not 1 <= len(edits["topics"]) <= 6:
                raise EngineError("Choose between 1 and 6 topics.", 422)
            plan["topics"], plan["num_topics"] = edits["topics"], len(edits["topics"])
        if edits.get("difficulty") is not None:
            if edits["difficulty"] not in DIFFICULTIES:
                raise EngineError(f"difficulty must be one of {DIFFICULTIES}", 422)
            plan["difficulty"] = edits["difficulty"]
        for key in ("candidate_name", "job_role", "job_description"):
            if edits.get(key) is not None:
                cols[key] = edits[key]
        self.store.update_session(sid, profile=profile, plan=plan, **cols)

    def start(self, sid: str) -> None:
        s = self._session(sid)
        if s["status"] != "review":
            raise EngineError("The interview can only be started from the review step.")
        if not s["plan"].get("topics"):
            raise EngineError("Add at least one interview topic before starting.", 422)
        if not s["job_role"]:
            raise EngineError("A job role is required.", 422)
        state = {"topic_index": 0, "questions_in_topic": 0, "total_questions": 0,
                 "difficulty": s["plan"]["difficulty"], "streak": 0, "active_question_id": None,
                 "counters": {}, "started_at": time.time()}
        self.store.update_session(sid, status="in_progress", state=state, error=None)
        self.worker.submit(sid, "next_turn", P_TURN, {"answer_id": None})

    # ================================================================== candidate turns
    def submit_answer(self, sid: str, text: str) -> int:
        s = self._session(sid)
        if s["status"] != "in_progress":
            raise EngineError("The interview is not in progress.")
        if self._pending(sid, "next_turn"):
            raise EngineError("Please wait for the interviewer's reply.")
        text = (text or "").strip()
        if not text:
            raise EngineError("The answer is empty.", 422)
        if len(text) > self.s.max_answer_chars:
            raise EngineError(f"The answer is longer than {self.s.max_answer_chars} characters.", 422)
        qid = s["state"].get("active_question_id")
        if qid is None:
            raise EngineError("There is no active question yet.")
        category = classify_message(text)
        evaluable = category not in NON_EVALUABLE
        history = self._exchanges(sid)[-self.s.history_turns:]
        mid = self.store.add_message(sid, "candidate", text, question_id=qid)
        st = "pending" if evaluable else "skipped"
        aid = self.store.add_answer(sid, question_id=qid, message_id=mid, text=text, category=category,
                                    evaluable=int(evaluable), history=history, binary_status=st,
                                    evaluation_status=st)
        self.worker.submit(sid, "next_turn", P_TURN, {"answer_id": aid})
        return aid

    def end_early(self, sid: str) -> None:
        s = self._session(sid)
        if s["status"] != "in_progress":
            raise EngineError("The interview is not in progress.")
        if self._pending(sid, "next_turn"):
            raise EngineError("Please wait for the interviewer's reply.")
        self.worker.submit(sid, "next_turn", P_TURN, {"answer_id": None, "force_close": True})

    def retry(self, sid: str) -> int:
        """Re-queue failed jobs of a session (e.g. after a GPU out-of-memory error)."""
        n = 0
        for job in self.store.jobs(sid, ("failed",)):
            if job["kind"] == "next_turn" and self._pending(sid, "next_turn"):
                continue
            self.store.update_job(job["id"], status="retried")
            self.worker.submit(sid, job["kind"], job["priority"], job["payload"] or {})
            n += 1
        self.store.update_session(sid, error=None)
        return n

    # ================================================================== jobs
    def _job_next_turn(self, job: dict[str, Any]) -> None:
        s = self._session(job["session_id"])
        if s["status"] != "in_progress":
            return
        payload = job["payload"] or {}
        state, plan = s["state"], s["plan"]
        answer = self.store.get_answer(payload["answer_id"]) if payload.get("answer_id") else None

        if answer is None and state["active_question_id"] is None and not payload.get("force_close"):
            decision = {"task_type": "interview_opening", "reason": "start of interview"}
            signal = None
        else:
            signal = self._score_answer(s, answer) if answer else None
            category = answer["category"] if answer else "answer"
            decision = decide_next(category=category, signal=signal, state=state, plan=plan, settings=self.s,
                                   force_close=bool(payload.get("force_close")))
            if answer:
                self._update_difficulty(state, answer, signal)

        task = decision["task_type"]
        if decision.get("advance_topic"):
            state["topic_index"] += 1
            state["questions_in_topic"] = 0
        topics = plan["topics"]
        topic = CLOSING_TOPIC if task == "interview_closing" else topics[min(state["topic_index"], len(topics) - 1)]
        active_q = self.store.get_question(state["active_question_id"]) if state["active_question_id"] else None
        exchanges = self._exchanges(s["id"])  # includes the current answer, like the notebook's live loop
        record_kwargs = dict(task_type=task, candidate_name=s["candidate_name"], job_role=s["job_role"],
                             job_description=s["job_description"], cv_skills=s["profile"].get("skills") or [],
                             cv_projects=s["profile"].get("projects") or [], topic=topic,
                             difficulty=state["difficulty"],
                             current_question=active_q["text"] if active_q else None,
                             candidate_message=answer["text"] if answer else None)
        prompt = self._fit_generation_prompt(record_kwargs, exchanges)
        r = self.hub.qwen.generate(prompt, adapter=GENERATION, max_new_tokens=CONFIG.generation_max_new_tokens,
                                   repetition_penalty=CONFIG.generation_repetition_penalty,
                                   max_prompt_tokens=CONFIG.generation_max_prompt_tokens)
        parsed = prompts.parse_generation_output(r.text)
        recovered = None
        if not parsed["valid_json"]:
            parsed, recovered = _recover_python_dict(r.text, parsed)
        action = parsed["action"] if parsed["action"] in prompts.GENERATION_ACTIONS else EXPECTED_ACTION[task]
        text = parsed["response"] or FALLBACK_TEXT
        meta = {"raw": r.text, "valid_json": parsed["valid_json"], "recovered": recovered,
                "model_action": parsed["action"],
                "fallback_text": not parsed["response"], "prompt_tokens": r.prompt_tokens,
                "new_tokens": r.new_tokens, "seconds": round(r.seconds, 2), "hit_token_limit": r.hit_token_limit,
                "model": self.hub.model_label, "decision": decision}

        if answer:
            self.store.update_answer(answer["id"], decision={**decision, "signal": signal, "action": action})
            counter = COUNTER_FOR_TASK.get(task)
            if counter:
                cq = state["counters"].setdefault(str(state["active_question_id"]), {})
                cq[counter] = cq.get(counter, 0) + 1

        closing = action == "end_interview" or task == "interview_closing"
        qid = state["active_question_id"]
        if not closing and (action in NEW_QUESTION_ACTIONS or qid is None):
            qid = self.store.add_question(s["id"], topic=topic, difficulty=state["difficulty"], text=text,
                                          action=action)
            state.update(active_question_id=qid, questions_in_topic=state["questions_in_topic"] + 1,
                         total_questions=state["total_questions"] + 1)
            self.worker.submit(s["id"], "reference", P_REFERENCE, {"question_id": qid})
        self.store.add_message(s["id"], "interviewer", text, question_id=None if closing else qid, task_type=task,
                               action=action, response_type=parsed["response_type"], meta=meta)
        if answer and answer["evaluable"] and self.store.get_answer(answer["id"])["evaluation_status"] == "pending":
            self.worker.submit(s["id"], "evaluate", P_EVALUATE, {"answer_id": answer["id"]})
        updates: dict[str, Any] = {"state": state, "error": None}
        if closing:
            state["ended_at"] = time.time()
            updates.update(status="completed", closing_message=text)
        self.store.update_session(s["id"], **updates)

    def _score_answer(self, s: dict[str, Any], answer: dict[str, Any]) -> str | None:
        """Run the binary model (and, if configured, the structured evaluator) on an answer.
        Returns the routing signal: 'correct' | 'not_correct' | 'irrelevant' | None."""
        if not answer["evaluable"]:
            return None
        q = self._ensure_reference(answer["question_id"])
        if q["reference_status"] != "ready":
            self.store.update_answer(answer["id"], binary_status="failed", evaluation_status="failed",
                                     evaluation_meta={"error": "reference answer unavailable"})
            return None
        inputs = dict(question=q["text"], candidate_answer=answer["text"], reference_answer=q["reference_answer"],
                      evaluation_criteria=q["evaluation_criteria"], conversation_history=answer["history"] or [])
        b = self.hub.binary.predict(**inputs).as_dict()
        sims = self.hub.binary.similarities(**inputs)
        b["similarities"] = sims
        self.store.update_answer(answer["id"], binary=b, binary_status="done")
        signal = "correct" if b["is_fully_correct"] else "not_correct"

        timing = self.s.evaluation_timing
        # Only a real answer attempt can be "off topic"; unknown/unclear messages are routed
        # by the rules, so the structured evaluator for them can wait for the background.
        looks_unrelated = (answer["category"] == "answer" and not b["is_fully_correct"]
                           and max(sims["reference"], sims["criteria"]) < 0.1)
        if timing == "before_next" or (timing == "auto" and looks_unrelated):
            ev = self._evaluate(s, self.store.get_answer(answer["id"]), q,
                                trigger="before_next" if timing == "before_next" else "auto:low_similarity")
            if ev:
                signal = {"correct": "correct", "irrelevant": "irrelevant"}.get(ev["verdict"], "not_correct")
        return signal

    def _update_difficulty(self, state: dict[str, Any], answer: dict[str, Any], signal: str | None) -> None:
        if signal not in ("correct", "not_correct", "irrelevant"):
            return
        st = state.get("streak", 0)
        st = max(st, 0) + 1 if signal == "correct" else min(st, 0) - 1
        i = DIFFICULTIES.index(state["difficulty"])
        if st >= 2 and i < len(DIFFICULTIES) - 1:
            state["difficulty"], st = DIFFICULTIES[i + 1], 0
        elif st <= -2 and i > 0:
            state["difficulty"], st = DIFFICULTIES[i - 1], 0
        state["streak"] = st

    def _job_reference(self, job: dict[str, Any]) -> None:
        self._ensure_reference(job["payload"]["question_id"])

    def _ensure_reference(self, qid: int) -> dict[str, Any]:
        q = self.store.get_question(qid)
        if q["reference_status"] != "pending":
            return q
        s = self._session(q["session_id"])
        r = self.hub.qwen.generate(
            aux_prompts.build_reference_prompt(job_role=s["job_role"], topic=q["topic"], difficulty=q["difficulty"],
                                               question=q["text"]),
            adapter=None, max_new_tokens=self.s.reference_max_new_tokens)
        parsed = aux_prompts.parse_reference_output(r.text)
        meta = {"raw": r.text, "seconds": round(r.seconds, 2), "new_tokens": r.new_tokens,
                "hit_token_limit": r.hit_token_limit, "model": self.hub.model_label, "source": "base_model_no_adapter"}
        if parsed:
            self.store.update_question(qid, reference_answer=parsed["reference_answer"],
                                       evaluation_criteria=parsed["evaluation_criteria"], reference_status="ready",
                                       reference_meta=meta)
        else:
            self.store.update_question(qid, reference_status="failed", reference_meta={**meta, "error": "invalid JSON"})
        return self.store.get_question(qid)

    def _job_evaluate(self, job: dict[str, Any]) -> None:
        a = self.store.get_answer(job["payload"]["answer_id"])
        if not a or a["evaluation_status"] != "pending":
            return
        q = self._ensure_reference(a["question_id"])
        if q["reference_status"] != "ready":
            self.store.update_answer(a["id"], evaluation_status="failed",
                                     evaluation_meta={"error": "reference answer unavailable"})
            return
        self._evaluate(self._session(a["session_id"]), a, q, trigger="background")

    def _evaluate(self, s: dict[str, Any], a: dict[str, Any], q: dict[str, Any], trigger: str) -> dict[str, Any] | None:
        x = dict(job_role=s["job_role"], job_description=s["job_description"],
                 cv_skills=s["profile"].get("skills") or [], cv_projects=s["profile"].get("projects") or [],
                 topic=q["topic"], difficulty=q["difficulty"], question=q["text"],
                 reference_answer=q["reference_answer"], evaluation_criteria=q["evaluation_criteria"],
                 candidate_answer=a["text"])
        history = list(a["history"] or [])
        while True:  # drop the oldest history turns until the prompt fits the training length
            prompt = prompts.build_evaluation_prompt({**x, "conversation_history": history})
            if not history or self.hub.qwen.count_tokens(prompt) <= CONFIG.evaluation_max_prompt_tokens:
                break
            history = history[1:]
        r = self.hub.qwen.generate(prompt, adapter=EVALUATION, max_new_tokens=CONFIG.evaluation_max_new_tokens,
                                   max_prompt_tokens=CONFIG.evaluation_max_prompt_tokens)
        meta = {"raw": r.text, "seconds": round(r.seconds, 2), "prompt_tokens": r.prompt_tokens,
                "new_tokens": r.new_tokens, "hit_token_limit": r.hit_token_limit, "model": self.hub.model_label,
                "trigger": trigger, "history_turns_used": len(history)}
        try:
            ev, pm = prompts.parse_evaluation_output_with_meta(r.text)
        except prompts.EvaluationParseError as e:
            self.store.update_answer(a["id"], evaluation_status="failed", evaluation_meta={**meta, "error": str(e)})
            return None
        a = self.store.get_answer(a["id"])
        agreement = None
        if a["binary"] is not None:
            agreement = "agree" if a["binary"]["is_fully_correct"] == (ev["verdict"] == "correct") else "disagree"
        self.store.update_answer(a["id"], evaluation=ev, evaluation_status="done", agreement=agreement,
                                 evaluation_meta={**meta, **pm})
        return ev

    def _on_job_failure(self, job: dict[str, Any], message: str) -> None:
        sid, p = job["session_id"], job["payload"] or {}
        if job["kind"] == "extract_profile":
            s = self.store.get_session(sid)
            if s and s["status"] == "extracting":
                self.store.update_session(sid, status="review", cv_text=None,
                                          profile_meta={**s["profile_meta"], "source": "rules", "error": message})
        elif job["kind"] == "next_turn":
            self.store.update_session(sid, error=message)
        elif job["kind"] == "reference":
            q = self.store.get_question(p["question_id"])
            if q and q["reference_status"] == "pending":
                self.store.update_question(q["id"], reference_status="failed", reference_meta={"error": message})
        elif job["kind"] == "evaluate":
            self.store.update_answer(p["answer_id"], evaluation_status="failed", evaluation_meta={"error": message})

    # ================================================================== helpers
    def _session(self, sid: str) -> dict[str, Any]:
        s = self.store.get_session(sid)
        if s is None:
            raise EngineError("Session not found.", 404)
        return s

    def _pending(self, sid: str, kind: str) -> dict[str, Any] | None:
        return next((j for j in self.store.jobs(sid) if j["kind"] == kind), None)

    def _exchanges(self, sid: str) -> list[dict[str, str]]:
        """Interviewer/candidate pairs in the format both training sets used."""
        out, last_q = [], None
        for m in self.store.messages(sid):
            if m["role"] == "interviewer":
                last_q = m["text"]
            elif m["role"] == "candidate" and last_q is not None:
                out.append({"question": last_q, "answer": m["text"]})
                last_q = None
        return out

    def _fit_generation_prompt(self, kw: dict[str, Any], exchanges: list[dict[str, str]]) -> str:
        history = exchanges[-self.s.history_turns:]
        while True:
            prompt = prompts.format_generation_input(prompts.build_generation_record(**kw, conversation_history=history))
            if not history or self.hub.qwen.count_tokens(prompt) <= CONFIG.generation_max_prompt_tokens:
                return prompt
            history = history[1:]

    # ================================================================== read models
    def session_view(self, sid: str) -> dict[str, Any]:
        s = self._session(sid)
        jobs = self.store.jobs(sid)
        turn_job = next((j for j in jobs if j["kind"] == "next_turn"), None)
        msgs = [{"id": m["id"], "role": m["role"], "text": m["text"], "created_at": m["created_at"],
                 "action": m["action"], "task_type": m["task_type"]} for m in self.store.messages(sid)]
        answers = self.store.answers(sid)
        state = s["state"] or {}
        return {
            "id": s["id"], "status": s["status"], "created_at": s["created_at"], "updated_at": s["updated_at"],
            "candidate_name": s["candidate_name"], "job_role": s["job_role"], "job_description": s["job_description"],
            "cv_filename": s["cv_filename"], "profile": s["profile"],
            "profile_source": (s["profile_meta"] or {}).get("source"),
            "profile_notes": {k: (s["profile_meta"] or {}).get(k) for k in ("fields_from_rules", "dropped_ungrounded", "error")},
            "plan": s["plan"],
            "progress": {"topic_index": state.get("topic_index"), "questions_asked": state.get("total_questions", 0),
                         "max_questions": self.s.max_questions_total, "difficulty": state.get("difficulty")},
            "messages": msgs,
            "awaiting": ("profile" if s["status"] == "extracting" else
                         "interviewer" if turn_job else
                         "candidate" if s["status"] == "in_progress" else None),
            "queue_position": self.store.queued_ahead(turn_job["id"], turn_job["priority"]) if turn_job else None,
            "evaluations_pending": sum(a["evaluation_status"] == "pending" for a in answers),
            "error": s["error"], "closing_message": s["closing_message"],
            "models": {"ready": self.hub.ready, "mock": self.hub.mock},
        }

    def report(self, sid: str) -> dict[str, Any]:
        s = self._session(sid)
        answers = self.store.answers(sid)
        items = []
        for q in self.store.questions(sid):
            qa = [a for a in answers if a["question_id"] == q["id"]]
            items.append({
                "question_id": q["id"], "seq": q["seq"], "topic": q["topic"], "difficulty": q["difficulty"],
                "question": q["text"], "action": q["action"], "reference_answer": q["reference_answer"],
                "evaluation_criteria": q["evaluation_criteria"], "reference_status": q["reference_status"],
                "answers": [{
                    "answer_id": a["id"], "text": a["text"], "category": a["category"], "evaluable": bool(a["evaluable"]),
                    "binary": a["binary"], "binary_status": a["binary_status"],
                    "evaluation": a["evaluation"], "evaluation_status": a["evaluation_status"],
                    "evaluation_repaired": bool((a["evaluation_meta"] or {}).get("repaired")),
                    "evaluation_error": (a["evaluation_meta"] or {}).get("error"),
                    "agreement": a["agreement"], "decision": a["decision"]} for a in qa]})
        ev = [a for a in answers if a["evaluation_status"] == "done"]
        bi = [a for a in answers if a["binary_status"] == "done"]
        verdicts: dict[str, int] = {v: 0 for v in prompts.EVALUATION_VERDICTS}
        for a in ev:
            verdicts[a["evaluation"]["verdict"]] += 1
        pending = sum(a["evaluation_status"] == "pending" for a in answers)
        return {
            "session": {k: s[k] for k in ("id", "status", "candidate_name", "job_role", "created_at", "updated_at")},
            "profile": s["profile"], "plan": s["plan"], "closing_message": s["closing_message"],
            "complete": s["status"] == "completed" and pending == 0,
            "summary": {
                "questions_asked": len(items), "answers": len(answers),
                "answers_evaluated": len(ev), "evaluations_pending": pending,
                "evaluations_failed": sum(a["evaluation_status"] == "failed" for a in answers),
                "evaluations_repaired": sum(bool((a["evaluation_meta"] or {}).get("repaired")) for a in ev),
                "structured_mean_score": round(sum(a["evaluation"]["score"] for a in ev) / len(ev), 3) if ev else None,
                "structured_verdicts": verdicts,
                "binary_correct": sum(a["binary"]["is_fully_correct"] for a in bi),
                "binary_not_fully_correct": sum(not a["binary"]["is_fully_correct"] for a in bi),
                "disagreements": sum(a["agreement"] == "disagree" for a in answers),
            },
            "items": items,
            "transcript": [{"role": m["role"], "text": m["text"], "created_at": m["created_at"]}
                           for m in self.store.messages(sid)],
            "notes": [
                "Structured evaluator and binary classifier results are shown separately; disagreements are "
                "recorded and neither model overrides the other.",
                "The binary classifier's probability is uncalibrated and it is known to rely on answer length; "
                "treat it as a review aid.",
                "Reference answers and criteria were generated by the base Qwen3-4B model (adapters disabled).",
            ],
        }
