"""Prompt builders and output parsers, reproduced exactly from the original notebooks.

Generation  : notebooks/Generator_MODEL_(2).ipynb, cell 15 (SYSTEM_PROMPT, format_input)
              and cell 49 (extract_response, the corrected regex used for the reported metrics).
Evaluation  : notebooks/EVAnotebook.ipynb, cell 39 (format_history, build_prompt), the prompt
              used by the final QLoRA training run whose output_dir matches the saved adapter.

Do not "clean up" these strings: byte-identical prompts are what the adapters were trained
and evaluated on. tests check equality against the notebook functions.
"""
from __future__ import annotations

import json
import re
from typing import Any

# --------------------------------------------------------------------------------------
# Generation model (LoRA)
# --------------------------------------------------------------------------------------
# NOTE: the original notebook source writes "\\n" inside normal string literals, so the
# prompt contains a literal backslash followed by "n", NOT a newline. The reported
# ROUGE-L / BERTScore were produced with exactly this prompt, so it is preserved.
GENERATION_SYSTEM_PROMPT = (
    "أنت محاور تقني محترف بتتكلم باللهجة المصرية الطبيعية مع إبقاء المصطلحات التقنية بالإنجليزي. "
    "افهم بيانات المرشح وسياق المقابلة، ثم اكتب الرد أو السؤال التالي المناسب. "
    "لا تخترع خبرات غير موجودة. أخرج JSON صالحًا فقط."
)

GENERATION_TASK_TYPES = (
    "interview_opening",
    "initial_question_generation",
    "follow_up_generation",
    "deeper_exploration_generation",
    "topic_transition_generation",
    "clarification_generation",
    "question_rephrasing",
    "off_topic_handling",
    "irrelevant_answer_handling",
    "unknown_answer_handling",
    "unclear_response_handling",
    "candidate_question_handling",
    "candidate_response_handling",
    "interview_recovery",
    "interview_closing",
)

GENERATION_ACTIONS = (
    "initial_question", "deeper_exploration", "next_topic", "follow_up",
    "redirect_to_question", "clarification", "end_interview", "rephrase_question",
    "provide_hint", "answer_candidate_question", "request_retry",
    "move_to_next_topic", "ask_clarification",
)


def format_generation_input(record: dict[str, Any]) -> str:
    """Exact port of format_input() from the generation notebook."""
    x = record.get("input", {})
    hist = x.get("conversation_history") or []
    history_lines = []
    for turn in hist:
        if isinstance(turn, dict):
            history_lines.append(f"المحاور: {turn.get('question','')}\\nالمرشح: {turn.get('answer','')}")
    payload = {
        "task_type": record.get("task_type"),
        "candidate_name": x.get("candidate_name"),
        "job_role": x.get("job_role"),
        "job_description": x.get("job_description"),
        "cv_skills": x.get("cv_skills") or [],
        "cv_projects": x.get("cv_projects") or [],
        "topic": x.get("topic"),
        "difficulty": x.get("difficulty"),
        "current_question": x.get("current_question"),
        "candidate_message": x.get("candidate_message"),
        "conversation_history": history_lines,
    }
    return (GENERATION_SYSTEM_PROMPT + "\\n\\nبيانات المقابلة:\\n"
            + json.dumps(payload, ensure_ascii=False) + "\\n\\nاكتب المخرج التالي كـ JSON.")


def build_generation_record(*, task_type: str, candidate_name: str | None, job_role: str | None,
                            job_description: str | None, cv_skills: list[str] | None,
                            cv_projects: list[str] | None, topic: str | None, difficulty: str | None,
                            current_question: str | None, candidate_message: str | None,
                            conversation_history: list[dict[str, str]] | None) -> dict[str, Any]:
    """Same record shape as create_live_record() in the generation notebook."""
    if task_type not in GENERATION_TASK_TYPES:
        raise ValueError(f"Unknown generation task_type: {task_type}")
    return {
        "task_type": task_type,
        "input": {
            "candidate_name": candidate_name,
            "job_role": job_role,
            "job_description": job_description,
            "cv_skills": cv_skills or [],
            "cv_projects": cv_projects or [],
            "topic": topic,
            "difficulty": difficulty,
            "current_question": current_question,
            "candidate_message": candidate_message,
            "conversation_history": conversation_history or [],
        },
    }


def parse_generation_output(raw: str) -> dict[str, Any]:
    """Parse {"response_type","action","response"}; mirrors the notebook's corrected regex.

    Returns valid_json=False (and the raw text as response) when no JSON object parses,
    exactly like the notebook's fallback, so callers can decide how to handle it.
    """
    match = re.search(r"\{.*\}", str(raw), flags=re.S)
    if match:
        try:
            obj = json.loads(match.group())
            response = (obj.get("response") or obj.get("question") or obj.get("next_question") or "").strip()
            return {
                "valid_json": True,
                "response_type": obj.get("response_type"),
                "action": obj.get("action", "unknown"),
                "response": response,
            }
        except (json.JSONDecodeError, AttributeError):
            pass
    return {"valid_json": False, "response_type": None, "action": "invalid_output", "response": str(raw).strip()}


# --------------------------------------------------------------------------------------
# Structured evaluation model (QLoRA)
# --------------------------------------------------------------------------------------
EVALUATION_VERDICTS = ("correct", "partially_correct", "incorrect", "irrelevant")
EVALUATION_NUMERIC_FIELDS = ("score", "technical_correctness", "relevance", "completeness")
EVALUATION_REQUIRED_FIELDS = ("score", "verdict", "technical_correctness", "relevance",
                              "completeness", "reason", "missing_points")


def format_evaluation_history(history):
    """Exact port of format_history() (evaluation notebook, cell 39)."""
    if not history:
        return "No previous conversation."
    formatted = []
    for turn in history:
        formatted.append(
            f"Interviewer: {turn.get('question', '')}\n"
            f"Candidate: {turn.get('answer', '')}"
        )
    return "\n\n".join(formatted)


def build_evaluation_prompt(x):
    """Exact port of build_prompt() (evaluation notebook, cell 39, final training run).

    x keys: job_role, job_description, cv_skills, cv_projects, topic, difficulty,
            conversation_history, question, reference_answer, evaluation_criteria,
            candidate_answer. cv_skills / cv_projects are lists and are rendered with
            Python's str(list), exactly as in training.
    """
    criteria = "\n".join(
        f"- {item}"
        for item in x["evaluation_criteria"]
    )

    history = format_evaluation_history(
        x.get("conversation_history", [])
    )

    prompt = f"""
أنت نظام متخصص في تقييم إجابات المقابلات التقنية.

قيّم إجابة المرشح اعتماداً على السؤال والإجابة
النموذجية ومعايير التقييم.

استخدم تاريخ المحادثة لفهم السياق عند الحاجة.
لا تفترض صحة معلومة لمجرد وجودها في بيانات المرشح.
اعتمد على الإجابة الفعلية ومعايير التقييم.

Job Role:
{x.get('job_role') or 'Not provided'}

Job Description:
{x.get('job_description') or 'Not provided'}

CV Skills:
{x.get('cv_skills') or 'Not provided'}

CV Projects:
{x.get('cv_projects') or 'Not provided'}

Topic:
{x['topic']}

Difficulty:
{x['difficulty']}

Conversation History:
{history}

Question:
{x['question']}

Reference Answer:
{x['reference_answer']}

Evaluation Criteria:
{criteria}

Candidate Answer:
{x['candidate_answer']}

التزم بقواعد الإخراج التالية:

1. score رقم عشري من 0.0 إلى 1.0.
2. technical_correctness رقم من 0.0 إلى 1.0.
3. relevance رقم من 0.0 إلى 1.0.
4. completeness رقم من 0.0 إلى 1.0.

5. verdict يجب أن تكون واحدة فقط من:
   "correct"
   "partially_correct"
   "incorrect"
   "irrelevant"

6. reason نص يشرح سبب التقييم.
7. missing_points قائمة JSON تحتوي على النقاط الناقصة،
   أو قائمة فارغة [].

ممنوع استخدام الدرجات من 0 إلى 100.
ممنوع إضافة أي نص خارج JSON.
استخدم أسماء المفاتيح والقيم المحددة بالضبط.

استخدم الشكل التالي:

{{
  "score": 0.0,
  "verdict": "partially_correct",
  "technical_correctness": 0.0,
  "relevance": 0.0,
  "completeness": 0.0,
  "reason": "سبب التقييم",
  "missing_points": []
}}
"""

    return prompt.strip()


class EvaluationParseError(ValueError):
    pass


def _extract_json_like_notebook(text: str) -> Any:
    """extract_json() from the evaluation notebook's scoring cell: json.loads, then
    raw_decode from the first '{'. Returns None when neither works."""
    try:
        return json.loads(text.strip())
    except Exception:
        pass
    start = text.find("{")
    if start == -1:
        return None
    try:
        result, _ = json.JSONDecoder().raw_decode(text[start:])
        return result
    except Exception:
        return None


def _close_truncated_object(text: str) -> str | None:
    """Return text with only its missing closing brackets appended, or None.

    The fine-tuned evaluator sometimes emits EOS right after the last field and
    leaves out the final '}' (seen in Phase 2 testing; also behind the notebook's
    89% JSON-validity figure). This adds the closers a bracket scan says are
    missing, outside strings only. Nothing else is touched, and it refuses when
    a string is left open, so no value is ever invented or changed.
    """
    start = text.find("{")
    if start == -1:
        return None
    body = text[start:].rstrip()
    stack: list[str] = []
    in_str = esc = False
    for ch in body:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if not stack or stack.pop() != ch:
                return None
    if in_str or not stack or body.endswith(","):
        return None
    return body + "".join(reversed(stack))


def parse_evaluation_output_with_meta(raw: str, allow_repair: bool = True) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate the evaluator's JSON against the training schema.

    Decoding follows the notebook's extract_json(). If that fails and allow_repair
    is on, a truncated object is closed (see _close_truncated_object) and the
    result is flagged with meta["repaired"] = True. Validation mirrors
    validate_target()/validate_output(): all seven keys, a valid verdict, numeric
    fields in [0, 1], a string reason and a list of missing points. Raises
    EvaluationParseError instead of guessing missing values.
    """
    text = str(raw)
    meta: dict[str, Any] = {"repaired": False, "repair": None}
    data = _extract_json_like_notebook(text)
    if data is None and allow_repair:
        # Repair (a): one stray '.' or ',' between the last value and the final '}'
        # (seen in Phase 3: '..."].\n}'). Only that character is removed.
        m = re.search(r'([\]"\d])\s*[.,]\s*\}\s*$', text)
        if m:
            fixed = text[:m.start()] + m.group(1) + "\n}"
            data = _extract_json_like_notebook(fixed)
            if data is not None:
                meta = {"repaired": True, "repair": "removed a stray character before the closing brace"}
    if data is None and allow_repair:
        # Repair (b): close an object the model left unterminated.
        closed = _close_truncated_object(text)
        if closed is not None:
            try:
                data = json.loads(closed)
                meta = {"repaired": True, "repair": f"appended {closed[len(text[text.find('{'):].rstrip()):]!r}"}
            except json.JSONDecodeError:
                data = None
    if data is None:
        raise EvaluationParseError("No valid JSON object in evaluator output")
    if not isinstance(data, dict):
        raise EvaluationParseError("Evaluator output is not a JSON object")
    missing = [k for k in EVALUATION_REQUIRED_FIELDS if k not in data]
    if missing:
        raise EvaluationParseError(f"Missing fields: {missing}")
    if data["verdict"] not in EVALUATION_VERDICTS:
        raise EvaluationParseError(f"Invalid verdict: {data['verdict']!r}")
    for k in EVALUATION_NUMERIC_FIELDS:
        v = data[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or v in (float("inf"), float("-inf")):
            raise EvaluationParseError(f"Invalid numeric field: {k}")
        if not 0.0 <= float(v) <= 1.0:
            raise EvaluationParseError(f"Out-of-range field {k}: {v}")
    if not isinstance(data["reason"], str):
        raise EvaluationParseError("reason must be a string")
    if not isinstance(data["missing_points"], list):
        raise EvaluationParseError("missing_points must be a list")
    return {k: data[k] for k in EVALUATION_REQUIRED_FIELDS}, meta


def parse_evaluation_output(raw: str, allow_repair: bool = True) -> dict[str, Any]:
    """parse_evaluation_output_with_meta() without the repair metadata."""
    return parse_evaluation_output_with_meta(raw, allow_repair)[0]
