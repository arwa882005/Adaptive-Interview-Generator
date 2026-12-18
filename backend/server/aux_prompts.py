"""Auxiliary prompts for the BASE Qwen3-4B model with both adapters disabled.

These are NOT training prompts (the adapters are never used for them). They produce:
  * the CV profile (approved decision D3), and
  * a reference answer + evaluation criteria for every interview question (decision D1),
    which both evaluators need, exactly as in their training data.
Outputs are validated; profile items that do not appear in the CV text are dropped.
"""
from __future__ import annotations

import json
import re
from typing import Any


def _extract_json(text: str) -> Any:
    """Same decoding as the evaluation notebook's extract_json()."""
    try:
        return json.loads(text.strip())
    except Exception:
        pass
    start = text.find("{")
    if start == -1:
        return None
    try:
        return json.JSONDecoder().raw_decode(text[start:])[0]
    except Exception:
        return None


# ------------------------------------------------------------------------ CV profile
def build_profile_prompt(cv_text: str) -> str:
    return (
        "Extract the candidate profile from the CV below.\n"
        "Use only information that is written in the CV. Do not invent or infer anything.\n"
        "Return only one JSON object with exactly these keys:\n"
        '{"candidate_name": string or null, "skills": [up to 15 short technical skill names], '
        '"projects": [up to 6 short project titles], "experience_years": number or null, '
        '"summary": one short sentence or null}\n\n'
        "CV:\n<<<\n" + cv_text + "\n>>>"
    )


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def _grounded(item: str, cv_norm: str) -> bool:
    item_n = _norm(item)
    if not item_n:
        return False
    if item_n in cv_norm:
        return True
    words = [w for w in re.findall(r"[\w+#.]+", item_n) if len(w) > 2]
    return bool(words) and sum(w in cv_norm for w in words) / len(words) >= 0.6


def parse_profile_output(raw: str, cv_text: str) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    data = _extract_json(raw)
    meta: dict[str, Any] = {"dropped_ungrounded": []}
    if not isinstance(data, dict):
        meta["error"] = "no JSON object"
        return None, meta
    cv_norm = _norm(cv_text)

    def clean_list(v: Any, limit: int) -> list[str]:
        out = []
        for x in v if isinstance(v, list) else []:
            if not isinstance(x, str) or not x.strip() or len(x) > 80:
                continue
            x = x.strip()
            if _grounded(x, cv_norm):
                if x.lower() not in (o.lower() for o in out):
                    out.append(x)
            else:
                meta["dropped_ungrounded"].append(x)
        return out[:limit]

    name = data.get("candidate_name")
    name = name.strip() if isinstance(name, str) and name.strip() and _grounded(name, cv_norm) else None
    years = data.get("experience_years")
    years = years if isinstance(years, (int, float)) and not isinstance(years, bool) and 0 <= years <= 60 else None
    summary = data.get("summary")
    summary = summary.strip()[:300] if isinstance(summary, str) and summary.strip() else None
    return {"candidate_name": name, "skills": clean_list(data.get("skills"), 15),
            "projects": clean_list(data.get("projects"), 6), "experience_years": years,
            "summary": summary}, meta


def suggest_topics(skills: list[str], projects: list[str], job_description: str | None, n: int) -> list[str]:
    """Order CV skills so the ones the job description mentions come first."""
    jd = _norm(job_description or "")
    in_jd = [s for s in skills if _norm(s) and _norm(s) in jd]
    rest = [s for s in skills if s not in in_jd]
    topics = (in_jd + rest)[:n]
    if len(topics) < n:
        topics += [p for p in projects if p not in topics][: n - len(topics)]
    return topics


# ------------------------------------------------------------------------ reference answers
def build_reference_prompt(*, job_role: str | None, topic: str | None, difficulty: str | None,
                           question: str) -> str:
    return (
        "You are preparing the answer key for one technical interview question.\n"
        f"Job role: {job_role or 'Not provided'}\n"
        f"Topic: {topic or 'Not provided'}\n"
        f"Difficulty: {difficulty or 'Not provided'}\n"
        f"Question: {question}\n\n"
        "Write a correct, concise model answer (2 to 4 sentences) in the same language and style "
        "as the question, keeping technical terms in English, and 2 to 4 evaluation criteria: "
        "short key points that a complete answer must cover.\n"
        "Return only one JSON object:\n"
        '{"reference_answer": "...", "evaluation_criteria": ["...", "..."]}'
    )


def parse_reference_output(raw: str) -> dict[str, Any] | None:
    data = _extract_json(raw)
    if not isinstance(data, dict):
        return None
    ref = data.get("reference_answer")
    crit = data.get("evaluation_criteria")
    if not isinstance(ref, str) or not ref.strip():
        return None
    if isinstance(crit, str):
        crit = [crit]
    crit = [c.strip() for c in crit if isinstance(c, str) and c.strip()] if isinstance(crit, list) else []
    if not crit:
        return None
    return {"reference_answer": ref.strip(), "evaluation_criteria": crit[:6]}
