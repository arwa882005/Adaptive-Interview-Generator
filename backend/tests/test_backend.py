"""Backend tests. Qwen is replaced by MockQwen (MOCK_MODELS); the binary classifier is the
REAL original model, so its integration is exercised end to end.

Run:  .venv\\Scripts\\python -m pytest app/backend/tests -q
"""
from __future__ import annotations

import io
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

from server.cv_parser import CVParseError, rule_profile, validate_and_extract  # noqa: E402
from server.engine import classify_message, decide_next  # noqa: E402
from server.settings import AppSettings  # noqa: E402

CV_TXT = """Ahmed Hassan
Junior Data Analyst | ahmed@example.com | +20 100 000 0000

Summary
Data analyst with 2 years of experience.

Skills
Python, Pandas, SQL, Power BI, Excel, Statistics

Projects
Sales Analysis Dashboard - Power BI dashboard for retail sales
Customer Churn EDA: exploratory analysis in Pandas

Education
BSc Computer Science
"""


def minimal_pdf(text: str) -> bytes:
    """A valid one-page PDF with a text layer (no extra dependency)."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
            b"/Resources << /Font << /F1 5 0 R >> >> >>",
            b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % off for off in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return bytes(out)


def docx_bytes(text: str) -> bytes:
    import docx
    d = docx.Document()
    for line in text.split("\n"):
        d.add_paragraph(line)
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


# ------------------------------------------------------------------------ CV parsing
def test_cv_formats_and_validation():
    kw = dict(max_mb=1, max_chars=20000)
    assert "Pandas" in validate_and_extract("cv.txt", CV_TXT.encode(), **kw)
    assert "Pandas" in validate_and_extract("cv.docx", docx_bytes(CV_TXT), **kw)
    assert "Python SQL Pandas" in validate_and_extract(
        "cv.pdf", minimal_pdf("Ahmed Hassan Data Analyst Python SQL Pandas Power BI"), **kw)
    bad = [("cv.exe", b"MZ..."), ("cv.txt", b""), ("cv.pdf", b"not a pdf at all" * 5),
           ("cv.docx", b"PK\x03\x04garbage"), ("cv.txt", b"\x00\x01\x02" * 50),
           ("cv.txt", b"a" * (2 * 1024 * 1024)), ("cv.txt", b"too short")]
    for name, data in bad:
        with pytest.raises(CVParseError):
            validate_and_extract(name, data, **kw)


def test_rule_profile():
    p = rule_profile(CV_TXT)
    assert p["candidate_name"] == "Ahmed Hassan"
    assert {"Python", "Pandas", "SQL", "Power BI", "Excel"} <= set(p["skills"])
    assert p["projects"][:2] == ["Sales Analysis Dashboard", "Customer Churn EDA"]
    assert p["experience_years"] == 2


# ------------------------------------------------------------------------ rules & policy
@pytest.mark.parametrize("text,expected", [
    ("مش عارف بصراحة", "unknown"), ("I don't know", "unknown"),
    ("ممكن تعيد السؤال؟", "repeat_request"), ("what do you mean?", "repeat_request"),
    ("هو المرتب هيبقى كام؟", "candidate_question"), ("Is the role remote?", "candidate_question"),
    ("تمام", "unclear"), ("...", "unclear"),
    ("الـ transaction بتضمن الـ atomicity يعني كل العمليات تحصل مع بعض", "answer"),
])
def test_classify_message(text, expected):
    assert classify_message(text) == expected


def _state(**kw):
    base = {"topic_index": 0, "questions_in_topic": 1, "total_questions": 1, "difficulty": "intermediate",
            "active_question_id": 7, "counters": {}}
    return {**base, **kw}


def test_decide_next():
    s = AppSettings(max_questions_per_topic=3, max_questions_total=10)
    plan = {"topics": ["SQL", "Python"]}
    d = lambda **kw: decide_next(plan=plan, settings=s, **kw)["task_type"]
    assert d(category="answer", signal="correct", state=_state()) == "deeper_exploration_generation"
    assert d(category="answer", signal="not_correct", state=_state()) == "follow_up_generation"
    assert d(category="answer", signal="not_correct",
             state=_state(counters={"7": {"follow_up": 1}})) == "topic_transition_generation"
    assert d(category="answer", signal="correct", state=_state(questions_in_topic=3)) == "topic_transition_generation"
    assert d(category="answer", signal="correct",
             state=_state(topic_index=1, questions_in_topic=3)) == "interview_closing"
    assert d(category="answer", signal="irrelevant", state=_state()) == "off_topic_handling"
    assert d(category="unknown", signal=None, state=_state()) == "unknown_answer_handling"
    assert d(category="repeat_request", signal=None, state=_state()) == "question_rephrasing"
    assert d(category="candidate_question", signal=None, state=_state()) == "candidate_question_handling"
    assert d(category="unclear", signal=None, state=_state()) == "unclear_response_handling"
    assert d(category="answer", signal="correct", state=_state(total_questions=10)) == "interview_closing"
    assert decide_next(category="answer", signal=None, state=_state(), plan=plan, settings=s,
                       force_close=True)["task_type"] == "interview_closing"


# ------------------------------------------------------------------------ API flow
@pytest.fixture()
def client(tmp_path):
    from server.main import create_app
    settings = AppSettings(data_dir=tmp_path, mock_models=True, max_questions_total=4,
                           max_questions_per_topic=2, evaluation_timing="auto")
    with TestClient(create_app(settings)) as c:
        yield c


def wait(c, sid, cond, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        v = c.get(f"/api/sessions/{sid}").json()
        if cond(v):
            return v
        time.sleep(0.05)
    raise AssertionError(f"timeout; last view: {v}")


def test_full_interview_flow(client):
    c = client
    r = c.post("/api/sessions", files={"cv": ("cv.txt", CV_TXT.encode(), "text/plain")},
               data={"job_role": "Junior Data Analyst",
                     "job_description": "Retail analyst: SQL, Python (Pandas), Power BI"})
    assert r.status_code == 201, r.text
    sid = r.json()["id"]
    v = wait(c, sid, lambda v: v["status"] == "review")
    assert v["profile_source"] == "rules"  # mock base returns no profile -> rules fallback
    assert set(v["plan"]["topics"]) == {"Python", "Pandas", "SQL"}  # skills named in the JD first
    assert c.post(f"/api/sessions/{sid}/answers", json={"text": "x"}).status_code == 409

    r = c.put(f"/api/sessions/{sid}/profile", json={"topics": ["SQL", "Pandas"], "difficulty": "beginner"})
    assert r.status_code == 200 and r.json()["plan"]["topics"] == ["SQL", "Pandas"]
    assert c.put(f"/api/sessions/{sid}/profile", json={"difficulty": "expert"}).status_code == 422
    assert c.post(f"/api/sessions/{sid}/start").status_code == 202
    v = wait(c, sid, lambda v: v["awaiting"] == "candidate")
    assert v["messages"][0]["role"] == "interviewer" and v["messages"][0]["action"] == "initial_question"

    turns = ["ممكن تعيد السؤال؟",                                   # rephrase, not evaluated
             "INNER JOIN returns only matching rows from both tables while LEFT JOIN keeps every row "
             "from the left table and fills missing columns with NULL values",
             "مش عارف",                                              # unknown -> hint
             "I usually deploy services on Kubernetes with Helm charts and ArgoCD"]
    for t in turns:
        r = c.post(f"/api/sessions/{sid}/answers", json={"text": t})
        assert r.status_code == 202, r.text
        v = wait(c, sid, lambda v: v["awaiting"] != "interviewer")
        if v["status"] == "completed":
            break
    if v["status"] != "completed":
        assert c.post(f"/api/sessions/{sid}/end").status_code == 202
        v = wait(c, sid, lambda v: v["status"] == "completed")
    assert v["closing_message"]
    actions = [m["action"] for m in v["messages"] if m["role"] == "interviewer"]
    assert "rephrase_question" in actions and "provide_hint" in actions
    v = wait(c, sid, lambda v: v["evaluations_pending"] == 0)

    rep = c.get(f"/api/sessions/{sid}/report").json()
    assert rep["complete"] is True
    answers = [a for it in rep["items"] for a in it["answers"]]
    assert [a["category"] for a in answers][:3] == ["repeat_request", "answer", "unknown"]
    assert answers[0]["evaluation_status"] == "skipped" and answers[0]["binary"] is None
    for a in answers[1:]:
        # both evaluators stored separately, and agreement recorded from both
        assert a["binary_status"] == "done" and a["binary"]["display_label"] in ("Correct", "Not Fully Correct")
        assert a["evaluation_status"] == "done" and a["evaluation"]["verdict"]
        assert a["agreement"] in ("agree", "disagree")
        assert a["agreement"] == ("agree" if a["binary"]["is_fully_correct"] == (a["evaluation"]["verdict"] == "correct")
                                  else "disagree")
    for it in rep["items"]:
        assert it["reference_status"] == "ready" and it["evaluation_criteria"]
    assert rep["summary"]["answers_evaluated"] == len(answers) - 1
    assert rep["transcript"][0]["role"] == "interviewer"

    assert c.post(f"/api/sessions/{sid}/answers", json={"text": "late"}).status_code == 409
    assert c.delete(f"/api/sessions/{sid}").status_code == 204
    assert c.get(f"/api/sessions/{sid}").status_code == 404


def test_upload_errors(client):
    c = client
    r = c.post("/api/sessions", files={"cv": ("cv.png", b"\x89PNG....", "image/png")}, data={"job_role": "Dev"})
    assert r.status_code == 422 and "Unsupported" in r.json()["detail"]
    r = c.post("/api/sessions", files={"cv": ("cv.pdf", b"%PDF-1.4 broken", "application/pdf")}, data={"job_role": "Dev"})
    assert r.status_code == 422
    r = c.post("/api/sessions", files={"cv": ("cv.txt", CV_TXT.encode(), "text/plain")}, data={})
    assert r.status_code == 422  # job_role missing
    assert c.get("/api/sessions/does-not-exist").status_code == 404
    h = c.get("/api/health").json()
    assert h["models"]["mock"] is True


def test_phase3_output_repairs():
    from ais_core import prompts
    from server.engine import _recover_python_dict
    raw = ('{\n  "score": 0.8,\n  "verdict": "partially_correct",\n  "technical_correctness": 0.9,\n'
           '  "relevance": 1.0,\n  "completeness": 0.5,\n  "reason": "x",\n  "missing_points": ["a", "b"].\n}')
    ev, meta = prompts.parse_evaluation_output_with_meta(raw)
    assert ev["verdict"] == "partially_correct" and ev["missing_points"] == ["a", "b"] and meta["repaired"]
    try:
        prompts.parse_evaluation_output(raw, allow_repair=False)
        raise AssertionError("strict mode must reject")
    except prompts.EvaluationParseError:
        pass
    gen = "{'response_type': 'off_topic', 'action': 'redirect_to_question', 'response': 'نرجع للسؤال؟'}"
    parsed = prompts.parse_generation_output(gen)
    assert parsed["valid_json"] is False  # notebook parser unchanged
    rec, how = _recover_python_dict(gen, parsed)
    assert how == "python_dict_literal" and rec["action"] == "redirect_to_question" and rec["response"] == "نرجع للسؤال؟"
    assert _recover_python_dict("__import__('os')", parsed) == (parsed, None)
