"""Phase 3 smoke test against a running backend with the REAL models.

Start the server first, then:  .venv\\Scripts\\python scripts\\phase3\\smoke_api.py
Writes outputs/phase3/smoke_report.json and prints per-step timings.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
import uuid
from pathlib import Path

BASE = "http://127.0.0.1:8000/api"
OUT = Path(__file__).resolve().parents[2] / "outputs" / "phase3"
CV = """Ahmed Hassan
Junior Data Analyst

Skills
Python, Pandas, SQL, Power BI, Excel, Statistics

Projects
Sales Analysis Dashboard - Power BI dashboard for retail sales
Customer Churn EDA: exploratory analysis in Pandas

Experience
Data Analyst Intern, 1 year: cleaned sales data with Pandas and wrote SQL reports.
"""
ANSWERS = [
    "بستخدم Pandas عشان أنضف الداتا: بشيل الـ duplicates بـ drop_duplicates وبتعامل مع الـ missing values "
    "بـ fillna أو dropna حسب العمود، وبعدين بعمل groupby عشان أحسب المبيعات لكل منتج.",
    "مش عارف",
    "بحب ألعب كورة مع صحابي يوم الجمعة وبعدين بنروح نتغدى سوا",
]


def call(method: str, path: str, body: dict | None = None, raw: bytes | None = None, ctype: str | None = None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(BASE + path, data=data, method=method)
    if ctype or body is not None:
        req.add_header("Content-Type", ctype or "application/json")
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read() or b"null")


def multipart(fields: dict[str, str], filename: str, content: bytes) -> tuple[bytes, str]:
    b = uuid.uuid4().hex
    parts = []
    for k, v in fields.items():
        parts.append(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    parts.append(f'--{b}\r\nContent-Disposition: form-data; name="cv"; filename="{filename}"\r\n'
                 f"Content-Type: text/plain\r\n\r\n".encode() + content + b"\r\n")
    parts.append(f"--{b}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={b}"


def wait(sid: str, cond, label: str, timeout: float = 1800):
    t0 = time.time()
    while time.time() - t0 < timeout:
        v = call("GET", f"/sessions/{sid}")
        if v.get("error"):
            raise SystemExit(f"{label}: server error: {v['error']}")
        if cond(v):
            print(f"  {label}: {time.time() - t0:.0f}s", flush=True)
            return v
        time.sleep(2)
    raise SystemExit(f"{label}: timeout")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    while True:
        h = call("GET", "/health")
        if h["models"]["qwen"] == "ready":
            break
        if "failed" in (h["models"]["qwen"], h["models"]["binary"]):
            raise SystemExit(f"model load failed: {h['models']['error']}")
        time.sleep(5)
    print(f"models ready after {time.time() - t0:.0f}s waiting; mock={h['models']['mock']}", flush=True)
    assert not h["models"]["mock"], "smoke test must run on the real models"

    body, ctype = multipart({"job_role": "Junior Data Analyst",
                             "job_description": "Retail company needs a Junior Data Analyst: Python (Pandas), SQL, Power BI.",
                             "num_topics": "2", "difficulty": "beginner"}, "cv.txt", CV.encode())
    sid = call("POST", "/sessions", raw=body, ctype=ctype)["id"]
    v = wait(sid, lambda v: v["status"] == "review", "profile extraction (base model)")
    print("  profile:", json.dumps(v["profile"], ensure_ascii=False), "| source:", v["profile_source"],
          "| notes:", v["profile_notes"], "| topics:", v["plan"]["topics"])
    call("POST", f"/sessions/{sid}/start")
    v = wait(sid, lambda v: v["awaiting"] == "candidate", "opening question (generation adapter)")
    print("  Q:", v["messages"][-1]["text"], "|", v["messages"][-1]["action"])
    for ans in ANSWERS:
        call("POST", f"/sessions/{sid}/answers", {"text": ans})
        v = wait(sid, lambda v: v["awaiting"] != "interviewer", "turn")
        print("  A:", ans[:60], "\n  Q:", v["messages"][-1]["text"], "|", v["messages"][-1]["action"],
              "|", v["messages"][-1]["task_type"])
        if v["status"] == "completed":
            break
    if v["status"] != "completed":
        call("POST", f"/sessions/{sid}/end")
        v = wait(sid, lambda v: v["status"] == "completed", "closing (generation adapter)")
        print("  closing:", v["closing_message"])
    wait(sid, lambda v: v["evaluations_pending"] == 0, "remaining evaluations")
    rep = call("GET", f"/sessions/{sid}/report")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "smoke_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print("summary:", json.dumps(rep["summary"], ensure_ascii=False))
    for it in rep["items"]:
        for a in it["answers"]:
            print(f"  [{a['category']}] binary={(a['binary'] or {}).get('display_label')} "
                  f"eval={(a['evaluation'] or {}).get('verdict')} ({a['evaluation_status']}, repaired={a['evaluation_repaired']}) "
                  f"agreement={a['agreement']} next={(a['decision'] or {}).get('task_type')}")
    print(f"TOTAL {time.time() - t0:.0f}s; report -> {OUT / 'smoke_report.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
