"""Phase 2: prove ais_core prompt builders are byte-identical to the original notebooks.

The original functions are pulled out of the notebook cells with `ast` (only the function
definitions and the SYSTEM_PROMPT assignment are executed; nothing else in those cells runs)
and compared with app/backend/ais_core/prompts.py on several records.
"""
from __future__ import annotations

import ast
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app" / "backend"))
sys.stdout.reconfigure(encoding="utf-8")

from ais_core import prompts  # noqa: E402


def notebook_defs(pattern: str, cell: int, names: set[str]) -> dict:
    nb = glob.glob(str(ROOT / "notebooks" / pattern))
    assert len(nb) == 1, nb
    src = "".join(json.loads(Path(nb[0]).read_text(encoding="utf-8"))["cells"][cell]["source"])
    tree = ast.parse(src)
    keep = [n for n in tree.body
            if (isinstance(n, ast.FunctionDef) and n.name in names)
            or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in names for t in n.targets))]
    ns: dict = {"json": json}
    exec(compile(ast.Module(body=keep, type_ignores=[]), nb[0], "exec"), ns)
    missing = names - set(ns)
    assert not missing, f"not found in notebook cell {cell}: {missing}"
    return ns


gen_nb = notebook_defs("Generator_MODEL*.ipynb", 15, {"SYSTEM_PROMPT", "format_input"})
eva_nb = notebook_defs("*EVAnotebook.ipynb", 39, {"format_history", "build_prompt"})

history = [{"question": "استخدمت Pandas إزاي؟", "answer": "استخدمت groupby و merge."},
           {"question": "طب الـ missing values؟", "answer": "fillna و dropna."}]
gen_records = [
    prompts.build_generation_record(
        task_type="interview_opening", candidate_name="أحمد حسن", job_role="Junior Data Analyst",
        job_description="مطلوب Junior Data Analyst لشركة Retail.", cv_skills=["Python", "SQL"],
        cv_projects=["Sales Analysis Dashboard"], topic="Python for Data Analysis", difficulty="beginner",
        current_question=None, candidate_message=None, conversation_history=[]),
    prompts.build_generation_record(
        task_type="follow_up_generation", candidate_name="Sara", job_role="Backend Engineer",
        job_description='Needs "Go" & SQL\nmulti-line', cv_skills=[], cv_projects=None, topic="SQL Joins",
        difficulty="intermediate", current_question="What is a LEFT JOIN?",
        candidate_message="Keeps all rows from the left table.", conversation_history=history),
]
eva_inputs = [
    dict(job_role="Database Administrator", job_description="مطلوب MySQL DBA", cv_skills=["MySQL", "Bash"],
         cv_projects=["Ride Fare Reporting Read Replicas"], topic="Online Schema Changes", difficulty="advanced",
         conversation_history=history, question="ليه الـ replica بتتأخر؟", reference_answer="Single-threaded apply.",
         evaluation_criteria=["Mentions single SQL thread", "Suggests batching"], candidate_answer="عشان thread واحد."),
    dict(job_role=None, job_description="", cv_skills=[], cv_projects=None, topic="DNS", difficulty="beginner",
         conversation_history=[], question="What does DNS resolve?", reference_answer="Names to IPs",
         evaluation_criteria=["Names to IP addresses"], candidate_answer=""),
]

ok = True
for r in gen_records:
    same = gen_nb["format_input"](r) == prompts.format_generation_input(r)
    ok &= same
    print(f"generation  {r['task_type']:<22} identical={same}")
print("generation  SYSTEM_PROMPT identical =", gen_nb["SYSTEM_PROMPT"] == prompts.GENERATION_SYSTEM_PROMPT)
ok &= gen_nb["SYSTEM_PROMPT"] == prompts.GENERATION_SYSTEM_PROMPT
for x in eva_inputs:
    same = eva_nb["build_prompt"](x) == prompts.build_evaluation_prompt(x)
    ok &= same
    print(f"evaluation  topic={x['topic']:<22} identical={same}")

sample = prompts.format_generation_input(gen_records[0])
print("generation prompt contains literal backslash-n:", "\\n" in sample, "| real newline:", "\n" in sample)
print("ALL PROMPTS IDENTICAL:", ok)
sys.exit(0 if ok else 1)
