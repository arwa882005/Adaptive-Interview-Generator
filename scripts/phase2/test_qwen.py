"""Phase 2: test the Qwen adapters, alone and sharing one base model.

    python scripts/phase2/test_qwen.py --mode generation   # base + generation adapter only
    python scripts/phase2/test_qwen.py --mode evaluation   # base + evaluation adapter only
    python scripts/phase2/test_qwen.py --mode shared       # base + both, switching back and forth

Each run writes outputs/phase2/<mode>.json (outputs, token counts, timings, GPU memory).
compare_shared.py then checks that the shared run reproduces the single-adapter outputs.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app" / "backend"))
sys.stdout.reconfigure(encoding="utf-8")

from ais_core import prompts  # noqa: E402
from ais_core.config import CONFIG  # noqa: E402
from ais_core.llm import EVALUATION, GENERATION, QwenManager  # noqa: E402

OUT = ROOT / "outputs" / "phase2"

# ----------------------------------------------------------------------------- test inputs
CAND = dict(candidate_name="أحمد حسن", job_role="Junior Data Analyst",
            job_description="مطلوب Junior Data Analyst لشركة Retail، عنده خبرة في Python (Pandas) وSQL، وتنضيف الداتا، والـ Data Visualization على Power BI، وأساسيات الـ Statistics، وبناء Dashboards.",
            cv_skills=["Python", "Pandas", "SQL", "Power BI", "Excel"],
            cv_projects=["Sales Analysis Dashboard", "Customer Churn EDA"], difficulty="beginner")
Q1 = "أهلاً يا أحمد، منور الإنترفيو النهارده لوظيفة Junior Data Analyst. شايف في الـ CV إنك اشتغلت على Sales Analysis Dashboard، فخلينا نبدأ من هنا: استخدمت Python إزاي في تحليل الداتا في المشروع ده؟"
A1 = "استخدمت Pandas عشان أنضف الداتا وأحللها قبل ما أعمل الـ dashboard، عملت groupby على المنتجات والشهور وحسبت إجمالي المبيعات."
GEN_CASES = [
    # Same input as the notebook's first training record (interview_opening).
    dict(task_type="interview_opening", topic="Python for Data Analysis", current_question=None,
         candidate_message=None, conversation_history=[]),
    dict(task_type="follow_up_generation", topic="Pandas", current_question=Q1, candidate_message=A1,
         conversation_history=[{"question": Q1, "answer": A1}]),
    dict(task_type="off_topic_handling", topic="Pandas", current_question=Q1, candidate_message="طابخين ايه النهارده؟",
         conversation_history=[{"question": Q1, "answer": "طابخين ايه النهارده؟"}]),
    dict(task_type="interview_closing", topic="Interview Closing", current_question=Q1, candidate_message=A1,
         conversation_history=[{"question": Q1, "answer": A1}]),
]

EV_BASE = dict(job_role="Backend Engineer", job_description="Backend Engineer with SQL and PostgreSQL experience.",
               cv_skills=["PostgreSQL", "Python", "Django"], cv_projects=["Booking API"],
               topic="Database Transactions", difficulty="intermediate", conversation_history=[],
               question="What does a database transaction guarantee, and what happens on failure?",
               reference_answer="A transaction is atomic: all of its operations commit together or none of them do. If any step fails, the whole transaction is rolled back so the database returns to its previous consistent state.",
               evaluation_criteria=["Atomicity: all or nothing", "Rollback on failure restores the previous state"])
EVAL_CASES = [
    ("correct", "A transaction guarantees atomicity, so either every operation inside it is committed together or none of them is. If one statement fails, the database rolls back the whole transaction and the data returns to the consistent state it had before the transaction started."),
    ("partially_correct", "It makes sure all the operations happen together."),
    ("incorrect", "Transactions let partial writes survive a failure so you don't lose the work that already succeeded."),
    ("irrelevant", "I usually deploy my services on Kubernetes with Helm charts."),
    ("arabic_correct", "الـ transaction بتضمن الـ atomicity، يعني كل العمليات يا تتعمل commit مع بعض يا ولا واحدة، ولو حصل error في أي خطوة بيحصل rollback لكل الـ transaction والداتا ترجع للحالة اللي كانت عليها قبلها."),
]


def run_generation(m: QwenManager, adapter: str | None, label: str) -> list[dict]:
    rows = []
    for case in GEN_CASES:
        rec = prompts.build_generation_record(**CAND, **case)
        p = prompts.format_generation_input(rec)
        r = m.generate(p, adapter=adapter, max_new_tokens=CONFIG.generation_max_new_tokens,
                       repetition_penalty=CONFIG.generation_repetition_penalty)
        parsed = prompts.parse_generation_output(r.text)
        rows.append(dict(case=case["task_type"], adapter=label, raw=r.text, parsed=parsed,
                         prompt_tokens=r.prompt_tokens, new_tokens=r.new_tokens, seconds=round(r.seconds, 2),
                         tok_per_s=round(r.new_tokens / r.seconds, 2), hit_limit=r.hit_token_limit))
        print(f"[{label}] {case['task_type']:<22} json={parsed['valid_json']} action={parsed['action']:<20} "
              f"{r.new_tokens} tok {r.seconds:.1f}s | {parsed['response'][:110]}")
    return rows


def run_evaluation(m: QwenManager, label: str) -> list[dict]:
    rows = []
    for expected, answer in EVAL_CASES:
        p = prompts.build_evaluation_prompt({**EV_BASE, "candidate_answer": answer})
        r = m.generate(p, adapter=EVALUATION, max_new_tokens=CONFIG.evaluation_max_new_tokens,
                       max_prompt_tokens=CONFIG.evaluation_max_prompt_tokens)
        try:
            (parsed, meta), err = prompts.parse_evaluation_output_with_meta(r.text), None
        except prompts.EvaluationParseError as e:
            parsed, meta, err = None, None, str(e)
        rows.append(dict(case=expected, adapter=label, raw=r.text, parsed=parsed, parse_meta=meta, parse_error=err,
                         prompt_tokens=r.prompt_tokens, new_tokens=r.new_tokens, seconds=round(r.seconds, 2),
                         tok_per_s=round(r.new_tokens / r.seconds, 2), hit_limit=r.hit_token_limit))
        v = parsed["verdict"] if parsed else f"PARSE ERROR: {err}"
        s = parsed["score"] if parsed else "-"
        print(f"[{label}] expected~{expected:<18} verdict={v:<18} score={s} {r.new_tokens} tok {r.seconds:.1f}s")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["generation", "evaluation", "shared"], required=True)
    args = ap.parse_args()
    import torch
    OUT.mkdir(parents=True, exist_ok=True)
    report: dict = {"mode": args.mode, "memory": {}, "load_seconds": {}}
    m = QwenManager()

    t0 = time.perf_counter()
    m.load(adapters=())
    report["load_seconds"]["base"] = round(time.perf_counter() - t0, 1)
    report["memory"]["after_base"] = m.memory_stats()
    print("after base:", report["memory"]["after_base"])

    adapters = {"generation": [GENERATION], "evaluation": [EVALUATION], "shared": [GENERATION, EVALUATION]}[args.mode]
    for a in adapters:
        t0 = time.perf_counter()
        m.ensure_adapter(a)
        report["load_seconds"][a] = round(time.perf_counter() - t0, 1)
        report["memory"][f"after_{a}"] = m.memory_stats()
        print(f"after {a}:", report["memory"][f"after_{a}"])
    torch.cuda.reset_peak_memory_stats()

    if args.mode == "generation":
        report["generation"] = run_generation(m, GENERATION, "gen")
        report["base_no_adapter"] = run_generation(m, None, "base")  # proves the adapter changes outputs
    elif args.mode == "evaluation":
        report["evaluation"] = run_evaluation(m, "eval")
    else:
        # Interleave to prove switching does not leak state between adapters.
        report["generation"] = run_generation(m, GENERATION, "gen#1")
        report["evaluation"] = run_evaluation(m, "eval#1")
        report["generation_again"] = run_generation(m, GENERATION, "gen#2")
        report["base_no_adapter"] = run_generation(m, None, "base")
        report["evaluation_again"] = run_evaluation(m, "eval#2")
    report["memory"]["peak_during_inference"] = m.memory_stats()
    print("peak:", report["memory"]["peak_during_inference"])

    m.unload()
    report["memory"]["after_unload"] = m.memory_stats()
    print("after unload:", report["memory"]["after_unload"])
    (OUT / f"{args.mode}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", OUT / f"{args.mode}.json")


if __name__ == "__main__":
    main()
