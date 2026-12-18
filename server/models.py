"""Model hub (one shared Qwen base + both adapters, binary classifier on CPU) and the single
GPU worker that runs every model job in priority order.

Only one copy of each model exists per process. Jobs are persisted in SQLite, so a restart
re-queues unfinished work instead of losing it.
"""
from __future__ import annotations

import json
import logging
import queue
import re
import threading
import time
from typing import Any, Callable

from ais_core.binary import BinaryClassifierService
from ais_core.config import CONFIG, ModelConfig
from ais_core.llm import EVALUATION, GENERATION, GenerationResult, GPUOutOfMemoryError, QwenManager

from .settings import AppSettings

log = logging.getLogger("ais.models")

# Action the generator was trained to produce for each task type (from the training data's
# task/action pairs). Used by the mock and as a fallback label when an output is invalid.
EXPECTED_ACTION = {
    "interview_opening": "initial_question",
    "initial_question_generation": "initial_question",
    "follow_up_generation": "follow_up",
    "deeper_exploration_generation": "deeper_exploration",
    "topic_transition_generation": "next_topic",
    "clarification_generation": "clarification",
    "question_rephrasing": "rephrase_question",
    "off_topic_handling": "redirect_to_question",
    "irrelevant_answer_handling": "redirect_to_question",
    "unknown_answer_handling": "provide_hint",
    "unclear_response_handling": "request_retry",
    "candidate_question_handling": "answer_candidate_question",
    "candidate_response_handling": "follow_up",
    "interview_recovery": "redirect_to_question",
    "interview_closing": "end_interview",
}


class MockQwen:
    """Deterministic stand-in for QwenManager (MOCK_MODELS=1 only: tests and UI work)."""

    def __init__(self):
        self.loaded_adapters: list[str] = []
        self.device = "mock"

    def load(self, adapters=(GENERATION, EVALUATION)) -> None:
        self.loaded_adapters = list(adapters)

    def count_tokens(self, prompt: str) -> int:
        return len(prompt) // 3

    def memory_stats(self) -> dict:
        return {"device": "mock"}

    def generate(self, prompt: str, *, adapter: str | None, max_new_tokens: int,
                 repetition_penalty: float | None = None, max_prompt_tokens: int | None = None) -> GenerationResult:
        if adapter == GENERATION:
            m = re.search(r'"task_type": "([a-z_]+)"', prompt)
            task = m.group(1) if m else "follow_up_generation"
            topic = (re.search(r'"topic": "([^"]*)"', prompt) or [None, "the topic"])[1]
            action = EXPECTED_ACTION.get(task, "follow_up")
            text = ("شكرًا على وقتك، المقابلة خلصت." if action == "end_interview"
                    else f"[mock] سؤال ({action}) عن {topic}: اشرح الفكرة الأساسية؟")
            out = json.dumps({"response_type": "relevant", "action": action, "response": text}, ensure_ascii=False)
        elif adapter == EVALUATION:
            ans = prompt.split("Candidate Answer:", 1)[-1].split("التزم بقواعد", 1)[0].strip()
            n = len(ans.split())
            verdict, score = (("correct", 0.9) if n >= 12 else ("partially_correct", 0.5) if n >= 4
                              else ("incorrect", 0.1))
            out = json.dumps({"score": score, "verdict": verdict, "technical_correctness": score,
                              "relevance": 1.0, "completeness": score, "reason": "[mock] تقييم تجريبي",
                              "missing_points": [] if verdict == "correct" else ["[mock] نقطة ناقصة"]},
                             ensure_ascii=False)
        elif "answer key" in prompt:
            out = json.dumps({"reference_answer": "[mock] reference answer explaining the core idea.",
                              "evaluation_criteria": ["[mock] core idea", "[mock] example"]})
        else:
            out = json.dumps({"candidate_name": None, "skills": [], "projects": [],
                              "experience_years": None, "summary": None})
        return GenerationResult(text=out, adapter=adapter, prompt_tokens=self.count_tokens(prompt),
                                new_tokens=len(out) // 3, seconds=0.01, hit_token_limit=False)


class ModelHub:
    def __init__(self, settings: AppSettings, config: ModelConfig = CONFIG):
        self.settings = settings
        self.config = config
        self.mock = settings.mock_models
        self.qwen: QwenManager | MockQwen = MockQwen() if self.mock else self._real_qwen(config)
        self.binary = BinaryClassifierService(config.binary_classifier_dir, config.binary_model_file)
        self.status: dict[str, Any] = {"qwen": "not_loaded", "binary": "not_loaded", "error": None,
                                       "load_seconds": {}}
        self._ready = threading.Event()
        self._done = threading.Event()  # loading finished (ready or failed)
        self._thread: threading.Thread | None = None

    @staticmethod
    def _real_qwen(config: ModelConfig):
        if config.llm_backend == "llamacpp":
            from ais_core.llamacpp import LlamaCppManager
            return LlamaCppManager(config)
        if config.llm_backend != "transformers":
            raise ValueError(f"LLM_BACKEND must be 'transformers' or 'llamacpp', not {config.llm_backend!r}")
        return QwenManager(config)

    @property
    def model_label(self) -> str:
        if self.mock:
            return "mock"
        return "qwen3-4b-gguf" if self.config.llm_backend == "llamacpp" else "qwen3-4b"

    def start_loading(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._load, name="model-loader", daemon=True)
            self._thread.start()

    def _load(self) -> None:
        try:
            self.status["binary"] = "loading"
            t0 = time.perf_counter()
            self.binary.load()
            self.status["binary"] = "ready"
            self.status["load_seconds"]["binary"] = round(time.perf_counter() - t0, 1)
            self.status["qwen"] = "loading"
            t0 = time.perf_counter()
            adapters = (GENERATION, EVALUATION) if self.config.share_base else (GENERATION,)
            self.qwen.load(adapters)
            self.status["qwen"] = "ready"
            self.status["load_seconds"]["qwen"] = round(time.perf_counter() - t0, 1)
            self._ready.set()
            log.info("Models ready (%s)", self.model_label)
        except Exception as e:  # keep the API up and report the failure
            for k in ("binary", "qwen"):
                if self.status[k] in ("loading", "not_loaded"):
                    self.status[k] = "failed"
            self.status["error"] = f"{type(e).__name__}: {e}"[:500]
            log.error("Model loading failed: %s", type(e).__name__)
        finally:
            self._done.set()

    def wait_ready(self, timeout: float | None = None) -> bool:
        self._done.wait(timeout)
        return self._ready.is_set()

    @property
    def ready(self) -> bool:
        return self._ready.is_set()

    def health(self) -> dict[str, Any]:
        info = {**self.status, "mock": self.mock, "share_base": self.config.share_base,
                "adapters": list(getattr(self.qwen, "loaded_adapters", []))}
        if self.status["qwen"] == "ready":
            try:
                info["memory"] = self.qwen.memory_stats()
            except Exception:  # pragma: no cover
                pass
        return info


class JobWorker:
    """Runs model jobs one at a time (one GPU), lowest priority number first."""

    def __init__(self, store, hub: ModelHub):
        self.store = store
        self.hub = hub
        self.handlers: dict[str, Callable[[dict[str, Any]], None]] = {}
        self.on_failure: Callable[[dict[str, Any], str], None] | None = None
        self._q: queue.PriorityQueue = queue.PriorityQueue()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.current: dict[str, Any] | None = None

    def start(self) -> None:
        for job in self.store.unfinished_jobs():  # recover after a restart
            if job["status"] == "running":
                self.store.update_job(job["id"], status="queued", started_at=None)
            self._q.put((job["priority"], job["id"]))
        self._thread = threading.Thread(target=self._run, name="gpu-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._q.put((-1, -1))

    def submit(self, session_id: str, kind: str, priority: int, payload: dict[str, Any]) -> int:
        jid = self.store.add_job(session_id, kind, priority, payload)
        self._q.put((priority, jid))
        return jid

    def _run(self) -> None:
        while not self._stop.is_set():
            _, jid = self._q.get()
            if jid < 0:
                break
            job = self.store.get_job(jid)
            if not job or job["status"] != "queued":
                continue
            if not self.hub.wait_ready():
                self._fail(job, "Models are not available: " + (self.hub.status.get("error") or "loading failed"))
                continue
            self.store.update_job(jid, status="running", started_at=time.time())
            self.current = job
            try:
                self.handlers[job["kind"]](job)
                self.store.update_job(jid, status="done", finished_at=time.time())
                log.info("job %s (%s) done", jid, job["kind"])
            except GPUOutOfMemoryError:
                self._fail(job, "GPU out of memory. Close other GPU applications and retry.")
            except Exception as e:
                # Messages from our own code never contain candidate text; cap length anyway.
                log.error("job %s (%s) failed: %s", jid, job["kind"], type(e).__name__)
                self._fail(job, f"{type(e).__name__}: {e}"[:300])
            finally:
                self.current = None

    def _fail(self, job: dict[str, Any], message: str) -> None:
        self.store.update_job(job["id"], status="failed", error=message, finished_at=time.time())
        if self.on_failure:
            try:
                self.on_failure(job, message)
            except Exception:  # pragma: no cover
                log.error("failure handler error for job %s", job["id"])
