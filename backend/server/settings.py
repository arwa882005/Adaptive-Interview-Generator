"""Application settings (environment / .env). Model settings live in ais_core.config."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from ais_core.config import PROJECT_ROOT, _path  # importing also loads .env


def _flag(var: str, default: str) -> bool:
    return os.environ.get(var, default).strip().lower() not in ("0", "false", "no", "")


@dataclass(frozen=True)
class AppSettings:
    data_dir: Path = field(default_factory=lambda: _path("DATA_DIR", "data"))
    db_file: str = os.environ.get("DB_FILE", "interviews.sqlite3")

    # Uploads: CVs are parsed in memory and never written to disk.
    max_upload_mb: float = float(os.environ.get("MAX_UPLOAD_MB", "5"))
    max_cv_chars: int = int(os.environ.get("MAX_CV_CHARS", "20000"))
    max_answer_chars: int = int(os.environ.get("MAX_ANSWER_CHARS", "4000"))

    # MOCK_MODELS=1 replaces the Qwen models with canned outputs, for UI development and
    # automated tests only. Every record produced this way is marked model="mock".
    mock_models: bool = _flag("MOCK_MODELS", "0")
    load_models_on_startup: bool = _flag("LOAD_MODELS_ON_STARTUP", "1")
    # Use the base model (adapters disabled) to extract the CV profile; rules otherwise.
    llm_profile_extraction: bool = _flag("LLM_PROFILE_EXTRACTION", "1")

    # Interview plan defaults (editable per session during review).
    default_num_topics: int = int(os.environ.get("DEFAULT_NUM_TOPICS", "3"))
    max_questions_per_topic: int = int(os.environ.get("MAX_QUESTIONS_PER_TOPIC", "3"))
    max_questions_total: int = int(os.environ.get("MAX_QUESTIONS_TOTAL", "10"))
    default_difficulty: str = os.environ.get("DEFAULT_DIFFICULTY", "intermediate")
    # History turns passed to the models (trimmed further if a prompt is too long).
    history_turns: int = int(os.environ.get("HISTORY_TURNS", "4"))
    # When Model 2 (structured evaluator) runs relative to the next interviewer message:
    # "auto"       : first only when the answer looks unrelated (binary model says not fully
    #                correct AND its similarity to the reference/criteria is ~0), so an
    #                "irrelevant" verdict can trigger off-topic handling; otherwise afterwards.
    # "background" : always afterwards (fastest; off-topic answers are not detected).
    # "before_next": always first (every turn ~40-60 s slower on a GTX 1650).
    evaluation_timing: str = os.environ.get("EVALUATION_TIMING", "auto")

    # Auxiliary base-model prompts (reference answers, profile extraction).
    reference_max_new_tokens: int = int(os.environ.get("REFERENCE_MAX_NEW_TOKENS", "320"))
    profile_max_new_tokens: int = int(os.environ.get("PROFILE_MAX_NEW_TOKENS", "320"))
    profile_cv_chars: int = int(os.environ.get("PROFILE_CV_CHARS", "4000"))

    cors_origins: tuple[str, ...] = tuple(
        o.strip() for o in os.environ.get(
            "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip())

    @property
    def db_path(self) -> Path:
        return self.data_dir / self.db_file


SETTINGS = AppSettings()
DIFFICULTIES = ("beginner", "intermediate", "advanced")
__all__ = ["SETTINGS", "AppSettings", "DIFFICULTIES", "PROJECT_ROOT"]
