"""Model paths and inference settings, read from the environment (.env) with safe defaults.

Every path is configurable. Values were verified against the original notebooks and the
saved adapter_config.json files during Phase 1.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _load_dotenv() -> None:
    env = PROJECT_ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.split(" #", 1)[0].strip().strip('"').strip("'")  # drop inline comments
        os.environ.setdefault(key.strip(), value)


_load_dotenv()


def _path(var: str, default: str) -> Path:
    p = Path(os.environ.get(var) or default)
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


@dataclass(frozen=True)
class ModelConfig:
    # Both adapters declare base_model_name_or_path = "Qwen/Qwen3-4B" (verified).
    base_model_id: str = os.environ.get("BASE_MODEL_ID", "Qwen/Qwen3-4B")
    # Local snapshot of the base model (downloaded once; keeps the HF cache off drive C:).
    base_model_dir: Path = field(default_factory=lambda: _path("BASE_MODEL_DIR", "models/base_qwen3_4b"))
    generation_adapter_dir: Path = field(default_factory=lambda: _path("GENERATION_ADAPTER_DIR", "models/generation_lora"))
    evaluation_adapter_dir: Path = field(default_factory=lambda: _path("EVALUATION_ADAPTER_DIR", "models/evaluation_lora"))
    binary_classifier_dir: Path = field(default_factory=lambda: _path("BINARY_CLASSIFIER_DIR", "models/binary_classifier"))
    binary_model_file: str = os.environ.get("BINARY_MODEL_FILE", "selected_binary_model.joblib")

    # "auto" = CUDA if available, else CPU. "cuda" / "cpu" force a device.
    device: str = os.environ.get("DEVICE", "auto")
    # 4-bit NF4 + double quant + fp16 compute: the configuration both notebooks used.
    load_in_4bit: bool = os.environ.get("LOAD_IN_4BIT", "1") != "0"
    # 1 = one base model with both adapters attached (switch per task).
    # 0 = keep only the adapter in use attached (fallback if memory is too tight).
    share_base: bool = os.environ.get("SHARE_BASE", "1") != "0"

    # Generation notebook (generate_ft): greedy, repetition_penalty 1.05, 180 new tokens.
    generation_max_new_tokens: int = int(os.environ.get("GENERATION_MAX_NEW_TOKENS", "180"))
    generation_repetition_penalty: float = float(os.environ.get("GENERATION_REPETITION_PENALTY", "1.05"))
    # Evaluation notebook (generate_prediction): greedy, 512 new tokens.
    evaluation_max_new_tokens: int = int(os.environ.get("EVALUATION_MAX_NEW_TOKENS", "512"))
    # Evaluation training used MAX_SEQ_LENGTH=1536 (prompt + completion).
    evaluation_max_prompt_tokens: int = int(os.environ.get("EVALUATION_MAX_PROMPT_TOKENS", "1300"))
    generation_max_prompt_tokens: int = int(os.environ.get("GENERATION_MAX_PROMPT_TOKENS", "1800"))

    # "transformers" = Qwen3-4B in-process via transformers + bitsandbytes (the original path).
    # "llamacpp"     = GGUF base + GGUF LoRA adapters served by llama-server (much faster on a
    #                  4 GB GPU). See scripts/export_gguf.py and scripts/start_llama_server.ps1.
    llm_backend: str = os.environ.get("LLM_BACKEND", "transformers").strip().lower()
    llamacpp_url: str = os.environ.get("LLAMACPP_URL", "http://127.0.0.1:8080")
    llamacpp_timeout: float = float(os.environ.get("LLAMACPP_TIMEOUT", "900"))
    # Each adapter is found in llama-server's /lora-adapters list by a substring of its path.
    llamacpp_generation_lora_match: str = os.environ.get("LLAMACPP_GENERATION_LORA_MATCH", "generation")
    llamacpp_evaluation_lora_match: str = os.environ.get("LLAMACPP_EVALUATION_LORA_MATCH", "evaluation")


CONFIG = ModelConfig()
