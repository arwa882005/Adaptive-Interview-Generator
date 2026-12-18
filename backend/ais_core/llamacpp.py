"""Qwen3-4B served by llama.cpp (`llama-server`): GGUF base + both LoRA adapters.

Drop-in replacement for QwenManager (same load / generate / count_tokens / memory_stats
interface), selected with LLM_BACKEND=llamacpp. It is much faster on small GPUs such as the
GTX 1650, because llama.cpp's quantized kernels decode far more tokens per second than
bitsandbytes 4-bit at batch size 1.

How it maps to the transformers path:
  * One GGUF base + two GGUF LoRA adapters, loaded once by llama-server with
    `--lora-init-without-apply`. The adapter for each request is chosen per request with the
    `lora` field (scale 1.0 for the chosen adapter, 0.0 for the others), like set_adapter().
    `adapter=None` sends no adapter, i.e. the plain base model.
  * The prompt text is built locally with the SAME tokenizer and chat template as before
    (enable_thinking=False) and sent to the server as token ids, so the model sees exactly
    the token sequence the transformers path would build.
  * Greedy decoding (temperature 0, top_k 1). repetition_penalty is applied over the whole
    context (repeat_last_n=-1), the closest match to transformers' repetition penalty.

Outputs are close to, but not bit-identical with, the NF4 transformers path: the base is
quantized with a different 4-bit scheme (e.g. Q4_K_M instead of NF4).

All requests are serialized with a lock, like QwenManager: one GPU, one request at a time.
"""
from __future__ import annotations

import json
import logging
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterable

from .config import CONFIG, ModelConfig
from .llm import EVALUATION, GENERATION, GenerationResult, ModelNotLoadedError

log = logging.getLogger(__name__)


class LlamaCppError(RuntimeError):
    pass


class LlamaCppManager:
    def __init__(self, config: ModelConfig = CONFIG):
        self.cfg = config
        self.base_url = config.llamacpp_url.rstrip("/")
        self.tokenizer = None
        self.device = "llama.cpp"
        self.loaded_adapters: list[str] = []
        self._adapter_ids: dict[str, int] = {}
        self._all_ids: list[int] = []
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ http
    def _request(self, method: str, path: str, body: dict[str, Any] | None = None,
                 timeout: float | None = None) -> Any:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(self.base_url + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.cfg.llamacpp_timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:300]
            raise LlamaCppError(f"llama-server {path} returned HTTP {e.code}: {detail}") from e
        except urllib.error.URLError as e:
            raise LlamaCppError(f"Cannot reach llama-server at {self.base_url}: {e.reason}") from e

    def _wait_healthy(self, timeout: float = 600.0) -> None:
        """llama-server answers /health with 503 while the model is loading."""
        t0 = time.perf_counter()
        last = None
        while time.perf_counter() - t0 < timeout:
            try:
                if self._request("GET", "/health", timeout=10).get("status") == "ok":
                    return
            except LlamaCppError as e:
                last = e
            time.sleep(2)
        raise LlamaCppError(f"llama-server did not become ready in {timeout:.0f}s ({last})")

    # ------------------------------------------------------------------ loading
    def load(self, adapters: Iterable[str] = (GENERATION, EVALUATION)) -> None:
        from transformers import AutoTokenizer

        with self._lock:
            t0 = time.perf_counter()
            if self.tokenizer is None:
                # Same tokenizer/chat template as the transformers path (saved with the adapters).
                self.tokenizer = AutoTokenizer.from_pretrained(str(self.cfg.generation_adapter_dir))
            self._wait_healthy()
            listed = self._request("GET", "/lora-adapters")
            self._all_ids = [int(a["id"]) for a in listed]
            names = {GENERATION: self.cfg.llamacpp_generation_lora_match,
                     EVALUATION: self.cfg.llamacpp_evaluation_lora_match}
            self._adapter_ids = {}
            for name, needle in names.items():
                hits = [a for a in listed if needle.lower() in Path(str(a.get("path", ""))).name.lower()]
                if len(hits) == 1:
                    self._adapter_ids[name] = int(hits[0]["id"])
            self.loaded_adapters = []
            for a in adapters:
                self.ensure_adapter(a)
            log.info("llama-server ready at %s (adapters %s) in %.1fs", self.base_url,
                     self._adapter_ids, time.perf_counter() - t0)

    def ensure_adapter(self, name: str) -> None:
        with self._lock:
            if self.tokenizer is None:
                raise ModelNotLoadedError("Call load() first")
            if name in self.loaded_adapters:
                return
            if name not in self._adapter_ids:
                raise LlamaCppError(
                    f"LoRA adapter '{name}' is not loaded in llama-server. Start it with "
                    f"--lora <{name} adapter>.gguf (the file name must contain "
                    f"'{self.cfg.llamacpp_generation_lora_match if name == GENERATION else self.cfg.llamacpp_evaluation_lora_match}').")
            self.loaded_adapters.append(name)

    def drop_adapter(self, name: str) -> None:  # adapters live in the server; nothing to free
        return

    def unload(self) -> None:
        with self._lock:
            self.loaded_adapters = []

    # ------------------------------------------------------------------ inference
    def _chat_text(self, prompt: str) -> str:
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)

    def count_tokens(self, prompt: str) -> int:
        return len(self.tokenizer(self._chat_text(prompt))["input_ids"])

    def generate(self, prompt: str, *, adapter: str | None, max_new_tokens: int,
                 repetition_penalty: float | None = None, max_prompt_tokens: int | None = None) -> GenerationResult:
        with self._lock:
            if self.tokenizer is None:
                raise ModelNotLoadedError("Call load() first")
            if adapter is not None:
                self.ensure_adapter(adapter)
            ids = self.tokenizer(self._chat_text(prompt))["input_ids"]
            n_prompt = len(ids)
            if max_prompt_tokens and n_prompt > max_prompt_tokens:
                raise ValueError(f"Prompt too long: {n_prompt} tokens > {max_prompt_tokens}")

            # Every adapter is listed: 1.0 for the chosen one, 0.0 for the rest (= base model).
            chosen = self._adapter_ids.get(adapter) if adapter is not None else None
            lora = [{"id": i, "scale": 1.0 if i == chosen else 0.0} for i in self._all_ids]
            body = {
                "prompt": ids,
                "n_predict": max_new_tokens,
                "temperature": 0.0,
                "top_k": 1,
                "top_p": 1.0,
                "min_p": 0.0,
                "repeat_penalty": repetition_penalty if repetition_penalty is not None else 1.0,
                "repeat_last_n": 2560,
                "cache_prompt": True,
                "lora": lora,
                "stream": False,
            }
            t0 = time.perf_counter()
            out = self._request("POST", "/completion", body)
            seconds = time.perf_counter() - t0
            new_tokens = int(out.get("tokens_predicted") or 0)
            return GenerationResult(
                text=str(out.get("content", "")).strip(), adapter=adapter, prompt_tokens=n_prompt,
                new_tokens=new_tokens, seconds=seconds,
                hit_token_limit=out.get("stop_type") == "limit" or new_tokens >= max_new_tokens)

    # ------------------------------------------------------------------ diagnostics
    def memory_stats(self) -> dict:
        info: dict[str, Any] = {"device": "llama.cpp", "url": self.base_url, "adapter_ids": self._adapter_ids}
        try:
            props = self._request("GET", "/props", timeout=5)
            info["model_path"] = props.get("model_path")
            info["n_ctx"] = (props.get("default_generation_settings") or {}).get("n_ctx")
        except LlamaCppError:
            pass
        return info
