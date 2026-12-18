"""Qwen3-4B model manager: one base model, both LoRA adapters, switched per task.

Strategy (verified in Phase 1): both adapters declare base Qwen/Qwen3-4B, identical LoRA
hyper-parameters/target modules, byte-identical tokenizer and chat template. So the base is
loaded ONCE (4-bit NF4, double quant, fp16 compute: the training configuration) and each
adapter is attached by name. `adapter=None` runs the plain base model with adapters
disabled (used for auxiliary prompts such as reference answers / CV extraction).

Fallback: SHARE_BASE=0 keeps only the adapter needed for the current call (unloads the
other one); load()/unload() release the whole model.

All generation is serialized with a lock: one GPU, one request at a time.
"""
from __future__ import annotations

import contextlib
import gc
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .config import CONFIG, ModelConfig

log = logging.getLogger(__name__)

GENERATION = "generation"
EVALUATION = "evaluation"


class ModelNotLoadedError(RuntimeError):
    pass


class GPUOutOfMemoryError(RuntimeError):
    pass


@dataclass
class GenerationResult:
    text: str
    adapter: str | None
    prompt_tokens: int
    new_tokens: int
    seconds: float
    hit_token_limit: bool


class QwenManager:
    def __init__(self, config: ModelConfig = CONFIG):
        self.cfg = config
        self.model = None
        self.tokenizer = None
        self.device = None
        self.loaded_adapters: list[str] = []
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ loading
    def _adapter_dir(self, name: str) -> Path:
        return {GENERATION: self.cfg.generation_adapter_dir,
                EVALUATION: self.cfg.evaluation_adapter_dir}[name]

    def _resolve_device(self) -> str:
        import torch
        if self.cfg.device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if self.cfg.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("DEVICE=cuda but CUDA is not available")
        return self.cfg.device

    def load(self, adapters: Iterable[str] = (GENERATION, EVALUATION)) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        with self._lock:
            if self.model is not None:
                for a in adapters:
                    self.ensure_adapter(a)
                return
            self.device = self._resolve_device()
            base = self.cfg.base_model_dir if self.cfg.base_model_dir.exists() else self.cfg.base_model_id
            log.info("Loading base model from %s on %s", base, self.device)
            t0 = time.perf_counter()
            # Tokenizer: identical in both adapter folders and the base (verified by hash).
            self.tokenizer = AutoTokenizer.from_pretrained(str(self.cfg.generation_adapter_dir))
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            kwargs: dict = {"low_cpu_mem_usage": True}
            if self.device == "cuda" and self.cfg.load_in_4bit:
                from transformers import BitsAndBytesConfig
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                )
                kwargs["dtype"] = torch.float16
                kwargs["device_map"] = {"": 0}
            elif self.device == "cuda":
                kwargs["dtype"] = torch.float16
                kwargs["device_map"] = {"": 0}
            else:
                # CPU fallback: bf16 keeps RAM ~8 GB; slow but functional.
                kwargs["dtype"] = torch.bfloat16
                kwargs["device_map"] = {"": "cpu"}
            try:
                model = AutoModelForCausalLM.from_pretrained(str(base), **kwargs)
            except torch.cuda.OutOfMemoryError as e:
                self._cleanup()
                raise GPUOutOfMemoryError("Not enough GPU memory to load the base model") from e
            model.eval()
            model.config.use_cache = True
            self.model = model
            self.loaded_adapters = []
            log.info("Base loaded in %.1fs", time.perf_counter() - t0)
            for a in adapters:
                self.ensure_adapter(a)

    def ensure_adapter(self, name: str) -> None:
        """Attach an adapter by name if it is not attached yet."""
        from peft import PeftModel
        with self._lock:
            if self.model is None:
                raise ModelNotLoadedError("Call load() first")
            if name in self.loaded_adapters:
                return
            path = str(self._adapter_dir(name))
            t0 = time.perf_counter()
            if not self.loaded_adapters:
                self.model = PeftModel.from_pretrained(self.model, path, adapter_name=name, is_trainable=False)
            else:
                self.model.load_adapter(path, adapter_name=name, is_trainable=False)
            self.model.eval()
            self.loaded_adapters.append(name)
            log.info("Adapter '%s' attached in %.1fs", name, time.perf_counter() - t0)

    def drop_adapter(self, name: str) -> None:
        with self._lock:
            if name in self.loaded_adapters and len(self.loaded_adapters) > 1:
                self.model.delete_adapter(name)
                self.loaded_adapters.remove(name)
                self._cleanup()

    def unload(self) -> None:
        with self._lock:
            self.model = None
            self.loaded_adapters = []
            self._cleanup()
            log.info("Model unloaded")

    @staticmethod
    def _cleanup() -> None:
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # pragma: no cover
            pass

    # ------------------------------------------------------------------ inference
    def generate(self, prompt: str, *, adapter: str | None, max_new_tokens: int,
                 repetition_penalty: float | None = None, max_prompt_tokens: int | None = None) -> GenerationResult:
        """Single-turn generation, exactly as both notebooks did it:
        one user message, chat template with enable_thinking=False, greedy decoding."""
        import torch
        with self._lock:
            if self.model is None:
                raise ModelNotLoadedError("Call load() first")
            if adapter is not None:
                self.ensure_adapter(adapter)
                if not self.cfg.share_base:
                    for other in list(self.loaded_adapters):
                        if other != adapter:
                            self.drop_adapter(other)
                self.model.set_adapter(adapter)

            text = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False,
                add_generation_prompt=True, enable_thinking=False)
            inputs = self.tokenizer(text, return_tensors="pt")
            n_prompt = int(inputs["input_ids"].shape[1])
            if max_prompt_tokens and n_prompt > max_prompt_tokens:
                raise ValueError(f"Prompt too long: {n_prompt} tokens > {max_prompt_tokens}")
            inputs = inputs.to(self.model.device)

            gen_kwargs = dict(max_new_tokens=max_new_tokens, do_sample=False,
                              pad_token_id=self.tokenizer.pad_token_id,
                              eos_token_id=self.tokenizer.eos_token_id)
            if repetition_penalty is not None:
                gen_kwargs["repetition_penalty"] = repetition_penalty
            # The generation notebook passed pad_token_id=eos_token_id; both are only used
            # for padding, which never happens with batch size 1.
            ctx = self.model.disable_adapter() if (adapter is None and self.loaded_adapters) else contextlib.nullcontext()
            t0 = time.perf_counter()
            try:
                with ctx, torch.inference_mode():
                    out = self.model.generate(**inputs, **gen_kwargs)
            except torch.cuda.OutOfMemoryError as e:
                del inputs
                self._cleanup()
                raise GPUOutOfMemoryError("GPU ran out of memory during generation") from e
            seconds = time.perf_counter() - t0
            new = out[0][n_prompt:]
            result = GenerationResult(
                text=self.tokenizer.decode(new, skip_special_tokens=True).strip(),
                adapter=adapter, prompt_tokens=n_prompt, new_tokens=int(new.shape[0]),
                seconds=seconds, hit_token_limit=int(new.shape[0]) >= max_new_tokens)
            del out, new, inputs
            self._cleanup()
            return result

    def count_tokens(self, prompt: str) -> int:
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        return len(self.tokenizer(text)["input_ids"])

    # ------------------------------------------------------------------ diagnostics
    def memory_stats(self) -> dict:
        import torch
        if not torch.cuda.is_available():
            return {"device": "cpu"}
        free, total = torch.cuda.mem_get_info()
        return {
            "device": torch.cuda.get_device_name(0),
            "allocated_gb": round(torch.cuda.memory_allocated() / 1024**3, 3),
            "reserved_gb": round(torch.cuda.memory_reserved() / 1024**3, 3),
            "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
            "free_gb": round(free / 1024**3, 3),
            "total_gb": round(total / 1024**3, 3),
        }
