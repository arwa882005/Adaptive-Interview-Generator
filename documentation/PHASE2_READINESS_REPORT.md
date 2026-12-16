# Phase 2 – Model Compatibility & Readiness Report

Date: 2026-12-16 · Hardware: GTX 1650 4 GB (CC 7.5), 15.4 GB RAM, driver 536.67 (CUDA 12.2)
Raw results: `outputs/phase2/{generation,evaluation,shared}.json`

No model was retrained, and no original artifact, dataset or notebook was modified.

## 1. Readiness summary

| Model | Status | Evidence |
|---|---|---|
| Base `Qwen/Qwen3-4B` | Ready | Pinned at revision `1cfa9a7208912126459214e8b04321603b3df60c` (`models/base_qwen3_4b/REVISION.txt`). All 3 shards SHA-256 verified. All 398 indexed tensors present. |
| Generation LoRA | Ready | 4/4 test turns gave valid training-format JSON with the expected action (`initial_question`, `follow_up`, `redirect_to_question`, `end_interview`), in Egyptian Arabic. |
| Evaluation QLoRA | Ready, with a flagged repair | 5/5 verdicts matched the expected labels. 2/5 outputs were missing the final `}` (see §4). |
| Binary classifier | Ready | 17/17 notebook probes reproduced exactly. Uses the original `answer_features.py` taken verbatim from notebook cell 4. |

## 2. Compatibility checks

- **Prompts:** `ais_core/prompts.py` is byte-identical to the notebook functions, checked with `scripts/phase2/test_prompts.py`. The generation prompt keeps its literal `\n`.
- **Tokenizer:** the base and adapter `tokenizer.json` files differ only in decoder metadata. In 56 comparisons (Arabic, English, code, emoji, JSON, chat template), token ids, decoded text and chat template were all identical. The tokenizer saved with the adapters is the one used.
- **Adapter sharing:** verified, not assumed. Both adapters have the same LoRA configuration (r=16, α=32, 7 target modules, same base). One base was loaded with two named adapters and switched gen → eval → gen → base → eval. The outputs were **bit-identical** to loading each adapter alone (22/22). Disabling the adapters gives the base's behaviour, and the adapter changed the output in 4/4 cases.
- **Software stack:** torch 2.7.1+cu118 instead of the training stack's 2.14.1, because the installed driver can't run CUDA 12.6. transformers 5.23.0, peft 0.22.0 and bitsandbytes 0.50.2 match training. Base weights are quantized to 4-bit NF4 with fp16 compute; the GPU has no bf16 support.

## 3. Memory & timing (GTX 1650)

| Configuration | GPU allocated | Peak during inference |
|---|---|---|
| Base 4-bit | 2.50 GB | – |
| + generation adapter | 2.62 GB | 2.81 GB |
| + both adapters (shared base) | 2.74 GB | 2.98 GB |
| Two separate bases (not used) | ~5.2 GB, does not fit | – |
| Binary classifier | CPU, about 10 s load, 4.5 ms per prediction | – |

- Base load takes 110–175 s; this happens once, at server start. Loading an adapter takes 5–7 s the first time it is used.
- **Generation speed: about 1.5–2.5 tokens/s.** One interviewer turn takes about 30–50 s. One evaluation takes about 35–60 s.
- Reported free VRAM drops to 0 while the model is loaded, because other apps (Windows desktop, Steam, browsers) hold about 1.3 GB. This probably pushes the driver to spill into system memory, which would explain the speed.
- In one run a single generation stalled for 81 minutes and then finished with the correct output. This looks like the PC going to sleep or a memory spill.

**Recommended strategy:** one shared 4-bit base with both adapters (SHARE_BASE=1), switching adapters per call; the binary classifier on CPU. SHARE_BASE=0 (load and unload sequentially) remains available as a fallback, at a cost of about 5 s per switch.

## 4. Risks and mitigations

1. **Truncated evaluator JSON.** The evaluator sometimes stops right after `missing_points` without the closing `}`; this happened 2/5 times. It also explains the notebook's 89% valid-JSON figure, because the notebook's `extract_json` rejects these outputs too.
   - Mitigation: `parse_evaluation_output_with_meta` first uses the notebook's exact decoding. If that fails, it appends only the missing closing brackets and returns `repaired: true`. It refuses whenever a string is left open, so it never invents a value. Strict mode (`allow_repair=False`) is still available.
   - If parsing fails anyway, the turn records "evaluator failed" and keeps the binary result. Nothing is overridden.
2. **Latency.** About 1–2 minutes per turn when the evaluation and the next question both run. Proposed for Phase 3:
   - Generate the next question first.
   - Run both evaluators in a background queue, with progress shown in the UI.
   - Free VRAM (close Steam and GPU-accelerated apps) and keep the PC awake during interviews.
3. **The binary model leans heavily on answer length** (length-only baseline 94.4% vs model 95.4%), and its probability is uncalibrated. It is shown as-is with `needs_review`, next to the evaluator's verdict. Disagreements are recorded.
4. **The generator's training notebook was not provided**, so its training-time load dtype is unknown. The adapter outputs look correct and in format.
5. **Model wording:** the opening question used feminine verb forms for a male candidate. This is the model's own output and is left unchanged.

## 5. Files added in Phase 2

- `app/backend/ais_core/`: `config.py`, `prompts.py`, `binary.py`, `llm.py`.
- `models/binary_classifier/answer_features.py`, regenerated from notebook cell 4.
- `scripts/download_base_model.py` and `scripts/resume_base_shards.py`.
- Tests: `scripts/phase2/test_prompts.py`, `test_binary.py`, `test_qwen.py`, `compare_shared.py`, `gpu_check.py`.
