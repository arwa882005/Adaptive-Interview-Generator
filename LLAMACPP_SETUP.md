# Faster models with llama.cpp (LLM_BACKEND=llamacpp)

The original backend runs Qwen3-4B through transformers + bitsandbytes 4-bit. On a 4 GB GTX 1650
that decodes about 1.5–2.5 tokens/s, so each interviewer reply takes 30–60 s or more. llama.cpp
runs the same model and the same two LoRA adapters from GGUF files, with kernels built for
small GPUs. It is usually several times faster on this kind of card. These numbers are estimates;
measure on your machine (each record's `meta.seconds` and `new_tokens` show the real speed).

Nothing else in the app changes: the prompts, the parsers, the policy and the binary classifier are
the same. The backend still builds every prompt with the adapters' own tokenizer and chat template
(`enable_thinking=False`) and sends the exact token ids. Decoding is still greedy.

**Expected difference:** outputs are close to the transformers path but not bit-identical, because
the base is quantized with Q4_K_M instead of NF4. Re-check a few interviews before relying on it.

## 1. Get llama.cpp

1. Download a prebuilt Windows release from https://github.com/ggml-org/llama.cpp/releases and
   unzip it to `tools\llama-bin\` (it contains `llama-server.exe` and `llama-quantize.exe`).
   - **CUDA build** (`...-bin-win-cuda-12.4-x64.zip` plus the matching `cudart-...` zip): fastest,
     but it needs a newer NVIDIA driver than the 536.67 currently installed (that driver supports
     CUDA 12.2). Update the driver from nvidia.com first.
   - **Vulkan build** (`...-bin-win-vulkan-x64.zip`): works with the current driver, a bit slower
     than CUDA but still far faster than bitsandbytes.
2. Clone the source for the Python converters and install their requirements into the venv:

```powershell
git clone https://github.com/ggml-org/llama.cpp tools\llama.cpp
.\.venv\Scripts\python -m pip install -r tools\llama.cpp\requirements\requirements-convert_hf_to_gguf.txt
```

`tools/` is only used locally. Don't commit it.

## 2. Convert the models (once)

```powershell
.\.venv\Scripts\python scripts\export_gguf.py --llama-cpp tools\llama.cpp --quantize-bin tools\llama-bin\llama-quantize.exe
```

This writes `models\gguf\qwen3-4b-Q4_K_M.gguf` (~2.5 GB) and the two adapters
`generation-lora-f16.gguf` and `evaluation-lora-f16.gguf`. It needs about 8 GB of free disk space
for the temporary f16 file, which is deleted at the end. The adapters are kept separate, so one base
serves both, like `SHARE_BASE=1`.

## 3. Run

Terminal 1, the model server:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start_llama_server.ps1
```

Wait for `server is listening on http://127.0.0.1:8080`. It loads in seconds, not minutes.

Terminal 2: set `LLM_BACKEND=llamacpp` in `.env`, then start the backend as usual
(`scripts\start_backend.ps1`). `GET /api/health` shows `memory.device = "llama.cpp"` and the adapter
ids it found.

## Tuning

- **Out of VRAM?** Close GPU apps, or start with `-Layers 30` to keep a few layers on the CPU.
- **More quality, more VRAM:** `export_gguf.py --quant Q5_K_M` and `start_llama_server.ps1 -Quant Q5_K_M`.
- `EVALUATION_TIMING=background` still helps: the next question never waits for an evaluation.
- If the backend can't find an adapter, its GGUF file name must contain `generation` / `evaluation`
  (or set `LLAMACPP_GENERATION_LORA_MATCH` / `LLAMACPP_EVALUATION_LORA_MATCH`).
- To go back, set `LLM_BACKEND=transformers`.
