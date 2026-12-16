# Adaptive Interview System

A technical interview in Egyptian Arabic that adapts to each answer. It uses three models that were already trained; none were retrained or changed:

| Model | Role | Runs on |
|---|---|---|
| Qwen3-4B + Generation LoRA | Writes every interviewer message: opening, follow-ups, hints, redirects, topic changes, closing | GPU (4-bit), shared base |
| Qwen3-4B + Evaluation QLoRA | Scores each answer as structured JSON: verdict, score, reason, missing points | GPU, same shared base |
| Balanced Logistic Regression | Labels each answer Correct or Not Fully Correct, using the original features | CPU |

The two evaluators are stored and shown separately, and disagreements are recorded. Neither result overrides the other.

## Run it

Both commands start from the project root, each in its own terminal.

1. Start the backend:

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\start_backend.ps1
   ```

   The models take about 2 minutes to load. Add `-Mock` to use canned answers for UI work without the GPU.

2. Start the frontend:

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\start_frontend.ps1
   ```

3. Open http://localhost:5173. Upload a CV, review the profile, then run the interview. The report opens at the end.

## First-time setup (already done on this machine)

1. Create the Python environment. Python 3.12 is required. This GPU driver (CUDA 12.2) needs the CUDA 11.8 build of PyTorch.

   ```powershell
   py -3.12 -m venv .venv
   .venv\Scripts\python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
   .venv\Scripts\python -m pip install -r requirements.txt
   ```

2. Download the base model into `models/base_qwen3_4b`, pinned to the revision in `REVISION.txt`:

   ```powershell
   .venv\Scripts\python scripts\download_base_model.py
   ```

   If the download is interrupted, `scripts\resume_base_shards.py` resumes it and checks every file's SHA-256.

3. Recreate the binary classifier's feature module, copied word for word from the notebook:

   ```powershell
   .venv\Scripts\python scripts\extract_answer_features.py --out models/binary_classifier
   ```

4. Optional: copy `.env.example` to `.env` to change paths or settings.

## Tests

```powershell
.venv\Scripts\python -m pytest app/backend/tests -q
.venv\Scripts\python scripts\phase2\test_prompts.py
.venv\Scripts\python scripts\phase2\test_binary.py
```

- **pytest** runs the backend tests (mocked Qwen, real binary classifier).
- **test_prompts.py** checks the prompts are identical to the notebooks.
- **test_binary.py** reproduces the notebook's 17 example predictions.
- With the backend running, `scripts\phase3\smoke_api.py` runs a full interview on the real models.

## Layout

- `app/backend/`: FastAPI and the model layer. The API contract is in its README.
- `app/frontend/`: React UI.
- `models/`: the trained artifacts (read-only) and the downloaded base model.
- `notebooks/`, `documentation/`: the originals, unchanged. `documentation/PHASE2_READINESS_REPORT.md` covers model compatibility, memory and timing.
- `data/`: the SQLite database of interviews (candidate data; not committed).

## Known limits

- **Speed:** on a GTX 1650 the models write about 2–3 tokens per second. Each interviewer reply takes 20–60 s. If a background evaluation is already running, a reply can wait for it.
- **Evaluator format errors:** the evaluator sometimes produces slightly malformed JSON, which is also why the training notebook reported 89% valid outputs. Two narrow repairs fix only the formatting, and the result is flagged in the report.
- **Binary classifier:** it relies heavily on answer length, and its confidence is uncalibrated. Treat it as a review aid.
- **Reference answers:** each question's reference answer and criteria are written by the base model with the adapters turned off.
