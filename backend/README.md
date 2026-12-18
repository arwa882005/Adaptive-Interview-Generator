# Backend: FastAPI

```
app/backend/
  ais_core/        model layer (Phase 2): exact notebook prompts/parsers, Qwen manager, binary classifier
  server/          API (Phase 3)
    settings.py    app settings (.env)
    db.py          SQLite: sessions, messages, questions, answers, jobs
    cv_parser.py   upload validation, PDF/DOCX/TXT text, rule-based profile
    aux_prompts.py base-model prompts: CV profile, reference answer + criteria
    models.py      ModelHub (one shared Qwen base + 2 adapters, binary on CPU), GPU job worker
    engine.py      interview orchestration, turn policy, reports
    main.py        FastAPI routes
  tests/           pytest (mock Qwen + real binary classifier)
```

## Run

From the project root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn server.main:app --app-dir app/backend --host 127.0.0.1 --port 8000
```

- The base model takes about 2–3 minutes to load. `GET /api/health` reports `models.qwen` as `loading` and then `ready`.
- To work on the UI without the GPU, set `MOCK_MODELS=1`. All mock output is labelled `mock`.
- Tests: `.\.venv\Scripts\python.exe -m pytest app/backend/tests -q`

## How a turn works

Models: Model 1 is the generation LoRA, Model 2 is the structured-evaluation QLoRA, and Model 3 is the binary classifier.

1. The candidate posts an answer, and the server replies `202`.
2. The `next_turn` job runs. The worker gives it the highest priority because the candidate is waiting.
   1. **Rules** sort the message into one category: an answer, "I don't know", unclear, a request to repeat, or a question about the job.
   2. **Model 3** scores the answer on the CPU in a few milliseconds. The base model has already written this question's reference answer and criteria while the candidate was typing.
   3. If the answer looks unrelated, **Model 2** runs before the next question. "Unrelated" means Model 3 says it is not fully correct and its own similarity to the reference and criteria is near 0. An `irrelevant` verdict then leads to off-topic handling. This is `EVALUATION_TIMING=auto`.
   4. The policy picks one of the generator's 15 trained task types, and **Model 1** writes the reply.
3. Then two background jobs run:
   - the reference answer for the new question (base model, adapters off);
   - Model 2's evaluation of the answer, if it hasn't already run.

The two evaluators' results are stored separately, with `agreement` set to `agree` or `disagree`. Neither overrides the other.

## API (all JSON unless noted)

| Method | Path | Notes |
|---|---|---|
| GET | `/api/health` | Model status, GPU memory, worker state. |
| POST | `/api/models/load` | Start loading the models if `LOAD_MODELS_ON_STARTUP=0`. |
| POST | `/api/sessions` | **multipart.** Fields: `cv` (PDF/DOCX/TXT, ≤ 5 MB), `job_role` (required), `job_description`, `candidate_name`, `difficulty` (beginner / intermediate / advanced), `num_topics` (1–6). Returns `201` with the session view, in status `extracting`. |
| GET | `/api/sessions` | List of sessions. |
| GET | `/api/sessions/{id}` | **Session view.** Poll this endpoint. |
| PUT | `/api/sessions/{id}/profile` | Edit during `review` only: `candidate_name`, `job_role`, `job_description`, `skills[]`, `projects[]`, `topics[]` (1–6), `difficulty`. |
| POST | `/api/sessions/{id}/start` | Moves `review` to `in_progress` and queues the opening question. Returns `202`. |
| POST | `/api/sessions/{id}/answers` | Body `{"text": "..."}` (≤ 4000 characters). Returns `202`, or `409` while the interviewer is still replying. |
| POST | `/api/sessions/{id}/end` | End early; queues the closing message. Returns `202`. |
| POST | `/api/sessions/{id}/retry` | Re-queue failed jobs, for example after GPU out-of-memory. |
| GET | `/api/sessions/{id}/report` | Per question: question, reference, criteria, answers, binary result, structured evaluation, agreement, routing decision. Also a summary and the transcript. `complete` becomes true once every evaluation has finished. |
| DELETE | `/api/sessions/{id}` | Delete every record of the session. |

### Session view fields

- `status`: one of `extracting`, `review`, `in_progress`, `completed`.
- `awaiting`: what the session is waiting for.
  - `profile`: CV extraction is running.
  - `interviewer`: a model reply is on the way.
  - `candidate`: the UI should accept input.
  - `null`: nothing is pending.
- `queue_position`: how many jobs are ahead of the interviewer's reply.
- `messages[]`: each has `role`, `text`, `action` and `task_type`.
- `profile`, `profile_source` (`llm`, `llm+rules` or `rules`), `profile_notes`.
- `plan`: `topics` and `difficulty`.
- `progress`.
- `evaluations_pending`.
- `error`: a message that is safe to show the user; `/retry` re-queues the failed jobs.

## Privacy

- **CV files** are parsed in memory and never written to disk.
- **CV text** is cleared once the profile has been extracted.
- **Logs** contain session and job ids only, never CV content, answers or model text.
- **Deletion:** `DELETE /api/sessions/{id}` removes everything stored for a session.
