"""Download the Qwen/Qwen3-4B base model into models/base_qwen3_4b (pinned revision, resumable).

Run with HF_HUB_DISABLE_XET=1 if the Xet CDN is unreliable on your network.
Retries on network errors; already-complete files are skipped.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "models" / "base_qwen3_4b"
REPO = "Qwen/Qwen3-4B"

sha = HfApi().model_info(REPO).sha
print("revision", sha, flush=True)
for attempt in range(1, 6):
    try:
        snapshot_download(REPO, revision=sha, local_dir=str(TARGET), max_workers=2)
        (TARGET / "REVISION.txt").write_text(sha + "\n", encoding="utf-8")
        print("download complete", flush=True)
        sys.exit(0)
    except Exception as e:  # network errors: retry with backoff
        print(f"attempt {attempt} failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
        time.sleep(10 * attempt)
sys.exit(1)
