"""Resume the partially downloaded Qwen3-4B shards with HTTP Range requests.

huggingface_hub keeps partial files as
  <dir>/.cache/huggingface/download/<name-hash>=.<sha256>.<suffix>.incomplete
The sha256 in that name is the LFS hash of the finished file, so every resumed
shard is verified against it before it is moved into place. Nothing is kept
if the hash does not match.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import urllib.request

REPO = "Qwen/Qwen3-4B"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="models/base_qwen3_4b")
    args = ap.parse_args()
    root = Path(args.dir)
    from huggingface_hub import HfApi

    api = HfApi()
    rev = api.model_info(REPO).sha
    info = api.model_info(REPO, revision=rev, files_metadata=True)
    shards = {s.rfilename: s for s in info.siblings if s.rfilename.endswith(".safetensors")}
    dl = root / ".cache" / "huggingface" / "download"

    for name, sib in sorted(shards.items()):
        target = root / name
        sha, size = sib.lfs.sha256, sib.lfs.size
        if target.exists() and target.stat().st_size == size:
            print(f"{name}: present ({size/1e9:.2f} GB)")
            continue
        partials = sorted(dl.glob(f"*.{sha}.*.incomplete"), key=lambda p: p.stat().st_size, reverse=True)
        part = partials[0] if partials else dl / f"resume.{sha}.manual.incomplete"
        for extra in partials[1:]:
            extra.unlink()  # smaller duplicate partials of the same file
        url = f"https://huggingface.co/{REPO}/resolve/{rev}/{name}"
        for attempt in range(1, 21):
            have = part.stat().st_size if part.exists() else 0
            if have >= size:
                break
            print(f"{name}: {have/1e9:.2f}/{size/1e9:.2f} GB, attempt {attempt}", flush=True)
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    if r.status != 206:
                        raise RuntimeError(f"expected 206 Partial Content, got {r.status}")
                    last = time.time()
                    with part.open("ab") as f:
                        for chunk in iter(lambda: r.read(8 << 20), b""):
                            f.write(chunk)
                            have += len(chunk)
                            if time.time() - last > 15:
                                print(f"  {have/1e9:.2f} GB", flush=True)
                                last = time.time()
            except Exception as e:  # network errors: back off and resume
                print(f"  interrupted: {e}", flush=True)
                time.sleep(min(60, 5 * attempt))
        if part.stat().st_size != size:
            print(f"{name}: FAILED, size {part.stat().st_size} != {size}")
            return 1
        print(f"{name}: verifying sha256 ...", flush=True)
        got = sha256_of(part)
        if got != sha:
            part.unlink()
            print(f"{name}: HASH MISMATCH, partial deleted; run again to redownload")
            return 1
        os.replace(part, target)
        print(f"{name}: OK")

    for name, sib in shards.items():
        p = root / name
        if not (p.exists() and p.stat().st_size == sib.lfs.size):
            print("incomplete:", name)
            return 1
    (root / "REVISION.txt").write_text(f"{REPO}@{rev}\n", encoding="utf-8")
    print(f"ALL SHARDS COMPLETE, revision {rev}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
