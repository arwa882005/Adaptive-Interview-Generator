"""Phase 2: check that sharing one base model does not change either adapter's outputs.

Compares outputs/phase2/shared.json against generation.json and evaluation.json
(single-adapter runs). With greedy decoding the texts are expected to be identical.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "phase2"
sys.stdout.reconfigure(encoding="utf-8")

gen = json.loads((OUT / "generation.json").read_text(encoding="utf-8"))
eva = json.loads((OUT / "evaluation.json").read_text(encoding="utf-8"))
sh = json.loads((OUT / "shared.json").read_text(encoding="utf-8"))

ok = True


def cmp(name, a_rows, b_rows):
    global ok
    for a, b in zip(a_rows, b_rows):
        same = a["raw"] == b["raw"]
        ok &= same
        print(f"{'IDENTICAL' if same else 'DIFFERENT'}  {name:<34} {a['case']}")


cmp("generation alone vs shared #1", gen["generation"], sh["generation"])
cmp("generation alone vs shared #2", gen["generation"], sh["generation_again"])
cmp("evaluation alone vs shared #1", eva["evaluation"], sh["evaluation"])
cmp("evaluation alone vs shared #2", eva["evaluation"], sh["evaluation_again"])
cmp("base (adapters off) alone vs shared", gen["base_no_adapter"], sh["base_no_adapter"])
differs = sum(a["raw"] != b["raw"] for a, b in zip(gen["generation"], gen["base_no_adapter"]))
print(f"adapter changes output vs base: {differs}/{len(gen['generation'])} cases differ")
print("SHARED BASE REPRODUCES SINGLE-ADAPTER OUTPUTS:", ok)
sys.exit(0 if ok else 1)
