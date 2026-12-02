"""Write llmfit's CPU predictions for every case of a cases CSV, before any measurement.

    uv run python scripts/cpu/predict_llmfit.py --cases scripts/cpu/cases-v3.csv --out <folder>

llmfit's cpu_only path, RAM in MiB (its *_gb fields are binary). The RAM given to llmfit does not
change its estimate, only its verdict, which is not used: the verdict uses the measured free RAM.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path

LLMFIT_NAMES = {
    "bartowski/Llama-3.2-1B-Instruct-GGUF": "meta-llama/Llama-3.2-1B-Instruct",
    "bartowski/Llama-3.2-3B-Instruct-GGUF": "meta-llama/Llama-3.2-3B-Instruct",
    "bartowski/Phi-3.5-mini-instruct-GGUF": "microsoft/Phi-3.5-mini-instruct",
    "bartowski/gemma-2-2b-it-GGUF": "google/gemma-2-2b-it",
    "bartowski/Mistral-7B-Instruct-v0.3-GGUF": "mistralai/Mistral-7B-Instruct-v0.3",
    "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF": "meta-llama/Llama-3.1-8B-Instruct",
    "bartowski/Qwen2.5-14B-Instruct-GGUF": "Qwen/Qwen2.5-14B-Instruct",
}

parser = argparse.ArgumentParser()
parser.add_argument("--cases", default="scripts/cpu/cases-v3.csv")
parser.add_argument("--out", required=True)
args = parser.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

version = subprocess.run(["llmfit", "--version"], capture_output=True, text=True, check=True)
rows = []
with Path(args.cases).open(encoding="utf-8") as handle:
    cases = list(csv.DictReader(handle))
for case in cases:
    model = LLMFIT_NAMES[case["repo"]]
    command = ["llmfit", "--memory", "0M", "--ram", "16G", "plan", model,
               "--context", case["ctx"], "--quant", case["quant"], "--json"]
    plan = json.loads(subprocess.run(command, capture_output=True, text=True, check=True).stdout)
    (out / f"{case['id']}-llmfit.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    path = next(p for p in plan["run_paths"] if p["path"] == "cpu_only")
    fp16 = next(k for k in plan["kv_alternatives"] if k["kv_quant"] == "fp16")
    rows.append({
        "id": case["id"], "llmfit_model": model, "quant": case["quant"], "ctx": case["ctx"],
        "ram_mib": round(path["minimum"]["ram_gb"] * 1024, 1),
        "kv_mib": round(fp16["kv_cache_gb"] * 1024, 1),
    })
    print(f"{case['id']}  llmfit RAM {rows[-1]['ram_mib']:>8} MiB  KV {rows[-1]['kv_mib']:>7} MiB")

with (out / "llmfit.csv").open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
(out / "llmfit-version.txt").write_text(version.stdout.strip() + "\n", encoding="utf-8")
print(f"{version.stdout.strip()}; {len(rows)} cases written to {out}")
