"""Predictions for the reserve campaign (docs/TFG/preregistre-marges-2060.md), before measuring.

    uv run --locked python scripts/offload-2060/predict_marges.py --out <dir>/predicciones

Jaull never applies a GPU reserve below 1 GiB, so a reserve R is emulated by telling it there is
1 GiB - R more free VRAM (`--vram-gib`): the plan has to fit `required + 1 GiB <= free + 1 GiB - R`,
which is `required + R <= free`. For each case and reserve it saves `jaull estimate --device auto`
and the -ngl of its runtime recommendation.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path

RESERVES_MIB = (0, 256, 512, 768, 1024)
CASES = ("O1", "O2", "O3", "O4")
MiB = 2**20

parser = argparse.ArgumentParser()
parser.add_argument("--out", required=True)
args = parser.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)


def run(cmd: list[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()


def free_vram_mib() -> int:
    return int(run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]))


commit = run(["git", "rev-parse", "HEAD"])
dirty = bool(run(["git", "status", "--porcelain", "--", "src"]))
(OUT / "commit.txt").write_text(f"jaull_commit={commit}\nsrc_dirty={dirty}\n", encoding="utf-8")

cases = {row["id"]: row for row in csv.DictReader(
    Path("scripts/offload-2060/cases.csv").read_text(encoding="utf-8").splitlines())}
rows = []
for cid in CASES:
    case = cases[cid]
    free = free_vram_mib()
    for reserve in RESERVES_MIB:
        vram_gib = (free + 1024 - reserve) / 1024
        estimate = json.loads(run([
            "jaull", "estimate", case["repo"], "-q", case["quant"], "-c", case["ctx"],
            "--device", "auto", "--vram-gib", f"{vram_gib:.4f}", "--json",
        ]))
        text = json.dumps(estimate, indent=2)
        (OUT / f"{cid}-R{reserve}.json").write_text(text, encoding="utf-8")
        fit = estimate.get("hardware_fit") or {}
        recommendation = estimate.get("runtime_recommendation") or {}
        flags = {f["name"]: f["value"] for f in recommendation.get("flags", [])}
        required = fit.get("gpu_required_bytes")
        device_reserve = fit.get("device_reserve_bytes") or 0
        rows.append({
            "id": cid, "ctx": case["ctx"], "reserve_mib": reserve, "free_vram_mib": free,
            "vram_gib_passed": round(vram_gib, 4), "mode": fit.get("mode"),
            "gpu_blocks": (f"{fit.get('gpu_transformer_blocks')}/"
                           f"{fit.get('total_transformer_blocks')}"),
            "ngl": flags.get("--n-gpu-layers"),
            "predicted_gpu_use_mib": (None if required is None
                                      else round((required - device_reserve) / MiB)),
        })
        print(f"{cid} R={reserve:>4} MiB  ngl {rows[-1]['ngl']}  blocks {rows[-1]['gpu_blocks']}")

with (OUT / "predicciones-marges.csv").open("w", newline="", encoding="utf-8") as fh:
    writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f"commit {commit} (src dirty: {dirty}); {len(rows)} predictions in {OUT}")
