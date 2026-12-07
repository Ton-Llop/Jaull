"""Predictions for the D134 validation (docs/TFG/preregistre-reserva-d134.md), before measuring.

    uv run --locked python scripts/reserva-d134/prediu.py --cases scripts/reserva-d134/casos-A.csv \
        --out validation/reserva-d134-<date>/A/prediccions

For each case it saves `jaull estimate --device auto --json` twice, with the D134 headroom and
with a 1 GiB reserve (`--device-reserve-gib 1`), and the -ngl of each runtime recommendation.
It downloads and verifies the GGUF first, so the measurement finds it on disk.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path

from jaull.advisor.service import AdvisorService

MiB = 2**20
PLANS = {"d134": [], "1gib": ["--device-reserve-gib", "1"]}

parser = argparse.ArgumentParser()
parser.add_argument("--cases", required=True)
parser.add_argument("--out", required=True)
args = parser.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)


def run(cmd: list[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()


def free_vram_mib() -> int | None:
    try:
        return int(run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]))
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None


commit = run(["git", "rev-parse", "HEAD"])
dirty = bool(run(["git", "status", "--porcelain", "--", "src"]))
(OUT / "commit.txt").write_text(f"jaull_commit={commit}\nsrc_dirty={dirty}\n", encoding="utf-8")

advisor = AdvisorService.default()
rows = []
for case in csv.DictReader(Path(args.cases).read_text(encoding="utf-8").splitlines()):
    cid, repo, quant, ctx = case["id"], case["repo"], case["quant"], case["ctx"]
    artifact = advisor.prepare_serve_artifact(repo, quantization=quant, revision=None)
    row: dict[str, object] = {"id": cid, "repo": repo, "quant": quant, "ctx": ctx,
                              "file": artifact.filename, "free_vram_mib": free_vram_mib()}
    for plan, extra in PLANS.items():
        estimate = json.loads(run(["jaull", "estimate", repo, "-q", quant, "-c", ctx,
                                   "--device", "auto", "--json", *extra]))
        (OUT / f"{cid}-{plan}.json").write_text(json.dumps(estimate, indent=2), encoding="utf-8")
        fit = estimate.get("hardware_fit") or {}
        recommendation = estimate.get("runtime_recommendation") or {}
        flags = {f["name"]: f["value"] for f in recommendation.get("flags", [])}
        row[f"{plan}_reserve_mib"] = round((fit.get("device_reserve_bytes") or 0) / MiB)
        row[f"{plan}_mode"] = fit.get("mode")
        row[f"{plan}_ngl"] = flags.get("--n-gpu-layers")
    rows.append(row)
    print(f"{cid}  D134 {row['d134_mode']} -ngl {row['d134_ngl']} "
          f"(reserva {row['d134_reserve_mib']})  |  "
          f"1 GiB {row['1gib_mode']} -ngl {row['1gib_ngl']}")

with (OUT / "prediccions.csv").open("w", newline="", encoding="utf-8") as fh:
    writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f"commit {commit} (src dirty: {dirty}); {len(rows)} cases in {OUT}")
