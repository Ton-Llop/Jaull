"""Write Jaull's GPU predictions and serve plans for every case, before any measurement.

Run on native Windows from the repository root, with nothing else on the GPU:

    uv run --locked python scripts/offload-2060/predict.py \
        --out validation/offload-2060-<date>/predicciones

For each case it stores:
- <id>-estimate.json: `jaull estimate <repo> -q <quant> -c <ctx> --device gpu --json`.
- <id>-estimate-auto.json: the same with --device auto, whose runtime recommendation carries
  the -ngl Jaull picks when the model needs offload.
- <id>-plan.json: what `jaull serve start` would launch (one user, that context), from
  AdvisorService.plan_server, the same call the CLI makes before it starts the server.
  Planning needs the GGUF on disk, so this downloads it (and verifies its SHA-256) if missing.
  Nothing is started.
and a summary CSV, with the free VRAM nvidia-smi reports right before each case.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path

from jaull.advisor.service import AdvisorService
from jaull.application.serving.planner import ServerSizingError
from jaull.exceptions import JaullError

parser = argparse.ArgumentParser()
parser.add_argument("--cases", default="scripts/offload-2060/cases.csv")
parser.add_argument("--out", required=True)
args = parser.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
MiB = 2**20


def run(cmd: list[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()


def free_vram_mib() -> int:
    return int(run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]))


def mib(value: int | None) -> float | None:
    return None if value is None else round(value / MiB, 1)


commit = run(["git", "rev-parse", "HEAD"])
dirty = bool(run(["git", "status", "--porcelain", "--", "src"]))
(OUT / "commit.txt").write_text(f"jaull_commit={commit}\nsrc_dirty={dirty}\n", encoding="utf-8")

advisor = AdvisorService.default()
rows = []
cases = list(csv.DictReader(Path(args.cases).read_text(encoding="utf-8").splitlines()))
for case in cases:
    cid, repo, quant, ctx = case["id"], case["repo"], case["quant"], int(case["ctx"])
    row: dict[str, object] = {"id": cid, "repo": repo, "quant": quant, "ctx": ctx}

    row["free_vram_before_estimate_mib"] = free_vram_mib()
    estimate = json.loads(run([
        "jaull", "estimate", repo, "-q", quant, "-c", str(ctx), "--device", "gpu", "--json",
    ]))
    (OUT / f"{cid}-estimate.json").write_text(json.dumps(estimate, indent=2), encoding="utf-8")
    memory = estimate["memory"]
    row["est_weights_mib"] = mib(memory["weights_bytes"])
    row["est_kv_mib"] = mib(memory["kv_cache_bytes"])
    row["est_overhead_mib"] = mib(memory["runtime_overhead_bytes"])
    row["est_total_mib"] = mib(memory["total_bytes"])
    row["est_status"] = estimate["assessment"].get("status")

    # --device gpu asks for the whole model on the GPU and recommends nothing when it does not
    # fit. The placement with offload, and the -ngl Jaull recommends, come from --device auto.
    auto = json.loads(run([
        "jaull", "estimate", repo, "-q", quant, "-c", str(ctx), "--device", "auto", "--json",
    ]))
    (OUT / f"{cid}-estimate-auto.json").write_text(json.dumps(auto, indent=2), encoding="utf-8")
    auto_fit = auto.get("hardware_fit") or {}
    auto_flags = {
        flag["name"]: flag["value"]
        for flag in (auto.get("runtime_recommendation") or {}).get("flags", [])
    }
    row["auto_status"] = auto["assessment"].get("status")
    row["auto_mode"] = auto_fit.get("mode")
    row["auto_gpu_blocks"] = (
        f"{auto_fit.get('gpu_transformer_blocks')}/{auto_fit.get('total_transformer_blocks')}"
    )
    row["auto_ngl"] = auto_flags.get("--n-gpu-layers")
    row["auto_gpu_required_mib"] = mib(auto_fit.get("gpu_required_bytes"))
    row["auto_ram_required_mib"] = mib(auto_fit.get("ram_required_bytes"))
    row["auto_available_vram_mib"] = mib(auto_fit.get("available_vram_bytes"))

    artifact = advisor.prepare_serve_artifact(repo, quantization=quant, revision=None)
    row["file"] = artifact.filename
    row["free_vram_before_plan_mib"] = free_vram_mib()
    try:
        plan = advisor.plan_server(repo_id=repo, artifact=artifact, users=1, context_per_user=ctx)
    except (ServerSizingError, JaullError) as exc:
        (OUT / f"{cid}-plan.json").write_text(
            json.dumps({"refused": type(exc).__name__, "message": str(exc)}, indent=2),
            encoding="utf-8",
        )
        row["plan"] = f"refused: {type(exc).__name__}"
        rows.append(row)
        print(f"{cid}  plan refused: {exc}")
        continue

    fit = plan.sizing.estimate.hardware_fit
    flags = {flag.name: flag.value for flag in plan.launch.flags}
    record = {
        "alias": plan.alias,
        "backend": plan.backend.value,
        "build": plan.build,
        "server_binary": plan.server_binary.name,
        "load_mode": plan.load_mode,
        "sleep_idle_seconds": plan.sleep_idle_seconds,
        "prompt_cache_bytes": plan.prompt_cache_bytes,
        "sizing": {
            "parallel": plan.sizing.parallel,
            "context_per_user": plan.sizing.context_per_user,
            "total_context": plan.sizing.total_context,
        },
        "context_limit_per_user": (
            plan.context_limit.largest_per_user if plan.context_limit else None
        ),
        "launch_flags": flags,
        "launch_reasons": plan.launch.reasons,
        "launch_warnings": plan.launch.warnings,
        "hardware_fit": None if fit is None else {
            **fit.model_dump(mode="json"),
            "gpu_physical_bytes": fit.gpu_physical_bytes,
            "ram_physical_bytes": fit.ram_physical_bytes,
        },
    }
    (OUT / f"{cid}-plan.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    row["plan_ngl"] = flags.get("--n-gpu-layers")
    if fit is not None:
        row["fit_mode"] = fit.mode.value
        row["gpu_blocks"] = f"{fit.gpu_transformer_blocks}/{fit.total_transformer_blocks}"
        row["gpu_physical_mib"] = mib(fit.gpu_physical_bytes)
        row["gpu_required_mib"] = mib(fit.gpu_required_bytes)
        row["ram_physical_mib"] = mib(fit.ram_physical_bytes)
        row["available_vram_mib"] = mib(fit.available_vram_bytes)
    rows.append(row)
    print(f"{cid}  ngl {row['plan_ngl']}  mode {row.get('fit_mode')}  "
          f"gpu {row.get('gpu_physical_mib')} / required {row.get('gpu_required_mib')} MiB")

fields: list[str] = []
for row in rows:
    fields += [key for key in row if key not in fields]
with (OUT / "predicciones.csv").open("w", newline="", encoding="utf-8") as fh:
    writer = csv.DictWriter(fh, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
print(f"commit {commit} (src dirty: {dirty}); {len(rows)} cases written to {OUT}")
