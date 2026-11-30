"""Jaull's own memory components re-applied to the placement llama.cpp actually used.

Run from the repository root, after the campaign (it only reads files):

    python3 scripts/offload-2060/same_placement.py

The preregistered error compares Jaull's VRAM for its hardware_fit blocks with what llama.cpp
used at the -ngl Jaull emits, which puts one or two more blocks on the GPU. This script takes
the block count llama.cpp used from its CUDA0 KV buffer (KV per layer is uniform for these
models) and applies the same rules Jaull uses: the non-block weights and the GPU overhead go to
the GPU. The overhead is not re-split for the new placement, so this is an approximation. It is
a post-hoc analysis, not part of the preregistration.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path("validation/offload-2060-20261129")
MIB = 2**20
RUNS = {"O1": "O1-ngl26", "O2": "O2-ngl25", "O3": "O3-ngl22", "O4": "O4-ngl19", "O5": "O5-ngl20"}


def mib_after(pattern: str, text: str) -> float:
    match = re.search(pattern, text)
    if match is None:
        raise SystemExit(f"Not found in server.log: {pattern}")
    return float(match.group(1))


print("case  fit_blocks  real_blocks  gpu_jaull  gpu_meas  err"
      "  host_jaull  host_meas  err  total_err  (error = Jaull - measured)")
for case, run in RUNS.items():
    estimate = json.loads((ROOT / "predicciones" / f"{case}-estimate-auto.json").read_text())
    fit = estimate["hardware_fit"]
    bounds = fit["non_block_placement_bounds"]
    fit_blocks, total_blocks = fit["gpu_transformer_blocks"], fit["total_transformer_blocks"]
    per_block = bounds["gpu_transformer_block_weight_bytes"] / fit_blocks / MIB
    non_block = bounds["non_block_weight_bytes"] / MIB
    kv_layer = estimate["memory"]["kv_cache_bytes"] / MIB / total_blocks

    log = (ROOT / "mediciones" / run / "server.log").read_text(errors="ignore")
    real_blocks = round(mib_after(r"CUDA0 KV buffer size =\s+([\d.]+)", log) / kv_layer)
    gpu_meas = mib_after(r"CUDA0 \(RTX 2060\)\s+\|\s+\d+ = \d+ \+ \((\d+) =", log)
    host_meas = mib_after(r"- Host\s+\|\s+(\d+) =", log)

    gpu = real_blocks * (per_block + kv_layer) + non_block + fit["gpu_overhead_bytes"] / MIB
    host = (total_blocks - real_blocks) * (per_block + kv_layer) + fit["ram_overhead_bytes"] / MIB
    total_err = gpu + host - gpu_meas - host_meas
    print(f"{case}  {fit_blocks:>10}  {real_blocks:>11}"
          f"  {gpu:9.0f}  {gpu_meas:8.0f}  {gpu - gpu_meas:+4.0f}"
          f"  {host:10.0f}  {host_meas:9.0f}  {host - host_meas:+4.0f}  {total_err:+9.0f}")
