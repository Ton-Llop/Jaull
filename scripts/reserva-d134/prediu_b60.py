"""B60 predictions for the D134 validation (docs/TFG/preregistre-reserva-d134.md), before measuring.

    uv run python scripts/reserva-d134/prediu_b60.py > scripts/reserva-d134/prediccions-B60.csv

The cases of b60-d134.sh, scored like the ablation of scripts/tfg/analisi_estimador.py: Jaull's
weights and KV against the free VRAM of the context campaign (23,613 MiB), with the D134 headroom
of a 24 GiB card and with 1 GiB. The Qwen3.8-27B, no longer on the Hub, uses the formula by hand.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import llmfit_vs_measured as lvm

from jaull.estimator.policies import gguf_device_headroom_bytes

MIB = 2**20
OVERHEAD_MIB = 256
D134_MIB = gguf_device_headroom_bytes(24 * 1024**3) / MIB
CASES = [  # id, model, quantization, context
    ("D1", lvm.CODER, "Q4_K_M", 50176), ("D2", lvm.CODER, "Q4_K_M", 52224),
    ("D3", lvm.DENSE_32B, "Q4_K_M", 13824), ("D4", lvm.DENSE_32B, "Q4_K_M", 14848),
    ("D5", lvm.HYBRID_27B, "Q4_K_M", 106496), ("D6", lvm.HYBRID_27B, "Q4_K_M", 122880),
]

print("id,context,weights_mib,kv_mib,left_without_reserve_mib,d134_reserve_mib,d134_fits,1gib_fits")
for case_id, (_model, repo), quant, context in CASES:
    if repo is None:  # Qwen3.8-27B: file, KV in one layer of four and recurrent state
        weights, kv = 15702.0, 0.0625 * context + 153.0
    else:
        memory = lvm.jaull_estimate(repo, quant, context)["memory"]
        weights, kv = memory["weights_bytes"] / MIB, memory["kv_cache_bytes"] / MIB
    left = lvm.B60_FREE_MIB - (weights + kv + OVERHEAD_MIB)
    print(f"{case_id},{context},{weights:.0f},{kv:.0f},{left:.0f},{D134_MIB:.0f},"
          f"{left >= D134_MIB},{left >= 1024}")
