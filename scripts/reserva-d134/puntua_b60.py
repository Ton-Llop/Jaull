"""Verdicts of the D134 validation on the B60 (docs/TFG/preregistre-reserva-d134.md).

    python scripts/reserva-d134/puntua_b60.py validation/reserva-d134-<date>/B60

As preregistered for the B60, a case works if llama.cpp projects no more than the free VRAM, the
model loads and it generates 512 tokens from a short prompt; the context is not filled.
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

PREDICTIONS = Path(__file__).resolve().parent / "prediccions-B60.csv"
# Free VRAM the predictions used: the 2026-11-24 context campaign (preregistration).
PREDICTION_FREE_MIB = 23613
BREAKDOWN = re.compile(
    r"Vulkan1 \(.*?\) \| +\d+ = +(\d+) \+ \( *(\d+) = +(\d+) \+ +(\d+) \+ +(\d+)\)"
)
HOST = re.compile(r"Vulkan_Host model buffer size = +([\d.]+) MiB")
RS = re.compile(r"Vulkan1 RS buffer size = +([\d.]+) MiB")
GENERATED = re.compile(r"tokens=(\d+) tok/s=([\d.]+)")


def run(folder: Path, case: str) -> dict:
    runs = sorted(folder.glob(f"{case}-*"))
    if len(runs) != 1:
        raise SystemExit(f"{case}: {len(runs)} folders")
    log = (runs[0] / "server.log").read_text(encoding="utf-8", errors="replace")
    summary = (runs[0] / "summary.txt").read_text(encoding="utf-8")
    free, projected, model, context, compute = map(int, BREAKDOWN.search(log).groups())
    rs = RS.search(log)
    generated = GENERATED.search(summary)
    return {
        "free": free,
        "projected": projected,
        "model": model,
        "host": float(HOST.search(log)[1]),
        "kv": context,
        "rs": float(rs[1]) if rs else 0.0,
        "compute": compute,
        "works": projected <= free and generated is not None and generated[1] == "512",
        "tok_s": float(generated[2]) if generated else None,
    }


def main(folder: Path) -> None:
    rows = list(csv.DictReader(PREDICTIONS.read_text(encoding="utf-8").splitlines()))
    print(
        "| Cas | Context | D134 / 1 GiB | Previst llama.cpp / lliure (MiB) | Hi queda | Funciona |"
        " Generació (tok/s) | Jaull - llama.cpp (MiB) |"
    )
    print("|---|---:|---|---|---:|---|---:|---:|")
    chosen_work, false_negatives = True, 0
    for p in rows:
        m = run(folder, p["id"])
        predicted = PREDICTION_FREE_MIB - int(p["left_without_reserve_mib"])
        d134, one_gib = p["d134_fits"] == "True", p["1gib_fits"] == "True"
        if d134:
            chosen_work &= m["works"]
        elif m["works"]:
            false_negatives += 1
        cells = [
            p["id"],
            p["context"],
            f"{'sí' if d134 else 'no'} / {'sí' if one_gib else 'no'}",
            f"{m['projected']} / {m['free']}",
            m["free"] - m["projected"],
            "sí" if m["works"] else "NO",
            f"{m['tok_s']:.1f}" if m["tok_s"] else "-",
            predicted - m["projected"],
        ]
        print("| " + " | ".join(str(c) for c in cells) + " |")
    print(f"\nH1 a la B60: {'es compleix' if chosen_work else 'NO es compleix'}")
    print(f"Configuracions que D134 rebutja i funcionen: {false_negatives}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
