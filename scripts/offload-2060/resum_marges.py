"""Verdicts of the reserve campaign (docs/TFG/preregistre-marges-2060.md) from its folder.

    python scripts/offload-2060/resum_marges.py validation/marges-2060-<date>

Jaull writes `-ngl -1` for a plan with every layer on the GPU, and llama.cpp b11889 reads -1 as
"fit it yourself", keeping 1 GiB free. Those plans are scored with an explicit `-ngl 29` run
(all 28 blocks and the output layer) when the folder has one; otherwise the -1 run is shown
and marked as llama.cpp's own choice.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

ALL_LAYERS = "29"


def run(folder: Path, case: str, ngl: str) -> dict | None:
    path = folder / "mediciones" / f"{case}-ngl{ngl}-fill" / "summary.json"
    if not path.exists():
        return None
    s = json.loads(path.read_text(encoding="utf-8"))
    projected = None
    for line in s.get("memory_lines", []):
        m = re.search(r"projected to use (\d+) MiB of device memory vs\. (\d+) MiB of free", line)
        if m:
            projected = (int(m[1]), int(m[2]))
    bench = None
    for f in (folder / "mediciones" / f"{case}-ngl{ngl}-bench").glob("*.json"):
        data = json.loads(f.read_text(encoding="utf-8"))
        if isinstance(data, list):
            bench = next((round(e["avg_ts"], 1) for e in data if e.get("n_gen", 0) > 0), bench)
    spill = projected is not None and projected[0] > projected[1]
    works = bool(s.get("healthy") and s.get("request_ok") and s.get("tokens_predicted") == 512
                 and not s.get("stopped_for_ram") and projected is not None and not spill)
    return {
        "works": works, "spill": spill, "offloaded": s.get("offloaded"),
        "free_after_load": s.get("free_vram_after_load_mib"),
        "tg_full": round((s.get("timings") or {}).get("predicted_per_second", 0), 1),
        "tg128": bench,
    }


def main() -> None:
    folder = Path(sys.argv[1])
    table = folder / "predicciones" / "predicciones-marges.csv"
    rows = list(csv.DictReader(table.read_text(encoding="utf-8").splitlines()))
    print("| Cas | Context | Reserva (MiB) | -ngl de Jaull | Mesurat amb | Capes a la GPU "
          "| Lliure després de carregar (MiB) | Veredicte | tok/s context ple | tg128 |")
    print("|---|---:|---:|---:|---|---|---:|---|---:|---:|")
    by_reserve: dict[str, list[bool]] = {}
    for r in rows:
        ngl = r["ngl"]
        measured, note = ngl, ""
        if ngl == "-1":
            if run(folder, r["id"], ALL_LAYERS):
                measured, note = ALL_LAYERS, " (tot a la GPU)"
            else:
                note = " (ajust de llama.cpp)"
        result = run(folder, r["id"], measured)
        if result is None:
            print(f"| {r['id']} | {r['ctx']} | {r['reserve_mib']} | {ngl} | sense mesura "
                  "| | | | | |")
            continue
        verdict = "funciona" if result["works"] else ("desborda" if result["spill"] else "falla")
        scored = result["works"] and not note.endswith("llama.cpp)")
        by_reserve.setdefault(r["reserve_mib"], []).append(scored)
        print(f"| {r['id']} | {r['ctx']} | {r['reserve_mib']} | {ngl} | -ngl {measured}{note} | "
              f"{result['offloaded']} | {result['free_after_load']} | {verdict} | "
              f"{result['tg_full']} | {result['tg128']} |")
    print("\n| Reserva (MiB) | Casos que funcionen |\n|---:|---|")
    for reserve, oks in by_reserve.items():
        print(f"| {reserve} | {sum(oks)} de {len(oks)} |")


if __name__ == "__main__":
    main()
