"""Score campaign CPU 3 against docs/TFG/preregistre-cpu-3.md.

    uv run python scripts/cpu/score_v3.py

Reads the summary of each run from resultats-*.txt (the Windows resum.csv has thousands
separators inside numbers).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

PREDICTIONS = Path("validation/cpu-v3-20261202/predicciones")
MARGIN_MIB = 1024
SWAP_GROWTH_MIB = 512
FILE_BYTES = {
    "Llama-3.2-1B-Instruct-Q4_K_M.gguf": 807694464,
    "gemma-2-2b-it-Q4_K_M.gguf": 1708582752,
    "Llama-3.2-3B-Instruct-Q4_K_M.gguf": 2019377696,
    "Phi-3.5-mini-instruct-Q4_K_M.gguf": 2393232672,
    "Mistral-7B-Instruct-v0.3-Q4_K_M.gguf": 4372812000,
    "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf": 4920739232,
    "Qwen2.5-14B-Instruct-Q3_K_M.gguf": 7339204736,
}


def number(text: str) -> float | None:
    text = text.replace(",", "")
    return float(text) if text else None


def says_text(says: bool | None) -> str:
    return "" if says is None else "fits" if says else "no"


def summaries(evidence: Path) -> dict[str, dict[str, str]]:
    found = {}
    for run in evidence.read_text(encoding="utf-8").split("==== ")[1:]:
        block = run.split("[summary.txt]\n", 1)[1].split("\n[", 1)[0]
        values = dict(line.split("=", 1) for line in block.splitlines() if "=" in line)
        found[values["id"]] = values
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="validation/cpu-v3-20261202")
    root = Path(parser.parse_args().results)
    with (PREDICTIONS / "predicciones.csv").open(encoding="utf-8") as handle:
        jaull = {row["id"]: row for row in csv.DictReader(handle)}
    with (PREDICTIONS / "llmfit.csv").open(encoding="utf-8") as handle:
        llmfit = {row["id"]: row for row in csv.DictReader(handle)}
    with Path("scripts/cpu/cases-v3.csv").open(encoding="utf-8") as handle:
        files = {row["id"]: row["file"] for row in csv.DictReader(handle)}
    sizes = {name: size / 2**20 for name, size in FILE_BYTES.items()}

    for system in ("windows", "wsl"):
        cases = summaries(root / f"resultats-{system}.txt")
        print(f"\n== {system}")
        print("| case | free | min free | works | Jaull total | Jaull says | Jaull | GGUF x1.2 | "
              "buffers | compute | Jaull error | llmfit error |")
        print("|" + "---|" * 12)
        tally = {"Jaull": {}, "GGUF x1.2": {}}
        for case_id, s in cases.items():
            free = number(s["disponible_abans_mib"])
            minimum = number(s["disponible_min_mib"])
            grow = (number(s.get("pagefile_max_mib") or s.get("swap_max_mib") or "0") or 0) - (
                number(s.get("pagefile_abans_mib") or s.get("swap_abans_mib") or "0") or 0)
            works = s["generat"] == "1" and minimum >= MARGIN_MIB and grow <= SWAP_GROWTH_MIB
            row = jaull[case_id]
            total = number(row["total_mib"]) if row["physical_mib"] else None
            gguf = sizes.get(files[case_id])
            verdicts = {"Jaull": None if total is None else total <= free,
                        "GGUF x1.2": None if gguf is None else gguf * 1.2 <= free}
            labels = {}
            for name, says in verdicts.items():
                if says is None:
                    labels[name] = "no prediu"
                    continue
                label = ("ok" if says == works else "FP" if says else "FN")
                tally[name][label] = tally[name].get(label, 0) + 1
                labels[name] = label
            buffers = number(s["buffer_total_mib"])
            compute = number(s["buffer_compute_mib"])
            complete = compute is not None and compute > 0
            physical = number(row["physical_mib"]) if row["physical_mib"] else None
            j_err = physical - buffers if complete and physical is not None else None
            l_err = (number(llmfit[case_id]["ram_mib"]) - buffers) if complete else None
            print(f"| {case_id} | {free:.0f} | {minimum:.0f} | {'yes' if works else 'no'} | "
                  f"{'' if total is None else f'{total:.0f}'} | "
                  f"{says_text(verdicts['Jaull'])} | "
                  f"{labels['Jaull']} | {labels['GGUF x1.2']} | {buffers:.1f} | {compute:.0f} | "
                  f"{'' if j_err is None else f'{j_err:+.0f}'} | "
                  f"{'' if l_err is None else f'{l_err:+.0f}'} |")
        print(f"tally: {tally}")


if __name__ == "__main__":
    main()
