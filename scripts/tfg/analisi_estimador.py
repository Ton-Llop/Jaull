"""Estimator analysis for the thesis from the data already in validation/: no new measurements.

For every preregistered memory campaign (CPU 1, 2 and 3, the B60 context limits) it scores
several fit rules against what happened, so each part of Jaull's estimate can be judged on its
own (an ablation), and it reports the memory error, Wilson intervals and how many cases Jaull
could not estimate. The RTX 2060 offload campaign is classified by viability level.

    uv run python scripts/tfg/analisi_estimador.py > docs/TFG/analisi-estimador.md

The B60 rows call `jaull estimate` (cached Hugging Face metadata); the CPU rows only read files.
"""

from __future__ import annotations

import csv
import math
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import llmfit_vs_measured as lvm

MIB = 2**20
MARGIN_MIB = 1024  # every campaign's verdict: at least 1 GiB free after loading
SWAP_GROWTH_MIB = 512
HYBRID_FULL_TO_ATTENTION = 4  # Qwen3.6 and Qwen3.8 keep a KV cache in one layer of four


@dataclass(frozen=True)
class Case:
    campaign: str
    case: str
    weights: float  # MiB, the GGUF file
    kv: float | None  # MiB as Jaull estimates it today; None when Jaull cannot estimate
    available: float  # MiB free before loading
    works: bool  # the campaign's verdict on what happened
    measured: float | None  # MiB llama.cpp reserved, when its buffers were complete
    naive_kv: float | None = None  # KV counted in every layer (Jaull before D125), hybrids only
    loaded: bool | None = None
    generated: bool | None = None


def old_overhead(weights: float) -> float:
    """Jaull's overhead before D120/D123 (GPU) and D131 (CPU)."""
    return max(256.0, 512.0 + 0.10 * weights)


# Each rule says whether a configuration fits; None means it cannot judge the case.
RULES: dict[str, Callable[[Case], bool | None]] = {
    "Jaull amb 1 GiB (fins a D134)": lambda c: None if c.kv is None
    else c.weights + c.kv + 256 + 1024 <= c.available,
    "Jaull sense reserva": lambda c: None if c.kv is None
    else c.weights + c.kv + 256 <= c.available,
    "Overhead i reserva antics": lambda c: None if c.kv is None
    else c.weights + c.kv + old_overhead(c.weights) + 512 <= c.available,
    "KV a totes les capes (abans de D125)": lambda c: None if c.kv is None
    else c.weights + (c.naive_kv if c.naive_kv is not None else c.kv) + 256 + 1024 <= c.available,
    "Fitxer per 1,2": lambda c: c.weights * 1.2 <= c.available,
    "Només el fitxer": lambda c: c.weights <= c.available,
}


def number(text: str | None) -> float | None:
    text = (text or "").replace(",", "")
    return float(text) if text else None


def summaries(evidence: Path, mode: str = "nommap") -> dict[str, dict[str, str]]:
    found = {}
    for run in evidence.read_text(encoding="utf-8").split("==== ")[1:]:
        block = run.split("[summary.txt]\n", 1)[1].split("\n[", 1)[0]
        values = dict(line.split("=", 1) for line in block.splitlines() if "=" in line)
        if values.get("mode", mode) == mode:
            found[values["id"]] = values
    return found


def read_csv(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        return {row["id"]: row for row in csv.DictReader(handle)}


def cpu_cases(campaign: str, predictions: Path, evidence: Path) -> list[Case]:
    rows = read_csv(predictions)
    cases = []
    for case_id, s in summaries(evidence).items():
        row = rows[case_id]
        minimum = number(s["disponible_min_mib"]) or 0
        grow = (number(s.get("pagefile_max_mib") or s.get("swap_max_mib")) or 0) - (
            number(s.get("pagefile_abans_mib") or s.get("swap_abans_mib")) or 0)
        generated = s.get("generat") == "1"
        compute = number(s.get("buffer_compute_mib"))
        cases.append(Case(
            campaign, case_id,
            weights=float(row["weights_mib"]),
            kv=float(row["kv_mib"]) if row["physical_mib"] else None,
            available=number(s["disponible_abans_mib"]) or 0,
            works=generated and minimum >= MARGIN_MIB and grow <= SWAP_GROWTH_MIB,
            measured=number(s["buffer_total_mib"]) if compute else None,
            loaded=s.get("carregat") == "1", generated=generated,
        ))
    return cases


def b60_cases() -> list[Case]:
    cases = []
    for case_id, _label, (_model, repo), quant, context, measured, fits in lvm.GPU_CASES:
        if repo is None:  # Qwen3.8 27B, by hand as in llmfit_vs_measured.py
            weights, attention = 15702.0, 0.0625 * context
            kv, naive = attention + 153.0, HYBRID_FULL_TO_ATTENTION * attention
        else:
            memory = lvm.jaull_estimate(repo, quant, context)["memory"]
            weights, kv = memory["weights_bytes"] / MIB, memory["kv_cache_bytes"] / MIB
            naive = None
            if repo == lvm.BIOSFER[1]:
                double = lvm.jaull_estimate(repo, quant, 2 * context)["memory"]
                attention = double["kv_cache_bytes"] / MIB - kv  # KV per extra context
                naive = HYBRID_FULL_TO_ATTENTION * attention
        cases.append(Case("B60", case_id, weights, kv, lvm.B60_FREE_MIB, fits, measured, naive))
    return cases


def wilson(hits: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return math.nan, math.nan
    p = hits / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z / (1 + z * z / total) * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return centre - half, centre + half


def pct(value: float) -> str:
    return f"{100 * value:.1f}".replace(".", ",") + " %"


def mib(value: float) -> str:
    return f"{value:,.0f}".replace(",", ".")


def confusion_table(campaigns: dict[str, list[Case]]) -> None:
    print("| Campanya | Regla | Encerts | FP | FN | No jutja | Encert (IC 95 % de Wilson) |")
    print("|---|---|---:|---:|---:|---:|---|")
    for name, cases in campaigns.items():
        for rule, says_fn in RULES.items():
            tally = {"ok": 0, "FP": 0, "FN": 0, "none": 0}
            for case in cases:
                says = says_fn(case)
                key = "none" if says is None else "ok" if says == case.works else (
                    "FP" if says else "FN")
                tally[key] += 1
            judged = tally["ok"] + tally["FP"] + tally["FN"]
            low, high = wilson(tally["ok"], judged)
            print(f"| {name} | {rule} | {tally['ok']} de {judged} | {tally['FP']} | "
                  f"{tally['FN']} | {tally['none']} | {pct(tally['ok'] / judged)} "
                  f"({pct(low)} a {pct(high)}) |")


def error_table(campaigns: dict[str, list[Case]]) -> None:
    print("| Campanya | Casos | Error mitjà (biaix) | MAE | Error màxim | Error relatiu mitjà |")
    print("|---|---:|---:|---:|---:|---:|")
    for name, cases in campaigns.items():
        errors = [(c.weights + c.kv + 256 - c.measured, c.measured) for c in cases
                  if c.kv is not None and c.measured]
        if not errors:
            continue
        signed = [e for e, _ in errors]
        relative = [e / m for e, m in errors]
        worst = max(signed, key=abs)
        print(f"| {name} | {len(errors)} | {'+' if sum(signed) >= 0 else ''}"
              f"{mib(sum(signed) / len(signed))} | {mib(sum(abs(e) for e in signed) / len(signed))}"
              f" | {'+' if worst >= 0 else ''}{mib(worst)} | "
              f"{pct(sum(relative) / len(relative))} |")


def viability_table(campaigns: dict[str, list[Case]]) -> None:
    print("| Campanya | Aprovats per Jaull | Carreguen | Generen | Amb 1 GiB lliure | Execucions |")
    print("|---|---:|---:|---:|---:|---:|")
    for name, cases in campaigns.items():
        approved = [c for c in cases if RULES["Jaull amb 1 GiB (fins a D134)"](c)]
        loaded = sum(1 for c in approved if c.loaded)
        generated = sum(1 for c in approved if c.generated)
        safe = sum(1 for c in approved if c.works)
        print(f"| {name} | {len(approved)} | {loaded} | {generated} | {safe} | {len(cases)} |")


def main() -> None:
    root = Path("validation")
    cpu3 = root / "cpu-v3-20261202"
    cpu = {
        "CPU 1": cpu_cases("CPU 1", root / "cpu-20261125/predicciones/predicciones.csv",
                           root / "cpu-20261125/pasada-A.txt")
        + cpu_cases("CPU 1", root / "cpu-20261125/predicciones/predicciones.csv",
                    root / "cpu-20261125/pasada-B.txt"),
        "CPU 2": cpu_cases("CPU 2", root / "cpu-v2-20261125/predicciones/predicciones.csv",
                           root / "cpu-v2-20261125/resultats.txt"),
        "CPU 3 (Windows)": cpu_cases("CPU 3", cpu3 / "predicciones/predicciones.csv",
                                     cpu3 / "resultats-windows.txt"),
        "CPU 3 (WSL2)": cpu_cases("CPU 3", cpu3 / "predicciones/predicciones.csv",
                                  cpu3 / "resultats-wsl.txt"),
    }
    campaigns = {**cpu, "B60": b60_cases()}
    print("# Anàlisi de l'estimador amb les dades existents\n")
    print("Generat per `scripts/tfg/analisi_estimador.py` a partir de `validation/`. Cap mesura "
          "nova. Criteri de totes les campanyes: funciona si genera i queda almenys 1 GiB "
          "lliure (a CPU, a més, sense que la paginació creixi més de 512 MiB).\n")
    print("## 1. Ablació: cada regla contra el que va passar\n")
    print("«Jaull amb 1 GiB (fins a D134)» és la regla vigent a totes les campanyes (també a "
          "CPU 1 i 2, que es van predir amb la regla anterior): pesos + KV + 256 MiB + 1 GiB. "
          "Les altres en treuen o en canvien una part. La reserva que depèn de la targeta (D134) "
          "es va validar després, amb el seu propi criteri (resultats-reserva-d134.md). FP: "
          "aprova una configuració que no funciona. FN: en rebutja una que funciona. «No jutja»: "
          "Jaull no en pot estimar el KV (el Phi-3.5, `auto_map`).\n")
    confusion_table(campaigns)
    print("\nLes execucions d'una campanya comparteixen màquina i models: els intervals descriuen "
          "aquestes mostres, no la població de màquines.\n")
    print("## 2. Error de memòria (regla amb 1 GiB, predit menys reservat per llama.cpp)\n")
    error_table(campaigns)
    print("\n## 3. Nivells de viabilitat dels casos que Jaull aprova\n")
    viability_table(cpu)
    print("\nA la B60 el veredicte surt de la línia `projected` de llama.cpp, no d'una execució "
          "completa de cada cas. L'offload a la RTX 2060 (`resultados-offload-2060.md`): 6 casos "
          "aprovats; 6 carreguen; 5 generen i queden amb més d'1 GiB de VRAM lliure; el 14B es "
          "va aturar per la RAM (mmap) abans de generar, de manera que és un fals positiu de "
          "viabilitat operativa encara que la VRAM prevista fos correcta.")


if __name__ == "__main__":
    main()
