"""Score one machine of docs/TFG/preregistre-recomanacions.md (sections 5 and 6).

Reads candidats.csv, temps.txt, the llmfit JSON and mesures/<file stem>/resultat.json (written by
mesura_recomanacions.py, with lm-evaluation-harness results under quality-N1 and quality-N2), and
prints the measures M1 to M7 for each tool and need, the best observed candidate and H1 to H4.

    uv run python scripts/tfg/puntua_recomanacions.py <machine folder> > <folder>/resultats.md
"""

from __future__ import annotations

import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

TOOLS = ("Jaull", "llmfit", "canirun.ai", "R1", "R2")


@dataclass(frozen=True)
class Outcome:
    file: str
    works: bool
    reason: str
    tg128: float | None
    hits: int | None
    total: int | None
    params: int | None

    @property
    def scored(self) -> bool:
        return self.works and self.hits is not None


def wilson(hits: int, total: int, z: float = 1.96) -> tuple[float, float]:
    p = hits / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z / (1 + z * z / total) * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return centre - half, centre + half


def lm_eval_score(folder: Path) -> float | None:
    """The main metric of the lm-evaluation-harness results file in ``folder``."""
    for path in sorted(folder.glob("**/results_*.json")):
        for task in json.loads(path.read_text(encoding="utf-8"))["results"].values():
            for key, value in task.items():
                if key.startswith(("prompt_level_strict_acc,", "pass@1,")):
                    return float(value)
    return None


def outcome(folder: Path, row: dict[str, str], need: str) -> Outcome:
    if not row["repo_gguf"]:
        return Outcome("", False, "sense GGUF", None, None, None, None)
    ngl = (row.get("ngl") or "").strip()
    out = folder / "mesures" / (Path(row["fitxer"]).stem + (f"-ngl{ngl}" if ngl else ""))
    path = out / "resultat.json"
    if not path.exists():
        return Outcome(row["fitxer"], False, "sense mesurar", None, None, None, None)
    result = json.loads(path.read_text(encoding="utf-8"))
    test = result.get("quality", {}).get(need, {})
    score = lm_eval_score(out / f"quality-{need}") if test.get("within_limit") else None
    total = test.get("limit")
    hits = round(score * total) if score is not None and total else None
    works_test = result["works_test"]
    # Without llama.cpp's projection (only logged with -lv 4), the measured minimum free VRAM.
    margin = (works_test.get("projected") or {}).get("margin_mib",
                                                     works_test.get("min_vram_free_mib"))
    reason = ("funciona" if result["works"] else
              "aturat per RAM" if works_test["stopped_for_ram"] else
              "no carrega" if not works_test["loaded"] else
              "sense marge de VRAM" if margin is not None and margin < 1024 else "sense marge")
    works = result["works"]
    if works and test.get("ram", {}).get("stopped_for_ram"):
        # Preregistration, 4.3: below 1 GiB of free RAM the run stops and counts as not working.
        works, reason, hits = False, "aturat per RAM a la prova de qualitat", None
    elif works and not test.get("within_limit"):
        reason = ("no acaba la prova en 30 min" if test.get("timed_out")
                  else f"la prova falla als {test['seconds'] / 60:.0f} min")
    return Outcome(row["fitxer"], works, reason, result.get("speed", {}).get("tg128"),
                   hits, total, result.get("n_params"))


def concreteness(folder: Path, tool: str, row: dict[str, str], need: str) -> str:
    if tool in ("Jaull", "R1", "R2"):
        return "fitxer"
    if tool == "llmfit":
        models = json.loads((folder / f"llmfit-{need}.json").read_text(encoding="utf-8-sig"))
        model = next((m for m in models["models"] if m["name"] == row["model_recomanat"]), {})
        return "fitxer" if model.get("llamacpp_command") else "quantització"
    return "quantització"


def interval(o: Outcome) -> str:
    if not o.scored:
        return "—"
    low, high = wilson(o.hits or 0, o.total or 1)
    return f"{o.hits}/{o.total} ({100 * low:.0f} a {100 * high:.0f} %)"


def main() -> None:
    folder = Path(sys.argv[1])
    with (folder / "candidats.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    lines = (folder / "temps.txt").read_text(encoding="utf-8-sig").splitlines()
    times = dict(line.split(": ", 1) for line in lines if ": " in line)
    print(f"# Resultats de {folder.name}\n")
    verdicts: dict[str, dict[str, object]] = {}
    for need in ("N1", "N2"):
        need_rows = [r for r in rows if r["necessitat"] == need]
        outcomes = {r["fitxer"]: outcome(folder, r, need) for r in need_rows if r["fitxer"]}
        scored = [o for o in outcomes.values() if o.scored]
        best = max(scored, key=lambda o: (o.hits or 0, o.params or 0), default=None)
        print(f"## {need}\n")
        print(f"Millor observat: {best.file + ' · ' + interval(best) if best else 'cap'}\n")
        print("| Eina | Pos. | Fitxer | Resultat | tg128 | Qualitat (IC 95 %) |")
        print("|---|---:|---|---|---:|---|")
        for row in need_rows:
            o = outcomes.get(row["fitxer"]) or outcome(folder, row, need)
            speed = f"{o.tg128:.1f}" if o.tg128 else "—"
            print(f"| {row['origen']} | {row['posicio']} | {o.file or row['model_recomanat']} | "
                  f"{o.reason} | {speed} | {interval(o)} |")
        print("\n| Eina | M1 | M2 | M3 | M4 | M5 | M6 | M7 |")
        print("|---|---:|---|---:|---|---|---|---:|")
        for tool in TOOLS:
            tool_rows = sorted((r for r in need_rows if r["origen"] == tool),
                               key=lambda r: int(r["posicio"]))
            if not tool_rows:
                continue
            results = [outcomes.get(r["fitxer"]) or outcome(folder, r, need) for r in tool_rows]
            first = results[0]
            m5 = "no"
            if best and first.scored:
                first_low, first_high = wilson(first.hits or 0, first.total or 1)
                best_low, best_high = wilson(best.hits or 0, best.total or 1)
                overlap = first_high >= best_low and best_high >= first_low
                points = 100 * ((best.hits or 0) / (best.total or 1)
                                - (first.hits or 0) / (first.total or 1))
                m5 = "tan bo" if overlap else f"{points:.0f} punts per sota"
            seconds = times.get(f"{tool.lower()} {need}", "—")
            m1 = sum(o.works for o in results)
            verdicts.setdefault(tool, {})[need] = (m1, len(results), m5)
            print(f"| {tool} | {m1} de {len(results)} | {'sí' if first.works else 'no'} | "
                  f"{f'{first.tg128:.1f}' if first.tg128 else '—'} | {interval(first)} | {m5} | "
                  f"{concreteness(folder, tool, tool_rows[0], need)} | {seconds} |")
        print()
    print("## Hipòtesis en aquesta màquina\n")
    jaull = verdicts.get("Jaull", {})
    others = [verdicts.get(t, {}).get(n) for t in ("llmfit", "canirun.ai") for n in ("N1", "N2")]
    h1 = all(v[0] == v[1] == 3 for v in jaull.values())
    print(f"- H1 (tots els tres primers de Jaull funcionen): "
          f"{'es compleix' if h1 else 'no es compleix'}")
    print(f"- H2 (llmfit o canirun.ai en recomanen algun que no funciona): "
          f"{'es compleix' if any(v and v[0] < v[1] for v in others) else 'no es compleix'}")
    print(f"- H3 (el primer de Jaull és tan bo com el millor): "
          f"{sum(v[2] == 'tan bo' for v in jaull.values())} de {len(jaull)} necessitats; "
          "la hipòtesi en demana 4 de 6 sumant les tres màquines")
    r2 = verdicts.get("R2", {}).values()
    print(f"- H4 (R2 recomana algun model que no funciona): "
          f"{'es compleix' if any(v[0] < v[1] for v in r2) else 'no es compleix'}")


if __name__ == "__main__":
    main()
