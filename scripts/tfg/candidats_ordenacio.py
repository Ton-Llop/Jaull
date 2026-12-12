"""Write candidats.csv for docs/TFG/preregistre-ordenacio.md: the top 3 of P0, P1 and P3 per case.

Reads <folder>/jaull-<variant>-<need>-<policy>.jsonl (variants V1 and V2, needs N1 and N2,
policies P0, P1 and P3) and lists every recommended GGUF with its placement and fit target.

    python scripts/tfg/candidats_ordenacio.py <machine folder>
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

from candidats_jaull import COLUMNS, gguf_file

VARIANTS = ("V1", "V2")
NEEDS = ("N1", "N2")
POLICIES = ("P0", "P1", "P3")
FIT_TARGET = re.compile(r"--fit-target (\d+)")
NGL = re.compile(r"--n-gpu-layers (-?\d+)")


def main() -> None:
    folder = Path(sys.argv[1])
    rows = []
    files: dict[tuple[str, str], tuple[str, str]] = {}
    for variant in VARIANTS:
        for need in NEEDS:
            for policy in POLICIES:
                path = folder / f"jaull-{variant}-{need}-{policy}.jsonl"
                line = path.read_text(encoding="utf-8-sig").splitlines()[-1]
                report = json.loads(line)["report"]
                for rec in report["recommendations"][:3]:
                    repo, quant = rec["repo_id"], rec["artifact"]["quantization"]
                    if (repo, quant) not in files:
                        files[(repo, quant)] = gguf_file(repo, quant)
                    file, note = files[(repo, quant)]
                    preview = rec["memory"]["runtime_recommendation"]["command_preview"]
                    ngl, target = NGL.search(preview), FIT_TARGET.search(preview)
                    rows.append({
                        "necessitat": need, "origen": f"{variant} {policy}",
                        "posicio": rec["rank"], "model_recomanat": repo, "quantitzacio": quant,
                        "repo_gguf": repo if file else "", "fitxer": file,
                        "ngl": ngl[1] if ngl else "", "fit_target": target[1] if target else "",
                        "nota": note or preview,
                    })
    with (folder / "candidats.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*COLUMNS[:-1], "fit_target", COLUMNS[-1]],
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    unique = {(row["fitxer"], row["ngl"]) for row in rows if row["fitxer"]}
    print(f"{len(rows)} files de candidats, {len(unique)} configuracions diferents a mesurar")
    for row in rows:
        print(f"{row['origen']:6} {row['necessitat']} {row['posicio']} "
              f"{row['fitxer'] or row['nota']} -ngl {row['ngl']} fit {row['fit_target']}")


if __name__ == "__main__":
    main()
