"""Write candidats.csv with Jaull's top 3 for N1 and N2, placed as Jaull's own plan says.

The rows of llmfit, canirun.ai, R1 and R2 are added later by hand, as on machine C; the
measurement script skips whatever is already measured.

    python scripts/tfg/candidats_jaull.py <machine folder>
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

from huggingface_hub import list_repo_files

COLUMNS = ["necessitat", "origen", "posicio", "model_recomanat", "quantitzacio", "repo_gguf",
           "fitxer", "ngl", "nota"]
SPLIT = re.compile(r"-\d{5}-of-\d{5}\.gguf$")


def gguf_file(repo: str, quant: str) -> tuple[str, str]:
    """The repository's GGUF for `quant`, or "" and the reason it could not be chosen."""
    pattern = re.compile(rf"(?<![A-Za-z0-9]){re.escape(quant)}(?![A-Za-z0-9_])", re.IGNORECASE)
    files = [f for f in list_repo_files(repo) if f.lower().endswith(".gguf")
             and "mmproj" not in f.lower() and pattern.search(Path(f).name)]
    if not quant.upper().startswith("UD-"):
        files = [f for f in files if "UD-" not in Path(f).name.upper()] or files
    if not files:
        return "", f"cap fitxer {quant} al repositori"
    whole = [f for f in files if not SPLIT.search(f)]
    if whole:
        return min(whole, key=len), ""
    # A split file is named by its first part: llama.cpp opens the rest from it.
    first = sorted(f for f in files if "-00001-of-" in f)
    return (first[0], "") if first else ("", f"cap primera part {quant} al repositori")


def main() -> None:
    folder = Path(sys.argv[1])
    rows = []
    for need in ("N1", "N2"):
        lines = (folder / f"jaull-{need}.jsonl").read_text(encoding="utf-8-sig").splitlines()
        report = json.loads(lines[-1])["report"]
        for rec in report["recommendations"][:3]:
            quant = rec["artifact"]["quantization"]
            preview = rec["memory"]["runtime_recommendation"]["command_preview"]
            ngl = re.search(r"--n-gpu-layers (-?\d+)", preview)
            file, note = gguf_file(rec["repo_id"], quant)
            rows.append({"necessitat": need, "origen": "Jaull", "posicio": rec["rank"],
                         "model_recomanat": rec["repo_id"], "quantitzacio": quant,
                         "repo_gguf": rec["repo_id"] if file else "", "fitxer": file,
                         "ngl": ngl[1] if ngl else "", "nota": note or preview})
    with (folder / "candidats.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['necessitat']} {row['posicio']} {row['fitxer'] or row['nota']} "
              f"-ngl {row['ngl']}")


if __name__ == "__main__":
    main()
