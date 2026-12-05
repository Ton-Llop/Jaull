"""Find the R1 and R2 candidates of docs/TFG/preregistre-recomanacions.md (section 4.2).

R1: among the plans Jaull's report places without offload, the one with most parameters.
R2: among all plans in the report, the one with most parameters whose file, times 1.2, fits in
the free VRAM Jaull read (or the free RAM on a machine without a GPU). Ties go to the bigger
file. Prints every plan with its file size, so the choice can be checked by hand.

    python scripts/tfg/candidats_regles.py <machine folder>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from candidats_jaull import gguf_file
from huggingface_hub import HfApi

FITS = {"comfortable", "compatible", "tight"}


def file_size(api: HfApi, repo: str, file: str) -> int | None:
    info = api.model_info(repo, files_metadata=True)
    return next((s.size for s in info.siblings if s.rfilename == file), None)


def main() -> None:
    folder = Path(sys.argv[1])
    api = HfApi()
    for need in ("N1", "N2"):
        lines = (folder / f"jaull-{need}.jsonl").read_text(encoding="utf-8-sig").splitlines()
        report = json.loads(lines[-1])["report"]
        hardware = report["hardware"]
        gpus = hardware.get("gpus") or []
        free = gpus[0]["vram_available_bytes"] if gpus else hardware["ram_available_bytes"]
        plans, seen = [], set()
        for cand in report["recommendations"] + report["evaluated_candidates"]:
            quant = (cand.get("artifact") or {}).get("quantization")
            params = (cand.get("parameter_count") or {}).get("count")
            gguf = (cand.get("repository_type") == "gguf"
                    or (cand.get("artifact") or {}).get("format") == "gguf")
            if not gguf or not quant or not params or (cand["repo_id"], quant) in seen:
                continue
            seen.add((cand["repo_id"], quant))
            file, note = gguf_file(cand["repo_id"], quant)
            size = file_size(api, cand["repo_id"], file) if file else None
            plans.append((params, size or 0, cand["repo_id"], quant, file or note,
                          cand.get("compatibility")))
        plans.sort(reverse=True)
        print(f"== {need}: free {free / 2**30:.2f} GiB")
        for params, size, repo, quant, file, compat in plans:
            print(f"  {params / 1e9:5.1f}B  {size / 2**30:6.2f} GiB  x1.2={1.2 * size / 2**30:6.2f}"
                  f"  {compat:22} {repo} {quant} {file}")
        r1 = next((p for p in plans if p[5] in FITS and p[1]), None)
        r2 = next((p for p in plans if p[1] and 1.2 * p[1] <= free), None)
        print(f"  R1: {r1[2:5] if r1 else None}\n  R2: {r2[2:5] if r2 else None}")


if __name__ == "__main__":
    main()
