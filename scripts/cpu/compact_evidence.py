"""Compact the raw CPU campaign 3 runs into the evidence format of campaigns 1 and 2.

    uv run python scripts/cpu/compact_evidence.py [--raw C:/cpu-bench]

One .txt per system, one section per run: summary, llama.cpp memory lines, RAM samples and the
response timings without the generated text. server.log files and transcripts are left out, and
user names are replaced by <user>.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

OUT = Path("validation/cpu-v3-20261202")
SYSTEMS = {
    "windows": "native Windows, WSL shut down; free RAM is Windows AvailableMBytes",
    "wsl": "WSL2 Ubuntu 24.04 (7.6 GiB limit), fresh; free RAM is Linux MemAvailable",
}
USER = re.compile(r"(C:\\Users\\|/home/|/mnt/c/Users/)[^\\/\s]+", re.IGNORECASE)


def anonymous(text: str) -> str:
    return USER.sub(lambda match: match.group(1) + "<user>", text)


def section(run: Path) -> tuple[str, dict[str, str]]:
    summary = (run / "summary.txt").read_text(encoding="utf-8", errors="replace")
    values = dict(line.split("=", 1) for line in summary.splitlines() if "=" in line)
    parts = [f"==== {run.name} ====", "[summary.txt]", summary.strip()]
    for name in ("memlines.txt", "ram.csv"):
        if (run / name).exists():
            parts += [f"[{name}]", (run / name).read_text(errors="replace").strip()]
    response = run / "response.json"
    if response.exists() and response.stat().st_size:
        data = json.loads(response.read_text(encoding="utf-8"))
        kept = {key: data[key] for key in ("tokens_predicted", "tokens_evaluated", "truncated",
                                           "stop_type", "timings") if key in data}
        parts += ["[response timings]", json.dumps(kept)]
    return anonymous("\n".join(parts)), values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="C:/cpu-bench")
    raw = Path(parser.parse_args().raw)
    index = []
    for system, description in SYSTEMS.items():
        runs = sorted((raw / f"resultats-v3-{system}").glob("M*-nommap-*"))
        sections = [f"# CPU campaign 3, {description}. {len(runs)} runs, -lm none.",
                    "# One section per run: summary, llama.cpp memory lines, RAM samples and the "
                    "response timings", "# (the generated text is not kept). User names replaced "
                    "by <user>. server.log files and transcripts are not included.", ""]
        for run in runs:
            text, values = section(run)
            sections += [text, ""]
            index.append((system, values))
        (OUT / f"resultats-{system}.txt").write_text("\n".join(sections), encoding="utf-8",
                                                      newline="\n")
    machine = [anonymous((raw / "estat-maquina.txt").read_text(errors="replace")).strip(),
               "--- WSL", anonymous((raw / "resultats-v3-wsl" / "estat-maquina.txt").read_text(
                   errors="replace")).strip()]
    (OUT / "estat-maquina.txt").write_text("\n".join(machine) + "\n", encoding="utf-8",
                                           newline="\n")
    rows = ["| Run | Free before | Min free | Loaded | Generated | tok/s | Buffers | Stopped |",
            "|---|---:|---:|:-:|:-:|---:|---:|---|"]
    for system, values in index:
        rows.append(f"| {system}: {values['id']} (ctx {values['ctx']}) | "
                    f"{values['disponible_abans_mib']} | {values['disponible_min_mib']} | "
                    f"{values['carregat']} | {values['generat']} | {values['tok_s_generacio']} | "
                    f"{values['buffer_total_mib']} | {values['aturat']} |")
    readme = f"""# CPU validation evidence (cpu-v3-20261202)

Raw measurements behind [`resultados-cpu-3.md`](../../docs/TFG/resultados-cpu-3.md),
preregistered in [`preregistre-cpu-3.md`](../../docs/TFG/preregistre-cpu-3.md).
Each `resultats-*.txt` holds one section per run, headed `==== <case>-<mode>-<date>-<time> ====`.
Hardware: Ryzen 5 5500U, 15.7 GiB RAM, llama.cpp b11889 CPU only, `-lm none`.
The predictions (Jaull and llmfit, committed before measuring) are in
[`predicciones/`](predicciones/), the machine state and model SHA-256 values in
[`estat-maquina.txt`](estat-maquina.txt). Score with `uv run python scripts/cpu/score_v3.py`.

## Files

| File | Contents |
|---|---|
| `resultats-windows.txt` | {SYSTEMS['windows']} (13 runs) |
| `resultats-wsl.txt` | {SYSTEMS['wsl']} (13 runs); `pagefile` columns hold the swap |

## Index

All values in MiB except tok/s. **Stopped** means the script stopped the server at its own
safety limit (free RAM below 400 MiB), which the authors set; it does not prove the model could
not run.

{chr(10).join(rows)}
"""
    (OUT / "README.md").write_text(readme, encoding="utf-8", newline="\n")
    print(f"{len(index)} runs written to {OUT}")


if __name__ == "__main__":
    main()
