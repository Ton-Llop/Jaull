"""Verdicts of the D134 validation (docs/TFG/preregistre-reserva-d134.md) for one machine.

    python scripts/reserva-d134/puntua.py validation/reserva-d134-<date>/A

A plan with every layer on the GPU (-ngl -1) is scored with its -ngl 99 run, as mesura.ps1
measures it.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

PROJECTED = re.compile(r"projected to use (\d+) MiB of device memory vs\. (\d+) MiB of free")


def run(folder: Path, case: str, ngl: str) -> dict:
    ngl = "99" if ngl == "-1" else ngl
    runs = folder / "mesures"
    s = json.loads((runs / f"{case}-ngl{ngl}-fill" / "summary.json").read_text(encoding="utf-8"))
    b = json.loads((runs / f"{case}-ngl{ngl}-bench" / "summary.json").read_text(encoding="utf-8"))
    found = [m for line in s["memory_lines"] if (m := PROJECTED.search(line))]
    projected, free = (int(found[0][1]), int(found[0][2])) if found else (None, None)
    works = bool(
        s["healthy"]
        and s["request_ok"]
        and s["tokens_predicted"] == 512
        and not s["stopped_for_ram"]
        and projected is not None
        and projected <= free
    )
    return {
        "ngl": ngl,
        "works": works,
        "projected": projected,
        "free": free,
        "min_free": s["min_vram_free_mib"],
        "fill": (s["tokens_evaluated"] + s["tokens_predicted"]) / s["ctx"],
        "tg_full": s["timings"]["predicted_per_second"],
        "tg128": next(r["avg_ts"] for r in b["results"] if r["test"].startswith("tg")),
    }


def verdict(m: dict) -> str:
    return "sí" if m["works"] else "NO"


def score(folder: Path) -> list[dict]:
    table = folder / "prediccions" / "prediccions.csv"
    rows = []
    for p in csv.DictReader(table.read_text(encoding="utf-8").splitlines()):
        d134, one_gib = run(folder, p["id"], p["d134_ngl"]), run(folder, p["id"], p["1gib_ngl"])
        gains = int(d134["ngl"]) > int(one_gib["ngl"]) and d134["tg_full"] > one_gib["tg_full"]
        rows.append({**p, "d134": d134, "1gib": one_gib, "gains": gains})
    return rows


def main(folder: Path) -> None:
    rows = score(folder)
    print(
        "| Cas | Context | -ngl D134 / 1 GiB | Previst / lliure (MiB) | Mín. lliure (MiB) | Ple |"
        " Generació (tok/s) | tg128 (tok/s) | Funciona |"
    )
    print("|---|---:|---|---|---|---:|---|---|---|")
    for r in rows:
        d, g = r["d134"], r["1gib"]
        cells = [
            r["id"],
            r["ctx"],
            f"{d['ngl']} / {g['ngl']}",
            f"{d['projected']}/{d['free']} · {g['projected']}/{g['free']}",
            f"{d['min_free']} · {g['min_free']}",
            f"{d['fill']:.0%}",
            f"{d['tg_full']:.1f} · {g['tg_full']:.1f}",
            f"{d['tg128']:.1f} · {g['tg128']:.1f}",
            f"{verdict(d)} · {verdict(g)}",
        ]
        print("| " + " | ".join(str(c) for c in cells) + " |")
    h1 = all(r["d134"]["works"] for r in rows)
    gains = sum(r["gains"] for r in rows)
    print(f"\nH1: {'es compleix' if h1 else 'NO es compleix'}")
    h2 = 2 * gains >= len(rows)
    print(f"H2: {gains} de {len(rows)} ({'es compleix' if h2 else 'NO es compleix'})")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
