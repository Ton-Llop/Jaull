"""Figure for the thesis from the reserve campaign (docs/TFG/resultats-marges-2060.md).

    uv run --no-project --with matplotlib python scripts/offload-2060/plot_marges.py

Writes 2060-7b-reserves (English) and 2060-7b-reserves-ca, SVG and PNG, into docs/TFG/figures/:
the generation speed of the Qwen2.5-7B Q4_K_M with the context about 90 % full, for each context
and the -ngl Jaull picks with each reserve. Every number comes from
validation/marges-2060-20261207, scored as resum_marges.py does.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from resum_marges import ALL_LAYERS, run

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "validation" / "marges-2060-20261207"
OUT = ROOT / "docs" / "TFG" / "figures"
RESERVES = ("0", "256", "512", "768", "1024")
SHADES = ("#C6DBEF", "#9ECAE1", "#4292C6", "#2171B5", "#08306B")
GREY = "#666666"

TEXT = {
    "en": {"x": "Context (tokens)", "y": "Generation with the context full (tok/s)",
           "reserve": "{r} MiB", "default": "{r} MiB (Jaull)",
           "spill": "hatched: llama.cpp projects more than\nthe free VRAM, Windows spills to RAM"},
    "ca": {"x": "Context (tokens)", "y": "Generació amb el context ple (tok/s)",
           "reserve": "{r} MiB", "default": "{r} MiB (Jaull)",
           "spill": ("ratllat: llama.cpp preveu més que la VRAM\n"
                     "lliure i Windows en passa a la RAM")},
}


def thousands(value: str) -> str:
    return f"{int(value):,}".replace(",", ".")


def results() -> dict[tuple[str, str], dict]:
    table = FOLDER / "predicciones" / "predicciones-marges.csv"
    found = {}
    for row in csv.DictReader(table.read_text(encoding="utf-8").splitlines()):
        ngl = ALL_LAYERS if row["ngl"] == "-1" else row["ngl"]
        measured = run(FOLDER, row["id"], ngl)
        if measured is None:
            raise SystemExit(f"{row['id']} -ngl {ngl} has no measurement")
        found[(row["ctx"], row["reserve_mib"])] = measured
    return found


def figure(lang: str, data: dict[tuple[str, str], dict]) -> None:
    t = TEXT[lang]
    contexts = sorted({ctx for ctx, _ in data}, key=int)
    width = 0.16
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for j, reserve in enumerate(RESERVES):
        label = t["default" if reserve == "1024" else "reserve"].format(r=thousands(reserve))
        for i, ctx in enumerate(contexts):
            r = data[(ctx, reserve)]
            x = i + (j - 2) * width
            edge = "#333333" if r["spill"] else "white"
            ax.bar(x, r["tg_full"], width, color=SHADES[j], edgecolor=edge,
                   hatch="//" if r["spill"] else None, label=label if i == 0 else None)
            ax.text(x, r["tg_full"] + 0.8, f"{r['tg_full']:.0f}", ha="center", fontsize=6.5,
                    color=GREY)
    ax.set_xticks(range(len(contexts)), [thousands(c) for c in contexts])
    ax.set_xlabel(t["x"])
    ax.set_ylabel(t["y"])
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    ax.text(3, 22, t["spill"], ha="center", fontsize=7.5, color=GREY)
    suffix = "-ca" if lang == "ca" else ""
    for ext in ("svg", "png"):
        fig.savefig(OUT / f"2060-7b-reserves{suffix}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    measured = results()
    for language in TEXT:
        figure(language, measured)
