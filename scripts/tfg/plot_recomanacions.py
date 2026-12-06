"""Figure for the thesis from the recommendation comparison (docs/TFG/resultats-recomanacions.md).

    uv run --no-project --with matplotlib python scripts/tfg/plot_recomanacions.py

Writes recomanacions-qualitat (English) and recomanacions-qualitat-ca, SVG and PNG, into
docs/TFG/figures/: a grid with each tool's top three for every machine and need, whether
each one works, why not, and its share of correct answers. Jaull's row on machine A is the one
after the 3-bit tie-break (D133); recomanacions-qualitat-v1 keeps the first run. Every number
comes from the machine folders, scored as puntua_recomanacions.py does.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from puntua_recomanacions import TOOLS, Outcome, outcome

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "TFG" / "figures"
MACHINES = {
    "A": ROOT / "validation" / "recomanacions-20261205" / "A",
    "B": ROOT / "validation" / "recomanacions-20261205" / "B",
    "C": ROOT / "validation" / "recomanacions-20261204" / "C",
}
# Jaull's top 3 again after the 3-bit tie-break (D133), on the only machine where it changes them.
CORRECTED = {"A": ROOT / "validation" / "recomanacions-posterior" / "A"}
NEEDS = ("N1", "N2")
CMAP = plt.get_cmap("Blues")
SLOW = "#e0e0e0"
FAIL = "#C0392B"

TEXT = {
    "en": {
        "machines": {"A": "A: RTX 2060 6 GB", "B": "B: RTX 4060 8 GB", "C": "C: laptop, CPU only"},
        "needs": {"N1": "Chat", "N2": "Coding"},
        "codes": {"sense GGUF": "GGUF", "no carrega": "load", "sense marge de VRAM": "VRAM",
                  "aturat per RAM": "RAM"},
        "slow": ">30'",
        "legend": [("score", "86 = % correct answers"),
                   ("slow", "runs, but the test takes over 30 min"),
                   ("fail", "does not work: no GGUF file, does not load, less than 1 GiB "
                            "of VRAM or RAM left"),
                   ("best", "best measured candidate")],
    },
    "ca": {
        "machines": {"A": "A: RTX 2060 6 GB", "B": "B: RTX 4060 8 GB",
                     "C": "C: portàtil, només CPU"},
        "needs": {"N1": "Xat", "N2": "Programació"},
        "codes": {"sense GGUF": "GGUF", "no carrega": "càrr.", "sense marge de VRAM": "VRAM",
                  "aturat per RAM": "RAM"},
        "slow": ">30'",
        "legend": [("score", "86 = % d'encerts"),
                   ("slow", "funciona, però la prova passa de 30 min"),
                   ("fail", "no funciona: sense fitxer GGUF, no carrega, queda menys d'1 GiB "
                            "de VRAM o de RAM"),
                   ("best", "millor candidat mesurat")],
    },
}


def case(folder: Path, need: str) -> tuple[dict[str, list[Outcome]], Outcome | None]:
    with (folder / "candidats.csv").open(encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["necessitat"] == need]
    ranked = sorted(rows, key=lambda r: int(r["posicio"]))
    picks = {tool: [outcome(folder, r, need) for r in ranked if r["origen"] == tool]
             for tool in TOOLS}
    scored = [o for o in (outcome(folder, r, need) for r in rows if r["fitxer"]) if o.scored]
    best = max(scored, key=lambda o: (o.hits or 0, o.params or 0), default=None)
    return picks, best


def cell(ax, x: float, y: float, result: Outcome, best: Outcome | None, text: dict) -> None:
    if result.scored:
        share = (result.hits or 0) / (result.total or 1)
        face = CMAP(0.15 + 0.7 * share)
        label, color, weight = f"{100 * share:.0f}", "white" if share > 0.6 else "black", "normal"
    elif result.works:
        face, label, color, weight = SLOW, text["slow"], "#444444", "normal"
    else:
        face, color, weight = "white", FAIL, "bold"
        label = "✗ " + text["codes"].get(result.reason, result.reason)
    is_best = best is not None and result.scored and result.file == best.file
    ax.add_patch(Rectangle((x + 0.04, y + 0.08), 0.92, 0.84, facecolor=face,
                           edgecolor="black" if is_best else "#bbbbbb",
                           lw=2.2 if is_best else 0.6))
    ax.text(x + 0.5, y + 0.5, label, ha="center", va="center", fontsize=6.5, color=color,
            fontweight=weight)


def figure(lang: str, corrected: bool) -> None:
    text = TEXT[lang]
    columns = [(m, n) for m in MACHINES for n in NEEDS]
    gap = 0.4
    fig, ax = plt.subplots(figsize=(10, 3.9))
    for c, (machine, need) in enumerate(columns):
        x0 = c * (3 + gap)
        picks, best = case(MACHINES[machine], need)
        if corrected and machine in CORRECTED:
            redone, again = case(CORRECTED[machine], need)
            picks["Jaull"] = redone["Jaull"]
            if again and best and (again.hits or 0) > (best.hits or 0):
                best = again
        for row, tool in enumerate(TOOLS):
            for k, result in enumerate(picks[tool]):
                cell(ax, x0 + k, row, result, best, text)
        ax.text(x0 + 1.5, -0.25, text["needs"][need], ha="center", va="bottom", fontsize=8)
        if need == "N1":
            ax.text(x0 + 3 + gap / 2, -0.85, text["machines"][machine], ha="center",
                    va="bottom", fontsize=9, fontweight="bold")
        for k in range(3):
            ax.text(x0 + k + 0.5, len(TOOLS) + 0.05, str(k + 1), ha="center", va="top",
                    fontsize=6, color="#777777")
    for row, tool in enumerate(TOOLS):
        ax.text(-0.15, row + 0.5, tool, ha="right", va="center", fontsize=9)
    width = len(columns) * (3 + gap) - gap
    ax.set_xlim(-1.6, width + 0.1)
    ax.set_ylim(len(TOOLS) + 0.4, -1.2)
    ax.axis("off")
    handles = {
        "score": Rectangle((0, 0), 1, 1, facecolor=CMAP(0.75), edgecolor="#bbbbbb"),
        "slow": Rectangle((0, 0), 1, 1, facecolor=SLOW, edgecolor="#bbbbbb"),
        "fail": plt.Line2D([], [], marker="x", ls="none", color=FAIL, mew=2),
        "best": Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="black", lw=2),
    }
    fig.legend([handles[k] for k, _ in text["legend"]], [v for _, v in text["legend"]],
               loc="lower center", ncol=2, frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    suffix = ("" if corrected else "-v1") + ("-ca" if lang == "ca" else "")
    for ext in ("svg", "png"):
        fig.savefig(OUT / f"recomanacions-qualitat{suffix}.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    for language in TEXT:
        for fixed in (True, False):
            figure(language, fixed)
