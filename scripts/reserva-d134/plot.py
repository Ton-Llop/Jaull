"""Figure of the D134 validation on one machine (docs/TFG/resultats-reserva-d134.md).

    uv run --no-project --with matplotlib python scripts/reserva-d134/plot.py \\
        validation/reserva-d134-<date>/A rtx2060

Writes d134-<name> (English) and d134-<name>-ca, SVG and PNG, into docs/TFG/figures/: the generation
speed with the context about 90 % full, per case, for the -ngl Jaull picks with D134 and with 1 GiB.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from puntua import score

OUT = Path(__file__).resolve().parents[2] / "docs" / "TFG" / "figures"
D134, ONE_GIB, GREY = "#2171B5", "#C6DBEF", "#666666"
NAMES = {
    "Meta-Llama-3.1-8B": "Llama-3.1-8B",
    "Mistral-7B": "Mistral-7B",
    "Qwen3.5-4B": "Qwen3.5-4B",
    "Qwen3.5-9B": "Qwen3.5-9B",
}

TEXT = {
    "en": {
        "y": "Generation with the context full (tok/s)",
        "d134": "D134 reserve (512 MiB)",
        "1gib": "1 GiB reserve",
        "layers": "GPU layers",
        "all": "all",
    },
    "ca": {
        "y": "Generació amb el context ple (tok/s)",
        "d134": "Reserva D134 (512 MiB)",
        "1gib": "Reserva d'1 GiB",
        "layers": "capes a la GPU",
        "all": "totes",
    },
}


def label(row: dict, sep: str = " · ") -> str:
    model = next(short for long, short in NAMES.items() if row["file"].startswith(long))
    return f"{model}\n{row['quant']}{sep}{int(row['ctx']) // 1024}K"


def draw(ax, t: dict, rows: list[dict], sep: str = " · ", layers: bool = True) -> None:
    width = 0.38
    for i, r in enumerate(rows):
        for offset, key, color in ((-width / 2, "1gib", ONE_GIB), (width / 2, "d134", D134)):
            m = r[key]
            ax.bar(i + offset, m["tg_full"], width, color=color, label=t[key] if i == 0 else None)
            ax.text(
                i + offset,
                m["tg_full"] + 0.6,
                f"{m['tg_full']:.0f}",
                ha="center",
                fontsize=7,
                color=GREY,
            )
            count = t["all"] if m["ngl"] in ("-1", "99") else m["ngl"]
            ax.text(i + offset, -2.6, count, ha="center", fontsize=6.5, color=GREY)
    ax.set_xticks(range(len(rows)), [label(r, sep) for r in rows], fontsize=7.5)
    ax.tick_params(axis="x", pad=14)
    ax.set_ylim(bottom=0)
    ax.spines[["top", "right"]].set_visible(False)
    if layers:
        ax.text(-0.5, -2.6, t["layers"], ha="right", fontsize=6.5, color=GREY)


def save(fig, lang: str, name: str) -> None:
    suffix = "-ca" if lang == "ca" else ""
    for ext in ("svg", "png"):
        fig.savefig(OUT / f"d134-{name}{suffix}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def figure(lang: str, rows: list[dict], name: str) -> None:
    t = TEXT[lang]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    draw(ax, t, rows)
    ax.set_ylabel(t["y"])
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.1))
    save(fig, lang, name)


def pair(lang: str, machines: list[tuple[str, list[dict]]]) -> None:
    t = TEXT[lang]
    fig, axes = plt.subplots(2, 1, figsize=(9, 8.4), sharey=True,
                             gridspec_kw={"hspace": 0.55})
    for ax, (title, rows) in zip(axes, machines, strict=True):
        draw(ax, t, rows)
        ax.set_xlim(-0.6, max(len(r) for _, r in machines) - 0.4)
        ax.set_title(title, fontsize=10, color=GREY)
        ax.set_ylabel(t["y"], fontsize=9)
    axes[0].legend(frameon=False, fontsize=8, ncol=2, loc="upper center",
                   bbox_to_anchor=(0.5, 1.25))
    save(fig, lang, "rtx")


TITLES = {"rtx2060": "RTX 2060 (6 GiB)", "rtx4060": "RTX 4060 (8 GiB)"}

if __name__ == "__main__":
    args = sys.argv[1:]
    runs = [(args[i + 1], score(Path(args[i]))) for i in range(0, len(args), 2)]
    for language in TEXT:
        if len(runs) == 1:
            figure(language, runs[0][1], runs[0][0])
        else:
            pair(language, [(TITLES.get(name, name), rows) for name, rows in runs])
