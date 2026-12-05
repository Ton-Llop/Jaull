"""Two 16:9 charts for social posts about the Arc Pro B60 (English, large type).

Data: docs/b60-taula-comparativa.md (speed) and docs/TFG/validacio-recomanador.md 4.5 (context).

Run: uv run --with matplotlib python scripts/social_charts.py [--out docs/TFG/figures]
"""

import argparse
from pathlib import Path

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e8e7e3"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
SOURCE = "github.com/Ton-Llop/Jaull"

# model, native Windows tok/s, WSL2 tok/s (None: crashes)
SPEED = [
    ("Qwen3-Coder 30B-A3B Q4_K_M", 99.2, 5.6),
    ("Ornith 1.5 9B Q8_0", 36.2, 4.1),
    ("Qwen2.5 32B Q4_K_M", 18.1, 3.9),
    ("Qwen3.8 27B Q4_K_M", 15.6, None),
]
# Largest context in thousands of tokens: model, actually fits, Jaull, llmfit 1.1.10 (None: rejects)
CONTEXT = [
    ("Qwen3-Coder 30B-A3B Q4_K_M", 52.6, 49.44, 52.95),
    ("Qwen2.5 32B Q4_K_M", 15.45, 13.54, 14.56),
    ("Qwen3.8 27B Q4_K_M  (hybrid)", 120.0, 103.6, 26.38),
    ("Qwen3.6 35B-A3B IQ4_XS  (hybrid)", 262.1, 262.1, None),
]
INK = "#1a202c"


def setup(plt, title: str, subtitle: str):
    plt.rcParams.update({"font.size": 15, "axes.edgecolor": GRID, "text.color": TEXT,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": TEXT})
    fig, ax = plt.subplots(figsize=(12, 6.75), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    fig.text(0.02, 0.95, title, fontsize=22, fontweight="bold", va="top")
    fig.text(0.02, 0.885, subtitle, fontsize=14, color=MUTED, va="top")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=15)
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    return fig, ax


def grouped(ax, rows, first_name: str, second_name: str, missing: str, fmt,
            marks: list[float] | None = None) -> None:
    height = 0.36
    ys = list(range(len(rows) - 1, -1, -1))
    marks = marks or [0.0] * len(rows)
    for y, (_label, first, second), mark in zip(ys, rows, marks, strict=True):
        ax.barh(y + height / 2 + 0.01, first, height, color=BLUE, label=first_name if y == ys[0]
                else None)
        ax.text(max(first, mark), y + height / 2, f"  {fmt(first)}", va="center", fontsize=14,
                fontweight="bold", color=TEXT)
        if second is None:
            ax.text(0, y - height / 2, f"  {missing}", va="center", fontsize=14, color=ORANGE,
                    fontweight="bold")
        else:
            ax.barh(y - height / 2 - 0.01, second, height, color=ORANGE,
                    label=second_name if y == ys[0] else None)
            ax.text(max(second, mark), y - height / 2, f"  {fmt(second)}", va="center",
                    fontsize=14, color=MUTED)
    ax.set_yticks(ys, [row[0] for row in rows])
    handles, names = ax.get_legend_handles_labels()
    ax.figure.legend(handles, names, loc="upper left", bbox_to_anchor=(0.015, 0.845), ncol=2,
                     frameon=False, fontsize=14, handlelength=1.2)
    ax.set_ylim(-0.65, len(rows) - 0.4)


def speed_chart(plt, out: Path) -> None:
    fig, ax = setup(plt, "Same Arc Pro B60, same llama.cpp: native Windows vs WSL2",
                    "Generation speed in tokens/s, higher is better (llama.cpp b11889, Vulkan)")
    grouped(ax, SPEED, "Native Windows (Vulkan)", "WSL2 (Vulkan via Mesa Dozen)", "crashes in WSL2",
            lambda value: f"{value:g}")
    ax.set_xlim(0, 115)
    fig.text(0.02, 0.03, f"One run per case; WSL2 numbers from a slightly different benchmark "
             f"setup.   {SOURCE}", fontsize=11, color=MUTED)
    fig.subplots_adjust(left=0.3, right=0.95, top=0.76, bottom=0.12)
    fig.savefig(out / "social-b60-windows-vs-wsl2.png", facecolor=SURFACE)
    plt.close(fig)


def context_chart(plt, out: Path) -> None:
    fig, ax = setup(plt, "How much context fits in a 24 GB Arc Pro B60",
                    "Largest context in thousands of tokens; the closer to the black line, "
                    "the better")
    from matplotlib.lines import Line2D

    rows = [(label, jaull, llmfit) for label, _real, jaull, llmfit in CONTEXT]
    grouped(ax, rows, "Jaull", "llmfit", "llmfit: IQ4_XS not supported",
            lambda value: f"{value:.0f}K", marks=[real + 2 for _l, real, _j, _f in CONTEXT])
    ys = list(range(len(CONTEXT) - 1, -1, -1))
    for y, (_label, real, _jaull, _llmfit) in zip(ys, CONTEXT, strict=True):
        ax.plot([real, real], [y - 0.42, y + 0.42], color=INK, linewidth=3.5, zorder=4,
                solid_capstyle="round")
    handles, names = ax.get_legend_handles_labels()
    handles.append(Line2D([0], [0], color=INK, linewidth=3.5))
    names.append("Actually fits (llama.cpp, measured)")
    for legend in fig.legends:
        legend.remove()
    fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.015, 0.845), ncol=3,
               frameon=False, fontsize=14, handlelength=1.2)
    ax.set_xlim(0, 300)
    fig.text(0.02, 0.025, "Black line: largest context llama.cpp accepts with 1 GiB free, "
             "interpolated between measured points. llmfit 1.1.10.\nQwen3.8 27B: Jaull's formula "
             f"applied by hand (the file was replaced on Hugging Face).   {SOURCE}", fontsize=11,
             color=MUTED)
    fig.subplots_adjust(left=0.33, right=0.95, top=0.76, bottom=0.15)
    fig.savefig(out / "social-b60-context.png", facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="docs/TFG/figures")
    out = Path(parser.parse_args().out)
    speed_chart(plt, out)
    context_chart(plt, out)


if __name__ == "__main__":
    main()
