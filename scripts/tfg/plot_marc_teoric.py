"""Figures for chapter 3 of the thesis (theoretical background), in Catalan.

    uv run --no-project --with matplotlib python scripts/tfg/plot_marc_teoric.py

Writes into docs/TFG/figures/, SVG and PNG:
- marc-arquitectura-ca: the parts of a decoder-only model and which ones Jaull places as blocks.
- marc-kv-ca: what classic attention, GQA and hybrid models keep per token and per layer.
- marc-quantitzacio-ca: file size of bartowski/Qwen2.5-7B-Instruct-GGUF at each quantization, as
  published on the Hub, against the VRAM of the RTX 2060 and the RTX 4060.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[2] / "docs" / "TFG" / "figures"
INK, MUTED, GRID = "#222222", "#666666", "#DDDDDD"
BLOCK, NON_BLOCK, KV, STATE = "#C6DBEF", "#FDD0A2", "#A1D99B", "#DADAEB"
GIB = 1024**3

# bartowski/Qwen2.5-7B-Instruct-GGUF, file sizes in bytes from the Hub (2026-12-09)
SIZES = {
    "F16": 15_237_853_600,
    "Q8_0": 8_098_525_888,
    "Q6_K": 6_254_199_488,
    "Q5_K_M": 5_444_831_936,
    "Q4_K_M": 4_683_074_240,
    "Q3_K_M": 3_808_391_872,
    "Q2_K": 3_015_940_800,
}
PARAMETERS = 7.62e9


def thousands(value: float) -> str:
    return f"{value:,.0f}".replace(",", ".")


def save(fig, name: str) -> None:
    for ext in ("svg", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def box(ax, x, y, w, h, text, color, size=8):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.08",
            facecolor=color,
            edgecolor=INK,
            linewidth=0.8,
        )
    )
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK)


def arrow(ax, x0, x1, y):
    ax.annotate(
        "", xy=(x1, y), xytext=(x0, y), arrowprops={"arrowstyle": "->", "color": INK, "lw": 0.8}
    )


def architecture() -> None:
    fig, ax = plt.subplots(figsize=(9, 3.1))
    ax.set_xlim(0, 15.2)
    ax.set_ylim(-1.7, 3.2)
    ax.axis("off")
    box(ax, 0.0, 0.9, 1.3, 1.0, "Tokens", "white")
    arrow(ax, 1.3, 1.7, 1.4)
    box(ax, 1.7, 0.9, 1.6, 1.0, "Embedding", NON_BLOCK)
    arrow(ax, 3.3, 3.7, 1.4)
    for i, label in enumerate(("Bloc 1", "Bloc 2", None, "Bloc N")):
        x = 3.7 + i * 1.75
        if label is None:
            ax.text(x + 0.7, 1.4, "···", ha="center", va="center", fontsize=14, color=INK)
            continue
        ax.text(x + 0.7, 2.85, label, ha="center", fontsize=8, color=INK)
        box(ax, x, 1.55, 1.4, 1.1, "Atenció", BLOCK, 7.5)
        box(ax, x, 0.25, 1.4, 1.1, "Feed-\nforward", BLOCK, 7.5)
        box(ax, x + 0.15, -0.75, 1.1, 0.6, "KV", KV, 7.5)
        ax.plot([x + 0.7, x + 0.7], [-0.15, 1.55], color=MUTED, lw=0.6, ls=":")
        if i < 3:
            arrow(ax, x + 1.4, x + 1.75, 1.4)
    arrow(ax, 3.7 + 3 * 1.75 + 1.4, 10.95, 1.4)
    box(ax, 10.95, 0.9, 1.9, 1.0, "Sortida:\nnorma i\nprojecció", NON_BLOCK, 7.5)
    arrow(ax, 12.85, 13.25, 1.4)
    box(ax, 13.25, 0.9, 1.9, 1.0, "Probabilitat del\nsegüent token", "white", 7.5)
    ax.annotate(
        "",
        xy=(3.6, -1.05),
        xytext=(10.85, -1.05),
        arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8},
    )
    ax.text(
        7.25,
        -1.45,
        "Blocs repetits: les unitats que Jaull reparteix entre GPU i RAM "
        "(n a la GPU, la resta a la RAM)",
        ha="center",
        fontsize=7.5,
        color=MUTED,
    )
    ax.text(2.5, 2.2, "pesos que no\nsón blocs", ha="center", fontsize=7, color=MUTED)
    ax.text(11.9, 2.2, "pesos que no\nsón blocs", ha="center", fontsize=7, color=MUTED)
    save(fig, "marc-arquitectura-ca")


def kv_cache() -> None:
    """Schematic: what each attention type keeps per token and per layer."""
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.3))
    panels = (
        ("Atenció clàssica", "un parell K/V per cap", 4, 4),
        ("GQA", "un parell K/V per grup de caps", 1, 4),
        ("Híbrid", "K/V només a 1 capa de cada 4", 1, 1),
    )
    tokens, layers = 5, 4
    for ax, (title, sub, heads, kv_layers) in zip(axes, panels, strict=True):
        ax.set_xlim(-1.2, tokens + 1.3)
        ax.set_ylim(-1.3, layers + 0.9)
        ax.axis("off")
        ax.text(tokens / 2, layers + 0.55, title, ha="center", fontsize=9, color=INK, weight="bold")
        ax.text(tokens / 2, layers + 0.15, sub, ha="center", fontsize=7, color=MUTED)
        for layer in range(layers):
            y = layers - 1 - layer
            ax.text(
                -0.25,
                y + 0.35,
                f"capa {layer + 1}",
                ha="right",
                va="center",
                fontsize=6.5,
                color=MUTED,
            )
            keeps_kv = layer >= layers - kv_layers
            if not keeps_kv:
                ax.add_patch(
                    FancyBboxPatch(
                        (0.05, y + 0.12),
                        1.6,
                        0.46,
                        boxstyle="round,pad=0,rounding_size=0.06",
                        facecolor=STATE,
                        edgecolor=INK,
                        linewidth=0.6,
                    )
                )
                ax.text(
                    0.85, y + 0.35, "estat fix", ha="center", va="center", fontsize=6.5, color=INK
                )
                continue
            for t in range(tokens):
                w = 0.84 / heads
                for h in range(heads):
                    ax.add_patch(
                        FancyBboxPatch(
                            (t + 0.05 + h * w, y + 0.12),
                            w - 0.04,
                            0.46,
                            boxstyle="round,pad=0,rounding_size=0.03",
                            facecolor=KV,
                            edgecolor=INK,
                            linewidth=0.5,
                        )
                    )
            ax.text(tokens + 0.15, y + 0.35, "→", va="center", fontsize=9, color=MUTED)
        for t in range(tokens):
            ax.text(t + 0.45, -0.3, f"t{t + 1}", ha="center", fontsize=6.5, color=MUTED)
        ax.text(
            tokens / 2,
            -0.95,
            "cada token nou afegeix una columna",
            ha="center",
            fontsize=6.5,
            color=MUTED,
        )
    save(fig, "marc-kv-ca")


def quantization() -> None:
    names = list(SIZES)
    gib = [SIZES[n] / GIB for n in names]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    y = range(len(names))
    ax.barh(list(y), gib, height=0.62, color="#4292C6")
    for i, (n, g) in enumerate(zip(names, gib, strict=True)):
        bits = SIZES[n] * 8 / PARAMETERS
        ax.text(
            g + 0.15,
            i,
            f"{g:.1f} GiB · {bits:.1f} bits/pes".replace(".", ","),
            va="center",
            fontsize=7.5,
            color=INK,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
        )
    for vram, label in ((6, "RTX 2060 (6 GiB)"), (8, "RTX 4060 (8 GiB)")):
        ax.axvline(vram, color=MUTED, lw=0.8, ls="--")
        ax.text(
            vram + (-0.12 if vram == 6 else 0.12),
            -0.75,
            label,
            fontsize=7.5,
            color=MUTED,
            ha="right" if vram == 6 else "left",
            va="center",
        )
    ax.set_yticks(list(y), names)
    ax.set_xlim(0, 17.5)
    ax.set_ylim(len(names) - 0.4, -1.2)
    ax.set_xlabel("Mida del fitxer GGUF (GiB)", color=INK)
    ax.text(
        17.4,
        len(names) - 0.55,
        "menys bits: menys memòria\ni més risc de perdre qualitat",
        ha="right",
        va="bottom",
        fontsize=7.5,
        color=MUTED,
    )
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "marc-quantitzacio-ca")


if __name__ == "__main__":
    architecture()
    kv_cache()
    quantization()
