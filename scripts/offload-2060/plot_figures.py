"""Figures for the thesis from the RTX 2060 offload runs and the B60 WDDM check.

    uv run --no-project --with matplotlib python scripts/offload-2060/plot_figures.py

Writes, in English and Catalan (-ca), SVG for the repository and PNG for the Word document,
into docs/TFG/figures/:

- 2060-14b-ram-mmap-dio: available RAM while llama-server loads the Qwen2.5-14B with -ngl 21,
  memory-mapped (how Jaull launches it) and with -lm dio, from the runs of 2026-12-01
  (validation/offload-2060-20261201/, docs/TFG/resultados-offload-2060.md).
- 2060-7b-offload-speed: generation speed of the Qwen2.5-7B with Jaull's -ngl (llama-bench tg128)
  and with every layer on the GPU, with llama-bench where it fits and with the context 86 % full
  (level 3 of docs/TFG/resultados-offload-2060.md), campaign of 2026-11-30.
- b60-wddm-vram: the B60's dedicated memory of the llama-server process as llama.cpp reports
  its buffers and as Windows' WDDM counters measure it (docs/TFG/vram-wddm-b60.md).

Every number comes from those files; nothing is estimated here.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "validation" / "offload-2060-20261201" / "mediciones"
OUT = ROOT / "docs" / "TFG" / "figures"
BLUE, ORANGE, GREEN, GREY, PURPLE = "#0072B2", "#D55E00", "#009E73", "#666666", "#CC79A7"
RAM_STOP_MIB = 1024  # measure.py's preregistered safety stop

# tg128 (tok/s) and Jaull's -ngl for the Qwen2.5-7B Q4_K_M, RTX 2060, 2026-11-30 (taula 24).
# -ngl 29 with llama-bench only where it fits (its short prompt hides that 16k and 32k do not);
# the last value is -ngl 29 with the context 86 % full, level 3 of the campaign.
OFFLOAD_7B = [  # context, Jaull's -ngl, tg128 with it, tg128 with -ngl 29, -ngl 29 context full
    (4096, 26, 31.4, 59.2, 55.7),
    (8192, 25, 27.7, 59.2, 53.6),
    (16384, 22, 17.8, None, 41.9),
    (32768, 19, 13.0, None, 15.7),
]
# B60, Qwen3.6-35B-A3B UD-IQ4_XS, -c 8192 -np 1 (docs/TFG/vram-wddm-b60.md), MiB.
B60_BUFFERS = [("weights", 16383.34), ("kv", 160.00), ("recurrent", 62.81), ("compute", 84.02)]
B60_WDDM_MIB = 16774

TEXT = {
    "en": {
        "ram_title": "Qwen2.5-14B on the RTX 2060 with -ngl 21: available RAM while it loads",
        "time": "Seconds since llama-server started",
        "available": "Available RAM (MiB)",
        "mmap": "Memory-mapped (how Jaull launches it): stopped at {t:.0f} s",
        "dio": "-lm dio: ready at {t:.0f} s, then answered",
        "stop": "Safety stop: 1 GiB",
        "speed_title": "Qwen2.5-7B Q4_K_M on the RTX 2060: generation speed",
        "context": "Context (tokens)",
        "tg": "tg128 (tokens/s)",
        "jaull_ngl": "Jaull's -ngl (llama-bench)",
        "full": "Every layer on the GPU (llama-bench)",
        "full_ctx": "Every layer on the GPU, context 86 % full",
        "overflow": "hatched: does not fit,\nWindows spills part to system RAM",
        "no_fit": "does not\nfit",
        "wddm_title": "Intel Arc Pro B60: VRAM of the llama-server process",
        "llama": "llama.cpp's buffers",
        "windows": "Windows (WDDM)",
        "mib": "MiB on the card",
        "weights": "weights", "kv": "KV cache", "recurrent": "recurrent state",
        "compute": "compute", "measured": "measured",
        "gap": "+{gap:.0f} MiB (driver, Vulkan context)",
    },
    "ca": {
        "ram_title": "Qwen2.5-14B a la RTX 2060 amb -ngl 21: RAM disponible mentre es carrega",
        "time": "Segons des que arrenca llama-server",
        "available": "RAM disponible (MiB)",
        "mmap": "Amb mmap (com el llança Jaull): aturat als {t:.0f} s",
        "dio": "Amb -lm dio: llest als {t:.0f} s i respon",
        "stop": "Aturada de seguretat: 1 GiB",
        "speed_title": "Qwen2.5-7B Q4_K_M a la RTX 2060: velocitat de generació",
        "context": "Context (tokens)",
        "tg": "tg128 (tokens/s)",
        "jaull_ngl": "-ngl de Jaull (llama-bench)",
        "full": "Totes les capes a la GPU (llama-bench)",
        "full_ctx": "Totes les capes a la GPU, context ple al 86 %",
        "overflow": "ratllat: no hi cap,\nWindows en passa una part a la RAM",
        "no_fit": "no hi\ncap",
        "wddm_title": "Intel Arc Pro B60: VRAM del procés llama-server",
        "llama": "Búfers de llama.cpp",
        "windows": "Windows (WDDM)",
        "mib": "MiB a la targeta",
        "weights": "pesos", "kv": "memòria cau KV", "recurrent": "estat recurrent",
        "compute": "càlcul", "measured": "mesurat",
        "gap": "+{gap:.0f} MiB (controlador, context de Vulkan)",
    },
}


def ram_series(run: str) -> tuple[list[float], list[float]]:
    with (RUNS / run / "ram.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return [float(r["t_s"]) for r in rows], [float(r["available_mib"]) for r in rows]


def number(value: float, lang: str, digits: int = 1) -> str:
    """A decimal as the thesis writes it: comma in Catalan, point in English."""
    text = f"{value:.{digits}f}"
    return text.replace(".", ",") if lang == "ca" else text


def save(fig: plt.Figure, name: str, lang: str) -> None:
    suffix = "-ca" if lang == "ca" else ""
    for ext in ("svg", "png"):
        fig.savefig(OUT / f"{name}{suffix}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def ram_figure(t: dict[str, str], lang: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    mmap_t, mmap_ram = ram_series("O5-ngl21")
    dio_t, dio_ram = ram_series("O5-ngl21-serve")
    ax.plot(mmap_t, mmap_ram, color=ORANGE, lw=2.2, label=t["mmap"].format(t=37.9))
    ax.plot(dio_t, dio_ram, color=BLUE, lw=2.2, label=t["dio"].format(t=24.8))
    ax.scatter([mmap_t[-1]], [mmap_ram[-1]], color=ORANGE, zorder=3, marker="X", s=70)
    ax.axhline(RAM_STOP_MIB, color=GREY, ls="--", lw=1.2, label=t["stop"])
    ax.set_xlabel(t["time"])
    ax.set_ylabel(t["available"])
    ax.set_ylim(0, 8500)
    ax.set_title(t["ram_title"], fontsize=11)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=9, frameon=False)
    save(fig, "2060-14b-ram-mmap-dio", lang)


def speed_figure(t: dict[str, str], lang: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.4))
    labels = [f"{c:,}".replace(",", "." if lang == "ca" else ",") for c, *_ in OFFLOAD_7B]
    width = 0.27
    for i, (_, ngl, jaull, full, full_ctx) in enumerate(OFFLOAD_7B):
        ax.bar(i - width, jaull, width, color=BLUE, label=t["jaull_ngl"] if i == 0 else None)
        ax.text(i - width, jaull + 1, f"{number(jaull, lang)}\n-ngl {ngl}", ha="center",
                fontsize=8)
        if full is None:
            ax.text(i, 2, t["no_fit"], ha="center", va="bottom", fontsize=7.5, color=GREY)
        else:
            ax.bar(i, full, width, color=GREEN, label=t["full"] if i == 0 else None)
            ax.text(i, full + 1, number(full, lang), ha="center", fontsize=8)
        spills = full is None  # 16k and 32k: -ngl 29 does not fit and the driver spills it
        ax.bar(i + width, full_ctx, width, color=ORANGE, alpha=0.55 if spills else 1.0,
               hatch="//" if spills else None, label=t["full_ctx"] if i == 0 else None)
        ax.text(i + width, full_ctx + 1, number(full_ctx, lang), ha="center", fontsize=8)
    ax.text(2.5, 66, t["overflow"], ha="center", fontsize=8, color=GREY)
    ax.set_xticks(range(len(OFFLOAD_7B)), labels)
    ax.set_xlabel(t["context"])
    ax.set_ylabel(t["tg"])
    ax.set_ylim(0, 80)
    ax.set_title(t["speed_title"], fontsize=11)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    save(fig, "2060-7b-offload-speed", lang)


def wddm_figure(t: dict[str, str], lang: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.2))
    colours = {"weights": BLUE, "kv": GREEN, "recurrent": PURPLE, "compute": ORANGE}
    left = 0.0
    for key, value in B60_BUFFERS:
        ax.barh(1, value, left=left, color=colours[key], label=f"{t[key]} ({value:,.0f})"
                .replace(",", "." if lang == "ca" else ","))
        left += value
    ax.barh(0, B60_WDDM_MIB, color=GREY, label=f"{t['measured']} ({B60_WDDM_MIB:,})"
            .replace(",", "." if lang == "ca" else ","))
    ax.text(B60_WDDM_MIB + 60, 0, t["gap"].format(gap=B60_WDDM_MIB - left), va="center",
            fontsize=8)
    ax.set_yticks([0, 1], [t["windows"], t["llama"]])
    # The weights dominate; the axis starts at 15,500 MiB so the parts that differ show (the
    # caption has to say so).
    ax.set_xlim(15500, 18000)
    ax.set_xlabel(t["mib"])
    ax.set_title(t["wddm_title"], fontsize=11)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3, fontsize=8, frameon=False)
    save(fig, "b60-wddm-vram", lang)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for lang, text in TEXT.items():
        ram_figure(text, lang)
        speed_figure(text, lang)
        wddm_figure(text, lang)
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
