"""Jaull, llmfit 1.1.10 and what llama.cpp reserved, on the cases measured in docs/TFG.

B60 cases: docs/TFG/resultados-b60.md (Jaull = weights + KV + 256 MiB, before its 1 GiB reserve).
CPU cases: docs/TFG/resultados-cpu-2.md, without mmap (Jaull = weights + KV + overhead).

Run: uv run --no-project --with matplotlib python scripts/llmfit_vs_measured.py [--figures DIR]
"""

import argparse
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

MIB_PER_GIB = 1024  # llmfit's *_gb fields are binary (docs/hardware-fit-vs-llmfit.md)
B60 = ("23613M", "28G")
B60_FREE_MIB = 23613
LAPTOP = ("0M", "16G")
CODER = "Qwen/Qwen3-Coder-30B-A3B-Instruct"
DENSE_32B = "Qwen/Qwen2.5-32B-Instruct"
HYBRID_27B = "Qwen/Qwen3.8-27B"
Q7B = "Qwen/Qwen2.5-7B-Instruct"
CODER_7B = "Qwen/Qwen2.5-Coder-7B-Instruct"
CODER_14B = "Qwen/Qwen2.5-Coder-14B-Instruct"
LFM = "LiquidAI/LFM2.5-1.2B-Instruct"

# case, label, model, quant, context, Jaull MiB, llama.cpp MiB, fits by llama.cpp's rule
GPU_CASES = [
    ("Q1", "Coder 30B · 8K", CODER, "Q4_K_M", 8192, 18719, 18384, True),
    ("P1", "Coder 30B · 48K", CODER, "Q4_K_M", 49152, 22559, 22264, True),
    ("P2", "Coder 30B · 50K", CODER, "Q4_K_M", 51200, 22751, 22458, True),
    ("P3", "Coder 30B · 52K", CODER, "Q4_K_M", 53248, 22943, 22652, False),
    ("Q2", "Coder 30B · 96K", CODER, "Q4_K_M", 98304, 27167, 26920, False),
    ("P4", "Qwen2.5 32B · 12K", DENSE_32B, "Q4_K_M", 12288, 22262, 21794, True),
    ("P5", "Qwen2.5 32B · 14K", DENSE_32B, "Q4_K_M", 14336, 22774, 22308, True),
    ("P6", "Qwen2.5 32B · 15K", DENSE_32B, "Q4_K_M", 15360, 23030, 22565, True),
    ("Q4", "Qwen2.5 32B · 32K", DENSE_32B, "Q4_K_M", 32768, 27382, 26934, False),
    ("Q6", "Qwen3.8 27B híbrid · 96K", HYBRID_27B, "Q4_K_M", 98304, 22255, 21216, True),
    ("Q7", "Qwen3.8 27B híbrid · 112K", HYBRID_27B, "Q4_K_M", 114688, 23279, 22256, True),
    ("Q8", "Qwen3.8 27B híbrid · 128K", HYBRID_27B, "Q4_K_M", 131072, 24303, 23296, False),
]
# case, label, model, quant, context, Jaull MiB, llama.cpp MiB
CPU_CASES = [
    ("N01", "TinyLlama 1.1B · 2K", "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "Q4_K_M", 2048,
     1258, 735),
    ("N02", "LFM2.5 1.2B híbrid · 8K", LFM, "Q5_K_M", 8192, 1653, 974),
    ("N03", "LFM2.5 1.2B híbrid · 32K", LFM, "Q5_K_M", 32768, 2421, 1286),
    ("C13", "Qwen2.5 1.5B · 32K", "Qwen/Qwen2.5-1.5B-Instruct", "Q5_K_M", 32768, 2756, 2216),
    ("C12", "Qwen2.5 3B · 32K", "Qwen/Qwen2.5-3B-Instruct", "Q4_K_M", 32768, 3872, 3270),
    ("N04", "Coder 7B Q2_K · 8K", CODER_7B, "Q2_K", 8192, 4124, 3473),
    ("N05", "Coder 7B Q2_K · 32K", CODER_7B, "Q2_K", 32768, 5468, 4841),
    ("C05", "Qwen2.5 7B Q3_K_M · 2K", Q7B, "Q3_K_M", 2048, 4619, 3886),
    ("C06", "Qwen2.5 7B Q3_K_M · 8K", Q7B, "Q3_K_M", 8192, 4955, 4228),
    ("C07", "Qwen2.5 7B Q3_K_M · 16K", Q7B, "Q3_K_M", 16384, 5403, 4684),
    ("C08", "Qwen2.5 7B Q3_K_M · 32K", Q7B, "Q3_K_M", 32768, 6299, 5596),
    ("C11", "Coder 7B Q3_K_M · 16K", CODER_7B, "Q3_K_M", 16384, 5403, 4684),
    ("C01", "Qwen2.5 7B Q4_K_M · 2K", Q7B, "Q4_K_M", 2048, 5537, 4720),
    ("C02", "Qwen2.5 7B Q4_K_M · 8K", Q7B, "Q4_K_M", 8192, 5873, 5062),
    ("C03", "Qwen2.5 7B Q4_K_M · 16K", Q7B, "Q4_K_M", 16384, 6321, 5518),
    ("C04", "Qwen2.5 7B Q4_K_M · 32K", Q7B, "Q4_K_M", 32768, 7217, 6430),
    ("C20", "Coder 14B Q3_K_M · 2K", CODER_14B, "Q3_K_M", 2048, 8595, 7510),
    ("C21", "Coder 14B Q3_K_M · 8K", CODER_14B, "Q3_K_M", 8192, 9747, 8668),
    ("C22", "Coder 14B Q3_K_M · 16K", CODER_14B, "Q3_K_M", 16384, 11283, 10212),
]


@dataclass(frozen=True)
class Result:
    case: str
    label: str
    jaull: float
    llmfit: float
    measured: float
    fits: bool | None = None


def plan(model: str, quant: str, context: int, hardware: tuple[str, str]) -> dict:
    command = ["llmfit", "--memory", hardware[0], "--ram", hardware[1], "plan", model,
               "--context", str(context), "--quant", quant, "--json"]
    return json.loads(subprocess.run(command, capture_output=True, text=True, check=True).stdout)


def cpu_only_mib(result: dict) -> float:
    path = next(path for path in result["run_paths"] if path["path"] == "cpu_only")
    return path["minimum"]["ram_gb"] * MIB_PER_GIB


def row(*cells: object) -> str:
    return "| " + " | ".join(str(cell) for cell in cells) + " |"


def mean_abs_error(results: list[Result], attribute: str) -> float:
    return sum(abs(getattr(r, attribute) - r.measured) for r in results) / len(results)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--figures", help="write the B60 and CPU figures (SVG and PNG) here")
    args = parser.parse_args()

    gpu: list[Result] = []
    print("B60, VRAM (MiB). Error = predicted - llama.cpp.")
    print(row("case", "llama.cpp", "Jaull", "Jaull error", "llmfit", "llmfit error",
              "llama.cpp rule", "llmfit fit_level", "llmfit run_mode"))
    print(row(*["---"] * 9))
    for case, label, model, quant, context, jaull, measured, fits in GPU_CASES:
        result = plan(model, quant, context, B60)
        llmfit = result["minimum"]["vram_gb"] * MIB_PER_GIB
        gpu.append(Result(case, label, jaull, llmfit, measured, fits))
        print(row(label, measured, jaull, f"{jaull - measured:+}", f"{llmfit:.0f}",
                  f"{llmfit - measured:+.0f}", "fits" if fits else "does not fit",
                  result["current"]["fit_level"], result["current"]["run_mode"]))

    cpu: list[Result] = []
    print()
    print("Laptop CPU, RAM (MiB), llmfit cpu_only path. Error = predicted - llama.cpp.")
    print(row("case", "llama.cpp", "Jaull", "Jaull error", "llmfit", "llmfit error"))
    print(row(*["---"] * 6))
    for case, label, model, quant, context, jaull, measured in CPU_CASES:
        llmfit = cpu_only_mib(plan(model, quant, context, LAPTOP))
        cpu.append(Result(case, label, jaull, llmfit, measured))
        print(row(label, measured, jaull, f"{jaull - measured:+}", f"{llmfit:.0f}",
                  f"{llmfit - measured:+.0f}"))

    print()
    hybrid = [r for r in gpu if "híbrid" in r.label]
    dense = [r for r in gpu if r not in hybrid]
    for name, group in (("B60 dense", dense), ("B60 hybrid", hybrid), ("CPU", cpu)):
        print(f"{name}: mean |error| Jaull {mean_abs_error(group, 'jaull'):.0f} MiB, "
              f"llmfit {mean_abs_error(group, 'llmfit'):.0f} MiB ({len(group)} cases)")

    if args.figures:
        out = Path(args.figures)
        limit = (B60_FREE_MIB - 1024) / MIB_PER_GIB
        draw(gpu, "Intel Arc Pro B60: quanta VRAM cal", out / "jaull-llmfit-llamacpp-b60-ca",
             xlim=(17.0, 30.0), limit=(limit, "límit de llama.cpp:\nVRAM lliure menys 1 GiB"))
        draw(cpu, "Portàtil sense GPU (Ryzen 5 5500U): quanta RAM cal",
             out / "jaull-llmfit-llamacpp-cpu-ca", xlim=(0.0, 12.0), limit=None)


STYLE = {
    "Jaull": ("#2b6cb0", "o", 8),
    "llmfit": ("#dd6b20", "o", 8),
    "llama.cpp (mesurat)": ("#1a202c", "D", 9),
}


def gib_text(mib: float) -> str:
    return f"{mib / MIB_PER_GIB:.1f}".replace(".", ",")


def draw(results: list[Result], title: str, stem: Path, *, xlim: tuple[float, float],
         limit: tuple[float, str] | None) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 0.42 * len(results) + 1.9))
    ys = list(range(len(results) - 1, -1, -1))
    for y, r in zip(ys, results, strict=True):
        values = [r.jaull / MIB_PER_GIB, r.llmfit / MIB_PER_GIB, r.measured / MIB_PER_GIB]
        shown = [min(value, xlim[1]) for value in values]
        ax.plot([min(shown), max(shown)], [y, y], color="#cbd5e0", linewidth=2, zorder=1)
        for (name, (colour, marker, size)), value, at in zip(STYLE.items(), values, shown,
                                                               strict=True):
            ax.plot(at, y, marker=marker, color=colour, markersize=size, linestyle="none",
                    zorder=3, label=name if y == ys[0] else None)
            if value > xlim[1]:
                ax.annotate(f"llmfit: {gib_text(value * MIB_PER_GIB)} GiB ▸", (at, y),
                            xytext=(-8, 7), textcoords="offset points", ha="right",
                            color=colour, fontsize=8, fontweight="bold")
    labels = [r.label if r.fits in (None, True) else f"{r.label}  ✗ no hi cap"
              for r in results]
    ax.set_yticks(ys, labels)
    for y, r in zip(ys, results, strict=True):
        if r.fits is False:
            ax.get_yticklabels()[ys.index(y)].set_color("#c53030")
    if limit:
        ax.axvline(limit[0], color="#c53030", linestyle="--", linewidth=1)
        ax.text(limit[0] + 0.1, ys[0] + 0.55, limit[1], color="#c53030", fontsize=8,
                va="top")
    ax.set_xlim(*xlim)
    ax.set_ylim(ys[-1] - 0.7, ys[0] + 0.7)
    ax.xaxis.set_major_formatter(lambda value, _: f"{value:g} GiB".replace(".", ","))
    ax.grid(axis="x", color="#edf2f7")
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=28)
    ax.text(0, 1.01, "Com més a prop del rombe negre (el que va reservar llama.cpp), millor",
            transform=ax.transAxes, fontsize=9, color="#4a5568", va="bottom")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09 - 3 / (len(results) * 4)),
              ncol=3, frameon=False)
    fig.tight_layout()
    for suffix in (".svg", ".png"):
        fig.savefig(stem.with_suffix(suffix), dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
