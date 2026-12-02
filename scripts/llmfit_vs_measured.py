"""Jaull, llmfit 1.1.10 and what llama.cpp reserved, on the cases measured in docs/TFG.

Every Jaull figure comes from Jaull: `jaull estimate --vram-gib` for the B60, the predictions in
validation/ before measuring for the CPU. Every llmfit figure comes from `llmfit plan`. The
llama.cpp figures come from the measurement files. One exception, marked as such: the Qwen3.8 27B
file measured on the B60 was replaced on the Hub afterwards, so its Jaull value is the formula
applied by hand to the measured file, as preregistered (docs/TFG/preregistre-b60-2.md).

Run: uv run --with matplotlib python scripts/llmfit_vs_measured.py [--figures DIR]
"""

import argparse
import csv
import json
import subprocess
from dataclasses import dataclass
from functools import cache
from pathlib import Path

MIB = 2**20
MIB_PER_GIB = 1024  # llmfit's *_gb fields are binary (docs/hardware-fit-vs-llmfit.md)
B60 = ("23613M", "28G")
B60_FREE_MIB = 23613
LAPTOP = ("0M", "16G")
CODER = ("Qwen/Qwen3-Coder-30B-A3B-Instruct", "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF")
DENSE_32B = ("Qwen/Qwen2.5-32B-Instruct", "bartowski/Qwen2.5-32B-Instruct-GGUF")
HYBRID_27B = ("Qwen/Qwen3.8-27B", None)
BIOSFER = (None, "unsloth/Qwen3.6-35B-A3B-GGUF")
CPU3 = Path("validation/cpu-v3-20261202")
CPU2 = Path("validation/cpu-v2-20261125")

# case, label, (llmfit model, Jaull repo), quant, context, llama.cpp MiB, fits by llama.cpp's rule
GPU_CASES = [
    ("Q1", "Coder 30B · 8K", CODER, "Q4_K_M", 8192, 18384, True),
    ("P1", "Coder 30B · 48K", CODER, "Q4_K_M", 49152, 22264, True),
    ("P2", "Coder 30B · 50K", CODER, "Q4_K_M", 51200, 22458, True),
    ("P3", "Coder 30B · 52K", CODER, "Q4_K_M", 53248, 22652, False),
    ("Q2", "Coder 30B · 96K", CODER, "Q4_K_M", 98304, 26920, False),
    ("P4", "Qwen2.5 32B · 12K", DENSE_32B, "Q4_K_M", 12288, 21794, True),
    ("P5", "Qwen2.5 32B · 14K", DENSE_32B, "Q4_K_M", 14336, 22308, True),
    ("P6", "Qwen2.5 32B · 15K", DENSE_32B, "Q4_K_M", 15360, 22565, True),
    ("Q4", "Qwen2.5 32B · 32K", DENSE_32B, "Q4_K_M", 32768, 26934, False),
    ("Q6", "Qwen3.8 27B híbrid · 96K", HYBRID_27B, "Q4_K_M", 98304, 21216, True),
    ("Q7", "Qwen3.8 27B híbrid · 112K", HYBRID_27B, "Q4_K_M", 114688, 22256, True),
    ("Q8", "Qwen3.8 27B híbrid · 128K", HYBRID_27B, "Q4_K_M", 131072, 23296, False),
    ("B7", "Qwen3.6 35B-A3B IQ4_XS · 32K", BIOSFER, "IQ4_XS", 32768, 17194, True),
    ("B8", "Qwen3.6 35B-A3B IQ4_XS · 128K", BIOSFER, "IQ4_XS", 131072, 19210, True),
    ("B9", "Qwen3.6 35B-A3B IQ4_XS · 256K", BIOSFER, "IQ4_XS", 262144, 21898, True),
]
# Qwen3.8 27B: 15.702 MiB file + 0,0625 MiB/token of KV + 153 MiB recurrent state + 256 MiB.
HYBRID_27B_BY_HAND = {98304: 22255, 114688: 23279, 131072: 24303}
CPU3_LABELS = {
    "M01": "Llama 3.2 1B · 32K", "M02": "gemma-2 2B · 8K", "M03": "Llama 3.2 3B · 8K",
    "M04": "Phi-3.5-mini · 4K", "M05": "Llama 3.2 3B · 32K", "M06": "Mistral 7B · 8K",
    "M07": "Llama 3.1 8B · 8K", "M08": "Qwen2.5 14B Q3_K_M · 2K", "M09": "Llama 3.2 3B · 64K",
    "M10": "Mistral 7B · 32K", "M11": "Llama 3.1 8B · 32K", "M12": "Qwen2.5 14B Q3_K_M · 16K",
}
CPU2_CASES = {
    "N01": ("TinyLlama 1.1B · 2K", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"),
    "N02": ("LFM2.5 1.2B híbrid · 8K", "LiquidAI/LFM2.5-1.2B-Instruct"),
    "N03": ("LFM2.5 1.2B híbrid · 32K", "LiquidAI/LFM2.5-1.2B-Instruct"),
    "C13": ("Qwen2.5 1.5B · 32K", "Qwen/Qwen2.5-1.5B-Instruct"),
    "C12": ("Qwen2.5 3B · 32K", "Qwen/Qwen2.5-3B-Instruct"),
    "N04": ("Coder 7B Q2_K · 8K", "Qwen/Qwen2.5-Coder-7B-Instruct"),
    "N05": ("Coder 7B Q2_K · 32K", "Qwen/Qwen2.5-Coder-7B-Instruct"),
    "C05": ("Qwen2.5 7B Q3_K_M · 2K", "Qwen/Qwen2.5-7B-Instruct"),
    "C06": ("Qwen2.5 7B Q3_K_M · 8K", "Qwen/Qwen2.5-7B-Instruct"),
    "C07": ("Qwen2.5 7B Q3_K_M · 16K", "Qwen/Qwen2.5-7B-Instruct"),
    "C08": ("Qwen2.5 7B Q3_K_M · 32K", "Qwen/Qwen2.5-7B-Instruct"),
    "C11": ("Coder 7B Q3_K_M · 16K", "Qwen/Qwen2.5-Coder-7B-Instruct"),
    "C01": ("Qwen2.5 7B Q4_K_M · 2K", "Qwen/Qwen2.5-7B-Instruct"),
    "C02": ("Qwen2.5 7B Q4_K_M · 8K", "Qwen/Qwen2.5-7B-Instruct"),
    "C03": ("Qwen2.5 7B Q4_K_M · 16K", "Qwen/Qwen2.5-7B-Instruct"),
    "C04": ("Qwen2.5 7B Q4_K_M · 32K", "Qwen/Qwen2.5-7B-Instruct"),
    "C20": ("Coder 14B Q3_K_M · 2K", "Qwen/Qwen2.5-Coder-14B-Instruct"),
    "C21": ("Coder 14B Q3_K_M · 8K", "Qwen/Qwen2.5-Coder-14B-Instruct"),
    "C22": ("Coder 14B Q3_K_M · 16K", "Qwen/Qwen2.5-Coder-14B-Instruct"),
}


@dataclass(frozen=True)
class Result:
    case: str
    label: str
    jaull: float | None
    llmfit: float | None
    measured: float
    fits: bool | None = None


@cache
def llmfit_plan(model: str, quant: str, context: int, hardware: tuple[str, str]) -> dict:
    command = ["llmfit", "--memory", hardware[0], "--ram", hardware[1], "plan", model,
               "--context", str(context), "--quant", quant, "--json"]
    return json.loads(subprocess.run(command, capture_output=True, text=True, check=True).stdout)


@cache
def jaull_estimate(repo: str, quant: str, context: int) -> dict:
    command = ["uv", "run", "jaull", "estimate", repo, "-q", quant, "-c", str(context),
               "--vram-gib", str(B60_FREE_MIB / MIB_PER_GIB), "--ram-gib", "28",
               "--json", "--no-runtime-recommendation"]
    return json.loads(subprocess.run(command, capture_output=True, text=True, check=True).stdout)


def jaull_physical_mib(repo: str, quant: str, context: int) -> float:
    memory = jaull_estimate(repo, quant, context)["memory"]
    parts = ("weights_bytes", "kv_cache_bytes", "runtime_overhead_bytes")
    return sum(memory[part] for part in parts) / MIB


def jaull_fits(repo: str, quant: str, context: int) -> bool:
    status = jaull_estimate(repo, quant, context)["assessment"]["status"]
    return status in {"comfortable", "compatible", "tight"}


def llmfit_fits(model: str, quant: str, context: int) -> bool:
    paths = llmfit_plan(model, quant, context, B60)["run_paths"]
    return next(p for p in paths if p["path"] == "gpu")["fit_level"] != "TooTight"


def largest(fits, low: int = 512, high: int = 262144, step: int = 64) -> int:
    if fits(high):
        return high
    while high - low > step:
        middle = (low + high) // 2
        low, high = (middle, high) if fits(middle) else (low, middle)
    return low


def measured_buffers(evidence: Path, mode: str = "nommap") -> dict[str, float]:
    found = {}
    for run in evidence.read_text(encoding="utf-8").split("==== ")[1:]:
        block = run.split("[summary.txt]\n", 1)[1].split("\n[", 1)[0]
        values = dict(line.split("=", 1) for line in block.splitlines() if "=" in line)
        if values["mode"] == mode and float(values["buffer_compute_mib"].replace(",", "")) > 0:
            found[values["id"]] = float(values["buffer_total_mib"].replace(",", ""))
    return found


def read_csv(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        return {row["id"]: row for row in csv.DictReader(handle)}


def gpu_results() -> list[Result]:
    results = []
    for case, label, (model, repo), quant, context, measured, fits in GPU_CASES:
        jaull = (jaull_physical_mib(repo, quant, context) if repo
                 else HYBRID_27B_BY_HAND[context])
        llmfit = (llmfit_plan(model, quant, context, B60)["minimum"]["vram_gb"] * MIB_PER_GIB
                  if model else None)
        results.append(Result(case, label, jaull, llmfit, measured, fits))
    return results


def cpu3_results() -> list[Result]:
    jaull = read_csv(CPU3 / "predicciones" / "predicciones.csv")
    llmfit = read_csv(CPU3 / "predicciones" / "llmfit.csv")
    measured = measured_buffers(CPU3 / "resultats-windows.txt")
    return [Result(case, label,
                   float(jaull[case]["physical_mib"]) if jaull[case]["physical_mib"] else None,
                   float(llmfit[case]["ram_mib"]), measured[case])
            for case, label in CPU3_LABELS.items()]


def cpu2_results() -> list[Result]:
    jaull = read_csv(CPU2 / "predicciones" / "predicciones.csv")
    measured = measured_buffers(CPU2 / "resultats.txt")
    results = []
    for case, (label, model) in CPU2_CASES.items():
        row = jaull[case]
        plan = llmfit_plan(model, row["quant"], int(row["ctx"]), LAPTOP)
        cpu = next(p for p in plan["run_paths"] if p["path"] == "cpu_only")
        results.append(Result(case, label, float(row["physical_mib"]),
                              cpu["minimum"]["ram_gb"] * MIB_PER_GIB, measured[case]))
    return results


def row(*cells: object) -> str:
    return "| " + " | ".join(str(cell) for cell in cells) + " |"


def mib(value: float | None) -> str:
    return "" if value is None else f"{value:.0f}"


def mean_abs_error(results: list[Result], attribute: str) -> float:
    pairs = [(getattr(r, attribute), r.measured) for r in results
             if r.jaull is not None and r.llmfit is not None]
    return sum(abs(value - measured) for value, measured in pairs) / len(pairs)


def print_table(title: str, results: list[Result]) -> None:
    print(f"\n{title}. MiB; error = predicted - llama.cpp.")
    print(row("case", "llama.cpp", "Jaull", "Jaull error", "llmfit", "llmfit error"))
    print(row(*["---"] * 6))
    for r in results:
        print(row(r.label, mib(r.measured), mib(r.jaull),
                  "" if r.jaull is None else f"{r.jaull - r.measured:+.0f}", mib(r.llmfit),
                  "" if r.llmfit is None else f"{r.llmfit - r.measured:+.0f}"))
    print(f"mean |error| where both predict: Jaull {mean_abs_error(results, 'jaull'):.0f}, "
          f"llmfit {mean_abs_error(results, 'llmfit'):.0f}")


def print_context() -> None:
    print("\nLargest context that fits the B60 (Q4_K_M; Jaull: its status with --vram-gib; "
          "llmfit: gpu path not TooTight)")
    for name, (model, repo), quant in (("Coder 30B", CODER, "Q4_K_M"),
                                       ("Qwen2.5 32B", DENSE_32B, "Q4_K_M"),
                                       ("Qwen3.8 27B", HYBRID_27B, "Q4_K_M"),
                                       ("Qwen3.6 35B-A3B", BIOSFER, "IQ4_XS")):
        jaull = (largest(lambda c, r=repo, q=quant: jaull_fits(r, q, c)) if repo
                 else "by hand (file replaced on the Hub)")
        llmfit = (largest(lambda c, m=model, q=quant: llmfit_fits(m, q, c)) if model
                  else f"rejects {quant}")
        print(f"{name}: Jaull {jaull}, llmfit {llmfit}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--figures", help="write the B60 and CPU figures (SVG and PNG) here")
    args = parser.parse_args()
    gpu, cpu, before = gpu_results(), cpu3_results(), cpu2_results()
    print_table("B60, VRAM", gpu)
    print_table("Laptop CPU, campaign 3 (Windows), RAM", cpu)
    print_table("Laptop CPU, campaign 2, rule before D131, RAM", before)
    print_context()
    if args.figures:
        out = Path(args.figures)
        limit = (B60_FREE_MIB - 1024) / MIB_PER_GIB
        for lang, t in TEXT.items():
            draw(gpu, t["b60"], out / f"jaull-llmfit-llamacpp-b60-{lang}", xlim=(16.0, 30.0),
                 limit=(limit, t["limit"]), lang=lang)
            draw(cpu, t["cpu"], out / f"jaull-llmfit-llamacpp-cpu-{lang}", xlim=(0.0, 12.0),
                 limit=None, lang=lang)
            draw(before, t["before"], out / f"jaull-antic-llmfit-llamacpp-cpu-{lang}",
                 xlim=(0.0, 12.0), limit=None, lang=lang, jaull_label=t["old_jaull"],
                 jaull_colour="#7f9cc7")


STYLE = {
    "Jaull": ("#2b6cb0", "o", 8),
    "llmfit": ("#dd6b20", "o", 8),
    "llama.cpp (mesurat)": ("#1a202c", "D", 9),
}
TEXT = {
    "ca": {
        "b60": "Intel Arc Pro B60: quanta VRAM cal",
        "cpu": "Portàtil sense GPU: quanta RAM cal (models nous, campanya CPU 3)",
        "before": "Portàtil sense GPU: quanta RAM cal, abans de D131 (campanya CPU 2)",
        "limit": "límit de llama.cpp:\nlliure menys 1 GiB",
        "free": "VRAM lliure",
        "subtitle": "Com més a prop del rombe negre (el que va reservar llama.cpp), millor",
        "no_fit": "✗ no hi cap",
        "hybrid": "híbrid",
        "measured": "llama.cpp (mesurat)",
        "old_jaull": "Jaull antic (abans de D131)",
        "Jaull": "Jaull: no prediu",
        "llmfit": "llmfit: no admet IQ4_XS",
        "decimal": ",",
    },
    "en": {
        "b60": "Intel Arc Pro B60: how much VRAM a model needs",
        "cpu": "Laptop without a GPU: how much RAM a model needs (new models)",
        "before": "Laptop without a GPU: how much RAM, before Jaull's CPU fix",
        "limit": "llama.cpp limit:\nfree minus 1 GiB",
        "free": "Free VRAM",
        "subtitle": "The closer to the black diamond (what llama.cpp allocated), the better",
        "no_fit": "✗ does not fit",
        "hybrid": "hybrid",
        "measured": "llama.cpp (measured)",
        "old_jaull": "Jaull before its CPU fix",
        "Jaull": "Jaull: no estimate",
        "llmfit": "llmfit: IQ4_XS not supported",
        "decimal": ".",
    },
}


def gib_text(value_mib: float, decimal: str = ",") -> str:
    return f"{value_mib / MIB_PER_GIB:.1f}".replace(".", decimal)


def draw(results: list[Result], title: str, stem: Path, *, xlim: tuple[float, float],
         limit: tuple[float, str] | None, lang: str = "ca", jaull_label: str = "Jaull",
         jaull_colour: str | None = None) -> None:
    import matplotlib.pyplot as plt

    t = TEXT[lang]
    display = {name: name for name in STYLE} | {"Jaull": jaull_label,
                                                 "llama.cpp (mesurat)": t["measured"]}
    style = dict(STYLE)
    if jaull_colour:
        style["Jaull"] = (jaull_colour, *STYLE["Jaull"][1:])
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(results) + 1.9))
    ys = list(range(len(results) - 1, -1, -1))
    for y, r in zip(ys, results, strict=True):
        values = [r.jaull, r.llmfit, r.measured]
        known = [min(v / MIB_PER_GIB, xlim[1]) for v in values if v is not None]
        ax.plot([min(known), max(known)], [y, y], color="#cbd5e0", linewidth=2, zorder=1)
        for (name, (colour, marker, size)), value in zip(style.items(), values, strict=True):
            if value is None:
                ax.text(max(known) + 0.25, y, t[name], color=colour, fontsize=8,
                        va="center", fontweight="bold")
                continue
            gib = value / MIB_PER_GIB
            at = min(gib, xlim[1])
            ax.plot(at, y, marker=marker, color=colour, markersize=size, linestyle="none",
                    zorder=3, label=display[name] if y == ys[0] else None)
            if gib > xlim[1]:
                ax.annotate(f"llmfit: {gib_text(value, t['decimal'])} GiB ▸", (at, y),
                            xytext=(-8, 7),
                            textcoords="offset points", ha="right", color=colour, fontsize=8,
                            fontweight="bold")
    names_ = [r.label.replace("híbrid", t["hybrid"]) for r in results]
    labels = [name if r.fits in (None, True) else f"{name}  {t['no_fit']}"
              for name, r in zip(names_, results, strict=True)]
    ax.set_yticks(ys, labels)
    for y, r in zip(ys, results, strict=True):
        if r.fits is False:
            ax.get_yticklabels()[ys.index(y)].set_color("#c53030")
    if limit:
        ax.axvline(limit[0], color="#c53030", linestyle="--", linewidth=1)
        free = B60_FREE_MIB / MIB_PER_GIB
        ax.axvline(free, color="#a0aec0", linestyle=":", linewidth=1.2)
        ax.text(free + 0.1, ys[0] + 0.55,
                f"{t['free']}:\n{gib_text(B60_FREE_MIB, t['decimal'])} GiB",
                color="#718096", fontsize=8, va="top", ha="left")
        ax.text(limit[0] - 0.1, ys[0] + 0.55, limit[1], color="#c53030", fontsize=8, va="top",
                ha="right")
    ax.set_xlim(*xlim)
    ax.set_ylim(ys[-1] - 0.7, ys[0] + 0.7)
    ax.xaxis.set_major_formatter(lambda value, _: f"{value:g} GiB".replace(".", t["decimal"]))
    ax.grid(axis="x", color="#edf2f7")
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=28)
    ax.text(0, 1.01, t["subtitle"], transform=ax.transAxes, fontsize=9, color="#4a5568",
            va="bottom")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    handles, names = ax.get_legend_handles_labels()
    order = [names.index(display[name]) for name in STYLE if display[name] in names]
    ax.legend([handles[i] for i in order], [names[i] for i in order], loc="upper center",
              bbox_to_anchor=(0.5, -0.09 - 3 / (len(results) * 4)), ncol=3, frameon=False)
    fig.tight_layout()
    for suffix in (".svg", ".png"):
        fig.savefig(stem.with_suffix(suffix), dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
