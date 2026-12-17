"""Figure 5 of the thesis: project timeline from the Git history and the development diary.

    uv run --no-project --with matplotlib python scripts/tfg/plot_cronologia.py

Writes docs/TFG/figures/cronologia-ca.{svg,png}. Each phase is (label, start, end, planned_from):
end is inclusive, and from planned_from on the bar is hatched as still to do on TODAY.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

OUT = Path(__file__).resolve().parents[2] / "docs" / "TFG" / "figures"
DONE, PLANNED, INK, GRID = "#2878D6", "#888888", "#333333", "#DDDDDD"
TODAY = date(2026, 12, 18)


def d(text: str, year: int = 2026) -> date:
    day, month = (int(x) for x in text.split("/"))
    return date(year, month, day)


PHASES = [
    ("Idea, detecció de maquinari i estimació inicial", d("29/07"), d("02/08")),
    ("Flux guiat, capes i artefactes", d("03/08"), d("04/08")),
    ("Execució real, TUI, experiments i benchmarks", d("10/08"), d("15/08")),
    ("Memòria cau, descoberta concurrent i rànquing per plans", d("17/08"), d("22/08")),
    ("Hardware Fit Analyzer, KV i diagnòstic d'offload", d("24/08"), d("10/09")),
    ("Casos, bundles, baseline 2060 i política tensor-exacta", d("12/09"), d("14/09")),
    ("Capability, tiers, integritat i campanya 4060", d("16/09"), d("30/09")),
    ("Catàleg publicat i pilot de qualitat (Docker)", d("01/10"), d("06/10")),
    ("IFEval, shadow i activació de Quality", d("06/10"), d("10/10")),
    ("llama_bench_v2, Fastest/Balanced i soroll", d("10/10"), d("14/10")),
    ("Configuració viable (D097) i Vulkan Intel (D098)", d("19/10"), d("19/10")),
    ("Rànquing, preselecció i preparació de la B60", d("20/10"), d("30/10")),
    ("Mesures a la B60 (memòria, velocitat, IFEval)", d("26/10"), d("04/11")),
    ("Models híbrids i plaça d'abast (D124-D126)", d("06/11"), d("07/11")),
    ("Context i Qwen3.6 a la B60 (D127-D128)", d("10/11"), d("10/11")),
    ("Prova agèntica, concurrència i mini-benchmark", d("03/11"), d("18/11")),
    ("jaull serve, Setup i llama.cpp verificat", d("13/11"), d("21/11")),
    ("Límits de context a la B60 (preregistre)", d("24/11"), d("24/11")),
    ("Campanyes CPU 1 i 2 (D129-D130)", d("25/11"), d("25/11")),
    ("Proves del programari, CPU 3 i llmfit (D131)", d("25/11"), d("13/12")),
    ("Aplicació d'escriptori (v0.2.0 a v0.2.4)", d("26/11"), d("13/12")),
    ("Offload a la RTX 2060 (preregistre)", d("29/11"), d("01/12")),
    ("Comparació de recomanacions (D132-D133)", d("04/12"), d("06/12")),
    ("Bucle al portàtil i reserves a la RTX 2060", d("06/12"), d("07/12")),
    ("Reserva segons la targeta (D134) a tres GPU", d("07/12"), d("09/12")),
    ("Velocitat a CPU i ordenació (D135-D137)", d("12/12"), d("13/12")),
    ("Bucle de recomanació a la B60 i avís D138", d("15/12"), d("15/12")),
    ("Biosfer: HTTPS, tallafoc i entrevista", d("11/12"), d("16/12")),
    ("Redacció de la memòria", d("03/11"), d("18/12")),
]


def main() -> None:
    fig, ax = plt.subplots(figsize=(9.2, 6.6))
    for row, (_label, start, end) in enumerate(PHASES):
        stop = end + timedelta(days=1)
        split = min(max(start, TODAY + timedelta(days=1)), stop)
        if split > start:
            ax.barh(row, split - start, left=start, height=0.6, color=DONE)
        if stop > split:
            ax.barh(row, stop - split, left=split, height=0.6, color="white",
                    edgecolor=PLANNED, hatch="///", linewidth=0.8)
    ax.set_yticks(range(len(PHASES)), [p[0] for p in PHASES], fontsize=10, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(date(2026, 7, 27), date(2026, 12, 21))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    ax.xaxis.set_minor_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=10, color=INK)
    ax.grid(axis="x", which="both", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("2026 (setmanes; dates segons l'historial de Git i el diari)", color=INK)
    # With every phase done there is nothing hatched, so no key is needed.
    if any(end > TODAY for _label, _start, end in PHASES):
        ax.legend(
            handles=[Patch(color=DONE, label="Fet"),
                     Patch(facecolor="white", edgecolor=PLANNED, hatch="///", label="Previst")],
            frameon=False, fontsize=10, loc="upper right",
        )
    for ext in ("svg", "png"):
        fig.savefig(OUT / f"cronologia-ca.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
