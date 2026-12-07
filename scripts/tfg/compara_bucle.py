"""Before and after of the recommendation loop (docs/TFG/preregistre-bucle-portatil.md).

    python scripts/tfg/compara_bucle.py <folder>          # Markdown comparison
    python scripts/tfg/compara_bucle.py <folder> --top3   # "repo quant" of each top 3, once
    python scripts/tfg/compara_bucle.py <folder> --despres despres2   # against another "after"
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PRIORITIES = ("speed", "balanced")


def report(path: Path) -> dict:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    return json.loads(lines[-1])["report"]


def plans(rep: dict) -> list[dict]:
    rows = []
    for rec in rep["recommendations"]:
        ranking = rec["ranking"]
        criteria = {c["axis"]: c["value"] for c in ranking["criteria"]}
        policy = next((ranking[k] for k in ("speed_policy", "balanced_policy") if k in ranking), {})
        measured = policy.get("measurement") or policy.get("speed_measurement")
        rows.append({
            "rank": rec["rank"],
            "plan": f"{rec['repo_id']} {criteria.get('quantization_preference', '?')}",
            "base": policy.get("base_pool_position"),
            "after": next((v for k, v in policy.items() if k.endswith("_pool_position")
                           and k != "base_pool_position"), None),
            "measured": measured,
        })
    return rows


def speed(measured: dict | None) -> str:
    if not measured:
        return "—"
    low, high = measured.get("observed_min"), measured.get("observed_max")
    runs = measured.get("run_count", 1)
    ready = runs >= 3 and low is not None and high is not None
    return (f"{measured['tokens_per_second']:.1f} ({low or 0:.1f} a {high or 0:.1f}), "
            f"{runs} crides, cohort `{measured.get('cohort', '?')[:8]}`, "
            f"pot ordenar: {'sí' if ready else 'no'}")


def main() -> None:
    folder = Path(sys.argv[1])
    after_name = sys.argv[sys.argv.index("--despres") + 1] if "--despres" in sys.argv else "despres"
    if "--top3" in sys.argv:
        seen: list[str] = []
        for priority in PRIORITIES:
            for row in plans(report(folder / f"abans-{priority}.jsonl"))[:3]:
                if row["plan"] not in seen:
                    seen.append(row["plan"])
        print("\n".join(seen))
        return
    for priority in PRIORITIES:
        before = plans(report(folder / f"abans-{priority}.jsonl"))
        after = plans(report(folder / f"{after_name}-{priority}.jsonl"))
        print(f"## {priority}\n")
        print("| Lloc | Abans | Després | Velocitat que veu la política (després) "
              "| Pool base → mesurat |")
        print("|---:|---|---|---|---|")
        for i in range(max(len(before), len(after))):
            b = before[i]["plan"] if i < len(before) else ""
            a = after[i] if i < len(after) else {}
            print(f"| {i + 1} | {b} | {a.get('plan', '')} | {speed(a.get('measured'))} | "
                  f"{a.get('base')} → {a.get('after')} |")
        moved = [a["plan"] for i, a in enumerate(after)
                 if i >= len(before) or before[i]["plan"] != a["plan"]]
        print(f"\nPlans en un altre lloc: {', '.join(moved) if moved else 'cap'}\n")


if __name__ == "__main__":
    main()
