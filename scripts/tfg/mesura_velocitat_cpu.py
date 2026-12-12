"""Check the CPU speed predictor of docs/TFG/preregistre-velocitat-cpu.md.

One llama-bench of the calibration model gives the machine's effective bandwidth; the tg128 of
every validation model is predicted from its file size and written down before any of them is
downloaded. Then each is measured, deleted, and the calibration is measured again at the end.

    python scripts/tfg/mesura_velocitat_cpu.py --folder validation/velocitat-cpu-<date> \
        --llama-dir <cpu runtime>
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi
from mesura_recomanacions import Candidate, anonymize_tree, bench, download, sha256

CALIBRATION = Candidate("bartowski/SmolLM2-1.7B-Instruct-GGUF", "SmolLM2-1.7B-Instruct-Q8_0.gguf")
MODELS = [
    Candidate("bartowski/gemma-2-2b-it-GGUF", "gemma-2-2b-it-Q4_K_M.gguf"),
    Candidate("bartowski/Llama-3.2-3B-Instruct-GGUF", "Llama-3.2-3B-Instruct-Q4_K_M.gguf"),
    Candidate("bartowski/Phi-3.5-mini-instruct-GGUF", "Phi-3.5-mini-instruct-Q4_K_M.gguf"),
    Candidate("Qwen/Qwen2.5-3B-Instruct-GGUF", "qwen2.5-3b-instruct-q5_k_m.gguf"),
    Candidate("bartowski/Mistral-7B-Instruct-v0.3-GGUF", "Mistral-7B-Instruct-v0.3-Q4_K_M.gguf"),
    Candidate("Qwen/Qwen2.5-7B-Instruct-GGUF", "qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"),
    Candidate("bartowski/granite-3.1-8b-instruct-GGUF", "granite-3.1-8b-instruct-Q4_K_M.gguf"),
    Candidate("bartowski/gemma-2-9b-it-GGUF", "gemma-2-9b-it-Q4_K_M.gguf"),
]
TOLERANCE = 0.15
PASS_COUNT = 7
MEAN_LIMIT = 0.10
DRIFT_LIMIT = 0.10


def hub_bytes(c: Candidate) -> int:
    """Size of the GGUF on the Hub, every part of a split one included."""
    prefix = c.file.split("-00001-of-")[0]
    info = HfApi().model_info(c.repo, files_metadata=True)
    return sum(s.size or 0 for s in info.siblings
               if s.rfilename == c.file or (prefix != c.file and s.rfilename.startswith(prefix)))


def run(c: Candidate, args: argparse.Namespace, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    parts = download(c, args.models_dir)
    result = {"repo": c.repo, "file": c.file, "bytes": sum(p.stat().st_size for p in parts),
              "sha256": sha256(parts[0]), "speed": bench(args.llama_dir, parts[0], 0, out),
              "measured_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    for part in parts:
        part.unlink()
    (out / "resultat.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def calibrate(args: argparse.Namespace, name: str) -> dict:
    out = args.folder / name
    if (out / "resultat.json").exists():
        return json.loads((out / "resultat.json").read_text(encoding="utf-8"))
    return run(CALIBRATION, args, out)


def report(folder: Path, predictions: dict, final: dict) -> str:
    rows, errors = [], []
    for c in MODELS:
        path = folder / "mesures" / Path(c.file).stem / "resultat.json"
        if not path.exists():
            rows.append(f"| {c.file} | {predictions['models'][c.file]['tg128']:.2f} | - | - |")
            continue
        measured = json.loads(path.read_text(encoding="utf-8"))["speed"].get("tg128")
        predicted = predictions["models"][c.file]["tg128"]
        error = (predicted - measured) / measured
        errors.append(error)
        rows.append(f"| {c.file} | {predicted:.2f} | {measured:.2f} | {error:+.1%} |")
    within = sum(abs(e) <= TOLERANCE for e in errors)
    mean_abs = statistics.mean(abs(e) for e in errors) if errors else float("nan")
    drift = final["speed"]["tg128"] / predictions["calibration"]["tg128"] - 1
    passed = len(errors) == len(MODELS) and within >= PASS_COUNT and mean_abs <= MEAN_LIMIT
    lines = [
        "# Resultats de la comprovació del predictor de velocitat a CPU", "",
        f"Amplada de banda efectiva de la calibració: {predictions['bandwidth_gbs']:.1f} GB/s", "",
        "| Model | tg128 predit | tg128 mesurat | Error |", "|---|---:|---:|---:|", *rows, "",
        f"- Dins de ±{TOLERANCE:.0%}: {within} de {len(errors)}"
        f" (cal {PASS_COUNT} de {len(MODELS)})",
        f"- Error absolut mitjà: {mean_abs:.1%} (cal ≤ {MEAN_LIMIT:.0%})",
        f"- Biaix mitjà: {statistics.mean(errors):+.1%}" if errors else "- Biaix mitjà: -",
        f"- Deriva de la calibració (final contra inicial): {drift:+.1%}"
        f" (estable si ≤ ±{DRIFT_LIMIT:.0%})",
        f"- Veredicte: {'es valida' if passed else 'no es valida'}"
        + ("" if abs(drift) <= DRIFT_LIMIT else ", amb la màquina inestable"),
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--llama-dir", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, default=Path("C:/rec-models"))
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)

    file = args.folder / "prediccions.json"
    if not file.exists():
        start = calibrate(args, "calibracio")
        tg = start["speed"].get("tg128")
        if not tg:
            sys.exit("la calibració no ha donat tg128")
        bandwidth = start["bytes"] * tg
        models = {}
        for c in MODELS:
            size = hub_bytes(c)
            models[c.file] = {"repo": c.repo, "bytes": size, "tg128": bandwidth / size}
        predictions = {"written_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "calibration": {"file": CALIBRATION.file, "bytes": start["bytes"],
                                       "tg128": tg},
                       "bandwidth_gbs": bandwidth / 1e9, "models": models}
        file.write_text(json.dumps(predictions, indent=2), encoding="utf-8")
    predictions = json.loads(file.read_text(encoding="utf-8"))
    print(f"prediccions.json {sha256(file)}")

    for c in MODELS:
        out = args.folder / "mesures" / Path(c.file).stem
        if (out / "resultat.json").exists():
            continue
        result = run(c, args, out)
        print(f"{c.file}: predit {predictions['models'][c.file]['tg128']:.2f}, "
              f"mesurat {result['speed'].get('tg128')}")

    final = calibrate(args, "calibracio-final")
    text = report(args.folder, predictions, final)
    (args.folder / "resultats.md").write_text(text, encoding="utf-8")
    anonymize_tree(args.folder)
    print(text)


if __name__ == "__main__":
    main()
