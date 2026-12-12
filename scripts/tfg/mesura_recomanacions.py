"""Measure the candidates of one machine for docs/TFG/preregistre-recomanacions.md (section 4.3).

For each GGUF in validation/recomanacions-<date>/<machine>/candidats.csv, one at a time: download
it, check whether it works (llama-server, 8K context, 128 tokens, at least 1 GiB of RAM free and
the page file growing by no more than 512 MiB; with layers on the GPU, also 1 GiB of VRAM free
by llama.cpp's `projected` line; --context and --vram-margin-mib change those two for a later
check), run the short quality test with lm-evaluation-harness (30
minutes at most), measure its speed with llama-bench, then delete it. The optional `ngl` column
of candidats.csv gives the placement; without it everything runs on the CPU (machine C). The
optional `fit_target` column is the plan's `--fit-target`: with it, llama-server gets `-ngl -1`
and that target, as `jaull run` launches the plan.

    python scripts/tfg/mesura_recomanacions.py --folder <folder of the machine>
        --llama-dir <llama.cpp build> --lm-eval <lm_eval.exe> --models-dir <download folder>

Each candidate leaves mesures/<file stem>[-ngl<N>]/resultat.json; one that already has it is
skipped, so the run can stop and resume. Nothing here is scored: that is a separate step.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import psutil
from huggingface_hub import hf_hub_download

MIB = 2**20
CONTEXT = 8192
MARGIN_MIB = 1024
SWAP_GROWTH_MIB = 512
QUALITY_LIMIT_S = 30 * 60
PORT = 8091
PROMPT = "Write a short paragraph about the sea."
TASKS = {"N1": ("ifeval", 50), "N2": ("humaneval_instruct_win", 40)}
TASKS_DIR = Path(__file__).resolve().parent / "lm_eval_tasks"
USER_PATH = re.compile(r"([A-Za-z]:)(\\\\|\\|/)Users\2(?!<user>)[^\\/\"'\s]+")
PROJECTED = re.compile(r"projected to use (\d+) MiB of device memory vs\. (\d+) MiB")
SPLIT = re.compile(r"-00001-of-(\d{5})\.gguf$")


@dataclass
class Candidate:
    repo: str
    file: str
    ngl: int | None = None
    fit_target: int | None = None
    needs: set[str] = field(default_factory=set)
    origins: list[str] = field(default_factory=list)

    @property
    def folder_name(self) -> str:
        stem = Path(self.file).stem
        return stem if self.ngl is None else f"{stem}-ngl{self.ngl}"


def row_ngl(row: dict[str, str]) -> int | None:
    value = (row.get("ngl") or "").strip()
    return int(value) if value else None


def candidates(folder: Path) -> list[Candidate]:
    found: dict[tuple[str, str, int | None], Candidate] = {}
    with (folder / "candidats.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if not row["repo_gguf"]:
                continue
            ngl = row_ngl(row)
            target = (row.get("fit_target") or "").strip()
            item = found.setdefault((row["repo_gguf"], row["fitxer"], ngl),
                                    Candidate(row["repo_gguf"], row["fitxer"], ngl,
                                              int(target) if target else None))
            item.needs.add(row["necessitat"])
            item.origins.append(f"{row['necessitat']} {row['origen']} {row['posicio']}")
    return list(found.values())


def gpu_free_mib() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True, timeout=10).stdout
        return int(out.split()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


class RamWatch:
    """Samples free RAM, page file and, with `gpu`, free VRAM; kills `pid` below 1 GiB of RAM."""

    def __init__(self, pid: int | None = None, gpu: bool = False) -> None:
        self.pid, self.gpu, self.stop_event = pid, gpu, threading.Event()
        self.min_available = psutil.virtual_memory().available / MIB
        self.swap_start = self.swap_max = psutil.swap_memory().used / MIB
        self.min_vram_free = gpu_free_mib() if gpu else None
        self.killed = False
        self.thread = threading.Thread(target=self._run, daemon=True)

    def reset(self) -> None:
        """Start a new phase (each quality test): minimum and page file from now, kill re-armed."""
        self.min_available = psutil.virtual_memory().available / MIB
        self.swap_start = self.swap_max = psutil.swap_memory().used / MIB
        self.killed = False

    def phase(self) -> dict:
        return {"min_available_mib": round(self.min_available),
                "swap_growth_mib": round(self.swap_max - self.swap_start),
                "stopped_for_ram": self.killed}

    def _run(self) -> None:
        ticks = 0
        while not self.stop_event.wait(0.5):
            available = psutil.virtual_memory().available / MIB
            self.min_available = min(self.min_available, available)
            self.swap_max = max(self.swap_max, psutil.swap_memory().used / MIB)
            if available < MARGIN_MIB and self.pid is not None and not self.killed:
                self.killed = True
                kill(self.pid)
            ticks += 1
            if self.gpu and ticks % 4 == 0 and (free := gpu_free_mib()) is not None:
                self.min_vram_free = min(free, self.min_vram_free or free)

    def __enter__(self) -> RamWatch:
        self.thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop_event.set()
        self.thread.join()


def kill(pid: int) -> None:
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True, check=False)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(MIB), b""):
            digest.update(block)
    return digest.hexdigest()


def start_server(llama: Path, model: Path, gpu_args: list[str], log: Path,
                 context: int = CONTEXT) -> subprocess.Popen:
    # --cache-ram 0: the prompt cache (8 GiB of RAM by default) only fills up with the quality
    # test's unrelated prompts, until the 1 GiB guard stops a model that would otherwise run.
    command = [str(llama / "llama-server.exe"), "-m", str(model), "-c", str(context),
               *gpu_args, "-np", "1", "-lm", "none", "--jinja", "--reasoning-budget", "0",
               "--cache-ram", "0", "--host", "127.0.0.1", "--port", str(PORT)]
    handle = log.open("w", encoding="utf-8")
    return subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT)


def projected(log: Path) -> dict | None:
    """llama.cpp's own projection of device memory, read from the server log."""
    match = PROJECTED.search(log.read_text(encoding="utf-8", errors="replace"))
    if not match:
        return None
    used, free = int(match[1]), int(match[2])
    return {"used_mib": used, "free_mib": free, "margin_mib": free - used}


def wait_ready(server: subprocess.Popen, seconds: float = 600) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline and server.poll() is None:
        try:
            if httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=2).status_code == 200:
                return True
        except httpx.HTTPError:
            pass
        time.sleep(1)
    return False


def generate() -> int:
    reply = httpx.post(f"http://127.0.0.1:{PORT}/completion", timeout=600,
                       json={"prompt": PROMPT, "n_predict": 128, "temperature": 0})
    reply.raise_for_status()
    return int(reply.json().get("tokens_predicted", 0))


def parameters() -> int | None:
    """The model's parameter count as llama-server reads it from the GGUF."""
    try:
        data = httpx.get(f"http://127.0.0.1:{PORT}/v1/models", timeout=10).json()["data"]
        return int(data[0]["meta"]["n_params"])
    except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError):
        return None


def quality(lm_eval: Path, need: str, out: Path, code_task: str,
            restart: Callable[[], int | None]) -> dict:
    """One lm-eval test within 30 minutes in total; if the server dies, restart it and go on.

    The request cache keeps the answers already given, so a new attempt resumes where the
    previous one stopped. `restart` returns the dead server's exit code, or None if it was alive.
    """
    out.mkdir(parents=True, exist_ok=True)
    # A cache left by an interrupted run is not this test's: start empty (attempts below reuse it).
    for stale in out.glob("cache*.db"):
        stale.unlink()
    task, limit = TASKS[need]
    task = code_task if need == "N2" else task
    command = [str(lm_eval), "--model", "local-chat-completions", "--model_args",
               f"model=candidate,base_url=http://127.0.0.1:{PORT}/v1/chat/completions,"
               "num_concurrent=1,max_retries=3,tokenized_requests=False",
               "--tasks", task, "--limit", str(limit), "--apply_chat_template",
               "--gen_kwargs", "temperature=0,max_gen_toks=512",
               "--output_path", str(out), "--log_samples", "--use_cache", str(out / "cache"),
               "--include_path", str(TASKS_DIR)]
    # lm-eval prints its results table with "↑", which a cp1252 console cannot encode.
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    if need == "N2":
        command.append("--confirm_run_unsafe_code")
        env["HF_ALLOW_CODE_EVAL"] = "1"
    started = time.monotonic()
    result: dict = {"task": task, "limit": limit, "server_exit_codes": []}
    while True:
        left = QUALITY_LIMIT_S - (time.monotonic() - started)
        attempt = len(result["server_exit_codes"]) + 1
        try:
            if left <= 0:
                raise subprocess.TimeoutExpired(command, 0)
            run = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace",
                                 env=env, timeout=left, check=False)
        except subprocess.TimeoutExpired:
            return {**result, "within_limit": False, "timed_out": True,
                    "seconds": round(time.monotonic() - started, 1)}
        (out / f"lm_eval-{attempt}.log").write_text(anonymize(run.stdout + run.stderr),
                                                    encoding="utf-8")
        result |= {"returncode": run.returncode, "seconds": round(time.monotonic() - started, 1)}
        if run.returncode == 0:
            return {**result, "within_limit": True}
        exit_code = restart()
        if exit_code is None or attempt >= 3:
            return {**result, "within_limit": False}
        result["server_exit_codes"].append(exit_code)


def anonymize(text: str) -> str:
    """Replace the user name in any C:\\Users\\<name> path, also JSON-escaped or with slashes."""
    return USER_PATH.sub(r"\1\2Users\2<user>", text)


def anonymize_tree(folder: Path) -> None:
    for path in folder.rglob("*"):
        if path.suffix in {".json", ".jsonl", ".log"}:
            text = path.read_text(encoding="utf-8", errors="replace")
            if anonymize(text) != text:
                path.write_text(anonymize(text), encoding="utf-8")


def bench(llama: Path, model: Path, ngl: int, out: Path) -> dict:
    threads = psutil.cpu_count(logical=False) or 1
    command = [str(llama / "llama-bench.exe"), "-m", str(model), "-p", "512", "-n", "128",
               "-r", "3", "-ngl", str(ngl), "-b", "512", "-ub", "512", "-fa", "off",
               "-ctk", "f16", "-ctv", "f16", "-t", str(threads), "-o", "json"]
    run = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace",
                         check=False)
    (out / "llama-bench.json").write_text(run.stdout, encoding="utf-8")
    rows = json.loads(run.stdout) if run.returncode == 0 and run.stdout.strip() else []
    speeds = {("pp512" if r["n_prompt"] else "tg128"): r["avg_ts"] for r in rows}
    return {"returncode": run.returncode, **speeds}


def download(c: Candidate, models_dir: Path) -> list[Path]:
    """The GGUF, or every part of a split one (llama.cpp opens the rest from the first)."""
    split = SPLIT.search(c.file)
    names = [c.file] if not split else [
        f"{c.file[:split.start()]}-{i:05d}-of-{split[1]}.gguf" for i in range(1, int(split[1]) + 1)]
    return [Path(hf_hub_download(c.repo, name, local_dir=models_dir)) for name in names]


def measure(c: Candidate, args: argparse.Namespace, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    ngl = c.ngl or 0
    # Jaull writes -1 for "every layer"; llama-bench needs a number, so pass a large one.
    layers = 999 if ngl < 0 else ngl
    parts = download(c, args.models_dir)
    model = parts[0]
    result: dict = {"repo": c.repo, "file": c.file, "ngl": ngl, "origins": c.origins,
                    "bytes": sum(p.stat().st_size for p in parts), "sha256": sha256(model)}
    if len(parts) > 1:
        result["parts"] = [{"file": p.name, "bytes": p.stat().st_size, "sha256": sha256(p)}
                           for p in parts]
    available = psutil.virtual_memory().available / MIB
    result["available_before_mib"] = round(available)
    result["swap_before_mib"] = round(psutil.swap_memory().used / MIB)
    if available < args.min_free_gib * 1024:
        # The machine is not in the state the recommendation was made in: stop, do not score.
        raise SystemExit(f"Only {available:.0f} MiB of RAM available before {c.file}; the "
                         f"preregistration needs at least {args.min_free_gib} GiB. Close other "
                         "programs (browser, WSL) and run again: measured candidates are kept.")
    gpu = layers > 0
    if gpu:
        vram = gpu_free_mib()
        result["vram_free_before_mib"] = vram
        if args.min_vram_free_mib and (vram is None or vram < args.min_vram_free_mib):
            raise SystemExit(f"Only {vram} MiB of VRAM free before {c.file}; the tools saw "
                             f"{args.min_vram_free_mib} MiB. Close other programs and run again.")
    # The plan's own launch when it has a fit target (D134): llama.cpp fits every layer it can.
    gpu_args = (["-ngl", "-1", "--fit-target", str(c.fit_target)]
                if ngl < 0 and c.fit_target is not None else ["-ngl", str(layers)])
    result["server_gpu_args"] = gpu_args
    log = out / "server.log"
    server = start_server(args.llama_dir, model, gpu_args, log, args.context)
    works = False
    try:
        with RamWatch(server.pid, gpu=gpu) as watch:
            loaded = wait_ready(server)
            tokens = 0
            if loaded and not watch.killed:
                result["n_params"] = parameters()
                try:
                    tokens = generate()
                except httpx.HTTPError as error:
                    result["generate_error"] = str(error)
            device = projected(log) if gpu else None
            vram_ok = True
            if gpu:
                margin = device["margin_mib"] if device else watch.min_vram_free
                vram_ok = margin is not None and margin >= args.vram_margin_mib
            result["works_test"] = {
                "loaded": loaded, "tokens": tokens, "min_available_mib": round(watch.min_available),
                "swap_growth_mib": round(watch.swap_max - watch.swap_start),
                "stopped_for_ram": watch.killed, "projected": device,
                "min_vram_free_mib": watch.min_vram_free,
            }
            works = (loaded and tokens > 0 and not watch.killed and vram_ok
                     and watch.min_available >= MARGIN_MIB
                     and watch.swap_max - watch.swap_start <= SWAP_GROWTH_MIB)
            result["works"] = works
            restarts = 0

            def restart() -> int | None:
                nonlocal server, restarts
                if server.poll() is None or watch.killed:
                    # Alive, or stopped by the RAM guard: the test ends there.
                    return None
                exit_code, restarts = server.returncode, restarts + 1
                server = start_server(args.llama_dir, model, gpu_args,
                                      out / f"server-restart-{restarts}.log", args.context)
                watch.pid = server.pid
                wait_ready(server)
                return exit_code

            if works:
                result["quality"] = {}
                for need in sorted(c.needs):
                    watch.reset()
                    restart()
                    folder = out / f"quality-{need}"
                    test = quality(args.lm_eval, need, folder, args.code_task, restart)
                    result["quality"][need] = {**test, "ram": watch.phase()}
    finally:
        if server.poll() is None:
            kill(server.pid)
            server.wait(timeout=10)
    if works:
        result["speed"] = bench(args.llama_dir, model, layers, out)
    if not args.keep_models:
        for part in parts:
            part.unlink()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--llama-dir", type=Path, required=True)
    parser.add_argument("--lm-eval", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--keep-models", action="store_true")
    parser.add_argument("--code-task", default="humaneval_instruct_win",
                        help="humaneval_instruct where code_eval runs (not on Windows)")
    parser.add_argument("--min-free-gib", type=float, default=7.3,
                        help="RAM the tools saw when recommending (machine C: 7.34 GiB)")
    parser.add_argument("--context", type=int, default=CONTEXT,
                        help="context of every run (the campaign: 8192)")
    parser.add_argument("--vram-margin-mib", type=int, default=MARGIN_MIB,
                        help="VRAM that llama.cpp must project as left free (the campaign: 1024; "
                        "D134's criterion: 0, projected <= free)")
    parser.add_argument("--min-vram-free-mib", type=int, default=0,
                        help="VRAM the tools saw when recommending (machines A and B)")
    args = parser.parse_args()
    for c in candidates(args.folder):
        out = args.folder / "mesures" / c.folder_name
        if (out / "resultat.json").exists():
            print(f"skip {c.file} (already measured)")
            continue
        print(f"== {c.file} -ngl {c.ngl or 0}  ({', '.join(c.origins)})", flush=True)
        result = measure(c, args, out)
        result["measured_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        (out / "resultat.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        anonymize_tree(out)
        print(f"   works={result['works']} speed={result.get('speed')} "
              f"quality={result.get('quality')}", flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
