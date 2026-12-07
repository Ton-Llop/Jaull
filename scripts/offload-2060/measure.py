"""One llama-server run, or one llama-bench, for a case of the RTX 2060 offload campaign.

Run on native Windows from the repository root, with nothing else on the GPU:

    uv run --locked python scripts/offload-2060/measure.py run O1 26 --out <dir>
    uv run --locked python scripts/offload-2060/measure.py run O1 29 --fill --out <dir>
    uv run --locked python scripts/offload-2060/measure.py bench O1 26 --out <dir>

`run` starts llama-server with `-lv 4 -np 1`, the case context and `-ngl N` (plus any `--extra`
arguments), samples VRAM with nvidia-smi and RAM with psutil every second, waits for /health,
sends a 32-token completion (or, with --fill, a prompt of about 90 % of the context minus 512
tokens and 512 generated tokens with ignore_eos), then stops the server. It writes server.log,
vram.csv, ram.csv and summary.json in <out>/<case>-ngl<N>[-fill]/.

`bench` runs `llama-bench -p 512 -n 128 -r 3 -o json` with that -ngl and writes the JSON.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import psutil

RUNTIME = Path(os.environ["LOCALAPPDATA"]) / "jaull/runtimes/llama.cpp/b11889-windows-x86_64-cuda"
MODELS = Path(os.environ["LOCALAPPDATA"]) / "jaull/models"
PORT = 18080
MiB = 2**20
RAM_STOP_MIB = 1024  # preregistered safety stop
FILES = {
    "Qwen/Qwen2.5-3B-Instruct-GGUF":
        "Qwen/Qwen2.5-3B-Instruct-GGUF/qwen2.5-3b-instruct-q4_k_m.gguf",
    "bartowski/Qwen2.5-7B-Instruct-GGUF":
        "bartowski/Qwen2.5-7B-Instruct-GGUF/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
    "bartowski/Qwen2.5-14B-Instruct-GGUF":
        "bartowski/Qwen2.5-14B-Instruct-GGUF/Qwen2.5-14B-Instruct-Q4_K_M.gguf",
}

parser = argparse.ArgumentParser()
parser.add_argument("mode", choices=["run", "bench"])
parser.add_argument("case")
parser.add_argument("ngl")
parser.add_argument("--out", required=True)
parser.add_argument("--fill", action="store_true")
parser.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                    help="extra llama-server arguments, taken verbatim (must be last)")
parser.add_argument("--load-timeout", type=int, default=600)
parser.add_argument("--cases", default="scripts/offload-2060/cases.csv")
args = parser.parse_args()

cases = {row["id"]: row for row in csv.DictReader(
    Path(args.cases).read_text(encoding="utf-8").splitlines())}
case = cases[args.case]
ctx = int(case["ctx"])
if case["repo"] in FILES:
    model = MODELS / FILES[case["repo"]]
else:  # the one GGUF of that quantization Jaull downloaded for the repository
    found = [f for f in (MODELS / case["repo"]).glob("*.gguf")
             if case["quant"].lower() in f.name.lower() and "mmproj" not in f.name.lower()]
    if len(found) != 1:
        raise SystemExit(f"{case['repo']} {case['quant']}: {len(found)} GGUF files")
    model = found[0]


def gpu_free_mib() -> int:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True).stdout
    return int(out.strip())


def anonymize(text: str) -> str:
    # llama-bench's JSON escapes the backslashes, so the profile path appears in both forms.
    profile = os.environ["USERPROFILE"]
    text = text.replace(profile.replace("\\", "\\\\"), r"C:\\Users\\<user>")
    return text.replace(profile, r"C:\Users\<user>")


if args.mode == "bench":
    out = Path(args.out) / f"{args.case}-ngl{args.ngl}-bench"
    out.mkdir(parents=True, exist_ok=True)
    cmd = [str(RUNTIME / "llama-bench.exe"), "-m", str(model), "-ngl", args.ngl,
           "-p", "512", "-n", "128", "-r", "3", "-o", "json"]
    free_before = gpu_free_mib()
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    (out / "bench.json").write_text(anonymize(proc.stdout), encoding="utf-8")
    (out / "bench.stderr.log").write_text(anonymize(proc.stderr), encoding="utf-8")
    rows = []
    try:
        for r in json.loads(proc.stdout):
            rows.append({"test": f"pp{r['n_prompt']}" if r["n_prompt"] else f"tg{r['n_gen']}",
                         "avg_ts": r["avg_ts"], "stddev_ts": r["stddev_ts"],
                         "samples_ts": r.get("samples_ts")})
    except (json.JSONDecodeError, KeyError, TypeError):
        pass
    summary = {"case": args.case, "ngl": args.ngl, "argv": anonymize(" ".join(cmd)),
               "exit_code": proc.returncode, "free_vram_before_mib": free_before, "results": rows}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    raise SystemExit(0)

name = (f"{args.case}-ngl{args.ngl}" + ("-fill" if args.fill else "")
        + ("-serve" if args.extra else ""))
out = Path(args.out) / name
out.mkdir(parents=True, exist_ok=True)
argv = [str(RUNTIME / "llama-server.exe"), "--model", str(model), "--ctx-size", str(ctx),
        "--n-gpu-layers", args.ngl, "-np", "1", "-lv", "4",
        "--host", "127.0.0.1", "--port", str(PORT), *args.extra]
summary: dict[str, object] = {"case": args.case, "ngl": args.ngl, "ctx": ctx, "fill": args.fill,
                              "argv": anonymize(" ".join(argv))}
t0 = time.monotonic()
timeline: list[str] = []


def mark(event: str) -> None:
    line = f"{time.monotonic() - t0:7.1f}s {event}"
    timeline.append(line)
    print(line, flush=True)


summary["free_vram_before_mib"] = gpu_free_mib()
summary["available_ram_before_mib"] = psutil.virtual_memory().available // MiB
smi = subprocess.Popen(
    ["nvidia-smi", "--query-gpu=timestamp,memory.used,memory.free",
     "--format=csv,noheader,nounits", "-lms", "1000"],
    stdout=(out / "vram.csv").open("w", encoding="utf-8"))
log = (out / "server.raw.log").open("w", encoding="utf-8", errors="replace")
server = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT)
mark("server started")
stopped_for_ram = threading.Event()
done = threading.Event()
ram_rows: list[tuple[float, int, int]] = []


def sample_ram() -> None:
    proc = psutil.Process(server.pid)
    while not done.wait(1.0):
        try:
            private = proc.memory_info().private // MiB
        except psutil.Error:
            private = -1
        available = psutil.virtual_memory().available // MiB
        ram_rows.append((round(time.monotonic() - t0, 1), available, private))
        if available < RAM_STOP_MIB:
            stopped_for_ram.set()
            server.kill()
            return


sampler = threading.Thread(target=sample_ram, daemon=True)
sampler.start()


def post(path: str, body: dict[str, object], timeout: float) -> dict[str, object]:
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


healthy = False
while time.monotonic() - t0 < args.load_timeout and server.poll() is None:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as resp:
            healthy = json.loads(resp.read()).get("status") == "ok"
    except (urllib.error.URLError, OSError, ValueError):
        pass
    if healthy:
        break
    time.sleep(1)
summary["healthy"] = healthy
summary["exit_code_during_load"] = server.poll()
if healthy:
    mark("health ok")
    time.sleep(2)
    summary["free_vram_after_load_mib"] = gpu_free_mib()
    try:
        summary["private_mib_after_load"] = psutil.Process(server.pid).memory_info().private // MiB
    except psutil.Error:
        summary["private_mib_after_load"] = None
    summary["available_ram_after_load_mib"] = psutil.virtual_memory().available // MiB
    if args.fill:
        base = ("The quick brown fox jumps over the lazy dog while the committee reviews the "
                "quarterly report on regional water usage and storage capacity. ")
        per = len(post("/tokenize", {"content": base}, 30)["tokens"])  # type: ignore[arg-type]
        target = round(0.9 * ctx) - 512
        body = {"prompt": base * (target // per), "n_predict": 512, "temperature": 0,
                "ignore_eos": True, "cache_prompt": False}
    else:
        body = {"prompt": "Write a short paragraph about rivers.", "n_predict": 32,
                "temperature": 0}
    mark("request sent")
    try:
        reply = post("/completion", body, 3600)
        timings = reply.get("timings", {})
        summary["request_ok"] = True
        summary["tokens_predicted"] = reply.get("tokens_predicted")
        summary["tokens_evaluated"] = reply.get("tokens_evaluated")
        summary["timings"] = timings
        mark(f"request done: {reply.get('tokens_evaluated')} prompt, "
             f"{reply.get('tokens_predicted')} generated")
    except (urllib.error.URLError, OSError, ValueError) as exc:
        summary["request_ok"] = False
        summary["request_error"] = repr(exc)
        mark(f"request failed: {exc!r}")
    summary["alive_after_request"] = server.poll() is None
    summary["min_free_vram_after_request_mib"] = gpu_free_mib()
else:
    mark("never healthy")

done.set()
if server.poll() is None:
    server.terminate()
    try:
        server.wait(30)
    except subprocess.TimeoutExpired:
        server.kill()
summary["final_exit_code"] = server.wait()
summary["stopped_for_ram"] = stopped_for_ram.is_set()
time.sleep(1)
smi.terminate()
log.close()
mark("server stopped")

text = anonymize((out / "server.raw.log").read_text(encoding="utf-8", errors="replace"))
(out / "server.log").write_text(text, encoding="utf-8")
(out / "server.raw.log").unlink()
offloaded = re.search(r"offloaded (\d+)/(\d+) layers to GPU", text)
summary["offloaded"] = f"{offloaded[1]}/{offloaded[2]}" if offloaded else None
summary["memory_lines"] = [line.strip() for line in text.splitlines() if re.search(
    r"model buffer size|KV buffer size|compute buffer size|projected to use|memory breakdown"
    r"|\|\s+-\s+(CUDA0|Host)|out of memory|failed to allocate", line)]
with (out / "ram.csv").open("w", newline="", encoding="utf-8") as fh:
    writer = csv.writer(fh)
    writer.writerow(["t_s", "available_mib", "server_private_mib"])
    writer.writerows(ram_rows)
summary["min_available_ram_mib"] = min((r[1] for r in ram_rows), default=None)
summary["max_server_private_mib"] = max((r[2] for r in ram_rows), default=None)
vram_used = []
for line in (out / "vram.csv").read_text(encoding="utf-8").splitlines():
    parts = [p.strip() for p in line.split(",")]
    if len(parts) == 3 and parts[1].isdigit():
        vram_used.append((int(parts[1]), int(parts[2])))
summary["max_vram_used_mib"] = max((u for u, _ in vram_used), default=None)
summary["min_vram_free_mib"] = min((f for _, f in vram_used), default=None)
summary["timeline"] = timeline
(out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in summary.items() if k not in ("memory_lines", "timeline")},
                 indent=2))
