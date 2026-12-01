# Jaull

**Find out which local AI models your PC can actually run, and why.**

[![CI](https://github.com/Ton-Llop/Jaull/actions/workflows/ci.yml/badge.svg)](https://github.com/Ton-Llop/Jaull/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/Ton-Llop/Jaull/graph/badge.svg)](https://codecov.io/gh/Ton-Llop/Jaull)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

[Website](https://jaull.tech) · [Windows desktop app](#windows-desktop-app) ·
[Terminal quick start](#terminal-interface) ·
[Serve a model](#serve-a-model-for-your-team) ·
[What each button does](#what-each-button-does) · [Project status](STATUS.md)

![The Windows desktop app: scan the PC, search, pick a model, download it and chat](docs/assets/desktop-demo.gif)

*The Windows desktop app on a PC with an AMD integrated GPU, from the home screen to a running
chat. Waits are sped up; the line under the answer is the real speed (7.9 tokens per second).*

Running a language model on your own computer means picking a model, a quantization and a
runtime that fit in your memory. Most people find out the hard way, by downloading a model
that doesn't fit or that crawls because half of it ended up in RAM. Jaull does that homework
for you. It checks your CPU, RAM and GPU, asks a few plain questions (what you want it for,
which language, whether speed or quality matters more) and shows up to five models that fit,
with the exact file to get and the reason it picked each one.

You don't need to know what GGUF, Q4_K_M or a KV cache is. If you do, every number is still
there, and each one says whether it was measured or estimated.

On Windows, the desktop app can search for models, open a local chat or set up an
OpenAI-compatible server. The terminal interface and CLI also run on Linux and WSL2 and
include benchmarks and quality evaluation.

![Jaull results screen from a real search on an RTX 2060](docs/assets/tui-results-rtx2060.svg)

*A real search on an older desktop (Ryzen 5 3600, 7.7 GiB RAM, RTX 2060 6 GiB, WSL2):
English general chat, Balanced priority, commercial use required. Five plans, each with its
memory fit, runtime and file format.*

## Jaull in one picture

```mermaid
flowchart LR
    subgraph predict["1. Predict (nothing is downloaded)"]
        A["Scan<br/>CPU, RAM, GPU"] --> B["Ask<br/>what for, speed or quality"] --> C["Recommend<br/>the exact file, and why"]
    end
    subgraph verify["2. Check it on your PC"]
        D["Run<br/>and verify the file"] --> E["Benchmark<br/>speed and quality"]
    end
    subgraph share["3. Share it"]
        F["Serve<br/>for the people who need it"]
    end
    C --> D
    E --> F
```

Recommendations only read small metadata files. A model is downloaded when you press Run,
Validate, Benchmark or Start server, and in the TUI each download asks first.

## What do you want to do?

| You want to | Use | How |
|---|---|---|
| Know which models fit your machine | Guided analysis | `uv run jaull ui` |
| Check one model before downloading it | Estimate | `uv run jaull estimate <repo>` |
| See how fast it really is here | Run, Validate, Benchmark | buttons on the results screen |
| Leave a model running for your team | Set up a local server | `uv run jaull serve start <repo> --users 4 --lan` |
| Find out why something does not work | Doctor | `uv run jaull doctor` |

Measurements taken on your PC can reorder the list. An estimate never passes for a
measurement, and no language model writes the ranking or the explanations: they come from
explicit, tested rules.

## Where it runs

| Hardware | State |
|---|---|
| NVIDIA GPU (CUDA) | Tested on an RTX 2060 and an RTX 4060 |
| Intel Arc GPU (Vulkan) | Tested on an Arc Pro B60. Use native Windows: under WSL2 the same card was 4 to 18 times slower and one model crashed |
| CPU only | Tested on a laptop |
| AMD (HIP, Vulkan) and Apple Silicon | Untested. A report from one of them helps a lot, see [Contributing](#contributing) |

CLI and terminal interface: Linux, Windows and WSL2. Native desktop app: Windows.

## Quick start

### Windows desktop app

Jaull Desktop is a Rust/Slint window over the same Python engine. It detects hardware, guides
the search, shows estimated RAM and VRAM separately when applicable, and lets you start a
model for chat or serve it over an OpenAI-compatible API. It also includes Scan, Inspect,
Estimate, Doctor and storage cleanup. It idles at about 10 MiB and runs Jaull only while it
works. See the [desktop guide](desktop/README.md).

Install it from PowerShell or the Command Prompt, for your user and without administrator rights:

```powershell
powershell -ExecutionPolicy Bypass -c "irm https://raw.githubusercontent.com/Ton-Llop/Jaull/master/install.ps1 -OutFile ([IO.Path]::GetTempPath() + 'jaull-install.ps1'); & ([IO.Path]::GetTempPath() + 'jaull-install.ps1')"
```

It saves [`install.ps1`](install.ps1) to your temporary folder and runs it (piping it into
`iex` failed on some PCs). The script downloads the latest `Jaull-Setup.exe` from
[GitHub Releases](https://github.com/Ton-Llop/Jaull/releases/latest), checks it against the
release's `SHA256SUMS.txt` and runs it silently. You can also download the installer from
Releases and double-click it. It bundles Python and Jaull, so the PC needs nothing else, and
adds a Start menu entry (and, if you want, a desktop shortcut). It goes to
`%LOCALAPPDATA%\Programs\Jaull` and uninstalls from Windows Settings. It is unsigned, so
SmartScreen may warn when you run it by hand ("More info" > "Run anyway"). llama.cpp is not
bundled; the app offers **Install llama.cpp** when it is needed.

Releases are built by the [release workflow](.github/workflows/release.yml) from a `v*` tag; the
first one with the installer is `v0.2.0`. To build it yourself, or to run the app from this
repository, you need [uv](https://docs.astral.sh/uv/), [Rust](https://rustup.rs/) (MSVC) with
the Visual Studio C++ Build Tools, and for the installer Inno Setup 6
(`winget install JRSoftware.InnoSetup`):

```powershell
uv sync --locked
cd desktop
cargo run --locked --release                                         # run it from the repository
cd ..
powershell -ExecutionPolicy Bypass -File desktop\installer\build.ps1  # or build the installer
```

### Terminal interface

You need Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Ton-Llop/Jaull.git
cd Jaull
uv sync --locked
uv run jaull ui
```

The app opens on a menu. **Guided analysis** scans your hardware, asks the questions and
shows the recommendations. **Set up a local server** walks you through serving a model.
**Advanced tools** has the individual tools.

To run models you also need llama.cpp. If you don't have it, Jaull can install the official
build for you (it checks the SHA-256 of the download):

```bash
uv run jaull runtime install --backend vulkan   # or cuda, or cpu
```

If something doesn't work, `uv run jaull doctor` tells you what is missing for each action.

### Serve a model for your team

Jaull can also leave the model running for the people who need it. The **Set up a local
server** screen does it step by step and shows the largest context your machine can serve
for the model you pick:

![Set up a local server, right after starting it](docs/assets/tui-setup.svg)

From the command line:

```bash
uv run jaull serve start <repo-id-or-url> -q Q4_K_M --users 4 --context 32768 --lan
uv run jaull serve status
uv run jaull serve stop
```

When you press Start, Jaull does this, in order:

| | What happens |
|---|---|
| 1 | Installs the llama.cpp build it was tested with, after checking its SHA-256. |
| 2 | Sizes the server for the people who will use it at once, and the context each one gets. |
| 3 | Starts `llama-server` locked down: this PC only unless you share it, a random API key kept off the command line, HTTPS when shared. |
| 4 | Waits until the server answers, then prints the address and the API key (shown once). |
| 5 | If [opencode](https://opencode.ai) is installed, adds the server to its config. Your other providers stay as they were and a backup is kept. |

The server speaks the OpenAI API, so any client that lets you set a base URL can use it.
Jaull never touches your firewall: with `--lan` it prints the rule an administrator can run.
With HTTPS the certificate is self-signed, so each client has to be told to trust it
(`jaull serve cert` makes it, and [docs/cli.md](docs/cli.md#serve--a-model-as-a-local-openai-compatible-server)
explains the WSL case).

On native Windows, Serve defaults to direct I/O (`-lm dio`) when the model fits entirely
on the GPU, and to loading without memory mapping (`-lm none`) on CPU. The dedicated Intel
GPU path also sets a 45-second idle sleep threshold. These defaults address RAM pressure
observed during loading or idle use; they are not a guarantee against running out of RAM.

`serve start` requires the whole model to fit on the selected GPU or in CPU RAM.
Some recommendations can run with partial GPU offload, but that does not make them
eligible for Serve.

How many people can use it at once? One run on the B60 with the Qwen3.6 35B A3B
(`UD-IQ4_XS`), 8 slots sharing a 192K context pool:

| People at once | Speed for each | Total speed | First token |
|---:|---:|---:|---:|
| 1 | 62.5 tok/s | 53.5 tok/s | 0.6 s |
| 4 | 33.2 tok/s | 104.1 tok/s | 2.1 s |
| 8 | 19.4 tok/s | 116.9 tok/s | 4.5 s |
| 16 (8 waiting) | 19.4 tok/s | 118.5 tok/s | 12.0 s |

Medians of 3 rounds with prompts of about 650 words and 256-token answers, on 2026-11-13,
with a server started by hand using the configuration Jaull now proposes. It holds for that
model, that build and that workload, not for any machine. Details and the memory checks are
in [docs/TFG/concurrencia-b60.md](docs/TFG/concurrencia-b60.md).

Setup probes the selected `llama-server` itself, then checks its SHA-256 and device
binding again before starting. A changed binary or device requires preparing the server
again. A live process is only shown as ready when its health check succeeds.
Generated start scripts launch directly; use `jaull serve start` to repeat these checks.

### Full setup

For quality evaluation you also need Docker. `make setup` prepares everything at once:

```bash
make setup
```

`make setup` requires **GNU Make**, `uv`, and a running Docker daemon. It runs
`uv sync --locked`, then builds the pinned evaluator with the existing Dockerfile as
`jaull-quality-eval:gguf-v1`. It never downloads model weights or evaluation datasets,
nor starts an evaluation or benchmark. The image build downloads pinned software and
tokenizer resources required by the existing evaluator.

Docker is optional for discovery, Run and speed benchmarks: use `make sync` for Python
only, or `make docker-build` for the evaluator only. The manual equivalents remain:

```bash
uv sync --locked
docker build --platform linux/amd64 --tag jaull-quality-eval:gguf-v1 pilot/quality_eval
```

The targets use a POSIX shell. Native Windows needs GNU Make plus Git Bash/MSYS2;
WSL2 is an alternative. Quality
execution currently requires Linux/WSL and Docker; native Windows can still run Jaull's
other workflows. `make help` lists targets. A compatible **host** `llama-server` is a
separate prerequisite: the evaluator image does not provide or install it.

`uv sync` creates the virtual environment and installs the runtime dependencies plus the
`dev` dependency group. Pass `--no-dev` if you only want the runtime dependencies.

Optional but useful:

- an NVIDIA driver + NVML for VRAM detection (everything degrades cleanly without it);
- `vulkaninfo` for non-NVIDIA accelerator and backend detection;
- a local `llama.cpp` build (`llama-cli`, `llama-bench`) for GGUF execution and benchmarks;
- `HF_TOKEN` in the environment for gated or private repositories.

```bash
uv run jaull                             # opens the TUI when run in a terminal
uv run jaull scan                        # local hardware and compute backends
uv run jaull doctor                      # environment, runtime and readiness checks
uv run jaull inspect <repo-id-or-url>    # analyse a model repository
uv run jaull estimate <repo-id-or-url>   # memory footprint + compatibility
uv run jaull run --model <repo> --prompt "Hello"   # download, verify and execute a GGUF
```

Full option reference: [docs/cli.md](docs/cli.md).

## What a recommendation looks like

One recommendation from an earlier search on the same machine, shortened from the exported
report. It shows what a plan looks like once it has measurements of its own:

```text
2. Qwen/Qwen2.5-0.5B-Instruct-GGUF — Safer option
   Q5_K_M · llama.cpp on CUDA · fits comfortably (1.74 GiB) · apache-2.0, commercial use OK
   llama-server --model Qwen2.5-0.5B-Instruct-GGUF.Q5_K_M.gguf --ctx-size 4096 --n-gpu-layers -1

   Why this position: placement confirmed · strong fit for chat · strong runnability ·
                      weak capability (a 0.5B model) · lots of memory headroom
   Measured on this machine, this exact file:
     IFEval, 541 prompts      25.9 % (140/541)
     tg128 generation speed   median 246.1 tok/s over 6 calls (observed 218.6–271.7)
   Measured evidence did not change its position (#2 → #2).
   Warning: confidence is low; runtime overhead is a documented heuristic, not a measurement.
```

---

## How Jaull works

Jaull is an explainable local-AI qualification toolkit. It reads your machine, selects
candidate language models, resolves the exact artifact you would actually run, verifies it,
checks whether a local runtime and compute backend can execute it, runs it, benchmarks it,
and compares what it predicted against what really happened.

The question it is built around:

> **Can this exact model, artifact, runtime and configuration satisfy the workload we want
> to run on this infrastructure?**

A recommendation is only the beginning of that answer. Everything after it — the artifact,
the revision, the runtime, the backend, the execution, the measurement — is what turns a
plausible suggestion into a decision you can defend.

```text
predict → acquire → verify → execute → benchmark → compare → qualify → deploy
```

Jaull implements `predict → compare` today. `qualify` and `deploy` are the direction the
project is heading in; see [Where Jaull is going](#where-jaull-is-going) for what is real
and what is not.

Jaull is an active open-source engineering project developed as an undergraduate
end-of-degree project (TFG) on local-AI infrastructure. It is usable, it is tested, and it
is not finished.

---

## What Jaull can do today

Everything in this section exists in the code and is covered by the test suite.

**Hardware and backends.** Detects OS, CPU, RAM and storage; NVIDIA GPUs with VRAM and
driver versions through NVML; and non-NVIDIA adapters through a `vulkaninfo` probe that
records per-backend availability (CUDA / Vulkan / HIP / CPU) and flags software renderers
such as llvmpipe instead of treating them as usable accelerators. On Linux, a discrete
Vulkan device can additionally obtain physical and, when the driver exposes it, available
VRAM from DRM sysfs. Discrete Intel/AMD devices can also use unambiguously matched Vulkan
heaps and, when exposed, the driver's allocation budget; that budget is not free VRAM.
Native Windows Vulkan execution and Serve were tested on the Arc Pro B60. Those tests
compare specific runtime allocations against estimates; they do not validate general
Vulkan heap or budget reporting. Execution still requires a compatible local binary,
verified separately through `--list-devices`.

**Model inspection.** Normalises any Hugging Face URL form to a `repo_id`, classifies the
repository (`transformers` / `gguf` / `diffusers` / `onnx` / `adapter` / `unknown`) and
reports files, GGUF quantization variants and configuration — downloading only small
metadata files, never weights.

**Explainable memory estimation.** Weights, KV cache, runtime overhead, device reserve and
safety margin are estimated separately, each row carrying its provenance (`exact`,
`metadata`, `derived`, `assumed`, `unknown`) and a confidence reduced by the weakest link.
For GGUF repositories without a `config.json`, the base model is resolved from card
metadata and the GGUF header is read over HTTP Range (≤ 8 MiB, streamed and abandoned once
the header is in hand) instead of downloading the file.
→ [docs/estimation.md](docs/estimation.md)

**Guided requirements and recommendation.** Six or seven plain-language questions, depending
on whether the document-context question applies — no model names, quantizations or dtypes —
become a `UserRequirements` object that records every assumption it made. Discovery queries
the Hub API, deduplicates and filters candidates, then shortlists
them for deep inspection using a coarse hardware placement hint, so GPU-resident, offload and
CPU-RAM candidates all stay in play instead of one size class taking every slot.

Ranking then runs over **execution plans**, not repositories, and produces no global score:
each plan is assessed on separate axes — task suitability, capability, hardware feasibility,
technical executability and confidence — and ordered by a lexicographic key whose axis
order is chosen by the user's priority. Measurements stored on this machine can then
reorder comparable plans (see [Measured evidence](#measured-evidence-quality-fastest-balanced)).
Hard incompatibilities remove a plan outright; a diversifier then keeps one slot per
logical model. Every reason and
warning is generated by explicit rules. **No language model is involved in ranking or in
writing the explanations.**

The wizard records model task and workload mode separately. Optional workload SLOs are
requested objectives; benchmark measurements remain separate observations.

The ranking is also **independent of what happens to be installed**: a missing `llama-cli`
changes readiness, not the Top 5, and that invariant is pinned by a test.
Before choosing the primary path, Search evaluates a bounded set of precision and GGUF
variants with their own memory estimates. If the inspected pool has no technically viable
path for a model, it can look for a GGUF with explicitly declared lineage (at most three
targeted queries and six extra repository inspections across the search). A CPU configuration
that needs Jaull's unsupported quantized Transformers loading path cannot displace a viable
confirmed GGUF. Remaining paths and their limitations stay available in Paths; discovery
does not download weights or run inference.
→ [docs/recommendation.md](docs/recommendation.md)

**Execution plans.** A recommendation is resolved into a logical model identity, the
artifact variants that represent it (GGUF quantizations, safetensors precisions) and the
concrete execution plans built from those variants — each with its runtime, backend
selection, readiness and memory prediction.

**Artifact resolution, download and verification.** Resolves a repository plus quantization
to a single-file GGUF artifact at a concrete revision, downloads it into a per-user
artifact store with path-traversal protection, and verifies file size and SHA-256 against a
sidecar (with optional full re-hashing). A known expected digest must match the
downloaded file and cannot be replaced by a conflicting local sidecar.

**Runtime and backend readiness.** Discovers local `llama.cpp` builds (explicit path,
registry, PATH, conventional build directories) and the PyTorch/Transformers environment,
probes which backends each one actually exposes, selects a compute backend for the detected
hardware, and produces an `ExecutionReadiness` preflight decision before anything is run.

**Real execution.** `jaull run` executes single-file GGUF artifacts through `llama-cli`.
When its capability probe confirms a non-CPU device, the prepared launch pins the
runtime to the reported device identifier (for example `Vulkan0` or `HIP0`) instead of
guessing from the host GPU name. The TUI additionally executes Transformers repositories
through an isolated Python worker.
Every execution produces an `ExecutionObservation` — success, duration, exit status, peak
sampled process RSS and, when NVML can attribute it to the PID, peak process VRAM — kept
strictly separate from the prediction.

**Persisted experiments.** A validation run is stored as an immutable `ExperimentRecord`
(one JSON file per experiment, with a schema version) linking the hardware profile, the
artifact, the runtime, the prediction, the preflight, the observation and the comparison.
A failed execution is still a valid experiment: failures are evidence too.

**Benchmark evidence.** llama.cpp benchmarks run through `llama-bench` under the frozen
`llama_bench_v2` protocol (pp512 prefill and tg128 generation, 5 repetitions, `-fa off`,
`-b 512 -ub 512`, f16 KV cache, threads = physical cores, the plan's own offload and device);
older `llama_bench_v1` records stay readable as references only;
Transformers benchmarks run through an isolated worker; PyTorch ROCm is represented by its
normal `cuda` device namespace and is accepted only when the runtime probe confirms HIP.
The current Transformers methodology is `transformers_isolated_inference_v3`: GPU
timings synchronize device work, and steady-state decode excludes the initial prefill.
The worker also reports model load time and time to first token. Historical v2 records
remain readable but are not current recommendation performance evidence.
Results are persisted as `BenchmarkRecord` JSON files, and
benchmarks of the same logical model can be compared as complete execution plans rather
than as disembodied numbers. Failed runs retain diagnostics but do not replace earlier
successful performance evidence.

**Optional quality diagnostics.** `jaull quality run` explicitly invokes the pinned
local GGUF/container pilot, evaluates artifacts sequentially and saves completed,
HTTP-validated records. `jaull quality compare` compares stored per-task metrics
offline and withholds comparisons when protocols differ. Execution currently needs
a trusted Jaull checkout, exact verified local GGUFs, the pinned runtime/dataset and an already-built
evaluator image; it performs no model downloads or automatic builds. Results are limited
diagnostics, not a general-quality score. A complete audited IFEval run of a plan's exact
GGUF is what the Quality and Balanced priorities may use to reorder plans (below).
The TUI exposes the same opt-in pilot, with automatic evaluator setup, in
**Results → Evaluate candidates**, **Paths → Evaluation** and **Advanced tools →
Evaluate local GGUF quality**; see [What each button does](#what-each-button-does).
→ [CLI quality pilot](docs/quality-evaluation-pilot.md#running-it)

<a id="measured-evidence-quality-fastest-balanced"></a>
**Measured evidence (Quality, Fastest, Balanced).** After the base order, stored
measurements may reorder plans, under strict limits:

| Priority | Measurement it reads | How it reorders |
|---|---|---|
| Best quality | IFEval score of the plan's exact GGUF | higher score first |
| Fast responses | median `llama_bench_v2` tg128 of at least 3 calls of the plan's own configuration | faster first, only when the observed ranges do not overlap |
| Balanced | both of the above | first when no axis is clearly worse and one is clearly better; overlapping speed lets clearly better quality decide; a real trade-off never moves |
| Lowest memory | — | no measured policy |

A measurement only counts when it *applies* to the plan: same file bytes (SHA-256), same
machine, same GPU driver/CUDA, same device and offload, same protocol. Measured plans can
only swap places with each other inside one comparable group of otherwise-equal plans
(fit, constraints, suitability, license, language); every other plan keeps its position.
With no applicable measurement the order is exactly the base order. Reports show the
policy as a separate stage (`quality_policy`, `speed_policy`, `balanced_policy`) with the
positions before and after. → [docs/recommendation.md](docs/recommendation.md)

**Prediction vs observation.** `compare_prediction` puts a `MemoryEstimate` next to an
`ExecutionObservation` and reports the signed error under a single convention
(`measured − predicted`), plus whether the compatibility verdict was a correct
success/failure or a false positive/negative. Where the methodology does not support a
comparison — VRAM attribution, or RAM under GPU offload — it says so explicitly instead of
inventing a number.
→ [docs/evidence.md](docs/evidence.md)

**Two front-ends over the same services.** A Typer CLI with stable `--json` output, and a
Textual TUI that shows the equivalent CLI command for what it just did. Both go through the
same `AdvisorService`; neither contains business logic.

---

## The workflow in the terminal

The TUI opens on a menu: the guided analysis, the local server setup, the individual tools
and a screen to free disk space:

![Welcome screen with guided and advanced entry points](docs/assets/tui-welcome.svg)

Guided mode starts with a hardware scan. Each checklist line turns green when its probe
actually returns — there is no fake progress — and the detected profile replaces the
checklist in place when the scan finishes:

![Hardware analysis with the detected profile](docs/assets/tui-hardware-done.svg)

Then six or seven plain-language questions, depending on the selected task:

![Requirements wizard](docs/assets/tui-wizard.svg)

The best match leads, with the alternatives compressed to one line each:

![Ranked recommendations](docs/assets/tui-results.svg)

From a recommendation you reach its execution paths: the artifact variants and runtimes
that could actually run it, each labelled with how much evidence stands behind it —
estimated, ready, validated or benchmarked:

![Execution paths for a recommendation](docs/assets/tui-paths.svg)

Validation runs the plan for real and compares the prediction against the observation:

![A successful validation run](docs/assets/tui-validation-success.svg)

More screens — search, run history, failure states, the memory estimate view — in
[docs/ui.md](docs/ui.md).

> Screenshots are regenerated with `uv run python scripts/capture_screenshots.py --size 150x42`
> (headless, no network, no llama.cpp).

---

## What each button does

Nothing in the TUI downloads a model, starts a container or runs a model until you press a
button that says so, and downloads always need their own checkbox. Keys: `Esc` goes back,
`q` quits, `↑/↓` (or `j/k`) move between recommendations.

### Welcome and search

| Button | What it does |
|---|---|
| **Guided analysis** | Scans the hardware, asks the questions, searches the Hub and ranks plans. |
| **Advanced tools** | Opens the individual tools: Scan, Inspect, Estimate, Doctor and Evaluate local GGUF quality. |
| **Set up a local server** | Five steps on one screen: backend, llama.cpp (with an install button), who can connect and how much context, the model, and **Start server**. The newest feature: tried on three machines, see [STATUS.md](STATUS.md). |
| **Find models** (wizard) | Runs the search with your answers. *What matters most?* picks the priority: Best quality, Balanced, Fast responses or Lowest memory. |
| **Cancel / Retry / Start again** (search) | Stop the search, try again after an error, or go back to the questions. |

### Results (one card per recommendation)

| Button | What it does |
|---|---|
| **Run** | Opens a prompt box and generates text with this plan's exact artifact and runtime. |
| **Validate** | Runs the plan for real, measures RAM/VRAM and duration, and compares them with the prediction. Stored as an experiment. |
| **Benchmark** | Measures this plan's speed with `llama_bench_v2` (pp512 + tg128, 5 repetitions) on its own offload and device. The result is the speed evidence that *Fast responses* and *Balanced* use. |
| **Paths** | Opens the plan's execution paths (below). |

Run, Validate and Benchmark are disabled, with the reason in the tooltip, when the runtime
is missing or cannot load that artifact.

| Button (bottom row) | What it does |
|---|---|
| **Compare** | Recommendations side by side in one table. |
| **Compare paths** | The execution plans of the same model side by side (quantizations, runtimes). |
| **Details** | Every assessment axis, reason and warning behind the order. |
| **Export** | Writes the full report as JSON and Markdown. |
| **Evaluate candidates** | Opens the evaluation screen for this search (below). |
| **Start again / Advanced tools** | New search, or the individual tools. |

### Paths

The **Plan** tab shows warnings and the exact command. The **Evaluation** tab shows
published model scores (references only) and what was measured on this exact artifact;
**Evaluate quality** opens the evaluation screen for this single plan. **Run**, **Validate**
and **Benchmark** work as on the results card. **Recheck runtime** probes llama.cpp again
after you install or rebuild it.

### Evaluate candidates

The suite selector at the top chooses what to measure. When you come from a search, it
starts on the suite that matches its priority:

| Suite | Measures | Needs | Time per model |
|---|---|---|---|
| **IFEval** (Best quality) | Instruction following, 541 prompts | Docker, evaluator image, dataset | ~25 min |
| **Speed** (Fast responses) | `llama_bench_v2` tg128 / pp512, the calls still missing up to 3 | Only local llama.cpp | up to ~5 min |
| **Balanced** | IFEval, then speed, on the same GGUFs | Both | ~25 min |
| **HellaSwag** (3 or 100 samples) | Pipeline smoke test / limited diagnostic | Docker | minutes |

- **Candidates** tab: the readiness panel (green when the evaluator, dataset and runtime
  are ready), the proposed GGUFs (up to three, from the whole inspected search pool, not
  only the top five) with download sizes, and a badge per model. A model that already has
  an applicable stored result is marked as such and starts unchecked, so it is not run
  again unless you tick it; uncheck any model you do not want.
- **Settings** tab: dataset location, the two download permissions (dataset, models) and,
  collapsed, the server/Docker/output overrides. They are filled in automatically.
- **Results** tab: stored and new results side by side (score per task, tg128/pp512 per
  model; the best value is highlighted only when the results are comparable), the run
  report, and per-plan notes on why a result does or does not apply.

| Button | What it does |
|---|---|
| **Prepare evaluator** | Checks host llama-server identity/build, pinned dataset and Docker image. Not needed for Speed. |
| **Start evaluation** | Runs the checked models one after another. Identical repeat runs count as one result. |
| **Cancel** | Stops after the current step; finished results are kept. |
| **Recompare this search with stored quality** | Re-ranks the saved search pool with everything stored now and shows which plans *would* move and why. Proposal only: the results screen does not change; run a new search to apply it. |
| **Free disk space** | Lists downloaded models and evaluation output folders with their size; tick and **Delete selected**. Stored results, benchmarks and experiments are kept; a deleted model is downloaded again if needed. |

HellaSwag smoke/100 can use **CPU without CUDA** (`jaull quality run --backend cpu`),
CUDA or a uniquely confirmed Vulkan device. Evaluation placement is separate from normal
inference. New runs retain exact binary/build/device and HTTP provenance as schema-3
diagnostics; they do not inherit historical CUDA comparability or change ranking. CPU
can be much slower. The built-in CPU/Vulkan HellaSwag path still lacks physical validation.
Jaull's ranking-eligible IFEval path keeps its audited CUDA contract; the
[external IFEval run on the B60](docs/ifeval-b60-prova.md) is separate evidence.
See [setup and reproducible examples](docs/quality-evaluation-pilot.md).

### Typical loop

1. Search with the priority you care about.
2. **Evaluate candidates** → **Start evaluation** (or **Benchmark** a single plan).
3. **Recompare** to see what the new evidence would change, or search again to apply it.
4. **Free disk space** when the models are no longer needed.

---

## Where Jaull is going

The workload contract is available; qualification and capacity measurement are not.
The sections below describe the intended direction, not a current verdict.

### Workload-aware qualification

Jaull can record task separately from interactive or batch mode, plus context,
concurrent users and optional input/output lengths, minimum generation throughput and
maximum time-to-first-token. These are requested objectives, not measured results or a
qualification verdict. The wizard only asks for task and mode; SLOs are optional API data.

### Capacity and load experiments

Running real load rather than single prompts: concurrency sweeps, throughput and TTFT under
load, RAM and VRAM behaviour, degradation curves, and an estimate of the concurrency a
machine can actually sustain.

The first sweeps exist as experiments, not as a Jaull feature: one loaded llama.cpp server
with 1, 4, 8 and 16 simultaneous users on the B60 (see
[docs/TFG/concurrencia-b60.md](docs/TFG/concurrencia-b60.md) and the table in
[Serve a model for your team](#serve-a-model-for-your-team)). Loading and warm-up stay separate
from request measurements. Turning them into a repeatable command, and into a sustainable
capacity estimate, is not done; see [the current status](STATUS.md).

### Deployment qualification

Turning the accumulated evidence into an explicit verdict:

```text
QUALIFIED
CONDITIONALLY QUALIFIED
NOT QUALIFIED
```

backed by the experiments and benchmarks that produced it, and by the policy gates it was
evaluated against.

### Reproducible deployment

A validated configuration should be pinnable to something like a `jaull.lock`: exact
repository, revision, artifact and SHA-256; runtime, version and backend; context and
runtime parameters; the hardware it was validated on; the measurements obtained; and the
workload it was qualified for — and then exportable as a reproducible deployment.

### How the system evolves

```text
implemented  hardware → requirements → candidates → prediction → artifact → verification
             → runtime/backend readiness → execution → benchmark → prediction vs observation
             + workload profile and optional SLO data (not measured qualification)

planned      load & capacity experiments → sustainable concurrency
             → deployment qualification → jaull.lock → reproducible deployment
```

---

## Architecture

Jaull is a modular Python monolith. There are no workers, no containers and no remote
executors — the boundaries exist so those can be added later without a rewrite.

The dependency direction is one-way:

```text
Presentation    cli/ · tui/ · presentation/ · reporting/ · diagnostics/
      ↓
Advisor         advisor/          the single facade both front-ends talk to
      ↓
Application     application/ · workflow/     use cases and guided orchestration
      ↓
Domain / Ports  domain/ · ports/  frozen models, pure heuristics, boundary protocols
      ↑
Adapters        adapters/ and the infrastructure packages, composed by bootstrap/
```

```text
src/jaull/
├── domain/           # frozen Pydantic models, enums, policies, pure heuristics
├── ports/            # boundary protocols for replaceable infrastructure
├── application/      # use cases: requirements, model references, variant discovery,
│                     #   recommendation service, policies, execution-plan assembly
├── adapters/         # concrete implementations behind the ports (model-analysis cache)
├── bootstrap/        # production composition root (`ServiceContainer`)
├── advisor/          # application facade used by both front-ends
├── hardware/         # CPU/RAM/storage probes, NVML, Vulkan backend detection
├── huggingface/      # Hub client, URL parser, repository classifier, artifact resolver
├── analyzers/        # per-repository-type analyzers behind a Protocol
├── metadata/         # GGUF header reader over HTTP Range, base-model resolver, config merge
├── estimator/        # weights, KV cache, overhead, compatibility, policies
├── discovery/        # Hub search, query building, filtering, enrichment, series grouping
├── recommendation/   # plan assessment, ranking, diversity, tiers, explanations
├── execution_plans/  # logical model identity and pure execution-plan construction
├── workflow/         # guided-run orchestrator, progress/state, per-run cache
├── artifacts/        # artifact resolution, download, storage layout, SHA-256 verification
├── runtime/          # runtime discovery, capability probes, backend selection, runners
├── execution/        # process execution contracts + host backend
├── experiments/      # experiment runner and JSON record store
├── benchmarks/       # benchmark matrix runner and JSON record store
├── evaluation/       # prediction vs observation, and benchmark vs benchmark, comparison
├── observability/    # performance telemetry
├── reporting/        # JSON + Markdown serialisation
├── presentation/     # Rich rendering
├── diagnostics/      # environment, runtime and readiness checks (`doctor`)
├── cli/              # thin Typer commands
└── tui/              # Textual screens and widgets
```

Recommendation policy, requirements normalisation, budgets and variant discovery live in
`application/`; telemetry lives in `observability/`; service construction lives in
`bootstrap/`. `workflow/` contains the guided-run orchestrator, progress and state DTOs, and
the per-run memoisation cache. Old Python import paths for moved modules have been removed.
`execution_plans/` is likewise reduced to logical model identity and pure plan construction;
anything that needs recommendation DTOs, search or caching lives in `application/`.

The boundaries enforced by `tests/test_architecture_dependencies.py`:

- `domain/` imports nothing from the layers above it, and no infrastructure library.
- `application/` never imports adapters, presentation, advisor, `workflow/` or Hugging Face
  clients — it depends on domain models and ports.
- `ports/` never imports adapters or presentation.
- `execution_plans/` never imports `workflow/` or `recommendation/`.
- `recommendation/` never imports `workflow/`, the advisor or a front-end.
- `presentation/` and TUI screens never import Hugging Face adapters.

That test scans imports with `ast`; its exception list is exact and currently empty. The
complete layer map and additional convention checks live in
[ARCHITECTURE.md](ARCHITECTURE.md).

Beyond the import graph:

- `application/`, `workflow/`, `discovery/` and `recommendation/` are pure Python — the whole
  guided pipeline runs, and is tested, without a terminal.
- Prediction (`MemoryEstimate`), observation (`ExecutionObservation`) and their comparison
  (`PredictionComparison`) are three separate objects. Measurement never edits a prediction.
- Every external dependency hides behind a `Protocol`, so tests inject fakes.
- Every weight, threshold, budget and license rule lives in a `policies.py` module.

Layer diagram, current package map and dependency rules: [ARCHITECTURE.md](ARCHITECTURE.md).

---

## Roadmap

Implemented and covered by tests:

- [x] Hardware discovery (CPU, RAM, storage, NVML, Vulkan backend probe)
- [x] Model inspection and repository classification
- [x] Explainable memory estimation with per-component provenance
- [x] Base-model resolution and GGUF header enrichment over HTTP Range
- [x] Guided requirements and explainable recommendation
- [x] Execution plans over artifact variants
- [x] Artifact resolution, download and SHA-256 verification (single-file GGUF)
- [x] Runtime discovery, capability probes and backend selection
- [x] Execution readiness preflight
- [x] Real execution (llama.cpp `llama-cli`; Transformers through an isolated worker in the TUI)
- [x] Persisted experiment records
- [x] Benchmark evidence (`llama-bench`, Transformers worker) with persisted records
- [x] Prediction vs observation comparison (RAM on CPU-only runs; VRAM against NVML or, where
      the driver attributes nothing, llama.cpp's own buffer report, with a per-component
      breakdown when the placement can be verified)
- [x] Benchmark comparison across execution plans of the same logical model
- [x] IFEval quality evaluation of exact GGUFs, with automatic evaluator setup
- [x] Frozen `llama_bench_v2` speed protocol with plan-exact applicability
- [x] Measured Quality, Fastest and Balanced policies over the base ranking
- [x] Local OpenAI-compatible server setup with context sizing and optional LAN sharing
- [x] Windows desktop app with Rust tests in CI and Python tests for the CLI JSON contract
- [x] Tagged-release workflow for building and publishing the Windows installer

Controlled concurrent-load experiments have been run on the [RTX 2060](validation/2060-1vs2vs4-users/)
and [Intel Arc Pro B60](docs/TFG/concurrencia-b60.md). They are experimental evidence,
not an automated deployment verdict. See also the
[RTX 2060 offload campaign](docs/TFG/resultados-offload-2060.md) for the difference between
generation succeeding, fitting in dedicated VRAM and maintaining enough system RAM.

Not implemented:

- [x] Minimal workload / optional throughput and TTFT objective contract (no qualification)
- [ ] Capacity curves
- [ ] Sustainable concurrency estimation
- [ ] Deployment qualification verdict
- [ ] Policy-aware qualification gates
- [ ] Reproducible deployment manifest (`jaull.lock`)
- [ ] Deployment export
- [ ] Multipart GGUF and Transformers artifacts in the CLI `run` path
- [ ] Runtime-exact placement point prediction under partial offload (the host/device
      estimate and component split already exist)
- [ ] General validation of non-NVIDIA Vulkan heap/budget discovery; the B60 serving
  experiments confirm specific runtime allocations, not the general accuracy of heap budgets.
- [ ] Remote executor
- [ ] Shared organisational deployment workflow

Vulkan and ROCm/HIP support is currently experimental: backend detection and runtime
readiness are implemented, but AMD hardware validation is still required before treating
the results as production-qualified. Vulkan is currently a llama.cpp/GGUF path; it is not
presented as a Transformers backend.

---

## Documentation

Start with [STATUS.md](STATUS.md) for what works and what comes next, or
[Jaull explained simply](docs/explicaciopatontos.md) for a Spanish introduction.
The references below describe the current implementation.

| Document | Contents | Language |
|---|---|---|
| [docs/cli.md](docs/cli.md) | Command and option reference | English |
| [desktop/README.md](desktop/README.md) | Windows desktop screens, build and CLI integration | English |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Current layers, dependency rules, `AdvisorService` | English |
| [docs/estimation.md](docs/estimation.md) | Memory model, GGUF enrichment, compatibility | English |
| [docs/recommendation.md](docs/recommendation.md) | Guided mode, discovery, scoring, licenses | English |
| [docs/evidence.md](docs/evidence.md) | Artifacts, runtimes, execution, experiments, benchmarks | English |
| [docs/experimental-validation.md](docs/experimental-validation.md) | Reproducible cross-machine validation procedure | English |
| [docs/limitations.md](docs/limitations.md) | What Jaull deliberately does not do | English |
| [docs/ui.md](docs/ui.md) | TUI screen gallery | English |
| [docs/llamacpp.md](docs/llamacpp.md) | Building and wiring up llama.cpp | English |
| [validation/README.md](validation/README.md) | Index of retained experimental evidence | English |
| [scripts/README.md](scripts/README.md) | Manual script catalogue and effects | English |

TFG material is separate from operating instructions:
[glossary](docs/Glossari.md), [development log](docs/JAULL_DEVLOG.md), and the dated
[workflow walkthrough](docs/history/workflow-2026-09-28.md) and
[technical audit](docs/history/technical-audit-2026-09-28.md).

Some documents are in Catalan or Spanish because they belong to the academic project this
tool grew out of. Everything written for contributors is in English.

---

## Limitations

The short version — the full list is in [docs/limitations.md](docs/limitations.md):

- Recommendation and estimation never download weights or run inference. Actions such as
  Run, Validate, Benchmark and Start server handle weights when explicitly requested.
- Memory-based compatibility reads NVML for NVIDIA, Linux DRM when available, or Vulkan
  device-local heaps and driver budgets for unambiguously identified discrete Intel/AMD
  devices. Capacity or a driver allocation budget is not a live measurement of free VRAM.
  The B60 tests do not validate general Vulkan budget reporting across drivers or devices.
- Vulkan execution is validated on one machine, an Arc Pro B60 on native Windows (it is much
  slower under WSL2). HIP/ROCm execution is implemented but not validated on real hardware.
- The CLI `run` path is limited to single-file GGUF artifacts.
- KV cache estimation covers MHA/GQA, `sliding_window` and hybrid models whose GGUF header
  declares how often a layer keeps a KV cache (checked on the Qwen3.6 35B A3B, to the byte).
  MLA and multimodal composites return `unknown` rather than a fabricated number.
- Runtime overhead, device reserve and safety margin are documented heuristics tagged
  `ASSUMED`. Per-block offloading *is* modelled, but as a runtime-agnostic placement, not as
  a measured runtime layer cost — `gpu_transformer_blocks` is not the same unit as
  llama.cpp's `--n-gpu-layers`. On Windows, a successful start with forced GPU offload
  can still spill into system RAM. Reported host buffers also do not capture peak system
  RAM pressure from memory-mapped weights.
- The benchmark command measures single-process throughput. The concurrency sweeps on the
  B60 were run by hand: there is no load model or capacity curve in the product yet.
- No estimate substitutes for a real benchmark. That is the entire point of the second half
  of the pipeline.

---

## Contributing

Jaull is under active development and contributions are welcome — bug reports, tests,
runtime integrations, benchmark methodology, documentation and UX fixes.

**The most valuable thing you can contribute is a run on hardware we do not have.** Jaull
makes claims about hardware detection, backend availability, runtime compatibility and
memory behaviour, and those claims have only been exercised on a narrow set of machines. An
AMD, Intel, Apple Silicon or CPU-only report — even one that only says "detection got this
wrong" — is directly useful.

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to set up the environment, run the checks and
open a pull request, and [SECURITY.md](SECURITY.md) for reporting security issues.

---

## License

MIT. See [LICENSE](LICENSE).

License information reported for models comes from their metadata and is **not legal
advice**. Check a model's license yourself before commercial use.
