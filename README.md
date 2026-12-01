# Jaull

**Find out which local AI models your PC can actually run, and why.**

![The Windows desktop app: scan the PC, answer a few questions, pick a model, download it and chat](docs/assets/desktop-demo.gif)

<sub>The Windows desktop app on a PC with an AMD integrated GPU, from the home screen to a running
chat. Waits are sped up, the line under the answer is the real speed (7.9 tokens per second).</sub>

[![CI](https://github.com/Ton-Llop/Jaull/actions/workflows/ci.yml/badge.svg)](https://github.com/Ton-Llop/Jaull/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/Ton-Llop/Jaull/graph/badge.svg)](https://codecov.io/gh/Ton-Llop/Jaull)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

[Website](https://jaull.tech) · [Install](#install) · [What you can do](#what-you-can-do) ·
[How it decides](#how-it-decides) · [Learn more](#learn-more) · [Project status](STATUS.md)

Running a language model on your own computer means picking a model, a file size and a runtime
that fit in your memory. Most people find out the hard way, by downloading a model that doesn't
fit or that crawls. Jaull does that homework for you: it checks your CPU, RAM and GPU, asks what
you want the model for, and shows up to five models that fit, with the exact file to get and the
reason it picked each one. Then it can download one, chat with it or serve it to your team, all
on your own machine.

You don't need to know what GGUF, Q4_K_M or a KV cache is. If you do, every number is still
there, and each one says whether it was measured or estimated.

## Install

### Windows: the desktop app

Paste this into PowerShell or the Command Prompt. It installs for your user, without
administrator rights:

```powershell
powershell -ExecutionPolicy Bypass -c "irm https://raw.githubusercontent.com/Ton-Llop/Jaull/master/install.ps1 -OutFile ([IO.Path]::GetTempPath() + 'jaull-install.ps1'); & ([IO.Path]::GetTempPath() + 'jaull-install.ps1')"
```

Or download `Jaull-Setup.exe` from [Releases](https://github.com/Ton-Llop/Jaull/releases/latest)
and double-click it. Python and Jaull come inside; llama.cpp, which runs the models, is installed
by the app the first time it needs it.

<details>
<summary>What the command does, and how to uninstall</summary>

It saves [`install.ps1`](install.ps1) to your temporary folder and runs it (piping it into `iex`
failed on some PCs). The script downloads the latest `Jaull-Setup.exe`, checks it against the
release's `SHA256SUMS.txt` and runs it silently. The app goes to `%LOCALAPPDATA%\Programs\Jaull`,
adds a Start menu entry and uninstalls from Windows Settings. The installer is not signed, so
SmartScreen may warn when you run it by hand ("More info" > "Run anyway"). Screens, keys and
build instructions: [desktop guide](desktop/README.md).

</details>

### Linux, WSL2 or Windows: the terminal interface

You need Python 3.12 or newer and [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/Ton-Llop/Jaull.git
cd Jaull
uv sync --locked
uv run jaull ui
```

To run models you also need llama.cpp; Jaull installs the official build and checks its SHA-256:
`uv run jaull runtime install --backend vulkan` (or `cuda`, or `cpu`). If something doesn't work,
`uv run jaull doctor` says what is missing.

![The terminal interface after a real search on an RTX 2060](docs/assets/tui-results-rtx2060.svg)

<sub>A real search on an older desktop (Ryzen 5 3600, RTX 2060 6 GiB, WSL2): English general chat,
Balanced priority, commercial use required.</sub>

## What you can do

| You want to | Desktop app | Terminal |
|---|---|---|
| Know which models fit your PC | **Guided analysis** | `uv run jaull ui` → Guided analysis |
| Chat with one of them | **Use this model** on a result | **Run** on a result |
| See how fast it really is here | **Speed on this PC** (Set up a local server) | **Benchmark** on a result |
| Leave a model running for your team | **Set up a local server** | `uv run jaull serve start <repo> --users 4 --lan` |
| Check one model before downloading it | Advanced tools → **Estimate** | `uv run jaull estimate <repo>` |
| Find out why something does not work | Advanced tools → **Doctor** | `uv run jaull doctor` |

Nothing is downloaded until you press a button that says so. Finding recommendations only reads
small metadata files from Hugging Face.

## How it decides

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

- **Memory, piece by piece.** Weights, context (KV cache) and runtime overhead are estimated
  separately, and each figure says where it comes from: read from the file, derived, or assumed.
- **Plans, not just models.** Jaull ranks a model together with its exact file, runtime and
  device. There is no single score: the priority you choose (quality, speed, balance or memory)
  sets which axis decides first.
- **Measurements beat estimates, carefully.** A speed or quality result measured on your PC can
  reorder comparable plans, and only when it applies to that exact file, device and setup. An
  estimate never passes for a measurement.
- **No AI writes the ranking.** The order and the reasons come from explicit rules covered by
  tests, not from a language model.

What a recommendation contains, and every rule behind it: [docs/features.md](docs/features.md).

## Where it runs

| Hardware | State |
|---|---|
| NVIDIA GPU (CUDA) | Tested on an RTX 2060 and an RTX 4060 |
| Intel Arc GPU (Vulkan) | Tested on an Arc Pro B60. Use native Windows: under WSL2 the same card was 4 to 18 times slower |
| AMD integrated GPU (Vulkan) | The desktop app in the video above; no measurements published yet |
| CPU only | Tested on a laptop |
| AMD discrete (HIP, Vulkan) and Apple Silicon | Untested. A report from one of them helps a lot, see [Contributing](#contributing) |

Desktop app: Windows. Terminal interface and CLI: Linux, Windows and WSL2.

## Serve a model for your team

**Set up a local server** (or `jaull serve start`) sizes a llama.cpp server for the people who
will use it at once, starts it locked down (an API key, this PC only unless you share it, HTTPS
when shared) and shows its address. It speaks the OpenAI API, so any client that takes a base URL
can use it, and Jaull can add it to [opencode](https://opencode.ai) for you.

```bash
uv run jaull serve start <repo-id-or-url> -q Q4_K_M --users 4 --context 32768 --lan
uv run jaull serve status
uv run jaull serve stop
```

In one measured run on an Arc Pro B60, a 35B model served 8 people at once at about 19 tokens per
second each. What each step does, the Windows defaults and the measurements:
[docs/serve.md](docs/serve.md).

## Learn more

| If you want | Read |
|---|---|
| Everything Jaull does, in detail | [docs/features.md](docs/features.md) |
| The desktop app: screens, keys, building it | [desktop/README.md](desktop/README.md) |
| The terminal interface, button by button | [docs/tui-guide.md](docs/tui-guide.md) |
| Every command and option | [docs/cli.md](docs/cli.md) |
| How memory is estimated | [docs/estimation.md](docs/estimation.md) |
| How models are found and ranked | [docs/recommendation.md](docs/recommendation.md) |
| Downloads, runtimes, benchmarks and experiments | [docs/evidence.md](docs/evidence.md) |
| Serving, with the measured concurrency | [docs/serve.md](docs/serve.md) |
| Development setup, quality evaluation, building the installer | [docs/setup.md](docs/setup.md) |
| The code's layers and rules | [ARCHITECTURE.md](ARCHITECTURE.md) |
| What is done and what is planned | [STATUS.md](STATUS.md) · [docs/roadmap.md](docs/roadmap.md) |
| What Jaull deliberately does not do | [docs/limitations.md](docs/limitations.md) |
| The retained experimental evidence | [validation/README.md](validation/README.md) |

Jaull grew out of an undergraduate end-of-degree project (TFG), so some documents are in Catalan or
Spanish: the [glossary](docs/Glossari.md), the [development log](docs/JAULL_DEVLOG.md) and
[Jaull explained simply](docs/explicaciopatontos.md). Everything for users and contributors is in
English.

## Limitations

- Estimates are estimates. Runtime overhead and safety margins are documented heuristics, and
  measured results can differ; that is why Jaull measures on your PC as well.
- Vulkan is validated on one Intel card on native Windows; HIP/ROCm is implemented but untested on
  real hardware.
- The CLI `run` path handles single-file GGUF models only.
- Serving capacity is measured by hand on two machines; there is no automatic capacity estimate yet.

The full list: [docs/limitations.md](docs/limitations.md).

## Contributing

Contributions are welcome: bug reports, tests, runtime integrations and documentation. **The most
valuable one is a run on hardware we do not have**: an AMD, Apple Silicon or other report, even one
that only says "detection got this wrong". See [CONTRIBUTING.md](CONTRIBUTING.md), and
[SECURITY.md](SECURITY.md) for security issues.

## License

MIT. See [LICENSE](LICENSE). Model license information comes from the models' metadata and is
**not legal advice**: check a model's license yourself before commercial use.
