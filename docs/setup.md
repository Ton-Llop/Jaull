# Setup for development, evaluation and building the app

Everything beyond installing the app or running the terminal interface.

## Building the Windows desktop app

Releases are built by the [release workflow](../.github/workflows/release.yml) from a `v*` tag; the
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

## Full setup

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
- `HF_TOKEN` in the environment for gated or private repositories;
- `JAULL_GPU_MEMORY_GIB` when part of the RAM is assigned to an integrated GPU in the BIOS
  (some AMD Ryzen APUs): Jaull cannot detect that memory, so it treats the integrated GPU as
  having this many GiB of its own. The desktop app sets it from the Hardware screen.

```bash
uv run jaull                             # opens the TUI when run in a terminal
uv run jaull scan                        # local hardware and compute backends
uv run jaull doctor                      # environment, runtime and readiness checks
uv run jaull inspect <repo-id-or-url>    # analyse a model repository
uv run jaull estimate <repo-id-or-url>   # memory footprint + compatibility
uv run jaull run --model <repo> --prompt "Hello"   # download, verify and execute a GGUF
```

Full option reference: [docs/cli.md](cli.md).
