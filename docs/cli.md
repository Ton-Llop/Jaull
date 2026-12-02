# Command reference

Main subcommands: `scan`, `inspect`, `estimate`, `doctor`, `run`, `runtime install`,
`serve` and `ui`. All of them are read-only except `run`, which explicitly downloads,
verifies and executes a GGUF artifact, `runtime install`, which downloads and installs
llama.cpp, and `serve`, which starts and stops a local llama-server.

```bash
uv run jaull                             # opens the TUI when run in a terminal
uv run jaull ui                          # interactive terminal UI
uv run jaull scan                        # local hardware and compute backends
uv run jaull doctor                      # environment, runtime and readiness checks
uv run jaull inspect <repo-id-or-url>    # analyse a model repository
uv run jaull estimate <repo-id-or-url>   # memory footprint + compatibility
uv run jaull run --model <repo> --prompt "Hello"   # download, verify and run a GGUF
uv run jaull runtime install --backend vulkan      # install the pinned llama.cpp build
uv run jaull serve start <repo> --users 4          # local OpenAI-compatible server
```

Running `jaull` with no subcommand opens the TUI **only when stdin and stdout are both a
terminal**. Piped, redirected or CI invocations print help instead, so existing scripts are
unaffected.

The two front-ends share the same services and produce the same numbers:

- **CLI** — for automation, scripting and reproducible output. `--json` emits a stable
  schema you can pipe into other tools.
- **TUI** — a guided, visual flow. Every action shows the equivalent CLI command so you can
  lift it into a script.

Global option: `--verbose` / `-v` enables debug logging.

---

## `scan` — local hardware

```bash
uv run jaull scan
```

Reports OS, architecture, CPU model and cores, RAM totals, storage per mount point, any
NVIDIA GPU with VRAM and driver/CUDA versions, and the detected accelerators with their
per-backend availability (CUDA / Vulkan / HIP / CPU).

Non-NVIDIA adapters are discovered through `vulkaninfo --summary` when it is installed.
Software renderers (llvmpipe and similar) are recorded as such, not as usable accelerators.
On Linux, the GPUs the kernel lists (`/sys/class/drm`) are also read, with their name from
`pci.ids` and, for `amdgpu`, their VRAM. A card that no backend probe reported is still
shown, with Vulkan "not confirmed", and a warning says why: `vulkaninfo` is missing
(install `vulkan-tools`) or the driver does not expose the card to Vulkan (update Mesa
and the kernel). Such a card is identification only and is never used for planning.

## `inspect` — a Hugging Face model

```bash
uv run jaull inspect Qwen/Qwen2.5-7B-Instruct
uv run jaull inspect https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/main
```

All URL variants (repo root, `/tree/…`, `/blob/…`, `/resolve/…`) normalise to the same
`repo_id`. The command queries `HfApi.model_info(files_metadata=True)`, classifies the
repository (`transformers` / `gguf` / `diffusers` / `onnx` / `adapter` / `unknown`),
downloads only tiny metadata files (`config.json`, index JSONs, `adapter_config.json`,
`model_index.json`) when useful, and prints a Rich table.

For GGUF repositories it reports each quantization variant separately and the largest
single variant, so `Repository size` (the sum of all files) is not confused with
`Largest variant` or with the runtime memory of one specific quantization.

## `estimate` — memory footprint + compatibility

```bash
uv run jaull estimate bartowski/Meta-Llama-3.1-8B-Instruct-GGUF \
    --quantization Q4_K_M --context 8192

uv run jaull estimate Qwen/Qwen2.5-7B-Instruct --dtype int8 --context 4096
uv run jaull estimate Qwen/Qwen2.5-7B-Instruct --dtype float16 --context 32768 --json
```

Produces an explainable breakdown:

```text
Memory breakdown
Component         Size        Source     Explanation
Weights           4.92 GiB    exact      Exact remote file size of the Q4_K_M variant.
KV cache          1.00 GiB    derived    28 layers x 4 KV heads x 128 head_dim x 8192 tokens x batch 1 x 2 bytes x 2.
Runtime overhead  0.98 GiB    assumed    Base 0.50 GiB + 10% of weights (0.49 GiB).
Device reserve    0.50 GiB    assumed    Configured device reserve of 0.50 GiB.
Safety margin     0.74 GiB    assumed    10% of estimated subtotal.
Total required    8.14 GiB
```

Each row carries the *source* of the number (`exact`, `metadata`, `derived`, `assumed`,
`unknown`) and the assessment carries a *confidence* (`high`, `medium`, `low`, `unknown`)
reduced by the weakest link in the chain. See [estimation.md](estimation.md) for the model
behind those numbers.

| Option | Default | Purpose |
|---|---|---|
| `--quantization` / `-q` | auto | GGUF variant to use (case-insensitive) |
| `--dtype` / `-d` | from config | Weight precision for transformers repos |
| `--context` / `-c` | `max_position_embeddings` or 4096 | Context length in tokens |
| `--batch-size` / `-b` | 1 | Sequences in parallel |
| `--device` | `auto` | `auto` / `gpu` / `cpu` |
| `--kv-dtype` | `float16` | Assumed cache precision; quantized KV is unmodelled, executable GGUF requires FP16 |
| `--safety-margin-percent` | automatic | Explicit extra percentage; omitted means GGUF headroom policy or 10% for other repositories |
| `--device-reserve-gib` | 0.5 | GPU reserve; GGUF applies a 1 GiB VRAM minimum |
| `--ram-reserve-gib` | 1 for a GGUF, 0.5 otherwise | RAM to leave free for CPU execution; `0` disables it, independent of the GPU reserve |
| `--vram-gib` | detected | Assume one dedicated GPU with this much free VRAM instead of the detected hardware (also with `--context-sweep`); the report says it was assumed |
| `--ram-gib` | detected | Assume this much available RAM instead of the detected amount |
| `--brief` | off | Only the memory breakdown, what is available and the result, all in exact MiB |
| `--json` | off | Emit stable JSON to stdout (`schema_version` identifies the current estimation contract) |
| `--no-resolve-base-model` | off | Skip base-model resolution and GGUF-header enrichment |
| `--no-runtime-recommendation` | off | Skip the runtime recommendation section |

## `run` — execute a GGUF with llama-cli

```bash
uv run jaull run \
    --model bartowski/Meta-Llama-3.1-8B-Instruct-GGUF \
    --quantization Q4_K_M \
    --prompt "Explain what local AI means" \
    --ctx-size 4096 \
    --n-gpu-layers 0
```

`run` is the only command that downloads weights and runs inference. It:

1. normalises the Hugging Face reference;
2. resolves a single-file GGUF variant;
3. downloads it into Jaull's artifact storage when missing;
4. verifies file size and the SHA-256 sidecar without replacing a known expected
   digest; `--full-verify` additionally re-hashes the file;
5. executes `llama-cli --single-turn` through the local host backend.

Each execution also produces an `ExecutionObservation`, kept separate from the
metadata-only estimator:

```text
InferenceResult
├── text          # generated model response
└── observation   # success, duration, peak RAM/VRAM, exit status
```

| Option | Default | Purpose |
|---|---|---|
| `--model` / `-m` | required | Hugging Face repo_id or URL |
| `--quantization` / `-q` | auto | GGUF variant to resolve |
| `--prompt` / `-p` | required | Prompt sent to `llama-cli` |
| `--revision` / `-r` | Hub default | Revision to resolve/download |
| `--llama-cli` | PATH lookup | Path to the `llama-cli` executable |
| `--ctx-size` | 4096 | Context size passed to `llama-cli` |
| `--n-gpu-layers` | 0 | Number of layers offloaded to GPU |
| `--timeout-seconds` | 300 | Execution timeout |
| `--full-verify` | off | Recompute SHA-256 before execution |

Exit codes: `2` invalid model reference, `3` quantization not found, `4` artifact error,
`5` execution error.

Current limitation: only single-file GGUF artifacts are supported here. Multipart GGUF is
rejected explicitly, and Transformers execution is only available from the TUI.

## `benchmark` — measure a downloaded model's speed

```bash
jaull benchmark Qwen/Qwen2.5-7B-Instruct-GGUF -q Q4_K_M
jaull benchmark Qwen/Qwen2.5-7B-Instruct-GGUF -q Q4_K_M --json
jaull benchmark Qwen/Qwen2.5-7B-Instruct-GGUF -q Q4_K_M --download   # download it first if missing
jaull benchmark Qwen/Qwen2.5-7B-Instruct-GGUF -q Q4_K_M --history    # the speeds stored for it
```

The TUI's speed measurement for one model: `llama_bench_v2` with prompt processing (pp512) and
generation (tg128), five repetitions, on the placement `jaull run` would use (backend, device and
`--n-gpu-layers` from the launch policy). The record is stored with the other benchmarks, so the
Fastest policy can use it. It refuses while a Jaull server runs, and `serve start` refuses while
it measures (a lock file with its process, ignored once that process is gone), so the stored
speed is the model's own. It downloads only with `--download` (with the same progress lines as
`serve start`); otherwise a model that is not on disk is an error (exit 4).

While it measures, llama-bench runs with `--progress`, which only prints which test and run is
going; nothing measured changes, and applicability does not read it. With `--json` it prints JSON
lines: `progress` (`message`) while it prepares, the same with `step` and `steps` (a warm-up plus
five runs for each of the two tests: 12 steps) while llama-bench runs, and with `finished`
(`prompt` or `generation`) and `tokens_per_second` when a test ends; then
`result` (`prompt_tokens_per_second`, `generation_tokens_per_second`, their `_stddev`, the token
counts, `repetitions`, `backend`, `device`, `n_gpu_layers`, `benchmark_id`, `saved_path`) or
`error` (`message`, `code`). The desktop app's **Speed on this PC** reads this.

`--history` measures nothing: it prints the successful speeds stored for that repository and
quantization, newest first (`history` with `runs`: `created_at`, `methodology`, `backend`,
`device`, `gpu_layers` and the speeds). Whether one applies to a ranking is the Fastest policy's
decision, not the list's.

Exit codes: `2` invalid model reference, `3` quantization not found, `4` not downloaded or artifact
error, `6` planning or runtime error, `7` llama-bench failed.

## `experiments` — stored experiment records

```bash
uv run jaull experiments reevaluate EXPERIMENT_ID
uv run jaull experiments reevaluate EXPERIMENT_ID --json
```

Re-runs the **current** prediction logic against an experiment that was recorded earlier, and
shows how today's estimator would have judged that same execution. Nothing is executed again
and the stored record is never modified: experiment records are immutable, so a re-evaluation
is a new derived view, not an edit.

This is how a change to the estimator can be checked against evidence that already exists,
instead of re-running every measurement. See
[offline re-evaluation](evidence.md#offline-re-evaluation).

### `experiments case` — one experiment with its evidence

A case groups one experiment, its benchmark records and its raw evidence files so a
result can travel as a single reviewable unit.

```bash
uv run jaull experiments case create --experiment EXPERIMENT_ID --benchmark BENCHMARK_ID
uv run jaull experiments case list
uv run jaull experiments case show CASE_ID
uv run jaull experiments case validate CASE_ID --json
uv run jaull experiments case export CASE_ID
uv run jaull experiments case bundle validate BUNDLE_DIRECTORY --json
```

`validate` checks that the records and files a case names actually agree with each
other, rather than trusting that they were assembled correctly. `bundle validate`
does the same for an exported directory **without** the local experiment stores, so a
case received from another machine can be checked before it is believed.

## `quality` — the GGUF evaluation pilot

Explicit, opt-in and bounded. These commands never download a model, build an image
or pull one. They need a trusted source checkout: `scripts/quality_eval_smoke.py` and
`pilot/quality_eval/` do not ship in the wheel. Full protocol and limits in
[the pilot](quality-evaluation-pilot.md).

```bash
uv run jaull quality setup --allow-dataset-download --json
```

Inspects the explicit host `llama-server` and its exact SHA256/build, the already-local evaluator
image and its contract label, and verifies the pinned dataset — downloading it only
with that explicit flag. Dataset consent is separate from GGUF download consent.
Setup remembers the shared paths and image; it never remembers consent, runs a model
or creates a record.

```bash
uv run jaull quality run \
  --artifact ARTIFACT.json --dataset-file validation.parquet \
  --llama-server /absolute/path/to/llama-server \
  --image jaull-quality-eval:gguf-v1 --output FRESH_DIR \
  --backend cpu --profile smoke --json
```

`--backend cpu|cuda|vulkan` selects evaluation placement independently of the normal
recommendation. Omit it for observed-hardware selection. CPU uses no GPU device and zero
GPU layers; explicit CUDA/Vulkan never silently falls back. GPU selection requires
runtime readiness, a uniquely confirmed device and full-device fit. Vulkan/B60 physical
validation remains pending. `--profile hellaswag100` selects the fixed 100-example subset.

Build the image first with `make setup` (GNU Make, uv, Docker daemon) or
`make docker-build`; `make sync` installs only Python. Neither Make target evaluates,
benchmarks, nor downloads model weights/evaluation datasets. The evaluator runs in Docker;
`llama-server` runs on the Linux/WSL host and is not included in the image. Native Windows
needs WSL for this pilot. CPU smoke has a 30-minute cap, CPU HellaSwag100 six hours;
startup and individual HTTP requests are bounded too.

New HellaSwag runs produce diagnostic schema-3 records (`observable-runtime-v2`) with
binary hash/build, device, effective flags/defaults, HTTP evidence and image identity.
Unknown response formats fail closed. Historical CUDA schemas 1/2 remain readable but are
not automatically comparable with new runtimes. IFEval retains its audited CUDA protocol.

Repeat `--artifact` to evaluate several GGUFs **sequentially**, one server and
container at a time, each into its own `run-NN/`. Existing output directories are
refused, never overwritten. Each completed, HTTP-validated snapshot is stored before
the next run begins; a failure stops later runs but keeps earlier records. Ctrl+C
lets the pilot finish cleaning up its own server and container first.

`--profile smoke` is a three-example plumbing check. `--profile hellaswag100` is
limited evidence. Neither is a general-quality verdict, and neither changes
recommendation ordering.

```bash
uv run jaull quality compare LEFT_ID RIGHT_ID --json
```

Compares two stored record IDs offline — no Docker, no GPU. Matching suite, dataset,
samples, evaluator, runtime, protocol and classification give accuracy, counts, the
paired difference and discordant outcomes. Any mismatch gives `NOT_COMPARABLE` with
reasons and no paired metrics. It never names a winner.

## `runtime install` — a llama.cpp build managed by Jaull

```bash
uv run jaull runtime install --backend vulkan   # or cuda, cpu
```

Downloads the official prebuilt llama.cpp archive for this OS and backend, from the single
build Jaull pins (`LLAMA_CPP_PINNED_BUILD` in `runtime/policies.py`), checks its SHA-256
against the pinned value before unpacking anything, and unpacks it into Jaull's data
directory. CUDA also installs the matching `cudart` runtime libraries. Running it again
reuses the existing install. The runtime locator then finds the build without PATH or
registration. Supported: Windows and Linux x64 with Vulkan, CUDA (12.x) or CPU; anything
else is refused, not guessed. Exit code 2 when the combination is not pinned or the
download fails verification.

`--latest` installs the newest upstream build (the highest `b<number>` tag on GitHub)
instead. Each file is still checked against the SHA-256 GitHub publishes for it, but Jaull
has not validated that build; the output says so. To move the pinned build after testing
one, `scripts/llama_cpp_catalog.py <tag>` prints the catalog to paste into
`runtime/policies.py`.

## `serve` — a model as a local OpenAI-compatible server

```bash
uv run jaull serve start <repo> -q Q4_K_M                         # this PC only, 1 user
uv run jaull serve start <repo> -q Q4_K_M --users 8 --context 131072 --lan
uv run jaull serve cert                                            # self-signed HTTPS certificate
uv run jaull serve status
uv run jaull serve monitor            # JSON lines, one a second (the desktop app's monitor)
uv run jaull serve stop
```

`start` resolves, downloads and verifies the GGUF like `run`, then sizes a `llama-server`
for `--users` people at once (default 1) with up to `--context` tokens each (default
32768). With one user the server gets that context. With more, the KV cache is one shared
pool (`--kv-unified`): any user can reach the full context, and the pool is as large as
fits, up to everyone at full context. The bytes come from the memory estimator; a server
may plan at most 87.5 % of the GPU memory the scan reports (`SERVE_GPU_MAX_USAGE_FRACTION`,
a hypothesis from two runs on the B60, see `docs/TFG/concurrencia-b60.md`), and on CPU
only `comfortable` or `compatible` estimates are served. A request that does not fit is
refused with the largest context that does. GPU offload to RAM is not served.

The plan also prints the largest context per person this machine can serve with that
model and number of users, found with the estimator and never above the context the model
declares (read from the GGUF header). Asking for more than the model declares is refused.

`--shared-context` keeps the pool at exactly `--context` tokens instead of growing it: one
person can use all of it, and several people split it as they use it. It needs much less
memory than everyone at full context. The price: when the conversations together outgrow
the pool, llama-server queues nothing and ends every running request at once with
"Context size has been exceeded", not only the longest (measured on an Arc Pro B60,
[`docs/TFG/concurrencia-b60.md`](TFG/concurrencia-b60.md)). The plan says so whenever the
pool is smaller than everyone's full context.

The server starts detached, and `start` waits until `/health` answers. Defaults:

- Listens on `127.0.0.1` only. `--lan` listens on every interface and prints a firewall
  rule limited to the local subnet (`New-NetFirewallRule ... -RemoteAddress LocalSubnet`
  on Windows, `ufw` with the detected subnet on Linux). Jaull never applies it. Inside WSL it prints no rule and warns instead: WSL's network is internal to the PC and a phone cannot reach it, so run Jaull in Windows.
- A random API key, stored in Jaull's data directory (`serve/api-key`, mode 0600), passed
  with `--api-key-file` so it never appears in the process list or the start script, and
  printed once.
- `--no-webui` unless `--web-ui` is given. With `--web-ui` the llama.cpp chat page is
  served at the root URL. It still needs the API key, entered in its settings. The log
  level stays at the default, which does not write prompts.
- `--metrics` (aggregate counters) always, and `--slots` (token counts per conversation)
  only on a build checked to expose no conversation text there
  (`LLAMA_SERVER_SLOTS_VERIFIED_BUILDS`, today b11889). Both need the API key. Any other
  build runs with `--no-slots`. They feed the server monitor in the TUI, which also stops
  reading `/slots` if an answer ever carries text.
- HTTPS is on by default when sharing with `--lan`, and off for this PC alone, where
  nothing leaves the machine. `--https` and `--no-https` choose it either way. With no files
  given, `start` makes the self-signed certificate (or keeps the one `jaull serve cert`
  made, renewed first if it expired); `--tls-cert` and `--tls-key` give files of your own
  and win, and cannot be combined with `--no-https`. Shared with `--lan --no-https`,
  `start` warns that prompts, answers and the API key cross the network unencrypted. Whenever the server is shared it also says that slots are parallel lanes,
  not separate users: everyone shares one key and nothing keeps one person's
  conversations apart from another's. llama-server only reads a certificate, it does not
  make one: `jaull serve cert` writes a self-signed one (`serve/tls/server-cert.pem` and
  `server-key.pem`, the key mode 0600, valid for a year) for this PC's network address, its
  name, `localhost` and `127.0.0.1`, and prints the flags to use it. Running it again keeps
  the existing certificate, so clients that trust it keep working, and says if the PC's
  address is no longer covered; `--renew` replaces it, and so does running it after it
  expired. A self-signed certificate encrypts the traffic but nothing trusts it by itself: a
  browser warns once, and a program needs the certificate file marked as trusted. Setup has
  an **Encrypt the connection (HTTPS)** checkbox that does the same.

  A client must also use one of the addresses the certificate covers. From WSL, opencode
  must connect to the PC's network address (`192.168.x.x`, which the `opencode.json` that
  Jaull writes already uses), not to the address WSL reports for Windows (`172.x`, the
  gateway): that one is not in the certificate and curl fails with "no alternative
  certificate subject name matches target host name", even with the certificate trusted.
  Windows trusting the file does not make WSL trust it: pass it with
  `NODE_EXTRA_CA_CERTS` using the `/mnt/c/...` path. If the router gives the PC another
  address, the certificate no longer covers it: `jaull serve cert --renew`.

  Once that certificate exists, `serve start` reuses it (renewed first if it expired).
  Files given by hand win, and deleting `serve/tls` makes a new one the next time HTTPS is on. The year is
  deliberate: a shorter life adds little, because the key sits next to the API key, which
  never expires, and a certificate that keeps changing teaches people to accept the browser
  warning, the only sign of someone in the middle. Use `--renew` if someone who had access
  to the server leaves, or the key may have leaked (and change the API key too). Every
  client must then trust the new file and the server must be restarted: llama-server reads
  the certificate when it starts, so a server left running past the expiry keeps serving the
  old one (not verified).
- llama.cpp's prompt cache stays on (upstream default): the start of each conversation is
  reused on the next turn and idle conversations are kept in system RAM. Jaull sizes that
  RAM ceiling (`--cache-ram`) at start: the RAM free now, minus what the model itself puts
  in RAM, minus 20 % of the total left to the rest of the PC, up to llama.cpp's own 8 GiB
  default. Under 512 MiB the RAM cache is turned off. The plan prints the figure. The
  20 % is a product decision, not measured. `--no-prompt-cache` passes `--no-cache-prompt --cache-ram 0`: nothing
  stays in memory after a request, and a faster reply can no longer show that someone sent
  the same beginning, but every turn reprocesses the whole conversation, which is much
  slower on long chats.
- On a dedicated Intel GPU (Arc) **on native Windows** the server gets `--sleep-idle-seconds 45`: after 45 s
  without requests llama-server releases the model from the GPU. On the B60, an idle card
  had its VRAM copied into system RAM after ~70 s, which froze a PC without the RAM for it;
  releasing the model first avoided it (`docs/TFG/DECISIONS-2.md`). Reported on other
  Intel cards in forums, not tested here, and the cause was never confirmed. The cost is
  that the first request after a pause reloads the model (about 33 s with a 7,700-token
  conversation on the B60). `--sleep-idle N` sets the seconds on any GPU, `--sleep-idle 0`
  turns it off. Integrated Intel graphics and CPU servers do not get it, and neither does
  a server inside WSL: the mitigation was only measured on native Windows. Under WSL2 with
  Dozen (Qwen3-Coder 30B on the B60) the model went to sleep after about 93 s, not 45, and
  the PC still filled its RAM and lagged; `--sleep-idle N` is still available there if you
  want to try it.
- On native Windows, when the whole model fits on the GPU, the server reads the file with
  `-lm dio` (direct I/O). By default llama.cpp maps the GGUF into system RAM even though every
  layer ends on the card: on the B60 free RAM went from 13 to 0.1 GB in 10 s, and with
  `-lm dio` the server stayed at about 0.4 GB resident (8 runs, `docs/TFG/DECISIONS-2.md`).
  It was not compared for generation speed. `--load-mode` chooses another mode (`mmap`, ...)
  and `--load-mode default` gives llama.cpp's own back. Linux, WSL, CPU servers and models
  that do not fit on the GPU do not get it: it was not measured there.
- Port 8090 (`--port` to change it). A busy port is refused with a free one suggested.

`start` also writes `serve/start-server.sh` (`.bat` on Windows) with the same command,
to start the server by hand, and `serve/opencode.json`, a ready configuration for the
[opencode](https://opencode.ai) coding agent: the server's URL (the network one with
`--lan`), the API key, the model name and a context limit. It holds the key, so it is
mode 0600 and goes to `~/.config/opencode/opencode.json` on the PC that runs opencode,
never into a project folder. The limit is the context per person, except with a pool that
can overflow: then it is half the pool (`SERVE_CLIENT_POOL_SHARE`, a heuristic, not
measured), so the agent alone cannot fill it and end everyone's chat. The answer limit is
8192 tokens, at most a quarter of that context. `--backend` overrides the detected backend; the server binary
comes from the managed build of that backend, or from the located llama.cpp. When the
pinned llama.cpp build is more than 30 days older than upstream's newest, `start` prints a
note (GitHub is asked at most once a day; without network there is no note).

If this PC has opencode (the `opencode` command, or its config folder
`~/.config/opencode`, or `$XDG_CONFIG_HOME/opencode`), `start` also adds the server to it,
pointing at this PC's own address. Only the `jaull` provider is written: your other
providers and settings are untouched and your default `model` is kept (a config without
one gets the server's; otherwise pick it with `/models`). The `jaull` entry always holds
the model being served now, so starting another model replaces the previous one, and a
default that named the previous one (`jaull/…`) follows the new one; a default from any
other provider is never moved. Before the first change the file
is copied to `opencode.json.jaull-backup`, and the result is mode 0600 because it now
holds the API key. A file that cannot be edited safely (it has comments, an
`opencode.jsonc` exists, or an unexpected shape) is left alone and `start` says so; copy
`serve/opencode.json` into it yourself. `--no-opencode-config` skips all of this. The
location is the one opencode documents for its global config; it was not checked against
a running opencode here. With HTTPS and a self-signed certificate, opencode needs the
certificate to be trusted (for example `NODE_EXTRA_CA_CERTS`), which Jaull does not set.

`stop` checks that the saved PID is still the `llama-server` Jaull started (same
executable, and same start time or same command line, because under WSL2 the start time
can move when the clock is corrected) before stopping it. `status` exits 0 when the server is running and
ready, 1 otherwise. Exit codes of `start`: 2 invalid reference or TLS options, 3 unknown
quantization, 4 artifact error, 5 the server did not start (busy port, already running,
early exit or no `/health` in time, with the last log lines), 6 it does not fit or could
not be planned.

### Server on Windows, opencode in WSL2

WSL2 has its own network and cannot reach `127.0.0.1` of Windows, so a server that listens
only on this PC is not reachable from a client inside WSL2. This is what worked for one person
on a Windows PC with an Arc Pro B60 (`docs/TFG/valoracio-usuari.md`):

1. Start the server on Windows with `--lan`, so it listens on all interfaces. Add
   `--no-https` if you do not want to set up the certificate; otherwise follow the
   certificate notes above (`NODE_EXTRA_CA_CERTS` with a `/mnt/c/...` path).
   `uv run jaull serve start <repo> --lan --no-https`.
2. Point opencode in WSL2 at the PC's network address (`192.168.x.x`), not at the address WSL2
   reports for Windows (`172.x`). Jaull writes that address into `serve/opencode.json`, but it
   only edits the opencode config of the system it runs on, which is Windows here. Copy the
   file into `~/.config/opencode/opencode.json` inside WSL2 yourself, merging by hand if you
   already have one.
3. `--lan` prints a firewall rule limited to the local subnet. If only WSL2 needs to connect,
   an administrator can narrow it by replacing `-RemoteAddress LocalSubnet` with
   `-RemoteAddress 172.16.0.0/12`, the range WSL2 usually picks (check yours with `ip addr` in
   WSL2). That exact rule has not been tested here (**not verified**).

`--lan` listens on every interface of the PC: only the firewall rule keeps other computers
out, and Jaull never applies it. With `--no-https` the API key and the prompts are not
encrypted. Between WSL2 and Windows that traffic should stay inside the PC, but anyone else the
rule lets in could read it. A mode that does all this in one step, limited to WSL2 and with
HTTPS off by default, is designed and not built.

## `doctor` — environment health

```bash
uv run jaull doctor
```

Checks the Python version, internet and Hugging Face reachability, the NVML library and
NVIDIA GPU, the detected accelerators, the preferred compute backend, the local llama.cpp
runtime, the Transformers/PyTorch runtime, execution readiness for the selected backend,
CPU fallback and whether the cache directory is writable.

This is the fastest way to produce a hardware/runtime report for a
[hardware validation issue](../CONTRIBUTING.md#run-jaull-on-hardware-we-do-not-have).

## `ui` — interactive terminal UI

```bash
uv run jaull ui
```

Launches a full-screen Textual application on the **Welcome** screen, which offers *Start
guided analysis* or *Advanced tools*.

The guided path runs **Hardware analysis → Requirements wizard → Model discovery →
Recommendations**, with real progress checklists (a step turns green when its operation
actually returns) and a Cancel that stops the search safely. From the results you can
compare recommendations, open technical details, export a JSON + Markdown report, or move
on to the execution paths of a recommendation — where a plan can be run, validated or
benchmarked.

Advanced tools keeps the **Scan**, **Inspect**, **Estimate**, **Doctor** and
**Evaluate local GGUF quality** screens. Same services, same numbers as the CLI.

Global bindings: `h` home, `s` scan, `i` inspect, `e` estimate, `d` doctor, `esc` back,
`q` quit.

All network calls and blocking probes run in worker threads, so the interface stays
responsive while a search, a download or an execution is in flight.
