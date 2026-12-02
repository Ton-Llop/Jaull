# Serving a model for your team

What `jaull serve` and **Set up a local server** do, and what was measured. The option reference is in [cli.md](cli.md#serve--a-model-as-a-local-openai-compatible-server).

![The desktop app: set up a local server for two people, start it, chat, and watch the Server monitor](assets/serve-demo.gif)

*The Windows desktop app: Qwen3-4B for two people with the largest context that fits, started on
this PC. The monitor opens by itself; a question in the chat shows up there as one person being
answered, its writing speed and the context it uses. Waits are sped up; the speeds on screen are
real. The red warning is real too: little RAM was free while recording.*

Jaull can also leave the model running for the people who need it. The **Set up a local
server** screen does it step by step and shows the largest context your machine can serve
for the model you pick:

![Set up a local server, right after starting it](assets/tui-setup.svg)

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
(`jaull serve cert` makes it, and [docs/cli.md](cli.md#serve--a-model-as-a-local-openai-compatible-server)
explains the WSL case).

On native Windows, Serve defaults to direct I/O (`-lm dio`) when the model fits entirely
on the GPU. On the CPU it loads without memory mapping (`-lm none`) on every system. The dedicated Intel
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
in [docs/TFG/concurrencia-b60.md](TFG/concurrencia-b60.md).

Setup probes the selected `llama-server` itself, then checks its SHA-256 and device
binding again before starting. A changed binary or device requires preparing the server
again. A live process is only shown as ready when its health check succeeds.
Generated start scripts launch directly; use `jaull serve start` to repeat these checks.
