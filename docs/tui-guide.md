# The terminal interface, screen by screen

Every screen and button of `jaull ui`. The [screen gallery](ui.md) has more screenshots.

## The workflow in the terminal

The TUI opens on a menu: the guided analysis, the local server setup, the individual tools
and a screen to free disk space:

![Welcome screen with guided and advanced entry points](assets/tui-welcome.svg)

Guided mode starts with a hardware scan. Each checklist line turns green when its probe
actually returns — there is no fake progress — and the detected profile replaces the
checklist in place when the scan finishes:

![Hardware analysis with the detected profile](assets/tui-hardware-done.svg)

Then six or seven plain-language questions, depending on the selected task:

![Requirements wizard](assets/tui-wizard.svg)

The best match leads, with the alternatives compressed to one line each:

![Ranked recommendations](assets/tui-results.svg)

From a recommendation you reach its execution paths: the artifact variants and runtimes
that could actually run it, each labelled with how much evidence stands behind it —
estimated, ready, validated or benchmarked:

![Execution paths for a recommendation](assets/tui-paths.svg)

Validation runs the plan for real and compares the prediction against the observation:

![A successful validation run](assets/tui-validation-success.svg)

More screens — search, run history, failure states, the memory estimate view — in
[docs/ui.md](ui.md).

> Screenshots are regenerated with `uv run python scripts/capture_screenshots.py --size 150x42`
> (headless, no network, no llama.cpp).


## What each button does

Nothing in the TUI downloads a model, starts a container or runs a model until you press a
button that says so, and downloads always need their own checkbox. Keys: `Esc` goes back,
`q` quits, `↑/↓` (or `j/k`) move between recommendations.

### Welcome and search

| Button | What it does |
|---|---|
| **Guided analysis** | Scans the hardware, asks the questions, searches the Hub and ranks plans. |
| **Advanced tools** | Opens the individual tools: Scan, Inspect, Estimate, Doctor and Evaluate local GGUF quality. |
| **Set up a local server** | Five steps on one screen: backend, llama.cpp (with an install button), who can connect and how much context, the model, and **Start server**. The newest feature: tried on three machines, see [STATUS.md](../STATUS.md). |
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
[external IFEval run on the B60](ifeval-b60-prova.md) is separate evidence.
See [setup and reproducible examples](quality-evaluation-pilot.md).

### Typical loop

1. Search with the priority you care about.
2. **Evaluate candidates** → **Start evaluation** (or **Benchmark** a single plan).
3. **Recompare** to see what the new evidence would change, or search again to apply it.
4. **Free disk space** when the models are no longer needed.
