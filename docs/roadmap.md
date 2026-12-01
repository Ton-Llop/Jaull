# Where Jaull is going

What is implemented, what is experimental and what is planned. [STATUS.md](../STATUS.md) has the current state.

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
[docs/TFG/concurrencia-b60.md](TFG/concurrencia-b60.md) and the table in
[Serve a model for your team](serve.md)). Loading and warm-up stay separate
from request measurements. Turning them into a repeatable command, and into a sustainable
capacity estimate, is not done; see [the current status](../STATUS.md).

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

Controlled concurrent-load experiments have been run on the [RTX 2060](../validation/2060-1vs2vs4-users/)
and [Intel Arc Pro B60](TFG/concurrencia-b60.md). They are experimental evidence,
not an automated deployment verdict. See also the
[RTX 2060 offload campaign](TFG/resultados-offload-2060.md) for the difference between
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
