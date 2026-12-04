# Limitations

What Jaull deliberately does not do, and where its numbers stop being trustworthy. Most of
these are design decisions rather than bugs; where something is simply not built yet, the
README roadmap says so.

## Scope

- HellaSwag quality evaluation supports a diagnostic CPU/CUDA/confirmed-Vulkan contract
  (schema 3), but CPU/Vulkan physical validation remains pending. CUDA results from the
  historical audited build remain distinct. IFEval ranking still requires its audited
  CUDA protocol. Native Windows evaluation requires WSL; this pilot does not bridge a
  Windows GPU into WSL or install a host `llama-server`. CPU smoke/100-example runs are
  bounded at 30 minutes/six hours and can time out even if the model fits memory.

- `scan`, `inspect`, `estimate`, `doctor`, the TUI's analysis screens and guided
  recommendations **never** download model weights or run inference. Only `jaull run`,
  validation and benchmarking do, and only when explicitly asked.
- Text generation only. Image, audio and speech models are out of scope for now and are
  filtered out of discovery.
- No hardware-purchase recommendations.
- `document_qa` recommends a text model suitable for a future RAG system. No embeddings,
  vector store or retrieval are implemented.

## Hardware

- Accelerator memory reaches the estimate through two views, merged in
  `domain/hardware.py`: `gpus` (NVML, NVIDIA) and `accelerators` (the backend-neutral
  view). `planning_accelerator_memory_bytes` takes the largest *capacity* and drives
  discovery's shortlist; `available_accelerator_memory_bytes` takes the largest *observed
  availability* and is what the estimator and Hardware Fit consume. Capacity is never
  substituted for availability: a device that only reports its total size can be
  shortlisted but cannot claim a run-now budget.
- Non-NVIDIA detection depends on `vulkaninfo`. Without it, only CPU and NVIDIA paths are
  visible.
- **The Vulkan probe itself reports device identity and backend availability, not device
  memory.** The memory figure for a Vulkan-detected card is read from Linux DRM sysfs
  (`/sys/class/drm/card*/device/mem_info_vram_total`, and `mem_info_vram_used` when the
  driver exposes it), matched by PCI vendor and device ID. This means memory-based
  compatibility on AMD works on **Linux with an amdgpu-style driver only**. For a discrete
  device that source does not cover (Windows, Intel), Jaull reads the full `vulkaninfo`
  report: the largest device-local heap is the capacity, and a `VK_EXT_memory_budget`
  budget, when the driver prints one, is the availability. That budget is an OS/driver
  allowance for the process, not measured free memory, and the reading is **unverified on
  real Intel hardware**. Apple accelerators, and two identical cards matching the same
  PCI IDs — Vulkan's summary carries no PCI bus ID, so an ambiguous match is discarded
  rather than guessed — still report no memory and fall back to system RAM. Windows adapter
  RAM (`Win32_VideoController.AdapterRAM`, a 32-bit field) is never used. See
  [vulkan-windows-wsl2.md](vulkan-windows-wsl2.md).
- **Windows and WSL2 are different environments.** WSL2 does not inherit Windows' Vulkan
  support: without a usable Vulkan device inside the distribution Jaull reports that and
  selects CPU, and it does not run a Windows runtime on WSL2's behalf (no bridge is
  implemented). Windows-native Vulkan detection needs `vulkaninfo`; the Windows adapter
  listing alone identifies an adapter but confirms no backend.
- Shared-memory accelerators are deliberately excluded from both figures: their capacity
  *is* system RAM, not a second pool.
- **A machine whose only accelerator shares memory with the CPU (a Ryzen iGPU, say) is
  checked as one pool against available system RAM, and Jaull does not model a limit on
  how much of it the GPU may use.** The fit is reported as `CPU_RAM` on `UNIFIED_MEMORY`
  (`estimator/hardware_fit.py`), so a model can be marked as fitting when the GPU could
  not map that much. A user reported that on Linux the AMD driver lets the GPU use only
  about half of RAM by default, with a tool (`amd-ttm`) to change it; that figure is
  **unverified**, and nothing here has been run on a Ryzen machine. A later fix would read
  the real limit from the system (the amdgpu GTT size, probably through sysfs, whose exact
  file names are also unchecked) and take the smaller of that and RAM, rather than assume a
  fraction of RAM.
- **Memory assigned to an integrated GPU in the BIOS is not detected** (issue #32). With 96 GB
  given to the GPU and 32 GB left as RAM, Jaull sees only the 32 GB. `JAULL_GPU_MEMORY_GIB`
  (or the field on the desktop app's Hardware screen) gives the integrated GPU that memory by
  hand; it was checked on a laptop's Radeon iGPU with `jaull scan` and `jaull estimate`, not
  on an APU with a real carve-out.
- A software renderer (llvmpipe and similar, common under WSL) proves the Vulkan API is
  present, not that a usable accelerator exists. It is recorded as a software renderer and
  not selected as a backend.
- **The HIP/ROCm execution path is implemented but has never been validated on real
  hardware.** Backend detection, selection and the llama.cpp launch path exist and are
  unit-tested; no measurement on an AMD GPU backs them. Treat any HIP result as unverified
  until a physical run exists. The same caveat applies to Vulkan execution, which has been
  exercised only through a user-reported detection bug and automated tests with synthetic
  output, not through a measured run. Device matching for Vulkan is stricter than for CUDA
  and HIP (a card is pinned or marked ready only when the runtime's device is shown to be
  the selected accelerator; a plan whose device is unidentified or absent is blocked in
  the TUI, and Run and Benchmark re-check the freshly prepared plan before launching; the
  explicit CLI command `jaull run` has no readiness check, for any backend), physical VRAM
  comparison against a prediction stays
  `NOT_COMPARABLE`, and no Vulkan peak-memory telemetry exists: `peak_vram_bytes` is
  absent for Vulkan runs.

## Estimation

- KV cache assumes classic MHA / GQA, with `sliding_window` as the only refinement. MLA and
  multimodal composites produce a warning and confidence `unknown`, not a number. A
  Mixture-of-Experts model gets the same formula (its experts do not change the KV cache) with
  confidence `medium`, because it has not been validated against a MoE run; its weights and
  expert placement are still not modelled.
- Runtime overhead, device reserve and safety margin are heuristics, centralised in
  `estimator/policies.py` and explicitly tagged `ASSUMED`.
- Weight bytes for theoretical dtypes ignore scales and block metadata (typically under
  10% for real quantized formats); that path is tagged `DERIVED`, not `EXACT`.
- Per-transformer-block offloading **is** modelled, but only as a placement,
  not as a measured runtime layer cost. `HardwareFitResult` reports a mode, a
  `gpu_transformer_blocks` / `total_transformer_blocks` split and a per-pool
  byte breakdown, and travels on `MemoryEstimate.hardware_fit`.
- `WeightEstimate.transformer_block_decomposition` now separates an estimated
  transformer-block aggregate from estimated non-block weights when a supported
  dense config is complete. The split is derived from parameter fractions, not
  GGUF tensor bytes; mixed tensor quantization, alignment and omitted small
  tensors can differ from it. Hardware Fit now uses GPU-heavy and RAM-heavy
  endpoints for the unknown non-block share, requiring both pool maxima to fit.
  These are conditional planning bounds, not measured tensor allocations, and
  can reject placements a particular backend could execute. The enclosing
  breakdown describes the GPU-heavy endpoint; optional bounds carry the host
  maximum. Do not add maxima from different endpoints. Duplication, staging and
  uneven tensor/block sizes remain outside this model. GPU/host physical point
  comparisons remain unavailable for an uncertain non-block split.
  `gpu_transformer_blocks` is a runtime-agnostic planning
  estimate, not a promise about what a backend will pass to `--n-gpu-layers`.
- The KV cache is placed **proportionally to the blocks**, which is the generic
  default rather than a guarantee. A runtime may keep the cache entirely in host
  memory, quantize it separately, or page it; none of that is modelled here, and
  a backend that can do so should refine the placement in its own adapter. The
  proportional rule was validated on one model, one build and one GPU.
- **Hardware capacity is not the same thing as current memory occupancy**, and Jaull only
  models the second. The fit is computed against *available* VRAM and RAM at scan time, so
  the same machine answers differently depending on what else happens to be running.
  Measured against llama.cpp on an RTX 2060, NVML reported 4599 MiB free while llama.cpp
  saw 5095 MiB — a ~496 MiB gap large enough to flip a verdict near the boundary. Planning
  ("could this machine ever run this model?") and running now ("can it start this minute?")
  need different budgets; final estimation still answers the run-now question, while the
  discovery shortlist intentionally uses physical capacity for coarse preselection. Not yet
  resolved.
- GGUF header reads are HTTP-Range based and capped at 8 MiB. If the header is not inside
  that prefix, enrichment gives up rather than reading further.
- Gated base models require `HF_TOKEN`; without it, enrichment degrades to GGUF-only.
- `diffusers` and `onnx` analyzers only list relevant files; sub-configs and opsets are not
  parsed.
- **No estimate substitutes for a real benchmark.** Use `estimate` to filter candidates, not
  to accept or reject models blindly.

## Recommendation

- **No performance is predicted.** The ranking is about whether a model *fits* and *matches
  the task*, never how fast it will run. The concurrency answer is a memory multiplier plus
  a ranking signal — not a capacity model.
- The requirements wizard captures task and workload mode, not service objectives. The
  optional workload profile can record a minimum generation rate and maximum TTFT, but
  Jaull does not yet qualify a plan against either SLO or run a concurrent load test.
- A guided run takes minutes, not seconds. Deep inspection covers up to 12 repositories,
  each costing a metadata round-trip and (for safetensors repos) a header read per shard.
  Inspection runs with a bounded concurrency of four; a cold run against the live Hub was
  observed at roughly 5–10 minutes on a home connection. Repeated analyses can use the
  persistent model-analysis cache, and repeated safetensors metadata lookups within one
  run are memoized, but the search can still be cancelled at any point.
- Which candidates get deep-inspected is decided by a heuristic, including a parameter count
  read from the repository name (`...-7B-Instruct`). That heuristic only orders the
  inspection queue — it never becomes a reported number.
- Model families are only merged on evidence. A GGUF conversion is grouped with its original
  when the model card declares `base_model`; without that declaration both may appear
  separately, because guessing from similar names would silently merge genuinely different
  models.
- Task matching is keyword-based. It reads repository names and tags, so an unconventionally
  named model can score lower than it deserves.
- Search quality depends on the Hub's own search. Some queries return very little, and the
  ranking can only work with what came back.
- License classification is conservative and metadata-derived. It is not legal advice.

## Execution

- The CLI `run` path is limited to single-file GGUF artifacts through a local `llama-cli`.
  Multipart GGUF is rejected explicitly.
- Transformers execution exists only through the TUI, via an isolated Python worker.
- Runtime recommendations shown by `estimate` and by guided mode are **generated, not
  executed**, and assume a standard runtime install.
- Preliminary llama.cpp layer selection still uses an aggregate block approximation.
  Prepared local launches can use actual GGUF tensor descriptor sizes, but only for the
  verified `689e227db` build, dense `qwen2` with separate input/output tensors and one
  confirmed discrete CUDA GPU. Unknown builds, layouts and tensor types fall back with
  a reason. This does not yet generalize to tied output weights, MoE, multi-GPU or other
  backends. See [local launch refinement](estimation.md#optional-local-gguf-launch-refinement).
- Tensor descriptors give stored bytes, not physical CUDA allocations. The local reader
  neither reads payloads nor rehashes the artifact; it relies on artifact preparation's
  verification, checks file bounds and detects size/mtime changes during inspection.
  A same-size replacement after verification is not ruled out by this reader alone.
  Runtime allocation, repacking, buffers and concurrent VRAM use can still cause a launch
  failure. The existing reserve/headroom remain heuristics, not an OOM guarantee.
- The vLLM shortlist is intentionally narrow. The real support matrix is broader; consult
  vLLM's documentation if your architecture is not listed.
- Peak RAM is sampled every 50 ms, so very short spikes may be underestimated.
- Downloads do not stream byte-level progress yet.

## Measurement and comparison

- Current Transformers benchmarks use `transformers_isolated_inference_v3`, with
  synchronized GPU timings and initial prefill excluded from steady-state decode.
  Historical v2 records remain readable, but their unsynchronized GPU timings are
  not current recommendation performance evidence. This is a single-device
  microbenchmark, not a multi-GPU timing protocol.
- Failed benchmarks remain diagnostic records, not throughput evidence. A zero-throughput
  baseline has no defined relative throughput ratio; comparison reports the limitation
  rather than assigning a zero ratio.
- Benchmarks measure single-process throughput. There is no load generator, no concurrency
  sweep, no capacity curve and no sustainable-concurrency estimate.
- VRAM prediction vs observation is compared only when the estimate carries a hardware fit
  with a device-specific prediction and the execution path used an unambiguous GPU setup.
  The predicted side is `gpu_physical_bytes` — weights, KV cache and runtime overhead —
  with the device reserve and safety margin removed, because those are capacity policy and
  no process allocates them. Partial llama.cpp offload is currently
  `methodologically_unavailable`: `HardwareFitResult` reports runtime-agnostic transformer
  blocks, while llama.cpp `--n-gpu-layers` uses backend-specific offload units.
  Transformers, which decides device placement internally and exposes no equivalent flag,
  is always reported that way.
- Runtime overhead stays inside the compared figure even though it is a coarse `ASSUMED`
  heuristic. It models allocations that really happen (allocator, compute and activation
  buffers), so its error is a calibration result rather than a methodological mismatch —
  but expect it to dominate the reported error until it is calibrated.
- **Process-attributed VRAM cannot be measured on a consumer GPU in WDDM mode**, which is
  every GeForce driving a display on Windows — and the same card seen from WSL2. NVML lists
  the running processes but reports `usedGpuMemory` as unavailable for all of them, so
  `ExecutionObservation.peak_vram_bytes` is `None`. Measured on this project's RTX 2060 (driver 616.92): from
  Windows, NVML returned 31 processes with `usedGpuMemory = None` for every one and
  `nvidia-smi --query-compute-apps` printed `[N/A]` in the memory column; from WSL2 the
  same query returned an empty list while a CUDA process held ~1.9 GiB. `nvidia-smi -q`
  reports `Driver Model: WDDM`. This is a platform limit, not a missing feature: it does
  not improve by switching between WSL and native Windows, and it will not improve on
  another consumer GPU operating under the same WDDM constraints. A datacenter GPU on Linux
  without a display attached does report per-process memory. Device-wide memory readings
  remain available, but they include every other consumer on the card and are not comparable
  with a planning budget.
- **A second observation source exists where the driver has none.** llama.cpp prints the
  buffers it allocated (`CUDA0 model / KV / compute buffer size = …`), and
  `runtime/llama_cpp_memory_report.py` parses them into
  `ExecutionObservation.runtime_allocation`. The comparison prefers NVML when the driver
  attributes memory to the process and falls back to this report otherwise, recording
  which one it used in `MetricComparison.source` and flagging the fallback with
  `driver_confirmed = False`. The two are **not** equivalent: the runtime reports what it
  asked for and enumerated, which is strictly less than what the driver charged — it
  cannot see the CUDA context or anything the allocator took on its own. A host-pinned
  `CUDA_Host` buffer is host memory despite the prefix and is excluded from the device
  total.
- The per-component VRAM breakdown (`PredictionComparison.vram_components`) pairs predicted
  weights against the model buffer and predicted KV against the KV buffer as `DIRECT`
  comparisons. Predicted runtime overhead against the compute buffer is marked `PROXY` and
  **must not be used to calibrate the overhead heuristic**: the heuristic covers the CUDA
  context and allocator behaviour that the compute buffer does not report, so their
  difference does not measure how wrong the heuristic is.
- RAM comparison is only available for CPU-only or non-offloaded configurations. Under
  offload the obstacle is not a missing host/device split — `HardwareFitResult` carries
  `ram_weight_bytes`, `ram_kv_cache_bytes` and `ram_overhead_bytes` — but the measurement:
  llama.cpp maps the whole model file, and the pages it reads to upload weights to the
  device stay resident, so peak RSS tracks the artifact rather than the placement. The
  B001-R4 baseline measured 4723 MiB of peak RSS with 24 of 29 units offloaded and 4724 MiB
  with all of them, against a predicted host share of 1742 MiB and a 4466 MiB artifact. RSS
  did not move when the placement did, so comparing the two would report a ~171% error that
  describes the page cache, not the memory model.
- Benchmark comparison deliberately produces no single winner score, and warns instead of
  ranking when records come from different machines or methodologies.

## Interface

- The TUI runs on Windows, Linux and WSL, but glyph rendering (borders, shading, colours)
  depends on the terminal — Windows Terminal, WezTerm and iTerm2 give the best result.
- Two screens carry animated artwork: the home screen's sea, and the lane of water the
  shark patrols while the search runs. Both are decorative — nothing that reports a
  number depends on either, and both draw nothing at all when the layout leaves them no
  height.
- Both are drawn in quadrant blocks (U+2596–U+259F), which buy twice the horizontal
  resolution of a half-block but are less universally present in fonts than `▀` is. A
  font without them renders those bands as replacement boxes.
- Both also assume a 24-bit colour terminal: they are per-cell foreground/background
  gradients, and on a 256-colour terminal Rich will quantize them to something flatter.
- They animate for as long as their screen is open. The sea costs a few percent of one
  core at 110x32 and around ten at 200x40; the search lane is far cheaper, under one
  percent at 110x32 and about two on a 200-column terminal, and what it overlaps with is
  a search that spends its time waiting on the network. Every other screen is static.
