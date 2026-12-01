from __future__ import annotations

import json
import runpy
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from jaull.benchmarks.errors import (
    BenchmarkParseError,
    BenchmarkStoreError,
    BenchmarkUnavailableError,
    InvalidBenchmarkIdError,
)
from jaull.benchmarks.matrix import BenchmarkMatrixRequest, BenchmarkMatrixRunner
from jaull.benchmarks.storage import SCHEMA_VERSION, BenchmarkStore
from jaull.domain.artifacts import ModelArtifact
from jaull.domain.benchmarks import (
    BenchmarkFailureReason,
    BenchmarkGpuLayers,
    BenchmarkMeasurementKind,
    BenchmarkObservation,
    BenchmarkRecord,
    BenchmarkRequest,
    LlamaBenchBinaryStatus,
    LlamaBenchCapability,
)
from jaull.domain.estimation import EstimationConfidence
from jaull.domain.execution import ExecutionObservation, ExecutionRequest, ExecutionResult
from jaull.domain.hardware import (
    AcceleratorType,
    AcceleratorVendor,
    ComputeBackend,
    CpuInfo,
    HardwareProfile,
    MemoryInfo,
)
from jaull.domain.runtime import (
    LlamaCppBackendCapability,
    LlamaCppBackendCapabilityState,
    LlamaCppBinaryStatus,
    LlamaCppCapabilityReason,
    LlamaCppRuntimeCapability,
    LlamaCppRuntimeDevice,
    RuntimeBackendSelection,
    RuntimeBackendSelectionReason,
    RuntimeFlag,
    RuntimeFlagSource,
    RuntimeName,
    RuntimeRecommendation,
    SelectedAcceleratorRef,
)
from jaull.evaluation.benchmarks import aggregate_benchmark_records
from jaull.execution.errors import ExecutionFailedError
from jaull.runtime.llama_bench_capability import (
    enrich_capability_from_benchmark_output,
    inspect_llama_bench,
)
from jaull.runtime.llama_bench_parser import parse_llama_bench_output
from jaull.runtime.llama_bench_runner import (
    LlamaBenchRunner,
    build_llama_bench_command,
)

CPU_OUTPUT = """
load_backend: loaded CPU backend
| model                  | size | params | backend | ngl | dev  | test   | t/s           |
| ---------------------- | ---- | ------ | ------- | --- | ---- | ------ | ------------- |
| qwen2 3B Q4_K - Medium | 1.8G | 3.1 B  | Vulkan  | 0   | none | pp128  | 62.89 ± 5.75 |
| qwen2 3B Q4_K - Medium | 1.8G | 3.1 B  | Vulkan  | 0   | none | pp512  | 59.86 ± 2.19 |
| qwen2 3B Q4_K - Medium | 1.8G | 3.1 B  | Vulkan  | 0   | none | pp2048 | 55.61 ± 0.57 |
| qwen2 3B Q4_K - Medium | 1.8G | 3.1 B  | Vulkan  | 0   | none | tg128  | 14.08 ± 0.16 |
build: abc123
"""


VULKAN_OUTPUT = """
ggml_vulkan: found device Vulkan0
| model | size | params | backend | ngl | dev     | test   | t/s            |
| qwen  | 1.8G | 3.1 B  | Vulkan  | -1  | Vulkan0 | pp128  | 124.80 ± 10.23 |
| qwen  | 1.8G | 3.1 B  | Vulkan  | -1  | Vulkan0 | pp512  | 118.46 ± 3.80  |
| qwen  | 1.8G | 3.1 B  | Vulkan  | -1  | Vulkan0 | pp2048 | 97.45 ± 3.26   |
| qwen  | 1.8G | 3.1 B  | Vulkan  | -1  | Vulkan0 | tg128  | 10.81 ± 1.26   |
"""


CUDA_OUTPUT = """
| backend | ngl | dev   | test  | t/s          | model |
| CUDA    | 99  | CUDA0 | pp512 | 240.0 ± 4.0 | qwen  |
| CUDA    | 99  | CUDA0 | tg128 | 41.0 ± 0.5  | qwen  |
"""


def test_parser_extracts_cpu_rows_without_trusting_backend_column() -> None:
    measurements = parse_llama_bench_output(CPU_OUTPUT, repetitions=5)

    assert [(item.kind, item.tokens) for item in measurements] == [
        (BenchmarkMeasurementKind.PREFILL, 128),
        (BenchmarkMeasurementKind.PREFILL, 512),
        (BenchmarkMeasurementKind.PREFILL, 2048),
        (BenchmarkMeasurementKind.GENERATION, 128),
    ]
    assert measurements[1].mean_tokens_per_second == 59.86
    assert measurements[1].stddev_tokens_per_second == 2.19
    assert measurements[1].raw_backend == "Vulkan"
    assert measurements[1].raw_device == "none"


def test_parser_extracts_vulkan_and_cuda_rows_with_spacing_variants() -> None:
    vulkan = parse_llama_bench_output(VULKAN_OUTPUT, repetitions=5)
    cuda = parse_llama_bench_output(CUDA_OUTPUT, repetitions=3)

    assert vulkan[1].raw_device == "Vulkan0"
    assert vulkan[1].mean_tokens_per_second == 118.46
    assert cuda[0].raw_device == "CUDA0"
    assert cuda[0].kind is BenchmarkMeasurementKind.PREFILL


def test_parser_rejects_malformed_tps_and_missing_rows() -> None:
    malformed = """
    | test | t/s |
    | pp128 | very fast |
    """
    with pytest.raises(BenchmarkParseError):
        parse_llama_bench_output(malformed)

    with pytest.raises(BenchmarkParseError):
        parse_llama_bench_output("load_backend only\nno table")


def test_command_building_cpu_vulkan_and_cuda(tmp_path: Path) -> None:
    model = tmp_path / "model with spaces.gguf"
    model.write_bytes(b"gguf")

    cpu = build_llama_bench_command(
        "llama-bench",
        BenchmarkRequest(
            artifact=_artifact(model),
            runtime=_runtime(ngl=0),
            backend=ComputeBackend.CPU,
            device="none",
            gpu_layers=BenchmarkGpuLayers.count_layers(0),
        ),
        threads=6,
    )
    assert cpu[cpu.index("-dev") + 1] == "none"
    assert cpu[cpu.index("-ngl") + 1] == "0"
    assert cpu[cpu.index("-p") + 1] == "128,512,2048"

    vulkan = build_llama_bench_command(
        "llama-bench",
        BenchmarkRequest(
            artifact=_artifact(model),
            runtime=_runtime(ngl=-1),
            backend=ComputeBackend.VULKAN,
            device="Vulkan0",
            gpu_layers=BenchmarkGpuLayers.full(),
        ),
        threads=6,
    )
    assert vulkan[vulkan.index("-dev") + 1] == "Vulkan0"
    assert vulkan[vulkan.index("-ngl") + 1] == "-1"

    cuda = build_llama_bench_command(
        "llama-bench",
        BenchmarkRequest(
            artifact=_artifact(model),
            runtime=_runtime(ngl=-1),
            backend=ComputeBackend.CUDA,
            device="CUDA0",
            gpu_layers=BenchmarkGpuLayers.full(),
            prefill_sizes=(128, 512, 2048),
            generation_sizes=(128,),
            repetitions=5,
        ),
        threads=6,
    )
    assert cuda == (
        "llama-bench",
        "-m",
        str(model),
        "-dev",
        "CUDA0",
        "-ngl",
        "-1",
        "-p",
        "128,512,2048",
        "-n",
        "128",
        "-r",
        "5",
        # llama_bench_v2: every setting that moves throughput is explicit.
        "-b", "512", "-ub", "512", "-fa", "off", "-ctk", "f16", "-ctv", "f16",
        "-lm", "mmap", "-t", "6",
        # Restates the test-instance settings on stderr so the record can hold them.
        # It is an extra output format, not a change to what gets measured.
        "-oe",
        "jsonl",
    )
    forbidden_llama_cli_flags = {
        "--ctx-size",
        "--single-turn",
        "--prompt",
        "--no-display-prompt",
        "--no-show-timings",
        "--simple-io",
    }
    assert forbidden_llama_cli_flags.isdisjoint(cuda)


def test_declared_context_is_persisted_but_not_passed_to_llama_bench(
    tmp_path: Path,
) -> None:
    model = tmp_path / "model.gguf"
    model.write_bytes(b"gguf")
    request = BenchmarkRequest(
        artifact=_artifact(model),
        runtime=_runtime(ngl=-1),
        backend=ComputeBackend.CUDA,
        device="CUDA0",
        gpu_layers=BenchmarkGpuLayers.full(),
        context_length=4096,
    )

    command = build_llama_bench_command("llama-bench", request, threads=6)

    assert request.context_length == 4096
    assert "--ctx-size" not in command
    assert "-c" not in command


def test_successful_benchmark_output_enriches_failed_version_probe() -> None:
    capability = LlamaBenchCapability(
        binary_path="/usr/bin/llama-bench",
        binary_status=LlamaBenchBinaryStatus.AVAILABLE,
        probe_source="llama-bench --version",
        message="unknown argument: --version",
    )
    observation = _observation(CPU_OUTPUT + "\nbuild: 689e227db (10357)\n")

    enriched = enrich_capability_from_benchmark_output(capability, observation)

    assert enriched.version_text == "build: 689e227db (10357)"
    assert enriched.probe_source == "llama-bench benchmark output"


def test_runner_parses_successful_process(tmp_path: Path) -> None:
    model = tmp_path / "model.gguf"
    model.write_bytes(b"gguf")
    backend = _FakeExecutionBackend(stdout=CPU_OUTPUT)
    runner = LlamaBenchRunner(backend=backend, llama_bench_path=_executable(tmp_path))

    observation = runner.run(
        BenchmarkRequest(
            artifact=_artifact(model),
            runtime=_runtime(ngl=0),
            backend=ComputeBackend.CPU,
            device="none",
            gpu_layers=BenchmarkGpuLayers.count_layers(0),
        )
    )

    assert observation.success is True
    assert len(observation.measurements) == 4
    assert backend.requests[0].command[0] == str(runner._llama_bench)


def test_malformed_optional_protocol_does_not_lose_completed_measurements(tmp_path: Path) -> None:
    model = tmp_path / "model.gguf"
    model.write_bytes(b"gguf")
    raw = CPU_OUTPUT + '\n{"build_commit": "689e227db", "n_threads": -1}'
    runner = LlamaBenchRunner(
        backend=_FakeExecutionBackend(stdout=raw), llama_bench_path=_executable(tmp_path),
    )
    observation = runner.run(BenchmarkRequest(
        artifact=_artifact(model), runtime=_runtime(ngl=0), backend=ComputeBackend.CPU,
        device="none", gpu_layers=BenchmarkGpuLayers.count_layers(0),
    ))
    assert observation.success and len(observation.measurements) == 4
    assert observation.protocol is None
    assert observation.raw_stdout == raw


def test_runner_failed_process_preserves_argv_exit_code_and_output(
    tmp_path: Path,
) -> None:
    model = tmp_path / "model.gguf"
    model.write_bytes(b"gguf")
    backend = _FailingExecutionBackend(
        stdout="loading model\n",
        stderr="unknown argument: --ctx-size\n",
        exit_code=1,
    )
    runner = LlamaBenchRunner(backend=backend, llama_bench_path=_executable(tmp_path))

    observation = runner.run(
        BenchmarkRequest(
            artifact=_artifact(model),
            runtime=_runtime(ngl=-1),
            backend=ComputeBackend.CUDA,
            device="CUDA0",
            gpu_layers=BenchmarkGpuLayers.full(),
        )
    )

    assert observation.success is False
    assert observation.exit_code == 1
    assert observation.command == backend.requests[0].command
    assert "argv:" in (observation.message or "")
    assert "-dev CUDA0 -ngl -1" in (observation.message or "")
    assert "exit_code: 1" in (observation.message or "")
    assert "stderr: unknown argument: --ctx-size" in (observation.message or "")
    assert "stdout: loading model" in (observation.message or "")


@pytest.mark.parametrize("missing_label", ["pp128", "pp512", "pp2048", "tg128"])
def test_zero_exit_with_missing_requested_measurements_is_not_success(
    tmp_path: Path, missing_label: str,
) -> None:
    model = tmp_path / "model.gguf"
    model.write_bytes(b"gguf")
    partial_output = "\n".join(
        line for line in CPU_OUTPUT.splitlines() if missing_label not in line
    )
    backend = _FakeExecutionBackend(stdout=partial_output)
    runner = LlamaBenchRunner(backend=backend, llama_bench_path=_executable(tmp_path))

    observation = runner.run(
        BenchmarkRequest(
            artifact=_artifact(model),
            runtime=_runtime(ngl=0),
            backend=ComputeBackend.CPU,
        )
    )

    assert not observation.success
    assert observation.failure_reason is BenchmarkFailureReason.PARSE_ERROR
    assert observation.exit_code == 0
    assert missing_label in (observation.message or "")
    assert observation.raw_stdout == partial_output


@pytest.mark.parametrize(
    "output",
    [
        "\n".join(line for line in CPU_OUTPUT.splitlines() if "tg128" not in line),
        "loading model, no table emitted\n",
        CPU_OUTPUT.replace("62.89", "very fast"),
    ],
    ids=["incomplete", "missing-table", "malformed-throughput"],
)
def test_unparseable_benchmark_is_persisted_with_build_from_empty_probe(
    tmp_path: Path, output: str,
) -> None:
    class ProbeBackend(_FakeExecutionBackend):
        def execute(self, request: ExecutionRequest) -> ExecutionResult:
            if request.command[-1] == "--version":
                return _FailingExecutionBackend(
                    stdout="", stderr="unknown argument: --version", exit_code=1,
                ).execute(request)
            if "-pg" in request.command:
                return _FakeExecutionBackend(stdout="build: 689e227db (10357)").execute(request)
            return super().execute(request)

    model = tmp_path / "model.gguf"
    model.write_bytes(b"gguf")
    backend = ProbeBackend(stdout=output)
    executable = _executable(tmp_path)
    store = BenchmarkStore(root=tmp_path / "benchmarks")
    matrix = BenchmarkMatrixRunner(
        execution_backend=backend,
        llama_bench_runner=LlamaBenchRunner(backend=backend, llama_bench_path=executable),
        store=store,
        llama_bench_path=executable,
    )
    result = matrix.run(
        BenchmarkMatrixRequest(
            hardware=_hardware(), artifact=_artifact(model), runtime=_runtime(ngl=0),
            backend_selection=_selection(ComputeBackend.VULKAN),
            runtime_capability=_runtime_capability(), include_selected_backend=False,
        )
    )

    assert not result.completed
    assert len(result.failed) == 1
    record = result.failed[0].record
    assert record is not None
    assert record.llama_bench_capability is not None
    assert record.llama_bench_capability.version_text == "build: 689e227db (10357)"
    assert record.observation.failure_reason is BenchmarkFailureReason.PARSE_ERROR
    assert record.observation.success is False
    assert record.observation.measurements == []
    assert record.observation.raw_stdout == output
    assert record.observation.raw_stderr == ""
    assert record.observation.exit_code == 0
    assert record.observation.duration_seconds == 0.25
    assert record.observation.command == backend.requests[-1].command
    assert "argv:" in (record.observation.message or "")
    assert store.load(record.identity.benchmark_id) == record


def test_4060_diagnostic_preserves_timeout_output_and_refuses_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = (
        Path(__file__).resolve().parents[1]
        / "validation/rtx4060-b001-r10-20260929/diagnose-benchmark.py"
    )
    diagnostic = runpy.run_path(str(script))
    output = tmp_path / "diagnostic.runtime-log"
    monkeypatch.setattr(
        sys, "argv",
        [str(script), "--llama-bench", sys.executable, "--output", str(output)],
    )
    calls = []

    def timeout(command: Any, **kwargs: Any) -> Any:
        calls.append(command)
        assert command[-2:] == ["--progress", "-v"]
        raise subprocess.TimeoutExpired(
            command, kwargs["timeout"], output=b"partial prefill\n",
            stderr=b"warmup generation run\n",
        )

    monkeypatch.setattr(subprocess, "run", timeout)
    diagnostic["main"]()
    original = output.read_bytes()
    payload = json.loads(original)
    assert payload["timed_out"] is True
    assert payload["stdout"] == "partial prefill\n"
    assert payload["stderr"] == "warmup generation run\n"
    assert payload["exit_code"] is None
    with pytest.raises(SystemExit, match="2"):
        diagnostic["main"]()
    assert output.read_bytes() == original
    assert len(calls) == 1


def test_runner_reports_missing_executable(tmp_path: Path) -> None:
    with pytest.raises(BenchmarkUnavailableError):
        LlamaBenchRunner(
            backend=_FakeExecutionBackend(stdout=""),
            llama_bench_path=tmp_path / "missing",
        )


def test_llama_bench_version_probe_failure_does_not_block_available_binary(
    tmp_path: Path,
) -> None:
    capability = inspect_llama_bench(
        backend=_FailingExecutionBackend(
            stdout="",
            stderr="unknown argument: --version",
            exit_code=1,
        ),
        llama_bench_path=_executable(tmp_path),
    )

    assert capability.binary_status is LlamaBenchBinaryStatus.AVAILABLE
    assert capability.version_text is None
    assert "unknown argument: --version" in (capability.message or "")


def test_store_roundtrip_and_safety(tmp_path: Path) -> None:
    record = _record(tmp_path)
    store = BenchmarkStore(root=tmp_path / "benchmarks")

    path = store.save(record)
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert payload["schema_version"] == SCHEMA_VERSION
    assert payload["benchmark"]["identity"]["benchmark_id"] == record.identity.benchmark_id
    assert store.load(record.identity.benchmark_id) == record
    assert store.save(record) == path
    assert store.list_ids() == [record.identity.benchmark_id]

    with pytest.raises(BenchmarkStoreError, match="already exists"):
        store.save(record.model_copy(update={"notes": ["different"]}))
    with pytest.raises(InvalidBenchmarkIdError):
        store.path_for("../bad")


@pytest.mark.parametrize("output", ["build: 689e227db (10357)", "no build information"])
def test_optional_build_probe_has_no_workload_or_model(tmp_path: Path, output: str) -> None:
    class ProbeBackend(_FakeExecutionBackend):
        def execute(self, request: ExecutionRequest) -> ExecutionResult:
            if request.command[-1] == "--version":
                return _FailingExecutionBackend(
                    stdout="",
                    stderr="unknown argument: --version",
                    exit_code=1,
                ).execute(request)
            assert request.command[1] == "-m"
            assert not Path(request.command[2]).exists()
            assert request.command[3:] == ("-p", "0", "-n", "0", "-pg", "0,0", "-o", "md")
            return super().execute(request)

    backend = ProbeBackend(stdout=output)
    capability = inspect_llama_bench(
        backend=backend,
        llama_bench_path=_executable(tmp_path),
        allow_empty_workload_probe=True,
    )
    assert len(backend.requests) == 1
    assert capability.binary_status is LlamaBenchBinaryStatus.AVAILABLE
    assert capability.version_text == (output if output.startswith("build:") else None)


def test_failed_empty_build_probe_preserves_unknown_version(tmp_path: Path) -> None:
    backend = _FailingExecutionBackend(stdout="", stderr="unsupported", exit_code=1)
    capability = inspect_llama_bench(
        backend=backend,
        llama_bench_path=_executable(tmp_path),
        allow_empty_workload_probe=True,
    )
    assert len(backend.requests) == 2
    assert capability.version_text is None
    assert capability.binary_status is LlamaBenchBinaryStatus.AVAILABLE


def test_matrix_runs_cpu_and_selected_backend_with_partial_failure(
    tmp_path: Path,
) -> None:
    model = tmp_path / "model.gguf"
    model.write_bytes(b"gguf")
    runner = _SequenceBenchmarkRunner(
        [
            _observation(CPU_OUTPUT),
            BenchmarkParseError("broken output"),
        ]
    )
    matrix = BenchmarkMatrixRunner(
        execution_backend=_FakeExecutionBackend(
            stdout="Vulkan0: Synthetic Vulkan GPU\nllama-bench version",
        ),
        llama_bench_runner=runner,  # type: ignore[arg-type]
        store=BenchmarkStore(root=tmp_path / "benchmarks"),
        llama_bench_path=_executable(tmp_path),
    )

    result = matrix.run(
        BenchmarkMatrixRequest(
            hardware=_hardware(),
            artifact=_artifact(model),
            runtime=_runtime(ngl=12),
            backend_selection=_selection(ComputeBackend.VULKAN),
            runtime_capability=_runtime_capability(),
        )
    )

    assert len(result.completed) == 1
    assert result.completed[0].record.requested_backend is ComputeBackend.CPU
    assert len(result.failed) == 1
    assert result.failed[0].request.backend is ComputeBackend.VULKAN
    assert len(result.records) == 1
    assert len(runner.requests) == 2


@pytest.mark.parametrize("real_runner", [False, True])
@pytest.mark.parametrize("listing,expected", [
    ("Vulkan0: Synthetic Vulkan GPU\n", 1),
    ("Vulkan0: Integrated GPU\nVulkan1: Synthetic Vulkan GPU\n", 0),
    ("Vulkan0: Synthetic Vulkan GPU\nVulkan1: Synthetic Vulkan GPU\n", 0),
    ("Vulkan0: (24576 MiB, 23000 MiB free)\n", 0),
    ("Available devices:\n", 0),
    (None, 0),
])
def test_matrix_checks_the_benchmark_binarys_own_devices(tmp_path, listing, expected, real_runner):
    class Devices(_FakeExecutionBackend):
        def execute(self, request):
            if "--list-devices" in request.command:
                self.requests.append(request)
                if listing is None:
                    raise ExecutionFailedError("Device probe failed", ExecutionResult(
                        stdout="", stderr="probe failed", observation=ExecutionObservation(
                            success=False, duration_seconds=0.01, exit_code=1,
                        ),
                    ))
                return ExecutionResult(stdout=listing, stderr="", observation=ExecutionObservation(
                    success=True, duration_seconds=0.01, exit_code=0,
                ))
            return super().execute(request)

    model = tmp_path / "model.gguf"
    model.write_bytes(b"gguf")
    backend = Devices(stdout=VULKAN_OUTPUT)
    worker = _SequenceBenchmarkRunner([_observation(VULKAN_OUTPUT)])
    configured = _executable(tmp_path)
    actual = configured
    if real_runner:
        (tmp_path / "actual").mkdir()
        actual = _executable(tmp_path / "actual")
        worker = LlamaBenchRunner(backend=backend, llama_bench_path=actual)
    store = BenchmarkStore(root=tmp_path / "records")
    result = BenchmarkMatrixRunner(
        execution_backend=backend, llama_bench_runner=worker, store=store,
        llama_bench_path=configured,
    ).run(BenchmarkMatrixRequest(
        hardware=_hardware(), artifact=_artifact(model), runtime=_runtime(ngl=-1),
        backend_selection=_selection(ComputeBackend.VULKAN),
        runtime_capability=_runtime_capability(), include_cpu=False,
    ))
    calls = (
        [request for request in backend.requests if "-dev" in request.command]
        if real_runner else worker.requests
    )
    assert len(calls) == expected
    assert len(result.completed) == expected
    assert len(store.list_ids()) == expected
    assert any("--list-devices" in request.command for request in backend.requests)
    assert all(request.command[0] == str(actual) for request in backend.requests)


def test_aggregate_reports_descriptive_speedups(tmp_path: Path) -> None:
    cpu = _record(tmp_path, output=CPU_OUTPUT, backend=ComputeBackend.CPU, device="none")
    vulkan = _record(
        tmp_path,
        output=VULKAN_OUTPUT,
        backend=ComputeBackend.VULKAN,
        device="Vulkan0",
        gpu_layers=BenchmarkGpuLayers.full(),
    )

    aggregate = aggregate_benchmark_records([cpu, vulkan])

    pp512 = next(
        item
        for item in aggregate.comparisons
        if item.kind is BenchmarkMeasurementKind.PREFILL and item.tokens == 512
    )
    tg128 = next(
        item
        for item in aggregate.comparisons
        if item.kind is BenchmarkMeasurementKind.GENERATION and item.tokens == 128
    )
    assert pp512.speedup == pytest.approx(118.46 / 59.86)
    assert tg128.speedup == pytest.approx(10.81 / 14.08)


class _FakeExecutionBackend:
    def __init__(self, *, stdout: str, exit_code: int = 0) -> None:
        self.requests: list[ExecutionRequest] = []
        self.stdout = stdout
        self.exit_code = exit_code

    def execute(self, request: ExecutionRequest) -> ExecutionResult:
        self.requests.append(request)
        return ExecutionResult(
            stdout=self.stdout,
            stderr="",
            observation=ExecutionObservation(
                success=self.exit_code == 0,
                duration_seconds=0.25,
                exit_code=self.exit_code,
                peak_ram_bytes=None,
                peak_vram_bytes=None,
            ),
        )


class _FailingExecutionBackend:
    def __init__(self, *, stdout: str, stderr: str, exit_code: int) -> None:
        self.requests: list[ExecutionRequest] = []
        self.stdout = stdout
        self.stderr = stderr
        self.exit_code = exit_code

    def execute(self, request: ExecutionRequest) -> ExecutionResult:
        self.requests.append(request)
        result = ExecutionResult(
            stdout=self.stdout,
            stderr=self.stderr,
            observation=ExecutionObservation(
                success=False,
                duration_seconds=0.25,
                exit_code=self.exit_code,
                peak_ram_bytes=None,
                peak_vram_bytes=None,
            ),
        )
        raise ExecutionFailedError("Command failed with exit code 1.", result)


class _SequenceBenchmarkRunner:
    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = outcomes
        self.requests: list[BenchmarkRequest] = []

    def run(self, request: BenchmarkRequest) -> BenchmarkObservation:
        self.requests.append(request)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _executable(tmp_path: Path) -> Path:
    path = tmp_path / "llama-bench"
    path.write_text("#!/bin/sh\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def _artifact(path: Path) -> ModelArtifact:
    return ModelArtifact(
        repo_id="owner/repo",
        revision="main",
        filename=path.name,
        format="gguf",
        quantization="Q4_K_M",
        size_bytes=path.stat().st_size,
        local_path=path,
        sha256="1" * 64,
        is_downloaded=True,
        is_verified=True,
    )


def _runtime(*, ngl: int) -> RuntimeRecommendation:
    return RuntimeRecommendation(
        runtime=RuntimeName.LLAMA_CPP,
        flags=[
            RuntimeFlag(
                name="--ctx-size",
                value="4096",
                source=RuntimeFlagSource.ESTIMATE,
                explanation="test",
            ),
            RuntimeFlag(
                name="--n-gpu-layers",
                value=str(ngl),
                source=RuntimeFlagSource.HARDWARE,
                explanation="test",
            ),
        ],
        confidence=EstimationConfidence.HIGH,
    )


def _hardware() -> HardwareProfile:
    return HardwareProfile(
        os="Linux",
        arch="x86_64",
        cpu=CpuInfo(model="Test CPU"),
        memory=MemoryInfo(total_bytes=16, available_bytes=8),
    )


def _selection(backend: ComputeBackend) -> RuntimeBackendSelection:
    return RuntimeBackendSelection(
        selected_backend=backend,
        selected_accelerator=SelectedAcceleratorRef(
            name="Synthetic Vulkan GPU", vendor=AcceleratorVendor.INTEL,
            type=AcceleratorType.DEDICATED,
        ) if backend is ComputeBackend.VULKAN else None,
        reason=RuntimeBackendSelectionReason.VULKAN_BACKEND_AVAILABLE
        if backend is ComputeBackend.VULKAN
        else RuntimeBackendSelectionReason.CPU_FALLBACK,
    )


def _runtime_capability() -> LlamaCppRuntimeCapability:
    return LlamaCppRuntimeCapability(
        binary_path="/usr/bin/llama-cli",
        binary_status=LlamaCppBinaryStatus.AVAILABLE,
        backend_capabilities=[
            LlamaCppBackendCapability(
                backend=ComputeBackend.CPU,
                state=LlamaCppBackendCapabilityState.CONFIRMED,
                reason=LlamaCppCapabilityReason.RUNTIME_AVAILABLE,
            ),
            LlamaCppBackendCapability(
                backend=ComputeBackend.VULKAN,
                state=LlamaCppBackendCapabilityState.CONFIRMED,
                reason=LlamaCppCapabilityReason.BACKEND_EXPOSED,
                devices=[
                    LlamaCppRuntimeDevice(
                        backend=ComputeBackend.VULKAN,
                        runtime_id="Vulkan0",
                        name="Synthetic Vulkan GPU",
                    )
                ],
            ),
        ],
    )


def _observation(output: str) -> BenchmarkObservation:
    return BenchmarkObservation(
        success=True,
        measurements=parse_llama_bench_output(output, repetitions=5),
        repetitions=5,
        duration_seconds=1.0,
        exit_code=0,
        raw_stdout=output,
    )


def _record(
    tmp_path: Path,
    *,
    output: str = CPU_OUTPUT,
    backend: ComputeBackend = ComputeBackend.CPU,
    device: str | None = "none",
    gpu_layers: BenchmarkGpuLayers | None = None,
) -> BenchmarkRecord:
    model = tmp_path / "record-model.gguf"
    model.write_bytes(b"gguf")
    effective_layers = gpu_layers or BenchmarkGpuLayers.count_layers(0)
    request = BenchmarkRequest(
        artifact=_artifact(model),
        runtime=_runtime(ngl=0),
        backend=backend,
        device=device,
        gpu_layers=effective_layers,
    )
    return BenchmarkRecord.create(
        hardware=_hardware(),
        request=request,
        observation=_observation(output),
        llama_bench_capability=LlamaBenchCapability(
            binary_path="/usr/bin/llama-bench",
            binary_status=LlamaBenchBinaryStatus.AVAILABLE,
            version_text="llama-bench test",
        ),
    )


def test_progress_only_adds_a_printing_flag_to_the_frozen_command(tmp_path: Path) -> None:
    # --progress only prints which run is going (the desktop app shows it); every
    # protocol flag stays exactly as it was.
    model = tmp_path / "model.gguf"
    model.write_bytes(b"gguf")
    request = BenchmarkRequest(
        artifact=_artifact(model),
        runtime=_runtime(ngl=0),
        backend=ComputeBackend.CPU,
        device="none",
        gpu_layers=BenchmarkGpuLayers.count_layers(0),
    )
    plain = build_llama_bench_command("llama-bench", request, threads=6)
    live = build_llama_bench_command("llama-bench", request, threads=6, progress=True)
    assert "--progress" not in plain
    assert live == (*plain, "--progress")
