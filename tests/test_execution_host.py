from __future__ import annotations

import contextlib
import gc
import os
import sys
import textwrap
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

from jaull.domain.execution import ExecutionFailureReason, ExecutionRequest
from jaull.execution.errors import (
    ExecutableNotFoundError,
    ExecutionError,
    ExecutionFailedError,
    ExecutionTimeoutError,
)
from jaull.execution.host import HostExecutionBackend


@dataclass
class _GpuProc:
    pid: int
    usedGpuMemory: int


class _FakeNvmlProcessProvider:
    def __init__(self) -> None:
        self._used = 0

    def nvmlInit(self) -> None:
        return None

    def nvmlShutdown(self) -> None:
        return None

    def nvmlDeviceGetCount(self) -> int:
        return 1

    def nvmlDeviceGetHandleByIndex(self, index: int) -> object:
        del index
        return object()

    def nvmlDeviceGetComputeRunningProcesses(self, handle: object) -> list[_GpuProc]:
        del handle
        self._used += 1024
        return [
            _GpuProc(pid=child.pid, usedGpuMemory=self._used)
            for child in psutil.Process().children()
        ]


def test_host_backend_captures_stdout_and_stderr() -> None:
    backend = HostExecutionBackend(sample_interval_seconds=0.01)

    result = backend.execute(
        ExecutionRequest(
            command=(
                sys.executable,
                "-c",
                "import sys; print('out'); print('err', file=sys.stderr)",
            )
        )
    )

    assert result.exit_code == 0
    assert result.stdout == "out\n"
    assert result.stderr == "err\n"
    assert result.duration_seconds >= 0
    assert result.observation.success is True
    assert result.observation.exit_code == 0
    assert result.observation.failure_reason is None
    assert result.observation.peak_ram_bytes is not None
    assert result.observation.measurement.ram_measurement == "process_rss"
    assert result.observation.measurement.vram_measurement == "nvml_process_memory"


def test_host_backend_passes_request_environment() -> None:
    backend = HostExecutionBackend(sample_interval_seconds=0.01)

    result = backend.execute(
        ExecutionRequest(
            command=(
                sys.executable,
                "-c",
                "import os; print(os.environ['JAULL_TEST_ENV'])",
            ),
            environment={"JAULL_TEST_ENV": "visible"},
        )
    )

    assert result.stdout == "visible\n"


def test_host_backend_translates_missing_executable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    # An empty PATH: some real PATH entries (WSL's Windows folders) answer EACCES, not ENOENT.
    monkeypatch.setenv("PATH", str(tmp_path))
    backend = HostExecutionBackend()

    with pytest.raises(ExecutableNotFoundError) as ctx:
        backend.execute(
            ExecutionRequest(command=("definitely-not-a-jaull-test-executable",))
        )
    assert ctx.value.observation is not None
    assert ctx.value.observation.success is False
    assert ctx.value.observation.exit_code is None
    assert (
        ctx.value.observation.failure_reason
        is ExecutionFailureReason.EXECUTABLE_NOT_FOUND
    )


def test_host_backend_translates_timeout() -> None:
    backend = HostExecutionBackend(sample_interval_seconds=0.01)

    with pytest.raises(ExecutionTimeoutError) as ctx:
        backend.execute(
            ExecutionRequest(
                command=(sys.executable, "-c", "import time; time.sleep(1)"),
                timeout_seconds=0.01,
            )
        )
    assert ctx.value.result is not None
    assert ctx.value.result.observation.success is False
    assert ctx.value.result.observation.failure_reason is ExecutionFailureReason.TIMEOUT
    assert ctx.value.result.observation.duration_seconds >= 0.01


@pytest.mark.parametrize("invalid_part", ["argument", "environment"])
def test_host_backend_translates_invalid_spawn_inputs(invalid_part: str) -> None:
    command = (sys.executable, "-c", "pass")
    environment = {}
    if invalid_part == "argument":
        command = (*command, "embedded\x00null")
    else:
        environment = {"JAULL_TEST_INVALID": "embedded\x00null"}

    with pytest.raises(ExecutionError) as error:
        HostExecutionBackend().execute(
            ExecutionRequest(command=command, environment=environment)
        )

    assert isinstance(error.value.__cause__, ValueError)
    observation = error.value.observation
    assert observation is not None
    assert not observation.success
    assert observation.failure_reason is ExecutionFailureReason.SPAWN_ERROR
    assert observation.exit_code is None


def test_host_backend_raises_failed_with_captured_result() -> None:
    backend = HostExecutionBackend(sample_interval_seconds=0.01)

    with pytest.raises(ExecutionFailedError) as ctx:
        backend.execute(
            ExecutionRequest(
                command=(
                    sys.executable,
                    "-c",
                    "import sys; print('out'); print('err', file=sys.stderr); sys.exit(7)",
                )
            )
        )

    assert ctx.value.result.exit_code == 7
    assert ctx.value.result.stdout == "out\n"
    assert ctx.value.result.stderr == "err\n"
    assert ctx.value.result.observation.success is False
    assert (
        ctx.value.result.observation.failure_reason
        is ExecutionFailureReason.NON_ZERO_EXIT
    )

@dataclass
class _MemoryInfo:
    rss: int


class _SequenceRssProcess:
    """Deterministic psutil.Process double for sampling tests."""

    def __init__(self, values: list[int]) -> None:
        self._values = iter(values)
        self._last = 0

    def memory_info(self) -> _MemoryInfo:
        with contextlib.suppress(StopIteration):
            self._last = next(self._values)

        return _MemoryInfo(rss=self._last)


def _patch_rss_sequence(monkeypatch: pytest.MonkeyPatch) -> None:
    process = _SequenceRssProcess(
        [
            4 * 1024**2,
            12 * 1024**2,
            24 * 1024**2,
            20 * 1024**2,
        ]
    )

    monkeypatch.setattr(
        "jaull.execution.host._psutil_process",
        lambda pid: process,
    )

def test_host_backend_observes_peak_ram_and_duration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_rss_sequence(monkeypatch)

    backend = HostExecutionBackend(sample_interval_seconds=0.01)

    result = backend.execute(
        ExecutionRequest(
            command=(
                sys.executable,
                "-c",
                'import time; time.sleep(0.08); print("done")',
            ),
            timeout_seconds=5,
        )
    )

    assert result.stdout == "done\n"
    assert result.observation.duration_seconds >= 0.05
    assert result.observation.duration_seconds < 5

    assert result.observation.peak_ram_bytes == 24 * 1024**2


def test_sampler_records_system_headroom_and_swap_deltas(monkeypatch) -> None:
    from jaull.execution.host import _ProcessExecutionSampler

    available = iter([700, 300])
    swaps = iter([(100, 200), (150, 320)])
    monkeypatch.setattr("jaull.execution.host._psutil_process", lambda pid: None)
    monkeypatch.setattr(
        psutil, "virtual_memory", lambda: SimpleNamespace(available=next(available)),
    )
    monkeypatch.setattr(psutil, "swap_memory", lambda: SimpleNamespace(
        **dict(zip(("sin", "sout"), next(swaps), strict=True)),
    ))
    sampler = _ProcessExecutionSampler(
        pid=123, sample_interval_seconds=0.05, nvml_provider=_FakeNvmlProcessProvider(),
    )
    try:
        sampler.sample()
        sampler.sample()
        observation = sampler.observation(
            success=True, start=time.perf_counter(), exit_code=0, failure_reason=None,
        )
    finally:
        sampler.close()
    assert observation.min_available_ram_bytes == 300
    if os.name == "nt":
        assert observation.system_swap_in_bytes is None
        assert observation.system_swap_out_bytes is None
    else:
        assert observation.system_swap_in_bytes == 50
        assert observation.system_swap_out_bytes == 120
    assert observation.peak_ram_bytes is None  # global RAM is not the child's RSS


def test_sampler_keeps_unsupported_pressure_measurements_unknown(monkeypatch) -> None:
    from jaull.execution.host import _ProcessExecutionSampler

    def unavailable():
        raise OSError("unsupported")

    monkeypatch.setattr("jaull.execution.host._psutil_process", lambda pid: None)
    monkeypatch.setattr(psutil, "virtual_memory", unavailable)
    monkeypatch.setattr(psutil, "swap_memory", unavailable)
    sampler = _ProcessExecutionSampler(
        pid=123, sample_interval_seconds=0.05, nvml_provider=_FakeNvmlProcessProvider(),
    )
    try:
        sampler.sample()
        observation = sampler.observation(
            success=True, start=time.perf_counter(), exit_code=0, failure_reason=None,
        )
    finally:
        sampler.close()
    assert observation.min_available_ram_bytes is None
    assert observation.system_swap_in_bytes is None
    assert observation.system_swap_out_bytes is None


def test_host_backend_drains_large_stdout_and_stderr_while_sampling() -> None:
    backend = HostExecutionBackend(sample_interval_seconds=0.01)

    result = backend.execute(
        ExecutionRequest(
            command=(
                sys.executable,
                "-c",
                textwrap.dedent(
                    """
                    import sys
                    import time
                    for _ in range(512):
                        print("x" * 4096)
                        print("y" * 4096, file=sys.stderr)
                    time.sleep(0.05)
                    """
                ),
            ),
            timeout_seconds=5,
        )
    )

    assert len(result.stdout) > 1024 * 1024
    assert len(result.stderr) > 1024 * 1024
    assert result.observation.success is True


def test_host_backend_observes_peak_vram_with_fake_nvml_provider() -> None:
    backend = HostExecutionBackend(
        sample_interval_seconds=0.01,
        nvml_provider=_FakeNvmlProcessProvider(),  # type: ignore[arg-type]
    )

    result = backend.execute(
        ExecutionRequest(
            command=(sys.executable, "-c", "import time; time.sleep(0.08)"),
            timeout_seconds=5,
        )
    )

    assert result.observation.peak_vram_bytes is not None
    assert result.observation.peak_vram_bytes >= 1024


def test_host_backend_failed_process_keeps_observation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_rss_sequence(monkeypatch)

    backend = HostExecutionBackend(sample_interval_seconds=0.01)

    with pytest.raises(ExecutionFailedError) as ctx:
        backend.execute(
            ExecutionRequest(
                command=(
                    sys.executable,
                    "-c",
                    'import sys, time; time.sleep(0.08); print("failing"); sys.exit(3)',
                ),
                timeout_seconds=5,
            )
        )

    observation = ctx.value.observation

    assert observation.success is False
    assert observation.exit_code == 3
    assert (
        observation.failure_reason
        is ExecutionFailureReason.NON_ZERO_EXIT
    )
    assert observation.duration_seconds >= 0.05

    assert observation.peak_ram_bytes == 24 * 1024**2


def test_host_backend_timeout_kills_process_without_zombie(tmp_path: Path) -> None:
    pid_file = tmp_path / "child.pid"
    backend = HostExecutionBackend(sample_interval_seconds=0.01)

    with pytest.raises(ExecutionTimeoutError) as ctx:
        backend.execute(
            ExecutionRequest(
                command=(
                    sys.executable,
                    "-c",
                    textwrap.dedent(
                        """
                        import os
                        import sys
                        import time
                        with open(sys.argv[1], "w", encoding="utf-8") as handle:
                            handle.write(str(os.getpid()))
                            handle.flush()
                        time.sleep(10)
                        """
                    ),
                    str(pid_file),
                ),
                timeout_seconds=0.5,
            )
        )

    observation = ctx.value.result.observation
    assert observation.success is False
    assert observation.failure_reason is ExecutionFailureReason.TIMEOUT
    assert observation.peak_ram_bytes is not None

    child_pid = int(pid_file.read_text(encoding="utf-8"))
    # Drop the exception traceback so Popen (which holds the Windows process
    # handle) can be garbage-collected. Windows keeps the PID slot reserved
    # until every handle to the terminated process is closed, so without this
    # `psutil.pid_exists` would still see the dead child.
    ctx.value.__traceback__ = None
    del ctx
    gc.collect()

    assert not _pid_is_live_or_zombie(child_pid)


def _pid_is_live_or_zombie(pid: int) -> bool:
    if not psutil.pid_exists(pid):
        return False
    try:
        psutil.Process(pid).status()
        return True
    except psutil.Error:
        return False


def test_host_backend_hands_over_stderr_lines_while_it_runs() -> None:
    # The desktop app's speed screen follows llama-bench this way.
    backend = HostExecutionBackend(sample_interval_seconds=0.01)
    seen: list[str] = []
    script = (
        "import sys, time\n"
        "for i in range(3):\n"
        "    print(f'step {i}', file=sys.stderr, flush=True)\n"
        "    time.sleep(0.05)\n"
        "print('table')\n"
    )

    result = backend.execute(
        ExecutionRequest(command=(sys.executable, "-c", script)), on_stderr_line=seen.append
    )

    assert seen == ["step 0", "step 1", "step 2"]
    # The result holds the same text as without the callback.
    assert result.stderr == "step 0\nstep 1\nstep 2\n"
    assert result.stdout == "table\n"
    assert result.observation.success is True


def test_host_backend_streaming_still_times_out_and_survives_a_failing_callback() -> None:
    backend = HostExecutionBackend(sample_interval_seconds=0.01)

    def broken(_: str) -> None:
        raise RuntimeError("the window went away")

    script = "import sys, time; print('x', file=sys.stderr, flush=True); time.sleep(5)"
    with pytest.raises(ExecutionTimeoutError) as ctx:
        backend.execute(
            ExecutionRequest(command=(sys.executable, "-c", script), timeout_seconds=0.5),
            on_stderr_line=broken,
        )
    assert ctx.value.result is not None
    assert ctx.value.result.stderr == "x\n"
    assert ctx.value.result.observation.failure_reason is ExecutionFailureReason.TIMEOUT
