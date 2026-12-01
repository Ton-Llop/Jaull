"""Host subprocess execution backend."""

from __future__ import annotations

import contextlib
import os
import subprocess
import threading
import time
from collections.abc import Callable
from typing import IO

import psutil

from jaull.domain.execution import (
    ExecutionFailureReason,
    ExecutionMeasurementMetadata,
    ExecutionObservation,
    ExecutionRequest,
    ExecutionResult,
)
from jaull.execution.cancellation import check_cancelled
from jaull.execution.errors import (
    ExecutableNotFoundError,
    ExecutionError,
    ExecutionFailedError,
    ExecutionTimeoutError,
)
from jaull.hardware.nvidia import NvidiaProcessMemorySampler, NvmlProvider

_DEFAULT_SAMPLE_INTERVAL_SECONDS = 0.05
_TERMINATE_GRACE_SECONDS = 1.0


class HostExecutionBackend:
    """Execute a command directly on the host with ``shell=False``."""

    def __init__(
        self,
        *,
        sample_interval_seconds: float = _DEFAULT_SAMPLE_INTERVAL_SECONDS,
        nvml_provider: NvmlProvider | None = None,
    ) -> None:
        if sample_interval_seconds <= 0:
            raise ValueError("sample_interval_seconds must be greater than 0.")
        self._sample_interval_seconds = sample_interval_seconds
        self._nvml_provider = nvml_provider

    def execute(
        self,
        request: ExecutionRequest,
        *,
        on_stderr_line: Callable[[str], None] | None = None,
    ) -> ExecutionResult:
        """Run ``request``; ``on_stderr_line`` gets each stderr line as it is written.

        Without it the output is collected at the end, as always. With it, stderr is read
        live (stdout too, so neither pipe fills up); the result holds the same text.
        """
        check_cancelled()
        start = time.perf_counter()
        metadata = ExecutionMeasurementMetadata(
            sample_interval_seconds=self._sample_interval_seconds
        )
        try:
            process = subprocess.Popen(
                request.command,
                shell=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=_process_environment(request),
            )
        except FileNotFoundError as exc:
            executable = request.command[0]
            observation = _observation(
                success=False,
                start=start,
                metadata=metadata,
                exit_code=None,
                failure_reason=ExecutionFailureReason.EXECUTABLE_NOT_FOUND,
            )
            raise ExecutableNotFoundError(
                f"Executable not found: {executable!r}.",
                observation,
            ) from exc
        except (OSError, ValueError) as exc:
            executable = request.command[0]
            observation = _observation(
                success=False,
                start=start,
                metadata=metadata,
                exit_code=None,
                failure_reason=ExecutionFailureReason.SPAWN_ERROR,
            )
            raise ExecutionError(
                f"Failed to execute {executable!r}: {exc}.",
                observation,
            ) from exc

        sampler = _ProcessExecutionSampler(
            pid=process.pid,
            sample_interval_seconds=self._sample_interval_seconds,
            nvml_provider=self._nvml_provider,
        )
        try:
            sampler.sample()
            if on_stderr_line is None:
                stdout, stderr, timed_out = self._communicate_with_sampling(
                    process=process,
                    request=request,
                    start=start,
                    sampler=sampler,
                )
            else:
                stdout, stderr, timed_out = self._stream_with_sampling(
                    process=process,
                    request=request,
                    start=start,
                    sampler=sampler,
                    on_stderr_line=on_stderr_line,
                )
            sampler.sample()
            exit_code = process.returncode
            if timed_out:
                result = ExecutionResult(
                    stdout=stdout,
                    stderr=stderr,
                    observation=sampler.observation(
                        success=False,
                        start=start,
                        exit_code=exit_code,
                        failure_reason=ExecutionFailureReason.TIMEOUT,
                    ),
                )
                raise ExecutionTimeoutError(
                    f"Command timed out after {request.timeout_seconds:.1f}s "
                    f"(duration {result.duration_seconds:.3f}s): {request.command[0]!r}.",
                    result,
                )

            success = exit_code == 0
            result = ExecutionResult(
                stdout=stdout,
                stderr=stderr,
                observation=sampler.observation(
                    success=success,
                    start=start,
                    exit_code=exit_code,
                    failure_reason=None
                    if success
                    else ExecutionFailureReason.NON_ZERO_EXIT,
                ),
            )
            if not success:
                raise ExecutionFailedError(
                    f"Command failed with exit code {result.exit_code}: "
                    f"{request.command[0]!r}.",
                    result,
                )
            return result
        finally:
            if process.poll() is None:
                self._terminate_and_drain(process)
            sampler.close()

    def _communicate_with_sampling(
        self,
        *,
        process: subprocess.Popen[str],
        request: ExecutionRequest,
        start: float,
        sampler: _ProcessExecutionSampler,
    ) -> tuple[str, str, bool]:
        while True:
            check_cancelled()
            elapsed = time.perf_counter() - start
            remaining = request.timeout_seconds - elapsed
            if remaining <= 0:
                sampler.sample()
                return (*self._terminate_and_drain(process), True)

            try:
                stdout, stderr = process.communicate(
                    timeout=min(self._sample_interval_seconds, remaining)
                )
                return stdout, stderr, False
            except subprocess.TimeoutExpired:
                sampler.sample()

    def _stream_with_sampling(
        self,
        *,
        process: subprocess.Popen[str],
        request: ExecutionRequest,
        start: float,
        sampler: _ProcessExecutionSampler,
        on_stderr_line: Callable[[str], None],
    ) -> tuple[str, str, bool]:
        """Like ``_communicate_with_sampling``, handing over stderr line by line."""
        assert process.stdout is not None and process.stderr is not None
        stdout_lines: list[str] = []
        stderr_lines: list[str] = []
        readers = (
            threading.Thread(target=_read_lines, args=(process.stdout, stdout_lines, None),
                             daemon=True),
            threading.Thread(target=_read_lines, args=(process.stderr, stderr_lines,
                                                       on_stderr_line), daemon=True),
        )
        for reader in readers:
            reader.start()
        timed_out = False
        try:
            while process.poll() is None:
                check_cancelled()
                remaining = request.timeout_seconds - (time.perf_counter() - start)
                if remaining <= 0:
                    sampler.sample()
                    timed_out = True
                    self._terminate(process)
                    break
                try:
                    process.wait(timeout=min(self._sample_interval_seconds, remaining))
                except subprocess.TimeoutExpired:
                    sampler.sample()
        finally:
            if process.poll() is None:
                self._terminate(process)
            for reader in readers:
                reader.join(timeout=_TERMINATE_GRACE_SECONDS)
        return "".join(stdout_lines), "".join(stderr_lines), timed_out

    def _terminate(self, process: subprocess.Popen[str]) -> None:
        process.terminate()
        try:
            process.wait(timeout=_TERMINATE_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

    def _terminate_and_drain(
        self, process: subprocess.Popen[str]
    ) -> tuple[str, str]:
        if process.poll() is None:
            process.terminate()
        try:
            stdout, stderr = process.communicate(timeout=_TERMINATE_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            process.kill()
            stdout, stderr = process.communicate()
        return stdout, stderr


def _read_lines(
    pipe: IO[str], into: list[str], on_line: Callable[[str], None] | None
) -> None:
    """Collects a pipe line by line; a failing ``on_line`` never stops the collecting."""
    for line in pipe:
        into.append(line)
        if on_line is not None:
            # Progress is optional; the collected output is what counts.
            with contextlib.suppress(Exception):
                on_line(line.rstrip("\r\n"))


def _process_environment(request: ExecutionRequest) -> dict[str, str] | None:
    if not request.environment:
        return None
    return {**os.environ, **request.environment}


class _ProcessExecutionSampler:
    def __init__(
        self,
        *,
        pid: int,
        sample_interval_seconds: float,
        nvml_provider: NvmlProvider | None,
    ) -> None:
        self._pid = pid
        self._metadata = ExecutionMeasurementMetadata(
            sample_interval_seconds=sample_interval_seconds
        )
        self._process = _psutil_process(pid)
        self._nvidia = NvidiaProcessMemorySampler(nvml_provider)
        self._peak_ram_bytes: int | None = None
        self._peak_vram_bytes: int | None = None
        self._min_available_ram_bytes: int | None = None
        self._swap_start: tuple[int, int] | None = None
        self._swap_latest: tuple[int, int] | None = None

    def sample(self) -> None:
        self._sample_system_memory()
        ram = self._sample_ram()
        if ram is not None:
            self._peak_ram_bytes = _max_optional(self._peak_ram_bytes, ram)

        vram = self._nvidia.sample_pid_bytes(self._pid)
        if vram is not None:
            self._peak_vram_bytes = _max_optional(self._peak_vram_bytes, vram)

    def observation(
        self,
        *,
        success: bool,
        start: float,
        exit_code: int | None,
        failure_reason: ExecutionFailureReason | None,
    ) -> ExecutionObservation:
        result = _observation(
            success=success,
            start=start,
            metadata=self._metadata,
            exit_code=exit_code,
            failure_reason=failure_reason,
            peak_ram_bytes=self._peak_ram_bytes,
            peak_vram_bytes=self._peak_vram_bytes,
        )
        changes: dict[str, int | None] = {
            "min_available_ram_bytes": self._min_available_ram_bytes,
        }
        if self._swap_start is not None and self._swap_latest is not None:
            changes["system_swap_in_bytes"] = max(0, self._swap_latest[0] - self._swap_start[0])
            changes["system_swap_out_bytes"] = max(0, self._swap_latest[1] - self._swap_start[1])
        return result.model_copy(update=changes)

    def _sample_system_memory(self) -> None:
        try:
            available = int(psutil.virtual_memory().available)
            self._min_available_ram_bytes = (
                available if self._min_available_ram_bytes is None
                else min(self._min_available_ram_bytes, available)
            )
        except (psutil.Error, OSError, AttributeError, NotImplementedError):
            pass
        if os.name == "nt":
            return  # psutil's Windows swap I/O counters are always zero, not measurements.
        try:
            swap = psutil.swap_memory()
            counters = (int(swap.sin), int(swap.sout))
            self._swap_start = self._swap_start or counters
            self._swap_latest = counters
        except (psutil.Error, OSError, AttributeError, NotImplementedError):
            pass

    def close(self) -> None:
        self._nvidia.close()

    def _sample_ram(self) -> int | None:
        if self._process is None:
            return None
        try:
            return int(self._process.memory_info().rss)
        except (psutil.Error, OSError):
            return None


def _psutil_process(pid: int) -> psutil.Process | None:
    try:
        return psutil.Process(pid)
    except psutil.Error:
        return None


def _observation(
    *,
    success: bool,
    start: float,
    metadata: ExecutionMeasurementMetadata,
    exit_code: int | None,
    failure_reason: ExecutionFailureReason | None,
    peak_ram_bytes: int | None = None,
    peak_vram_bytes: int | None = None,
) -> ExecutionObservation:
    return ExecutionObservation(
        success=success,
        duration_seconds=time.perf_counter() - start,
        peak_ram_bytes=peak_ram_bytes,
        peak_vram_bytes=peak_vram_bytes,
        exit_code=exit_code,
        failure_reason=failure_reason,
        measurement=metadata,
    )


def _max_optional(current: int | None, value: int) -> int:
    if current is None:
        return value
    return max(current, value)


__all__ = ["HostExecutionBackend"]
