"""The GPU lock shared by benchmarks and server starts."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from jaull.advisor.service import AdvisorService
from jaull.benchmarks.busy import (
    BENCHMARK,
    SERVER_START,
    GpuBusyError,
    gpu_lock,
)
from jaull.benchmarks.errors import BenchmarkConfigurationError
from jaull.execution.server_process import ServerProcessError

ROOT = Path(__file__).resolve().parents[1]


def test_releasing_the_lock_does_not_remove_its_file(tmp_path: Path) -> None:
    lock = tmp_path / "gpu-busy.lock"
    with gpu_lock(BENCHMARK, lock):
        with pytest.raises(GpuBusyError) as refused, gpu_lock(SERVER_START, lock):
            pytest.fail("the lock was acquired twice")
        holder = refused.value.holder
        assert holder is not None and (holder.pid, holder.purpose) == (os.getpid(), BENCHMARK)
    assert lock.is_file()
    with gpu_lock(SERVER_START, lock):
        assert lock.is_file()


def test_while_one_holds_it_the_other_kind_of_job_is_refused(tmp_path: Path) -> None:
    lock = tmp_path / "gpu-busy.lock"
    with gpu_lock(SERVER_START, lock), pytest.raises(
        GpuBusyError, match="A Jaull server is starting",
    ), gpu_lock(BENCHMARK, lock):
        pass
    with gpu_lock(BENCHMARK, lock), pytest.raises(
        GpuBusyError, match="A speed measurement is running",
    ), gpu_lock(SERVER_START, lock):
        pass


RACER = """
import sys, time
from pathlib import Path
from jaull.benchmarks.busy import GpuBusyError, gpu_lock

lock, start, release, ready, result = map(Path, sys.argv[1:6])
purpose = sys.argv[6]

def wait(path):
    deadline = time.monotonic() + 30
    while not path.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(path)
        time.sleep(0.01)

ready.touch()
wait(start)
try:
    with gpu_lock(purpose, lock):
        result.write_text("got", encoding="utf-8")
        wait(release)
except GpuBusyError:
    result.write_text("busy", encoding="utf-8")
"""


@contextmanager
def _worker(
    lock: Path, start: Path, release: Path, name: str, purpose: str,
) -> Iterator[subprocess.Popen[bytes]]:
    ready = lock.parent / f"{name}.ready"
    result = lock.parent / f"{name}.result"
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    child = subprocess.Popen(
        [sys.executable, "-c", RACER, str(lock), str(start), str(release),
         str(ready), str(result), purpose],
        env=env,
    )
    try:
        _wait_for(ready)
        yield child
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=10)


def _wait_for(path: Path) -> None:
    deadline = time.monotonic() + 15
    while not path.exists() or (path.suffix == ".result" and path.stat().st_size == 0):
        if time.monotonic() >= deadline:
            pytest.fail(f"worker did not produce {path.name}")
        time.sleep(0.02)


@pytest.mark.parametrize("after_crash", [False, True])
def test_only_one_process_acquires_the_lock(tmp_path: Path, after_crash: bool) -> None:
    lock = tmp_path / "gpu-busy.lock"
    start = tmp_path / "start"
    release = tmp_path / "release"
    if after_crash:
        owner_start = tmp_path / "owner-start"
        owner_start.touch()
        with _worker(lock, owner_start, release, "owner", BENCHMARK) as owner:
            result = tmp_path / "owner.result"
            _wait_for(result)
            assert result.read_text(encoding="utf-8") == "got"
            owner.kill()
            owner.wait(timeout=10)
        assert lock.is_file()

    with (
        _worker(lock, start, release, "measure", BENCHMARK) as measurement,
        _worker(lock, start, release, "serve", SERVER_START) as server,
    ):
        start.touch()
        results = [tmp_path / f"{name}.result" for name in ("measure", "serve")]
        for result in results:
            _wait_for(result)
        assert sorted(result.read_text(encoding="utf-8") for result in results) == ["busy", "got"]
        release.touch()
        assert measurement.wait(timeout=10) == server.wait(timeout=10) == 0
    assert lock.is_file()


def _advisor(*, server_running: bool) -> AdvisorService:
    advisor = AdvisorService.default()
    state = SimpleNamespace(alias="Qwen2.5-3B-Instruct-GGUF", pid=4242)
    status = SimpleNamespace(running=server_running, state=state if server_running else None)
    object.__setattr__(advisor, "server_status", lambda: status)
    return advisor


def _never(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("this must not run")


def test_a_benchmark_is_refused_while_a_jaull_server_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    from jaull.paths import user_data_dir

    monkeypatch.setattr(AdvisorService, "_run_benchmark", _never)
    advisor = _advisor(server_running=True)
    with pytest.raises(BenchmarkConfigurationError) as refused:
        advisor.run_benchmark(SimpleNamespace(), hardware=SimpleNamespace())  # type: ignore[arg-type]
    assert "(Qwen2.5-3B-Instruct-GGUF, process 4242)" in str(refused.value)
    with pytest.raises(BenchmarkConfigurationError, match="Nothing was measured"):
        advisor.run_benchmark_matrix(SimpleNamespace())  # type: ignore[arg-type]
    with gpu_lock(SERVER_START, user_data_dir("gpu-busy.lock")):
        pass


def test_server_start_and_benchmark_take_the_same_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    from jaull.paths import user_data_dir

    monkeypatch.setattr(AdvisorService, "_start_server", _never)
    monkeypatch.setattr(AdvisorService, "_run_benchmark", _never)
    lock = user_data_dir("gpu-busy.lock")
    with gpu_lock(BENCHMARK, lock), pytest.raises(
        ServerProcessError, match="A speed measurement is running",
    ):
        _advisor(server_running=False).start_server(SimpleNamespace())  # type: ignore[arg-type]
    with gpu_lock(SERVER_START, lock), pytest.raises(
        BenchmarkConfigurationError, match="A Jaull server is starting",
    ):
        _advisor(server_running=False).run_benchmark(  # type: ignore[arg-type]
            SimpleNamespace(), hardware=SimpleNamespace())


def test_an_unreadable_or_dead_holder_is_reported_without_a_process(tmp_path: Path) -> None:
    from jaull.benchmarks import busy

    lock = tmp_path / "gpu-busy.lock"
    lock.write_bytes(b"\0not json")
    with open(lock, "rb") as file:
        assert busy._read_holder(file) is None
    assert not busy._alive(busy.LockHolder(pid=2**30, created=0.0, purpose=BENCHMARK))
    assert str(GpuBusyError(None)).startswith("Another Jaull GPU job holds the lock.")


def test_a_lock_error_that_is_not_busy_is_not_hidden(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jaull.benchmarks import busy

    def broken(fd: int) -> None:
        raise OSError(9, "Bad file descriptor")

    monkeypatch.setattr(busy, "_acquire", broken)
    with pytest.raises(OSError, match="Bad file descriptor"), gpu_lock(BENCHMARK, tmp_path / "l"):
        pass
