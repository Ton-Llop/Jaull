"""One GPU job at a time: benchmarks and server starts share an OS file lock."""

from __future__ import annotations

import errno
import json
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import psutil

from jaull.paths import user_data_dir

BENCHMARK = "benchmark"
SERVER_START = "server start"
_BUSY_ERRNOS = {errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK}
_METADATA_OFFSET = 1  # Windows locks byte zero; other handles may read after it.


def _lock_path() -> Path:
    return user_data_dir("gpu-busy.lock")


@dataclass(frozen=True)
class LockHolder:
    pid: int
    created: float
    purpose: str


class GpuBusyError(RuntimeError):
    def __init__(self, holder: LockHolder | None) -> None:
        self.holder = holder
        if holder is None:
            doing = "Another Jaull GPU job holds the lock"
        else:
            action = ("A speed measurement is running" if holder.purpose == BENCHMARK
                      else "A Jaull server is starting")
            doing = f"{action} (process {holder.pid})"
        super().__init__(f"{doing}. Wait for it or cancel it: "
                         "both would share the GPU and the memory.")


def _alive(holder: LockHolder) -> bool:
    try:
        # A reused pid has another start time.
        return abs(psutil.Process(holder.pid).create_time() - holder.created) < 1.0
    except (psutil.Error, OSError):
        return False


def _read_holder(file: BinaryIO) -> LockHolder | None:
    try:
        file.seek(_METADATA_OFFSET)
        data = json.loads(file.read())
        holder = LockHolder(pid=int(data["pid"]), created=float(data["created"]),
                            purpose=str(data["purpose"]))
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return holder if _alive(holder) else None


def _open_lock(path: str, flags: int) -> int:
    return os.open(path, flags | os.O_CREAT, 0o600)


def _acquire_windows(fd: int) -> None:  # pragma: no cover - CI coverage runs on Linux
    if sys.platform == "win32":
        import msvcrt

        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)


def _release_windows(fd: int) -> None:  # pragma: no cover - CI coverage runs on Linux
    if sys.platform == "win32":
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)


def _acquire_posix(fd: int) -> None:
    if sys.platform != "win32":
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _release_posix(fd: int) -> None:
    if sys.platform != "win32":
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_UN)


_acquire = _acquire_windows if sys.platform == "win32" else _acquire_posix
_release = _release_windows if sys.platform == "win32" else _release_posix


@contextmanager
def gpu_lock(purpose: str, path: Path | None = None) -> Iterator[None]:
    """Keep the same file across runs; the OS releases its lock if the process dies."""
    lock = path or _lock_path()
    lock.parent.mkdir(parents=True, exist_ok=True)
    with open(lock, "r+b", buffering=0, opener=_open_lock) as file:
        fd = file.fileno()
        try:
            _acquire(fd)
        except OSError as exc:
            if exc.errno not in _BUSY_ERRNOS:
                raise
            raise GpuBusyError(_read_holder(file)) from None
        try:
            me = psutil.Process()
            record = json.dumps({"pid": me.pid, "created": me.create_time(), "purpose": purpose})
            file.seek(_METADATA_OFFSET)
            file.write(record.encode("utf-8"))
            file.truncate()
            yield
        finally:
            try:
                file.truncate(_METADATA_OFFSET)
            finally:
                _release(fd)


__all__ = ["BENCHMARK", "SERVER_START", "GpuBusyError", "LockHolder", "gpu_lock"]
