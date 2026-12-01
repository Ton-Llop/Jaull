"""GPU memory per process from Windows' WDDM counters, for any vendor.

Windows keeps "GPU Process Memory" performance counters for every process that uses a GPU,
whatever the vendor or the API (CUDA, Vulkan, DirectX): the same figures Task Manager shows.
Each instance is named ``pid_<pid>_luid_<adapter>_phys_<n>``; ``Dedicated Usage`` is memory
on the card and ``Shared Usage`` is system RAM the GPU maps.

One process can appear on several adapters. On the B60 PC, llama-server on the Arc card also
showed about 546 MiB of shared memory on the integrated GPU's adapter: llama.cpp's host-side
buffers, not VRAM (docs/TFG/vram-wddm-b60.md). So adapters are never added together: a
process is read on the adapter where it holds the most dedicated memory, the card it runs on.

They are read through PDH (the Performance Data Helper API) with ``ctypes``: one query for all
processes, reused across reads, no PowerShell. A figure that cannot be read is ``None``, never
0. These are samples of the current use, not peaks.
"""

from __future__ import annotations

import contextlib
import ctypes
import re
import sys
import time
from dataclasses import dataclass

_DEDICATED = r"\GPU Process Memory(*)\Dedicated Usage"
_SHARED = r"\GPU Process Memory(*)\Shared Usage"
_PDH_FMT_LARGE = 0x00000400
_PDH_MORE_DATA = 0x800007D2
_ERROR_SUCCESS = 0
_INSTANCE = re.compile(r"^pid_(\d+)_luid_(0x[0-9a-fA-F]+_0x[0-9a-fA-F]+)_phys_\d+")
#: Readings this close together reuse one collection (the monitor asks twice per refresh).
_REUSE_SECONDS = 0.5

#: pid -> adapter -> (dedicated, shared) bytes
Usage = dict[int, dict[str, tuple[int, int]]]


@dataclass(frozen=True)
class GpuProcessMemory:
    """One process's GPU memory on one adapter (the one it uses most)."""

    dedicated_bytes: int
    shared_bytes: int
    #: The adapter's LUID as the counters name it, such as ``0x00000000_0x0000f78f``.
    adapter: str


def usage_by_process(
    dedicated: list[tuple[str, int]], shared: list[tuple[str, int]]
) -> Usage:
    """Counter instances (name, bytes) grouped by pid and adapter; other names are skipped."""
    usage: Usage = {}
    for column, items in ((0, dedicated), (1, shared)):
        for name, value in items:
            match = _INSTANCE.match(name)
            if match is None or value < 0:
                continue
            pid, adapter = int(match.group(1)), match.group(2)
            pair = list(usage.setdefault(pid, {}).get(adapter, (0, 0)))
            pair[column] += value
            usage[pid][adapter] = (pair[0], pair[1])
    return usage


def main_adapter(adapters: dict[str, tuple[int, int]]) -> GpuProcessMemory | None:
    """The adapter with the most dedicated memory (then the most shared): the card in use."""
    if not adapters:
        return None
    adapter, (dedicated, shared) = max(adapters.items(), key=lambda item: item[1])
    return GpuProcessMemory(dedicated_bytes=dedicated, shared_bytes=shared, adapter=adapter)


class WddmGpuMemory:
    """Reads the counters; ``read(pid)`` is ``None`` off Windows or when PDH refuses."""

    def __init__(self) -> None:
        self._pdh: ctypes.CDLL | None = None
        self._query: ctypes.c_void_p | None = None
        self._counters: tuple[ctypes.c_void_p, ctypes.c_void_p] | None = None
        self._broken = sys.platform != "win32"
        self._last: tuple[float, Usage] | None = None

    def read(self, pid: int) -> GpuProcessMemory | None:
        if self._broken:
            return None
        now = time.monotonic()
        if self._last is not None and now - self._last[0] < _REUSE_SECONDS:
            usage = self._last[1]
        else:
            try:
                usage = self._collect()
            except OSError:
                self._broken = True  # counters missing (older Windows, no GPU): stop asking
                return None
            self._last = (now, usage)
        return main_adapter(usage.get(pid, {}))

    def _collect(self) -> Usage:  # pragma: no cover - PDH exists only on Windows
        if self._pdh is None:
            # getattr: WinDLL only exists on Windows, and this file is type-checked everywhere.
            self._pdh = getattr(ctypes, "WinDLL")("pdh")  # noqa: B009
        pdh = self._pdh
        if self._query is None:
            query = ctypes.c_void_p()
            self._check(pdh.PdhOpenQueryW(None, None, ctypes.byref(query)), "PdhOpenQueryW")
            counters = []
            for path in (_DEDICATED, _SHARED):
                counter = ctypes.c_void_p()
                self._check(pdh.PdhAddEnglishCounterW(query, path, None, ctypes.byref(counter)),
                            "PdhAddEnglishCounterW")
                counters.append(counter)
            self._query, self._counters = query, (counters[0], counters[1])
        assert self._counters is not None
        self._check(pdh.PdhCollectQueryData(self._query), "PdhCollectQueryData")
        return usage_by_process(self._items(pdh, self._counters[0]),
                                self._items(pdh, self._counters[1]))

    def _items(  # pragma: no cover - PDH exists only on Windows
        self, pdh: ctypes.CDLL, counter: ctypes.c_void_p
    ) -> list[tuple[str, int]]:
        size, count = ctypes.c_uint32(0), ctypes.c_uint32(0)
        status = pdh.PdhGetFormattedCounterArrayW(
            counter, _PDH_FMT_LARGE, ctypes.byref(size), ctypes.byref(count), None)
        if status & 0xFFFFFFFF != _PDH_MORE_DATA:
            self._check(status, "PdhGetFormattedCounterArrayW")
            return []
        buffer = ctypes.create_string_buffer(size.value)
        self._check(pdh.PdhGetFormattedCounterArrayW(
            counter, _PDH_FMT_LARGE, ctypes.byref(size), ctypes.byref(count), buffer),
            "PdhGetFormattedCounterArrayW")
        items = ctypes.cast(buffer, ctypes.POINTER(_CounterItem * count.value)).contents
        return [(item.szName or "", int(item.FmtValue.largeValue)) for item in items
                if item.FmtValue.CStatus in (0, 1)]  # PDH_CSTATUS_VALID_DATA / NEW_DATA

    @staticmethod
    def _check(status: int, call: str) -> None:
        if status & 0xFFFFFFFF != _ERROR_SUCCESS:
            raise OSError(f"{call} failed with 0x{status & 0xFFFFFFFF:08X}")

    def __del__(self) -> None:  # pragma: no cover - only closes a PDH query on Windows
        # At interpreter shutdown ctypes may already be gone; the query dies with the process.
        if self._pdh is not None and self._query is not None:
            with contextlib.suppress(Exception):
                self._pdh.PdhCloseQuery(self._query)


class _CounterValue(ctypes.Structure):
    _fields_ = (("CStatus", ctypes.c_uint32), ("largeValue", ctypes.c_longlong))


class _CounterItem(ctypes.Structure):
    _fields_ = (("szName", ctypes.c_wchar_p), ("FmtValue", _CounterValue))


__all__ = ["GpuProcessMemory", "WddmGpuMemory", "main_adapter", "usage_by_process"]
