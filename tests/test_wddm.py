"""GPU memory per process from Windows' WDDM counters (jaull.hardware.wddm)."""

from __future__ import annotations

import os
import sys

import pytest

from jaull.hardware.wddm import WddmGpuMemory, main_adapter, usage_by_process

B60 = "0x00000000_0x0000f78f"
IGPU = "0x00000000_0x0000eca5"
MIB = 1024**2


def test_a_process_is_read_on_the_card_it_uses_never_summed_over_adapters() -> None:
    # The B60 PC, 2026-12-01 (docs/TFG/vram-wddm-b60.md): llama-server held 16,774 MiB on the
    # Arc card and 546 MiB of shared memory on the integrated GPU's adapter (host buffers).
    usage = usage_by_process(
        dedicated=[(f"pid_30852_luid_{IGPU}_phys_0", 2 * MIB),
                   (f"pid_30852_luid_{B60}_phys_0", 16774 * MIB),
                   ("_Total", 1), ("pid_7_luid_bad", 5)],
        shared=[(f"pid_30852_luid_{IGPU}_phys_0", 546 * MIB),
                (f"pid_30852_luid_{B60}_phys_0", 3 * MIB)],
    )
    assert set(usage) == {30852}
    card = main_adapter(usage[30852])
    assert card is not None
    assert (card.adapter, card.dedicated_bytes, card.shared_bytes) == (B60, 16774 * MIB, 3 * MIB)


def test_an_integrated_gpu_is_read_by_its_shared_memory() -> None:
    usage = usage_by_process(dedicated=[(f"pid_9_luid_{IGPU}_phys_0", 0)],
                             shared=[(f"pid_9_luid_{IGPU}_phys_0", 900 * MIB)])
    card = main_adapter(usage[9])
    assert card is not None and (card.dedicated_bytes, card.shared_bytes) == (0, 900 * MIB)
    assert main_adapter({}) is None


@pytest.mark.skipif(sys.platform == "win32", reason="the counters exist on Windows")
def test_off_windows_nothing_is_read_and_nothing_is_invented() -> None:
    assert WddmGpuMemory().read(os.getpid()) is None


@pytest.mark.skipif(sys.platform != "win32", reason="Windows' performance counters")
def test_on_windows_the_counters_answer_without_failing() -> None:
    # Whatever this machine's GPU: a reading or None, never an exception.
    reader = WddmGpuMemory()
    result = reader.read(os.getpid())
    assert result is None or result.dedicated_bytes >= 0


def test_readings_close_together_reuse_one_collection_and_a_failure_stops_asking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    usage = {42: {B60: (16774 * MIB, 3 * MIB)}}
    calls: list[int] = []

    def collect() -> dict[int, dict[str, tuple[int, int]]]:
        calls.append(1)
        return usage

    reader = WddmGpuMemory()
    reader._broken = False  # as on Windows
    monkeypatch.setattr(reader, "_collect", collect)
    first = reader.read(42)
    assert first is not None and first.dedicated_bytes == 16774 * MIB
    assert reader.read(7) is None  # a process with no GPU memory, from the same collection
    assert len(calls) == 1

    def refuse() -> dict[int, dict[str, tuple[int, int]]]:
        raise OSError("PdhOpenQueryW failed with 0xC0000BB8")

    broken = WddmGpuMemory()
    broken._broken = False
    monkeypatch.setattr(broken, "_collect", refuse)
    assert broken.read(42) is None
    assert broken._broken is True  # counters missing: not asked again


def test_a_pdh_status_other_than_success_is_an_error() -> None:
    WddmGpuMemory._check(0, "PdhCollectQueryData")
    with pytest.raises(OSError, match="PdhCollectQueryData failed with 0x800007D2"):
        WddmGpuMemory._check(0x800007D2, "PdhCollectQueryData")

