"""JAULL_GPU_MEMORY_GIB gives an integrated GPU the memory assigned to it in the BIOS (#32)."""

from __future__ import annotations

from jaull.domain.hardware import (
    AcceleratorProfile,
    AcceleratorType,
    AcceleratorVendor,
    HardwareProfile,
    available_accelerator_memory_bytes,
)
from jaull.hardware.gpu_memory_override import apply_gpu_memory_override

GIB = 1024**3


def _igpu() -> AcceleratorProfile:
    return AcceleratorProfile(
        name="AMD Radeon 8060S", vendor=AcceleratorVendor.AMD,
        type=AcceleratorType.INTEGRATED, shared_memory=True,
    )


def _dgpu() -> AcceleratorProfile:
    return AcceleratorProfile(
        name="NVIDIA RTX 4060", type=AcceleratorType.DEDICATED,
        dedicated_memory_bytes=8 * GIB, available_memory_bytes=7 * GIB,
    )


def test_integrated_gpu_becomes_a_budget_with_the_given_memory() -> None:
    accelerators, notes = apply_gpu_memory_override([_igpu()], "96")

    gpu = accelerators[0]
    assert (gpu.type, gpu.shared_memory) == (AcceleratorType.DEDICATED, False)
    assert gpu.available_memory_bytes == 96 * GIB
    assert "set by hand to 96 GiB" in notes[0]
    hardware = HardwareProfile.model_validate({
        "os": "Windows 11", "arch": "AMD64",
        "cpu": {"model": "x", "physical_cores": 16, "logical_cores": 32},
        "memory": {"total_bytes": 32 * GIB, "available_bytes": 28 * GIB},
        "accelerators": [gpu.model_dump()],
    })
    assert available_accelerator_memory_bytes(hardware) == 96 * GIB


def test_dedicated_gpu_is_left_alone() -> None:
    accelerators, notes = apply_gpu_memory_override([_dgpu()], "96")

    assert accelerators == [_dgpu()]
    assert "no integrated GPU" in notes[0]


def test_unset_or_invalid_values_change_nothing() -> None:
    assert apply_gpu_memory_override([_igpu()], None) == ([_igpu()], [])
    for value in ("abc", "0", "-4", "nan"):
        accelerators, notes = apply_gpu_memory_override([_igpu()], value)
        assert accelerators == [_igpu()]
        assert "ignored" in notes[0]


def test_decimal_comma_is_accepted() -> None:
    accelerators, _ = apply_gpu_memory_override([_igpu()], "15,5")

    assert accelerators[0].available_memory_bytes == int(15.5 * GIB)
