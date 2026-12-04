"""GPU memory set by hand, for an integrated GPU whose own memory Jaull cannot detect.

Some AMD APUs give part of the RAM to the GPU in the BIOS. The system then reports only the
rest as RAM and the GPU as integrated, so Jaull planned against that RAM alone (issue #32).
JAULL_GPU_MEMORY_GIB gives the integrated GPU the memory the person assigned to it.
"""

from __future__ import annotations

import math

from jaull.domain.hardware import AcceleratorProfile, AcceleratorType

GPU_MEMORY_ENV = "JAULL_GPU_MEMORY_GIB"
_GIB = 1024**3


def apply_gpu_memory_override(
    accelerators: list[AcceleratorProfile], value: str | None,
) -> tuple[list[AcceleratorProfile], list[str]]:
    """The accelerators with the hand-set memory on the integrated GPU, and what to tell."""
    if not value or not value.strip():
        return accelerators, []
    try:
        gib = float(value.strip().replace(",", "."))
    except ValueError:
        gib = math.nan
    if not math.isfinite(gib) or gib <= 0:
        note = f"{GPU_MEMORY_ENV}={value!r} is not a positive number of GiB; ignored."
        return accelerators, [note]
    targets = [i for i, item in enumerate(accelerators) if item.type is AcceleratorType.INTEGRATED]
    if not targets:
        return accelerators, [f"{GPU_MEMORY_ENV} is set, but there is no integrated GPU; ignored."]
    size = int(gib * _GIB)
    result = list(accelerators)
    for i in targets:
        item = result[i]
        result[i] = item.model_copy(update={
            "type": AcceleratorType.DEDICATED,
            "shared_memory": False,
            "dedicated_memory_bytes": size,
            "available_memory_bytes": size,
            "detection_sources": [*item.detection_sources, GPU_MEMORY_ENV],
        })
    names = ", ".join(result[i].name for i in targets)
    return result, [f"GPU memory of {names} set by hand to {gib:g} GiB ({GPU_MEMORY_ENV}), "
                    "not detected."]


__all__ = ["GPU_MEMORY_ENV", "apply_gpu_memory_override"]
