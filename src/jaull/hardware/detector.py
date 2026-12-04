from __future__ import annotations

import os
import platform
import re
from collections.abc import Callable
from dataclasses import dataclass

from jaull.domain.execution_environment import wsl2_acceleration_note
from jaull.domain.hardware import (
    AcceleratorProfile,
    AcceleratorVendor,
    BackendAvailability,
    ComputeBackendInfo,
    HardwareProfile,
)
from jaull.hardware.cpu import detect_cpu
from jaull.hardware.gpu_memory_override import GPU_MEMORY_ENV, apply_gpu_memory_override
from jaull.hardware.linux_drm import (
    detect_drm_adapters,
    normalized_pci_bus,
    normalized_pci_id,
)
from jaull.hardware.memory import detect_memory
from jaull.hardware.nvidia import NvmlProvider, detect_nvidia_gpus
from jaull.hardware.storage import detect_storage
from jaull.hardware.vulkan import (
    VULKANINFO_MISSING_WARNING,
    VulkanCommandRunner,
    VulkanProbe,
    detect_vulkan_accelerators,
)
from jaull.hardware.windows_adapters import WindowsCommandRunner, detect_windows_adapters

# Keys reported to ``on_step``, in the order they complete. The guided UI uses
# these to advance a progress list as each real probe returns — there is no
# artificial pacing, a step turns green exactly when its probe finishes.
STEP_OS = "os"
STEP_CPU = "cpu"
STEP_GPU = "gpu"
STEP_STORAGE = "storage"
STEP_PROFILE = "profile"


def detect_hardware(
    nvml_provider: NvmlProvider | None = None,
    on_step: Callable[[str], None] | None = None,
    *,
    vulkan_command_runner: VulkanCommandRunner | None = None,
    windows_command_runner: WindowsCommandRunner | None = None,
) -> HardwareProfile:
    warnings: list[str] = []
    notify = on_step if on_step is not None else _ignore

    os_name = _os_display_name()
    notify(STEP_OS)

    cpu = detect_cpu()
    memory = detect_memory()
    notify(STEP_CPU)

    nvidia = detect_nvidia_gpus(nvml_provider)
    vulkan = detect_vulkan_accelerators(vulkan_command_runner)
    windows = detect_windows_adapters(windows_command_runner)
    scan = combine_accelerators(
        nvidia.accelerators, vulkan, windows.accelerators, detect_drm_adapters(),
    )
    accelerators, override_notes = apply_gpu_memory_override(
        scan.accelerators, os.environ.get(GPU_MEMORY_ENV),
    )
    warnings.extend(override_notes)
    # The guidance names the card and what to install, so the generic note is redundant.
    warnings.extend(
        warning for warning in vulkan.warnings
        if not (scan.guidance and warning == VULKANINFO_MISSING_WARNING)
    )
    warnings.extend(windows.warnings)
    warnings.extend(scan.guidance)
    # NVML is NVIDIA-specific. Its absence is normal on CPU/AMD/Intel systems,
    # so surface its warnings only when another probe confirms NVIDIA hardware.
    if any(item.vendor is AcceleratorVendor.NVIDIA for item in accelerators):
        warnings[:0] = nvidia.warnings
    # Said where the user already reads warnings (scan, the guided hardware screen),
    # not only in `jaull doctor`.
    if (note := wsl2_acceleration_note(os_name, accelerators)) is not None:
        warnings.append(note)
    notify(STEP_GPU)

    storage = detect_storage()
    if not storage:
        warnings.append("No storage partitions could be enumerated.")
    notify(STEP_STORAGE)

    profile = HardwareProfile(
        os=os_name,
        os_version=platform.version(),
        arch=platform.machine() or "unknown",
        cpu=cpu,
        memory=memory,
        storage=storage,
        gpus=nvidia.gpus,
        accelerators=accelerators,
        warnings=warnings,
    )
    notify(STEP_PROFILE)
    return profile


@dataclass(frozen=True)
class AcceleratorScan:
    accelerators: list[AcceleratorProfile]
    #: What to do about GPUs the kernel lists but no backend probe confirmed.
    guidance: list[str]


def combine_accelerators(
    nvidia: list[AcceleratorProfile],
    vulkan: VulkanProbe,
    windows: list[AcceleratorProfile],
    drm: list[AcceleratorProfile],
) -> AcceleratorScan:
    """One list of accelerators from every probe, shared by ``scan`` and ``doctor``.

    Backend probes come first; the Windows and Linux kernel listings only identify.
    A kernel-listed GPU is added only when no other probe reported it, so a card
    with a missing or too-old Vulkan driver is still shown, with a note saying why.
    """
    accelerators = merge_accelerators([*nvidia], vulkan.accelerators)
    # Identification only, merged last: a backend probe's type and memory win,
    # and an adapter no probe confirmed stays listed with no backend available.
    accelerators = merge_accelerators(accelerators, windows)
    unreported = [card for card in drm if not _already_reported(card, accelerators)]
    return AcceleratorScan(
        accelerators=[*accelerators, *unreported],
        guidance=[_unconfirmed_gpu_guidance(card, vulkan) for card in unreported],
    )


def _already_reported(card: AcceleratorProfile, accelerators: list[AcceleratorProfile]) -> bool:
    bus = normalized_pci_bus(card.pci_bus_id)
    for existing in accelerators:
        if bus is not None and normalized_pci_bus(existing.pci_bus_id) == bus:
            return True
        same_vendor = normalized_pci_id(existing.vendor_id) == card.vendor_id
        if same_vendor and normalized_pci_id(existing.device_id) == card.device_id:
            return True
        # NVML reports the vendor and bus but no device ID.
        if same_vendor and existing.device_id is None and existing.vendor is card.vendor:
            return True
    return False


def _unconfirmed_gpu_guidance(card: AcceleratorProfile, vulkan: VulkanProbe) -> str:
    seen = f"The Linux kernel lists {card.name}"
    if vulkan.tool_missing:
        return (
            f"{seen}, but vulkaninfo is not installed, so Jaull cannot check Vulkan on it. "
            "Install the vulkan-tools package (Debian/Ubuntu: sudo apt install vulkan-tools; "
            "Fedora: sudo dnf install vulkan-tools; Arch: sudo pacman -S vulkan-tools) "
            "and scan again."
        )
    if vulkan.ran:
        exposed = [item.name for item in vulkan.accelerators]
        only = f" (it lists only: {', '.join(exposed)})" if exposed else ""
        return (
            f"{seen}, but Vulkan does not expose it{only}. The GPU driver may be too old "
            "for this card: update Mesa and the kernel, then scan again."
        )
    return f"{seen}, but vulkaninfo failed, so Vulkan could not be checked on it."


def _ignore(step: str) -> None:
    del step


def _os_display_name() -> str:
    system = platform.system()
    release = platform.release()
    if system and release:
        return f"{system} {release}"
    return system or "unknown"


def merge_accelerators(
    base: list[AcceleratorProfile],
    additions: list[AcceleratorProfile],
) -> list[AcceleratorProfile]:
    merged = list(base)
    for addition in additions:
        index = _matching_accelerator_index(merged, addition)
        if index is None:
            merged.append(addition)
            continue
        existing = merged[index]
        merged[index] = existing.model_copy(
            update={
                "uuid": existing.uuid or addition.uuid,
                "pci_bus_id": existing.pci_bus_id or addition.pci_bus_id,
                "vendor_id": existing.vendor_id or addition.vendor_id,
                "device_id": existing.device_id or addition.device_id,
                "detection_sources": _merge_sources(
                    existing.detection_sources, addition.detection_sources
                ),
                "backends": _merge_backends(existing.backends, addition.backends),
            }
        )
    return merged


def _matching_accelerator_index(
    accelerators: list[AcceleratorProfile], candidate: AcceleratorProfile
) -> int | None:
    for index, existing in enumerate(accelerators):
        if _same_stable_identity(existing, candidate):
            return index

    matches: list[int] = []
    candidate_name = _normalized_name(candidate.name)
    for index, existing in enumerate(accelerators):
        if existing.vendor is not candidate.vendor:
            continue
        existing_name = _normalized_name(existing.name)
        if existing_name == candidate_name:
            matches.append(index)
            continue
        if existing_name and candidate_name and (
            existing_name in candidate_name or candidate_name in existing_name
        ):
            matches.append(index)
            continue
        if _likely_same_device_name(existing_name, candidate_name):
            matches.append(index)

    unique_matches = sorted(set(matches))
    if len(unique_matches) == 1:
        return unique_matches[0]
    return None


def _same_stable_identity(
    existing: AcceleratorProfile, candidate: AcceleratorProfile
) -> bool:
    if existing.uuid and candidate.uuid and existing.uuid == candidate.uuid:
        return True
    if (
        existing.pci_bus_id
        and candidate.pci_bus_id
        and existing.pci_bus_id == candidate.pci_bus_id
    ):
        return True
    return (
        existing.vendor is candidate.vendor
        and existing.vendor_id is not None
        and existing.vendor_id == candidate.vendor_id
        and existing.device_id is not None
        and existing.device_id == candidate.device_id
        and _normalized_name(existing.name) == _normalized_name(candidate.name)
    )


def _merge_backends(
    existing: list[ComputeBackendInfo],
    additions: list[ComputeBackendInfo],
) -> list[ComputeBackendInfo]:
    merged = list(existing)
    for addition in additions:
        for index, current in enumerate(merged):
            if current.backend is addition.backend:
                merged[index] = _stronger_backend(current, addition)
                break
        else:
            merged.append(addition)
    return merged


def _normalized_name(name: str) -> str:
    return " ".join(name.casefold().split())


def _merge_sources(left: list[str], right: list[str]) -> list[str]:
    return list(dict.fromkeys([*left, *right]))


def _likely_same_device_name(left: str, right: str) -> bool:
    left_tokens = _device_tokens(left)
    right_tokens = _device_tokens(right)
    if not left_tokens or not right_tokens:
        return False
    overlap = left_tokens & right_tokens
    return len(overlap) >= 2 and (
        any(token.isdigit() for token in overlap)
        or overlap in (left_tokens, right_tokens)
    )


def _device_tokens(name: str) -> set[str]:
    tokens = set(re.findall(r"[a-z0-9]+", name.casefold()))
    return tokens - {"nvidia", "geforce", "amd", "intel", "graphics", "tm"}


def _stronger_backend(
    current: ComputeBackendInfo, candidate: ComputeBackendInfo
) -> ComputeBackendInfo:
    if _availability_rank(candidate.availability) > _availability_rank(
        current.availability
    ):
        return candidate
    if _availability_rank(candidate.availability) < _availability_rank(
        current.availability
    ):
        return current
    if candidate.software_renderer and not current.software_renderer:
        return candidate
    if candidate.detail and not current.detail:
        return candidate
    return current


def _availability_rank(availability: BackendAvailability) -> int:
    if availability is BackendAvailability.AVAILABLE:
        return 3
    if availability is BackendAvailability.UNAVAILABLE:
        return 2
    return 1


# Kept so existing callers and tests keep working; the public name is the contract.
_merge_accelerators = merge_accelerators
