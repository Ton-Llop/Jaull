"""llama.cpp recommendation builder."""

from __future__ import annotations

from pathlib import PurePosixPath

from jaull.domain.enums import RepositoryType
from jaull.domain.estimation import EstimationConfidence, MemoryEstimate
from jaull.domain.hardware import HardwareProfile
from jaull.domain.inference import WeightPrecision
from jaull.domain.runtime import (
    RuntimeFlag,
    RuntimeFlagSource,
    RuntimeName,
    RuntimeRecommendation,
)
from jaull.runtime.llama_cpp_launch_policy import pick_gpu_layers
from jaull.runtime.llama_cpp_tensor_policy import LlamaCppTensorContext
from jaull.runtime.policies import MiB


def build(
    estimate: MemoryEstimate, hardware: HardwareProfile, *,
    tensor_context: LlamaCppTensorContext | None = None,
) -> RuntimeRecommendation:
    del hardware  # the launch policy reads everything it needs from the estimate
    cfg = estimate.inference_configuration
    if cfg.kv_cache_dtype is not WeightPrecision.FLOAT16:
        return RuntimeRecommendation(
            runtime=RuntimeName.UNKNOWN,
            confidence=EstimationConfidence.UNKNOWN,
            warnings=["GGUF execution currently supports only FP16 KV cache; no launch produced."],
        )
    variant = estimate.weights.gguf_variant or "model"
    file_hint = _first_gguf_filename(estimate) or f"{variant}.gguf"

    layer_plan = pick_gpu_layers(estimate, tensor_context=tensor_context)
    n_gpu_layers = layer_plan.n_gpu_layers
    reasons = layer_plan.reasons
    warnings = layer_plan.warnings
    confidence = layer_plan.confidence

    flags = [
        RuntimeFlag(
            name="--model",
            value=file_hint,
            source=RuntimeFlagSource.USER_INPUT,
            explanation=(
                "Path to the .gguf file. Download it first with "
                "`huggingface-cli download` and pass the resulting local path."
            ),
        ),
        RuntimeFlag(
            name="--ctx-size",
            value=str(cfg.context_length),
            source=RuntimeFlagSource.ESTIMATE,
            explanation="Context length used for the memory estimate.",
        ),
        RuntimeFlag(
            name="--n-gpu-layers",
            value=str(n_gpu_layers),
            source=RuntimeFlagSource.HARDWARE,
            explanation=(
                "llama.cpp offload units requested by the launch policy. -1 means all."
            ),
        ),
    ]

    command = (
        f"llama-server --model {file_hint} --ctx-size {cfg.context_length} "
        f"--n-gpu-layers {n_gpu_layers}"
    )
    fit_target_mib = _fit_target_mib(estimate, n_gpu_layers)
    if fit_target_mib is not None:
        flags.append(
            RuntimeFlag(
                name="--fit-target",
                value=str(fit_target_mib),
                source=RuntimeFlagSource.POLICY,
                explanation=(
                    "VRAM llama.cpp leaves free when it fits all layers: the estimate's "
                    "reserve (D134) instead of llama.cpp's default 1024 MiB."
                ),
            )
        )
        command += f" --fit-target {fit_target_mib}"

    return RuntimeRecommendation(
        runtime=RuntimeName.LLAMA_CPP,
        command_preview=command,
        python_snippet=None,
        flags=flags,
        reasons=[*reasons, (
            "Prompt-token batching uses the llama.cpp runtime default. "
            "The estimate's sequence batch size is not a --batch-size token limit."
        )],
        warnings=warnings,
        confidence=confidence,
    )


def _fit_target_mib(estimate: MemoryEstimate, n_gpu_layers: int) -> int | None:
    """llama.cpp refits ``-1`` with its own 1 GiB target; pass the plan's reserve instead."""
    reserve = estimate.device_reserve.bytes
    if n_gpu_layers != -1 or estimate.repository_type is not RepositoryType.GGUF or not reserve:
        return None
    return reserve // MiB


def _first_gguf_filename(estimate: MemoryEstimate) -> str | None:
    variant = estimate.weights.gguf_variant
    if variant is None:
        return None
    # Walk the analysis? We don't have it here — the caller passes only the estimate.
    # Fall back to a stable placeholder including the variant name.
    return f"{PurePosixPath(estimate.repository.repo_id).name}.{variant}.gguf"


__all__ = ["build"]
