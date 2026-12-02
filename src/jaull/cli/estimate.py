"""``estimate`` subcommand: memory footprint + compatibility for a model."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass

from rich.console import Console

from jaull.advisor.service import AdvisorService
from jaull.application.model_reference import normalize_repo_id
from jaull.domain.hardware import (
    AcceleratorProfile,
    AcceleratorType,
    HardwareProfile,
    MemoryInfo,
)
from jaull.domain.inference import (
    InferenceConfiguration,
    TargetDevice,
    WeightPrecision,
)
from jaull.domain.model import ModelAnalysis
from jaull.estimator.policies import DEVICE_RESERVE_DEFAULT_BYTES
from jaull.exceptions import (
    EstimationError,
    HuggingFaceUnavailableError,
    InvalidModelReferenceError,
    ModelAccessDeniedError,
    ModelNotFoundError,
    QuantizationNotFoundError,
)
from jaull.presentation.console import make_console
from jaull.presentation.estimation_report import (
    render_context_sweep,
    render_estimate,
    render_estimate_brief,
)
from jaull.reporting.context_sweep import context_sweep_to_json_dict
from jaull.reporting.estimation import estimate_to_json_dict

_DEFAULT_CONTEXT_FALLBACK = 4096
_GIB = 1024 * 1024 * 1024


@dataclass(frozen=True)
class EstimateOptions:
    quantization: str | None = None
    dtype: WeightPrecision | None = None
    context: int | None = None
    batch_size: int = 1
    device: TargetDevice = TargetDevice.AUTO
    kv_dtype: WeightPrecision = WeightPrecision.FLOAT16
    safety_margin_percent: float | None = None
    device_reserve_gib: float = DEVICE_RESERVE_DEFAULT_BYTES / _GIB
    ram_reserve_gib: float | None = None
    as_json: bool = False
    resolve_base_model: bool = True
    recommend_runtime: bool = True
    context_sweep: bool = False
    vram_gib: float | None = None
    ram_gib: float | None = None
    brief: bool = False


def assumed_hardware(
    hardware: HardwareProfile, vram_gib: float | None, ram_gib: float | None,
) -> HardwareProfile:
    """The detected machine with the VRAM and RAM the person asked to assume."""
    update: dict[str, object] = {}
    notes = []
    if vram_gib is not None:
        vram = int(vram_gib * _GIB)
        update["gpus"] = []
        update["accelerators"] = [AcceleratorProfile(
            name=f"Assumed GPU ({vram_gib:g} GiB free)", type=AcceleratorType.DEDICATED,
            dedicated_memory_bytes=vram, available_memory_bytes=vram,
            detection_sources=["--vram-gib"],
        )]
        notes.append(f"VRAM assumed with --vram-gib {vram_gib:g}, not detected.")
    if ram_gib is not None:
        ram = int(ram_gib * _GIB)
        update["memory"] = MemoryInfo(
            total_bytes=max(hardware.memory.total_bytes, ram), available_bytes=ram,
        )
        notes.append(f"Available RAM assumed with --ram-gib {ram_gib:g}, not detected.")
    if not update:
        return hardware
    update["warnings"] = [*hardware.warnings, *notes]
    return hardware.model_copy(update=update)


def run_estimate(
    reference: str,
    options: EstimateOptions,
    advisor: AdvisorService | None = None,
) -> int:
    console = make_console()
    if options.context_sweep and options.context is not None:
        _print_error(
            console,
            ValueError(
                "--context-sweep tries several contexts: do not combine it with --context."
            ),
            options.as_json,
        )
        return 2
    resolved = advisor or AdvisorService.default()

    try:
        repo_id = normalize_repo_id(reference)
    except InvalidModelReferenceError as exc:
        _print_error(console, exc, options.as_json)
        return 2

    try:
        analysis = resolved.inspect_model(repo_id)
    except ModelNotFoundError as exc:
        _print_error(console, exc, options.as_json)
        return 3
    except ModelAccessDeniedError as exc:
        _print_error(console, exc, options.as_json)
        if not options.as_json:
            console.print(
                "[dim]Set HF_TOKEN in your environment if you have been granted access.[/dim]"
            )
        return 4
    except HuggingFaceUnavailableError as exc:
        _print_error(console, exc, options.as_json)
        return 5

    inference_cfg = _build_configuration(
        analysis_config_context=_config_context(analysis),
        options=options,
    )

    hardware = assumed_hardware(resolved.scan_hardware(), options.vram_gib, options.ram_gib)

    if options.context_sweep:
        return _run_context_sweep(
            resolved, repo_id, analysis, hardware, inference_cfg, options, console
        )

    try:
        estimate = resolved.estimate_model(
            analysis=analysis,
            hardware=hardware,
            inference_cfg=inference_cfg,
            resolve_base_model=options.resolve_base_model,
            recommend_runtime=options.recommend_runtime,
        )
    except QuantizationNotFoundError as exc:
        _print_error(console, exc, options.as_json)
        return 7
    except EstimationError as exc:
        _print_error(console, exc, options.as_json)
        return 8

    assumed = _assumed_notes(options)
    if assumed:
        estimate = estimate.model_copy(update={"assumptions": [*assumed, *estimate.assumptions]})

    if options.as_json:
        payload = estimate_to_json_dict(estimate)
        sys.stdout.write(json.dumps(payload, indent=2, default=str))
        sys.stdout.write("\n")
        return 0

    (render_estimate_brief if options.brief else render_estimate)(estimate, console)
    return 0


def _run_context_sweep(
    advisor: AdvisorService,
    repo_id: str,
    analysis: ModelAnalysis,
    hardware: HardwareProfile,
    inference_cfg: InferenceConfiguration,
    options: EstimateOptions,
    console: Console,
) -> int:
    try:
        sweep = advisor.sweep_context_for_model(
            analysis,
            hardware,
            inference_cfg,
            resolve_base_model=options.resolve_base_model,
        )
    except QuantizationNotFoundError as exc:
        _print_error(console, exc, options.as_json)
        return 7
    except EstimationError as exc:
        _print_error(console, exc, options.as_json)
        return 8

    assumed = _assumed_notes(options)
    if options.as_json:
        payload = context_sweep_to_json_dict(repo_id, sweep)
        if assumed:
            payload["assumed_hardware"] = assumed
        sys.stdout.write(json.dumps(payload, indent=2))
        sys.stdout.write("\n")
        return 0

    render_context_sweep(repo_id, sweep, console)
    for note in assumed:
        console.print(f"[yellow]! {note}[/yellow]")
    return 0


def _assumed_notes(options: EstimateOptions) -> list[str]:
    notes = []
    if options.vram_gib is not None:
        notes.append(f"VRAM assumed with --vram-gib {options.vram_gib:g}, not detected.")
    if options.ram_gib is not None:
        notes.append(f"Available RAM assumed with --ram-gib {options.ram_gib:g}, not detected.")
    return notes


def _config_context(analysis: ModelAnalysis) -> int | None:
    if analysis.config and analysis.config.max_position_embeddings:
        return int(analysis.config.max_position_embeddings)
    return None


def _build_configuration(
    analysis_config_context: int | None, options: EstimateOptions
) -> InferenceConfiguration:
    context = options.context or analysis_config_context or _DEFAULT_CONTEXT_FALLBACK
    reserve_bytes = int(options.device_reserve_gib * _GIB)
    config = InferenceConfiguration(
        context_length=context,
        batch_size=options.batch_size,
        target_device=options.device,
        precision=options.dtype,
        quantization=options.quantization,
        kv_cache_dtype=options.kv_dtype,
        device_reserve_bytes=reserve_bytes,
        ram_reserve_bytes=(
            None if options.ram_reserve_gib is None else int(options.ram_reserve_gib * _GIB)
        ),
    )
    if options.safety_margin_percent is not None:
        config = config.model_copy(update={"safety_margin_percent": options.safety_margin_percent})
    return config


def _print_error(console: Console, exc: Exception, as_json: bool) -> None:
    message = str(exc)
    if as_json:
        payload = {"schema_version": 1, "error": {"message": message}}
        sys.stderr.write(json.dumps(payload) + "\n")
    else:
        console.print(f"[red]{message}[/red]")


__all__ = ["EstimateOptions", "run_estimate"]
