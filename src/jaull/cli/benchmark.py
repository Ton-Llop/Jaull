"""``benchmark``: measure how fast a downloaded model runs on this PC, for the desktop app.

It is the TUI's speed measurement (``benchmark_plan_speed``: llama_bench_v2, pp512 and tg128,
five repetitions) for one model given by repository and quantization. The plan comes from the
same path as ``jaull run``, prepared for a benchmark, and the record is stored like any other,
so the Fastest policy can use it. It downloads only with ``--download``; otherwise a model that
is not on disk is an error.

While it measures, llama-bench's own progress (which test and run) comes through as
``progress`` lines with ``step`` and ``steps``, and each finished test with its speed.
``--history`` measures nothing: it lists the speeds stored for this model.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from jaull.advisor.service import AdvisorService
from jaull.application.execution import ExecutionPlanningError
from jaull.application.model_reference import normalize_repo_id
from jaull.artifacts.errors import ArtifactError
from jaull.cli.json_lines import emit
from jaull.cli.run import RunOptions, _plan_for_run
from jaull.domain.artifacts import ModelArtifact
from jaull.domain.benchmarks import (
    FASTEST_REPETITIONS,
    BenchmarkMeasurementKind,
    BenchmarkObservation,
    BenchmarkRecord,
)
from jaull.domain.execution_plans import ExecutionPlan
from jaull.exceptions import InvalidModelReferenceError, JaullError, QuantizationNotFoundError
from jaull.presentation.console import make_console
from jaull.runtime.llama_bench_progress import LlamaBenchProgress

#: Builds the plan to measure; a seam so tests need not scan, inspect and estimate.
PlanBuilder = Callable[[AdvisorService, str, ModelArtifact], ExecutionPlan]


def _default_plan(advisor: AdvisorService, repo_id: str, artifact: ModelArtifact) -> ExecutionPlan:
    return _plan_for_run(advisor, repo_id, artifact,
                         RunOptions(quantization=artifact.quantization, prompt=""))


def run_benchmark_speed(
    reference: str,
    *,
    quantization: str | None,
    advisor: AdvisorService | None = None,
    as_json: bool = False,
    plan_builder: PlanBuilder = _default_plan,
    allow_download: bool = False,
    validate: Callable[[BenchmarkRecord], str | None] | None = None,
) -> int:
    """``validate`` names what makes a finished run unusable, before any result is emitted."""
    console = make_console()

    def progress(message: str) -> None:
        if as_json:
            emit("progress", message=message)
        else:
            console.print(message, highlight=False, markup=False)

    reader = LlamaBenchProgress(FASTEST_REPETITIONS)

    def bench_line(line: str) -> None:
        update = reader.read(line)
        if update is None:
            return
        if as_json:
            emit("progress", message=update.message, step=update.step, steps=update.steps,
                 finished=update.finished, tokens_per_second=update.tokens_per_second)
        else:
            console.print(update.message, highlight=False, markup=False)

    def fail(code: int, message: str) -> int:
        if as_json:
            emit("error", message=message, code=code)
        else:
            console.print(f"Error: {message}", style="red", highlight=False, markup=False)
        return code

    resolved = advisor or AdvisorService.default()
    try:
        repo_id = normalize_repo_id(reference)
        artifact = resolved.resolve_artifact(repo_id, quantization=quantization)
        if not artifact.is_downloaded and not allow_download:
            return fail(4, "This model is not downloaded. Download it first (--download "
                           "downloads it, then measures).")
        progress("Planning how to run it on this PC")
        plan = plan_builder(resolved, repo_id, artifact)
        prepared = resolved.prepare_execution_plan(plan, on_progress=progress, for_benchmark=True)
        # The plan's preparation downloads a missing file (with progress) when allowed.
        result = resolved.benchmark_plan_speed(prepared.plan, allow_download=allow_download,
                                               on_progress=progress, on_bench_line=bench_line)
    except InvalidModelReferenceError as exc:
        return fail(2, str(exc))
    except QuantizationNotFoundError as exc:
        return fail(3, str(exc))
    except ArtifactError as exc:
        return fail(4, str(exc))
    except (ExecutionPlanningError, JaullError, OSError, ValueError) as exc:
        return fail(6, str(exc))

    observation = result.record.observation
    if not observation.success:
        return fail(7, observation.message or "llama-bench failed.")
    if validate is not None and (problem := validate(result.record)) is not None:
        return fail(8, problem)
    flags = {flag.name: flag.value for flag in prepared.plan.runtime.flags}
    payload: dict[str, Any] = {
        "benchmark_id": result.record.identity.benchmark_id,
        "saved_path": str(result.persisted_path) if result.persisted_path else None,
        "backend": (prepared.plan.backend_selection.selected_backend.value
                    if prepared.plan.backend_selection else None),
        "device": flags.get("--device"),
        "n_gpu_layers": flags.get("--n-gpu-layers"),
        "repetitions": observation.repetitions,
        "duration_seconds": observation.duration_seconds,
        **_speeds(observation),
    }

    if as_json:
        emit("result", **payload)
        return 0
    for name in ("prompt", "generation"):
        speed = payload[f"{name}_tokens_per_second"]
        if speed is not None:
            spread = payload[f"{name}_stddev"]
            tokens = payload[f"{name}_tokens"]
            line = f"{name.capitalize()}: {speed:.1f} tok/s (± {spread:.1f}, {tokens} tokens)"
            console.print(line,
                          highlight=False)
    console.print(f"Saved as {payload['benchmark_id']}.", highlight=False)
    return 0


def _speeds(observation: BenchmarkObservation) -> dict[str, Any]:
    """Tokens, mean and spread of the prompt (prefill) and generation tests."""
    speeds: dict[str, Any] = {}
    for kind, name in ((BenchmarkMeasurementKind.PREFILL, "prompt"),
                       (BenchmarkMeasurementKind.GENERATION, "generation")):
        found = next((m for m in observation.measurements if m.kind is kind), None)
        speeds[f"{name}_tokens"] = found.tokens if found else None
        speeds[f"{name}_tokens_per_second"] = found.mean_tokens_per_second if found else None
        speeds[f"{name}_stddev"] = found.stddev_tokens_per_second if found else None
    return speeds


def _history_entry(record: BenchmarkRecord) -> dict[str, Any]:
    return {
        "benchmark_id": record.identity.benchmark_id,
        "created_at": record.identity.created_at.isoformat(timespec="seconds"),
        "methodology": record.observation.methodology,
        "backend": record.requested_backend.value,
        "device": record.requested_device,
        "gpu_layers": record.gpu_layers.label,
        "repetitions": record.observation.repetitions,
        **_speeds(record.observation),
    }


def run_benchmark_history(
    reference: str,
    *,
    quantization: str | None,
    advisor: AdvisorService | None = None,
    as_json: bool = False,
) -> int:
    """The speeds stored for one model (repository and quantization), newest first.

    Only successful llama-bench runs of that repository and quantization, whatever the
    protocol: each says its methodology. Whether one applies to a ranking is the
    Fastest policy's decision, not this list's.
    """
    console = make_console()
    resolved = advisor or AdvisorService.default()
    try:
        repo_id = normalize_repo_id(reference)
    except InvalidModelReferenceError as exc:
        if as_json:
            emit("error", message=str(exc), code=2)
        else:
            console.print(f"Error: {exc}", style="red", highlight=False, markup=False)
        return 2
    wanted = (quantization or "").casefold()
    found: list[BenchmarkRecord] = []
    for benchmark_id in resolved.list_benchmark_ids():
        try:
            record = resolved.load_benchmark_record(benchmark_id)
        except (JaullError, OSError, ValueError):
            continue  # an unreadable record is skipped, not fatal for the list
        same_file = (record.artifact.repo_id.casefold() == repo_id.casefold()
                     and (record.artifact.quantization or "").casefold() == wanted)
        if same_file and record.observation.success and record.observation.measurements:
            found.append(record)
    found.sort(key=lambda item: item.identity.created_at, reverse=True)
    entries = [_history_entry(record) for record in found]
    if as_json:
        emit("history", repo_id=repo_id, quantization=quantization, runs=entries)
        return 0
    if not entries:
        console.print("No speed stored for this model yet.", highlight=False)
    for entry in entries:
        writing = entry["generation_tokens_per_second"] or 0.0
        reading = entry["prompt_tokens_per_second"] or 0.0
        console.print(
            f"{entry['created_at']}  writing {writing:.1f} tok/s, prompt {reading:.1f} tok/s, "
            f"{entry['backend']}, {entry['gpu_layers']} ({entry['methodology']})",
            highlight=False, markup=False,
        )
    return 0


def _calibration_plan(
    advisor: AdvisorService, repo_id: str, artifact: ModelArtifact,
) -> ExecutionPlan:
    return advisor.cpu_speed_calibration_plan(artifact)


def run_cpu_speed_calibration(
    *,
    advisor: AdvisorService | None = None,
    as_json: bool = False,
    allow_download: bool = False,
    status_only: bool = False,
) -> int:
    """D135's calibration: the calibration model measured on the CPU, so CPU plans get a speed.

    ``status_only`` measures nothing: it says whether this PC is calibrated, and the size and
    state of the calibration file, for a front end to ask before downloading it.
    """
    from jaull.recommendation import policies

    resolved = advisor or AdvisorService.default()
    if not status_only:
        # The new run itself, not any calibration on disk: an older valid one would otherwise
        # hide a wrong new one. The predictor keeps using the older one.
        return run_benchmark_speed(
            policies.CPU_SPEED_CALIBRATION_REPO,
            quantization=policies.CPU_SPEED_CALIBRATION_QUANTIZATION,
            advisor=resolved, as_json=as_json, plan_builder=_calibration_plan,
            allow_download=allow_download,
            validate=lambda record: None if resolved.is_cpu_speed_calibration(record) else (
                "The run was stored, but it does not follow the calibration protocol "
                "(llama_bench_v2 on the CPU), so it is not used to predict speed."
            ),
        )
    console = make_console()
    calibrated = resolved.cpu_speed_calibrated()
    try:
        artifact = resolved.cpu_speed_calibration_artifact()
    except (ArtifactError, JaullError, OSError) as exc:
        artifact = None
        problem = str(exc)
    payload = {
        "calibrated": calibrated,
        "repo_id": policies.CPU_SPEED_CALIBRATION_REPO,
        "quantization": policies.CPU_SPEED_CALIBRATION_QUANTIZATION,
        "size_bytes": artifact.size_bytes if artifact else None,
        "downloaded": artifact.is_downloaded if artifact else None,
    }
    if as_json:
        emit("calibration", **payload, **({} if artifact else {"message": problem}))
        return 0
    console.print("This PC is calibrated for CPU speed." if calibrated
                  else "This PC is not calibrated for CPU speed yet.", highlight=False)
    if artifact is not None:
        size = f"{artifact.size_bytes / 1e9:.1f} GB" if artifact.size_bytes else "unknown size"
        state = "downloaded" if artifact.is_downloaded else "not downloaded"
        console.print(f"Calibration model: {artifact.repo_id} {artifact.quantization}, "
                      f"{size}, {state}.", highlight=False, markup=False)
    return 0
