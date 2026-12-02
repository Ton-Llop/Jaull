"""Rich rendering of the estimation view."""

from __future__ import annotations

from rich.console import Console, Group
from rich.table import Table
from rich.text import Text

from jaull.domain.estimation import (
    CompatibilityStatus,
    MemoryComponent,
    MemoryEstimate,
)
from jaull.estimator.context_fit import ContextSweep
from jaull.presentation.console import format_bytes


def exact_mib(value: int | None) -> str:
    """Not rounded to GiB: a few MiB decide whether a model fits."""
    return "unknown" if value is None else f"{value / 2**20:,.1f} MiB"


def render_estimate(estimate: MemoryEstimate, console: Console) -> None:
    console.print(_header_table(estimate))
    console.print()
    console.print(_breakdown_table(estimate))
    console.print()
    console.print(_resources_table(estimate))
    console.print()
    console.print(_assessment_table(estimate))

    if estimate.runtime_recommendation is not None:
        console.print()
        _render_runtime(estimate.runtime_recommendation, console)

    if estimate.assumptions:
        console.print()
        console.print("[bold]Assumptions[/bold]")
        for line in estimate.assumptions:
            console.print(f"  - {line}")

    if estimate.warnings:
        console.print()
        console.print("[bold]Warnings[/bold]")
        for warning in estimate.warnings:
            console.print(f"[yellow]  ! {warning}[/yellow]")


def render_estimate_brief(estimate: MemoryEstimate, console: Console) -> None:
    """The breakdown, what is available and the verdict, in exact MiB."""
    assessment = estimate.assessment
    variant = estimate.weights.gguf_variant or (
        estimate.weights.precision.value if estimate.weights.precision else "")
    console.print(f"[bold]{estimate.repository.repo_id}[/bold]  {variant}  "
                  f"{estimate.inference_configuration.context_length:,} tokens")
    table = Table(show_header=False, box=None, pad_edge=False)
    table.add_column("Item", style="cyan", no_wrap=True)
    table.add_column("MiB", justify="right", no_wrap=True)
    table.add_column("How")
    consumed = _components(estimate)[:3]
    for component in consumed:
        table.add_row(component.name, exact_mib(component.bytes), component.explanation)
    sizes = [component.bytes for component in consumed]
    physical = None if None in sizes else sum(size for size in sizes if size is not None)
    table.add_row("[bold]Physical[/bold]", exact_mib(physical), "weights + KV cache + overhead")
    for component in _components(estimate)[3:]:
        table.add_row(component.name, exact_mib(component.bytes), component.explanation)
    table.add_row("[bold]Total[/bold]", exact_mib(estimate.total_bytes), "")
    available = (assessment.available_vram_bytes if assessment.effective_device.value == "gpu"
                 else assessment.available_ram_bytes)
    table.add_row(f"Available ({assessment.effective_device.value})", exact_mib(available), "")
    console.print(table)
    ratio = f", {assessment.ratio * 100:.1f}% used" if assessment.ratio is not None else ""
    console.print(f"Result: {_pretty_status(assessment.status)}{ratio}, "
                  f"confidence {assessment.confidence.value}")
    for line in estimate.assumptions:
        if "--vram-gib" in line or "--ram-gib" in line:
            console.print(f"[yellow]! {line}[/yellow]")


def _render_runtime(recommendation: object, console: Console) -> None:
    from jaull.domain.runtime import RuntimeName, RuntimeRecommendation

    assert isinstance(recommendation, RuntimeRecommendation)

    header = Table(
        title="Recommended runtime", show_header=False, box=None, pad_edge=False
    )
    header.add_column("Field", style="bold cyan", no_wrap=True)
    header.add_column("Value")
    header.add_row("Runtime", recommendation.runtime.value)
    header.add_row("Confidence", recommendation.confidence.value)
    if recommendation.alternatives:
        header.add_row(
            "Alternatives",
            ", ".join(alt.value for alt in recommendation.alternatives),
        )
    console.print(header)

    if recommendation.command_preview:
        console.print()
        console.print("[bold]Command[/bold]")
        console.print(f"  $ {recommendation.command_preview}")

    if recommendation.python_snippet:
        console.print()
        console.print("[bold]Python snippet[/bold]")
        for line in recommendation.python_snippet.splitlines():
            console.print(f"  {line}")

    if recommendation.flags:
        console.print()
        flag_table = Table(title="Flags", show_lines=False)
        flag_table.add_column("Flag", style="cyan")
        flag_table.add_column("Value")
        flag_table.add_column("Source")
        flag_table.add_column("Explanation")
        for flag in recommendation.flags:
            flag_table.add_row(
                flag.name, flag.value, flag.source.value, flag.explanation
            )
        console.print(flag_table)

    for reason in recommendation.reasons:
        console.print(f"  [dim]· {reason}[/dim]")
    for warning in recommendation.warnings:
        console.print(f"[yellow]  ! {warning}[/yellow]")

    if recommendation.runtime is RuntimeName.UNKNOWN and not recommendation.warnings:
        console.print("  [dim]No runtime recommendation available.[/dim]")


def _header_table(estimate: MemoryEstimate) -> Table:
    cfg = estimate.inference_configuration
    table = Table(title="Model estimation", show_header=False, box=None, pad_edge=False)
    table.add_column("Field", style="bold cyan", no_wrap=True)
    table.add_column("Value")
    table.add_row("Repository", estimate.repository.repo_id)
    table.add_row("Repository type", estimate.repository_type.value)
    if estimate.weights.gguf_variant:
        table.add_row("Selected variant", estimate.weights.gguf_variant)
    if estimate.weights.precision:
        table.add_row("Weight precision", estimate.weights.precision.value)

    base = estimate.base_model_resolution
    if base and base.repo_id:
        table.add_row("Base model", base.repo_id)
        table.add_row("Base model source", base.source.value)
    if estimate.configuration_sources:
        distinct = sorted({s.value for s in estimate.configuration_sources.values()})
        table.add_row("Configuration source", " + ".join(distinct))

    table.add_row("Context length", str(cfg.context_length))
    table.add_row("Batch size", str(cfg.batch_size))
    table.add_row("Target device", cfg.target_device.value)
    table.add_row("KV cache dtype", cfg.kv_cache_dtype.value)
    return table


def _breakdown_table(estimate: MemoryEstimate) -> Table:
    table = Table(title="Memory breakdown", show_lines=False)
    table.add_column("Component", style="cyan")
    table.add_column("Size", justify="right")
    table.add_column("Source")
    table.add_column("Explanation")

    for component in _components(estimate):
        table.add_row(
            component.name,
            exact_mib(component.bytes),
            component.source.value,
            component.explanation,
        )

    if estimate.total_bytes is not None:
        if estimate.assessment.physical_bytes is not None:
            table.add_row("Estimated consumption", exact_mib(estimate.physical_bytes), "", "")
            table.add_row("Reserve shortfall", exact_mib(
                estimate.assessment.reserve_shortfall_bytes
            ), "", "")
        table.add_row(
            "Budget including reserve" if estimate.assessment.physical_bytes is not None
            else "Total required", exact_mib(estimate.total_bytes), "", "",
        )
    for component in estimate.runtime_overhead.components:
        table.add_row(
            component.name + " (overhead detail)", exact_mib(component.bytes),
            component.source.value, component.explanation,
        )

    return table


def _resources_table(estimate: MemoryEstimate) -> Table:
    assessment = estimate.assessment
    table = Table(title="Local resources", show_header=False, box=None, pad_edge=False)
    table.add_column("Resource", style="bold cyan", no_wrap=True)
    table.add_column("Value")
    table.add_row(
        "Available VRAM",
        exact_mib(assessment.available_vram_bytes)
        if assessment.available_vram_bytes is not None
        else "unknown (no dedicated GPU memory reported)",
    )
    table.add_row(
        "Available RAM",
        exact_mib(assessment.available_ram_bytes)
        if assessment.available_ram_bytes is not None
        else "unknown",
    )
    return table


def _assessment_table(estimate: MemoryEstimate) -> Table:
    assessment = estimate.assessment
    table = Table(title="Assessment", show_header=False, box=None, pad_edge=False)
    table.add_column("Field", style="bold cyan", no_wrap=True)
    table.add_column("Value")
    table.add_row("Result", _pretty_status(assessment.status))
    table.add_row("Confidence", assessment.confidence.value)
    table.add_row("Effective device", assessment.effective_device.value)
    if assessment.ratio is not None:
        table.add_row(
            "Budget utilisation" if assessment.physical_bytes is not None else "Utilisation",
            f"{assessment.ratio * 100:.1f}%",
        )
    if assessment.reasons:
        table.add_row("Reasons", "\n".join(f"- {r}" for r in assessment.reasons))
    return table


def _components(estimate: MemoryEstimate) -> list[MemoryComponent]:
    parts = [
        estimate.weights.component,
        estimate.kv_cache.component,
        estimate.runtime_overhead.component,
        estimate.device_reserve,
    ]
    if estimate.safety_margin is not None:
        parts.append(estimate.safety_margin)
    return parts


def _pretty_status(status: CompatibilityStatus) -> str:
    styles = {
        CompatibilityStatus.COMFORTABLE: "[green]Comfortable[/green]",
        CompatibilityStatus.COMPATIBLE: "[green]Compatible[/green]",
        CompatibilityStatus.TIGHT: "[yellow]Tight fit[/yellow]",
        CompatibilityStatus.MEMORY_PRESSURE: "[yellow]Experimental RAM pressure[/yellow]",
        CompatibilityStatus.OFFLOADING_REQUIRED: "[yellow]Offloading required[/yellow]",
        CompatibilityStatus.INSUFFICIENT: "[red]Insufficient[/red]",
        CompatibilityStatus.UNKNOWN: "Unknown",
    }
    return styles[status]


def context_sweep_renderable(repo_id: str, sweep: ContextSweep) -> Group:
    """The sweep as one renderable, shared by the CLI and the TUI.

    Confidence is said once at the foot, not per row: it is the weakest component of the estimate
    and it is the same at every context, so a column of it would only repeat itself.
    """
    table = Table(title=f"Context sweep: {repo_id}", show_lines=False)
    table.add_column("Context (tokens)", justify="right")
    table.add_column("Total", justify="right")
    table.add_column("KV cache", justify="right")
    table.add_column("Verdict")
    for point in sweep.points:
        marker = " <" if point.context_length == sweep.largest_fitting else ""
        table.add_row(
            f"{point.context_length}{marker}",
            format_bytes(point.total_bytes),
            format_bytes(point.kv_cache_bytes),
            _pretty_status(point.status),
        )
    lines: list[Text] = [Text("")]
    if sweep.largest_fitting is None:
        lines.append(Text.from_markup("[red]Largest context that fits: none in this sweep.[/red]"))
    else:
        lines.append(
            Text.from_markup(
                f"[bold]Largest context that fits:[/bold] {sweep.largest_fitting} tokens"
            )
        )
    lines.extend(Text(f"  - {note}", style="dim") for note in sweep.notes)
    lines.append(
        Text(f"Confidence of the estimate: {sweep.weakest_confidence.value}", style="dim")
    )
    return Group(table, *lines)


def render_context_sweep(repo_id: str, sweep: ContextSweep, console: Console) -> None:
    console.print(context_sweep_renderable(repo_id, sweep))


__all__ = [
    "context_sweep_renderable",
    "render_context_sweep",
    "render_estimate",
]
