from __future__ import annotations

from typer.testing import CliRunner

from jaull.cli import app as cli_module
from jaull.cli.estimate import assumed_hardware
from jaull.domain.hardware import (
    AcceleratorType,
    MemoryInfo,
    available_accelerator_memory_bytes,
)
from tests.test_memory_estimator import GIB, _hardware


def test_assumed_vram_replaces_the_detected_gpus() -> None:
    detected = _hardware(ram=16 * GIB, vram=6 * GIB)
    assumed = assumed_hardware(detected, vram_gib=23.0596, ram_gib=None)
    assert available_accelerator_memory_bytes(assumed) == int(23.0596 * GIB)
    assert assumed.gpus == []
    assert [a.type for a in assumed.accelerators] == [AcceleratorType.DEDICATED]
    assert assumed.memory == detected.memory
    assert any("--vram-gib" in warning for warning in assumed.warnings)


def test_assumed_ram_keeps_the_total_at_least_as_large() -> None:
    detected = _hardware(ram=16 * GIB, vram=None).model_copy(update={
        "memory": MemoryInfo(total_bytes=16 * GIB, available_bytes=9 * GIB),
    })
    assumed = assumed_hardware(detected, vram_gib=None, ram_gib=28)
    assert assumed.memory == MemoryInfo(total_bytes=28 * GIB, available_bytes=28 * GIB)
    assert assumed.accelerators == detected.accelerators
    assert any("--ram-gib" in warning for warning in assumed.warnings)


def test_without_assumptions_the_detected_machine_is_used() -> None:
    detected = _hardware(ram=16 * GIB, vram=6 * GIB)
    assert assumed_hardware(detected, vram_gib=None, ram_gib=None) is detected


def test_the_cli_passes_the_assumed_vram_and_ram(monkeypatch) -> None:
    captured = []
    monkeypatch.setattr(cli_module, "run_estimate",
                        lambda reference, options: captured.append(options) or 0)
    result = CliRunner().invoke(cli_module.app, [
        "estimate", "user/model", "--vram-gib", "23.06", "--ram-gib", "28",
    ])
    assert result.exit_code == 0, result.output
    assert (captured[0].vram_gib, captured[0].ram_gib) == (23.06, 28)


def test_the_report_says_the_hardware_was_assumed() -> None:
    from jaull.cli.estimate import EstimateOptions, _assumed_notes

    notes = _assumed_notes(EstimateOptions(vram_gib=23.06, ram_gib=28))
    assert notes == ["VRAM assumed with --vram-gib 23.06, not detected.",
                     "Available RAM assumed with --ram-gib 28, not detected."]
    assert _assumed_notes(EstimateOptions()) == []


def test_the_brief_report_shows_exact_mib() -> None:
    from rich.console import Console

    from jaull.presentation.estimation_report import render_estimate_brief
    from tests.test_cpu_headroom_policy import _estimate, _laptop

    console = Console(record=True, width=200)
    render_estimate_brief(_estimate(_laptop()), console)
    text = console.export_text()
    assert "Physical" in text and "Total" in text and "Result:" in text
    assert " MiB" in text and "GiB  " not in text
