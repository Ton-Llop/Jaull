"""The JSON the desktop app reads (desktop/src/*.rs), field by field.

The app is a separate program: renaming or dropping one of these keys in the engine would break
the window without any other test noticing. Each list mirrors what one Rust module reads; when
a key changes on purpose, change the app with it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from jaull.application.recommendation.service import recommend
from jaull.cli.recommend import run_recommend
from jaull.cli.scan import run_scan
from jaull.cli.serve import ServeOptions, run_serve_limit, run_serve_start, run_serve_status
from jaull.cli.storage import run_storage_list
from jaull.domain.artifact_profile import ArtifactFormat, ArtifactProfile
from jaull.domain.estimation import HardwareFitMode, HardwareFitResult, HardwareMemoryTopology
from jaull.domain.requirements import RecommendationPriority
from jaull.reporting.estimation import _hardware_fit_to_dict
from jaull.reporting.recommendation import _artifact_to_dict, report_to_dict
from jaull.workflow.state import RecommendationWorkflowState
from tests._workflow_fixtures import GIB, hardware
from tests.test_cli_recommend_json import ANSWERS
from tests.test_cli_recommend_json import _Advisor as RecommendAdvisor
from tests.test_cli_scan_json import _Advisor as ScanAdvisor
from tests.test_cli_serve import FakeAdvisor
from tests.test_cli_storage import _Advisor as StorageAdvisor
from tests.test_recommendation_engine_v2 import _evaluated_gguf, _requirements


def _missing(payload: Any, paths: list[str]) -> list[str]:
    """The dotted paths absent from payload; ``[]`` means "the first item of the list"."""
    missing = []
    for path in paths:
        node = payload
        for part in path.split("."):
            if part.endswith("[]"):
                node = node.get(part[:-2]) if isinstance(node, dict) else None
                node = node[0] if isinstance(node, list) and node else None
            elif isinstance(node, dict) and part in node:
                node = node[part]
            else:
                missing.append(path)
                break
    return missing


def _json_lines(capsys: pytest.CaptureFixture[str]) -> list[dict[str, Any]]:
    return [json.loads(line) for line in capsys.readouterr().out.splitlines()]


# hardware.rs
def test_scan_has_what_the_hardware_page_reads(capsys: pytest.CaptureFixture[str]) -> None:
    run_scan(ScanAdvisor(), as_json=True)  # type: ignore[arg-type]
    hw = json.loads(capsys.readouterr().out)["hardware"]
    assert _missing(hw, [
        "os", "os_version", "cpu.model", "cpu.physical_cores", "cpu.logical_cores",
        "memory.total_bytes", "memory.available_bytes", "gpus", "accelerators", "storage",
        "warnings",
    ]) == []


# search.rs: the progress lines and the recommendation cards.
def test_recommend_progress_has_what_the_checklist_reads(
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_recommend(ANSWERS, advisor=RecommendAdvisor(), as_json=True)  # type: ignore[arg-type]
    progress, result = _json_lines(capsys)
    assert _missing(progress, [
        "event", "label", "steps[].label", "steps[].detail", "steps[].status",
    ]) == []
    assert _missing(result, ["event", "report.recommendations", "report.no_results_reason"]) == []


def test_a_recommendation_has_what_a_results_card_reads() -> None:
    req = _requirements(RecommendationPriority.BALANCED)
    recs = recommend([_evaluated_gguf("org/Coder-7B-GGUF", total_bytes=4 * GIB)], req,
                     hardware=hardware())
    report = report_to_dict(RecommendationWorkflowState(
        hardware=hardware(), requirements=req, recommendations=recs,
    ))
    card = report["recommendations"][0]
    assert _missing(card, [
        "repo_id", "rank", "compatibility", "confidence", "reasons", "warnings", "artifact",
        "runtime_assessment", "memory.memory.total_bytes",
        "memory.inference_configuration.context_length", "memory.hardware_fit",
        "predicted_speed", "cpu_speed_scope",
    ]) == []
    # This fixture has no chosen plan, so its artifact and hardware fit are empty; the writers
    # of both are checked directly.
    artifact = _artifact_to_dict(ArtifactProfile(format=ArtifactFormat.GGUF, quantization="Q4_K_M"))
    assert _missing(artifact, ["format", "quantization"]) == []
    fit = _hardware_fit_to_dict(HardwareFitResult(
        mode=HardwareFitMode.GPU_OFFLOAD, memory_topology=HardwareMemoryTopology.DISCRETE_MEMORY,
        weights_bytes=4 * GIB, kv_cache_bytes=GIB, overhead_bytes=0,
        available_vram_bytes=6 * GIB, gpu_required_bytes=5 * GIB, reason="test",
    ))
    assert _missing(fit, [
        "mode", "memory_topology", "gpu_transformer_blocks", "total_transformer_blocks",
        "gpu_physical_bytes", "gpu_required_bytes", "ram_physical_bytes", "ram_required_bytes",
        "available_vram_bytes", "available_ram_bytes",
    ]) == []


# server.rs
def test_serve_start_has_what_the_chat_page_reads(capsys: pytest.CaptureFixture[str]) -> None:
    run_serve_start("a/b", ServeOptions(quantization=None, json=True), FakeAdvisor())  # type: ignore[arg-type]
    started = _json_lines(capsys)[-1]
    assert started["event"] == "started"
    assert _missing(started, [
        "pid", "alias", "url", "lan_url", "api_key_path", "opencode_config_path", "web_ui",
        "tls_cert", "firewall_rule",
        "users", "context_per_user", "total_context", "opencode_command", "wsl_command",
    ]) == []


def test_serve_errors_say_what_the_app_offers_to_install(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from jaull.application.execution import RuntimeMissingError

    class NoRuntime(FakeAdvisor):
        def plan_server(self, **kwargs: Any) -> Any:
            raise RuntimeMissingError("llama-server was not found.", backend="vulkan")

    run_serve_start("a/b", ServeOptions(quantization=None, json=True), NoRuntime())  # type: ignore[arg-type]
    assert _missing(_json_lines(capsys)[-1], ["message", "reason", "backend"]) == []


def test_serve_status_and_limit_have_what_the_window_reads(
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_serve_status(FakeAdvisor(), as_json=True)  # type: ignore[arg-type]
    status = json.loads(capsys.readouterr().out)
    assert _missing(status, [
        "running", "healthy", "pid", "alias", "url", "api_key_path", "tls_cert",
        "context_per_user",
    ]) == []
    run_serve_limit("a/b", quantization=None, users=2, advisor=FakeAdvisor(), as_json=True)  # type: ignore[arg-type]
    limit = json.loads(capsys.readouterr().out)
    assert _missing(limit, ["users", "largest_per_user", "native"]) == []


# storage.rs
def test_storage_list_has_what_the_file_lists_read(capsys: pytest.CaptureFixture[str]) -> None:
    run_storage_list(StorageAdvisor(), as_json=True)  # type: ignore[arg-type]
    assert _missing(json.loads(capsys.readouterr().out), [
        "models[].repo_id", "models[].filename", "models[].quantization", "models[].size_bytes",
        "models[].verified", "models[].measured", "evaluation_logs.size_bytes",
        "evaluation_logs.folders",
    ]) == []


# speed.rs
def test_benchmark_has_what_the_speed_section_reads(capsys: pytest.CaptureFixture[str]) -> None:
    from jaull.cli.benchmark import run_benchmark_speed
    from tests.test_cli_benchmark import _Advisor as BenchmarkAdvisor

    run_benchmark_speed(  # type: ignore[arg-type]
        "a/b-GGUF", quantization="Q4_K_M", advisor=BenchmarkAdvisor(), as_json=True,
        plan_builder=lambda *_: "plan",  # type: ignore[arg-type,return-value]
    )
    lines = _json_lines(capsys)
    assert _missing(lines[0], ["event", "message"]) == []
    assert _missing(lines[-1], [
        "event", "benchmark_id", "backend", "n_gpu_layers", "repetitions",
        "prompt_tokens_per_second", "prompt_stddev", "generation_tokens_per_second",
        "generation_stddev",
    ]) == []


def test_calibration_has_what_the_results_banner_reads(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from jaull.cli.benchmark import run_cpu_speed_calibration
    from tests.test_cpu_speed_calibration import _Advisor as CalibrationAdvisor

    run_cpu_speed_calibration(  # type: ignore[arg-type]
        advisor=CalibrationAdvisor(), as_json=True, status_only=True,
    )
    assert _missing(_json_lines(capsys)[-1], [
        "event", "calibrated", "size_bytes", "downloaded",
    ]) == []


# monitor.rs
def test_serve_monitor_has_what_the_monitor_page_reads(capsys: pytest.CaptureFixture[str]) -> None:
    from types import SimpleNamespace

    from jaull.cli.serve import run_serve_monitor
    from jaull.execution.server_monitor import ServerSnapshot, SlotUsage

    reading = ServerSnapshot(
        at=0.0, requests_processing=0, requests_deferred=0, prompt_tokens_total=0.0,
        prompt_seconds_total=0.0, predicted_tokens_total=0.0, predicted_seconds_total=0.0,
        slots=(SlotUsage(id=0, n_ctx=8192, used_tokens=56, busy=False),),
        process_ram_bytes=1, ram_available_bytes=1, ram_total_bytes=2,
    )

    class Monitored(FakeAdvisor):
        def server_monitor(self) -> Any:
            return SimpleNamespace(read=lambda: reading)

    run_serve_monitor(Monitored(), count=1, sleep=lambda _: None)  # type: ignore[arg-type]
    header, snapshot = _json_lines(capsys)
    assert _missing(header, [
        "event", "alias", "url", "started_at", "total_context", "users", "context_per_user",
        "up_seconds",
    ]) == []
    assert _missing(snapshot, [
        "event", "answering", "waiting", "generation_tokens_per_second",
        "prompt_tokens_per_second", "asleep", "slots[].id", "slots[].n_ctx",
        "slots[].used_tokens", "slots[].busy", "note", "process_ram_bytes",
        "process_vram_bytes", "process_gpu_shared_bytes", "gpu_memory_source",
        "ram_available_bytes", "ram_total_bytes", "ram_low",
    ]) == []


# speed.rs (stored_run): the app reads saved speeds straight from the benchmark files.
def test_a_saved_benchmark_file_has_what_the_speed_history_reads(tmp_path: Path) -> None:
    from jaull.benchmarks.storage import BenchmarkStore
    from tests._case_fixtures import benchmark_record

    path = BenchmarkStore(tmp_path).save(benchmark_record())
    envelope = json.loads(path.read_text(encoding="utf-8"))
    assert _missing(envelope, [
        "benchmark.identity.created_at", "benchmark.artifact.repo_id",
        "benchmark.artifact.quantization", "benchmark.requested_backend",
        "benchmark.gpu_layers.full_offload", "benchmark.gpu_layers.count",
        "benchmark.observation.success", "benchmark.observation.methodology",
        "benchmark.observation.measurements[].kind",
        "benchmark.observation.measurements[].mean_tokens_per_second",
    ]) == []

