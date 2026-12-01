"""``jaull benchmark``: the TUI's speed measurement of one downloaded model, for the desktop."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from jaull.cli.benchmark import run_benchmark_speed
from jaull.domain.benchmarks import (
    BenchmarkFailureReason,
    BenchmarkMeasurement,
    BenchmarkMeasurementKind,
    BenchmarkObservation,
)
from jaull.domain.hardware import ComputeBackend

PLAN = SimpleNamespace(
    runtime=SimpleNamespace(flags=[SimpleNamespace(name="--n-gpu-layers", value="29"),
                                   SimpleNamespace(name="--device", value="CUDA0")]),
    backend_selection=SimpleNamespace(selected_backend=ComputeBackend.CUDA),
)


def _observation(success: bool = True) -> BenchmarkObservation:
    if not success:
        return BenchmarkObservation(success=False, repetitions=5, duration_seconds=1.0,
                                    failure_reason=BenchmarkFailureReason.NON_ZERO_EXIT,
                                    message="llama-bench ran out of memory")
    return BenchmarkObservation(
        success=True, repetitions=5, duration_seconds=22.0,
        measurements=[
            BenchmarkMeasurement(kind=BenchmarkMeasurementKind.PREFILL, tokens=512,
                                 mean_tokens_per_second=1563.0, stddev_tokens_per_second=6.0,
                                 source_label="pp512"),
            BenchmarkMeasurement(kind=BenchmarkMeasurementKind.GENERATION, tokens=128,
                                 mean_tokens_per_second=59.2, stddev_tokens_per_second=0.1,
                                 source_label="tg128"),
        ],
    )


class _Advisor:
    def __init__(self, *, downloaded: bool = True, success: bool = True) -> None:
        self.downloaded = downloaded
        self.success = success
        self.allow_download = False
        self.benchmarked: list[Any] = []

    def resolve_artifact(self, repo_id: str, **kwargs: Any) -> Any:
        return SimpleNamespace(is_downloaded=self.downloaded, quantization=kwargs["quantization"])

    def prepare_execution_plan(self, plan: Any, **kwargs: Any) -> Any:
        assert kwargs["for_benchmark"] is True
        kwargs["on_progress"]("Checking runtime readiness")
        return SimpleNamespace(plan=PLAN)

    def benchmark_plan_speed(self, plan: Any, **kwargs: Any) -> Any:
        assert kwargs["allow_download"] is self.allow_download  # only when asked
        self.benchmarked.append(plan)
        record = SimpleNamespace(identity=SimpleNamespace(benchmark_id="bench-1"),
                                 observation=_observation(self.success))
        return SimpleNamespace(record=record, persisted_path=Path("/data/benchmarks/bench-1.json"))


def _lines(capsys: pytest.CaptureFixture[str]) -> list[dict[str, Any]]:
    return [json.loads(line) for line in capsys.readouterr().out.splitlines()]


def _run(advisor: _Advisor) -> int:
    return run_benchmark_speed(
        "a/b-GGUF", quantization="Q4_K_M", advisor=advisor,  # type: ignore[arg-type]
        as_json=True, plan_builder=lambda *_: "plan",  # type: ignore[arg-type,return-value]
    )


def test_benchmark_json_streams_progress_then_both_speeds(
    capsys: pytest.CaptureFixture[str],
) -> None:
    advisor = _Advisor()
    assert _run(advisor) == 0

    lines = _lines(capsys)
    assert [line["event"] for line in lines[:-1]] == ["progress"] * (len(lines) - 1)
    result = lines[-1]
    assert result["event"] == "result" and result["benchmark_id"] == "bench-1"
    speeds = (result["prompt_tokens_per_second"], result["generation_tokens_per_second"])
    assert speeds == (1563.0, 59.2)
    sizes = (result["prompt_tokens"], result["generation_tokens"], result["repetitions"])
    assert sizes == (512, 128, 5)
    assert (result["backend"], result["device"], result["n_gpu_layers"]) == ("cuda", "CUDA0", "29")
    assert advisor.benchmarked == [PLAN]


def test_benchmark_never_downloads_a_model_that_is_not_on_disk(
    capsys: pytest.CaptureFixture[str],
) -> None:
    advisor = _Advisor(downloaded=False)
    assert _run(advisor) == 4
    last = _lines(capsys)[-1]
    assert last["event"] == "error" and "not downloaded" in last["message"]
    assert advisor.benchmarked == []


def test_a_failed_llama_bench_is_an_error_with_its_message(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _run(_Advisor(success=False)) == 7
    last = _lines(capsys)[-1]
    assert (last["event"], last["message"]) == ("error", "llama-bench ran out of memory")



def _record(repo: str, quant: str, *, day: int, success: bool = True) -> Any:
    from datetime import UTC, datetime

    return SimpleNamespace(
        identity=SimpleNamespace(benchmark_id=f"bench-{repo}-{day}",
                                 created_at=datetime(2026, 12, day, tzinfo=UTC)),
        artifact=SimpleNamespace(repo_id=repo, quantization=quant),
        observation=_observation(success),
        requested_backend=ComputeBackend.CUDA, requested_device="CUDA0",
        gpu_layers=SimpleNamespace(label="all"),
    )


class _Store:
    def __init__(self, records: list[Any]) -> None:
        self.records = {record.identity.benchmark_id: record for record in records}

    def list_benchmark_ids(self) -> list[str]:
        return list(self.records)

    def load_benchmark_record(self, benchmark_id: str) -> Any:
        return self.records[benchmark_id]


def test_history_lists_this_models_stored_speeds_newest_first(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from jaull.cli.benchmark import run_benchmark_history

    store = _Store([
        _record("a/b-GGUF", "Q4_K_M", day=1),
        _record("a/b-GGUF", "Q4_K_M", day=3),
        _record("a/b-GGUF", "Q8_0", day=2),  # another file
        _record("other/b-GGUF", "Q4_K_M", day=4),  # another repository
        _record("a/b-GGUF", "Q4_K_M", day=5, success=False),  # failures are not speeds
    ])
    assert run_benchmark_history("a/b-GGUF", quantization="q4_k_m", advisor=store,  # type: ignore[arg-type]
                                 as_json=True) == 0

    history = _lines(capsys)[0]
    assert history["event"] == "history"
    assert [run["created_at"][:10] for run in history["runs"]] == ["2026-12-03", "2026-12-01"]
    assert history["runs"][0]["generation_tokens_per_second"] == 59.2
    assert history["runs"][0]["gpu_layers"] == "all"


def test_download_lets_a_model_that_is_not_on_disk_be_measured(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The desktop app asks first, then passes --download.
    advisor = _Advisor(downloaded=False)
    advisor.allow_download = True
    code = run_benchmark_speed(
        "a/b-GGUF", quantization="Q4_K_M", advisor=advisor,  # type: ignore[arg-type]
        as_json=True, plan_builder=lambda *_: "plan",  # type: ignore[arg-type,return-value]
        allow_download=True,
    )
    assert code == 0 and _lines(capsys)[-1]["event"] == "result"
