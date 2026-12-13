"""D135's calibration run: the calibration model on the CPU, for the CLI, TUI and desktop."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from jaull.advisor.service import AdvisorService
from jaull.cli.benchmark import run_cpu_speed_calibration
from jaull.domain.artifacts import ModelArtifact
from jaull.domain.hardware import ComputeBackend
from jaull.recommendation import policies
from tests._workflow_fixtures import hardware
from tests.test_cli_benchmark import PLAN, _observation


def _artifact() -> ModelArtifact:
    return ModelArtifact(
        repo_id=policies.CPU_SPEED_CALIBRATION_REPO, revision="main",
        filename="SmolLM2-1.7B-Instruct-Q8_0.gguf", format="gguf", quantization="Q8_0",
        size_bytes=1_820_414_944,
    )


def test_the_calibration_plan_runs_on_the_cpu_even_with_a_gpu() -> None:
    plan = AdvisorService.default().cpu_speed_calibration_plan(
        _artifact(), hardware=hardware(vram_gib=8),
    )
    flags = {flag.name: flag.value for flag in plan.runtime.flags}
    assert plan.backend_selection is not None
    assert plan.backend_selection.selected_backend is ComputeBackend.CPU
    assert flags["--n-gpu-layers"] == "0"
    assert plan.artifact.repo_id == policies.CPU_SPEED_CALIBRATION_REPO


class _Advisor:
    def __init__(self, *, calibrated: bool = False) -> None:
        self.calibrated = calibrated
        self.resolved: list[tuple[str, str | None]] = []
        self.plans: list[Any] = []

    def cpu_speed_calibrated(self) -> bool:
        return self.calibrated

    def cpu_speed_calibration_artifact(self) -> Any:
        return SimpleNamespace(repo_id=policies.CPU_SPEED_CALIBRATION_REPO, quantization="Q8_0",
                               size_bytes=1_820_414_944, is_downloaded=False)

    def resolve_artifact(self, repo_id: str, **kwargs: Any) -> Any:
        self.resolved.append((repo_id, kwargs["quantization"]))
        return SimpleNamespace(is_downloaded=True, quantization=kwargs["quantization"])

    def cpu_speed_calibration_plan(self, artifact: Any) -> str:
        return "calibration plan"

    def prepare_execution_plan(self, plan: Any, **kwargs: Any) -> Any:
        self.plans.append(plan)
        return SimpleNamespace(plan=PLAN)

    def benchmark_plan_speed(self, plan: Any, **kwargs: Any) -> Any:
        record = SimpleNamespace(identity=SimpleNamespace(benchmark_id="bench-1"),
                                 observation=_observation())
        return SimpleNamespace(record=record, persisted_path=Path("bench-1.json"))


def _lines(capsys: pytest.CaptureFixture[str]) -> list[dict[str, Any]]:
    return [json.loads(line) for line in capsys.readouterr().out.splitlines()]


def test_calibrating_measures_the_calibration_model_with_the_cpu_plan(
    capsys: pytest.CaptureFixture[str],
) -> None:
    advisor = _Advisor()
    assert run_cpu_speed_calibration(advisor=advisor, as_json=True) == 0  # type: ignore[arg-type]
    assert advisor.resolved == [(policies.CPU_SPEED_CALIBRATION_REPO, "Q8_0")]
    assert advisor.plans == ["calibration plan"]
    assert _lines(capsys)[-1]["event"] == "result"


def test_the_status_says_whether_this_pc_is_calibrated_and_what_it_downloads(
    capsys: pytest.CaptureFixture[str],
) -> None:
    advisor = _Advisor()
    assert run_cpu_speed_calibration(  # type: ignore[arg-type]
        advisor=advisor, as_json=True, status_only=True,
    ) == 0
    status = _lines(capsys)[-1]
    assert status["event"] == "calibration" and status["calibrated"] is False
    assert (status["size_bytes"], status["downloaded"]) == (1_820_414_944, False)
    assert advisor.plans == []


@pytest.mark.parametrize("calibrated", [False, True])
def test_results_offer_the_calibration_only_for_uncalibrated_cpu_plans(calibrated) -> None:
    import asyncio

    from textual.widgets import Button

    from jaull.tui.app import JaullApp
    from jaull.tui.screens.cpu_calibration import CpuCalibrationScreen
    from jaull.tui.screens.recommendation_results import RecommendationResultsScreen
    from jaull.workflow.state import RecommendationWorkflowState
    from tests.test_execution_plans import _gguf_recommendation
    from tests.test_recommendation_engine_v2 import _requirements
    from tests.test_results_speed import _case
    from tests.test_tui_evidence import _FakeStoreAdvisor

    plan, _ = _case()
    assert plan.backend_selection is not None
    plan = plan.model_copy(update={
        "backend_selection": plan.backend_selection.model_copy(
            update={"selected_backend": ComputeBackend.CPU}),
        "artifact": plan.artifact.model_copy(
            update={"size_bytes": 2_000_000_000, "quantization": "Q4_K_M"}),
    })
    rec = _gguf_recommendation().model_copy(update={"plan": plan})
    state = RecommendationWorkflowState(requirements=_requirements(), recommendations=[rec])

    class Advisor(_FakeStoreAdvisor):
        services = None

        def cpu_speed_calibrated(self, hardware: Any = None) -> bool:
            return calibrated

        def cpu_speed_calibration_artifact(self) -> ModelArtifact:
            return _artifact()

    async def scenario() -> None:
        app = JaullApp(advisor=Advisor())  # type: ignore[arg-type]
        async with app.run_test(size=(120, 40)) as pilot:
            screen = RecommendationResultsScreen(state)
            await app.push_screen(screen)
            await pilot.pause()
            offered = bool(screen.query("#res-calibrate"))
            assert offered is not calibrated
            assert bool(screen.query("#res-calibration-hint")) is not calibrated
            if calibrated:
                return
            screen.query_one("#res-calibrate", Button).press()
            await pilot.pause()
            assert isinstance(app.screen, CpuCalibrationScreen)
            start = app.screen.query_one("#calibration-start", Button)
            async with asyncio.timeout(10):
                while start.disabled:
                    await pilot.pause(0.01)
            assert str(start.label) == "Download and calibrate"

    asyncio.run(scenario())
