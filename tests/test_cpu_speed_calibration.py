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
    def __init__(self, *, calibrated: bool = False, run_follows_protocol: bool = True) -> None:
        self.calibrated = calibrated
        self.run_follows_protocol = run_follows_protocol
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

    def is_cpu_speed_calibration(self, record: Any, hardware: Any = None) -> bool:
        return self.run_follows_protocol

    def benchmark_plan_speed(self, plan: Any, **kwargs: Any) -> Any:
        record = SimpleNamespace(identity=SimpleNamespace(benchmark_id="bench-1"),
                                 observation=_observation())
        return SimpleNamespace(record=record, persisted_path=Path("bench-1.json"))


def _lines(capsys: pytest.CaptureFixture[str]) -> list[dict[str, Any]]:
    return [json.loads(line) for line in capsys.readouterr().out.splitlines()]


@pytest.mark.parametrize("calibrated_before", [False, True])
def test_a_new_run_the_predictor_rejects_is_one_error_and_no_result(
    capsys: pytest.CaptureFixture[str], calibrated_before: bool,
) -> None:
    """Codex's review: an older valid calibration hid a wrong new one, and both events came out."""
    advisor = _Advisor(calibrated=calibrated_before, run_follows_protocol=False)
    assert run_cpu_speed_calibration(advisor=advisor, as_json=True) == 8  # type: ignore[arg-type]
    events = [line["event"] for line in _lines(capsys)]
    assert "result" not in events and events[-1] == "error"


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


def _dense_cpu_recommendation(rec: Any, plan: Any, *, experts: bool = False) -> Any:
    from jaull.domain.model import ModelConfig
    from jaull.domain.recommendation import PlanAssessment

    analysis = rec.evaluated.analysis.model_copy(update={
        "config": ModelConfig(raw_flags={"num_experts": 8} if experts else {}),
    })
    return rec.model_copy(update={
        "plan": plan, "plan_assessment": PlanAssessment(plan_id=plan.plan_id),
        "evaluated": rec.evaluated.model_copy(update={"analysis": analysis}),
    })


def test_only_a_plan_that_would_be_predicted_awaits_the_calibration() -> None:
    from jaull.reporting.recommendation import _awaits_cpu_calibration
    from tests.test_execution_plans import _gguf_recommendation
    from tests.test_results_speed import _case

    plan, _ = _case()
    assert plan.backend_selection is not None
    plan = plan.model_copy(update={
        "backend_selection": plan.backend_selection.model_copy(
            update={"selected_backend": ComputeBackend.CPU}),
        "artifact": plan.artifact.model_copy(
            update={"size_bytes": 2_000_000_000, "quantization": "Q4_K_M"}),
    })
    rec = _gguf_recommendation()
    assert _awaits_cpu_calibration(_dense_cpu_recommendation(rec, plan))
    # A mixture of experts never gets a prediction, so calibrating would change nothing.
    assert not _awaits_cpu_calibration(_dense_cpu_recommendation(rec, plan, experts=True))


def test_a_calibration_run_off_the_protocol_is_not_used() -> None:
    """Codex's review: one thread instead of all cores would bias every prediction."""
    from jaull.recommendation.local_evidence import cpu_calibration
    from tests.test_cpu_speed_prediction import _calibration, _cpu_plan

    plan, record = _cpu_plan(), _calibration()
    assert plan.hardware is not None
    assert cpu_calibration(plan.hardware, [record]) is not None
    protocol = record.observation.protocol
    assert protocol is not None
    one_thread = record.model_copy(update={"observation": record.observation.model_copy(
        update={"protocol": protocol.model_copy(update={"n_threads": 1})})})
    assert cpu_calibration(plan.hardware, [one_thread]) is None
    no_protocol = record.model_copy(update={"observation": record.observation.model_copy(
        update={"protocol": None})})
    assert cpu_calibration(plan.hardware, [no_protocol]) is None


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
    rec = _dense_cpu_recommendation(_gguf_recommendation(), plan)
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


def test_pressing_calibrate_starts_the_measurement_and_shows_a_failure() -> None:
    """Found on the laptop: the screen's own `_running` was Textual's, so the button did nothing."""
    import asyncio

    from textual.widgets import Button, Static

    from jaull.tui.app import JaullApp
    from jaull.tui.screens.cpu_calibration import CpuCalibrationScreen
    from tests.test_tui_evidence import _FakeStoreAdvisor

    calls: list[str] = []

    class Advisor(_FakeStoreAdvisor):
        services = None

        def cpu_speed_calibration_artifact(self) -> ModelArtifact:
            return _artifact()

        def cpu_speed_calibration_plan(self, artifact: Any, hardware: Any = None) -> str:
            calls.append("plan")
            return "plan"

        def prepare_execution_plan(self, plan: Any, **kwargs: Any) -> Any:
            calls.append("prepare")
            raise OSError("no space left on device")

    async def scenario() -> None:
        app = JaullApp(advisor=Advisor())  # type: ignore[arg-type]
        async with app.run_test(size=(120, 40)) as pilot:
            screen = CpuCalibrationScreen()
            await app.push_screen(screen)
            start = screen.query_one("#calibration-start", Button)
            async with asyncio.timeout(10):
                while start.disabled:
                    await pilot.pause(0.01)
            await pilot.click("#calibration-start")
            result = screen.query_one("#calibration-result", Static)
            async with asyncio.timeout(10):
                while "failed" not in str(result.content):
                    await pilot.pause(0.01)
            assert calls == ["plan", "prepare"]
            assert "no space left on device" in str(result.content)
            assert not start.disabled

    asyncio.run(scenario())


def test_leaving_while_measuring_stops_the_work_before_the_screen_closes() -> None:
    import asyncio
    import threading

    from textual.widgets import Button

    from jaull.tui.app import JaullApp
    from jaull.tui.screens.cpu_calibration import CpuCalibrationScreen
    from tests.test_tui_evidence import _FakeStoreAdvisor

    downloading, benchmarked = threading.Event(), []

    class Advisor(_FakeStoreAdvisor):
        services = None

        def cpu_speed_calibration_artifact(self) -> ModelArtifact:
            return _artifact()

        def cpu_speed_calibration_plan(self, artifact: Any, hardware: Any = None) -> str:
            return "plan"

        def prepare_execution_plan(self, plan: Any, **kwargs: Any) -> Any:
            downloading.set()
            while True:  # a download reporting its progress until it is told to stop
                kwargs["on_progress"]("Downloading artifact 40 %")
                threading.Event().wait(0.01)

        def benchmark_plan_speed(self, plan: Any, **kwargs: Any) -> Any:
            benchmarked.append(plan)

    async def scenario() -> None:
        app = JaullApp(advisor=Advisor())  # type: ignore[arg-type]
        async with app.run_test(size=(120, 40)) as pilot:
            screen = CpuCalibrationScreen()
            await app.push_screen(screen)
            start = screen.query_one("#calibration-start", Button)
            async with asyncio.timeout(10):
                while start.disabled:
                    await pilot.pause(0.01)
            await pilot.click("#calibration-start")
            async with asyncio.timeout(10):
                while not downloading.is_set():
                    await pilot.pause(0.01)
            back = screen.query_one("#calibration-back", Button)
            assert str(back.label) == "Cancel"
            screen.action_back()
            assert app.screen is screen  # still there until the work has stopped
            async with asyncio.timeout(10):
                while app.screen is screen:
                    await pilot.pause(0.01)
            assert benchmarked == []

    asyncio.run(scenario())


@pytest.mark.parametrize("size,noted", [(500_000_000, True), (2_000_000_000, False)])
def test_results_say_why_cpu_plans_outside_the_scope_show_no_speed(size, noted) -> None:
    import asyncio

    from jaull.tui.app import JaullApp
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
        "artifact": plan.artifact.model_copy(update={"size_bytes": size, "quantization": "Q4_K_M"}),
    })
    rec = _dense_cpu_recommendation(_gguf_recommendation(), plan)
    state = RecommendationWorkflowState(requirements=_requirements(), recommendations=[rec])

    class Advisor(_FakeStoreAdvisor):
        services = None

        def cpu_speed_calibrated(self, hardware: Any = None) -> bool:
            return True

    async def scenario() -> None:
        app = JaullApp(advisor=Advisor())  # type: ignore[arg-type]
        async with app.run_test(size=(120, 40)) as pilot:
            screen = RecommendationResultsScreen(state)
            await app.push_screen(screen)
            await pilot.pause()
            assert bool(screen.query("#res-speed-scope-note")) is noted

    asyncio.run(scenario())
