"""CPU speed calibration (D135): one llama-bench of the calibration model on the CPU.

With it, every CPU plan in the validated scope shows a predicted speed, also for models that
are not downloaded. It is measured once per machine and stored like any other benchmark.
Dismisses with ``True`` when the user asks to recommend again with the new calibration.
"""

from __future__ import annotations

from threading import Event
from typing import TYPE_CHECKING

from rich.markup import escape
from textual.app import ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.screen import Screen
from textual.widgets import Button, Footer, Static

from jaull.application.execution import ExecutionPlanningError
from jaull.artifacts.errors import ArtifactError
from jaull.domain.artifacts import ModelArtifact
from jaull.domain.benchmarks import BenchmarkMeasurementKind
from jaull.exceptions import JaullError
from jaull.tui import palette
from jaull.tui.widgets.action_button import ActionButton
from jaull.tui.widgets.context_bar import ContextBar

if TYPE_CHECKING:
    from jaull.advisor.service import AdvisorService
    from jaull.domain.hardware import HardwareProfile

_INTRO = (
    "Jaull predicts how fast a model writes on this CPU from one measurement of a small "
    "calibration model. It is measured once on this PC; afterwards every CPU plan shows its "
    "predicted speed, also for models that are not downloaded. Close other programs while it "
    "measures: a busy PC gives a lower figure, and every prediction would inherit it."
)


class CpuCalibrationScreen(Screen[bool]):
    BINDINGS = [("escape", "back", "Back")]

    def __init__(self, hardware: HardwareProfile | None = None) -> None:
        super().__init__()
        self._hardware = hardware
        self._artifact: ModelArtifact | None = None
        self._cancel = Event()
        self._running = False

    def compose(self) -> ComposeResult:
        yield ContextBar("Calibrate CPU speed", aside="Results")
        with VerticalScroll(id="calibration-body"):
            yield Static(_INTRO, classes="text-muted", markup=False)
            yield Static("Looking up the calibration model...", id="calibration-model",
                         markup=False)
            yield Static("", id="calibration-progress", markup=False)
            yield Static("", id="calibration-result")
        with Horizontal(id="calibration-actions"):
            yield Button("Calibrate", id="calibration-start", classes="-primary", disabled=True)
            yield ActionButton("Recommend again", id="calibration-again")
            yield ActionButton("Back", id="calibration-back")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#calibration-again", Button).display = False
        advisor = self._advisor()

        def look_up() -> None:
            try:
                artifact = advisor.cpu_speed_calibration_artifact()
            except (ArtifactError, JaullError, OSError) as exc:
                self.app.call_from_thread(self._failed, str(exc))
                return
            self.app.call_from_thread(self._found, artifact)

        self.run_worker(look_up, thread=True, exit_on_error=False, group="calibration-look-up")

    def _found(self, artifact: ModelArtifact) -> None:
        if not self.is_mounted:
            return
        self._artifact = artifact
        size = f"{artifact.size_bytes / 1e9:.1f} GB" if artifact.size_bytes else "unknown size"
        state = "already on this PC" if artifact.is_downloaded else f"downloads {size} first"
        self.query_one("#calibration-model", Static).update(
            f"Calibration model: {artifact.repo_id} {artifact.quantization} ({state}). "
            "The measurement itself takes a minute or two."
        )
        start = self.query_one("#calibration-start", Button)
        start.label = "Calibrate" if artifact.is_downloaded else "Download and calibrate"
        start.disabled = False

    def on_button_pressed(self, event: Button.Pressed) -> None:
        match event.button.id:
            case "calibration-start":
                self._start()
            case "calibration-again":
                self.dismiss(True)
            case "calibration-back":
                self.action_back()

    def action_back(self) -> None:
        self._cancel.set()
        self.dismiss(False)

    def _start(self) -> None:
        if self._artifact is None or self._running:
            return
        self._running = True
        self.query_one("#calibration-start", Button).disabled = True
        self.query_one("#calibration-result", Static).update("")
        advisor, artifact, hardware = self._advisor(), self._artifact, self._hardware

        def report(message: str) -> None:
            self.app.call_from_thread(self._progress, message)

        def measure() -> None:
            try:
                plan = advisor.cpu_speed_calibration_plan(artifact, hardware=hardware)
                prepared = advisor.prepare_execution_plan(
                    plan, hardware=hardware, on_progress=report, for_benchmark=True,
                )
                result = advisor.benchmark_plan_speed(
                    prepared.plan, allow_download=True, on_progress=report,
                    is_cancelled=self._cancel.is_set,
                )
            except (ArtifactError, ExecutionPlanningError, JaullError, OSError,
                    ValueError) as exc:
                self.app.call_from_thread(self._failed, str(exc))
                return
            observation = result.record.observation
            if not observation.success:
                self.app.call_from_thread(
                    self._failed, observation.message or "llama-bench failed.")
                return
            generation = next(
                (m.mean_tokens_per_second for m in observation.measurements
                 if m.kind is BenchmarkMeasurementKind.GENERATION), None,
            )
            self.app.call_from_thread(self._done, generation)

        self.run_worker(measure, thread=True, exit_on_error=False, group="calibration-measure")

    def _progress(self, message: str) -> None:
        if self.is_mounted:
            self.query_one("#calibration-progress", Static).update(message)

    def _done(self, generation: float | None) -> None:
        if not self.is_mounted:
            return
        self._running = False
        speed = f" (the calibration model writes {generation:.1f} tok/s)" if generation else ""
        self.query_one("#calibration-progress", Static).update("")
        self.query_one("#calibration-result", Static).update(
            f"[{palette.OK}]This PC is calibrated{speed}.[/] Recommend again to see the "
            "predicted speed of the CPU plans."
        )
        self.query_one("#calibration-start", Button).display = False
        again = self.query_one("#calibration-again", Button)
        again.display = True
        again.focus()

    def _failed(self, message: str) -> None:
        if not self.is_mounted:
            return
        self._running = False
        self.query_one("#calibration-progress", Static).update("")
        self.query_one("#calibration-result", Static).update(
            f"[{palette.WARN}]Calibration failed:[/] {escape(message)}")
        self.query_one("#calibration-start", Button).disabled = self._artifact is None

    def _advisor(self) -> AdvisorService:
        from jaull.tui.app import JaullApp

        assert isinstance(self.app, JaullApp)
        return self.app.advisor
