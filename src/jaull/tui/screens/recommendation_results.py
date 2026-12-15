from __future__ import annotations

import logging
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING

from textual import events, on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.screen import ModalScreen, Screen
from textual.widget import Widget
from textual.widgets import Button, DataTable, Footer, Input, Static, TabbedContent, TabPane

from jaull.advisor.quality import quality_evaluation_block_reason
from jaull.domain.benchmarks import BenchmarkMeasurementKind
from jaull.domain.estimation import CompatibilityStatus
from jaull.domain.execution_plans import ExecutionPlan, ModelIdentity, model_identity_key
from jaull.evaluation.benchmark_comparison import (
    BenchmarkComparison,
    BenchmarkPlanMetricComparison,
    BenchmarkPlanSummary,
)
from jaull.exceptions import (
    EstimationError,
    HuggingFaceUnavailableError,
    QuantizationNotFoundError,
)
from jaull.presentation.plan_labels import (
    format_gib,
    is_gguf_plan,
    model_display_name,
    plan_backend,
    plan_summary_line,
)
from jaull.presentation.speed import SpeedReadout, speed_readout
from jaull.recommendation.explanations import aggressive_quantization_warning
from jaull.recommendation.models import ModelRecommendation
from jaull.recommendation.tier import TIER_HEADINGS, RecommendationTier
from jaull.reporting.recommendation_labels import (
    confidence_rows,
    memory_confidence_rows,
    score_rows,
)
from jaull.reporting.writer import (
    default_report_name,
    default_reports_dir,
    write_recommendation_report,
)
from jaull.tui.evidence import EvidenceIndex, PlanEvidence, state_class
from jaull.tui.screens.execution_paths import ExecutionPathsScreen
from jaull.tui.screens.quality_evaluation import QualityEvaluationScreen
from jaull.tui.widgets.action_button import ActionButton
from jaull.tui.widgets.bars import ratio_bar
from jaull.tui.widgets.cli_equivalent import CliEquivalent
from jaull.tui.widgets.context_sweep_view import ContextSweepView
from jaull.tui.widgets.memory_usage_bar import MemoryUsageBar
from jaull.tui.widgets.metric_list import MetricRow
from jaull.tui.widgets.selection_workspace import SelectionWorkspace
from jaull.tui.widgets.summary_card import SummaryCard
from jaull.tui.widgets.technical_details import TechnicalDetails
from jaull.tui.widgets.warnings_panel import WarningsPanel
from jaull.tui.widgets.workflow_header import WorkflowHeader
from jaull.workflow.models import WorkflowStep
from jaull.workflow.state import RecommendationWorkflowState

if TYPE_CHECKING:
    from jaull.advisor.service import AdvisorService
    from jaull.domain.hardware import HardwareProfile
    from jaull.domain.inference import InferenceConfiguration
    from jaull.domain.model import ModelAnalysis
    from jaull.estimator.context_fit import ContextSweep
    from jaull.tui.app import JaullApp

_log = logging.getLogger(__name__)


class _RecommendationRow(Vertical):
    """A compact choice; its stable inspector lives in the adjacent pane."""

    DEFAULT_CLASSES = "rec-row selectable"

    can_focus = True

    BINDINGS = [
        ("enter", "choose", "Select"),
        Binding("down,j", "move(1)", "Next", show=False),
        Binding("up,k", "move(-1)", "Previous", show=False),
    ]

    class Moved(Message):
        def __init__(self, delta: int) -> None:
            super().__init__()
            self.delta = delta

    class Chosen(Message):
        def __init__(self, index: int) -> None:
            super().__init__()
            self.index = index

    def __init__(
        self,
        index: int,
        recommendation: ModelRecommendation,
        *,
        selected: bool,
    ) -> None:
        super().__init__(id=f"rec-row-{index}")
        self._index = index
        self._rec = recommendation
        self._selected = selected
        # Evidence may arrive before this row's children finish mounting.
        self._speed_value = Static(
            "", id=f"rec-speed-{index}", classes="rec-speed-value",
        )
        self.detail = _RecommendationInspector(index, recommendation)
        self.set_class(selected, "-selected")

    def compose(self) -> ComposeResult:
        rec = self._rec
        with Horizontal(classes="rec-headline"):
            yield Static(
                "•"
                if rec.displayed_status in {
                    CompatibilityStatus.UNKNOWN, CompatibilityStatus.MEMORY_PRESSURE,
                }
                else f"{self._index + 1}",
                classes="rec-rank -top" if self._index == 0 else "rec-rank",
            )
            yield Static(_model_title(rec), classes="rec-name")
        yield Static(
            f"{_status_label(rec)} · {_memory_label(rec)}",
            classes=f"rec-list-fit {_fit_class(rec)}",
        )
        yield Static(_plan_line(rec), classes="rec-plan")
        yield from _speed_widgets(rec, self._index, value=self._speed_value)
        if rec.unknown_reason:
            yield Static(rec.unknown_reason, classes="rec-unknown-reason")

    def on_mount(self) -> None:
        self._apply()

    def set_selected(self, selected: bool) -> None:
        self._selected = selected
        self.set_class(selected, "-selected")
        self._apply()

    def show_evidence(self, evidence: PlanEvidence) -> None:
        self.detail.show_evidence(evidence)

    def show_speed(self, speed: SpeedReadout) -> None:
        widget = self._speed_value
        widget.update(speed.label)
        widget.tooltip = speed.details
        widget.set_class(speed.measured, "status-ok")
        self.detail.show_speed(speed)

    def _apply(self) -> None:
        self.detail.display = self._selected

    def on_click(self, event: events.Click) -> None:
        if isinstance(event.widget, Button):
            return
        self.post_message(self.Chosen(self._index))

    def action_choose(self) -> None:
        self.post_message(self.Chosen(self._index))

    def action_move(self, delta: int) -> None:
        self.post_message(self.Moved(delta))


class _RecommendationInspector(Vertical):
    DEFAULT_CLASSES = "recommendation-inspector"

    class ContextRequested(Message):
        """The Context tab was opened for the first time: the screen computes the sweep."""

        def __init__(self, index: int) -> None:
            super().__init__()
            self.index = index

    def __init__(self, index: int, rec: ModelRecommendation) -> None:
        super().__init__(id=f"rec-detail-{index}")
        self._index = index
        self._rec = rec
        # Computed when the tab opens, not before: a sweep re-estimates the model several times.
        # Not named `_context`: that is a method of Textual's MessagePump, and shadowing it
        # leaves the widget unable to process a single message.
        self._sweep_view = ContextSweepView(id=f"rec-context-{index}")
        self._sweep_asked = False
        # TabbedContent reparents panes during mounting. Keep references so an
        # evidence message can update them before they enter this widget's DOM.
        self._published = Static(
            "Loading published references...", id=f"rec-published-{index}",
            classes="text-secondary", markup=False,
        )
        self._published_details = Static("", id=f"rec-published-details-{index}", markup=False)
        self._published_provenance = TechnicalDetails(
            title="Published reference provenance", extra=[self._published_details],
            id=f"rec-published-provenance-{index}",
        )
        self._evidence = Static("", id=f"rec-evidence-{index}", classes="status-estimated")
        self._speed_detail = Static("", id=f"rec-speed-detail-{index}", classes="rec-speed-value")
        self._speed_provenance = Static(
            "Loading saved speed runs...", id=f"rec-speed-provenance-{index}", markup=False,
        )
        self._speed_scope = Static(
            "", id=f"rec-speed-scope-{index}", classes="text-secondary", markup=False,
        )
        self._speed_scope_note = Static(
            "", id=f"rec-speed-scope-note-{index}", classes="text-muted", markup=False,
        )
        self._speed_matching_details = Static(
            "", id=f"rec-speed-matching-details-{index}", markup=False,
        )
        self._quality_empty = Static(
            "No measured evaluation for this exact artifact.",
            id=f"rec-quality-empty-{index}", classes="text-secondary",
        )
        self._quality = Static(
            "", id=f"rec-quality-{index}", classes="text-secondary", markup=False,
        )
        self._quality_details = Static("", id=f"rec-quality-details-{index}", markup=False)
        self._quality_provenance = TechnicalDetails(
            title="Artifact measurement provenance", extra=[self._quality_details],
            id=f"rec-quality-provenance-{index}",
        )
        self._quality_alternatives = Static(
            "", id=f"rec-quality-alternatives-{index}", classes="text-secondary", markup=False,
        )
        for widget in (
            self._quality, self._quality_details, self._quality_provenance,
            self._quality_alternatives, self._published_provenance,
        ):
            widget.display = False

    def compose(self) -> ComposeResult:
        rec = self._rec
        yield Static(_model_title(rec), classes="inspector-title", markup=False)
        yield Static(_plan_line(rec), classes="inspector-subtitle")
        aggressive = aggressive_quantization_warning(rec.warnings)
        if aggressive is not None:
            yield Static(f"⚠ {aggressive}", classes="warning-line", markup=False)
        yield from self._compose_actions()
        yield from _speed_widgets(rec, self._index, detail=True, value=self._speed_detail)
        with TabbedContent():
            with TabPane("Plan"), VerticalScroll():
                yield SummaryCard(
                    "Hardware fit",
                    [
                        ("Assessment", _status_label(rec)),
                        ("Required memory", _memory_label(rec)),
                    ],
                )
                yield Static(
                    rec.unknown_reason or "\n".join(rec.reasons),
                    classes="text-secondary",
                    markup=False,
                )
                yield Static("Execution readiness", classes="section-title")
                yield Static(
                    _runtime_action_reason(rec) or "Execution path available",
                    classes="text-secondary",
                    markup=False,
                )
                action_reason = Static(
                    f"Actions unavailable: {_runtime_action_reason(rec)}"
                    if _runtime_action_reason(rec) else "",
                    id=f"rec-actions-reason-{self._index}",
                    classes="warning-line rec-actions-reason",
                )
                action_reason.display = _runtime_action_reason(rec) is not None
                yield action_reason
                yield Static("Saved execution evidence", classes="section-title")
                yield self._evidence
                yield TechnicalDetails(
                    title="Saved speed runs",
                    extra=[
                        self._speed_scope,
                        self._speed_scope_note,
                        self._speed_provenance,
                        TechnicalDetails(
                            title="Matching details", extra=[self._speed_matching_details],
                            id=f"rec-speed-matching-{self._index}",
                        ),
                    ],
                )
                yield TechnicalDetails(
                    extra=[Static(_diagnostic_text(rec), markup=False)],
                    title="Confidence and diagnostics",
                )
            with TabPane("Memory"), VerticalScroll():
                estimate = rec.plan.memory_prediction if rec.plan is not None else None
                estimate = estimate or rec.evaluated.memory_estimate
                if estimate is None:
                    yield Static("Memory breakdown unavailable.", classes="text-secondary")
                else:
                    yield SummaryCard("Memory breakdown", _breakdown_rows(estimate))
                    yield SummaryCard("Memory estimate basis", memory_confidence_rows(rec))
            with TabPane("Evaluation"), VerticalScroll():
                yield Static("Published model references", classes="section-title")
                yield self._published
                yield self._published_provenance
                yield Static("Measured on this artifact", classes="section-title")
                quality_plan = _quality_plan(rec)
                quality_reason = (
                    quality_evaluation_block_reason(quality_plan) if quality_plan is not None
                    else None
                )
                evaluate = ActionButton(
                    "Evaluate quality" if quality_plan is not None
                    else "Choose GGUF to evaluate",
                    id=f"res-evaluate-{self._index}",
                    disabled=quality_reason is not None,
                )
                evaluate.tooltip = quality_reason or (
                    "Open evaluation setup; preflight is required before running."
                )
                yield evaluate
                evaluate_reason = Static(
                    quality_reason or "", id=f"rec-evaluate-reason-{self._index}",
                    classes="warning-line", markup=False,
                )
                evaluate_reason.display = quality_reason is not None
                yield evaluate_reason
                yield self._quality_empty
                yield self._quality
                yield self._quality_alternatives
                yield self._quality_provenance
            # Last, so the ids of the three tabs above do not shift (`tab-1` to `tab-3`).
            with TabPane("Context", id=self._context_tab_id), VerticalScroll():
                yield self._sweep_view

    @property
    def _context_tab_id(self) -> str:
        return f"rec-context-tab-{self._index}"

    @on(TabbedContent.TabActivated)
    def _tab_activated(self, event: TabbedContent.TabActivated) -> None:
        if event.pane.id != self._context_tab_id or self._sweep_asked:
            return
        self._sweep_asked = True
        self.post_message(self.ContextRequested(self._index))

    def show_context_loading(self) -> None:
        self._sweep_view.show_loading()

    def show_context_unavailable(self, reason: str) -> None:
        self._sweep_view.show_unavailable(reason)

    def show_context(self, sweep: ContextSweep) -> None:
        self._sweep_view.show_sweep(sweep)

    def _compose_actions(self) -> ComposeResult:
        rec = self._rec
        with Horizontal(classes="rec-actions"):
            action_reason = _runtime_action_reason(rec)
            run = Button(
                "Use for server" if getattr(self.app, "serve_handoff", None) else "Run",
                id=f"res-run-{self._index}",
                classes="-primary -compact",
                disabled=action_reason is not None,
            )
            validate = ActionButton(
                "Validate",
                id=f"res-validate-{self._index}",
                disabled=action_reason is not None,
            )
            for button in (run, validate):
                button.tooltip = action_reason
                yield button
            yield ActionButton("Paths", id=f"res-paths-{self._index}")

    def show_evidence(self, evidence: PlanEvidence) -> None:
        self._published.update(evidence.published_summary)
        self._published_details.update(evidence.published_provenance)
        self._published_provenance.display = bool(evidence.published_provenance)
        widget = self._evidence
        widget.update(evidence.summary())
        widget.set_classes(state_class(evidence.state))
        quality = self._quality
        quality.update(evidence.quality_readout())
        quality.tooltip = evidence.quality_details() or None
        quality.display = bool(evidence.quality_records)
        self._quality_empty.display = not bool(evidence.quality_records)
        details = self._quality_details
        details.update(evidence.quality_details())
        details.display = bool(evidence.quality_records)
        self._quality_provenance.display = bool(evidence.quality_records)

    def show_speed(self, speed: SpeedReadout) -> None:
        widget = self._speed_detail
        widget.update(speed.label)
        widget.tooltip = speed.details
        widget.set_class(speed.measured, "status-ok")
        self._speed_scope.update(speed.scope_label)
        self._speed_scope.set_classes("status-ok" if speed.measured else "text-secondary")
        self._speed_scope_note.update(speed.scope_note)
        self._speed_provenance.update(speed.saved_runs)
        self._speed_matching_details.update(speed.details)

    def show_alternative_quality(
        self, alternatives: list[tuple[ExecutionPlan, PlanEvidence]],
    ) -> None:
        widget = self._quality_alternatives
        sections = [
            f"{plan.artifact.repo_id}\n{plan.artifact.filename}\n{evidence.quality_readout()}"
            for plan, evidence in alternatives
        ]
        widget.update(
            "Evaluated GGUF alternatives (not the selected artifact):\n\n"
            + "\n\n".join(sections) if sections else ""
        )
        widget.tooltip = "\n\n".join(
            evidence.quality_details() for _, evidence in alternatives
        ) or None
        widget.display = bool(sections)


class _RecommendationEvidenceLoaded(Message):
    def __init__(self, evidence: EvidenceIndex, speeds: tuple[SpeedReadout, ...] = ()) -> None:
        super().__init__()
        self.evidence = evidence
        self.speeds = speeds


class _ContextSweepLoaded(Message):
    def __init__(self, index: int, sweep: ContextSweep | None, reason: str | None) -> None:
        super().__init__()
        self.index = index
        self.sweep = sweep
        self.reason = reason


class RecommendationResultsScreen(Screen[None]):
    """Step 4: the ranked recommendations, and what can be done with one."""

    BINDINGS = [
        ("escape", "app.pop_screen", "Back"),
        ("q", "quit", "Quit"),
        Binding("down,j", "move(1)", "Next", key_display="↓/j"),
        Binding("up,k", "move(-1)", "Previous", key_display="↑/k"),
    ]

    def __init__(self, state: RecommendationWorkflowState) -> None:
        super().__init__()
        self._state = state
        self._selected = 0
        self._rows = [
            _RecommendationRow(index, rec, selected=index == 0)
            for index, rec in enumerate(state.recommendations)
        ]
        self._evidence_closing = Event()
        self._evidence_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="jaull-results-evidence",
        )
        self._evidence_future: Future[None] | None = None
        # Its own thread: a sweep must not queue behind the evidence scan, or the other way round.
        self._context_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="jaull-results-context",
        )
        self._known_paths: dict[int, tuple[ExecutionPlan, ...]] = {}
        self._paths_view: tuple[int, ExecutionPathsScreen] | None = None
        self._calibration_needed: bool | None = None

    def compose(self) -> ComposeResult:
        yield WorkflowHeader(
            WorkflowStep.RANKING,
            "Results",
        )
        requirements = self._state.requirements
        if requirements is not None:
            users = requirements.concurrent_users
            yield Static(
                f"{requirements.use_case.value.replace('_', ' ').capitalize()}  ·  "
                f"{requirements.priority.value.capitalize()}  ·  "
                f"Context {requirements.desired_context}  ·  "
                f"{users} concurrent {'request' if users == 1 else 'requests'}",
                classes="results-criteria", markup=False,
            )
        if not self._state.recommendations:
            with VerticalScroll(id="results-body"):
                yield from self._compose_no_results()
        else:
            yield SelectionWorkspace(
                self._compose_results,
                self._compose_inspectors,
                list_label="Models",
                master_id="results-body",
                detail_id="results-inspector",
            )
        if self._needs_cpu_calibration():
            yield Static(
                "These CPU plans have no predicted speed yet: calibrate this PC once "
                "(it downloads a 1.8 GB model) and every CPU plan shows one.",
                id="res-calibration-hint", classes="text-muted", markup=False,
            )
        elif self._cpu_plans_outside_speed_scope():
            yield Static(
                "No predicted speed for these plans: Jaull predicts it only for llama.cpp "
                "GGUF files of 1 GB or more, Q4 to Q8, on the CPU.",
                id="res-speed-scope-note", classes="text-muted", markup=False,
            )
        with Vertical(classes="results-toolbar"):
            yield from _results_actions(
                bool(self._state.recommendations), calibrate=self._needs_cpu_calibration(),
            )
        yield Footer()

    def _needs_cpu_calibration(self) -> bool:
        """A CPU plan the speed predictor covers, on a PC without its calibration run."""
        if self._calibration_needed is None:
            from jaull.recommendation.local_evidence import cpu_speed_predictable

            uncovered = any(
                rec.plan is not None and rec.plan_assessment is not None
                and rec.plan_assessment.speed.predicted is None
                and cpu_speed_predictable(rec.plan, rec.evaluated)
                for rec in self._state.recommendations
            )
            self._calibration_needed = uncovered and not self._app().advisor.cpu_speed_calibrated(
                self._state.hardware,
            )
        return self._calibration_needed

    def _cpu_plans_outside_speed_scope(self) -> bool:
        """CPU plans, and none that the speed prediction covers, calibrated or not."""
        from jaull.domain.hardware import ComputeBackend
        from jaull.recommendation.local_evidence import cpu_speed_predictable

        plans = [(rec.plan, rec.evaluated) for rec in self._state.recommendations
                 if rec.plan is not None]
        return any(
            plan.backend_selection is not None
            and plan.backend_selection.selected_backend is ComputeBackend.CPU
            for plan, _ in plans
        ) and not any(cpu_speed_predictable(plan, evaluated) for plan, evaluated in plans)

    def _compose_no_results(self) -> ComposeResult:
        yield Static("No compatible models found", classes="section-title")
        yield WarningsPanel(self._state.no_results_reason or ["No candidates could be evaluated."])

    def _compose_inspectors(self) -> ComposeResult:
        for row in self._rows:
            row.detail.display = row._index == self._selected
            yield row.detail

    def _compose_results(self) -> ComposeResult:
        recommendations = self._state.recommendations
        confirmed = [
            (index, rec)
            for index, rec in enumerate(recommendations)
            if rec.displayed_status not in {
                CompatibilityStatus.UNKNOWN, CompatibilityStatus.MEMORY_PRESSURE,
            }
        ]
        unconfirmed = [
            (index, rec)
            for index, rec in enumerate(recommendations)
            if rec.displayed_status in {
                CompatibilityStatus.UNKNOWN, CompatibilityStatus.MEMORY_PRESSURE,
            }
        ]
        with Horizontal(classes="rec-list-head"):
            yield Static(
                "Memory-compatible options" if confirmed else "No confirmed memory fit",
                classes="section-title",
            )
            yield Static(
                _list_aside(recommendations),
                classes=(
                    f"rec-list-aside {_tier_class(confirmed[0][1])}"
                    if confirmed
                    else "rec-list-aside text-muted-tight"
                ),
            )
        if confirmed:
            yield Static(
                "Memory fit is estimated; runtime readiness is assessed separately.",
                classes="text-muted", markup=False,
            )
        for index, _rec in confirmed:
            yield self._rows[index]
        if unconfirmed:
            yield Static("Unconfirmed alternatives", classes="section-title")
        for index, _rec in unconfirmed:
            yield self._rows[index]

    def on_mount(self) -> None:
        if not self._state.recommendations:
            return
        self._evidence_closing.clear()
        self._evidence_future = self._evidence_executor.submit(
            self._evidence_worker,
            self._app().advisor,
        )

    def on_unmount(self) -> None:
        self._evidence_closing.set()
        if self._evidence_future is not None:
            self._evidence_future.cancel()
            self._evidence_future = None
        self._evidence_executor.shutdown(wait=False, cancel_futures=True)
        self._context_executor.shutdown(wait=False, cancel_futures=True)

    @on(_RecommendationInspector.ContextRequested)
    def _context_requested(self, message: _RecommendationInspector.ContextRequested) -> None:
        index = message.index
        row = self._row(index)
        if row is None:
            return
        evaluated = self._state.recommendations[index].evaluated
        hardware = self._state.hardware
        analysis = evaluated.analysis
        config = evaluated.selected_configuration
        if analysis is None or config is None or hardware is None:
            row.detail.show_context_unavailable(
                "Context limits are not available for this recommendation: "
                "its model analysis or the hardware profile was not kept."
            )
            return
        row.detail.show_context_loading()
        self._context_executor.submit(
            self._context_worker,
            self._app().advisor,
            index,
            analysis,
            config,
            hardware,
        )

    def _context_worker(
        self,
        advisor: AdvisorService,
        index: int,
        analysis: ModelAnalysis,
        config: InferenceConfiguration,
        hardware: HardwareProfile,
    ) -> None:
        """One sweep for one model; the result travels back as a message, like the evidence."""
        sweep: ContextSweep | None = None
        reason: str | None = None
        try:
            sweep = advisor.sweep_context_for_model(analysis, hardware, config)
        except (EstimationError, HuggingFaceUnavailableError, QuantizationNotFoundError) as exc:
            reason = str(exc)
        except Exception:
            _log.exception("Could not compute the context sweep for recommendation %s", index)
            reason = "Could not compute the context limits; see the logs."
        if not self._evidence_closing.is_set():
            self.post_message(_ContextSweepLoaded(index, sweep, reason))

    @on(_ContextSweepLoaded)
    def _context_loaded(self, message: _ContextSweepLoaded) -> None:
        if self._evidence_closing.is_set():
            return
        row = self._row(message.index)
        if row is None:
            return
        if message.sweep is None:
            reason = message.reason or "No context limits were computed."
            row.detail.show_context_unavailable(reason)
        else:
            row.detail.show_context(message.sweep)

    def _row(self, index: int) -> _RecommendationRow | None:
        return next((row for row in self.query(_RecommendationRow) if row._index == index), None)

    def on_screen_resume(self) -> None:
        # Returning from evaluation/Paths must see newly persisted evidence.
        # The first resume precedes on_mount and has no future yet.
        if self._evidence_future is None or self._evidence_closing.is_set():
            return
        if self._paths_view is not None:
            index, paths = self._paths_view
            self._known_paths[index] = paths.execution_plans
            self._paths_view = None
        self._evidence_future = self._evidence_executor.submit(
            self._evidence_worker, self._app().advisor,
        )

    def _evidence_worker(self, advisor: AdvisorService) -> None:
        """One scan of both record stores, shared by every row."""
        try:
            evidence = EvidenceIndex.load(advisor)
        except Exception:
            _log.exception("Could not load Results evidence")
            return
        records = evidence.benchmark_records()
        speeds = []
        for rec in self._state.recommendations:
            try:
                predicted = rec.plan_assessment.speed.predicted if rec.plan_assessment else None
                speeds.append(
                    speed_readout(rec.plan, self._state.requirements, records, predicted)
                )
            except Exception:
                _log.exception("Could not read speed evidence for %s", rec.repo_id)
                speeds.append(SpeedReadout(details="Could not read speed evidence; see logs."))
        if not self._evidence_closing.is_set():
            self.post_message(_RecommendationEvidenceLoaded(evidence, tuple(speeds)))

    @on(_RecommendationEvidenceLoaded)
    def _evidence_loaded(self, message: _RecommendationEvidenceLoaded) -> None:
        if self._evidence_closing.is_set():
            return
        for row in self.query(_RecommendationRow):
            if row._index < len(message.speeds):
                row.show_speed(message.speeds[row._index])
            found = _evidence_for_recommendation(
                message.evidence,
                self._state.recommendations[row._index],
            )
            if found is not None:
                row.show_evidence(found)
            rec = self._state.recommendations[row._index]
            row.detail.show_alternative_quality(_alternative_quality(
                message.evidence, rec, self._known_paths.get(row._index, ()),
            ))

    @on(_RecommendationRow.Chosen)
    def _row_chosen(self, message: _RecommendationRow.Chosen) -> None:
        self._select(message.index)
        self.query_one(SelectionWorkspace).show_detail()

    @on(_RecommendationRow.Moved)
    def _row_moved(self, message: _RecommendationRow.Moved) -> None:
        self.action_move(message.delta)

    def action_move(self, delta: int) -> None:
        if not self._state.recommendations:
            return
        count = len(self._state.recommendations)
        self._select((self._selected + delta) % count)
        if self.query_one("#results-body").display:
            self.query_one(f"#rec-row-{self._selected}").focus()

    def _select(self, index: int) -> None:
        self._selected = index
        for row in self.query(_RecommendationRow):
            row.set_selected(row._index == index)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        app = self._app()
        button_id = event.button.id or ""
        if button_id.startswith("res-speed-"):
            event.stop()
            index = int(button_id.rsplit("-", 1)[1])
            if 0 <= index < len(self._state.recommendations):
                recommendation = self._state.recommendations[index]
                app.benchmark_recommendation(recommendation, recommendation.plan)
            return
        if button_id.startswith("res-run-"):
            index = int(button_id.removeprefix("res-run-"))
            if 0 <= index < len(self._state.recommendations):
                recommendation = self._state.recommendations[index]
                app.run_recommendation(recommendation, recommendation.plan)
            return
        if button_id.startswith("res-validate-"):
            index = int(button_id.removeprefix("res-validate-"))
            if 0 <= index < len(self._state.recommendations):
                recommendation = self._state.recommendations[index]
                app.validate_recommendation(recommendation, recommendation.plan)
            return
        if button_id.startswith("res-paths-"):
            index = int(button_id.removeprefix("res-paths-"))
            if 0 <= index < len(self._state.recommendations):
                self._open_paths(index)
            return
        if button_id.startswith("res-evaluate-"):
            index = int(button_id.removeprefix("res-evaluate-"))
            if 0 <= index < len(self._state.recommendations):
                plan = _quality_plan(self._state.recommendations[index])
                if plan is not None:
                    self.app.push_screen(QualityEvaluationScreen(plan))
                else:
                    self._open_paths(index, evaluation=True)
            return

        match button_id:
            case "res-candidate-evaluation":
                screen = QualityEvaluationScreen(search_state=self._state)
                self.app.push_screen(
                    screen, lambda _: self._candidate_evaluations_finished(screen),
                )
            case "res-compare":
                self.app.push_screen(RecommendationCompareScreen(self._state))
            case "res-compare-paths":
                # The selected row, not always the top one: comparing a model
                # the user is not looking at was simply a bug.
                if self._state.recommendations:
                    self.app.push_screen(
                        ExecutionPathBenchmarkCompareScreen(
                            self._state.recommendations[self._selected]
                        )
                    )
            case "res-details":
                if self._state.recommendations:
                    self.app.push_screen(
                        RecommendationDetailsScreen(
                            self._state,
                            self._state.recommendations[self._selected],
                        )
                    )
            case "res-export":
                self.app.push_screen(ExportReportModal(self._state))
            case "res-restart":
                app.restart_workflow()
            case "res-advanced":
                app.goto_advanced_tools()
            case "res-calibrate":
                from jaull.tui.screens.cpu_calibration import CpuCalibrationScreen

                self.app.push_screen(
                    CpuCalibrationScreen(self._state.hardware), self._calibration_finished,
                )

    def _calibration_finished(self, recommend_again: bool | None) -> None:
        if recommend_again and self._state.answers is not None:
            self._app().recommend_again(self._state.answers)

    def _open_paths(self, index: int, *, evaluation: bool = False) -> None:
        screen = ExecutionPathsScreen(self._state.recommendations[index], evaluation=evaluation)
        self._paths_view = (index, screen)
        self.app.push_screen(screen)

    def _candidate_evaluations_finished(self, screen: QualityEvaluationScreen) -> None:
        for index, rec in enumerate(self._state.recommendations):
            identity = rec.plan.model_identity if rec.plan is not None else None
            if identity is None:
                continue
            matching = tuple(
                plan for plan in screen.candidate_plans
                if model_identity_key(plan.model_identity) == model_identity_key(identity)
            )
            self._known_paths[index] = (*self._known_paths.get(index, ()), *matching)
        if not self._evidence_closing.is_set():
            self._evidence_future = self._evidence_executor.submit(
                self._evidence_worker, self._app().advisor,
            )

    def _app(self) -> JaullApp:
        from jaull.tui.app import JaullApp

        assert isinstance(self.app, JaullApp)
        return self.app


class RecommendationCompareScreen(Screen[None]):
    BINDINGS = [("escape", "app.pop_screen", "Back"), ("q", "quit", "Quit")]

    def __init__(self, state: RecommendationWorkflowState) -> None:
        super().__init__()
        self._state = state

    def compose(self) -> ComposeResult:
        yield WorkflowHeader(
            WorkflowStep.RANKING,
            "Compare",
        )
        with VerticalScroll(id="compare-body"):
            if not self._state.recommendations:
                yield Static("Nothing to compare.", classes="text-muted")
            else:
                yield _comparison_table(self._state.recommendations)
            yield ActionButton("Back", id="compare-back")
        yield Footer()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "compare-back":
            self.app.pop_screen()


class _BenchmarkComparisonLoaded(Message):
    def __init__(self, comparison: BenchmarkComparison) -> None:
        super().__init__()
        self.comparison = comparison


class _BenchmarkComparisonFailed(Message):
    def __init__(self, message: str) -> None:
        super().__init__()
        self.message = message


class ExecutionPathBenchmarkCompareScreen(Screen[None]):
    BINDINGS = [("escape", "app.pop_screen", "Back"), ("q", "quit", "Quit")]

    def __init__(self, recommendation: ModelRecommendation) -> None:
        super().__init__()
        self._recommendation = recommendation
        self._comparison_closing = Event()
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="jaull-benchmark-compare",
        )
        self._future: Future[None] | None = None

    @property
    def recommendation(self) -> ModelRecommendation:
        """Which model is being compared, as the other action screens expose it."""
        return self._recommendation

    def compose(self) -> ComposeResult:
        yield WorkflowHeader(
            WorkflowStep.RANKING,
            "Compare execution paths",
        )
        with VerticalScroll(id="path-compare-body"):
            yield Static(
                "Loading saved benchmark records...",
                id="path-compare-status",
                classes="status-line",
            )
            yield Static("", id="path-compare-error", classes="warning-line")
            with Vertical(id="path-compare-content"):
                yield Static("", id="path-compare-empty", classes="text-muted")
            yield ActionButton("Back", id="path-compare-back")
        yield Footer()

    def on_mount(self) -> None:
        self._comparison_closing.clear()
        self._future = self._executor.submit(self._load_worker, self._app().advisor)

    def on_unmount(self) -> None:
        self._comparison_closing.set()
        if self._future is not None:
            self._future.cancel()
            self._future = None
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _load_worker(self, advisor: AdvisorService) -> None:
        try:
            comparison = advisor.compare_saved_benchmarks_for_recommendation(self._recommendation)
        except Exception as exc:
            if not self._comparison_closing.is_set():
                self.post_message(_BenchmarkComparisonFailed(str(exc)))
            return
        if not self._comparison_closing.is_set():
            self.post_message(_BenchmarkComparisonLoaded(comparison))

    @on(_BenchmarkComparisonLoaded)
    async def _comparison_loaded(self, message: _BenchmarkComparisonLoaded) -> None:
        if self._comparison_closing.is_set():
            return
        self.query_one("#path-compare-status", Static).display = False
        # An empty Static still occupies its row.
        self.query_one("#path-compare-empty", Static).display = False
        await self._render_comparison(message.comparison)

    @on(_BenchmarkComparisonFailed)
    def _comparison_failed(self, message: _BenchmarkComparisonFailed) -> None:
        if self._comparison_closing.is_set():
            return
        self.query_one("#path-compare-status", Static).display = False
        error = self.query_one("#path-compare-error", Static)
        error.update(message.message)
        error.display = True

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "path-compare-back":
            self.app.pop_screen()

    async def _render_comparison(self, comparison: BenchmarkComparison) -> None:
        container = self.query_one("#path-compare-content", Vertical)
        await container.remove_children()
        if len(comparison.plans) < 2:
            await container.mount(
                Static(
                    "At least two saved benchmark records are needed for this model.",
                    classes="text-muted",
                )
            )
            return

        # `same_hardware` was computed and then ignored: the screen said "This
        # machine" even when the records came from different machines, which is
        # the one thing that would invalidate the whole comparison.
        machine = "same machine" if comparison.same_hardware else "machines differ"
        await container.mount(
            Static(
                f"{model_display_name(comparison.model_identity)} · {machine}",
                classes="section-title",
            )
        )
        await container.mount(_benchmark_plan_table(comparison))
        if comparison.metrics:
            await container.mount(Static("Measured differences", classes="section-title"))
            for widget in _difference_blocks(comparison):
                await container.mount(widget)
        if comparison.warnings:
            await container.mount(_comparison_notes(comparison.warnings))
        await container.mount(TechnicalDetails(_comparison_technical_rows(comparison)))

    def _app(self) -> JaullApp:
        from jaull.tui.app import JaullApp

        assert isinstance(self.app, JaullApp)
        return self.app


class RecommendationDetailsScreen(Screen[None]):
    BINDINGS = [("escape", "app.pop_screen", "Back"), ("q", "quit", "Quit")]

    def __init__(
        self,
        state: RecommendationWorkflowState,
        recommendation: ModelRecommendation,
    ) -> None:
        super().__init__()
        self._state = state
        self._recommendation = recommendation

    def compose(self) -> ComposeResult:
        yield WorkflowHeader(
            WorkflowStep.RANKING,
            "Technical details",
        )
        with VerticalScroll(id="details-body"):
            yield from self._compose_details()
            yield ActionButton("Back", id="details-back")
        yield Footer()

    def _compose_details(self) -> ComposeResult:
        recommendation = self._recommendation
        yield SummaryCard("Recommendation assessment", _assessment_rows(recommendation))
        yield SummaryCard("Recommendation", _recommendation_rows(recommendation))
        yield TechnicalDetails(
            title="Confidence and diagnostics",
            extra=[Static(_diagnostic_text(recommendation), markup=False)],
        )

        estimate = recommendation.evaluated.memory_estimate
        if estimate is not None:
            yield SummaryCard("Memory breakdown", _breakdown_rows(estimate))
            if estimate.total_bytes is not None:
                yield MemoryUsageBar(
                    "Available VRAM",
                    estimate.total_bytes,
                    estimate.assessment.available_vram_bytes,
                )
                yield MemoryUsageBar(
                    "CPU consumption / available RAM"
                    if estimate.assessment.physical_bytes is not None else "Available RAM",
                    estimate.assessment.physical_bytes
                    if estimate.assessment.physical_bytes is not None else estimate.total_bytes,
                    estimate.assessment.available_ram_bytes,
                )

        rows: list[tuple[str, str]] = [
            ("Configuration chosen", recommendation.evaluated.configuration_reason or "-"),
            (
                "Variants considered",
                ", ".join(recommendation.evaluated.alternatives_considered) or "-",
            ),
            ("Search queries", str(len(self._state.search_queries))),
            ("Candidates found", str(len(self._state.candidates))),
            ("Candidates evaluated", str(len(self._state.evaluated_candidates))),
        ]
        if estimate is not None:
            rows.append(("Repository type", estimate.repository_type.value))
            if estimate.architecture:
                rows.append(("Architecture", estimate.architecture))
            base = estimate.base_model_resolution
            if base is not None and base.repo_id:
                rows.append(("Base model", f"{base.repo_id} ({base.source.value})"))
        yield SummaryCard("Pipeline", rows)
        yield SummaryCard(
            "Execution paths",
            _execution_path_detail_rows(recommendation),
        )

        if self._state.requirements is not None:
            yield SummaryCard(
                "Assumptions",
                [
                    (str(index), assumption)
                    for index, assumption in enumerate(
                        self._state.requirements.assumptions,
                        start=1,
                    )
                ]
                or [("-", "none recorded")],
            )
        yield CliEquivalent(_equivalent_cli_for(recommendation))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "details-back":
            self.app.pop_screen()


class ExportReportModal(ModalScreen[None]):
    BINDINGS = [
        ("escape", "app.pop_screen", "Cancel"),
        # Modal screens do not inherit the app's fallback bindings.
        Binding("up,left", "app.focus_previous", "Previous control", show=False),
        Binding("down,right", "app.focus_next", "Next control", show=False),
    ]

    def __init__(self, state: RecommendationWorkflowState) -> None:
        super().__init__()
        self._state = state

    def compose(self) -> ComposeResult:
        with Vertical(id="export-modal"):
            yield Static("Export report", classes="card-title")
            yield Static(
                f"Writes JSON and Markdown under {default_reports_dir()} unless "
                "you enter an absolute or explicitly-relative path. No tokens or "
                "credentials are included.",
                classes="text-muted",
            )
            yield Input(value=default_report_name(), id="res-export-path")
            yield Static("", id="res-export-error", classes="warning-line")
            yield Static("", id="res-export-status", classes="status-ok")
            with Horizontal(id="res-export-actions"):
                yield Button("Export", id="res-export-confirm", classes="-primary")
                yield ActionButton("Cancel", id="res-export-cancel")
                yield ActionButton("Close", id="res-export-close")

    def on_mount(self) -> None:
        self.call_after_refresh(self._focus_path_input)
        self._set_error("")
        self._set_status("")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        match event.button.id:
            case "res-export-cancel" | "res-export-close":
                self.app.pop_screen()
            case "res-export-confirm":
                self._write_report()

    def _write_report(self) -> None:
        raw = self.query_one("#res-export-path", Input).value.strip()
        target = Path(raw) if raw else None
        self._set_error("")
        self._set_status("Writing report...")
        try:
            written = write_recommendation_report(self._state, target)
        except OSError as exc:
            self._set_status("")
            self._set_error(f"Could not write the report: {exc}")
            self.query_one("#res-export-path", Input).focus()
            return
        files = ", ".join(str(path) for path in written)
        self._set_status(f"Report written: {files}")

    def _set_error(self, message: str) -> None:
        widget = self.query_one("#res-export-error", Static)
        widget.update(message)
        widget.display = bool(message)

    def _set_status(self, message: str) -> None:
        widget = self.query_one("#res-export-status", Static)
        widget.update(message)
        widget.display = bool(message)

    def _focus_path_input(self) -> None:
        path_inputs = list(self.query("#res-export-path").results(Input))
        if not path_inputs:
            return
        path_inputs[0].focus()


def _speed_widgets(
    rec: ModelRecommendation, index: int, *, detail: bool = False, value: Static | None = None,
) -> ComposeResult:
    suffix = f"detail-{index}" if detail else str(index)
    with Horizontal(classes="rec-speed-line" + (" -detail" if detail else "")):
        yield value if value is not None else Static(
            "", id=f"rec-speed-{suffix}", classes="rec-speed-value",
        )
        reason = _runtime_action_reason(rec)
        button = ActionButton("Speed", id=f"res-speed-{suffix}", disabled=reason is not None)
        button.tooltip = reason or "Benchmark this exact plan and save its measured speed."
        yield button


def _results_actions(has_results: bool, *, calibrate: bool = False) -> ComposeResult:
    """Three tiers: run (in the panel), inspect, and leave.

    Compare/Details/Export are ordinary buttons; starting over and dropping
    into the advanced tools are quiet, because neither is what the user came
    here to do.
    """
    if has_results:
        with Horizontal(id="results-actions"):
            yield ActionButton("Compare", id="res-compare")
            yield ActionButton("Compare paths", id="res-compare-paths")
            yield ActionButton("Details", id="res-details")
            yield ActionButton("Export", id="res-export")
    with Horizontal(id="results-actions-secondary"):
        if has_results:
            yield ActionButton("Evaluate candidates", id="res-candidate-evaluation")
        if calibrate:
            yield ActionButton("Calibrate CPU speed", id="res-calibrate")
        yield Button("Start again", id="res-restart", classes="-quiet")
        yield Button("Advanced tools", id="res-advanced", classes="-quiet")


def _comparison_table(recommendations: list[ModelRecommendation]) -> DataTable[str]:
    table: DataTable[str] = DataTable()
    table.add_columns(
        "Model",
        "Configuration",
        "Memory",
        "Compatibility",
        "Memory estimate basis",
        "License",
        "Main reason",
    )
    for rec in _logical_comparison_recommendations(recommendations):
        components = memory_confidence_rows(rec)
        basis = "\n".join(f"{label}: {value}" for label, value in components)
        if not components:
            metadata_confidence = rec.evaluated.candidate.metadata_confidence.value
            basis = f"Unavailable (metadata confidence: {metadata_confidence})"
        table.add_row(
            _model_title(rec),
            _configuration_label(rec),
            _memory_label(rec),
            rec.status.value,
            basis,
            rec.evaluated.candidate.license or "not declared",
            rec.reasons[0] if rec.reasons else "-",
            height=max(1, len(components)),
        )
    return table


def _diagnostic_text(rec: ModelRecommendation) -> str:
    return "\n".join(f"{label}: {value}" for label, value in [
        *confidence_rows(rec), *score_rows(rec),
    ])


def _assessment_rows(rec: ModelRecommendation) -> list[tuple[str, str]]:
    assessment = rec.plan_assessment
    if assessment is None:
        return [("Assessment", "unavailable"), *confidence_rows(rec)]
    return [
        ("Suitability", _display_value(assessment.suitability.value)),
        ("Capability", _display_value(assessment.capability.value)),
        ("Execution fitness", _display_value(assessment.execution_fitness.value)),
        ("Executability", _display_value(assessment.executability.value)),
        ("Memory fit", _memory_fit_label(rec)),
        *confidence_rows(rec),
    ]


def _recommendation_rows(rec: ModelRecommendation) -> list[tuple[str, str]]:
    assessment = rec.plan_assessment
    reasons = assessment.reasons if assessment is not None else []
    trade_offs = assessment.trade_offs if assessment is not None else []
    return [
        (
            "Position",
            (
                _display_value(rec.recommendation_position.value)
                if rec.recommendation_position is not None
                else "unavailable"
            ),
        ),
        ("Why", _first_items(reasons or rec.reasons, "No recommendation reasons recorded.")),
        ("Trade-offs", _first_items(trade_offs, "none recorded")),
    ]


def _memory_fit_label(rec: ModelRecommendation) -> str:
    estimate = rec.evaluated.memory_estimate
    if estimate is None:
        return "Unknown"
    return _display_value(estimate.assessment.status.value)


def _first_items(values: list[str], fallback: str) -> str:
    selected = [value for value in values if value][:2]
    return " · ".join(selected) if selected else fallback


def _display_value(value: str) -> str:
    return value.replace("_", " ").capitalize()


def _logical_comparison_recommendations(
    recommendations: list[ModelRecommendation],
) -> list[ModelRecommendation]:
    seen: set[str] = set()
    logical: list[ModelRecommendation] = []
    for rec in recommendations:
        key = _recommendation_identity_key(rec)
        if key in seen:
            continue
        seen.add(key)
        logical.append(rec)
    return logical


def _benchmark_plan_table(comparison: BenchmarkComparison) -> DataTable[str]:
    table: DataTable[str] = DataTable()
    labels = [_benchmark_plan_label(plan) for plan in comparison.plans]
    table.add_columns("", *labels)
    table.add_row(
        "Artifact",
        *[
            plan.quantization_or_precision or plan.artifact_format or "unknown"
            for plan in comparison.plans
        ],
    )
    metric_map = _benchmark_metric_values(comparison)
    table.add_row(
        "Prompt 128",
        *[
            _tokens_per_second(metric_map.get((plan.label, BenchmarkMeasurementKind.PREFILL, 128)))
            for plan in comparison.plans
        ],
    )
    table.add_row(
        "Prompt 512",
        *[
            _tokens_per_second(metric_map.get((plan.label, BenchmarkMeasurementKind.PREFILL, 512)))
            for plan in comparison.plans
        ],
    )
    table.add_row(
        "Generation",
        *[
            _tokens_per_second(
                _first_generation_metric(metric_map, plan.label),
            )
            for plan in comparison.plans
        ],
    )
    table.add_row("Peak RAM", *[_bytes(plan.peak_ram_bytes) for plan in comparison.plans])
    return table


_COMPARE_BAR_WIDTH = 16


def _difference_blocks(comparison: BenchmarkComparison) -> list[Widget]:
    """One block per metric, each plan on its own bar.

    Two columns of numbers make the reader do the division; bars on a shared
    scale make the size of the difference the first thing you see. The ratio
    beside each block is `BenchmarkComparison.relative_throughput` — the domain
    already computes it, so nothing here invents a comparison.

    There is deliberately no winner, no overall score and no "better": the
    plans differ in artifact and often in methodology, which the notes below
    say plainly.
    """
    values = _benchmark_metric_values(comparison)
    names = {plan.label: _benchmark_plan_label(plan) for plan in comparison.plans}
    blocks: list[Widget] = []
    seen: list[tuple[BenchmarkMeasurementKind, int]] = []
    for metric in comparison.metrics:
        key = (metric.kind, metric.tokens)
        if key in seen:
            continue
        seen.append(key)
        rows: list[tuple[str, float | None]] = [
            (
                _benchmark_plan_label(plan),
                values.get((plan.label, metric.kind, metric.tokens)),
            )
            for plan in comparison.plans
        ]
        blocks.append(
            _bar_group(
                f"{_metric_label(metric.kind, metric.tokens)}"
                f"  ·  {_relative_phrase(metric, names)}",
                rows,
                lambda value: f"{value:.1f} tok/s",
            )
        )

    memory_rows: list[tuple[str, float | None]] = [
        (
            _benchmark_plan_label(plan),
            float(plan.peak_ram_bytes) if plan.peak_ram_bytes is not None else None,
        )
        for plan in comparison.plans
    ]
    if any(value is not None for _, value in memory_rows):
        difference = _memory_phrase(comparison.plans)
        heading = "Peak RAM" + (f"  ·  {difference}" if difference else "")
        blocks.append(_bar_group(heading, memory_rows, lambda v: _bytes(int(v))))
    return blocks


def _relative_phrase(
    metric: BenchmarkPlanMetricComparison,
    names: dict[str, str],
) -> str:
    """Name both sides of the ratio.

    "5.7x lower" leaves the reader to work out lower than what. Saying
    "llama.cpp 5.7x PyTorch" states the measured relationship and still avoids
    declaring a winner — which of the two is preferable depends on constraints
    this screen does not know.
    """
    relative = metric.relative_throughput
    baseline = names.get(metric.baseline_label, metric.baseline_label)
    candidate = names.get(metric.candidate_label, metric.candidate_label)
    if relative <= 0:
        return "not comparable"
    if relative >= 1:
        return f"{candidate} {relative:.1f}x {baseline}"
    return f"{baseline} {1 / relative:.1f}x {candidate}"


def _memory_phrase(plans: list[BenchmarkPlanSummary]) -> str | None:
    if len(plans) < 2:
        return None
    first, second = plans[0], plans[1]
    if not first.peak_ram_bytes or not second.peak_ram_bytes:
        return None
    first_name = _benchmark_plan_label(first)
    second_name = _benchmark_plan_label(second)
    if second.peak_ram_bytes >= first.peak_ram_bytes:
        factor = second.peak_ram_bytes / first.peak_ram_bytes
        return f"{second_name} {factor:.1f}x {first_name}"
    factor = first.peak_ram_bytes / second.peak_ram_bytes
    return f"{first_name} {factor:.1f}x {second_name}"


def _bar_group(
    heading: str,
    rows: list[tuple[str, float | None]],
    render: Callable[[float], str],
) -> Widget:
    """A labelled group of bars sharing one scale, each with its exact value."""
    measured = [value for _, value in rows if value is not None]
    peak = max(measured) if measured else 0.0
    children: list[Widget] = [Static(heading, classes="metric-group")]
    for label, value in rows:
        children.append(
            MetricRow(
                label,
                render(value) if value is not None else "not measured",
                bar=ratio_bar(value, peak, _COMPARE_BAR_WIDTH),
                emphasis="measured" if value is not None else None,
            ).add_class("-indented")
        )
    return Vertical(*children, classes="section")


def _comparison_notes(warnings: list[str]) -> Widget:
    """Visible, but not dominant.

    These are caveats on how to read the numbers above, not failures, so they
    get a marker and muted text rather than the amber warning panel — which
    would shout louder than the measurements it qualifies.
    """
    children: list[Widget] = [Static("Comparison notes", classes="section-title")]
    children.extend(Static(f"⚠ {warning}", classes="comparison-note") for warning in warnings)
    children.append(
        Static(
            "Results compare complete execution plans, not runtime engines in isolation.",
            classes="text-muted-tight",
        )
    )
    return Vertical(*children, classes="section")


def _comparison_technical_rows(
    comparison: BenchmarkComparison,
) -> list[tuple[str, str]]:
    """Methodology and provenance, which the screen used to drop entirely."""
    rows: list[tuple[str, str]] = []
    for plan in comparison.plans:
        label = _benchmark_plan_label(plan)
        rows.append((f"{label} benchmark id", plan.benchmark_id))
        rows.append((f"{label} methodology", plan.methodology or "unknown"))
        rows.append((f"{label} runs compared", str(plan.compatible_run_count)))
        if plan.peak_vram_bytes is not None:
            rows.append((f"{label} peak VRAM", _bytes(plan.peak_vram_bytes)))
        if plan.model_load_seconds is not None:
            rows.append((f"{label} model load", f"{plan.model_load_seconds:.2f} s"))
        if plan.time_to_first_token_seconds is not None:
            rows.append((f"{label} TTFT", f"{plan.time_to_first_token_seconds:.2f} s"))
    return rows


def _benchmark_plan_label(plan: BenchmarkPlanSummary) -> str:
    if plan.runtime == "transformers":
        return "PyTorch"
    if plan.runtime == "llama.cpp":
        return "llama.cpp"
    return plan.runtime


def _benchmark_metric_values(
    comparison: BenchmarkComparison,
) -> dict[tuple[str, BenchmarkMeasurementKind, int], float]:
    values: dict[tuple[str, BenchmarkMeasurementKind, int], float] = {}
    for metric in comparison.metrics:
        values[(metric.baseline_label, metric.kind, metric.tokens)] = (
            metric.baseline_tokens_per_second
        )
        values[(metric.candidate_label, metric.kind, metric.tokens)] = (
            metric.candidate_tokens_per_second
        )
    return values


def _first_generation_metric(
    values: dict[tuple[str, BenchmarkMeasurementKind, int], float],
    label: str,
) -> float | None:
    generation = [
        (tokens, value)
        for (plan_label, kind, tokens), value in values.items()
        if plan_label == label and kind is BenchmarkMeasurementKind.GENERATION
    ]
    if not generation:
        return None
    return sorted(generation)[0][1]


def _tokens_per_second(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.0f} tok/s"


def export_report(state: RecommendationWorkflowState, target: Path) -> list[Path]:
    """Backwards-compatible wrapper around :func:`write_recommendation_report`."""
    return write_recommendation_report(state, target)


def _model_title(rec: ModelRecommendation) -> str:
    """The model's name, not its repository path.

    ``Qwen/Qwen2.5-7B-Instruct-GGUF`` is a storage location; the artifact
    format is shown next to it already, and the full path stays in technical
    details.
    """
    from jaull.application.recommendation.execution_plans import execution_plan_for_recommendation

    try:
        identity = execution_plan_for_recommendation(rec).model_identity
    except ValueError:
        identity = ModelIdentity(model_name=rec.repo_id.split("/")[-1])
    return model_display_name(identity, fallback=rec.repo_id)


def _recommendation_identity_key(rec: ModelRecommendation) -> str:
    from jaull.application.recommendation.execution_plans import execution_plan_for_recommendation

    try:
        identity = execution_plan_for_recommendation(rec).model_identity
    except ValueError:
        identity = ModelIdentity(
            canonical_repo_id=rec.repo_id,
            model_name=rec.repo_id.split("/")[-1],
        )
    return model_identity_key(identity)


def _plan_line(rec: ModelRecommendation) -> str:
    """Runtime, artifact and backend — how this would actually execute."""
    from jaull.application.recommendation.execution_plans import execution_plan_for_recommendation

    try:
        plan = execution_plan_for_recommendation(rec)
    except ValueError:
        return " · ".join(_recommendation_metadata(rec))
    from jaull.presentation.plan_labels import is_ready_plan, readiness_detail

    if is_ready_plan(plan):
        # The evidence line below already opens with "Ready"; saying it twice
        # per row teaches nothing and reads like a bug.
        return plan_summary_line(plan)
    return f"{plan_summary_line(plan)} · {readiness_detail(plan)}"


def _list_aside(recommendations: list[ModelRecommendation]) -> str:
    """The honest heading for the ranking, plus how many results there are.

    ``choose_tier`` already downgrades "best match" when the evidence is thin;
    the screen used to hard-code the strongest wording regardless.
    """
    confirmed = [
        rec for rec in recommendations if rec.displayed_status not in {
            CompatibilityStatus.UNKNOWN, CompatibilityStatus.MEMORY_PRESSURE,
        }
    ]
    unconfirmed_count = len(recommendations) - len(confirmed)
    if not confirmed:
        noun = "alternative" if unconfirmed_count == 1 else "alternatives"
        return f"{unconfirmed_count} unconfirmed {noun}"
    noun = "model" if len(confirmed) == 1 else "models"
    heading = _tier_heading(confirmed[0])
    summary = f"{heading} · {len(confirmed)} {noun}" if heading else f"{len(confirmed)} {noun}"
    if unconfirmed_count:
        summary += f" · {unconfirmed_count} unconfirmed"
    return summary


def _tier_heading(rec: ModelRecommendation) -> str:
    try:
        return TIER_HEADINGS[RecommendationTier(rec.tier)].title()
    except ValueError:
        return ""


def _tier_class(rec: ModelRecommendation) -> str:
    try:
        return f"tier-{RecommendationTier(rec.tier).value.replace('_', '-')}"
    except ValueError:
        return "text-muted-tight"


def _evidence_for_recommendation(
    evidence: EvidenceIndex,
    rec: ModelRecommendation,
) -> PlanEvidence | None:
    """The evidence line for a recommendation's default execution plan."""
    from jaull.application.recommendation.execution_plans import execution_plan_for_recommendation

    try:
        plan = execution_plan_for_recommendation(rec)
    except ValueError:
        return None
    return evidence.for_plan(plan)


def _quality_plan(rec: ModelRecommendation) -> ExecutionPlan | None:
    from jaull.application.recommendation.execution_plans import execution_plan_for_recommendation

    try:
        plan = execution_plan_for_recommendation(rec)
    except ValueError:
        return None
    return (
        plan if is_gguf_plan(plan)
        else None
    )


def _alternative_quality(
    evidence: EvidenceIndex, rec: ModelRecommendation, known: tuple[ExecutionPlan, ...],
) -> list[tuple[ExecutionPlan, PlanEvidence]]:
    """Exact-byte evidence for other known paths, never evidence for the primary."""
    from jaull.application.recommendation.execution_plans import execution_plan_for_recommendation

    try:
        primary = execution_plan_for_recommendation(rec)
    except ValueError:
        return []
    seen = {primary.artifact.sha256} if is_gguf_plan(primary) else set()
    found: list[tuple[ExecutionPlan, PlanEvidence]] = []
    for plan in (*rec.alternative_plans, *known):
        if model_identity_key(plan.model_identity) != model_identity_key(primary.model_identity):
            continue
        digest = plan.artifact.sha256
        if digest in seen:
            continue
        match = evidence.for_plan(plan)
        if match.quality_records:
            seen.add(digest)
            found.append((plan, match))
    return found


def _recommendation_metadata(rec: ModelRecommendation) -> list[str]:
    estimate = rec.plan.memory_prediction if rec.plan is not None else rec.evaluated.memory_estimate
    config = (
        estimate.inference_configuration if estimate is not None
        else rec.evaluated.selected_configuration
    )
    runtime = (
        rec.plan.runtime if rec.plan is not None
        else estimate.runtime_recommendation if estimate is not None else None
    )

    values: list[str] = []
    if config is not None and config.quantization:
        values.append(config.quantization)
    if runtime is not None:
        values.append(runtime.runtime.value)
    if config is not None and config.context_length:
        values.append(f"ctx {config.context_length}")
    if estimate is not None and estimate.total_bytes is not None:
        values.append(format_gib(estimate.total_bytes))
    return values


def _execution_path_detail_rows(rec: ModelRecommendation) -> list[tuple[str, str]]:
    from jaull.application.recommendation.execution_plans import execution_plan_for_recommendation

    try:
        plan = execution_plan_for_recommendation(rec)
    except ValueError:
        return [("Current artifact", "no executable runtime recommendation")]

    runtime = plan.runtime.runtime.value
    backend = plan_backend(plan)
    readiness = (
        plan.execution_readiness.status.value
        if plan.execution_readiness is not None
        else "preflight not checked"
    )
    rows = [
        ("Primary execution plan", f"{plan.artifact.label} · {runtime} · {backend} · {readiness}"),
        ("Model identity", plan.model_identity.model_name),
        ("Identity confidence", plan.model_identity.confidence.value),
        ("Identity match", plan.artifact.identity_match.value),
        ("Repository", plan.artifact.repo_id),
    ]
    for index, alternative in enumerate(rec.alternative_plans, start=1):
        alt_runtime = alternative.runtime.runtime.value
        alt_backend = plan_backend(alternative)
        alt_readiness = (
            alternative.execution_readiness.status.value
            if alternative.execution_readiness is not None
            else "preflight not checked"
        )
        rows.append(
            (
                f"Alternative execution plan {index}",
                f"{alternative.artifact.label} · {alt_runtime} · {alt_backend} · {alt_readiness}",
            )
        )
    if plan.artifact.filename:
        rows.append(("Filename", plan.artifact.filename))
    if plan.artifact.quantization:
        rows.append(("Quantization", plan.artifact.quantization))
    if plan.artifact.precision:
        rows.append(("Precision", plan.artifact.precision))
    if rec.related_repositories:
        rows.append(("Related repositories", ", ".join(rec.related_repositories)))
    return rows


def _configuration_label(rec: ModelRecommendation) -> str:
    from jaull.application.recommendation.execution_plans import execution_plan_for_recommendation

    try:
        artifact = execution_plan_for_recommendation(rec).artifact
        return artifact.quantization or artifact.precision or artifact.format.value
    except ValueError:
        pass
    config = rec.evaluated.selected_configuration
    if config is None:
        return "unknown"
    return config.quantization or (config.precision.value if config.precision else "default")


def _memory_label(rec: ModelRecommendation) -> str:
    estimate = (
        rec.plan.memory_prediction
        if rec.plan is not None and rec.plan.memory_prediction is not None
        else rec.evaluated.memory_estimate
    )
    if estimate is None:
        return "unknown"
    if estimate.assessment.physical_bytes is not None:
        return f"{format_gib(estimate.physical_bytes)} consumption"
    return format_gib(estimate.total_bytes)


def _status_label(rec: ModelRecommendation) -> str:
    if rec.displayed_status is CompatibilityStatus.MEMORY_PRESSURE:
        return "Experimental RAM pressure"
    return rec.displayed_status.value.replace("_", " ").capitalize()


def _runtime_action_reason(rec: ModelRecommendation) -> str | None:
    estimate = (
        rec.plan.memory_prediction
        if rec.plan is not None and rec.plan.memory_prediction is not None
        else rec.evaluated.memory_estimate
    )
    if estimate is None:
        return "No memory estimate is available for this recommendation."
    runtime = rec.plan.runtime if rec.plan is not None else estimate.runtime_recommendation
    if runtime is None:
        return "No executable runtime recommendation is available."
    from jaull.domain.runtime import RuntimeName

    if runtime.runtime not in {
        RuntimeName.LLAMA_CPP,
        RuntimeName.TRANSFORMERS,
    }:
        return f"Runtime '{runtime.runtime.value}' is not executable from this screen."
    if rec.plan is not None:
        from jaull.presentation.plan_labels import runtime_block_reason

        return runtime_block_reason(rec.plan)
    return None


def _can_validate(rec: ModelRecommendation) -> bool:
    return _runtime_action_reason(rec) is None


# Green comfortable, amber tight, red insufficient — the same reading the rest
# of the app gives these words.
_FIT_CLASSES = {
    "comfortable": "fit-good",
    "compatible": "fit-good",
    "tight": "fit-warn",
    "memory_pressure": "fit-warn",
    "offloading_required": "fit-warn",
    "insufficient": "fit-bad",
}


def _fit_class(rec: ModelRecommendation) -> str:
    return _FIT_CLASSES.get(rec.displayed_status.value, "fit-unknown")


def _breakdown_rows(estimate: object) -> list[tuple[str, str]]:
    from jaull.domain.estimation import MemoryEstimate

    assert isinstance(estimate, MemoryEstimate)
    rows = [
        ("Weights", format_gib(estimate.weights.component.bytes)),
        ("KV cache", format_gib(estimate.kv_cache.component.bytes)),
        ("Runtime overhead", format_gib(estimate.runtime_overhead.component.bytes)),
        (estimate.device_reserve.name, format_gib(estimate.device_reserve.bytes)),
    ]
    if estimate.safety_margin is not None:
        rows.append(("Safety margin", format_gib(estimate.safety_margin.bytes)))
    for component in estimate.runtime_overhead.components:
        rows.append((component.name, format_gib(component.bytes)))
    if estimate.assessment.physical_bytes is not None:
        rows.append(("Estimated consumption", format_gib(estimate.physical_bytes)))
        rows.append(("Reserve shortfall", format_gib(estimate.assessment.reserve_shortfall_bytes)))
    rows.append((
        "Budget including reserve" if estimate.assessment.physical_bytes is not None
        else "Estimated total", format_gib(estimate.total_bytes),
    ))
    rows.append(("Available VRAM", format_gib(estimate.assessment.available_vram_bytes)))
    rows.append(("Available RAM", format_gib(estimate.assessment.available_ram_bytes)))
    return rows


def _equivalent_cli_for(primary: ModelRecommendation) -> str:
    from jaull.domain.runtime import RuntimeName

    estimate = primary.evaluated.memory_estimate
    if estimate is not None and estimate.runtime_recommendation is not None:
        runtime = estimate.runtime_recommendation
        if runtime.runtime is not RuntimeName.UNKNOWN and runtime.command_preview:
            return runtime.command_preview

    config = primary.evaluated.selected_configuration
    if config is None:
        return f"jaull inspect {primary.repo_id}"
    parts = ["jaull estimate", primary.repo_id]
    if config.quantization:
        parts.append(f"--quantization {config.quantization}")
    if config.precision:
        parts.append(f"--dtype {config.precision.value}")
    parts.append(f"--context {config.context_length}")
    return " ".join(parts)


def _bytes(value: int | None) -> str:
    if value is None:
        return "unavailable"
    gib = value / 1024**3
    if gib >= 1:
        return f"{gib:.2f} GiB"
    return f"{value / 1024**2:.1f} MiB"


def _metric_label(kind: BenchmarkMeasurementKind, tokens: int) -> str:
    prefix = "Prompt" if kind is BenchmarkMeasurementKind.PREFILL else "Generation"
    return f"{prefix} {tokens}"


__all__ = [
    "ExecutionPathBenchmarkCompareScreen",
    "ExecutionPathsScreen",
    "ExportReportModal",
    "RecommendationCompareScreen",
    "RecommendationDetailsScreen",
    "RecommendationResultsScreen",
    "export_report",
]
