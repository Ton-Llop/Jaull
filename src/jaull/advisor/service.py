"""Facade over hardware, HF, estimator and diagnostics services.

Every CLI subcommand and every TUI screen goes through an ``AdvisorService``
instance so the wiring is defined in exactly one place. ``AdvisorService`` does
not add logic — it only delegates — but by centralising the composition it
lets tests inject fakes without monkeypatching import paths and it keeps
front-end modules free of ``HfClient()``/``detect_hardware`` construction.
"""

from __future__ import annotations

import logging
import re
import shutil
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from hashlib import file_digest
from pathlib import Path
from typing import TYPE_CHECKING, Any

from jaull.application.execution import (
    ExecutionOverrides,
    ExecutionPlanningError,
    RuntimeMissingError,
    plan_execution,
    plan_launch,
)
from jaull.artifacts.ports import ArtifactHistoryProtocol
from jaull.artifacts.service import ArtifactService
from jaull.artifacts.storage import ArtifactStorage, LocalModelFile
from jaull.bootstrap.container import (
    DetectHardwareFn,
    EstimateMemoryFn,
    InspectModelFn,
    ServiceContainer,
)
from jaull.diagnostics.service import collect_diagnostics as _default_diagnostics
from jaull.domain.artifacts import ModelArtifact
from jaull.domain.benchmarks import (
    BenchmarkEnvironment,
    BenchmarkRecord,
    BenchmarkRequest,
    BenchmarkRunResult,
    LlamaBenchCapability,
)
from jaull.domain.candidates import ModelCandidate
from jaull.domain.cases import (
    CaseValidationResult,
    EvidenceFileReference,
    ExperimentalCaseManifest,
)
from jaull.domain.estimation import EstimationConfidence, MemoryEstimate
from jaull.domain.execution import ExecutionObservation, InferenceResult
from jaull.domain.execution_plans import (
    ArtifactVariant,
    ArtifactVariantFormat,
    ExecutionPlan,
    ModelIdentity,
    PreparedExecutionPlan,
    logical_model_repo_key,
)
from jaull.domain.experiments import (
    EXPERIMENT_COMPARISON_ENGINE_VERSION,
    EXPERIMENT_PREDICTION_ENGINE_VERSION,
    ExperimentBackendTrace,
    ExperimentEnvironment,
    ExperimentIdentity,
    ExperimentPredictionInput,
    ExperimentRecord,
    ExperimentReevaluationResult,
    ExperimentRequest,
    ExperimentRunResult,
    ExperimentWorkload,
)
from jaull.domain.hardware import (
    AcceleratorType,
    BackendAvailability,
    ComputeBackend,
    HardwareProfile,
)
from jaull.domain.inference import InferenceConfiguration, TargetDevice, WeightPrecision
from jaull.domain.model import DiagnosticResult, ModelAnalysis
from jaull.domain.requirements import UserAnswers
from jaull.domain.runtime import (
    ExecutionReadiness,
    ExecutionReadinessReason,
    ExecutionReadinessStatus,
    LlamaCppRuntimeCapability,
    PyTorchRuntimeCapability,
    RuntimeBackendSelection,
    RuntimeBackendSelectionReason,
    RuntimeCapability,
    RuntimeFlag,
    RuntimeFlagSource,
    RuntimeName,
    RuntimeRecommendation,
)
from jaull.estimator.context_fit import ContextSweep, native_context, sweep_context
from jaull.huggingface.artifact_resolver import HuggingFaceArtifactResolver
from jaull.huggingface.client import HfClientProtocol
from jaull.metadata.range_reader import HttpRangeClient
from jaull.ports.cache import ModelAnalysisCacheProtocol
from jaull.recommendation.engine_v2 import PlanRankingContext
from jaull.workflow.download_progress import DownloadProgressReporter
from jaull.workflow.progress import ProgressCallback
from jaull.workflow.state import RecommendationWorkflowState

if TYPE_CHECKING:
    from collections.abc import Sequence

    from jaull.advisor.quality import QualityReadiness
    from jaull.advisor.quality_candidates import (
        QualityCandidate,
        QualityCandidateOutcome,
        QualityCandidateSelection,
    )
    from jaull.application.serving import ContextLimit
    from jaull.application.serving.models import (
        FoundLlamaServer,
        ServerPlan,
        ServerShare,
        ServerStart,
    )
    from jaull.benchmarks.matrix import (
        BenchmarkMatrixRequest,
        BenchmarkMatrixResult,
        BenchmarkMatrixRunner,
    )
    from jaull.benchmarks.storage import BenchmarkStore
    from jaull.cases.storage import CaseStore
    from jaull.domain.recommendation import ExternalEvaluationEvidence
    from jaull.domain.requirements import UserRequirements
    from jaull.domain.runtime import LlamaCppInstallation, PyTorchInstallation
    from jaull.evaluation.benchmark_comparison import BenchmarkComparison
    from jaull.evaluation.quality_records import QualityEvidence
    from jaull.evaluation.quality_storage import QualityEvidenceStore
    from jaull.execution.ports import ExecutionBackendProtocol
    from jaull.execution.server_certificate import ServerCertificate
    from jaull.execution.server_monitor import ServerMonitor
    from jaull.execution.server_process import (
        ServerProcessManager,
        ServerState,
        ServerStatus,
    )
    from jaull.experiments.runner import ExperimentRunner
    from jaull.experiments.storage import ExperimentStore
    from jaull.recommendation.capability_catalog import CatalogReadResult
    from jaull.recommendation.models import ModelRecommendation
    from jaull.recommendation.shadow import ShadowReport
    from jaull.runtime.llama_bench_runner import LlamaBenchRunner
    from jaull.runtime.llama_cpp_runner import LlamaCppRunner
    from jaull.runtime.llama_cpp_updates import BuildRelease
    from jaull.runtime.locator import RuntimeLocator
    from jaull.runtime.quality_eval_runner import QualityProfile, QualityRunRequest
    from jaull.runtime.transformers_benchmark_runner import TransformersBenchmarkRunner
    from jaull.runtime.transformers_runner import TransformersRunner

DiagnosticsFn = Callable[[], list[DiagnosticResult]]
CancelCheck = Callable[[], bool]
logger = logging.getLogger(__name__)



def _quality_runs_root() -> Path:
    from jaull.paths import user_data_dir

    return user_data_dir("quality-runs")


@dataclass(frozen=True)
class AdvisorService:
    """Application-layer facade used by CLI and TUI.

    All fields are DI'd: tests build an ``AdvisorService`` with fakes and never
    touch the network. Production callers use :meth:`default` which wires the
    real services.
    """

    services: ServiceContainer
    collect_diagnostics: DiagnosticsFn = field(default=_default_diagnostics)
    artifacts: ArtifactService | None = field(default=None)
    llama_cpp_runner: LlamaCppRunner | None = field(default=None)
    transformers_runner: TransformersRunner | None = field(default=None)
    experiment_runner: ExperimentRunner | None = field(default=None)
    experiment_store: ExperimentStore | None = field(default=None)
    llama_bench_runner: LlamaBenchRunner | None = field(default=None)
    transformers_benchmark_runner: TransformersBenchmarkRunner | None = field(default=None)
    benchmark_matrix_runner: BenchmarkMatrixRunner | None = field(default=None)
    benchmark_store: BenchmarkStore | None = field(default=None)
    quality_store: QualityEvidenceStore | None = field(default=None)
    _catalog_result: CatalogReadResult | None = field(
        default=None, init=False, repr=False, compare=False
    )
    case_store: CaseStore | None = field(default=None)
    llama_cli_path: str | Path | None = field(default=None)
    llama_cli_timeout_seconds: float = field(default=300.0)
    transformers_timeout_seconds: float = field(default=900.0)
    python_executable: str | Path | None = field(default=None)
    pytorch_probe_timeout_seconds: float = field(default=45.0)
    llama_bench_path: str | Path | None = field(default=None)
    llama_bench_timeout_seconds: float = field(default=900.0)
    runtime_locator: RuntimeLocator | None = field(default=None)
    llama_cpp_installation: LlamaCppInstallation | None = field(default=None)
    pytorch_installation: PyTorchInstallation | None = field(default=None)
    _pytorch_capability_cache: PyTorchRuntimeCapability | None = field(
        default=None, init=False, repr=False, compare=False
    )

    # ------------------------------------------------------------------
    # Simple pass-throughs — kept as methods so tests can spy on them and
    # so the front-ends never need to know about ServiceContainer.
    # ------------------------------------------------------------------
    def scan_hardware(
        self, on_progress: ProgressCallback | None = None
    ) -> HardwareProfile:
        if on_progress is None:
            return self.services.detect_hardware()
        # Delegate to the orchestrator's progress-aware helper: it wires the
        # per-probe callback into ``detect_hardware`` and reports each step as
        # its NVML/psutil call returns.
        from jaull.workflow import orchestrator

        return orchestrator.scan_hardware(self.services, on_progress=on_progress)

    def diagnostics(self) -> list[DiagnosticResult]:
        if self.collect_diagnostics is _default_diagnostics:
            return _default_diagnostics(runtime_locator=self._runtime_locator())
        return self.collect_diagnostics()

    def inspect_model(self, repo_id: str, *, refresh: bool = False) -> ModelAnalysis:
        candidate = ModelCandidate(repo_id=repo_id)
        cached = None if refresh else self._cached_model_analysis(candidate)
        if cached is not None:
            return cached
        analysis = self._inspect_model_live(repo_id)
        self._store_model_analysis(candidate, analysis)
        return analysis

    def estimate_model(
        self,
        analysis: ModelAnalysis,
        hardware: HardwareProfile,
        inference_cfg: InferenceConfiguration,
        *,
        resolve_base_model: bool = True,
        recommend_runtime: bool = True,
        range_client: HttpRangeClient | None = None,
    ) -> MemoryEstimate:
        effective_range = range_client
        if effective_range is None and resolve_base_model:
            effective_range = self._make_range_client()
        return self.services.estimate_memory(
            analysis=analysis,
            hardware=hardware,
            inference_cfg=inference_cfg,
            client=self.services.hf_client,
            resolve_base_model=resolve_base_model,
            range_client=effective_range,
            recommend_runtime=recommend_runtime,
        )

    def sweep_context_for_model(
        self,
        analysis: ModelAnalysis,
        hardware: HardwareProfile,
        inference_cfg: InferenceConfiguration,
        *,
        native_limit: int | None = None,
        resolve_base_model: bool = True,
    ) -> ContextSweep:
        """The memory a model needs at each context, and the largest one that still fits.

        One range client serves the whole sweep, so the GGUF header connection is not rebuilt for
        every context. Each rung is estimated by :meth:`estimate_model`, which stays the only
        authority on what fits.
        """
        range_client = self._make_range_client() if resolve_base_model else None

        from jaull.domain.enums import RepositoryType
        from jaull.estimator.gguf_selection import select_variant
        from jaull.metadata import service as metadata_service
        from jaull.reporting.estimation import estimate_to_json_dict

        original = analysis
        provenance: dict[str, Any] = {
            "hardware": hardware.model_dump(mode="json"),
            "configuration": inference_cfg.model_dump(mode="json"),
            "margin_explicit": inference_cfg.safety_margin_percent is not None,
            "estimator_policy": "gguf-headroom-v1-layer-kv-v1",
        }
        if analysis.classification.primary_type is RepositoryType.GGUF:
            choice = select_variant(
                analysis.classification.gguf_variants, inference_cfg.quantization,
            )
            provenance["artifact"] = choice.variant.model_dump(mode="json")
            provenance["artifact"]["sha256"] = choice.variant.sha256
            provenance["artifact"]["revision"] = None
            provenance["artifact"]["identity_note"] = (
                "Inspection snapshot; immutable revision was not resolved. "
                "File digests, when available, identify the inspected weights."
            )
            inference_cfg = inference_cfg.model_copy(update={
                "quantization": choice.variant.quantization,
            })
            if resolve_base_model:
                enriched = metadata_service.enrich(
                    analysis, choice.variant, self.services.hf_client, range_client=range_client,
                )
                provenance["enrichment"] = enriched.model_dump(mode="json")
                if enriched.enriched_config is not None:
                    analysis = analysis.model_copy(update={
                        "config": enriched.enriched_config.config,
                        "warnings": [*analysis.warnings, *enriched.warnings],
                    })

        def estimate_at(
            model: ModelAnalysis, config: InferenceConfiguration
        ) -> MemoryEstimate:
            estimate = self.estimate_model(
                model,
                hardware,
                config,
                resolve_base_model=False,
                recommend_runtime=False,
                range_client=range_client,
            )
            if "estimate_snapshot" not in provenance:
                provenance["estimate_snapshot"] = estimate_to_json_dict(estimate)
            return estimate

        declared = native_context(analysis)
        limit = (
            min(native_limit, declared) if native_limit and declared else native_limit or declared
        )
        result = sweep_context(analysis, inference_cfg, estimate_at, native_limit=limit)
        provenance["effective_configuration"] = inference_cfg.model_dump(mode="json")
        provenance["repository"] = original.repo.model_dump(mode="json")
        return replace(result, provenance=provenance)

    def recommend(
        self,
        answers: UserAnswers,
        *,
        hardware: HardwareProfile | None = None,
        on_progress: ProgressCallback | None = None,
        is_cancelled: CancelCheck | None = None,
    ) -> RecommendationWorkflowState:
        # Local import: the orchestrator imports discovery + recommendation,
        # which we don't want to drag in just because someone constructs an
        # ``AdvisorService`` for a CLI subcommand that never runs the guided
        # flow.
        from jaull.workflow import orchestrator

        hw = hardware or self.scan_hardware()
        plan_context = self._plan_ranking_context(hw)
        return orchestrator.run_workflow(
            answers=answers,
            hardware=hw,
            services=self.services,
            on_progress=on_progress,
            is_cancelled=is_cancelled,
            plan_context=plan_context,
        )

    def _plan_ranking_context(self, hardware: HardwareProfile) -> PlanRankingContext:
        backend_selection = self._plan_backend_selection(hardware)
        return PlanRankingContext(
            hardware=hardware,
            backend_selection=backend_selection,
            readiness_by_runtime=self._plan_runtime_readiness(
                hardware=hardware,
                selection=backend_selection,
            ),
            benchmark_records=self._stored_benchmark_records(),
            external_evaluations=self._published_evaluations(),
            experiment_records=self._stored_experiment_records(),
            quality_records=self._stored_quality_records(),
        )

    def _stored_quality_records(self) -> list[dict[str, Any]]:
        try:
            return self._quality_store().records()
        except OSError:
            logger.debug("Could not read local quality records.", exc_info=True)
            return []

    def _plan_backend_selection(
        self,
        hardware: HardwareProfile,
    ) -> RuntimeBackendSelection | None:
        try:
            return self.select_runtime_backend(hardware)
        except Exception:
            logger.debug(
                "Could not select a backend for recommendation plan ranking.",
                exc_info=True,
            )
            return None

    def _plan_runtime_readiness(
        self,
        *,
        hardware: HardwareProfile,
        selection: RuntimeBackendSelection | None,
    ) -> dict[RuntimeName, ExecutionReadiness] | None:
        if selection is None:
            return None
        readiness: dict[RuntimeName, ExecutionReadiness] = {}
        try:
            readiness[RuntimeName.LLAMA_CPP] = self.evaluate_execution_readiness(
                selection=selection,
                hardware=hardware,
            )
        except Exception:
            logger.debug(
                "Could not evaluate llama.cpp readiness for recommendation ranking.",
                exc_info=True,
            )
        try:
            readiness[RuntimeName.TRANSFORMERS] = (
                self.evaluate_pytorch_execution_readiness(
                    selection=selection,
                    hardware=hardware,
                )
            )
        except Exception:
            logger.debug(
                "Could not evaluate PyTorch readiness for recommendation ranking.",
                exc_info=True,
            )
        return readiness or None

    def _published_evaluations(self) -> Sequence[ExternalEvaluationEvidence]:
        """The shipped catalogue, refreshed at each recommendation request.

        These are publisher-reported results about a model, never a measurement
        of the artifact a plan would run, and never a score. `assess_plan`
        attaches each one only to the plan whose model it names; a missing or
        unreadable catalogue costs the ranking nothing.
        """
        result = self.capability_catalog(refresh=True)
        return (
            result.catalog.evaluations
            if result.status == "loaded" and result.catalog is not None else ()
        )

    def capability_catalog(self, *, refresh: bool = False) -> CatalogReadResult:
        """Cached diagnostic data, retaining version, digest and read failures."""
        cached = self._catalog_result
        if cached is not None and not refresh:
            return cached
        from jaull.recommendation.capability_catalog import (
            default_catalog_path,
            load_capability_catalog,
        )

        result = load_capability_catalog(default_catalog_path())
        if result.diagnostic is not None:
            logger.debug("Capability catalog unavailable: %s", result.diagnostic)
        object.__setattr__(self, "_catalog_result", result)
        return result

    def _stored_benchmark_records(self) -> list[BenchmarkRecord]:
        try:
            benchmark_ids = self.list_benchmark_ids()
        except Exception:
            logger.debug("Could not list local benchmark evidence.", exc_info=True)
            return []
        records: list[BenchmarkRecord] = []
        for benchmark_id in benchmark_ids:
            try:
                records.append(self.load_benchmark_record(benchmark_id))
            except Exception:
                logger.debug(
                    "Ignoring unreadable local benchmark evidence %s.",
                    benchmark_id,
                    exc_info=True,
                )
        return records

    def _stored_experiment_records(self) -> list[ExperimentRecord]:
        try:
            experiment_ids = self.list_experiment_ids()
        except Exception:
            logger.debug("Could not list local experiment evidence.", exc_info=True)
            return []
        records: list[ExperimentRecord] = []
        for experiment_id in experiment_ids:
            try:
                records.append(self.load_experiment_record(experiment_id))
            except Exception:
                logger.debug(
                    "Ignoring unreadable local experiment evidence %s.",
                    experiment_id,
                    exc_info=True,
                )
        return records

    # ------------------------------------------------------------------
    # Artifact resolution / download / verification
    # ------------------------------------------------------------------
    def resolve_artifact(
        self,
        repo_id: str,
        quantization: str | None = None,
        revision: str | None = None,
    ) -> ModelArtifact:
        return self._artifacts().resolve(repo_id, quantization, revision)

    def download_artifact(
        self,
        artifact: ModelArtifact,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> ModelArtifact:
        """Download the artifact; `on_progress(bytes_done, bytes_total)` reports as it arrives."""
        return self._artifacts().download(artifact, on_progress)

    def verify_artifact(
        self,
        artifact: ModelArtifact,
        *,
        full: bool = False,
    ) -> ModelArtifact:
        return self._artifacts().verify(artifact, full=full)

    def run_artifact(
        self,
        *,
        artifact: ModelArtifact,
        prompt: str,
        runtime: RuntimeRecommendation | None = None,
    ) -> InferenceResult:
        if runtime is not None and runtime.runtime is RuntimeName.TRANSFORMERS:
            return self._transformers_runner().run(
                artifact=artifact,
                prompt=prompt,
                runtime=runtime,
            )
        return self._llama_cpp_runner().run(
            artifact=artifact,
            prompt=prompt,
            runtime=runtime,
        )

    def select_runtime_backend(
        self,
        hardware: HardwareProfile | None = None,
    ) -> RuntimeBackendSelection:
        from jaull.runtime.backend_selection import select_runtime_backend

        return select_runtime_backend(hardware or self.scan_hardware())

    def install_llama_cpp(
        self, backend: ComputeBackend, *, latest: bool = False,
    ) -> LlamaCppInstallation:
        """Install the pinned official llama.cpp build for this machine and ``backend``.

        ``latest`` installs the newest upstream build instead, verified with the
        SHA-256 GitHub publishes; Jaull has not validated it.
        """
        import httpx

        from jaull.runtime import policies as runtime_policies
        from jaull.runtime.llama_cpp_install import (
            LlamaCppInstallError,
            install_llama_cpp,
            managed_root,
        )
        from jaull.runtime.llama_cpp_release import current_platform, package_for
        from jaull.runtime.llama_cpp_updates import package_from_release

        os_name, arch = current_platform()
        timeout = httpx.Timeout(
            runtime_policies.LLAMA_CPP_DOWNLOAD_CONNECT_TIMEOUT_SECONDS,
            read=runtime_policies.LLAMA_CPP_DOWNLOAD_READ_TIMEOUT_SECONDS,
        )
        if latest:
            newest = self._newest_llama_cpp_build(ttl_seconds=0)
            if newest is None:
                raise LlamaCppInstallError("Could not read the newest llama.cpp build from GitHub.")
            package = package_from_release(newest, os_name, arch, backend)
        else:
            package = package_for(os_name, arch, backend)
        with httpx.Client(timeout=timeout) as client:
            return install_llama_cpp(package, root=managed_root(), client=client)

    def llama_cpp_update_notice(self) -> str | None:
        """A note when the pinned llama.cpp build is much older than upstream's newest."""
        from jaull.runtime.llama_cpp_updates import update_notice

        return update_notice(self._newest_llama_cpp_build())

    def _newest_llama_cpp_build(self, *, ttl_seconds: float | None = None) -> BuildRelease | None:
        from datetime import UTC, datetime

        import httpx

        from jaull.paths import user_cache_dir
        from jaull.runtime import policies as runtime_policies
        from jaull.runtime.llama_cpp_updates import fetch_newest_build

        policy = runtime_policies
        ttl = policy.LLAMA_CPP_UPDATE_CHECK_TTL_SECONDS if ttl_seconds is None else ttl_seconds
        with httpx.Client(timeout=policy.LLAMA_CPP_UPDATE_CHECK_TIMEOUT_SECONDS) as client:
            return fetch_newest_build(
                client,
                cache_path=user_cache_dir("runtimes", "llama.cpp-releases.json"),
                now=datetime.now(UTC),
                ttl_seconds=ttl,
            )

    def plan_server(
        self,
        *,
        repo_id: str,
        artifact: ModelArtifact,
        users: int,
        context_per_user: int,
        backend: ComputeBackend | None = None,
        llama_server_path: Path | None = None,
        shared_context: bool = False,
        sleep_idle_seconds: int | None = None,
        load_mode: str | None = None,
    ) -> ServerPlan:
        """Size a llama-server for ``users`` and find the binary. Composes; no policy here."""
        from jaull.application.serving import (
            context_limit,
            fully_on_gpu,
            model_ram_bytes,
            prompt_cache_bytes,
            size_server,
        )
        from jaull.application.serving import load_mode as load_mode_policy
        from jaull.application.serving import sleep_idle_seconds as idle_sleep_policy
        from jaull.application.serving.models import ServerPlan
        from jaull.execution.server_process import running_in_wsl
        from jaull.runtime.llama_cpp_install import managed_installation_for, managed_root
        from jaull.runtime.llama_cpp_release import current_platform
        from jaull.runtime.llama_server import server_binary_for

        inputs = self._server_sizing_inputs(repo_id, artifact.quantization, backend)
        hardware, selection, base = inputs.hardware, inputs.selection, inputs.base
        cpu = selection.selected_backend is ComputeBackend.CPU
        limit = context_limit(users=users, base=base, estimate_for=inputs.quick_estimate,
                              native_limit=inputs.native)
        sizing = size_server(
            users=users,
            context_per_user=context_per_user,
            base=base,
            estimate_for=inputs.estimate,
            shared_context=shared_context,
            native_limit=inputs.native,
        )
        binary = llama_server_path
        build: str | None = None
        if binary is None:
            managed = managed_installation_for(
                managed_root(), *current_platform(), selection.selected_backend,
            )
            if managed is not None:
                binary = server_binary_for(managed)
                build = managed.version_text
            else:
                installation, ready = self._found_llama_cpp_for(selection)
                if installation is not None and not ready:
                    raise RuntimeMissingError(
                        f"The llama-server found on this PC ({server_binary_for(installation)}) "
                        f"does not run {selection.selected_backend.value}. "
                        "Install the pinned build with "
                        f"`jaull runtime install --backend {selection.selected_backend.value}`, "
                        "or choose another backend.",
                        backend=selection.selected_backend.value,
                    )
                binary = server_binary_for(installation) if installation else None
                build = installation.version_text if installation else None
        if binary is None:
            raise RuntimeMissingError(
                "llama-server was not found. Install it with "
                f"`jaull runtime install --backend {selection.selected_backend.value}`.",
                backend=selection.selected_backend.value,
            )
        readiness = self._server_readiness(binary, selection)
        server_sha256 = _server_binary_sha256(binary)
        launch = self.plan_launch(
            runtime=RuntimeName.LLAMA_CPP, estimate=sizing.estimate, hardware=hardware,
            local_artifact=artifact, backend_selection=selection,
            runtime_capability=readiness.runtime_capability, execution_readiness=readiness,
            overrides=ExecutionOverrides(n_gpu_layers=0) if cpu else None,
        )
        return ServerPlan(
            artifact=artifact,
            alias=repo_id.split("/")[-1],
            backend=selection.selected_backend,
            sizing=sizing,
            launch=launch,
            server_binary=binary,
            backend_selection=selection,
            server_sha256=server_sha256,
            context_limit=limit,
            build=build,
            prompt_cache_bytes=prompt_cache_bytes(
                ram_total=hardware.memory.total_bytes,
                ram_available=hardware.memory.available_bytes,
                model_ram=model_ram_bytes(sizing.estimate),
            ),
            ram_available_bytes=hardware.memory.available_bytes,
            sleep_idle_seconds=idle_sleep_policy(
                accelerator=selection.selected_accelerator,
                backend=selection.selected_backend,
                requested=sleep_idle_seconds,
                wsl=running_in_wsl(),
            ),
            load_mode=load_mode_policy(
                backend=selection.selected_backend,
                windows=current_platform()[0] == "windows",
                resident=fully_on_gpu(sizing.estimate),
                requested=load_mode,
            ),
        )

    def server_context_limit(
        self,
        repo_id: str,
        *,
        quantization: str | None,
        users: int,
        backend: ComputeBackend | None = None,
    ) -> ContextLimit:
        """Largest context per person this machine can serve for a model, before any download."""
        from jaull.application.serving import context_limit

        inputs = self._server_sizing_inputs(repo_id, quantization, backend)
        return context_limit(users=users, base=inputs.base, estimate_for=inputs.quick_estimate,
                             native_limit=inputs.native)

    def _server_sizing_inputs(
        self, repo_id: str, quantization: str | None, backend: ComputeBackend | None,
    ) -> _ServerSizingInputs:
        from jaull.domain.enums import RepositoryType
        from jaull.estimator.gguf_selection import select_variant
        from jaull.metadata import service as metadata_service

        hardware = self.scan_hardware()
        selection = self.select_runtime_backend(hardware)
        if backend is not None:
            selection = _selection_for_requested_backend(selection, backend)
        analysis = self.inspect_model(repo_id)
        range_client = self._make_range_client()
        if analysis.classification.primary_type is RepositoryType.GGUF:
            # The GGUF header carries the declared context; the same enrichment as the
            # context sweep, done once so the searches below need no network.
            choice = select_variant(analysis.classification.gguf_variants, quantization)
            enriched = metadata_service.enrich(
                analysis, choice.variant, self.services.hf_client, range_client=range_client,
            )
            if enriched.enriched_config is not None:
                analysis = analysis.model_copy(update={"config": enriched.enriched_config.config})
        cpu = selection.selected_backend is ComputeBackend.CPU
        base = InferenceConfiguration(
            context_length=1,
            quantization=quantization,
            target_device=TargetDevice.CPU if cpu else TargetDevice.AUTO,
        )

        def estimate(config: InferenceConfiguration) -> MemoryEstimate:
            return self.estimate_model(analysis, hardware, config, range_client=range_client)

        def quick_estimate(config: InferenceConfiguration) -> MemoryEstimate:
            return self.estimate_model(
                analysis, hardware, config, resolve_base_model=False,
                recommend_runtime=False, range_client=range_client,
            )

        return _ServerSizingInputs(
            hardware=hardware, selection=selection, base=base,
            native=native_context(analysis), estimate=estimate, quick_estimate=quick_estimate,
        )

    def start_server(
        self,
        plan: ServerPlan,
        *,
        lan: bool = False,
        port: int | None = None,
        tls_cert: Path | None = None,
        tls_key: Path | None = None,
        web_ui: bool = False,
        prompt_cache: bool = True,
        opencode: bool = True,
        on_launched: Callable[[int], None] | None = None,
    ) -> ServerStart:
        """Start ``plan`` detached with the security defaults, holding the GPU lock.

        ``on_launched`` gets llama-server's pid once it runs, before it answers.
        """
        from jaull.benchmarks.busy import SERVER_START, GpuBusyError, gpu_lock
        from jaull.execution.server_process import ServerProcessError

        try:
            with gpu_lock(SERVER_START):
                return self._start_server(
                    plan, lan=lan, port=port, tls_cert=tls_cert, tls_key=tls_key, web_ui=web_ui,
                    prompt_cache=prompt_cache, opencode=opencode, on_launched=on_launched,
                )
        except GpuBusyError as exc:
            raise ServerProcessError(f"{exc} Nothing was started.") from exc

    def _start_server(
        self,
        plan: ServerPlan,
        *,
        lan: bool,
        port: int | None,
        tls_cert: Path | None,
        tls_key: Path | None,
        web_ui: bool,
        prompt_cache: bool,
        opencode: bool,
        on_launched: Callable[[int], None] | None,
    ) -> ServerStart:
        from jaull.application.serving.client_config import (
            OPENCODE_CONFIG_FILENAME,
            client_context_limit,
            opencode_config,
        )
        from jaull.application.serving.models import ServerStart
        from jaull.domain.runtime import LlamaCppBackendCapability
        from jaull.execution.opencode_install import install_opencode_config
        from jaull.execution.server_process import running_in_wsl
        from jaull.runtime import policies as runtime_policies
        from jaull.runtime.device_matching import match_runtime_device, names_agree
        from jaull.runtime.llama_cpp_release import current_platform
        from jaull.runtime.llama_server import ServerLaunch, server_argv, slots_allowed

        if _server_binary_sha256(plan.server_binary) != plan.server_sha256:
            raise ExecutionPlanningError(
                "llama-server has changed since preparation. "
                "Prepare the server again. No model was launched."
            )
        readiness = self._server_readiness(plan.server_binary, plan.backend_selection)
        if _server_binary_sha256(plan.server_binary) != plan.server_sha256:
            raise ExecutionPlanningError(
                "llama-server changed during preflight. "
                "Prepare the server again. No model was launched."
            )
        devices = [flag.value for flag in plan.launch.flags if flag.name == "--device"]
        layers = [flag.value for flag in plan.launch.flags if flag.name == "--n-gpu-layers"]
        if plan.backend is ComputeBackend.CPU:
            matches = layers == ["0"] and not devices
        else:
            capability = readiness.selected_backend_capability
            device = (match_runtime_device(plan.backend_selection, capability).device
                      if isinstance(capability, LlamaCppBackendCapability) else None)
            accelerator = plan.backend_selection.selected_accelerator
            # An unchanged index alone cannot confirm a prepared server's physical GPU.
            confirmed = (device is not None and accelerator is not None
                         and device.name is not None
                         and names_agree(device.name, accelerator.name))
            pinned = confirmed and devices == [device.runtime_id]  # type: ignore[union-attr]
            # The model placed on the CPU keeps the confirmed card pinned (an integrated GPU
            # shares the PC's RAM and is not counted as VRAM): no layer goes to it, so the
            # card only has to be the confirmed one, or none.
            on_cpu = layers == ["0"] and (not devices or pinned)
            on_gpu = pinned and len(layers) == 1 and layers[0] != "0"
            matches = on_cpu or on_gpu
        if plan.backend is not plan.backend_selection.selected_backend or not matches:
            raise ExecutionPlanningError(
                "The prepared server backend/device no longer matches the confirmed runtime. "
                "Prepare the server again. No model was launched."
            )
        manager = self._server_manager()
        slots = slots_allowed(plan.build)
        api_key_path, new_key = manager.ensure_api_key()
        policy = runtime_policies
        host = policy.LLAMA_SERVER_LAN_HOST if lan else policy.LLAMA_SERVER_LOCAL_HOST
        chosen_port = port or runtime_policies.LLAMA_SERVER_DEFAULT_PORT
        argv = server_argv(ServerLaunch(
            binary=plan.server_binary,
            model=Path(plan.artifact.local_path or plan.artifact.filename),
            parallel=plan.sizing.parallel,
            total_context=plan.sizing.total_context,
            context_per_user=plan.sizing.context_per_user,
            host=host,
            port=chosen_port,
            api_key_file=api_key_path,
            alias=plan.alias,
            launch_flags=tuple(plan.launch.flags),
            tls_cert=tls_cert,
            tls_key=tls_key,
            web_ui=web_ui,
            slots=slots,
            prompt_cache=prompt_cache,
            cache_ram_mib=(
                plan.prompt_cache_bytes // 1024**2 if plan.prompt_cache_bytes is not None
                else None
            ),
            sleep_idle_seconds=plan.sleep_idle_seconds,
            load_mode=plan.load_mode,
        ))
        os_name, _ = current_platform()
        script = manager.write_start_script(argv, windows=os_name == "windows")
        state = manager.start(
            argv, host=host, port=chosen_port, alias=plan.alias, tls=tls_cert is not None,
            total_context=plan.sizing.total_context, parallel=plan.sizing.parallel,
            context_per_user=plan.sizing.context_per_user, slots=slots, web_ui=web_ui,
            on_launched=on_launched,
        )
        lan_url, rule = self._lan_share(chosen_port, tls_cert is not None) if lan else (None, None)
        wsl = lan and running_in_wsl()
        if wsl:
            rule = None  # a Linux rule for WSL's internal network helps nobody
        key = new_key or api_key_path.read_text(encoding="utf-8").strip()
        context = client_context_limit(plan.sizing)
        client_config = manager.write_client_config(OPENCODE_CONFIG_FILENAME, opencode_config(
            base_url=f"{lan_url or state.url}/v1", api_key=key, alias=plan.alias,
            context_limit=context,
        ))
        # The opencode on this PC reaches the server on this PC's own address.
        installed = install_opencode_config(opencode_config(
            base_url=f"{state.url}/v1", api_key=key, alias=plan.alias, context_limit=context,
        )) if opencode else None
        return ServerStart(
            state=state, api_key_path=api_key_path, new_api_key=new_key,
            start_script=script, firewall_rule=rule, lan_url=lan_url, web_ui=web_ui,
            client_config=client_config, wsl=wsl, opencode=installed,
        )

    def _server_readiness(
        self, binary: Path, selection: RuntimeBackendSelection,
    ) -> ExecutionReadiness:
        from jaull.execution.host import HostExecutionBackend
        from jaull.runtime.llama_cpp_capability import (
            evaluate_execution_readiness,
            inspect_llama_cpp_runtime,
        )

        # Probe the executable we will start, not a sibling CLI or another discovered build.
        capability = inspect_llama_cpp_runtime(
            backend=HostExecutionBackend(), llama_cli_path=binary,
            timeout_seconds=self.llama_cli_timeout_seconds,
        )
        readiness = evaluate_execution_readiness(selection=selection, runtime_capability=capability)
        if readiness.status is not ExecutionReadinessStatus.READY:
            raise ExecutionPlanningError(
                f"llama-server preflight failed for {binary}: "
                f"{readiness.message or readiness.reason.value}. No model was launched."
            )
        return readiness

    def prepare_serve_artifact(
        self,
        repo_id: str,
        *,
        quantization: str | None,
        revision: str | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> ModelArtifact:
        """Resolve, download if missing, and verify the GGUF a server will load."""
        def report(message: str) -> None:
            if on_progress is not None:
                on_progress(message)

        report(f"Resolving {repo_id}" + (f" ({quantization})" if quantization else ""))
        artifact = self.resolve_artifact(repo_id, quantization=quantization, revision=revision)
        reused = artifact.is_downloaded
        if not reused:
            report(f"Downloading {artifact.filename}")
            artifact = self.download_artifact(
                artifact,
                DownloadProgressReporter(report) if on_progress is not None else None,
            )
        report(f"Verifying {artifact.filename}")
        return self.verify_artifact(artifact, full=reused)

    def gguf_quantization(self, filename: str) -> str | None:
        """The quantization a downloaded GGUF's file name declares, to resolve it again."""
        from jaull.huggingface.classifiers import gguf_quantization

        return gguf_quantization(filename)

    def managed_llama_cpp(self, backend: ComputeBackend) -> LlamaCppInstallation | None:
        """The build ``jaull runtime install`` put in place for ``backend``, if any."""
        from jaull.runtime.llama_cpp_install import managed_installation_for, managed_root
        from jaull.runtime.llama_cpp_release import current_platform

        return managed_installation_for(managed_root(), *current_platform(), backend)

    def found_llama_server(
        self, backend: ComputeBackend, selection: RuntimeBackendSelection | None = None,
    ) -> FoundLlamaServer | None:
        """The llama-server ``plan_server`` falls back to when Jaull installed none.

        Among the builds found on this PC (PATH, registry, build folders) it is the one
        best suited to ``backend``, and says whether that build really runs it.
        """
        from jaull.application.serving.models import FoundLlamaServer
        from jaull.runtime.llama_server import server_binary_for

        base = selection or self.select_runtime_backend()
        installation, ready = self._found_llama_cpp_for(
            _selection_for_requested_backend(base, backend),
        )
        if installation is None:
            return None
        binary = server_binary_for(installation)
        if binary is None:
            return None
        return FoundLlamaServer(path=binary, version=installation.version_text,
                                supports_backend=ready)

    def _found_llama_cpp_for(
        self, selection: RuntimeBackendSelection,
    ) -> tuple[LlamaCppInstallation | None, bool]:
        """The found build for serving the selected backend, and whether it runs it.

        Only builds that ship llama-server are considered, in the locator's order:
        the first one whose probe makes the backend ready wins, otherwise the first
        with a server (reported as not ready). A build with only llama-cli never
        hides a complete one found later.
        """
        from jaull.domain.runtime import RuntimeResolutionStatus
        from jaull.execution.host import HostExecutionBackend
        from jaull.runtime.llama_cpp_capability import (
            evaluate_execution_readiness,
            inspect_llama_cpp_runtime,
        )
        from jaull.runtime.llama_server import server_binary_for

        host = HostExecutionBackend()
        first: LlamaCppInstallation | None = None
        for installation in self._runtime_locator().discover_llama_cpp():
            if installation.status is not RuntimeResolutionStatus.FOUND:
                continue
            binary = server_binary_for(installation)
            if binary is None:
                continue
            first = first or installation
            capability = inspect_llama_cpp_runtime(
                backend=host, llama_cli_path=binary,
                timeout_seconds=self.llama_cli_timeout_seconds,
            )
            readiness = evaluate_execution_readiness(
                selection=selection, runtime_capability=capability,
            )
            if readiness.status is ExecutionReadinessStatus.READY:
                return installation, True
        return first, False

    def server_monitor(self) -> ServerMonitor | None:
        """A reader for the running server's live counters, or None when none is running."""
        from jaull.execution.server_monitor import ServerMonitor

        manager = self._server_manager()
        status = manager.status()
        if not status.running or status.state is None:
            return None
        return ServerMonitor(
            status.state.url, manager.api_key_path, slots=status.state.slots,
            pid=status.state.pid, sleeps="--sleep-idle-seconds" in status.state.argv,
        )

    def stop_server(self) -> bool:
        return self._server_manager().stop()

    def _lan_share(self, port: int, tls: bool) -> tuple[str | None, str | None]:
        """(URL on this PC's network address, firewall rule for it) for a shared server."""
        from jaull.application.serving.security import firewall_rule, subnet_of
        from jaull.execution.server_process import lan_ipv4
        from jaull.runtime.llama_cpp_release import current_platform

        address = lan_ipv4()
        os_name, _ = current_platform()
        subnet = subnet_of(*address) if address is not None else None
        rule = firewall_rule(os_name, port, subnet=subnet)
        url = f"{'https' if tls else 'http'}://{address[0]}:{port}" if address is not None else None
        return url, rule

    def server_share(self, state: ServerState) -> ServerShare:
        """Where other devices reach the running server ``state`` and what sharing needs."""
        from jaull.application.serving.models import ServerShare
        from jaull.execution.server_process import running_in_wsl
        from jaull.runtime import policies as runtime_policies

        wsl = False
        if state.host != runtime_policies.LLAMA_SERVER_LAN_HOST:
            base, rule, shared = state.url, None, False
        else:
            lan_url, rule = self._lan_share(state.port, state.tls)
            base, shared, wsl = lan_url or state.url, True, running_in_wsl()
            rule = None if wsl else rule
        return ServerShare(base_url=base, chat_url=f"{base}/" if state.web_ui else None,
                           shared=shared, firewall_rule=rule, wsl=wsl)

    def server_api_key(self) -> str | None:
        """The running server's API key, for a person to copy; None when it is not stored."""
        return self._server_manager().read_api_key()

    def server_opencode_config(self) -> str | None:
        """The opencode.json written at start (it holds the API key); None when missing."""
        from jaull.application.serving.client_config import OPENCODE_CONFIG_FILENAME

        return self._server_manager().read_client_config(OPENCODE_CONFIG_FILENAME)

    def create_server_certificate(self, *, renew: bool = False) -> ServerCertificate:
        """A self-signed HTTPS certificate for this PC's network address and name."""
        import socket

        from jaull.execution.server_certificate import ensure_server_certificate
        from jaull.execution.server_process import lan_ipv4

        address = lan_ipv4()
        return ensure_server_certificate(
            self._certificate_directory(),
            addresses=[address[0]] if address is not None else [],
            hostnames=[socket.gethostname()],
            renew=renew,
        )

    def detected_server_certificate(self) -> ServerCertificate | None:
        """The certificate `jaull serve cert` made before, kept or renewed if it expired.

        None when it was never made: a server is only given HTTPS without being asked when
        the person already chose to have a certificate.
        """
        from jaull.execution.server_certificate import has_server_certificate

        if not has_server_certificate(self._certificate_directory()):
            return None
        return self.create_server_certificate()

    def _certificate_directory(self) -> Path:
        return self._server_manager().directory / "tls"

    def server_status(self) -> ServerStatus:
        return self._server_manager().status()

    def server_api_key_path(self) -> Path:
        """Where the running server's API key is kept (the file may not exist yet)."""
        return self._server_manager().api_key_path

    def server_log_tail(self) -> str:
        return self._server_manager().log_tail()

    def _server_manager(self) -> ServerProcessManager:
        from jaull.execution.server_process import ServerProcessManager
        from jaull.paths import user_data_dir

        return ServerProcessManager(user_data_dir("serve"))

    def inspect_llama_cpp_runtime(
        self,
        *,
        backend: ExecutionBackendProtocol | None = None,
        selection: RuntimeBackendSelection | None = None,
        hardware: HardwareProfile | None = None,
    ) -> LlamaCppRuntimeCapability:
        from jaull.domain.runtime import LlamaCppBinaryStatus, RuntimeResolutionStatus
        from jaull.execution.host import HostExecutionBackend
        from jaull.runtime.llama_cpp_capability import inspect_llama_cpp_runtime

        effective_selection = selection
        if effective_selection is None and hardware is not None:
            effective_selection = self.select_runtime_backend(hardware)
        installation = (
            self._select_llama_cpp_installation(
                selection=effective_selection,
                backend=backend or HostExecutionBackend(),
            )
            if effective_selection is not None
            else self._resolved_llama_cpp_installation()
        )
        if installation.llama_cli is None:
            return LlamaCppRuntimeCapability(
                binary_path=None,
                binary_status=LlamaCppBinaryStatus.MISSING,
                message=installation.discovery.message,
            )
        if installation.status is RuntimeResolutionStatus.RUNTIME_NOT_EXECUTABLE:
            return LlamaCppRuntimeCapability(
                binary_path=installation.llama_cli,
                binary_status=LlamaCppBinaryStatus.NOT_EXECUTABLE,
                message=installation.discovery.message,
            )
        if installation.status in {
            RuntimeResolutionStatus.CONFIGURED_RUNTIME_MISSING,
            RuntimeResolutionStatus.RUNTIME_NOT_FOUND,
        }:
            return LlamaCppRuntimeCapability(
                binary_path=installation.llama_cli,
                binary_status=LlamaCppBinaryStatus.MISSING,
                message=installation.discovery.message,
            )
        return inspect_llama_cpp_runtime(
            backend=backend or HostExecutionBackend(),
            llama_cli_path=installation.llama_cli,
            timeout_seconds=self.llama_cli_timeout_seconds,
        )

    def evaluate_execution_readiness(
        self,
        *,
        selection: RuntimeBackendSelection | None = None,
        runtime_capability: LlamaCppRuntimeCapability | None = None,
        hardware: HardwareProfile | None = None,
        backend: ExecutionBackendProtocol | None = None,
    ) -> ExecutionReadiness:
        from jaull.runtime.llama_cpp_capability import evaluate_execution_readiness

        effective_selection = selection or self.select_runtime_backend(hardware)
        effective_capability = runtime_capability or self.inspect_llama_cpp_runtime(
            backend=backend,
            selection=effective_selection,
        )
        return evaluate_execution_readiness(
            selection=effective_selection,
            runtime_capability=effective_capability,
        )

    def inspect_pytorch_runtime(
        self,
        *,
        backend: ExecutionBackendProtocol | None = None,
        refresh: bool = False,
    ) -> PyTorchRuntimeCapability:
        from jaull.execution.host import HostExecutionBackend
        from jaull.runtime.pytorch_capability import inspect_pytorch_runtime

        installation = self._resolved_pytorch_installation()
        cached = self._pytorch_capability_cache
        if (
            backend is None
            and not refresh
            and cached is not None
            and cached.python_executable == installation.python_executable
        ):
            return cached
        capability = inspect_pytorch_runtime(
            backend=backend or HostExecutionBackend(),
            python_executable=installation.python_executable,
            timeout_seconds=self.pytorch_probe_timeout_seconds,
        )
        if backend is None:
            object.__setattr__(self, "_pytorch_capability_cache", capability)
        return capability

    def evaluate_pytorch_execution_readiness(
        self,
        *,
        selection: RuntimeBackendSelection | None = None,
        runtime_capability: PyTorchRuntimeCapability | None = None,
        hardware: HardwareProfile | None = None,
        backend: ExecutionBackendProtocol | None = None,
        requires_bitsandbytes: bool = False,
    ) -> ExecutionReadiness:
        from jaull.runtime.pytorch_capability import (
            evaluate_pytorch_execution_readiness,
        )

        effective_selection = selection or self.select_runtime_backend(hardware)
        effective_capability = runtime_capability or self.inspect_pytorch_runtime(
            backend=backend
        )
        return evaluate_pytorch_execution_readiness(
            selection=effective_selection,
            runtime_capability=effective_capability,
            requires_bitsandbytes=requires_bitsandbytes,
        )

    def build_experiment_record(
        self,
        *,
        hardware: HardwareProfile,
        artifact: ModelArtifact,
        workload: ExperimentWorkload | None = None,
        backend_trace: ExperimentBackendTrace | None = None,
        runtime: RuntimeRecommendation,
        prediction: MemoryEstimate,
        prediction_engine: str | None = EXPERIMENT_PREDICTION_ENGINE_VERSION,
        prediction_input: ExperimentPredictionInput | None = None,
        runtime_capability: RuntimeCapability,
        execution_readiness: ExecutionReadiness,
        observation: ExecutionObservation,
        comparison_engine: str | None = EXPERIMENT_COMPARISON_ENGINE_VERSION,
        identity: ExperimentIdentity | None = None,
        environment: ExperimentEnvironment | None = None,
        notes: list[str] | None = None,
    ) -> ExperimentRecord:
        from jaull.evaluation.experiments import build_experiment_record

        return build_experiment_record(
            hardware=hardware,
            artifact=artifact,
            workload=workload,
            backend_trace=backend_trace,
            runtime=runtime,
            prediction=prediction,
            prediction_engine=prediction_engine,
            prediction_input=prediction_input,
            runtime_capability=runtime_capability,
            execution_readiness=execution_readiness,
            observation=observation,
            comparison_engine=comparison_engine,
            identity=identity,
            environment=environment,
            notes=notes,
        )

    def save_experiment_record(self, record: ExperimentRecord) -> Path:
        return self._experiment_store().save(record)

    def load_experiment_record(self, experiment_id: str) -> ExperimentRecord:
        return self._experiment_store().load(experiment_id)

    def list_experiment_ids(self) -> list[str]:
        return self._experiment_store().list_ids()

    def reevaluate_experiment(self, experiment_id: str) -> ExperimentReevaluationResult:
        from jaull.experiments.reevaluation import ExperimentReevaluationService

        record = self.load_experiment_record(experiment_id)
        return ExperimentReevaluationService().reevaluate(record)

    def run_experiment(self, request: ExperimentRequest) -> ExperimentRunResult:
        return self._experiment_runner().run(request)

    @contextmanager
    def _benchmark_turn(self) -> Iterator[None]:
        """Hold the GPU lock, then refuse if a Jaull server runs."""
        from jaull.benchmarks.busy import BENCHMARK, GpuBusyError, gpu_lock
        from jaull.benchmarks.errors import BenchmarkConfigurationError

        with ExitStack() as held:
            try:
                held.enter_context(gpu_lock(BENCHMARK))
            except GpuBusyError as exc:
                raise BenchmarkConfigurationError(f"{exc} Nothing was measured.") from exc
            status = self.server_status()
            if status.running and status.state is not None:
                raise BenchmarkConfigurationError(
                    f"A Jaull model server is running ({status.state.alias}, process "
                    f"{status.state.pid}). Stop it first: both would share the GPU and the "
                    "memory, and the speed would not be this model's own. Nothing was measured."
                )
            yield

    def run_benchmark(
        self,
        request: BenchmarkRequest,
        *,
        hardware: HardwareProfile,
        persist: bool = True,
        backend_selection: RuntimeBackendSelection | None = None,
        on_bench_line: Callable[[str], None] | None = None,
    ) -> BenchmarkRunResult:
        """``on_bench_line`` gets llama-bench's stderr live (its progress and per-test rows)."""
        with self._benchmark_turn():
            return self._run_benchmark(request, hardware=hardware, persist=persist,
                                       backend_selection=backend_selection,
                                       on_bench_line=on_bench_line)

    def _run_benchmark(
        self,
        request: BenchmarkRequest,
        *,
        hardware: HardwareProfile,
        persist: bool,
        backend_selection: RuntimeBackendSelection | None,
        on_bench_line: Callable[[str], None] | None,
    ) -> BenchmarkRunResult:
        if request.runtime.runtime is RuntimeName.TRANSFORMERS:
            return self._run_transformers_benchmark(
                request,
                hardware=hardware,
                persist=persist,
            )

        from jaull.observability.provenance import capture_git_commit
        from jaull.runtime.llama_bench_capability import (
            confirm_benchmark_device,
            enrich_capability_from_benchmark_output,
            inspect_llama_bench,
        )

        runner = self._llama_bench_runner()
        if request.backend is not ComputeBackend.CPU:
            selection = backend_selection or _selection_for_requested_backend(
                self.select_runtime_backend(hardware), request.backend,
            )
            confirm_benchmark_device(
                backend=runner.backend, llama_bench_path=runner._llama_bench,
                selection=selection, device=request.device,
                timeout_seconds=min(self.llama_bench_timeout_seconds, 30.0),
            )
        observation = runner.run(request, on_line=on_bench_line)
        capability = inspect_llama_bench(
            backend=runner.backend,
            llama_bench_path=runner._llama_bench,
            timeout_seconds=min(self.llama_bench_timeout_seconds, 30.0),
        )
        capability = enrich_capability_from_benchmark_output(capability, observation)
        record = BenchmarkRecord.create(
            hardware=hardware,
            request=request,
            observation=observation,
            llama_bench_capability=capability,
            environment=BenchmarkEnvironment.capture(git_commit=capture_git_commit()),
        )
        persisted_path = self._benchmark_store().save(record) if persist else None
        return BenchmarkRunResult(record=record, persisted_path=persisted_path)

    def _run_transformers_benchmark(
        self,
        request: BenchmarkRequest,
        *,
        hardware: HardwareProfile,
        persist: bool,
    ) -> BenchmarkRunResult:
        from jaull.benchmarks.errors import BenchmarkUnavailableError
        from jaull.observability.provenance import capture_git_commit
        from jaull.runtime.transformers_quantization import requires_bitsandbytes

        capability = self.inspect_pytorch_runtime()
        selection = _selection_for_requested_backend(
            self.select_runtime_backend(hardware),
            request.backend,
        )
        requires_bnb = any(
            flag.name == "quantization" and requires_bitsandbytes(flag.value)
            for flag in request.runtime.flags
        )
        readiness = self.evaluate_pytorch_execution_readiness(
            selection=selection,
            runtime_capability=capability,
            requires_bitsandbytes=requires_bnb,
        )
        if readiness.status is not ExecutionReadinessStatus.READY:
            raise BenchmarkUnavailableError(
                readiness.message or "Transformers benchmark is not ready to run."
            )
        observation = self._transformers_benchmark_runner().run(request)
        record = BenchmarkRecord.create(
            hardware=hardware,
            request=request,
            observation=observation,
            runtime_capability=capability,
            environment=BenchmarkEnvironment.capture(git_commit=capture_git_commit()),
        )
        persisted_path = self._benchmark_store().save(record) if persist else None
        return BenchmarkRunResult(record=record, persisted_path=persisted_path)

    def run_benchmark_matrix(
        self,
        request: BenchmarkMatrixRequest,
    ) -> BenchmarkMatrixResult:
        with self._benchmark_turn():
            return self._benchmark_matrix_runner().run(request)

    def save_benchmark_record(self, record: BenchmarkRecord) -> Path:
        return self._benchmark_store().save(record)

    def load_benchmark_record(self, benchmark_id: str) -> BenchmarkRecord:
        return self._benchmark_store().load(benchmark_id)

    def list_benchmark_ids(self) -> list[str]:
        return self._benchmark_store().list_ids()

    # ------------------------------------------------------------------
    # Quality evidence. Two read paths on purpose: `quality_evidence` shows
    # what was measured with its grade attached, `lookup_quality` answers the
    # stricter question of whether a result may be reused at all.
    # ------------------------------------------------------------------
    def save_quality_record(self, record: dict[str, Any]) -> Path:
        return self._quality_store().save(record)

    def load_quality_record(self, identity_sha256: str) -> dict[str, Any]:
        return self._quality_store().load(identity_sha256)

    def list_quality_ids(self) -> list[str]:
        return self._quality_store().list_ids()

    def quality_evidence(self) -> list[QualityEvidence]:
        """Every readable record, diagnostics included and labelled as such."""
        return self._quality_store().evidence()

    def lookup_quality(self, identity: dict[str, Any]) -> dict[str, Any] | None:
        """Reusable evidence for this exact identity, or nothing."""
        return self._quality_store().lookup(identity)

    def recompare_quality(self, state: RecommendationWorkflowState) -> ShadowReport:
        """Explicit new shadow proposal from stored quality and speed; no search or execution."""
        from jaull.application.recommendation.policies import MAX_RECOMMENDATIONS
        from jaull.recommendation.shadow import recompare_quality

        if not state.completed or state.requirements is None or not state.ranked_plans:
            raise ValueError("Recompare requires a completed search with a saved plan pool.")
        return recompare_quality(
            state.ranked_plans, state.requirements, self._stored_quality_records(),
            limit=MAX_RECOMMENDATIONS, benchmark_records=self._stored_benchmark_records(),
        )

    def run_quality_evaluation(
        self, request: QualityRunRequest, *, is_cancelled: CancelCheck | None = None,
    ) -> Path:
        from jaull.runtime.quality_eval_runner import run_quality_evaluation

        record = run_quality_evaluation(request, is_cancelled=is_cancelled)
        if is_cancelled is not None and is_cancelled():
            from jaull.runtime.quality_eval_runner import QualityEvaluationCancelled

            raise QualityEvaluationCancelled("Evaluation cancelled; no result imported.")
        return self.save_quality_record(record)

    def quality_evaluation_setup(self) -> dict[str, str]:
        from jaull.runtime.quality_eval_runner import load_quality_setup, quality_setup_defaults

        setup = quality_setup_defaults() | load_quality_setup()
        if "server" not in setup:
            cli = self._resolved_llama_cpp_installation().llama_cli
            if cli is not None:
                server = Path(cli).with_name("llama-server")
                if server.is_file():
                    setup["server"] = str(server)
        return setup

    def remember_quality_evaluation_setup(self, request: QualityRunRequest) -> None:
        from jaull.runtime.quality_eval_runner import save_quality_setup

        save_quality_setup(request)

    def quality_readiness(
        self, profile: QualityProfile, values: Mapping[str, str], *,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> QualityReadiness:
        """What the evaluator needs for this suite, resolved and verified locally."""
        from jaull.advisor.quality import check_quality_readiness

        return check_quality_readiness(
            self.prepare_quality_evaluation_setup, profile, values, is_cancelled=is_cancelled,
        )

    def prepare_quality_evaluation_setup(
        self, request: QualityRunRequest, *,
        is_cancelled: Callable[[], bool] | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> None:
        from jaull.runtime.quality_eval_runner import prepare_quality_setup

        prepare_quality_setup(request, is_cancelled=is_cancelled, on_progress=on_progress)

    def run_quality_evaluation_for_plan(
        self, plan: ExecutionPlan, request: QualityRunRequest, *,
        allow_download: bool = False,
        is_cancelled: Callable[[], bool] | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> Path:
        """Prepare only the selected GGUF, then use the unchanged quality pilot."""
        from tempfile import TemporaryDirectory

        from jaull.advisor.quality import check_selected_artifact
        from jaull.runtime.quality_eval_runner import _check_cancel

        selected = plan.artifact
        artifact = selected.to_model_artifact().model_copy(update={"sha256": selected.sha256})
        check_selected_artifact(artifact, selected)
        if request.output.expanduser().exists():
            raise FileExistsError(request.output)

        def report(message: str) -> None:
            _check_cancel(is_cancelled)
            if on_progress is not None:
                on_progress(message)

        # The same infrastructure checks apply to CLI, TUI and standalone setup.
        self.prepare_quality_evaluation_setup(
            request, is_cancelled=is_cancelled, on_progress=on_progress,
        )
        artifact = self._prepare_selected_gguf(plan, allow_download=allow_download, report=report)
        report("Starting fixed quality protocol")
        with TemporaryDirectory(prefix="jaull-quality-") as directory:
            manifest = Path(directory) / "artifact.json"
            manifest.write_text(artifact.model_dump_json(indent=2), encoding="utf-8")
            return self.run_quality_evaluation(
                replace(request, artifact_json=manifest), is_cancelled=is_cancelled,
            )

    def _prepare_selected_gguf(
        self, plan: ExecutionPlan, *, allow_download: bool, report: Callable[[str], None],
    ) -> ModelArtifact:
        """Pin, fetch only with permission, and fully rehash exactly the plan's GGUF.

        Shared by quality and speed measurement, so both name the same bytes.
        """
        import re

        from jaull.advisor.quality import check_selected_artifact
        from jaull.runtime.quality_eval_runner import QualityEvaluationError

        selected = plan.artifact
        artifact = selected.to_model_artifact().model_copy(update={"sha256": selected.sha256})
        check_selected_artifact(artifact, selected)
        report("Preparing selected GGUF")
        if re.fullmatch(r"[0-9a-f]{40}", artifact.revision) is None:
            if selected.revision not in (None, "main"):
                raise QualityEvaluationError(
                    "Quality preparation requires a commit revision or main."
                )
            # Resolve published metadata before local promotion: a sidecar is not
            # evidence that this file belongs to the repository's current commit.
            artifact = self._artifacts().resolver.resolve(
                selected.repo_id, quantization=selected.quantization, revision=None,
            )
            check_selected_artifact(artifact, selected)
        if re.fullmatch(r"[0-9a-f]{40}", artifact.revision) is None:
            raise QualityEvaluationError("The repository did not provide an immutable revision.")
        if not artifact.sha256 or artifact.size_bytes is None or artifact.size_bytes <= 0:
            raise QualityEvaluationError(
                "Automatic preparation requires a published SHA256 and file size."
            )
        if artifact.local_path is None:
            artifact = artifact.model_copy(update={
                "local_path": self._artifacts().storage.path_for(artifact),
            })
        assert artifact.local_path is not None
        if not artifact.local_path.is_file():
            if not allow_download:
                raise QualityEvaluationError(
                    "Selected GGUF is not local. Enable download permission or download it first."
                )
            report(f"Downloading {artifact.filename}")
            artifact = self.download_artifact(artifact)
        report("Fully verifying selected GGUF")
        artifact = self.verify_artifact(artifact, full=True)
        check_selected_artifact(artifact, selected)
        return artifact

    def benchmark_plan_speed(
        self, plan: ExecutionPlan, *,
        allow_download: bool = False,
        is_cancelled: Callable[[], bool] | None = None,
        on_progress: Callable[[str], None] | None = None,
        on_bench_line: Callable[[str], None] | None = None,
    ) -> BenchmarkRunResult:
        """Fastest v1 for exactly this plan: its GGUF, runtime, offload and device.

        llama_bench_v2 with the Fastest workload; the record is stored, and whether
        it applies is assess_speed's decision, never this method's.
        """
        from jaull.benchmarks.errors import BenchmarkConfigurationError
        from jaull.domain.benchmarks import (
            FASTEST_GENERATION_SIZES,
            FASTEST_PREFILL_SIZES,
            FASTEST_REPETITIONS,
            BenchmarkGpuLayers,
            BenchmarkRequest,
        )
        from jaull.runtime.quality_eval_runner import _check_cancel

        def report(message: str) -> None:
            _check_cancel(is_cancelled)
            if on_progress is not None:
                on_progress(message)

        if plan.hardware is None or plan.backend_selection is None:
            raise BenchmarkConfigurationError("The plan has no hardware or backend selection.")
        from jaull.presentation.plan_labels import runtime_block_reason

        # A plan whose device or runtime is not confirmed is not measured, whoever asks.
        if (blocked := runtime_block_reason(plan)) is not None:
            raise BenchmarkConfigurationError(blocked)
        flags = {flag.name: flag.value for flag in plan.runtime.flags}
        raw_ngl = flags.get("--n-gpu-layers")
        if raw_ngl is None:
            raise BenchmarkConfigurationError("The plan names no offload (--n-gpu-layers).")
        artifact = self._prepare_selected_gguf(plan, allow_download=allow_download, report=report)
        backend = plan.backend_selection.selected_backend
        device = flags.get("--device")
        if backend is not ComputeBackend.CPU:
            from jaull.runtime.device_matching import match_runtime_device

            capability = self.inspect_llama_cpp_runtime(selection=plan.backend_selection)
            backend_capability = next(
                (entry for entry in capability.backend_capabilities if entry.backend is backend),
                None,
            )
            match = (
                match_runtime_device(plan.backend_selection, backend_capability)
                if backend_capability is not None
                else None
            )
            if match is None or match.device is None:
                found = [item.runtime_id for entry in capability.backend_capabilities
                         if entry.backend is backend for item in entry.devices]
                raise BenchmarkConfigurationError(
                    f"Expected one {backend.value} device; llama.cpp exposes {found}."
                )
            if device is not None and device != match.device.runtime_id:
                raise BenchmarkConfigurationError(
                    "The plan's device no longer matches the selected accelerator; "
                    "reprepare the execution path. No model was launched."
                )
            device = match.device.runtime_id
        report("Running llama_bench_v2 (pp512 / tg128, 5 repetitions)")
        request = BenchmarkRequest(
            artifact=artifact, runtime=plan.runtime, backend=backend,
            device="none" if backend is ComputeBackend.CPU else device,
            gpu_layers=(BenchmarkGpuLayers.full() if raw_ngl in {"-1", "all"}
                        else BenchmarkGpuLayers.count_layers(int(raw_ngl))),
            prefill_sizes=FASTEST_PREFILL_SIZES, generation_sizes=FASTEST_GENERATION_SIZES,
            repetitions=FASTEST_REPETITIONS, timeout_seconds=900.0,
        )
        if on_bench_line is None:
            return self.run_benchmark(
                request, hardware=plan.hardware, backend_selection=plan.backend_selection,
            )
        return self.run_benchmark(
            request, hardware=plan.hardware, backend_selection=plan.backend_selection,
            on_bench_line=on_bench_line,
        )

    def cpu_speed_calibrated(self, hardware: HardwareProfile | None = None) -> bool:
        """Whether this machine has the calibration run D135 predicts CPU speed from."""
        from jaull.recommendation.local_evidence import cpu_calibration

        hw = hardware or self.scan_hardware()
        return cpu_calibration(hw, self._stored_benchmark_records()) is not None

    def is_cpu_speed_calibration(
        self, record: BenchmarkRecord, hardware: HardwareProfile | None = None,
    ) -> bool:
        """Whether this one run is a calibration D135 would predict from on this machine."""
        from jaull.recommendation.local_evidence import cpu_calibration

        return cpu_calibration(hardware or self.scan_hardware(), [record]) is not None

    def cpu_speed_calibration_artifact(self) -> ModelArtifact:
        """The calibration model's GGUF (D135), resolved on the Hub; not downloaded."""
        from jaull.recommendation import policies

        return self.resolve_artifact(
            policies.CPU_SPEED_CALIBRATION_REPO,
            quantization=policies.CPU_SPEED_CALIBRATION_QUANTIZATION,
        )

    def cpu_speed_calibration_plan(
        self, artifact: ModelArtifact, hardware: HardwareProfile | None = None,
    ) -> ExecutionPlan:
        """The calibration run's plan: llama.cpp on the CPU backend, no layer on a GPU.

        D135 only reads a CPU llama_bench_v2 run with ``-ngl 0``; the automatic plan would put
        the model on a GPU where there is one.
        """
        hw = hardware or self.scan_hardware()
        identity = ModelIdentity(model_name=artifact.repo_id.split("/")[-1])
        variant = ArtifactVariant(
            model_identity=identity, repo_id=artifact.repo_id, revision=artifact.revision,
            format=ArtifactVariantFormat.GGUF, filename=artifact.filename,
            size_bytes=artifact.size_bytes, file_count=1, quantization=artifact.quantization,
            source="cpu_speed_calibration", compatible_runtimes=[RuntimeName.LLAMA_CPP],
        )
        return self.plan_execution(
            model_identity=identity, artifact=variant, runtime=RuntimeName.LLAMA_CPP,
            estimate=None, hardware=None, overrides=ExecutionOverrides(n_gpu_layers=0),
            backend_selection=_selection_for_requested_backend(
                self.select_runtime_backend(hw), ComputeBackend.CPU,
            ),
        )

    # ------------------------------------------------------------------
    # Disk space. Deleting a model never touches stored results: evidence is
    # keyed by digest and stays valid; the file can be downloaded again.
    # ------------------------------------------------------------------
    def local_models(self) -> list[tuple[LocalModelFile, bool]]:
        """Downloaded files, each with whether stored quality results measured it."""
        measured = {item.artifact_sha256 for item in self.quality_evidence()}
        return [(item, item.sha256 in measured)
                for item in self._artifacts().storage.local_files()]

    def delete_local_model(self, repo_id: str, filename: str) -> int:
        return self._artifacts().storage.delete(repo_id, filename)

    def quality_run_folders(self) -> tuple[int, int]:
        """(folders, bytes) of finished evaluation runs: logs and raw bundles only."""
        folders = [path for path in _quality_runs_root().glob("*") if path.is_dir()]
        size = sum(item.stat().st_size for folder in folders
                   for item in folder.rglob("*") if item.is_file())
        return len(folders), size

    def delete_quality_run_folders(self) -> int:
        """Remove run folders; a stored record already embeds the evidence it needs."""
        _, size = self.quality_run_folders()
        for folder in _quality_runs_root().glob("*"):
            if folder.is_dir():
                shutil.rmtree(folder, ignore_errors=True)
        return size

    def compare_quality(self, left_id: str, right_id: str) -> dict[str, Any]:
        from jaull.evaluation.quality_comparison import compare_quality_records

        return compare_quality_records(
            self.load_quality_record(left_id), self.load_quality_record(right_id),
            left_source=str(self._quality_store().path_for(left_id)),
            right_source=str(self._quality_store().path_for(right_id)),
        )

    def prepare_quality_candidates(
        self, state: RecommendationWorkflowState, *,
        profile: QualityProfile | None = None,
        backend: ComputeBackend | None = None,
        is_cancelled: Callable[[], bool] | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> QualityCandidateSelection:
        from jaull.advisor.quality_candidates import prepare_candidates
        from jaull.runtime.quality_eval_runner import QualityProfile as Profile

        return prepare_candidates(
            self, state, profile=profile or Profile.SMOKE, backend=backend,
            is_cancelled=is_cancelled, on_progress=on_progress,
        )

    def prepare_speed_candidates(
        self, state: RecommendationWorkflowState, *,
        with_quality_profile: QualityProfile | None = None,
        is_cancelled: Callable[[], bool] | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> QualityCandidateSelection:
        """Speed candidates; with a quality profile (Balanced), that profile's candidates.

        Either way each candidate carries assess_speed's verdict on stored benchmarks.
        """
        from dataclasses import replace as replace_candidate

        from jaull.advisor.quality_candidates import prepare_candidates, prepare_speed_candidates
        from jaull.recommendation.local_evidence import assess_speed

        if with_quality_profile is None:
            return prepare_speed_candidates(
                self, state, is_cancelled=is_cancelled, on_progress=on_progress,
            )
        selection = prepare_candidates(
            self, state, profile=with_quality_profile,
            is_cancelled=is_cancelled, on_progress=on_progress,
        )
        if state.requirements is None:
            return selection
        records = self._stored_benchmark_records()
        return replace_candidate(selection, candidates=tuple(
            replace_candidate(candidate, speed=assess_speed(
                candidate.plan, state.requirements, records,
            )) for candidate in selection.candidates
        ))

    def refresh_quality_candidates(
        self, selection: QualityCandidateSelection, requirements: UserRequirements, *,
        profile: QualityProfile | None,
    ) -> QualityCandidateSelection:
        """Refresh local evidence and file presence without rediscovering candidate plans."""
        from jaull.recommendation.local_evidence import assess_speed
        from jaull.recommendation.quality import (
            index_quality_records,
            requested_profile,
            stored_quality,
        )
        from jaull.runtime.quality_eval_runner import QualityProfile as Profile

        target = requested_profile(requirements) if profile is Profile.IFEVAL else None
        index = index_quality_records(self._stored_quality_records() if target else ())
        benchmarks = self._stored_benchmark_records()
        artifacts = self._artifacts()
        return replace(selection, candidates=tuple(
            replace(candidate,
                    downloaded=artifacts.is_downloaded(candidate.plan.artifact.to_model_artifact()),
                    stored=stored_quality(index, candidate.plan.artifact.sha256, target),
                    speed=assess_speed(candidate.plan, requirements, benchmarks))
            for candidate in selection.candidates
        ))

    def run_speed_candidates(
        self, candidates: tuple[QualityCandidate, ...], *,
        allow_download: bool = False,
        is_cancelled: Callable[[], bool] | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> tuple[QualityCandidateOutcome, ...]:
        from jaull.advisor.quality_candidates import run_speed_candidates

        return run_speed_candidates(
            self, candidates, allow_download=allow_download,
            is_cancelled=is_cancelled, on_progress=on_progress,
        )

    def run_quality_candidates(
        self, candidates: tuple[QualityCandidate, ...], request: QualityRunRequest, *,
        allow_download: bool = False,
        is_cancelled: Callable[[], bool] | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> tuple[QualityCandidateOutcome, ...]:
        from jaull.advisor.quality_candidates import run_candidates

        return run_candidates(
            self, candidates, request, allow_download=allow_download,
            is_cancelled=is_cancelled, on_progress=on_progress,
        )

    def save_case_manifest(self, manifest: ExperimentalCaseManifest) -> Path:
        return self._case_store().save(manifest)

    def load_case_manifest(self, case_id: str) -> ExperimentalCaseManifest:
        return self._case_store().load(case_id)

    def list_case_ids(self) -> list[str]:
        return self._case_store().list_ids()

    def build_case_manifest(
        self,
        *,
        experiment_id: str,
        benchmark_ids: Sequence[str] = (),
        evidence_files: Sequence[EvidenceFileReference] = (),
        label: str | None = None,
        notes: Sequence[str] = (),
    ) -> ExperimentalCaseManifest:
        """Derive a manifest from the experiment that anchors the case.

        Loading the experiment here is what makes the identity trustworthy: the
        fingerprint, artifact and runtime are read off the record rather than
        retyped by whoever ran the command. A missing experiment raises, because
        there is no case to describe without it.
        """
        from jaull.cases.validation import identity_for_experiment

        record = self.load_experiment_record(experiment_id)
        return ExperimentalCaseManifest(
            identity=identity_for_experiment(record, label=label),
            experiment_record_id=experiment_id,
            benchmark_record_ids=tuple(benchmark_ids),
            evidence_files=tuple(evidence_files),
            notes=tuple(notes),
        )

    def validate_case(
        self,
        case_id: str,
        *,
        evidence_root: Path | None = None,
    ) -> CaseValidationResult:
        from jaull.cases.validation import CaseValidationService

        manifest = self.load_case_manifest(case_id)
        service = CaseValidationService(
            load_experiment=self.load_experiment_record,
            load_benchmark=self.load_benchmark_record,
            evidence_root=evidence_root or Path(),
        )
        return service.validate(manifest)

    def export_case_bundle(
        self,
        case_id: str,
        *,
        destination: Path,
        evidence_root: Path,
    ) -> Path:
        from jaull.cases.bundle import CaseBundleService

        return CaseBundleService(
            load_experiment=self.load_experiment_record,
            load_benchmark=self.load_benchmark_record,
        ).export(
            self.load_case_manifest(case_id),
            destination=destination,
            evidence_root=evidence_root,
        )

    def validate_case_bundle(self, root: Path) -> CaseValidationResult:
        from jaull.cases.bundle import CaseBundleService

        return CaseBundleService(
            load_experiment=self.load_experiment_record,
            load_benchmark=self.load_benchmark_record,
        ).validate(root)

    def benchmark_records_for_model(
        self,
        model_identity: ModelIdentity,
    ) -> list[BenchmarkRecord]:
        records: list[BenchmarkRecord] = []
        for benchmark_id in self.list_benchmark_ids():
            record = self.load_benchmark_record(benchmark_id)
            if self._benchmark_matches_model(record, model_identity):
                records.append(record)
        return sorted(records, key=lambda item: item.identity.created_at)

    def resolve_model_identity(
        self,
        recommendation: ModelRecommendation,
    ) -> ModelIdentity:
        from jaull.execution_plans.service import resolve_model_identity

        return resolve_model_identity(
            candidate=recommendation.evaluated.candidate,
            analysis=recommendation.evaluated.analysis,
        )

    def artifact_variant_for_recommendation(
        self,
        recommendation: ModelRecommendation,
    ) -> ArtifactVariant:
        from jaull.application.recommendation.execution_plans import (
            variant_from_recommendation,
        )

        return variant_from_recommendation(
            recommendation,
            identity=self.resolve_model_identity(recommendation),
        )

    def discover_artifact_variants(
        self,
        *,
        recommendation: ModelRecommendation,
        include_uncertain: bool = False,
        limit: int = 20,
    ) -> list[ArtifactVariant]:
        from jaull.application.discovery.artifact_variants import (
            discover_artifact_variants,
        )

        identity = self.resolve_model_identity(recommendation)
        current = self.artifact_variant_for_recommendation(recommendation)
        return discover_artifact_variants(
            identity=identity,
            current=current,
            search_client=self.services.search_client,
            inspect_model=self._inspect_model_live,
            analysis_cache=self.services.model_analysis_cache,
            include_uncertain=include_uncertain,
            limit=limit,
        )

    def execution_plan_for_recommendation(
        self,
        recommendation: ModelRecommendation,
        *,
        hardware: HardwareProfile | None = None,
        backend_selection: RuntimeBackendSelection | None = None,
        runtime_capability: RuntimeCapability | None = None,
        execution_readiness: ExecutionReadiness | None = None,
    ) -> ExecutionPlan:
        from jaull.application.recommendation.execution_plans import (
            execution_plan_for_recommendation,
        )

        return execution_plan_for_recommendation(
            recommendation,
            hardware=hardware,
            backend_selection=backend_selection,
            runtime_capability=runtime_capability,
            execution_readiness=execution_readiness,
        )

    def execution_plans_for_recommendation(
        self,
        recommendation: ModelRecommendation,
        *,
        include_uncertain: bool = False,
        limit: int = 20,
    ) -> list[ExecutionPlan]:
        from jaull.execution_plans.service import build_execution_plan

        current = self.execution_plan_for_recommendation(recommendation)

        def variant_key(variant: ArtifactVariant) -> tuple[object, ...]:
            return (
                variant.repo_id.casefold(), variant.filename, variant.format,
                variant.quantization, variant.precision,
            )

        known = {
            variant_key(plan.artifact): plan
            for plan in (current, *recommendation.alternative_plans)
        }
        try:
            variants = self.discover_artifact_variants(
                recommendation=recommendation,
                include_uncertain=include_uncertain,
                limit=limit,
            )
        except Exception:
            variants = [current.artifact]
        combined = {key: plan.artifact for key, plan in known.items()}
        for variant in variants:
            combined.setdefault(variant_key(variant), variant)
        variants = list(combined.values())

        selection = current.backend_selection
        if selection is None and current.hardware is not None:
            selection = self.select_runtime_backend(current.hardware)
        capabilities: dict[RuntimeName, RuntimeCapability] = {}
        runtime_families = {_runtime_for_variant(variant).runtime for variant in variants}
        for runtime_family in runtime_families:
            if runtime_family is RuntimeName.LLAMA_CPP:
                capabilities[runtime_family] = self.inspect_llama_cpp_runtime(
                    selection=selection,
                )
            elif runtime_family is RuntimeName.TRANSFORMERS:
                capabilities[runtime_family] = self.inspect_pytorch_runtime()

        hardware_selection = (
            self.select_runtime_backend(current.hardware)
            if current.hardware is not None else None
        )
        vulkan_selection = _shared_memory_vulkan_selection(
            current.hardware,
            hardware_selection,
        )
        vulkan_capability = capabilities.get(RuntimeName.LLAMA_CPP)
        has_vulkan_plan_variant = any(
            variant.format is ArtifactVariantFormat.GGUF
            and _runtime_for_variant(variant).runtime is RuntimeName.LLAMA_CPP
            for variant in variants
        )
        if (
            vulkan_selection is not None
            and has_vulkan_plan_variant
            and (
                selection is None
                or selection.selected_backend is not ComputeBackend.VULKAN
            )
        ):
            vulkan_capability = self.inspect_llama_cpp_runtime(selection=vulkan_selection)
        plans: list[ExecutionPlan] = []
        for variant in variants:
            previous = known.get(variant_key(variant))
            runtime = previous.runtime if previous is not None else _runtime_for_variant(variant)
            memory = previous.memory_prediction if previous is not None else None
            plan_selection = previous.backend_selection if previous is not None else selection
            capability = capabilities.get(runtime.runtime)
            readiness = _readiness_for_plan_variant(
                runtime=runtime,
                selection=plan_selection,
                capability=capability,
            )
            artifact_downloaded = None
            if variant.format is ArtifactVariantFormat.GGUF and variant.filename:
                artifact_downloaded = self._artifacts().is_downloaded(
                    variant.to_model_artifact()
                )
            readiness = _readiness_for_artifact(
                readiness,
                variant,
                artifact_downloaded=artifact_downloaded,
            )
            rebuilt = build_execution_plan(
                model_identity=variant.model_identity,
                artifact=variant,
                runtime=runtime,
                memory_prediction=memory,
                hardware=current.hardware,
                backend_selection=plan_selection,
                runtime_capability=capability,
                execution_readiness=readiness,
            )
            if previous is not None:
                reasons = [text for text in previous.warnings if text.startswith("Not selected:")]
                rebuilt = rebuilt.model_copy(update={"warnings": [*rebuilt.warnings, *reasons]})
            plans.append(rebuilt)

            # Shared-memory Vulkan is an explicit alternative to the CPU plan,
            # not a mutation of the recommendation's selected configuration.
            if (
                variant.format is ArtifactVariantFormat.GGUF
                and runtime.runtime is RuntimeName.LLAMA_CPP
                and vulkan_selection is not None
                and (
                    rebuilt.backend_selection is None
                    or rebuilt.backend_selection.selected_backend is not ComputeBackend.VULKAN
                )
            ):
                vulkan_runtime = _vulkan_offload_runtime(runtime)
                vulkan_memory = (
                    memory.model_copy(update={"runtime_recommendation": vulkan_runtime})
                    if memory is not None else None
                )
                vulkan_readiness = _readiness_for_plan_variant(
                    runtime=vulkan_runtime,
                    selection=vulkan_selection,
                    capability=vulkan_capability,
                )
                vulkan_readiness = _readiness_for_artifact(
                    vulkan_readiness,
                    variant,
                    artifact_downloaded=artifact_downloaded,
                )
                vulkan_plan = build_execution_plan(
                    model_identity=variant.model_identity,
                    artifact=variant,
                    runtime=vulkan_runtime,
                    memory_prediction=vulkan_memory,
                    hardware=current.hardware,
                    backend_selection=vulkan_selection,
                    runtime_capability=vulkan_capability,
                    execution_readiness=vulkan_readiness,
                )
                vulkan_plan = vulkan_plan.model_copy(
                    update={
                        "warnings": [
                            *vulkan_plan.warnings,
                            "Integrated Vulkan shares system RAM; the estimate checks "
                            "the unified pool, not CPU/GPU placement or performance.",
                        ]
                    }
                )
                plans.append(vulkan_plan)
        return plans or [current]

    def plan_launch(
        self,
        *,
        runtime: RuntimeName,
        estimate: MemoryEstimate | None,
        hardware: HardwareProfile | None,
        overrides: ExecutionOverrides | None = None,
        local_artifact: ModelArtifact | None = None,
        backend_selection: RuntimeBackendSelection | None = None,
        runtime_capability: RuntimeCapability | None = None,
        execution_readiness: ExecutionReadiness | None = None,
        benchmark_capability: LlamaBenchCapability | None = None,
    ) -> RuntimeRecommendation:
        """Gather optional local evidence, then delegate the final launch decision."""
        from jaull.runtime.llama_cpp_tensor_policy import inspect_tensor_context

        tensor_context = None
        selection = backend_selection
        capability = runtime_capability
        explicit_layers = overrides is not None and overrides.n_gpu_layers is not None
        if runtime is RuntimeName.LLAMA_CPP and hardware is not None:
            selection = selection or self.select_runtime_backend(hardware)
        if (runtime is RuntimeName.LLAMA_CPP and local_artifact is not None
                and hardware is not None and estimate is not None and not explicit_layers):
            assert selection is not None
            capability = capability or self.inspect_llama_cpp_runtime(selection=selection)
            if isinstance(capability, LlamaCppRuntimeCapability):
                tensor_context = inspect_tensor_context(
                    local_artifact, hardware, selection, capability,
                    benchmark_capability=benchmark_capability,
                )
                if execution_readiness is None:
                    from jaull.runtime.llama_cpp_capability import (
                        evaluate_execution_readiness,
                    )

                    execution_readiness = evaluate_execution_readiness(
                        selection=selection,
                        runtime_capability=capability,
                    )
        return plan_launch(
            runtime=runtime,
            estimate=estimate,
            hardware=hardware,
            overrides=overrides,
            tensor_context=tensor_context,
            backend_selection=selection,
            execution_readiness=execution_readiness,
        )

    def plan_execution(
        self,
        *,
        model_identity: ModelIdentity,
        artifact: ArtifactVariant,
        runtime: RuntimeName,
        estimate: MemoryEstimate | None,
        hardware: HardwareProfile | None,
        overrides: ExecutionOverrides | None = None,
        launch: RuntimeRecommendation | None = None,
        backend_selection: RuntimeBackendSelection | None = None,
        runtime_capability: RuntimeCapability | None = None,
        execution_readiness: ExecutionReadiness | None = None,
        local_artifact: ModelArtifact | None = None,
    ) -> ExecutionPlan:
        """The one place CLI and TUI build a run-ready plan. Delegates; no logic here."""
        if launch is None and local_artifact is not None:
            launch = self.plan_launch(
                runtime=runtime, estimate=estimate, hardware=hardware, overrides=overrides,
                local_artifact=local_artifact, backend_selection=backend_selection,
                runtime_capability=runtime_capability,
                execution_readiness=execution_readiness,
            )
        return plan_execution(
            model_identity=model_identity,
            artifact=artifact,
            runtime=runtime,
            estimate=estimate,
            hardware=hardware,
            overrides=overrides,
            launch=launch,
            backend_selection=backend_selection,
            runtime_capability=runtime_capability,
            execution_readiness=execution_readiness,
        )

    def prepare_execution_plan(
        self,
        plan: ExecutionPlan,
        *,
        hardware: HardwareProfile | None = None,
        on_progress: Callable[[str], None] | None = None,
        for_benchmark: bool = False,
    ) -> PreparedExecutionPlan:
        def report(message: str) -> None:
            if on_progress is not None:
                on_progress(message)

        hw = hardware
        if hw is None:
            report("Scanning hardware")
            hw = self.scan_hardware()
        report(f"Inspecting {plan.artifact.repo_id}")
        analysis = self.inspect_model(plan.artifact.repo_id)
        config = _config_for_plan(plan)
        report("Estimating selected execution path")
        estimate = self.estimate_model(
            analysis,
            hw,
            config,
            resolve_base_model=True,
            recommend_runtime=True,
        )
        # Artifact preparation needs only the runtime family. Resolve the final
        # launch after the local file and runtime capability are available.
        artifact = self._prepare_plan_artifact(plan, plan.runtime, report)
        report("Selecting compute backend")
        selection = self.select_runtime_backend(hw)
        if plan.backend_selection is not None:
            from jaull.runtime.device_matching import selected_accelerator_matches

            requested = plan.backend_selection
            selection = _selection_for_requested_backend(selection, requested.selected_backend)
            if requested.selected_backend is not ComputeBackend.CPU and (
                selection.selected_accelerator is None
                or (requested.selected_accelerator is not None and not selected_accelerator_matches(
                    requested.selected_accelerator, selection.selected_accelerator,
                ))
            ):
                raise ExecutionPlanningError(
                    "The selected accelerator/backend is no longer confirmed. "
                    "Reopen Paths or start a new search; no fallback was performed."
                )
        report("Checking runtime readiness")
        if plan.runtime_family is RuntimeName.TRANSFORMERS:
            pytorch_capability = self.inspect_pytorch_runtime()
            readiness = self.evaluate_pytorch_execution_readiness(
                selection=selection,
                runtime_capability=pytorch_capability,
                requires_bitsandbytes=any(
                    flag.name == "quantization"
                    and flag.value in {"4bit", "8bit"}
                    for flag in plan.runtime.flags
                ),
            )
            runtime_capability: RuntimeCapability = pytorch_capability
        else:
            llama_capability = self.inspect_llama_cpp_runtime(selection=selection)
            runtime_capability = llama_capability
            readiness = self.evaluate_execution_readiness(
                selection=selection,
                runtime_capability=llama_capability,
            )
        benchmark_capability = None
        if for_benchmark and plan.runtime_family is RuntimeName.LLAMA_CPP:
            from jaull.runtime.llama_bench_capability import inspect_llama_bench

            benchmark_capability = inspect_llama_bench(
                backend=self._host_execution_backend(),
                llama_bench_path=self._resolved_llama_cpp_installation().llama_bench,
                timeout_seconds=min(self.llama_bench_timeout_seconds, 30.0),
                allow_empty_workload_probe=True,
            )
        resolved_runtime = self.plan_launch(
            runtime=plan.runtime_family, estimate=estimate, hardware=hw,
            local_artifact=artifact, backend_selection=selection,
            runtime_capability=runtime_capability,
            execution_readiness=readiness,
            overrides=_execution_overrides_for_plan(plan),
            benchmark_capability=benchmark_capability,
        )
        variant = plan.artifact.model_copy(
            update={
                "revision": artifact.revision,
                "filename": artifact.filename,
                "size_bytes": artifact.size_bytes,
                "quantization": artifact.quantization or plan.artifact.quantization,
                "sha256": artifact.sha256,
            }
        )
        prepared = self.plan_execution(
            model_identity=plan.model_identity,
            artifact=variant,
            runtime=plan.runtime_family,
            estimate=estimate,
            hardware=hw,
            launch=resolved_runtime,
            backend_selection=selection,
            runtime_capability=runtime_capability,
            execution_readiness=readiness,
        )
        return PreparedExecutionPlan(plan=prepared, artifact=artifact)

    def _prepare_plan_artifact(
        self,
        plan: ExecutionPlan,
        runtime: RuntimeRecommendation,
        report_step: Callable[[str], None],
    ) -> ModelArtifact:
        if runtime.runtime is RuntimeName.TRANSFORMERS:
            report_step("Preparing Transformers runtime")
            return plan.artifact.to_model_artifact()

        report_step(
            f"Resolve artifact for {plan.artifact.repo_id}"
            + (f" ({plan.artifact.quantization})" if plan.artifact.quantization else "")
        )
        artifact = self.resolve_artifact(
            repo_id=plan.artifact.repo_id,
            quantization=plan.artifact.quantization,
            revision=plan.artifact.revision,
        )
        from jaull.advisor.quality import check_selected_artifact

        try:
            check_selected_artifact(artifact, plan.artifact)
        except ValueError as exc:
            raise ExecutionPlanningError(str(exc)) from exc
        if not artifact.is_downloaded:
            report_step("Downloading artifact")
            artifact = self.download_artifact(artifact, DownloadProgressReporter(report_step))
        else:
            report_step(f"Reuse local artifact {artifact.filename}")
        report_step("Verifying artifact")
        artifact = self.verify_artifact(artifact, full=True)
        try:
            check_selected_artifact(artifact, plan.artifact)
        except ValueError as exc:
            raise ExecutionPlanningError(str(exc)) from exc
        report_step("Model ready")
        return artifact

    def compare_benchmarks(
        self,
        *,
        model_identity: ModelIdentity,
        records: list[BenchmarkRecord],
    ) -> BenchmarkComparison:
        from jaull.evaluation.benchmark_comparison import compare_benchmark_records

        return compare_benchmark_records(
            model_identity=model_identity,
            records=records,
        )

    def compare_saved_benchmarks_for_recommendation(
        self,
        recommendation: ModelRecommendation,
    ) -> BenchmarkComparison:
        model_identity = self.resolve_model_identity(recommendation)
        return self.compare_benchmarks(
            model_identity=model_identity,
            records=self.benchmark_records_for_model(model_identity),
        )

    # ------------------------------------------------------------------
    # Composition helpers
    # ------------------------------------------------------------------
    def _artifacts(self) -> ArtifactService:
        """Return the configured ``ArtifactService`` or build a lazy default.

        Direct constructions like ``AdvisorService(services=...)`` do not
        supply an ``ArtifactService``; instead of failing, we lazy-build one
        from the same ``hf_client``. Uses ``object.__setattr__`` because the
        dataclass is frozen — the mutation is a one-time memoisation, not
        semantic change.
        """
        if self.artifacts is not None:
            return self.artifacts
        fresh = ArtifactService(
            resolver=HuggingFaceArtifactResolver(self.services.hf_client),
            storage=ArtifactStorage(),
            history=_artifact_history(),
        )
        object.__setattr__(self, "artifacts", fresh)
        return fresh

    @staticmethod
    def _benchmark_matches_model(
        record: BenchmarkRecord,
        model_identity: ModelIdentity,
    ) -> bool:
        artifact = record.artifact
        if (
            model_identity.canonical_repo_id
            and logical_model_repo_key(artifact.repo_id)
            == logical_model_repo_key(model_identity.canonical_repo_id)
        ):
            return True
        model_name = model_identity.model_name.casefold()
        values = [
            artifact.repo_id.casefold(),
            artifact.filename.casefold(),
        ]
        return any(model_name in value for value in values)

    def _llama_cpp_runner(self) -> LlamaCppRunner:
        """Return a configured llama.cpp runner, constructing it only when used."""
        if self.llama_cpp_runner is not None:
            return self.llama_cpp_runner
        from jaull.execution.errors import ExecutableNotFoundError
        from jaull.execution.host import HostExecutionBackend
        from jaull.runtime.llama_cpp_runner import LlamaCppRunner

        installation = self._resolved_llama_cpp_installation()
        if installation.llama_cli is None:
            raise ExecutableNotFoundError(
                installation.discovery.message or "llama-cli executable not found."
            )
        fresh = LlamaCppRunner(
            backend=HostExecutionBackend(),
            llama_cli_path=installation.llama_cli,
            timeout_seconds=self.llama_cli_timeout_seconds,
        )
        object.__setattr__(self, "llama_cpp_runner", fresh)
        return fresh

    def _transformers_runner(self) -> TransformersRunner:
        """Return a configured Transformers runner, constructing it only when used."""
        if self.transformers_runner is not None:
            return self.transformers_runner
        from jaull.runtime.transformers_runner import TransformersRunner

        installation = self._resolved_pytorch_installation()
        fresh = TransformersRunner(
            backend=self._host_execution_backend(),
            python_executable=installation.python_executable,
            timeout_seconds=self.transformers_timeout_seconds,
        )
        object.__setattr__(self, "transformers_runner", fresh)
        return fresh

    def _host_execution_backend(self) -> ExecutionBackendProtocol:
        from jaull.execution.host import HostExecutionBackend

        return HostExecutionBackend()

    def _experiment_store(self) -> ExperimentStore:
        if self.experiment_store is not None:
            return self.experiment_store
        from jaull.experiments.storage import ExperimentStore

        fresh = ExperimentStore()
        object.__setattr__(self, "experiment_store", fresh)
        return fresh

    def _experiment_runner(self) -> ExperimentRunner:
        if self.experiment_runner is not None:
            return self.experiment_runner
        from jaull.execution.host import HostExecutionBackend
        from jaull.experiments.runner import ExperimentRunner

        fresh = ExperimentRunner(
            execution_backend=HostExecutionBackend(),
            llama_cpp_runner=self._llama_cpp_runner(),
            transformers_runner=self._transformers_runner(),
            store=self._experiment_store(),
            llama_cli_path=self._resolved_llama_cpp_installation().llama_cli,
            python_executable=self._resolved_pytorch_installation().python_executable,
            runtime_locator=self._runtime_locator(),
            capability_timeout_seconds=self.llama_cli_timeout_seconds,
        )
        object.__setattr__(self, "experiment_runner", fresh)
        return fresh

    def _llama_bench_runner(self) -> LlamaBenchRunner:
        if self.llama_bench_runner is not None:
            return self.llama_bench_runner
        from jaull.benchmarks.errors import BenchmarkUnavailableError
        from jaull.runtime.llama_bench_runner import LlamaBenchRunner

        installation = self._resolved_llama_cpp_installation()
        if installation.llama_bench is None:
            raise BenchmarkUnavailableError(
                installation.discovery.message or "llama-bench executable not found."
            )
        fresh = LlamaBenchRunner(
            backend=self._host_execution_backend(),
            llama_bench_path=installation.llama_bench,
        )
        object.__setattr__(self, "llama_bench_runner", fresh)
        return fresh

    def _transformers_benchmark_runner(self) -> TransformersBenchmarkRunner:
        if self.transformers_benchmark_runner is not None:
            return self.transformers_benchmark_runner
        from jaull.runtime.transformers_benchmark_runner import (
            TransformersBenchmarkRunner,
        )

        installation = self._resolved_pytorch_installation()
        fresh = TransformersBenchmarkRunner(
            backend=self._host_execution_backend(),
            python_executable=installation.python_executable,
        )
        object.__setattr__(self, "transformers_benchmark_runner", fresh)
        return fresh

    def _quality_store(self) -> QualityEvidenceStore:
        if self.quality_store is not None:
            return self.quality_store
        from jaull.evaluation.quality_storage import QualityEvidenceStore

        fresh = QualityEvidenceStore()
        object.__setattr__(self, "quality_store", fresh)
        return fresh

    def _benchmark_store(self) -> BenchmarkStore:
        if self.benchmark_store is not None:
            return self.benchmark_store
        from jaull.benchmarks.storage import BenchmarkStore

        fresh = BenchmarkStore()
        object.__setattr__(self, "benchmark_store", fresh)
        return fresh

    def _case_store(self) -> CaseStore:
        if self.case_store is not None:
            return self.case_store
        from jaull.cases.storage import CaseStore

        fresh = CaseStore()
        object.__setattr__(self, "case_store", fresh)
        return fresh

    def _benchmark_matrix_runner(self) -> BenchmarkMatrixRunner:
        if self.benchmark_matrix_runner is not None:
            return self.benchmark_matrix_runner
        from jaull.benchmarks.matrix import BenchmarkMatrixRunner

        fresh = BenchmarkMatrixRunner(
            execution_backend=self._host_execution_backend(),
            llama_bench_runner=self._llama_bench_runner(),
            store=self._benchmark_store(),
            llama_bench_path=self._resolved_llama_cpp_installation().llama_bench,
            capability_timeout_seconds=min(self.llama_bench_timeout_seconds, 30.0),
        )
        object.__setattr__(self, "benchmark_matrix_runner", fresh)
        return fresh

    def _runtime_locator(self) -> RuntimeLocator:
        if self.runtime_locator is not None:
            return self.runtime_locator
        from jaull.runtime.locator import RuntimeLocator, RuntimeLocatorConfig

        fresh = RuntimeLocator(
            config=RuntimeLocatorConfig(
                llama_cli_path=self.llama_cli_path,
                llama_bench_path=self.llama_bench_path,
                python_executable=self.python_executable,
            )
        )
        object.__setattr__(self, "runtime_locator", fresh)
        return fresh

    def _resolved_llama_cpp_installation(self) -> LlamaCppInstallation:
        if self.llama_cpp_installation is not None:
            return self.llama_cpp_installation
        installation = self._runtime_locator().resolve_llama_cpp()
        object.__setattr__(self, "llama_cpp_installation", installation)
        return installation

    def _resolved_pytorch_installation(self) -> PyTorchInstallation:
        if self.pytorch_installation is not None:
            return self.pytorch_installation
        installation = self._runtime_locator().resolve_pytorch()
        object.__setattr__(self, "pytorch_installation", installation)
        return installation

    def _select_llama_cpp_installation(
        self,
        *,
        selection: RuntimeBackendSelection,
        backend: ExecutionBackendProtocol,
    ) -> LlamaCppInstallation:
        from jaull.runtime.llama_cpp_capability import (
            evaluate_execution_readiness,
            inspect_llama_cpp_runtime,
        )

        readiness_by_cli: dict[str, ExecutionReadinessStatus] = {}
        for installation in self._runtime_locator().discover_llama_cpp():
            if installation.llama_cli is None:
                continue
            capability = inspect_llama_cpp_runtime(
                backend=backend,
                llama_cli_path=installation.llama_cli,
                timeout_seconds=self.llama_cli_timeout_seconds,
            )
            readiness = evaluate_execution_readiness(
                selection=selection,
                runtime_capability=capability,
            )
            readiness_by_cli[installation.llama_cli] = readiness.status
        selected = self._runtime_locator().select_llama_cpp(
            requested_backend=selection.selected_backend,
            readiness_by_cli=readiness_by_cli,
        )
        if selected.llama_cli is not None:
            previous = self.llama_cpp_installation
            if previous is not None and (
                previous.llama_cli != selected.llama_cli
                or previous.llama_bench != selected.llama_bench
            ):
                from jaull.benchmarks.matrix import BenchmarkMatrixRunner
                from jaull.experiments.runner import ExperimentRunner
                from jaull.runtime.llama_bench_runner import LlamaBenchRunner
                from jaull.runtime.llama_cpp_runner import LlamaCppRunner

                cli_changed = previous.llama_cli != selected.llama_cli
                bench_changed = previous.llama_bench != selected.llama_bench
                for name, kind, changed in (
                    ("llama_cpp_runner", LlamaCppRunner, cli_changed),
                    ("llama_bench_runner", LlamaBenchRunner, bench_changed),
                    ("experiment_runner", ExperimentRunner, cli_changed),
                    ("benchmark_matrix_runner", BenchmarkMatrixRunner, bench_changed),
                ):
                    if changed and isinstance(getattr(self, name), kind):
                        object.__setattr__(self, name, None)
            object.__setattr__(self, "llama_cpp_installation", selected)
        return selected

    def _make_range_client(self) -> HttpRangeClient | None:
        factory = self.services.range_client_factory
        if factory is None:
            return None
        client = factory()
        return client  # type: ignore[return-value]

    def _cached_model_analysis(self, candidate: ModelCandidate) -> ModelAnalysis | None:
        cache = self.services.model_analysis_cache
        if cache is None:
            return None
        return cache.get(candidate)

    def _inspect_model_live(self, repo_id: str) -> ModelAnalysis:
        return self.services.inspect_model(repo_id, client=self.services.hf_client)

    def _store_model_analysis(
        self, candidate: ModelCandidate, analysis: ModelAnalysis
    ) -> None:
        cache = self.services.model_analysis_cache
        if cache is None:
            return
        cache.put(candidate, analysis)

    # ------------------------------------------------------------------
    # Factories
    # ------------------------------------------------------------------
    @classmethod
    def default(
        cls,
        *,
        llama_cli_path: str | Path | None = None,
        llama_cli_timeout_seconds: float = 300.0,
        transformers_timeout_seconds: float = 900.0,
        python_executable: str | Path | None = None,
        pytorch_probe_timeout_seconds: float = 45.0,
        llama_bench_path: str | Path | None = None,
        llama_bench_timeout_seconds: float = 900.0,
        runtime_locator: RuntimeLocator | None = None,
        model_analysis_cache: ModelAnalysisCacheProtocol | None = None,
    ) -> AdvisorService:
        """Production wiring: real HF client, real hardware probes, real estimator."""
        services = ServiceContainer.default()
        if model_analysis_cache is not None:
            services = replace(services, model_analysis_cache=model_analysis_cache)
        artifacts = ArtifactService(
            resolver=HuggingFaceArtifactResolver(services.hf_client),
            storage=ArtifactStorage(),
            history=_artifact_history(),
        )
        return cls(
            services=services,
            artifacts=artifacts,
            llama_cli_path=llama_cli_path,
            llama_cli_timeout_seconds=llama_cli_timeout_seconds,
            transformers_timeout_seconds=transformers_timeout_seconds,
            python_executable=python_executable,
            pytorch_probe_timeout_seconds=pytorch_probe_timeout_seconds,
            llama_bench_path=llama_bench_path,
            llama_bench_timeout_seconds=llama_bench_timeout_seconds,
            runtime_locator=runtime_locator,
        )

    @classmethod
    def build(
        cls,
        *,
        hf_client: HfClientProtocol,
        detect_hardware: DetectHardwareFn,
        inspect_model: InspectModelFn,
        estimate_memory: EstimateMemoryFn,
        collect_diagnostics: DiagnosticsFn = _default_diagnostics,
        artifacts: ArtifactService | None = None,
        llama_cpp_runner: LlamaCppRunner | None = None,
        transformers_runner: TransformersRunner | None = None,
        experiment_runner: ExperimentRunner | None = None,
        experiment_store: ExperimentStore | None = None,
        llama_bench_runner: LlamaBenchRunner | None = None,
        transformers_benchmark_runner: TransformersBenchmarkRunner | None = None,
        benchmark_matrix_runner: BenchmarkMatrixRunner | None = None,
        benchmark_store: BenchmarkStore | None = None,
        case_store: CaseStore | None = None,
        llama_cli_path: str | Path | None = None,
        llama_cli_timeout_seconds: float = 300.0,
        transformers_timeout_seconds: float = 900.0,
        python_executable: str | Path | None = None,
        pytorch_probe_timeout_seconds: float = 45.0,
        llama_bench_path: str | Path | None = None,
        llama_bench_timeout_seconds: float = 900.0,
        runtime_locator: RuntimeLocator | None = None,
        model_analysis_cache: ModelAnalysisCacheProtocol | None = None,
    ) -> AdvisorService:
        """Test wiring: assemble a ServiceContainer from callables and wrap it."""
        from jaull.discovery.search_client import HfSearchClient
        from jaull.recommendation.capability import MetadataCapabilityAnalyzer

        services = ServiceContainer(
            hf_client=hf_client,
            search_client=HfSearchClient(),
            detect_hardware=detect_hardware,
            inspect_model=inspect_model,
            estimate_memory=estimate_memory,
            capability_analyzer=MetadataCapabilityAnalyzer(),
            range_client_factory=None,
            model_analysis_cache=model_analysis_cache,
        )
        return cls(
            services=services,
            collect_diagnostics=collect_diagnostics,
            artifacts=artifacts,
            llama_cpp_runner=llama_cpp_runner,
            transformers_runner=transformers_runner,
            experiment_runner=experiment_runner,
            experiment_store=experiment_store,
            llama_bench_runner=llama_bench_runner,
            transformers_benchmark_runner=transformers_benchmark_runner,
            benchmark_matrix_runner=benchmark_matrix_runner,
            benchmark_store=benchmark_store,
            case_store=case_store,
            llama_cli_path=llama_cli_path,
            llama_cli_timeout_seconds=llama_cli_timeout_seconds,
            transformers_timeout_seconds=transformers_timeout_seconds,
            python_executable=python_executable,
            pytorch_probe_timeout_seconds=pytorch_probe_timeout_seconds,
            llama_bench_path=llama_bench_path,
            llama_bench_timeout_seconds=llama_bench_timeout_seconds,
            runtime_locator=runtime_locator,
        )


def _readiness_for_plan_variant(
    *,
    runtime: RuntimeRecommendation,
    selection: RuntimeBackendSelection | None,
    capability: RuntimeCapability | None,
) -> ExecutionReadiness | None:
    if selection is None or capability is None:
        return None
    if runtime.runtime is RuntimeName.TRANSFORMERS and isinstance(
        capability, PyTorchRuntimeCapability
    ):
        from jaull.runtime.pytorch_capability import evaluate_pytorch_execution_readiness
        from jaull.runtime.transformers_quantization import requires_bitsandbytes

        requires_bnb = any(
            flag.name == "quantization" and requires_bitsandbytes(flag.value)
            for flag in runtime.flags
        )
        return evaluate_pytorch_execution_readiness(
            selection=selection,
            runtime_capability=capability,
            requires_bitsandbytes=requires_bnb,
        )
    if runtime.runtime is RuntimeName.LLAMA_CPP and isinstance(
        capability, LlamaCppRuntimeCapability
    ):
        from jaull.runtime.llama_cpp_capability import evaluate_execution_readiness

        return evaluate_execution_readiness(
            selection=selection,
            runtime_capability=capability,
        )
    return None


def _readiness_for_artifact(
    readiness: ExecutionReadiness | None,
    artifact: ArtifactVariant,
    *,
    artifact_downloaded: bool | None,
) -> ExecutionReadiness | None:
    if readiness is None:
        return None
    if artifact.format is ArtifactVariantFormat.GGUF and (artifact.file_count or 0) > 1:
        count = artifact.file_count
        return readiness.model_copy(
            update={
                "status": ExecutionReadinessStatus.NOT_READY,
                "reason": ExecutionReadinessReason.ARTIFACT_UNSUPPORTED,
                "message": (
                    f"GGUF variant {artifact.quantization!r} is multipart ({count} files). "
                    "Multipart GGUF is not supported."
                ),
            }
        )
    if readiness.status is not ExecutionReadinessStatus.READY:
        return readiness
    if artifact.format is ArtifactVariantFormat.GGUF and artifact_downloaded is True:
        return readiness
    return readiness.model_copy(
        update={
            "status": ExecutionReadinessStatus.PREPARABLE,
            "reason": ExecutionReadinessReason.ARTIFACT_PREPARATION_REQUIRED,
            "message": (
                "The execution runtime is ready; model files will be reused from "
                "local storage or downloaded from Hugging Face before execution."
            ),
        }
    )


def _shared_memory_vulkan_selection(
    hardware: HardwareProfile | None,
    selection: RuntimeBackendSelection | None,
) -> RuntimeBackendSelection | None:
    if hardware is None or selection is None:
        return None
    candidate = _selection_for_requested_backend(selection, ComputeBackend.VULKAN)
    accelerator = candidate.selected_accelerator
    matching_profiles = [
        item for item in hardware.accelerators
        if item.shared_memory
        and item.type is AcceleratorType.INTEGRATED
        and any(
            backend.backend is ComputeBackend.VULKAN
            and backend.availability is BackendAvailability.AVAILABLE
            for backend in item.backends
        )
    ]
    if accelerator is not None:
        stable_identity = (
            ("uuid", accelerator.uuid),
            ("pci_bus_id", accelerator.pci_bus_id),
            ("vendor_id", accelerator.vendor_id),
            ("device_id", accelerator.device_id),
        )
        known_identity = [(field, value) for field, value in stable_identity if value]
        if known_identity:
            matching_profiles = [
                item for item in matching_profiles
                if all(getattr(item, field) == value for field, value in known_identity)
            ]
        else:
            same_name = [item for item in matching_profiles if item.name == accelerator.name]
            matching_profiles = same_name if len(same_name) == 1 else []
    if (
        candidate.selected_backend is not ComputeBackend.VULKAN
        or accelerator is None
        or not accelerator.shared_memory
        or accelerator.type is not AcceleratorType.INTEGRATED
        or len(matching_profiles) != 1
    ):
        return None
    return candidate


def _vulkan_offload_runtime(runtime: RuntimeRecommendation) -> RuntimeRecommendation:
    flags = [flag for flag in runtime.flags if flag.name != "--n-gpu-layers"]
    flags.append(
        RuntimeFlag(
            name="--n-gpu-layers",
            value="-1",
            source=RuntimeFlagSource.HARDWARE,
            explanation=(
                "This explicit Vulkan path requests all llama.cpp layers for offload; "
                "the hardware and runtime preflight must confirm the target device."
            ),
        )
    )
    preview = runtime.command_preview
    if preview is not None:
        if re.search(r"--n-gpu-layers\s+\S+", preview):
            preview = re.sub(r"--n-gpu-layers\s+\S+", "--n-gpu-layers -1", preview)
        else:
            preview = f"{preview} --n-gpu-layers -1"
    return runtime.model_copy(
        update={
            "flags": flags,
            "command_preview": preview,
            "reasons": [
                *runtime.reasons,
                "Explicit shared-memory Vulkan alternative; CPU plan remains available separately.",
            ],
        }
    )


@dataclass(frozen=True)
class _ServerSizingInputs:
    hardware: HardwareProfile
    selection: RuntimeBackendSelection
    base: InferenceConfiguration
    native: int | None
    estimate: Callable[[InferenceConfiguration], MemoryEstimate]
    #: Same estimate without re-reading metadata or a runtime recommendation, for searches.
    quick_estimate: Callable[[InferenceConfiguration], MemoryEstimate]


def _artifact_history() -> ArtifactHistoryProtocol:
    """The Hugging Face history used to tell an older published file from an unknown one."""
    import os

    from huggingface_hub import HfApi

    from jaull.huggingface.artifact_history import HuggingFaceArtifactHistory

    return HuggingFaceArtifactHistory(HfApi(token=os.environ.get("HF_TOKEN")))


def _selection_for_requested_backend(
    selection: RuntimeBackendSelection,
    backend: ComputeBackend,
) -> RuntimeBackendSelection:
    if selection.selected_backend is backend:
        return selection
    candidate = next(
        (item for item in selection.alternatives if item.backend is backend),
        None,
    )
    if candidate is None:
        return selection.model_copy(
            update={
                "selected_backend": backend,
                "selected_accelerator": None,
                "backend_info": None,
                "reason": RuntimeBackendSelectionReason.NO_USABLE_ACCELERATOR,
            }
        )
    return RuntimeBackendSelection(
        selected_backend=backend,
        selected_accelerator=candidate.accelerator,
        reason=candidate.reason,
        backend_info=candidate.backend_info,
        alternatives=[
            item for item in selection.alternatives if item.backend is not backend
        ],
        notes=selection.notes,
    )


def _runtime_for_variant(variant: ArtifactVariant) -> RuntimeRecommendation:
    if variant.format is ArtifactVariantFormat.GGUF:
        return RuntimeRecommendation(
            runtime=RuntimeName.LLAMA_CPP,
            flags=[
                RuntimeFlag(
                    name="--n-gpu-layers",
                    value="0",
                    source=RuntimeFlagSource.POLICY,
                    explanation="Discovered GGUF plan defaults to CPU until prepared.",
                )
            ],
            confidence=EstimationConfidence.UNKNOWN,
            reasons=["Discovered GGUF artifact variant."],
        )
    return RuntimeRecommendation(
        runtime=RuntimeName.TRANSFORMERS,
        flags=[
            RuntimeFlag(
                name="device_map",
                value="cpu",
                source=RuntimeFlagSource.POLICY,
                explanation=(
                    "Discovered Transformers plan defaults to CPU until prepared."
                ),
            )
        ],
        confidence=EstimationConfidence.UNKNOWN,
        reasons=["Discovered Transformers artifact variant."],
    )


def _execution_overrides_for_plan(plan: ExecutionPlan) -> ExecutionOverrides:
    values: dict[str, int] = {}
    vulkan_path = (
        plan.backend_selection is not None
        and plan.backend_selection.selected_backend is ComputeBackend.VULKAN
    )
    for flag in plan.runtime.flags:
        user_setting = flag.source is RuntimeFlagSource.USER_INPUT
        if (
            flag.name in {"--ctx-size", "--n-gpu-layers"}
            and (user_setting or (vulkan_path and flag.name == "--n-gpu-layers"))
        ):
            try:
                values[flag.name] = int(flag.value)
            except ValueError as exc:
                raise ExecutionPlanningError(f"Invalid explicit {flag.name}: {flag.value}") from exc
    return ExecutionOverrides(
        context_size=values.get("--ctx-size"), n_gpu_layers=values.get("--n-gpu-layers"),
    )


def _config_for_plan(plan: ExecutionPlan) -> InferenceConfiguration:
    base = (
        plan.memory_prediction.inference_configuration
        if plan.memory_prediction is not None
        else InferenceConfiguration(context_length=4096)
    )
    precision = _precision(plan.artifact.precision)
    return base.model_copy(
        update={
            "quantization": plan.artifact.quantization,
            "precision": precision,
            "target_device": (
                TargetDevice.CPU
                if plan.backend_selection is not None
                and plan.backend_selection.selected_backend is ComputeBackend.CPU
                else base.target_device
            ),
            "context_length": (
                _execution_overrides_for_plan(plan).context_size or base.context_length
            ),
        }
    )


def _precision(value: str | None) -> WeightPrecision | None:
    if value is None:
        return None
    try:
        return WeightPrecision(value)
    except ValueError:
        return None


def _server_binary_sha256(binary: Path) -> str:
    try:
        with binary.open("rb") as stream:
            return file_digest(stream, "sha256").hexdigest()
    except OSError as exc:
        raise ExecutionPlanningError(
            f"Cannot verify llama-server at {binary}: {exc}. No model was launched."
        ) from exc


__all__ = ["AdvisorService", "CancelCheck", "DiagnosticsFn"]
