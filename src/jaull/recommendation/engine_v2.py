"""Evidence-based ranking over concrete execution plans."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any, NamedTuple

from pydantic import ValidationError

from jaull.domain.benchmarks import (
    BenchmarkRecord,
)
from jaull.domain.candidates import EvaluatedCandidate
from jaull.domain.capability_evidence import CapabilitySubject
from jaull.domain.enums import RepositoryType
from jaull.domain.estimation import (
    CompatibilityStatus,
    EstimationConfidence,
    MemoryEstimate,
)
from jaull.domain.execution_plans import (
    ArtifactVariant,
    ArtifactVariantFormat,
    ExecutionPlan,
    ModelIdentity,
    PlanCompatibilityStatus,
)
from jaull.domain.experiments import ExperimentRecord
from jaull.domain.gguf_variants import preferred_gguf_variants
from jaull.domain.hardware import HardwareProfile
from jaull.domain.inference import InferenceConfiguration, TargetDevice, WeightPrecision
from jaull.domain.licenses import LicenseCategory, classify_license
from jaull.domain.model import GgufVariant, ModelAnalysis
from jaull.domain.recommendation import (
    AssessmentLevel,
    ExternalEvaluationEvidence,
    HardConstraint,
    HardConstraintCode,
    PlanAssessment,
    RecommendationEvidence,
    RecommendationEvidenceCategory,
    RecommendationEvidenceSource,
)
from jaull.domain.requirements import RecommendationPriority, UseCase, UserRequirements
from jaull.domain.runtime import (
    ExecutionReadiness,
    ExecutionReadinessStatus,
    LlamaCppRuntimeCapability,
    PyTorchRuntimeCapability,
    RuntimeBackendSelection,
    RuntimeName,
    RuntimeRecommendation,
)
from jaull.domain.runtime_support import quantized_transformers_supported
from jaull.estimator.configuration import (
    lower_theoretical_confidence,
    select_configuration,
    transformers_precision_options,
)
from jaull.estimator.generation_speed import is_dense
from jaull.exceptions import JaullError
from jaull.execution_plans.quantization import packed_transformers_quantization_label
from jaull.execution_plans.service import build_execution_plan, resolve_model_identity
from jaull.recommendation import scoring
from jaull.recommendation.capability import CapabilitySignal, MetadataCapabilityAnalyzer
from jaull.recommendation.local_evidence import (
    assess_speed,
    matching_benchmark,
    matching_experiment,
    predict_cpu_speed,
)
from jaull.recommendation.policies import (
    READING_SPEED_TOKENS_PER_SECOND,
    experimental_ranking,
    has_confirmed_memory_compatibility,
)
from jaull.recommendation.quality import (
    QualityRecordIndex,
    assess_quality,
    index_quality_records,
)

EstimatePlanFn = Callable[[ModelAnalysis, InferenceConfiguration], MemoryEstimate]


@dataclass(frozen=True)
class PlanRankingContext:
    hardware: HardwareProfile | None = None
    backend_selection: RuntimeBackendSelection | None = None
    readiness_by_runtime: dict[RuntimeName, ExecutionReadiness] | None = None
    benchmark_records: Sequence[BenchmarkRecord] = ()
    experiment_records: Sequence[ExperimentRecord] = ()
    external_evaluations: Sequence[ExternalEvaluationEvidence] = ()
    quality_records: Sequence[dict[str, Any]] = ()

    @cached_property
    def quality_index(self) -> QualityRecordIndex:
        """Validate and digest each record once per ranking, not once per plan."""
        return index_quality_records(self.quality_records)


@dataclass(frozen=True)
class RankedPlan:
    evaluated: EvaluatedCandidate
    plan: ExecutionPlan
    assessment: PlanAssessment
    use_case: UseCase | None = None


def rank_execution_plans(
    evaluated: Sequence[EvaluatedCandidate],
    requirements: UserRequirements,
    *,
    context: PlanRankingContext | None = None,
    estimate_fn: EstimatePlanFn | None = None,
    limit: int | None = None,
) -> list[RankedPlan]:
    """Rank concrete execution plans with visible dimensions, not one magic score."""

    ctx = context or PlanRankingContext()
    ranked: list[RankedPlan] = []
    for item in evaluated:
        if item.failed or item.analysis is None:
            continue
        for plan in generate_execution_plans(
            item,
            requirements,
            context=ctx,
            estimate_fn=estimate_fn,
        ):
            assessment = assess_plan(
                item,
                plan,
                requirements,
                context=ctx,
            )
            ranked.append(RankedPlan(
                evaluated=item, plan=plan, assessment=assessment, use_case=requirements.use_case,
            ))
    ordered = sorted(
        ranked,
        key=lambda item: _ranking_key(
            item,
            requirements.priority,
            commercial_use_required=requirements.commercial_use_required is True,
        ),
    )
    ordered = _prioritize_confirmed_memory_fit(ordered)
    if limit is None:
        return ordered
    return ordered[:limit]


def generate_execution_plans(
    evaluated: EvaluatedCandidate,
    requirements: UserRequirements,
    *,
    context: PlanRankingContext | None = None,
    estimate_fn: EstimatePlanFn | None = None,
) -> list[ExecutionPlan]:
    if evaluated.analysis is None:
        return []
    ctx = context or PlanRankingContext()
    identity = resolve_model_identity(
        candidate=evaluated.candidate,
        analysis=evaluated.analysis,
    )
    if evaluated.analysis.classification.primary_type is RepositoryType.GGUF:
        return _gguf_plans(
            evaluated,
            identity,
            requirements,
            context=ctx,
            estimate_fn=estimate_fn,
        )
    if estimate_fn is None:
        return [_transformers_plan(evaluated, identity, context=ctx)]
    plans: list[ExecutionPlan] = []
    for precision in transformers_precision_options(evaluated.analysis):
        config = _config_for_variant(evaluated, requirements, precision=precision)
        if ctx.hardware is not None and not quantized_transformers_supported(ctx.hardware):
            config = config.model_copy(update={"target_device": TargetDevice.CPU})
        issue = None
        try:
            estimate = estimate_fn(evaluated.analysis, config)
        except JaullError as exc:
            estimate = None
            issue = f"Memory estimate unavailable for {precision.value}: {exc}"
        if (
            estimate is not None
            and precision in {WeightPrecision.INT4, WeightPrecision.INT8}
            and packed_transformers_quantization_label(evaluated.analysis.config) is None
        ):
            estimate = lower_theoretical_confidence(estimate)
        configured = evaluated.model_copy(
            update={
                "selected_configuration": config,
                "memory_estimate": estimate,
            }
        )
        plan = _transformers_plan(configured, identity, context=ctx)
        if issue is not None:
            plan = plan.model_copy(update={"warnings": [*plan.warnings, issue]})
        if not any(existing.plan_id == plan.plan_id for existing in plans):
            plans.append(plan)
    return plans


#: How the canonical repository was arrived at. A published result may be shown
#: for a repository the candidate *is*, or for a base model its own metadata
#: names. A repository guessed by stripping a suffix off a name is neither.
def _canonical_repo_is_confirmed(identity: ModelIdentity) -> bool:
    """Whether some evidence confirms *this* canonical repository by name.

    `logical_model_repo_id` will happily turn `org/Thing-7B-GGUF` into
    `org/Thing-7B`, and that guess is right often enough to be dangerous: it
    would hand a publisher's numbers to a repack nobody checked the lineage of.
    Metadata that names the base model, or a candidate that is the repository
    itself, are claims; a stripped suffix is a hunch.

    Three things this has to get right. The evidence must name the repository
    actually being matched, since metadata pointing at some *other* base model
    confirms nothing here. The answer cannot depend on the order the evidence
    happens to be in, because the list is ordinary model data that anything may
    append to. And the comparison must not strip suffixes: declaring
    `org/Thing-7B-GGUF` says the repack is the base, not that `org/Thing-7B`
    is — matching through `logical_model_repo_key` would let the very guess
    this rule rejects back in through the comparison.

    Casing is folded and nothing else. Two spellings of one repository are the
    same claim; two different names are two different claims.
    """
    from jaull.recommendation.capability_catalog import canonical_repo_is_confirmed

    return canonical_repo_is_confirmed(identity)


def _matching_evaluations(
    plan: ExecutionPlan,
    evaluations: Sequence[ExternalEvaluationEvidence],
) -> list[ExternalEvaluationEvidence]:
    """The published evidence that belongs to *this* plan's model, and no other.

    The context carries one catalogue for the whole ranking, so without this
    every plan would claim every result: a Qwen3 score would appear under a
    Mistral candidate, which is worse than showing nothing.

    Matching is on the logical model, not on the artifact. A publisher measured
    a model; a Q4_K_M repack of it is a different set of bytes that nobody
    evaluated, so what is attached here is evidence *about the model this plan
    would run*, and the interface has to say so. An entry that carries no
    subject cannot be attributed to anything and is dropped rather than
    spread across every row.
    """
    identity = plan.model_identity
    if identity.canonical_repo_id is None or not _canonical_repo_is_confirmed(identity):
        return []
    try:
        subject = CapabilitySubject(
            repo_id=identity.canonical_repo_id,
            variant=identity.variant,
        )
    except ValidationError:
        return []
    return [
        evaluation
        for evaluation in evaluations
        if getattr(evaluation, "subject", None) == subject
    ]


def assess_plan(
    evaluated: EvaluatedCandidate,
    plan: ExecutionPlan,
    requirements: UserRequirements,
    *,
    context: PlanRankingContext | None = None,
) -> PlanAssessment:
    ctx = context or PlanRankingContext()
    evidence = _base_evidence(evaluated, plan)
    capability = MetadataCapabilityAnalyzer().analyze(
        evaluated.candidate,
        evaluated.analysis,
    )
    evidence.extend(_capability_evidence(capability))
    hard = _hard_constraints(evaluated, plan, requirements)
    local_experiment = matching_experiment(plan, ctx.experiment_records)
    local_benchmark = matching_benchmark(plan, ctx.benchmark_records)
    if local_experiment is not None:
        evidence.append(
            RecommendationEvidence(
                category=RecommendationEvidenceCategory.LOCAL,
                key="validation",
                value="success" if local_experiment.observation.success else "failed",
                source=RecommendationEvidenceSource.LOCAL_EXPERIMENT,
                confidence=EstimationConfidence.HIGH,
                observed=True,
                provenance={
                    "experiment_id": local_experiment.identity.experiment_id,
                    "artifact_identity": "metadata_match",
                },
            )
        )
    if local_benchmark is not None:
        evidence.append(
            RecommendationEvidence(
                category=RecommendationEvidenceCategory.LOCAL,
                key="benchmark",
                value=local_benchmark.observation.methodology or "unknown",
                source=RecommendationEvidenceSource.LOCAL_BENCHMARK,
                confidence=EstimationConfidence.HIGH,
                observed=True,
                provenance={
                    "benchmark_id": local_benchmark.identity.benchmark_id,
                    "methodology": local_benchmark.observation.methodology,
                    "scope": "recorded_microbenchmark",
                    "artifact_identity": "metadata_match",
                },
            )
        )

    measured_memory = _measured_memory(local_experiment, local_benchmark)
    # One authority for "valid speed evidence": assess_speed. A matched v1 record
    # stays visible (evidence above, references below) but never orders plans.
    speed = assess_speed(plan, requirements, ctx.benchmark_records)
    if (
        speed.applicable is None
        and evaluated.analysis is not None
        and is_dense(evaluated.analysis, plan.artifact.repo_id)
    ):
        predicted = predict_cpu_speed(plan, ctx.benchmark_records)
        if predicted is not None:
            speed = speed.model_copy(update={"predicted": predicted})
    measured_tps = speed.applicable.tokens_per_second if speed.applicable else None
    external = _matching_evaluations(plan, ctx.external_evaluations)
    evidence.extend(_external_evidence(external))

    if plan.execution_readiness is not None:
        evidence.append(
            RecommendationEvidence(
                category=RecommendationEvidenceCategory.EXECUTION,
                key="readiness",
                value=plan.execution_readiness.status.value,
                source=RecommendationEvidenceSource.EXECUTION_READINESS,
                confidence=EstimationConfidence.HIGH,
                observed=True,
            )
        )

    reasons = _reasons(evaluated, plan, local_experiment, local_benchmark, measured_memory)
    trade_offs = _trade_offs(plan, external)
    rejection_reasons = [constraint.message for constraint in hard]
    return PlanAssessment(
        plan_id=plan.plan_id,
        hard_constraints=hard,
        capability=_capability_level(capability),
        quality=assess_quality(
            plan, requirements, _capability_level(capability), ctx.quality_index,
            published=external,
        ),
        speed=speed,
        suitability=_suitability(evaluated, requirements),
        execution_fitness=_execution_fitness(plan),
        feasibility=_feasibility(plan),
        executability=_executability(plan),
        runtime_readiness=_runtime_readiness(plan),
        performance_evidence=(
            AssessmentLevel.STRONG if speed.applicable is not None else AssessmentLevel.UNKNOWN
        ),
        resource_evidence=(
            AssessmentLevel.STRONG
            if measured_memory is not None
            else _resource_evidence_from_estimate(plan)
        ),
        license_fit=_license_fit(evaluated, requirements),
        language_fit=_language_fit(evaluated, requirements),
        confidence=_confidence(evaluated, plan),
        evidence=evidence,
        external_evaluations=external,
        reasons=_with_capability_reasons(reasons, capability),
        trade_offs=_with_capability_trade_offs(trade_offs, capability),
        rejection_reasons=rejection_reasons,
        measured_memory_bytes=measured_memory,
        estimated_memory_bytes=(
            plan.memory_prediction.total_bytes if plan.memory_prediction else None
        ),
        measured_generation_tokens_per_second=measured_tps,
        local_experiment_id=(
            local_experiment.identity.experiment_id if local_experiment is not None else None
        ),
        local_benchmark_id=(
            local_benchmark.identity.benchmark_id if local_benchmark is not None else None
        ),
    )


def _gguf_plans(
    evaluated: EvaluatedCandidate,
    identity: ModelIdentity,
    requirements: UserRequirements,
    *,
    context: PlanRankingContext,
    estimate_fn: EstimatePlanFn | None,
) -> list[ExecutionPlan]:
    analysis = evaluated.analysis
    if analysis is None:
        return []
    variants = _ordered_gguf_variants(
        preferred_gguf_variants(analysis.classification.gguf_variants),
        requirements.priority,
    )
    from jaull.estimator.policies import MAX_GGUF_PLAN_VARIANTS

    selected = (
        evaluated.selected_configuration.quantization
        if evaluated.selected_configuration else None
    )
    chosen = next((variant for variant in variants if variant.quantization == selected), None)
    variants = variants[:MAX_GGUF_PLAN_VARIANTS]
    if chosen is not None and chosen not in variants:
        variants[-1:] = [chosen]
    if estimate_fn is None:
        selected = (
            evaluated.selected_configuration.quantization
            if evaluated.selected_configuration
            else None
        )
        selected_variants = [variant for variant in variants if variant.quantization == selected]
        variants = selected_variants or variants[:1]
    plans: list[ExecutionPlan] = []
    for variant in variants:
        config = _config_for_variant(evaluated, requirements, quantization=variant.quantization)
        issue = None
        try:
            estimate = (
                estimate_fn(analysis, config)
                if estimate_fn is not None else evaluated.memory_estimate
            )
        except JaullError as exc:
            estimate = None
            issue = f"Memory estimate unavailable for {variant.quantization}: {exc}"
        artifact = ArtifactVariant(
            model_identity=identity,
            repo_id=evaluated.repo_id,
            revision="main",
            format=ArtifactVariantFormat.GGUF,
            filename=variant.files[0].path if variant.files else None,
            sha256=variant.sha256,
            size_bytes=variant.total_bytes,
            file_count=len(variant.files),
            quantization=variant.quantization,
            source="analysis",
            compatible_runtimes=[RuntimeName.LLAMA_CPP],
            confidence=identity.confidence,
            evidence=list(identity.evidence),
        )
        plan = build_execution_plan(
            model_identity=identity,
            artifact=artifact,
            runtime=(
                estimate.runtime_recommendation
                if estimate is not None and estimate.runtime_recommendation is not None
                else _runtime_for_artifact(artifact)
            ),
            memory_prediction=estimate,
            hardware=context.hardware,
            backend_selection=context.backend_selection,
            execution_readiness=_readiness_for(RuntimeName.LLAMA_CPP, context),
        )
        if issue is not None:
            plan = plan.model_copy(update={"warnings": [*plan.warnings, issue]})
        readiness = _readiness_for(RuntimeName.LLAMA_CPP, context)
        if (
            readiness is not None
            and plan.backend_selection is not None
            and isinstance(readiness.runtime_capability, LlamaCppRuntimeCapability)
            and readiness.selection.selected_backend is not plan.backend_selection.selected_backend
        ):
            from jaull.runtime.llama_cpp_capability import evaluate_execution_readiness

            readiness = evaluate_execution_readiness(
                selection=plan.backend_selection,
                runtime_capability=readiness.runtime_capability,
            )
        plans.append(plan.model_copy(update={"execution_readiness": readiness}))
    return plans


def _transformers_plan(
    evaluated: EvaluatedCandidate,
    identity: ModelIdentity,
    *,
    context: PlanRankingContext,
) -> ExecutionPlan:
    analysis = evaluated.analysis
    config = evaluated.selected_configuration
    packed_quantization = packed_transformers_quantization_label(
        analysis.config if analysis is not None else None
    )
    precision = None
    if packed_quantization is None and config is not None and config.precision:
        precision = config.precision.value
    filenames = {file.path for file in analysis.files} if analysis is not None else set()
    format_ = (
        ArtifactVariantFormat.SAFETENSORS
        if any(name.endswith(".safetensors") for name in filenames)
        else ArtifactVariantFormat.TRANSFORMERS
    )
    artifact = ArtifactVariant(
        model_identity=identity,
        repo_id=evaluated.repo_id,
        revision="main",
        format=format_,
        filename=evaluated.repo_id,
        size_bytes=analysis.total_size_bytes if analysis is not None else None,
        quantization=packed_quantization,
        precision=precision,
        source="analysis",
        compatible_runtimes=[RuntimeName.TRANSFORMERS],
        confidence=identity.confidence,
        evidence=list(identity.evidence),
    )
    runtime = (
        evaluated.memory_estimate.runtime_recommendation
        if evaluated.memory_estimate is not None
        and evaluated.memory_estimate.runtime_recommendation is not None
        else _runtime_for_artifact(artifact)
    )
    plan = build_execution_plan(
        model_identity=identity,
        artifact=artifact,
        runtime=runtime,
        memory_prediction=evaluated.memory_estimate,
        hardware=context.hardware,
        backend_selection=context.backend_selection,
        execution_readiness=_transformers_readiness(runtime=runtime, context=context),
    )
    readiness = _transformers_readiness(
        runtime=runtime,
        context=context,
        selection=plan.backend_selection,
    )
    return plan.model_copy(update={"execution_readiness": readiness})


def _config_for_variant(
    evaluated: EvaluatedCandidate,
    requirements: UserRequirements,
    *,
    quantization: str | None = None,
    precision: WeightPrecision | None = None,
) -> InferenceConfiguration:
    if evaluated.selected_configuration is not None:
        return evaluated.selected_configuration.model_copy(
            update={
                "quantization": quantization,
                "precision": precision,
            }
        )
    base = InferenceConfiguration(
        context_length=requirements.desired_context,
        concurrent_users=requirements.concurrent_users,
    )
    if evaluated.analysis is not None and evaluated.memory_estimate is not None:
        estimate = evaluated.memory_estimate

        def reuse_estimate(
            analysis: ModelAnalysis,
            config: InferenceConfiguration,
        ) -> MemoryEstimate:
            del analysis, config
            return estimate

        choice = select_configuration(
            evaluated.analysis,
            requirements,
            reuse_estimate,
        )
        base = choice.configuration or base
    return base.model_copy(update={"quantization": quantization, "precision": precision})


def _ordered_gguf_variants(
    variants: Sequence[GgufVariant],
    priority: RecommendationPriority,
) -> list[GgufVariant]:
    ladder = _quantization_ladder(priority)
    rank = {name: index for index, name in enumerate(ladder)}
    return sorted(
        variants,
        key=lambda variant: (
            rank.get(variant.quantization.upper(), len(rank)),
            variant.total_bytes if variant.total_bytes is not None else float("inf"),
            variant.quantization,
        ),
    )


def _quantization_ladder(priority: RecommendationPriority) -> tuple[str, ...]:
    from jaull.estimator import policies

    return policies.QUANTIZATION_LADDERS[priority]


def _runtime_for_artifact(artifact: ArtifactVariant) -> RuntimeRecommendation:
    runtime = (
        RuntimeName.LLAMA_CPP
        if artifact.format is ArtifactVariantFormat.GGUF
        else RuntimeName.TRANSFORMERS
    )
    return RuntimeRecommendation(
        runtime=runtime,
        reasons=[f"{artifact.format.value} artifact is compatible with {runtime.value}."],
        confidence=artifact.confidence,
    )


def _readiness_for(
    runtime: RuntimeName,
    context: PlanRankingContext,
) -> ExecutionReadiness | None:
    if context.readiness_by_runtime is None:
        return None
    return context.readiness_by_runtime.get(runtime)


def _transformers_readiness(
    *,
    runtime: RuntimeRecommendation,
    context: PlanRankingContext,
    selection: RuntimeBackendSelection | None = None,
) -> ExecutionReadiness | None:
    readiness = _readiness_for(RuntimeName.TRANSFORMERS, context)
    if readiness is None:
        return readiness
    if not _requires_bitsandbytes(runtime) and (
        selection is None or selection.selected_backend is readiness.selection.selected_backend
    ):
        return readiness
    if not isinstance(readiness.runtime_capability, PyTorchRuntimeCapability):
        return readiness
    from jaull.runtime.pytorch_capability import evaluate_pytorch_execution_readiness

    return evaluate_pytorch_execution_readiness(
        selection=selection or readiness.selection,
        runtime_capability=readiness.runtime_capability,
        requires_bitsandbytes=_requires_bitsandbytes(runtime),
    )


def _requires_bitsandbytes(runtime: RuntimeRecommendation) -> bool:
    from jaull.runtime.transformers_quantization import requires_bitsandbytes

    return any(
        flag.name == "quantization" and requires_bitsandbytes(flag.value)
        for flag in runtime.flags
    )


def _hard_constraints(
    evaluated: EvaluatedCandidate,
    plan: ExecutionPlan,
    requirements: UserRequirements,
) -> list[HardConstraint]:
    constraints: list[HardConstraint] = []
    memory_insufficient = (
        plan.memory_prediction is not None
        and plan.memory_prediction.assessment.status is CompatibilityStatus.INSUFFICIENT
    )
    if plan.runtime.runtime is RuntimeName.UNKNOWN:
        # No runtime was chosen, so nothing is "incompatible" with the artifact:
        # the planner stopped earlier, and its own warning says why. Unknown fit
        # still stays out of the ranking - it is not evidence that the model fits.
        # When memory is already shown insufficient, that constraint says it all.
        if not memory_insufficient:
            reason = next(iter(plan.runtime.warnings), "No runtime recommendation was available.")
            constraints.append(
                HardConstraint(
                    code=HardConstraintCode.RUNTIME_UNDETERMINED,
                    message=f"No runtime could be planned: {reason}",
                    evidence_key="runtime.recommendation",
                )
            )
    elif plan.runtime.runtime not in plan.artifact.compatible_runtimes:
        constraints.append(
            HardConstraint(
                code=HardConstraintCode.ARTIFACT_RUNTIME_INCOMPATIBLE,
                message="Artifact is not compatible with the selected runtime.",
                evidence_key="artifact.runtime",
            )
        )
    elif plan.compatibility is PlanCompatibilityStatus.NOT_COMPATIBLE:
        constraints.append(
            HardConstraint(
                code=HardConstraintCode.ARTIFACT_RUNTIME_INCOMPATIBLE,
                message=next(reversed(plan.warnings), "Unsupported execution configuration."),
                evidence_key="plan.technical_support",
            )
        )
    if memory_insufficient:
        constraints.append(
            HardConstraint(
                code=HardConstraintCode.MEMORY_INSUFFICIENT,
                message="Estimated memory exceeds available hardware memory.",
                evidence_key="memory.estimate",
            )
        )
    if requirements.commercial_use_required:
        license_category = classify_license(evaluated.candidate.license)
        if license_category is LicenseCategory.COMMERCIAL_RESTRICTED:
            constraints.append(
                HardConstraint(
                    code=HardConstraintCode.LICENSE_INCOMPATIBLE,
                    message=(
                        f"License {evaluated.candidate.license!r} restricts "
                        "commercial use."
                    ),
                    evidence_key="license",
                )
            )
    # A card that declares only other languages is unfavourable evidence, not an incompatibility:
    # it lowers the suitability (see `_suitability`) and never removes the plan. Cards list the
    # languages of the training focus and many omit English, so it does not show that the model
    # cannot handle the requested one.
    # A missing binary is deliberately absent from this list. It is an
    # operational condition of this machine at this moment, not an
    # incompatibility of the plan, so it must not reject a recommendation.
    # HardConstraintCode.RUNTIME_NOT_READY still exists and is raised by the
    # action layer, where "can I launch this now?" is the actual question.
    return constraints


def _base_evidence(
    evaluated: EvaluatedCandidate,
    plan: ExecutionPlan,
) -> list[RecommendationEvidence]:
    evidence = [
        RecommendationEvidence(
            category=RecommendationEvidenceCategory.IDENTITY,
            key="repository",
            value=evaluated.repo_id,
            source=RecommendationEvidenceSource.SEARCH_METADATA,
            confidence=evaluated.candidate.metadata_confidence,
            provenance={"repo_id": evaluated.repo_id},
        ),
        RecommendationEvidence(
            category=RecommendationEvidenceCategory.METADATA,
            key="artifact",
            value=plan.artifact.label,
            source=RecommendationEvidenceSource.MODEL_ANALYSIS,
            confidence=plan.artifact.confidence,
            provenance={"repo_id": plan.artifact.repo_id, "filename": plan.artifact.filename},
        ),
    ]
    if plan.memory_prediction is not None:
        evidence.append(
            RecommendationEvidence(
                category=RecommendationEvidenceCategory.HARDWARE,
                key="memory_estimate",
                value=str(plan.memory_prediction.total_bytes),
                source=RecommendationEvidenceSource.MEMORY_ESTIMATOR,
                confidence=plan.memory_prediction.assessment.confidence,
                provenance={
                    "status": plan.memory_prediction.assessment.status.value,
                    "context": plan.memory_prediction.inference_configuration.context_length,
                },
            )
        )
    return evidence


def _capability_evidence(capability: CapabilitySignal) -> list[RecommendationEvidence]:
    evidence: list[RecommendationEvidence] = []
    if capability.parameter_count is not None:
        evidence.append(
            RecommendationEvidence(
                category=RecommendationEvidenceCategory.METADATA,
                key="parameter_count",
                value=str(capability.parameter_count),
                source=RecommendationEvidenceSource.MODEL_ANALYSIS,
                confidence=capability.confidence,
            )
        )
    if capability.scale_tier is not None:
        evidence.append(
            RecommendationEvidence(
                category=RecommendationEvidenceCategory.METADATA,
                key="model_scale",
                value=capability.scale_tier,
                source=RecommendationEvidenceSource.POLICY,
                confidence=capability.confidence,
                provenance={"parameter_count": capability.parameter_count},
            )
        )
    if capability.chat_or_base is not None:
        evidence.append(
            RecommendationEvidence(
                category=RecommendationEvidenceCategory.METADATA,
                key="assistant_tuning",
                value=capability.chat_or_base,
                source=RecommendationEvidenceSource.HEURISTIC,
                confidence=EstimationConfidence.LOW,
            )
        )
    return evidence


def _external_evidence(
    external: Sequence[ExternalEvaluationEvidence],
) -> list[RecommendationEvidence]:
    return [
        RecommendationEvidence(
            category=RecommendationEvidenceCategory.EXTERNAL,
            key=f"external:{item.benchmark}:{item.task}",
            value=f"{item.value} {item.metric}",
            source=RecommendationEvidenceSource.EXTERNAL_EVALUATION,
            confidence=item.confidence,
            provenance={
                "benchmark": item.benchmark,
                "task": item.task,
                "source": item.source,
                "revision": item.revision,
            },
        )
        for item in external
    ]


_ONE_LEVEL_LOWER = {
    AssessmentLevel.STRONG: AssessmentLevel.ADEQUATE,
    AssessmentLevel.ADEQUATE: AssessmentLevel.WEAK,
}


def _suitability(
    evaluated: EvaluatedCandidate,
    requirements: UserRequirements,
) -> AssessmentLevel:
    """Task suitability, one level lower when the card declares only other languages.

    Undeclared languages do not lower it: that is unknown, and it is reported by `language_fit`.
    """
    level = _task_suitability(evaluated, requirements)
    if _declared_language_mismatch(evaluated, requirements):
        return _ONE_LEVEL_LOWER.get(level, level)
    return level


def _task_suitability(
    evaluated: EvaluatedCandidate,
    requirements: UserRequirements,
) -> AssessmentLevel:
    task_score = evaluated.task_match_score
    if requirements.use_case in {
        UseCase.GENERAL_CHAT,
        UseCase.REASONING,
        UseCase.DOCUMENT_QA,
    }:
        tokens = _candidate_signal_tokens(evaluated)
        has_chat_signal = any(
            _has_signal(tokens, token)
            for token in ("chat", "assistant", "conversational")
        )
        has_instruction_signal = has_chat_signal or any(
            _has_signal(tokens, token) for token in ("instruct", "instruction")
        )
        has_base_signal = any(
            _has_signal(tokens, token) for token in ("base", "pretrain", "foundation")
        )
        if has_instruction_signal:
            task_score = max(task_score, 0.65)
            if not has_chat_signal:
                task_score = min(task_score, 0.70)
        elif has_base_signal:
            task_score = min(task_score, 0.40)
    if task_score >= 0.75:
        return AssessmentLevel.STRONG
    if task_score >= 0.45:
        return AssessmentLevel.ADEQUATE
    if scoring.infers_generalist_suitability(evaluated, requirements):
        # Not advertising the task is not evidence of incapacity; see the predicate.
        return AssessmentLevel.ADEQUATE
    if task_score > 0:
        return AssessmentLevel.WEAK
    if evaluated.candidate.metadata_confidence is EstimationConfidence.LOW:
        return AssessmentLevel.UNKNOWN
    return AssessmentLevel.WEAK


def _candidate_signal_tokens(evaluated: EvaluatedCandidate) -> set[str]:
    values = [
        evaluated.repo_id.split("/")[-1],
        evaluated.candidate.pipeline_tag or "",
        evaluated.candidate.library_name or "",
        *evaluated.candidate.tags,
    ]
    tokens: set[str] = set()
    for value in values:
        normalized = value.strip().lower()
        if not normalized:
            continue
        tokens.add(normalized)
        tokens.add(normalized.replace("_", "-"))
        tokens.update(token for token in re.split(r"[^a-z0-9.]+", normalized) if token)
    return tokens


def _has_signal(tokens: set[str], signal: str) -> bool:
    normalized = signal.lower()
    return normalized in tokens or normalized.replace("_", "-") in tokens


def _capability_level(capability: CapabilitySignal) -> AssessmentLevel:
    if capability.score >= 0.72:
        return AssessmentLevel.STRONG
    if capability.score >= scoring.ADEQUATE_CAPABILITY_SCORE:
        return AssessmentLevel.ADEQUATE
    if capability.score > 0:
        return AssessmentLevel.WEAK
    return AssessmentLevel.UNKNOWN


def _execution_fitness(plan: ExecutionPlan) -> AssessmentLevel:
    executability = _executability(plan)
    feasibility = _feasibility(plan)
    if AssessmentLevel.BLOCKED in {executability, feasibility}:
        return AssessmentLevel.BLOCKED
    if executability is AssessmentLevel.UNKNOWN:
        return AssessmentLevel.UNKNOWN
    if feasibility is AssessmentLevel.STRONG:
        return AssessmentLevel.STRONG
    if feasibility is AssessmentLevel.ADEQUATE:
        return AssessmentLevel.ADEQUATE
    if feasibility is AssessmentLevel.WEAK:
        return AssessmentLevel.WEAK
    return AssessmentLevel.UNKNOWN


def _feasibility(plan: ExecutionPlan) -> AssessmentLevel:
    if plan.memory_prediction is None:
        return AssessmentLevel.UNKNOWN
    status = plan.memory_prediction.assessment.status
    if status is CompatibilityStatus.COMFORTABLE:
        return AssessmentLevel.STRONG
    if status in {CompatibilityStatus.COMPATIBLE, CompatibilityStatus.TIGHT}:
        return AssessmentLevel.ADEQUATE
    if status in {CompatibilityStatus.OFFLOADING_REQUIRED, CompatibilityStatus.MEMORY_PRESSURE}:
        return AssessmentLevel.WEAK
    if status is CompatibilityStatus.INSUFFICIENT:
        return AssessmentLevel.BLOCKED
    return AssessmentLevel.UNKNOWN


def _executability(plan: ExecutionPlan) -> AssessmentLevel:
    """Whether the plan is technically coherent, not whether it can run now.

    Recommendation answers "is this a good plan for this hardware?", which does
    not depend on which binaries happen to be installed. The operational side
    lives in :func:`_runtime_readiness` and never enters the ranking key.
    """

    if plan.compatibility is PlanCompatibilityStatus.NOT_COMPATIBLE:
        return AssessmentLevel.BLOCKED
    if plan.compatibility is PlanCompatibilityStatus.COMPATIBLE:
        return AssessmentLevel.STRONG
    return AssessmentLevel.UNKNOWN


def _runtime_readiness(plan: ExecutionPlan) -> AssessmentLevel:
    """Whether this installation could launch the plan right now.

    Purely operational: reported and rendered, never ranked.
    """

    if plan.execution_readiness is None:
        return AssessmentLevel.UNKNOWN
    if plan.execution_readiness.status is ExecutionReadinessStatus.READY:
        return AssessmentLevel.STRONG
    if plan.execution_readiness.status is ExecutionReadinessStatus.PREPARABLE:
        return AssessmentLevel.ADEQUATE
    if plan.execution_readiness.status is ExecutionReadinessStatus.NOT_READY:
        return AssessmentLevel.BLOCKED
    return AssessmentLevel.UNKNOWN


def _resource_evidence_from_estimate(plan: ExecutionPlan) -> AssessmentLevel:
    if plan.memory_prediction is None:
        return AssessmentLevel.UNKNOWN
    if plan.memory_prediction.assessment.confidence is EstimationConfidence.HIGH:
        return AssessmentLevel.STRONG
    if plan.memory_prediction.assessment.confidence is EstimationConfidence.MEDIUM:
        return AssessmentLevel.ADEQUATE
    return AssessmentLevel.WEAK


def _license_fit(
    evaluated: EvaluatedCandidate,
    requirements: UserRequirements,
) -> AssessmentLevel:
    category = classify_license(evaluated.candidate.license)
    if category is LicenseCategory.COMMERCIAL_ALLOWED:
        return AssessmentLevel.STRONG
    if category is LicenseCategory.COMMERCIAL_RESTRICTED:
        if requirements.commercial_use_required:
            return AssessmentLevel.BLOCKED
        return AssessmentLevel.WEAK
    return AssessmentLevel.UNKNOWN


def _language_fit(
    evaluated: EvaluatedCandidate,
    requirements: UserRequirements,
) -> AssessmentLevel:
    if not requirements.languages:
        return AssessmentLevel.UNKNOWN
    if _declared_language_mismatch(evaluated, requirements):
        return AssessmentLevel.WEAK
    declared = {language.lower().split("-")[0] for language in evaluated.candidate.languages}
    if declared and all(language.split("-")[0] in declared for language in requirements.languages):
        return AssessmentLevel.STRONG
    tags = {tag.lower() for tag in evaluated.candidate.tags}
    if "multilingual" in tags:
        return AssessmentLevel.ADEQUATE
    return AssessmentLevel.UNKNOWN


def _declared_language_mismatch(
    evaluated: EvaluatedCandidate,
    requirements: UserRequirements,
) -> bool:
    if not requirements.languages or not evaluated.candidate.languages:
        return False
    declared = {language.lower().split("-")[0] for language in evaluated.candidate.languages}
    if "multilingual" in {tag.lower() for tag in evaluated.candidate.tags}:
        return False
    return not any(language.split("-")[0] in declared for language in requirements.languages)


def _confidence(
    evaluated: EvaluatedCandidate,
    plan: ExecutionPlan,
) -> EstimationConfidence:
    # A successful execution or benchmark is evidence for its measured dimensions,
    # not increased confidence in metadata or the memory prediction. Comparable
    # measurements can affect ranking only through their explicit evidence policy.
    # An installed runtime used to upgrade a metadata-poor candidate to MEDIUM.
    # That leaked readiness into both the ranking tie-break and the diversity
    # signature, so installing llama.cpp changed the order. Confidence now
    # describes the evidence behind the plan, not this machine's setup.
    if plan.memory_prediction is not None:
        return _weaker_confidence(
            evaluated.candidate.metadata_confidence,
            plan.memory_prediction.assessment.confidence,
        )
    return evaluated.candidate.metadata_confidence


def _reasons(
    evaluated: EvaluatedCandidate,
    plan: ExecutionPlan,
    experiment: ExperimentRecord | None,
    benchmark: BenchmarkRecord | None,
    measured_memory: int | None,
) -> list[str]:
    reasons: list[str] = []
    if plan.memory_prediction is not None:
        reasons.append(
            f"memory:{plan.memory_prediction.assessment.status.value}"
        )
    if plan.execution_readiness is not None:
        reasons.append(f"runtime:{plan.execution_readiness.status.value}")
    if evaluated.task_match_score >= 0.45:
        reasons.append("use_case:metadata_match")
    if evaluated.language_match_score >= 0.6:
        reasons.append("language:metadata_match")
    if experiment is not None:
        reasons.append("local:validated")
    if benchmark is not None:
        reasons.append("local:benchmarked")
    if measured_memory is not None:
        reasons.append("memory:measured")
    return reasons


def _trade_offs(
    plan: ExecutionPlan,
    external: Sequence[ExternalEvaluationEvidence],
) -> list[str]:
    trade_offs: list[str] = []
    if plan.artifact.quantization is not None:
        trade_offs.append(f"quantized:{plan.artifact.quantization}")
    if plan.artifact.precision in {"int8", "int4"}:
        trade_offs.append(f"runtime_quantization:{plan.artifact.precision}")
    if not external:
        trade_offs.append("external_quality_evidence:incomplete")
    if plan.execution_readiness is None:
        trade_offs.append("runtime_readiness:not_checked")
    return trade_offs


def _with_capability_reasons(
    reasons: list[str],
    capability: CapabilitySignal,
) -> list[str]:
    updated = list(reasons)
    if capability.scale_tier is not None:
        updated.append(f"capability:scale:{capability.scale_tier}")
    if capability.chat_or_base in {"chat", "instruction"}:
        updated.append(f"capability:{capability.chat_or_base}_tuned")
    return updated


def _with_capability_trade_offs(
    trade_offs: list[str],
    capability: CapabilitySignal,
) -> list[str]:
    updated = list(trade_offs)
    if capability.scale_tier == "lightweight":
        updated.append("capability:lightweight_model")
    if capability.chat_or_base == "base":
        updated.append("capability:base_model")
    return updated


def _measured_memory(
    experiment: ExperimentRecord | None,
    benchmark: BenchmarkRecord | None,
) -> int | None:
    values: list[int] = []
    if experiment is not None:
        values.extend(
            value
            for value in (
                experiment.observation.peak_ram_bytes,
                experiment.observation.peak_vram_bytes,
            )
            if value is not None
        )
    if benchmark is not None:
        values.extend(
            value
            for value in (
                benchmark.observation.peak_ram_bytes,
                benchmark.observation.peak_vram_bytes,
            )
            if value is not None
        )
    return max(values) if values else None


# The priorities whose goal is a capable model. Speed and Memory want a small, light one, so a
# tiny model is a legitimate winner there and is left where the ranking put it.
CAPABILITY_FIRST_PRIORITIES = frozenset(
    {RecommendationPriority.BALANCED, RecommendationPriority.QUALITY}
)

_LEVEL_RANK = {
    AssessmentLevel.STRONG: 0,
    AssessmentLevel.ADEQUATE: 1,
    AssessmentLevel.WEAK: 2,
    AssessmentLevel.UNKNOWN: 3,
    AssessmentLevel.BLOCKED: 4,
}

_CONFIDENCE_RANK = {
    EstimationConfidence.HIGH: 0,
    EstimationConfidence.MEDIUM: 1,
    EstimationConfidence.LOW: 2,
    EstimationConfidence.UNKNOWN: 3,
}


def _ranking_key(
    item: RankedPlan,
    priority: RecommendationPriority,
    *,
    commercial_use_required: bool = False,
) -> tuple[object, ...]:
    return (
        *ranking_tie_key(item, priority, commercial_use_required=commercial_use_required),
        item.evaluated.repo_id,
        item.plan.artifact.quantization or item.plan.artifact.precision or "",
        item.plan.runtime.runtime.value,
    )


def _suitability_rank(item: RankedPlan, priority: RecommendationPriority) -> int:
    # Coding keywords describe orientation, not demonstrated superiority over generalists.
    # Keep the assessment intact; only group eligible profiles in the ranking policy.
    level = item.assessment.suitability
    if (
        item.use_case is UseCase.CODING
        and priority in CAPABILITY_FIRST_PRIORITIES
        and level in {AssessmentLevel.STRONG, AssessmentLevel.ADEQUATE}
        and item.assessment.language_fit is not AssessmentLevel.WEAK
    ):
        return _LEVEL_RANK[AssessmentLevel.STRONG]
    return _LEVEL_RANK[level]


def ranking_tie_key(
    item: RankedPlan,
    priority: RecommendationPriority,
    *,
    commercial_use_required: bool = False,
) -> tuple[object, ...]:
    """Everything the ranking compares before the final name tie-breaks.

    Two plans with an equal tie key are ones the ranking cannot tell apart on any axis,
    which is the only case where variety may choose between them.
    """
    assessment = item.assessment
    if priority is RecommendationPriority.QUALITY:
        priority_axes: tuple[int | float, ...] = (
            # An aggressive quantization is only worth offering when nothing else fits.
            _aggressive_quantization_rank(item.plan),
            _suitability_rank(item, priority),
            _LEVEL_RANK[assessment.capability],
            # Runs-from-the-GPU before a better quantization: offloading is far slower.
            _runnability_rank(assessment),
            _low_bit_quantization_rank(item.plan),
            # Declared size is a quality heuristic, not proof of superiority.
            _model_size_rank(item, priority),
            _quantization_quality_rank(item.plan),
            _LEVEL_RANK[assessment.execution_fitness],
        )
    elif priority is RecommendationPriority.SPEED:
        # Measured speed is not a key axis: apply_measured_policy orders it only
        # inside comparable cohorts and strata, after this base order.
        priority_axes = (
            _LEVEL_RANK[assessment.suitability],
            _runnability_rank(assessment),
            _predicted_speed_rank(item),
            _LEVEL_RANK[assessment.executability],
            _memory_efficiency_rank(assessment),
        )
    elif priority is RecommendationPriority.MEMORY:
        priority_axes = (
            _memory_efficiency_rank(assessment),
            _LEVEL_RANK[assessment.execution_fitness],
            _LEVEL_RANK[assessment.executability],
        )
    else:
        priority_axes = (
            _reading_speed_rank(item),
            _suitability_rank(item, priority),
            _aggressive_quantization_rank(item.plan),
            _runnability_rank(assessment),
            _LEVEL_RANK[assessment.capability],
            _low_bit_quantization_rank(item.plan),
            # No separate execution_fitness axis: runnability already is that level with
            # strong and adequate grouped, and Balanced must not tell them apart.
            _LEVEL_RANK[assessment.executability],
            _comfortable_memory_rank(item),
        )
    return (
        1 if assessment.rejected else 0,
        (
            _requirement_confirmation_rank(item)
            if commercial_use_required
            else 0
        ),
        *priority_axes,
        _CONFIDENCE_RANK[assessment.confidence],
        _model_size_rank(item, priority),
        _ladder_rank(item.plan, priority),
        # Only a tie reaches here: with every axis equal, the better-known repository first.
        -item.evaluated.candidate.downloads,
    )


def _predicted_speed_rank(item: RankedPlan) -> float:
    """Speed: a CPU plan with a predicted tg128 first, the fastest first.

    A plan without a prediction (on a GPU, outside the validated scope, or with no calibration
    run) keeps its place after them: its speed is unknown, not zero.
    """
    predicted = item.assessment.speed.predicted
    return -predicted.tokens_per_second if predicted is not None else 0.0


def _reading_speed_rank(item: RankedPlan) -> int:
    """Balanced chat: 1 for a CPU plan predicted to generate slower than a person reads."""
    predicted = item.assessment.speed.predicted
    return int(
        item.use_case is UseCase.GENERAL_CHAT
        and predicted is not None
        and predicted.tokens_per_second < READING_SPEED_TOKENS_PER_SECOND
    )


def _predicted_speed_label(item: RankedPlan) -> str:
    predicted = item.assessment.speed.predicted
    if predicted is None:
        return "no prediction"
    return f"~{predicted.tokens_per_second:.1f} tok/s predicted"


def _model_size_rank(item: RankedPlan, priority: RecommendationPriority) -> int:
    """Where a tie goes by model size: the larger model first, only where capability is the goal.

    Every plan of one model shares its size, so this never reorders the quantizations of a
    model; across models it puts the larger first before the quantization ladder and before
    downloads, which would otherwise rank a popular 9B above a quiet 14B. An unknown size comes
    last. Speed and Memory do not prefer size.
    """
    if priority not in CAPABILITY_FIRST_PRIORITIES:
        return 0
    # P1 and P3 of docs/TFG/preregistre-ordenacio.md: capability already carries the scale.
    if priority is RecommendationPriority.BALANCED and experimental_ranking() is not None:
        return 0
    return -(item.plan.model_identity.parameter_count or 0)


def _aggressive_quantization_rank(plan: ExecutionPlan) -> int:
    """1 for a quantization the policy only offers when nothing else fits, else 0.

    Used by Quality and Balanced, where other priors could prefer a 1-bit 30B model that fits with
    room to spare over a 4-bit one that fits with less. Speed and Memory keep these on
    their ladders.
    """
    from jaull.estimator import policies

    quantization = plan.artifact.quantization
    if plan.artifact.format is not ArtifactVariantFormat.GGUF or not quantization:
        return 0
    return 1 if quantization.upper() in policies.AGGRESSIVE_QUANTIZATIONS else 0


def _low_bit_quantization_rank(plan: ExecutionPlan) -> int:
    """1 for a 3-bit quantization above the aggressive line, else 0.

    Between plans that tie on capability and runnability, one that fits at 4 bits or more goes
    first, before model size: a 6B that only fits at Q3_K_M behind a 4B at Q5_K_M. A heuristic,
    since a much larger model at 3 bits can still beat a smaller one at 4.
    """
    quantization = plan.artifact.quantization
    if plan.artifact.format is not ArtifactVariantFormat.GGUF or not quantization:
        return 0
    from jaull.estimator import policies

    return 1 if quantization.upper() in policies.LOW_BIT_QUANTIZATIONS else 0


def _ladder_rank(plan: ExecutionPlan, priority: RecommendationPriority) -> int:
    """Where the plan's quantization sits on the priority's own ladder.

    After all assessment axes tie, use the existing policy ladder before the
    repository/name tie-breaks. This also applies to artifacts of the same logical
    model published in different repositories.
    """
    if plan.artifact.format is not ArtifactVariantFormat.GGUF or not plan.artifact.quantization:
        return 0
    ladder = _quantization_ladder(priority)
    quantization = plan.artifact.quantization.upper()
    return ladder.index(quantization) if quantization in ladder else len(ladder)


def _requirement_confirmation_rank(item: RankedPlan) -> int:
    """Prefer confirmed commercial-use evidence when it is required.

    Unknown license terms remain visible as alternatives and retain their
    diagnostic penalty; this key only makes the uncertainty explicit in the
    user-facing order.
    """
    if item.assessment.license_fit is AssessmentLevel.STRONG:
        return 0
    if item.assessment.license_fit is AssessmentLevel.UNKNOWN:
        return 1
    return 2


def _requirement_confirmation_label(item: RankedPlan) -> str:
    if item.assessment.license_fit is AssessmentLevel.STRONG:
        return "commercial use confirmed"
    if item.assessment.license_fit is AssessmentLevel.UNKNOWN:
        return "commercial use unconfirmed"
    return "commercial use incompatible"


class RankingCriterion(NamedTuple):
    """One axis of the ordering, with the value that placed this plan."""

    axis: str
    value: str
    rank: int | float


def ranking_criteria(
    item: RankedPlan,
    priority: RecommendationPriority,
    *,
    commercial_use_required: bool = False,
) -> tuple[RankingCriterion, ...]:
    """The ordered criteria that decided this plan's base position.

    The report needs to say *why* a plan sits where it does. The composite
    ``ScoreBreakdown`` cannot answer that — with hardware it does not order
    anything — and printing it beside the rank made the highest-scoring model
    appear fourth.

    This mirrors the priority branch of :func:`_ranking_key` rather than
    replacing it: the key runs on every comparison and is not worth
    restructuring for an explanation. ``test_ranking_criteria_explain_the_real_order``
    sorts by these ranks and asserts the result matches the key, so the two
    cannot drift apart silently.

    The order the user sees is **not** the key alone. ``rank_execution_plans``
    sorts by the key and then applies :func:`_prioritize_confirmed_memory_fit`,
    a stable partition that lifts every plan with a confirmed placement above
    every plan without one. That partition is therefore the *outermost*
    criterion, and leaving it out made the explanation disagree with the list:
    on ``quality`` a 14B with an UNKNOWN estimate beats a 1.5B COMFORTABLE on
    capability, yet the engine shows the 1.5B first.

    Quality's measured-evidence policy runs after this base ordering and before
    diversity. It is a separate stage, not another lexicographic criterion.
    """

    assessment = item.assessment
    prediction = item.plan.memory_prediction
    confirmed = (
        not assessment.rejected
        and prediction is not None
        and has_confirmed_memory_compatibility(prediction.assessment.status)
    )
    # Both of these compare as two states, so the published value has to read as
    # two states too. Printing the raw status made `offloading_required` sit
    # above `comfortable` and look like a violated ordering, when the axis had
    # in fact tied them; and "hard_constraints: none" contradicted the same
    # entry's "Unmet requirements" list, which is a different gate.
    status_detail = (
        f" ({prediction.assessment.status.value})" if prediction is not None else ""
    )
    leading: tuple[tuple[str, str, int | float], ...] = (
        (
            "viability",
            (
                f"placement confirmed{status_detail}"
                if confirmed
                else f"placement not confirmed{status_detail}"
            ),
            0 if confirmed else 1,
        ),
        (
            "plan_constraints",
            (
                "failed: " + ", ".join(c.code.value for c in assessment.hard_constraints)
                if assessment.rejected
                else "none"
            ),
            1 if assessment.rejected else 0,
        ),
    )
    if commercial_use_required:
        leading += (
            (
                "requirement_confirmation",
                _requirement_confirmation_label(item),
                _requirement_confirmation_rank(item),
            ),
        )
    trailing: tuple[tuple[str, str, int | float], ...] = (
        (
            "plan_confidence",
            assessment.confidence.value,
            _CONFIDENCE_RANK[assessment.confidence],
        ),
        *(
            (
                (
                    "model_size",
                    _size_label(item.plan.model_identity.parameter_count),
                    _model_size_rank(item, priority),
                ),
            )
            if priority is RecommendationPriority.BALANCED
            else ()
        ),
        (
            "quantization_preference",
            item.plan.artifact.quantization or "n/a",
            _ladder_rank(item.plan, priority),
        ),
        (
            "popularity",
            f"{item.evaluated.candidate.downloads:,} downloads",
            -item.evaluated.candidate.downloads,
        ),
    )
    axes: tuple[tuple[str, str, int | float], ...]
    if priority is RecommendationPriority.QUALITY:
        axes = (
            (
                "aggressive_quantization",
                (item.plan.artifact.quantization or "n/a")
                + (" (aggressive)" if _aggressive_quantization_rank(item.plan) else ""),
                _aggressive_quantization_rank(item.plan),
            ),
            ("suitability", assessment.suitability.value, _suitability_rank(item, priority)),
            ("capability", assessment.capability.value, _LEVEL_RANK[assessment.capability]),
            (
                "runnability",
                assessment.execution_fitness.value,
                _runnability_rank(assessment),
            ),
            (
                "low_bit_quantization",
                (item.plan.artifact.quantization or "n/a")
                + (" (3-bit)" if _low_bit_quantization_rank(item.plan) else ""),
                _low_bit_quantization_rank(item.plan),
            ),
            (
                "model_size",
                _size_label(item.plan.model_identity.parameter_count),
                _model_size_rank(item, priority),
            ),
            (
                "quantization_quality",
                item.plan.artifact.quantization or "n/a",
                _quantization_quality_rank(item.plan),
            ),
            (
                "execution_fitness",
                assessment.execution_fitness.value,
                _LEVEL_RANK[assessment.execution_fitness],
            ),
        )
    elif priority is RecommendationPriority.SPEED:
        axes = (
            ("suitability", assessment.suitability.value, _LEVEL_RANK[assessment.suitability]),
            (
                "runnability",
                assessment.execution_fitness.value,
                _runnability_rank(assessment),
            ),
            ("predicted_speed", _predicted_speed_label(item), _predicted_speed_rank(item)),
            (
                "executability",
                assessment.executability.value,
                _LEVEL_RANK[assessment.executability],
            ),
            (
                "memory_footprint",
                _bytes_label(assessment),
                _memory_efficiency_rank(assessment),
            ),
        )
    elif priority is RecommendationPriority.MEMORY:
        axes = (
            (
                "memory_footprint",
                _bytes_label(assessment),
                _memory_efficiency_rank(assessment),
            ),
            (
                "execution_fitness",
                assessment.execution_fitness.value,
                _LEVEL_RANK[assessment.execution_fitness],
            ),
            (
                "executability",
                assessment.executability.value,
                _LEVEL_RANK[assessment.executability],
            ),
        )
    else:
        axes = (
            (
                "reading_speed",
                _predicted_speed_label(item)
                + (" (slower than reading)" if _reading_speed_rank(item) else ""),
                _reading_speed_rank(item),
            ),
            ("suitability", assessment.suitability.value, _suitability_rank(item, priority)),
            (
                "aggressive_quantization",
                (item.plan.artifact.quantization or "n/a")
                + (" (aggressive)" if _aggressive_quantization_rank(item.plan) else ""),
                _aggressive_quantization_rank(item.plan),
            ),
            (
                "runnability",
                assessment.execution_fitness.value,
                _runnability_rank(assessment),
            ),
            ("capability", assessment.capability.value, _LEVEL_RANK[assessment.capability]),
            (
                "low_bit_quantization",
                (item.plan.artifact.quantization or "n/a")
                + (" (3-bit)" if _low_bit_quantization_rank(item.plan) else ""),
                _low_bit_quantization_rank(item.plan),
            ),
            (
                "executability",
                assessment.executability.value,
                _LEVEL_RANK[assessment.executability],
            ),
            (
                "memory_headroom",
                prediction.assessment.status.value if prediction is not None
                else assessment.feasibility.value,
                _comfortable_memory_rank(item),
            ),
        )
    return tuple(
        RankingCriterion(*axis) for axis in (*leading, *axes, *trailing)
    )


def _size_label(parameter_count: int | None) -> str:
    if not parameter_count:
        return "unknown"
    return f"{parameter_count / 1e9:g}B"


def _bytes_label(assessment: PlanAssessment) -> str:
    measured = assessment.measured_memory_bytes
    estimated = assessment.estimated_memory_bytes
    value = measured if measured is not None else estimated
    if value is None:
        return "unknown"
    suffix = "measured" if measured is not None else "estimated"
    return f"{value / 1024**3:.2f} GiB {suffix}"


def _prioritize_confirmed_memory_fit(
    ordered: Sequence[RankedPlan],
) -> list[RankedPlan]:
    """Keep base v2 ranking within viability groups for user-facing results.

    A plan with an UNKNOWN estimate can still be useful as a best-effort
    alternative, but must not take a displayed slot ahead of an actionable
    plan whose memory placement is known. This deliberately does not alter
    PlanAssessment or any score-like ranking dimension.
    """
    confirmed: list[RankedPlan] = []
    unconfirmed: list[RankedPlan] = []
    for item in ordered:
        estimate = item.plan.memory_prediction
        if (
            not item.assessment.rejected
            and estimate is not None
            and has_confirmed_memory_compatibility(estimate.assessment.status)
        ):
            confirmed.append(item)
        else:
            unconfirmed.append(item)
    return [*confirmed, *unconfirmed]


_CLASSIC_QUANTIZATIONS = (
    "F16", "Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q4_K_M", "Q4_K_S", "Q3_K_M", "Q3_K_S", "Q2_K",
)
# Within the same bits, a bigger mix keeps more precision: Q4_K_XL > Q4_K_M > IQ4_XS.
_QUANTIZATION_MIX_ORDER = ("XL", "L", "M", "S", "XS", "XXS")


def _quantization_quality_key(name: str) -> tuple[int, int] | None:
    """(fewer bits, smaller mix) for names such as Q4_K_M, UD-Q4_K_XL, IQ4_XS or BF16."""
    name = name.upper().removeprefix("UD-")
    if name in {"F32", "F16", "BF16"}:
        bits = 32 if name == "F32" else 16
    else:
        match = re.match(r"I?Q(\d)", name)
        if match is None:
            return None
        bits = int(match.group(1))
    mix = name.rsplit("_", 1)[-1] if "_" in name else ""
    mix = "M" if mix == "K" else mix  # Q6_K, Q2_K: the only K mix at those bits
    mix_rank = (_QUANTIZATION_MIX_ORDER.index(mix) if mix in _QUANTIZATION_MIX_ORDER
                else len(_QUANTIZATION_MIX_ORDER))
    return 32 - bits, mix_rank


def _quantization_quality_rank(plan: ExecutionPlan) -> float:
    """Lower is better. The classic names keep their place; any other name is slotted
    among them by bits and mix, so Q4_K_XL no longer ties with Q3_K_XL as unknown."""
    if plan.artifact.format is not ArtifactVariantFormat.GGUF:
        return 0
    quant = plan.artifact.quantization
    if quant is None:
        return 0
    if quant.upper() in _CLASSIC_QUANTIZATIONS:
        return _CLASSIC_QUANTIZATIONS.index(quant.upper())
    key = _quantization_quality_key(quant)
    if key is None:
        return len(_CLASSIC_QUANTIZATIONS)
    for index, classic in enumerate(_CLASSIC_QUANTIZATIONS):
        classic_key = _quantization_quality_key(classic)
        assert classic_key is not None
        if key == classic_key:
            return index
        if key < classic_key:
            return index - 0.5
    return len(_CLASSIC_QUANTIZATIONS) - 0.5


def _memory_efficiency_rank(assessment: PlanAssessment) -> int:
    memory = assessment.measured_memory_bytes or assessment.estimated_memory_bytes
    return memory if memory is not None else 10**18


def _comfortable_memory_rank(item: RankedPlan) -> int:
    """Diminishing memory utility once a plan is comfortably runnable.

    Balanced ranking should care a lot about impossible/tight plans, but should
    not keep rewarding every extra unused GiB after the plan already fits well.
    A comfortable fit (up to 75 % of the memory) and a compatible one (up to 90 %) both
    leave margin, so they rank the same; a tight one, and worse, rank behind. The assessment
    puts compatible and tight in one level, so the plan's own memory status decides.
    """
    assessment = item.assessment
    prediction = item.plan.memory_prediction
    if prediction is not None and prediction.assessment.status is CompatibilityStatus.TIGHT:
        return 1
    if assessment.feasibility in {AssessmentLevel.STRONG, AssessmentLevel.ADEQUATE}:
        return 0
    if assessment.feasibility is AssessmentLevel.WEAK:
        return 2
    if assessment.feasibility is AssessmentLevel.UNKNOWN:
        return 3
    return 4


def _runnability_rank(assessment: PlanAssessment) -> int:
    """Coarse execution class before capability (Balanced) or footprint (Speed).

    Strong and adequate fitness both mean "normally runnable" for this mode:
    once a plan is in that broad class, the priority's next axis can decide.
    Weak/offloading plans move to a degraded class, and unknown readiness stays
    below known runnable plans without being treated as a hard rejection here.
    """
    if assessment.execution_fitness in {
        AssessmentLevel.STRONG,
        AssessmentLevel.ADEQUATE,
    }:
        return 0
    if assessment.execution_fitness is AssessmentLevel.WEAK:
        return 1
    if assessment.execution_fitness is AssessmentLevel.UNKNOWN:
        return 2
    return 3


def _weaker_confidence(
    left: EstimationConfidence,
    right: EstimationConfidence,
) -> EstimationConfidence:
    return left if _CONFIDENCE_RANK[left] >= _CONFIDENCE_RANK[right] else right


__all__ = [
    "EstimatePlanFn",
    "PlanRankingContext",
    "RankedPlan",
    "RankingCriterion",
    "assess_plan",
    "generate_execution_plans",
    "rank_execution_plans",
    "ranking_criteria",
]
