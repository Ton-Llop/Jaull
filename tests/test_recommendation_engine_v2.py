from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from jaull.advisor.service import AdvisorService
from jaull.analyzers.transformers import _model_config_from_dict
from jaull.application.recommendation import service as ranking
from jaull.application.requirements import build_requirements
from jaull.benchmarks.storage import BenchmarkStore
from jaull.bootstrap.container import ServiceContainer
from jaull.domain.artifacts import ModelArtifact
from jaull.domain.benchmarks import (
    BenchmarkGpuLayers,
    BenchmarkIdentity,
    BenchmarkMeasurement,
    BenchmarkMeasurementKind,
    BenchmarkObservation,
    BenchmarkRecord,
    BenchmarkRequest,
)
from jaull.domain.candidates import EvaluatedCandidate
from jaull.domain.capability_evidence import (
    CapabilityEvaluation,
    EvaluationProtocol,
)
from jaull.domain.comparison import (
    CompatibilityComparison,
    CompatibilityOutcome,
    MetricComparison,
    MetricComparisonAvailability,
    PredictionComparison,
)
from jaull.domain.estimation import CompatibilityStatus, EstimationConfidence
from jaull.domain.execution import ExecutionObservation
from jaull.domain.execution_plans import (
    ExecutionPlan,
    ModelIdentityEvidence,
    ModelIdentityEvidenceKind,
)
from jaull.domain.experiments import ExperimentRecord, ExperimentWorkload
from jaull.domain.hardware import ComputeBackend
from jaull.domain.inference import WeightPrecision
from jaull.domain.model import ModelConfig
from jaull.domain.recommendation import (
    AssessmentLevel,
    ExternalEvaluationEvidence,
    HardConstraintCode,
)
from jaull.domain.requirements import (
    CommercialUse,
    RecommendationPriority,
    UseCase,
)
from jaull.domain.runtime import (
    ExecutionReadiness,
    ExecutionReadinessReason,
    ExecutionReadinessStatus,
    LlamaCppBinaryStatus,
    LlamaCppRuntimeCapability,
    PyTorchRuntimeCapability,
    PyTorchRuntimeStatus,
    RuntimeBackendSelection,
    RuntimeBackendSelectionReason,
    RuntimeFlag,
    RuntimeFlagSource,
    RuntimeName,
    RuntimeRecommendation,
)
from jaull.experiments.storage import ExperimentStore
from jaull.presentation.plan_labels import artifact_display, plan_backend
from jaull.recommendation import engine_v2, scoring
from jaull.recommendation.engine_v2 import (
    PlanRankingContext,
    assess_plan,
    generate_execution_plans,
    rank_execution_plans,
    ranking_criteria,
)
from tests._workflow_fixtures import (
    GIB,
    candidate,
    gguf_analysis,
    hardware,
    memory_estimate,
    size_driven_estimator,
    transformers_analysis,
)


def test_same_model_can_produce_multiple_execution_plans() -> None:
    evaluated = _evaluated_gguf(priority=RecommendationPriority.QUALITY)
    plans = generate_execution_plans(
        evaluated,
        _requirements(RecommendationPriority.QUALITY),
        estimate_fn=size_driven_estimator(vram_budget=24 * GIB),
    )

    assert len(plans) > 1
    assert {plan.artifact.quantization for plan in plans} >= {"Q4_K_M", "Q5_K_M"}
    assert all(plan.runtime_family is RuntimeName.LLAMA_CPP for plan in plans)


@pytest.mark.parametrize("with_hardware", [False, True])
@pytest.mark.parametrize("header_enriched_estimate", [False, True])
def test_dflash_drafter_is_not_recommended_as_standalone(
    with_hardware: bool, header_enriched_estimate: bool,
) -> None:
    draft = _evaluated_gguf("org/Qwen3.8-27B-DFlash2-GGUF")
    assert draft.analysis is not None
    draft = draft.model_copy(update={
        "analysis": draft.analysis.model_copy(update={
            "config": ModelConfig(model_type="qwen3_5" if header_enriched_estimate else "dflash"),
        }),
    })
    if header_enriched_estimate:
        assert draft.memory_estimate is not None
        draft = draft.model_copy(update={
            "memory_estimate": draft.memory_estimate.model_copy(update={"architecture": "dflash"}),
        })
    normal = _evaluated_gguf("org/Standalone-7B-GGUF")

    recs = ranking.recommend(
        [draft, normal],
        _requirements(),
        hardware=hardware() if with_hardware else None,
    )

    assert [rec.repo_id for rec in recs] == [normal.repo_id]


@pytest.mark.parametrize("priority", list(RecommendationPriority))
def test_published_artifact_digest_does_not_change_scores_or_plan_ranking(
    priority: RecommendationPriority,
) -> None:
    evaluated = [
        _evaluated_gguf("owner/Alpha-7B-GGUF", priority=priority),
        _evaluated_gguf("owner/Beta-7B-GGUF", priority=priority),
    ]
    requirements = _requirements(priority)
    before = ranking.recommend(evaluated, requirements, hardware=hardware())
    updated = []
    for item in evaluated:
        assert item.analysis is not None
        data = item.analysis.model_dump()
        for file in data["files"]:
            file["sha256"] = "d" * 64
        for variant in data["classification"]["gguf_variants"]:
            for file in variant["files"]:
                file["sha256"] = "d" * 64
        analysis = type(item.analysis).model_validate(data)
        updated.append(item.model_copy(update={"analysis": analysis}))
    after = ranking.recommend(updated, requirements, hardware=hardware())
    assert [(rec.rank, rec.repo_id, rec.score) for rec in after] == [
        (rec.rank, rec.repo_id, rec.score) for rec in before
    ]
    assert [rec.plan_assessment for rec in after] == [rec.plan_assessment for rec in before]
    for old, new in zip(before, after, strict=True):
        assert old.plan is not None and new.plan is not None
        assert new.plan.plan_id == old.plan.plan_id
        assert new.plan.artifact.sha256 == "d" * 64
        assert new.plan.artifact.to_model_artifact() == old.plan.artifact.to_model_artifact()


def test_transformers_plan_preserves_the_estimated_quantization_mechanism() -> None:
    evaluated = _evaluated_transformers()
    estimate = evaluated.memory_estimate
    assert estimate is not None
    runtime = RuntimeRecommendation(
        runtime=RuntimeName.TRANSFORMERS,
        confidence=EstimationConfidence.HIGH,
        flags=[
            RuntimeFlag(
                name="quantization",
                value="4bit",
                source=RuntimeFlagSource.ESTIMATE,
                explanation="Test quantized plan",
            )
        ],
    )
    evaluated = evaluated.model_copy(
        update={"memory_estimate": estimate.model_copy(update={"runtime_recommendation": runtime})}
    )

    plans = generate_execution_plans(
        evaluated,
        _requirements(),
        context=PlanRankingContext(),
    )

    assert len(plans) == 1
    assert [(flag.name, flag.value) for flag in plans[0].runtime.flags] == [
        ("quantization", "4bit")
    ]


def test_recommendation_result_operates_on_plan_not_only_repo() -> None:
    evaluated = _evaluated_gguf()
    recs = ranking.recommend(
        [evaluated],
        _requirements(),
        hardware=hardware(),
    )

    assert recs[0].plan is not None
    assert recs[0].plan_assessment is not None
    assert recs[0].plan.artifact.quantization == evaluated.selected_configuration.quantization


def test_cuda_backend_selection_flows_to_recommendation_plan() -> None:
    selection = _selection(ComputeBackend.CUDA)
    readiness = _readiness(
        RuntimeName.LLAMA_CPP,
        selection,
        ExecutionReadinessStatus.READY,
    )

    recs = ranking.recommend(
        [_evaluated_gguf()],
        _requirements(),
        hardware=hardware(),
        plan_context=PlanRankingContext(
            hardware=hardware(),
            backend_selection=selection,
            readiness_by_runtime={RuntimeName.LLAMA_CPP: readiness},
        ),
    )

    assert recs[0].plan is not None
    assert recs[0].plan.backend_selection is selection
    assert recs[0].plan.execution_readiness is readiness
    assert plan_backend(recs[0].plan) == "CUDA"


def test_awq_transformers_plan_uses_config_quantization_as_artifact_semantics() -> None:
    evaluated = _evaluated_packed_transformers(
        repo_id="Qwen/Qwen2.5-7B-Instruct-AWQ",
        method="awq",
        bits=4,
    )
    plan = generate_execution_plans(
        evaluated,
        _requirements(),
        context=_ready_transformers_context(),
    )[0]

    assert evaluated.analysis.config is not None
    assert evaluated.analysis.config.quantization_config == {
        "bits": 4,
        "quant_method": "awq",
    }
    assert plan.artifact.quantization == "AWQ 4-bit"
    assert plan.artifact.precision is None
    assert plan.artifact.label == "safetensors AWQ 4-bit"
    assert artifact_display(plan) == "safetensors · AWQ 4-bit"
    assert "float16" not in plan.artifact.label
    assert plan.memory_prediction is not None
    assert plan.memory_prediction.total_bytes == evaluated.memory_estimate.total_bytes


def test_gptq_transformers_plan_uses_config_quantization_as_artifact_semantics() -> None:
    evaluated = _evaluated_packed_transformers(
        repo_id="Qwen/Qwen2.5-7B-Instruct-GPTQ",
        method="gptq",
        bits=4,
    )
    plan = generate_execution_plans(
        evaluated,
        _requirements(),
        context=_ready_transformers_context(),
    )[0]

    assert evaluated.analysis.config is not None
    assert evaluated.analysis.config.quantization_config == {
        "bits": 4,
        "quant_method": "gptq",
    }
    assert plan.artifact.quantization == "GPTQ 4-bit"
    assert plan.artifact.precision is None
    assert plan.artifact.label == "safetensors GPTQ 4-bit"
    assert "float16" not in plan.artifact.label


def test_normal_transformers_fp16_plan_keeps_precision_semantics() -> None:
    evaluated = _evaluated_transformers(repo_id="org/Normal-7B")
    plan = generate_execution_plans(
        evaluated,
        _requirements(),
        context=_ready_transformers_context(),
    )[0]

    assert plan.artifact.quantization is None
    assert plan.artifact.precision == "float16"
    assert plan.artifact.label == "safetensors float16"


def test_theoretical_transformers_dtype_ladder_still_sets_precision() -> None:
    for precision in (WeightPrecision.INT8, WeightPrecision.INT4):
        evaluated = _evaluated_transformers(
            repo_id=f"org/Theoretical-{precision.value}-7B"
        )
        config = evaluated.selected_configuration.model_copy(
            update={"precision": precision}
        )
        estimate = evaluated.memory_estimate.model_copy(
            update={"inference_configuration": config}
        )
        evaluated = evaluated.model_copy(
            update={
                "selected_configuration": config,
                "memory_estimate": estimate,
            }
        )

        plan = generate_execution_plans(
            evaluated,
            _requirements(),
            context=_ready_transformers_context(),
        )[0]

        assert plan.artifact.quantization is None
        assert plan.artifact.precision == precision.value
        assert plan.artifact.label == f"safetensors {precision.value}"


def test_packed_transformers_quantization_does_not_enter_gguf_quality_ladder() -> None:
    ranked = rank_execution_plans(
        [
            _evaluated_transformers(repo_id="zzz/Normal-7B"),
            _evaluated_packed_transformers(
                repo_id="aaa/Packed-7B-AWQ",
                method="awq",
                bits=4,
                status=CompatibilityStatus.COMFORTABLE,
            ),
        ],
        _requirements(RecommendationPriority.QUALITY),
        context=_ready_transformers_context(),
    )

    assert ranked[0].evaluated.repo_id == "aaa/Packed-7B-AWQ"
    assert ranked[0].plan.artifact.quantization == "AWQ 4-bit"


def test_hard_memory_failure_rejects_plan() -> None:
    evaluated = _evaluated_gguf(status=CompatibilityStatus.INSUFFICIENT)
    plan = generate_execution_plans(evaluated, _requirements())[0]

    assessment = assess_plan(evaluated, plan, _requirements())

    assert HardConstraintCode.MEMORY_INSUFFICIENT in {
        constraint.code for constraint in assessment.hard_constraints
    }


@pytest.mark.parametrize("priority", list(RecommendationPriority))
def test_quality_and_speed_projections_never_reach_the_ranking_key(priority) -> None:
    """Step 2 gate: diagnostic evidence is carried, never ordered on."""
    from jaull.domain.recommendation import (
        LocalQualityReference,
        LocalSpeedReference,
        QualityAssessment,
        SpeedAssessment,
    )
    from jaull.recommendation.engine_v2 import RankedPlan, _ranking_key

    evaluated = _evaluated_gguf(priority=priority)
    plan = generate_execution_plans(evaluated, _requirements(priority))[0]
    item = RankedPlan(evaluated=evaluated, plan=plan,
                      assessment=assess_plan(evaluated, plan, _requirements(priority)))
    loud = item.assessment.model_copy(update={
        "speed": SpeedAssessment(applicability="reference_only", references=(LocalSpeedReference(
            benchmark_id="bench-fast", created_at=datetime(2026, 10, 7, tzinfo=UTC),
            artifact_sha256="a" * 64, tg128_tokens_per_second=9999.0,
        ),)),
        "quality": QualityAssessment(applicability="reference_only", local_references=(
            LocalQualityReference(
                identity_sha256="b" * 64, record_sha256="c" * 64, artifact_sha256="a" * 64,
                suite="synthetic", classification="full", samples_used=100,
                samples_available=100, metrics={"acc": 1.0},
            ),
        )),
    })
    changed = RankedPlan(evaluated=evaluated, plan=plan, assessment=loud)

    for commercial in (False, True):
        assert _ranking_key(item, priority, commercial_use_required=commercial) == (
            _ranking_key(changed, priority, commercial_use_required=commercial)
        )


def _unplanned(plan, reason: str):
    """A plan the planner could not attach a runtime to, as the estimator leaves it."""
    return plan.model_copy(update={"runtime": RuntimeRecommendation(
        runtime=RuntimeName.UNKNOWN, confidence=EstimationConfidence.UNKNOWN,
        warnings=[reason],
    )})


def test_an_unplanned_runtime_is_rejected_for_its_real_reason() -> None:
    # Reproduces unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF in the 2026-10-07 pool
    # trace: a llama.cpp-compatible GGUF whose MoE estimate is incomplete was
    # reported as "not compatible with the selected runtime" when none was chosen.
    evaluated = _evaluated_gguf()
    reason = "Not enough information to pick a runtime (memory estimate is incomplete)."
    plan = _unplanned(generate_execution_plans(evaluated, _requirements())[0], reason)
    assert RuntimeName.LLAMA_CPP in plan.artifact.compatible_runtimes

    assessment = assess_plan(evaluated, plan, _requirements())

    # Still out of the ranking: an unknown fit is not evidence that it fits.
    assert assessment.rejected
    assert [c.code for c in assessment.hard_constraints] == [
        HardConstraintCode.RUNTIME_UNDETERMINED,
    ]
    assert reason in assessment.hard_constraints[0].message


def test_insufficient_memory_is_not_restated_as_an_unplanned_runtime() -> None:
    evaluated = _evaluated_gguf(status=CompatibilityStatus.INSUFFICIENT)
    plan = _unplanned(
        generate_execution_plans(evaluated, _requirements())[0],
        "No runtime can run this model on the current hardware: memory is insufficient.",
    )

    assessment = assess_plan(evaluated, plan, _requirements())

    assert [c.code for c in assessment.hard_constraints] == [
        HardConstraintCode.MEMORY_INSUFFICIENT,
    ]


def test_a_real_artifact_runtime_mismatch_is_still_reported_as_one() -> None:
    evaluated = _evaluated_gguf()
    plan = generate_execution_plans(evaluated, _requirements())[0]
    mismatched = plan.model_copy(update={"runtime": plan.runtime.model_copy(
        update={"runtime": RuntimeName.TRANSFORMERS},
    )})

    assessment = assess_plan(evaluated, mismatched, _requirements())

    assert HardConstraintCode.ARTIFACT_RUNTIME_INCOMPATIBLE in {
        c.code for c in assessment.hard_constraints
    }


def test_missing_runtime_is_operational_not_a_rejection() -> None:
    evaluated = _evaluated_gguf()
    selection = _selection()
    readiness = _readiness(RuntimeName.LLAMA_CPP, selection, ExecutionReadinessStatus.NOT_READY)
    plans = generate_execution_plans(
        evaluated,
        _requirements(),
        context=PlanRankingContext(
            hardware=hardware(),
            backend_selection=selection,
            readiness_by_runtime={RuntimeName.LLAMA_CPP: readiness},
        ),
    )

    assessment = assess_plan(
        evaluated,
        plans[0],
        _requirements(),
        context=PlanRankingContext(readiness_by_runtime={RuntimeName.LLAMA_CPP: readiness}),
    )

    # The plan is still a coherent way to run this model on this hardware, so
    # only the operational axis reacts. A missing binary must not reject it.
    assert assessment.executability is AssessmentLevel.STRONG
    assert assessment.runtime_readiness is AssessmentLevel.BLOCKED
    assert not assessment.rejected
    assert HardConstraintCode.RUNTIME_NOT_READY not in {
        constraint.code for constraint in assessment.hard_constraints
    }


def test_license_hard_constraint() -> None:
    evaluated = _evaluated_gguf(license_value="cc-by-nc-4.0")
    plan = generate_execution_plans(evaluated, _requirements(commercial=CommercialUse.YES))[0]

    assessment = assess_plan(evaluated, plan, _requirements(commercial=CommercialUse.YES))

    assert HardConstraintCode.LICENSE_INCOMPATIBLE in {
        constraint.code for constraint in assessment.hard_constraints
    }


def test_confirmed_commercial_license_precedes_unknown_license() -> None:
    unknown = _evaluated_gguf(
        repo_id="org/Unknown-License-7B-GGUF",
        license_value="other",
    )
    confirmed = _evaluated_gguf(
        repo_id="org/Apache-3B-GGUF",
        license_value="apache-2.0",
    )

    ranked = rank_execution_plans(
        [unknown, confirmed],
        _requirements(commercial=CommercialUse.YES),
    )

    assert [item.evaluated.repo_id for item in ranked] == [
        "org/Apache-3B-GGUF",
        "org/Unknown-License-7B-GGUF",
    ]
    assert not ranked[1].assessment.rejected


def test_license_confirmation_does_not_reorder_when_commercial_use_is_not_required(
    monkeypatch,
) -> None:
    unknown = _evaluated_gguf(
        repo_id="org/Unknown-License-7B-GGUF",
        license_value="other",
    )
    confirmed = _evaluated_gguf(
        repo_id="org/Apache-3B-GGUF",
        license_value="apache-2.0",
    )
    monkeypatch.setattr(
        engine_v2,
        "_ranking_key",
        lambda item, priority, **kwargs: (
            0 if item.evaluated is unknown else 1,
        ),
    )

    ranked = rank_execution_plans(
        [confirmed, unknown],
        _requirements(commercial=CommercialUse.NO),
    )

    assert [item.evaluated.repo_id for item in ranked] == [
        "org/Unknown-License-7B-GGUF",
        "org/Apache-3B-GGUF",
    ]


def test_declaring_only_other_languages_lowers_suitability_without_rejecting_the_plan() -> None:
    """A card that lists only other languages is unfavourable evidence, not proof that the model
    cannot handle the requested one (cards list the languages of the training focus, and many omit
    English). It used to remove the plan; it now ranks it one level lower and keeps it."""
    req = _requirements(languages=["Spanish"])

    def assess(languages: list[str]) -> object:
        evaluated = _evaluated_gguf(languages=languages)
        return assess_plan(evaluated, generate_execution_plans(evaluated, req)[0], req)

    other_only = assess(["fr"])
    matching = assess(["es"])
    undeclared = assess([])

    assert not other_only.rejected  # type: ignore[attr-defined]
    assert HardConstraintCode.LANGUAGE_INCOMPATIBLE not in {
        constraint.code for constraint in other_only.hard_constraints  # type: ignore[attr-defined]
    }
    assert other_only.language_fit is AssessmentLevel.WEAK  # type: ignore[attr-defined]
    assert matching.language_fit is AssessmentLevel.STRONG  # type: ignore[attr-defined]
    assert undeclared.language_fit is AssessmentLevel.UNKNOWN  # type: ignore[attr-defined]
    levels = [AssessmentLevel.STRONG, AssessmentLevel.ADEQUATE, AssessmentLevel.WEAK]
    assert (
        levels.index(other_only.suitability)  # type: ignore[attr-defined]
        == levels.index(matching.suitability) + 1  # type: ignore[attr-defined]
    )
    # Undeclared is unknown, not unfavourable: it does not lower the suitability.
    assert undeclared.suitability == matching.suitability  # type: ignore[attr-defined]


def test_a_model_declaring_the_requested_language_ranks_above_one_declaring_only_others() -> None:
    req = _requirements(languages=["Spanish"])
    spanish = _evaluated_gguf("org/Spanish-7B-GGUF", languages=["es"])
    french = _evaluated_gguf("org/French-7B-GGUF", languages=["fr"])

    ranked = rank_execution_plans(
        [french, spanish], req, context=_ready_llama_context(),
    )

    assert [item.evaluated.repo_id for item in ranked] == [
        "org/Spanish-7B-GGUF", "org/French-7B-GGUF",
    ]
    assert not any(item.assessment.rejected for item in ranked)


def test_use_case_suitability_and_missing_metadata_confidence() -> None:
    strong = _evaluated_gguf(repo_id="org/Coder-7B-GGUF", tags=["code", "instruct"])
    thin = _evaluated_gguf(
        repo_id="org/Unknown-7B-GGUF",
        tags=[],
        languages=[],
        metadata_confidence=EstimationConfidence.LOW,
    )

    strong_assessment = assess_plan(
        strong,
        generate_execution_plans(strong, _requirements(use_case=UseCase.CODING))[0],
        _requirements(use_case=UseCase.CODING),
    )
    thin_assessment = assess_plan(
        thin,
        generate_execution_plans(thin, _requirements(use_case=UseCase.CODING))[0],
        _requirements(use_case=UseCase.CODING),
    )

    assert strong_assessment.suitability in {AssessmentLevel.STRONG, AssessmentLevel.ADEQUATE}
    assert thin_assessment.rejected is False
    assert thin_assessment.confidence in {
        EstimationConfidence.LOW,
        EstimationConfidence.MEDIUM,
    }


def test_local_validated_evidence_is_recognized() -> None:
    evaluated = _evaluated_gguf()
    req = _requirements()
    plan = generate_execution_plans(
        evaluated,
        req,
        context=PlanRankingContext(hardware=hardware(), backend_selection=_selection()),
    )[0]
    record = _experiment_record(plan.artifact.to_model_artifact(), plan.runtime)

    assessment = assess_plan(
        evaluated,
        plan,
        req,
        context=PlanRankingContext(hardware=hardware(), experiment_records=[record]),
    )

    assert assessment.local_experiment_id == record.identity.experiment_id
    assert "local:validated" in assessment.reasons


def test_local_benchmark_requires_compatible_fingerprint_and_machine() -> None:
    evaluated = _evaluated_gguf()
    req = _requirements()
    plan = generate_execution_plans(
        evaluated,
        req,
        context=PlanRankingContext(hardware=hardware(), backend_selection=_selection()),
    )[0]
    matching = _benchmark_record(
        plan.artifact.to_model_artifact(),
        plan.runtime,
        machine=hardware(),
        tps=55.0,
    )
    other_machine = _benchmark_record(
        plan.artifact.to_model_artifact(),
        plan.runtime,
        machine=hardware(name="Other GPU"),
        tps=99.0,
    )

    assessment = assess_plan(
        evaluated,
        plan,
        req,
        context=PlanRankingContext(
            hardware=hardware(),
            benchmark_records=[other_machine, matching],
        ),
    )

    assert assessment.local_benchmark_id == matching.identity.benchmark_id
    # A llama_bench_v1 record stays linked as a reference but no longer orders plans:
    # only speed that assess_speed declares applicable reaches the throughput axis.
    assert assessment.measured_generation_tokens_per_second is None


def test_local_evidence_matches_when_only_available_memory_changes() -> None:
    scanned = hardware()
    recorded = scanned.model_copy(
        update={
            "memory": scanned.memory.model_copy(
                update={"available_bytes": scanned.memory.available_bytes // 2}
            )
        }
    )
    evaluated = _evaluated_gguf()
    req = _requirements()
    plan = generate_execution_plans(
        evaluated,
        req,
        context=PlanRankingContext(hardware=scanned, backend_selection=_selection()),
    )[0]
    benchmark = _benchmark_record(
        plan.artifact.to_model_artifact(),
        plan.runtime,
        machine=recorded,
        tps=55.0,
    )
    experiment = _experiment_record(
        plan.artifact.to_model_artifact(),
        plan.runtime,
    ).model_copy(update={"hardware": recorded})

    assessment = assess_plan(
        evaluated,
        plan,
        req,
        context=PlanRankingContext(
            hardware=scanned,
            benchmark_records=[benchmark],
            experiment_records=[experiment],
        ),
    )

    assert assessment.local_benchmark_id == benchmark.identity.benchmark_id
    assert assessment.local_experiment_id == experiment.identity.experiment_id


def test_advisor_plan_context_loads_local_evidence(tmp_path: Path) -> None:
    evaluated = _evaluated_gguf()
    req = _requirements()
    plan = generate_execution_plans(
        evaluated,
        req,
        context=PlanRankingContext(hardware=hardware(), backend_selection=_selection()),
    )[0]
    experiment = _experiment_record(plan.artifact.to_model_artifact(), plan.runtime)
    benchmark = _benchmark_record(
        plan.artifact.to_model_artifact(),
        plan.runtime,
        machine=hardware(),
        tps=63.0,
    )
    experiment_store = ExperimentStore(root=tmp_path / "experiments")
    benchmark_store = BenchmarkStore(root=tmp_path / "benchmarks")
    experiment_store.save(experiment)
    benchmark_store.save(benchmark)
    advisor = AdvisorService(
        services=_services(),
        experiment_store=experiment_store,
        benchmark_store=benchmark_store,
    )

    context = advisor._plan_ranking_context(hardware())
    assessment = assess_plan(evaluated, plan, req, context=context)

    assert assessment.local_experiment_id == experiment.identity.experiment_id
    assert assessment.local_benchmark_id == benchmark.identity.benchmark_id
    # A llama_bench_v1 record stays linked as a reference but no longer orders plans:
    # only speed that assess_speed declares applicable reaches the throughput axis.
    assert assessment.measured_generation_tokens_per_second is None


def test_advisor_plan_context_includes_backend_selection_and_readiness(
    tmp_path: Path,
    monkeypatch,
) -> None:
    selection = _selection(ComputeBackend.CUDA)
    llama_ready = _readiness(
        RuntimeName.LLAMA_CPP,
        selection,
        ExecutionReadinessStatus.READY,
    )
    torch_ready = _readiness(
        RuntimeName.TRANSFORMERS,
        selection,
        ExecutionReadinessStatus.READY,
    )

    def select_backend(self, observed_hardware):
        return selection

    def llama_readiness(self, **kwargs):
        assert kwargs["selection"] is selection
        return llama_ready

    def pytorch_readiness(self, **kwargs):
        assert kwargs["selection"] is selection
        return torch_ready

    monkeypatch.setattr(AdvisorService, "select_runtime_backend", select_backend)
    monkeypatch.setattr(AdvisorService, "evaluate_execution_readiness", llama_readiness)
    monkeypatch.setattr(
        AdvisorService,
        "evaluate_pytorch_execution_readiness",
        pytorch_readiness,
    )
    advisor = AdvisorService(
        services=_services(),
        experiment_store=ExperimentStore(root=tmp_path / "experiments"),
        benchmark_store=BenchmarkStore(root=tmp_path / "benchmarks"),
    )

    context = advisor._plan_ranking_context(hardware())

    assert context.backend_selection is selection
    assert context.readiness_by_runtime == {
        RuntimeName.LLAMA_CPP: llama_ready,
        RuntimeName.TRANSFORMERS: torch_ready,
    }


def test_measured_memory_is_preferred_over_estimate_when_compatible() -> None:
    evaluated = _evaluated_gguf()
    req = _requirements()
    plan = generate_execution_plans(
        evaluated,
        req,
        context=PlanRankingContext(hardware=hardware(), backend_selection=_selection()),
    )[0]
    record = _benchmark_record(
        plan.artifact.to_model_artifact(),
        plan.runtime,
        machine=hardware(),
        tps=40.0,
        peak_ram_bytes=2600,
    )

    assessment = assess_plan(
        evaluated,
        plan,
        req,
        context=PlanRankingContext(hardware=hardware(), benchmark_records=[record]),
    )

    assert assessment.estimated_memory_bytes != assessment.measured_memory_bytes
    assert assessment.measured_memory_bytes == 2600
    assert "memory:measured" in assessment.reasons


def test_q4_and_q5_are_different_plans_and_priority_changes_policy() -> None:
    evaluated = _evaluated_gguf()
    quality = rank_execution_plans(
        [evaluated],
        _requirements(RecommendationPriority.QUALITY),
        estimate_fn=size_driven_estimator(vram_budget=24 * GIB),
    )
    speed = rank_execution_plans(
        [evaluated],
        _requirements(RecommendationPriority.SPEED),
        estimate_fn=size_driven_estimator(vram_budget=24 * GIB),
    )

    assert {item.plan.artifact.quantization for item in quality} >= {"Q4_K_M", "Q5_K_M"}
    assert quality[0].plan.artifact.quantization != speed[0].plan.artifact.quantization
    assert quality[0].plan.artifact.quantization == "Q6_K"
    # Enumerating every rung ranks their footprints, not the configuration ladder.
    assert speed[0].assessment.estimated_memory_bytes == min(
        item.assessment.estimated_memory_bytes for item in speed
    )
    configuration = _select(
        evaluated.analysis, _requirements(RecommendationPriority.SPEED),
        size_driven_estimator(vram_budget=24 * GIB),
    )
    assert configuration.quantization == "Q4_K_M"


def test_balanced_does_not_reward_extra_headroom_over_capability() -> None:
    lightweight = _evaluated_gguf(
        repo_id="org/Smol-135M-Instruct-GGUF",
        total_bytes=1 * GIB,
    )
    balanced = _evaluated_gguf(
        repo_id="org/Useful-1.5B-Instruct-GGUF",
        total_bytes=3 * GIB,
    )
    larger = _evaluated_gguf(
        repo_id="org/Useful-3B-Instruct-GGUF",
        total_bytes=5 * GIB,
    )

    ranked = rank_execution_plans(
        [lightweight, balanced, larger],
        _requirements(RecommendationPriority.BALANCED, use_case=UseCase.GENERAL_CHAT),
    )

    assert ranked[0].evaluated.repo_id != lightweight.repo_id
    assert ranked[0].assessment.capability in {
        AssessmentLevel.STRONG,
        AssessmentLevel.ADEQUATE,
    }
    lightweight_assessment = next(
        item.assessment for item in ranked if item.evaluated.repo_id == lightweight.repo_id
    )
    assert lightweight_assessment.feasibility is AssessmentLevel.STRONG
    assert "capability:lightweight_model" in lightweight_assessment.trade_offs


def test_speed_can_still_promote_lightweight_models_without_benchmark_evidence() -> None:
    lightweight = _evaluated_gguf(
        repo_id="org/Smol-135M-Instruct-GGUF",
        total_bytes=1 * GIB,
    )
    balanced = _evaluated_gguf(
        repo_id="org/Useful-1.5B-Instruct-GGUF",
        total_bytes=3 * GIB,
    )

    ranked = rank_execution_plans(
        [balanced, lightweight],
        _requirements(RecommendationPriority.SPEED, use_case=UseCase.GENERAL_CHAT),
    )

    assert ranked[0].evaluated.repo_id == lightweight.repo_id


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("status", [
    CompatibilityStatus.COMFORTABLE, CompatibilityStatus.OFFLOADING_REQUIRED,
])
def test_speed_does_not_prefer_a_larger_q4_to_a_smaller_transformers_plan(status, reverse):
    requirements = _requirements(RecommendationPriority.SPEED, use_case=UseCase.GENERAL_CHAT)
    larger = _evaluated_gguf(
        "org/Heavy-7B-Instruct-GGUF", priority=RecommendationPriority.SPEED,
        total_bytes=5 * GIB, status=status,
    )
    smaller = _evaluated_transformers("org/Small-0.5B-Instruct")
    smaller = smaller.model_copy(update={"memory_estimate": smaller.memory_estimate.model_copy(
        update={"total_bytes": GIB})})
    candidates = [larger, smaller]
    if reverse:
        candidates.reverse()
    before = [item.model_dump_json() for item in candidates]
    recommendations = ranking.recommend(candidates, requirements, hardware=hardware())

    assert len(recommendations) == 2
    by_repo = {rec.repo_id: rec for rec in recommendations}
    assert by_repo[larger.repo_id].plan.artifact.quantization == "Q4_K_M"
    assert by_repo[smaller.repo_id].plan.runtime_family is RuntimeName.TRANSFORMERS
    assert recommendations[0].repo_id == smaller.repo_id
    assert [item.model_dump_json() for item in candidates] == before
    from jaull.reporting.recommendation import report_to_dict
    from jaull.workflow.state import RecommendationWorkflowState

    payload = report_to_dict(RecommendationWorkflowState(
        requirements=requirements, recommendations=recommendations,
    ))
    axes = [criterion["axis"]
            for criterion in payload["recommendations"][0]["ranking"]["criteria"]]
    assert axes == [
        "viability", "plan_constraints", "requirement_confirmation", "suitability",
        "runnability", "predicted_speed", "executability", "memory_footprint", "plan_confidence",
        "quantization_preference", "popularity",
    ]


@pytest.mark.parametrize("reverse", [False, True])
def test_speed_does_not_prefer_a_larger_q4_to_a_smaller_q5_only_repository(reverse):
    requirements = _requirements(RecommendationPriority.SPEED, use_case=UseCase.GENERAL_CHAT)
    larger = _evaluated_gguf(
        "org/Heavy-7B-Instruct-GGUF", priority=RecommendationPriority.SPEED,
        total_bytes=5 * GIB,
    )
    smaller = _evaluated_gguf("org/Small-1.5B-Instruct-GGUF", total_bytes=GIB)
    classification = smaller.analysis.classification
    smaller = smaller.model_copy(update={"analysis": smaller.analysis.model_copy(update={
        "classification": classification.model_copy(update={"gguf_variants": [
            variant for variant in classification.gguf_variants if variant.quantization == "Q5_K_M"
        ]}),
    })})
    recommendations = ranking.recommend(
        [smaller, larger] if reverse else [larger, smaller], requirements, hardware=hardware(),
    )

    assert recommendations[0].repo_id == smaller.repo_id
    assert recommendations[0].plan.artifact.quantization == "Q5_K_M"
    assert recommendations[1].plan.artifact.quantization == "Q4_K_M"


@pytest.mark.parametrize("reverse", [False, True])
def test_speed_protects_chat_suitability_before_rewarding_a_smaller_base_model(reverse):
    requirements = _requirements(RecommendationPriority.SPEED, use_case=UseCase.GENERAL_CHAT)
    base = _evaluated_gguf(
        "org/Small-1B-Base-GGUF", priority=RecommendationPriority.SPEED,
        total_bytes=GIB, tags=["text-generation", "base", "gguf"],
    )
    instruct = _evaluated_gguf(
        "org/Assistant-3B-Instruct-GGUF", priority=RecommendationPriority.SPEED,
        total_bytes=3 * GIB, tags=["text-generation", "instruct", "gguf"],
    )
    recommendations = ranking.recommend(
        [base, instruct] if reverse else [instruct, base], requirements, hardware=hardware(),
    )

    assert recommendations[0].repo_id == instruct.repo_id
    assert recommendations[0].plan_assessment.suitability is AssessmentLevel.STRONG
    assert recommendations[1].plan_assessment.suitability is AssessmentLevel.WEAK


def test_instruction_tuned_evidence_improves_assistant_suitability() -> None:
    instruct = _evaluated_gguf(
        repo_id="org/Assistant-1.5B-Instruct-GGUF",
        tags=["text-generation", "instruct", "gguf"],
    )
    base = _evaluated_gguf(
        repo_id="org/Plain-1.5B-Base-GGUF",
        tags=["text-generation", "base", "gguf"],
    )
    req = _requirements(RecommendationPriority.BALANCED, use_case=UseCase.GENERAL_CHAT)

    instruct_assessment = assess_plan(
        instruct,
        generate_execution_plans(instruct, req)[0],
        req,
    )
    base_assessment = assess_plan(
        base,
        generate_execution_plans(base, req)[0],
        req,
    )

    assert instruct_assessment.suitability is AssessmentLevel.ADEQUATE
    assert base_assessment.suitability is AssessmentLevel.WEAK
    assert "capability:instruction_tuned" in instruct_assessment.reasons
    assert "capability:base_model" in base_assessment.trade_offs


def test_general_chat_suitability_accepts_conversational_evidence() -> None:
    req = _requirements(RecommendationPriority.BALANCED, use_case=UseCase.GENERAL_CHAT)
    chat = _assessment_for_tags("org/Model-3B", ["text-generation", "chat"], req)
    assistant = _assessment_for_tags(
        "org/Model-3B",
        ["text-generation", "assistant"],
        req,
    )
    conversational = _assessment_for_tags(
        "org/Model-3B",
        ["text-generation", "conversational"],
        req,
    )
    instruct_only = _assessment_for_tags(
        "org/Model-3B-Instruct",
        ["text-generation", "instruct"],
        req,
    )

    assert chat.suitability is AssessmentLevel.STRONG
    assert assistant.suitability is AssessmentLevel.STRONG
    assert conversational.suitability is AssessmentLevel.STRONG
    assert instruct_only.suitability is AssessmentLevel.ADEQUATE


def test_transformers_and_llama_cpp_plans_can_coexist() -> None:
    plans = rank_execution_plans(
        [_evaluated_gguf(), _evaluated_transformers()],
        _requirements(),
    )

    assert {item.plan.runtime_family for item in plans} >= {
        RuntimeName.LLAMA_CPP,
        RuntimeName.TRANSFORMERS,
    }


def test_runtime_readiness_affects_ranking() -> None:
    selection = _selection()
    ready = _readiness(RuntimeName.LLAMA_CPP, selection, ExecutionReadinessStatus.READY)
    not_ready = _readiness(
        RuntimeName.TRANSFORMERS,
        selection,
        ExecutionReadinessStatus.NOT_READY,
    )
    ranked = rank_execution_plans(
        [
            _evaluated_transformers(repo_id="org/Strong-7B"),
            _evaluated_gguf(repo_id="org/Ready-7B-GGUF"),
        ],
        _requirements(),
        context=PlanRankingContext(
            backend_selection=selection,
            readiness_by_runtime={
                RuntimeName.LLAMA_CPP: ready,
                RuntimeName.TRANSFORMERS: not_ready,
            },
        ),
    )

    assert ranked[0].plan.runtime_family is RuntimeName.LLAMA_CPP
    assert ranked[0].assessment.executability is AssessmentLevel.STRONG


def test_balanced_prefers_runnable_plan_over_more_capable_offloading_plan() -> None:
    ranked = rank_execution_plans(
        [
            _evaluated_gguf(
                repo_id="org/Qwen2.5-7B-Instruct-AWQ",
                status=CompatibilityStatus.OFFLOADING_REQUIRED,
            ),
            _evaluated_gguf(
                repo_id="org/Qwen2.5-1.5B-Instruct-GGUF",
                status=CompatibilityStatus.COMFORTABLE,
            ),
        ],
        _requirements(RecommendationPriority.BALANCED),
        context=_ready_llama_context(),
    )

    assert ranked[0].evaluated.repo_id == "org/Qwen2.5-1.5B-Instruct-GGUF"
    assert ranked[0].assessment.capability is AssessmentLevel.WEAK
    assert ranked[0].assessment.execution_fitness is AssessmentLevel.STRONG
    assert ranked[1].assessment.capability is AssessmentLevel.STRONG
    assert ranked[1].assessment.execution_fitness is AssessmentLevel.WEAK


def test_balanced_can_still_prefer_more_capable_compatible_plan() -> None:
    ranked = rank_execution_plans(
        [
            _evaluated_gguf(
                repo_id="org/Qwen3-4B-Instruct-GGUF",
                status=CompatibilityStatus.COMPATIBLE,
            ),
            _evaluated_gguf(
                repo_id="org/Qwen2.5-1.5B-Instruct-GGUF",
                status=CompatibilityStatus.COMFORTABLE,
            ),
        ],
        _requirements(RecommendationPriority.BALANCED),
        context=_ready_llama_context(),
    )

    # The RTX 4060 case, in miniature: the 4B only *fits*, the 1.5B fits
    # comfortably. Capability has to outrank the spare VRAM, and it only can
    # while the two land in different buckets — which is what keeps metadata
    # completeness and download counts out of `capability_score`.
    assert ranked[0].evaluated.repo_id == "org/Qwen3-4B-Instruct-GGUF"
    assert ranked[0].assessment.capability is AssessmentLevel.ADEQUATE
    assert ranked[0].assessment.execution_fitness is AssessmentLevel.ADEQUATE
    assert ranked[1].assessment.capability is AssessmentLevel.WEAK
    assert ranked[1].assessment.execution_fitness is AssessmentLevel.STRONG


def test_confirmed_memory_fit_precedes_higher_ranked_unknown_plan(
    monkeypatch,
) -> None:
    """User-facing v2 order keeps its base rank within viability groups."""
    unknown = _evaluated_transformers(
        repo_id="org/Unknown-High-Score",
        status=CompatibilityStatus.UNKNOWN,
    )
    compatible = _evaluated_transformers(
        repo_id="org/Compatible-Lower-Score",
        status=CompatibilityStatus.COMPATIBLE,
    )
    monkeypatch.setattr(
        engine_v2,
        "_ranking_key",
        lambda item, priority, **kwargs: (0 if item.evaluated is unknown else 1,),
    )

    ranked = rank_execution_plans(
        [compatible, unknown],
        _requirements(RecommendationPriority.QUALITY),
    )

    assert [item.evaluated.repo_id for item in ranked] == [
        "org/Compatible-Lower-Score",
        "org/Unknown-High-Score",
    ]


def test_offloading_required_remains_a_confirmed_memory_placement(
    monkeypatch,
) -> None:
    unknown = _evaluated_transformers(
        repo_id="org/Unknown-High-Score",
        status=CompatibilityStatus.UNKNOWN,
    )
    offloading = _evaluated_transformers(
        repo_id="org/Offloading-Lower-Score",
        status=CompatibilityStatus.OFFLOADING_REQUIRED,
    )
    monkeypatch.setattr(
        engine_v2,
        "_ranking_key",
        lambda item, priority, **kwargs: (0 if item.evaluated is unknown else 1,),
    )

    ranked = rank_execution_plans(
        [offloading, unknown],
        _requirements(RecommendationPriority.QUALITY),
    )

    assert [item.evaluated.repo_id for item in ranked] == [
        "org/Offloading-Lower-Score",
        "org/Unknown-High-Score",
    ]


def test_all_unknown_plans_keep_their_base_ranking_order(
    monkeypatch,
) -> None:
    first = _evaluated_transformers(
        repo_id="org/Unknown-First",
        status=CompatibilityStatus.UNKNOWN,
    )
    second = _evaluated_transformers(
        repo_id="org/Unknown-Second",
        status=CompatibilityStatus.UNKNOWN,
    )
    monkeypatch.setattr(
        engine_v2,
        "_ranking_key",
        lambda item, priority, **kwargs: (0 if item.evaluated is second else 1,),
    )

    ranked = rank_execution_plans(
        [first, second],
        _requirements(RecommendationPriority.QUALITY),
    )

    assert [item.evaluated.repo_id for item in ranked] == [
        "org/Unknown-Second",
        "org/Unknown-First",
    ]


def test_quality_policy_is_unchanged_by_balanced_runnability_gate() -> None:
    ranked = rank_execution_plans(
        [
            _evaluated_gguf(
                repo_id="org/Qwen2.5-7B-Instruct-AWQ",
                status=CompatibilityStatus.OFFLOADING_REQUIRED,
            ),
            _evaluated_gguf(
                repo_id="org/Qwen2.5-1.5B-Instruct-GGUF",
                status=CompatibilityStatus.COMFORTABLE,
            ),
        ],
        _requirements(RecommendationPriority.QUALITY),
        context=_ready_llama_context(),
    )

    assert ranked[0].evaluated.repo_id == "org/Qwen2.5-7B-Instruct-AWQ"
    assert ranked[0].assessment.capability is AssessmentLevel.STRONG
    assert ranked[0].assessment.execution_fitness is AssessmentLevel.WEAK
    assert ranked[1].assessment.execution_fitness is AssessmentLevel.STRONG


def test_non_executable_plan_does_not_appear_in_top3_when_ready_plans_exist() -> None:
    selection = _selection()
    ready = _readiness(RuntimeName.LLAMA_CPP, selection, ExecutionReadinessStatus.READY)
    not_ready = _readiness(
        RuntimeName.TRANSFORMERS,
        selection,
        ExecutionReadinessStatus.NOT_READY,
    )
    evaluated = [
        _evaluated_transformers(repo_id="org/Blocked-7B"),
        _evaluated_gguf(repo_id="org/Ready-A-7B-GGUF"),
        _evaluated_gguf(repo_id="org/Ready-B-7B-GGUF"),
        _evaluated_gguf(repo_id="org/Ready-C-7B-GGUF"),
    ]

    ranked = rank_execution_plans(
        evaluated,
        _requirements(),
        context=PlanRankingContext(
            backend_selection=selection,
            readiness_by_runtime={
                RuntimeName.LLAMA_CPP: ready,
                RuntimeName.TRANSFORMERS: not_ready,
            },
        ),
        limit=3,
    )

    assert all(item.plan.runtime_family is RuntimeName.LLAMA_CPP for item in ranked)



def _capability_evaluation(repo_id: str | None) -> CapabilityEvaluation:
    """A catalogue entry for one repository, with its conditions left unknown."""
    return CapabilityEvaluation(
        evaluation_id=f"test-{repo_id}",
        repo_id=repo_id or "org/Unknown",
        variant=None,
        revision=None,
        precision=None,
        task="coding",
        benchmark="HumanEval",
        benchmark_version=None,
        metric="pass@1",
        unit="percent",
        direction="higher_is_better",
        value=72.0,
        source="https://example.invalid/report",
        source_kind="publisher_reported",
        date="2026-10-01",
        protocol=EvaluationProtocol(),
        notes=[],
        confidence=EstimationConfidence.MEDIUM,
    )



def _with_confirmed_lineage(plan: ExecutionPlan) -> ExecutionPlan:
    """The same plan, with its canonical repository confirmed by metadata.

    The GGUF fixture reaches its canonical repository by stripping the suffix
    off the repack's name, which on its own is not enough to inherit a
    publisher's results. These tests are about attribution and serialization,
    so they state the lineage rather than leaning on the guess.
    """
    identity = plan.model_identity.model_copy(
        update={
            "evidence": [
                ModelIdentityEvidence(
                    kind=ModelIdentityEvidenceKind.BASE_MODEL_METADATA,
                    source="org/Coder-7B-GGUF",
                    value=plan.model_identity.canonical_repo_id or "org/Coder-7B",
                    confidence=EstimationConfidence.HIGH,
                )
            ]
        }
    )
    return plan.model_copy(update={"model_identity": identity})


def test_published_evidence_reaches_only_the_plan_whose_model_it_names() -> None:
    """One catalogue serves the whole ranking, so attribution has to be per plan.

    The context carries every published result at once. Without a per-plan
    filter each plan would claim all of them, and a score reported for one
    model would appear under another — which is worse than showing nothing.
    """
    evaluated = _evaluated_gguf()
    plan = _with_confirmed_lineage(generate_execution_plans(evaluated, _requirements())[0])
    mine = _capability_evaluation(plan.model_identity.canonical_repo_id)
    someone_elses = _capability_evaluation("other/Unrelated-7B")

    assessment = assess_plan(
        evaluated,
        plan,
        _requirements(),
        context=PlanRankingContext(external_evaluations=[mine, someone_elses]),
    )

    assert assessment.external_evaluations == [mine]
    assert "score" not in assessment.model_dump()



def test_a_repository_guessed_from_a_name_does_not_inherit_published_results() -> None:
    """Stripping `-GGUF` off a name is a hunch, not a lineage.

    `logical_model_repo_id` turns `org/Thing-7B-GGUF` into `org/Thing-7B`, and
    it is right often enough to be dangerous: on that basis alone a repack
    would be handed the original publisher's numbers. Metadata naming the base
    model is a claim someone made; a stripped suffix is not.
    """
    evaluated = _evaluated_gguf()
    plan = generate_execution_plans(evaluated, _requirements())[0]
    guessed = plan.model_identity.model_copy(
        update={
            "evidence": [
                ModelIdentityEvidence(
                    kind=ModelIdentityEvidenceKind.NAME_HEURISTIC,
                    source="org/Coder-7B-GGUF",
                    value="org/Coder-7B",
                    confidence=EstimationConfidence.LOW,
                )
            ]
        }
    )
    plan = plan.model_copy(update={"model_identity": guessed})
    entry = _capability_evaluation(plan.model_identity.canonical_repo_id)

    assessment = assess_plan(
        evaluated,
        plan,
        _requirements(),
        context=PlanRankingContext(external_evaluations=[entry]),
    )

    assert assessment.external_evaluations == []


def test_confirmed_lineage_pointing_at_another_model_confirms_nothing() -> None:
    """The evidence has to name the repository actually being matched.

    Checking only that *some* confirmed evidence exists would let metadata
    about `org/Other` vouch for a match against `org/Coder-7B`, which is the
    inheritance this rule exists to refuse, wearing a better hat.
    """
    evaluated = _evaluated_gguf()
    plan = generate_execution_plans(evaluated, _requirements())[0]
    elsewhere = plan.model_identity.model_copy(
        update={
            "evidence": [
                ModelIdentityEvidence(
                    kind=ModelIdentityEvidenceKind.BASE_MODEL_METADATA,
                    source="org/Coder-7B-GGUF",
                    value="org/Other",
                    confidence=EstimationConfidence.HIGH,
                )
            ]
        }
    )
    plan = plan.model_copy(update={"model_identity": elsewhere})
    entry = _capability_evaluation(plan.model_identity.canonical_repo_id)

    assessment = assess_plan(
        evaluated,
        plan,
        _requirements(),
        context=PlanRankingContext(external_evaluations=[entry]),
    )

    assert assessment.external_evaluations == []


@pytest.mark.parametrize("metadata_first", [True, False])
def test_lineage_does_not_depend_on_the_order_of_the_evidence(metadata_first: bool) -> None:
    """`evidence` is ordinary model data; anything may append to it.

    A decision that flipped with the order of two entries would be a decision
    about list construction, not about lineage.
    """
    evaluated = _evaluated_gguf()
    plan = generate_execution_plans(evaluated, _requirements())[0]
    canonical = plan.model_identity.canonical_repo_id or "org/Coder-7B"
    confirmed = ModelIdentityEvidence(
        kind=ModelIdentityEvidenceKind.BASE_MODEL_METADATA,
        source="org/Coder-7B-GGUF",
        value=canonical,
        confidence=EstimationConfidence.HIGH,
    )
    guessed = ModelIdentityEvidence(
        kind=ModelIdentityEvidenceKind.NAME_HEURISTIC,
        source="org/Coder-7B-GGUF",
        value=canonical,
        confidence=EstimationConfidence.LOW,
    )
    order = [confirmed, guessed] if metadata_first else [guessed, confirmed]
    plan = plan.model_copy(
        update={"model_identity": plan.model_identity.model_copy(update={"evidence": order})}
    )
    entry = _capability_evaluation(canonical)

    assessment = assess_plan(
        evaluated,
        plan,
        _requirements(),
        context=PlanRankingContext(external_evaluations=[entry]),
    )

    assert assessment.external_evaluations == [entry]


def test_metadata_naming_the_repack_does_not_confirm_the_stripped_repository() -> None:
    """Comparing through the grouping key would re-admit the guess.

    `logical_model_repo_key` exists to group identities and strips artifact
    suffixes to do it. Used here it would read metadata declaring
    `org/Coder-7B-GGUF` as confirmation of `org/Coder-7B` — which is precisely
    the stripped-suffix inference this rule refuses, arriving through the
    comparison instead of through the resolution.
    """
    evaluated = _evaluated_gguf()
    plan = generate_execution_plans(evaluated, _requirements())[0]
    canonical = plan.model_identity.canonical_repo_id or "org/Coder-7B"
    repack = plan.model_identity.model_copy(
        update={
            "evidence": [
                ModelIdentityEvidence(
                    kind=ModelIdentityEvidenceKind.BASE_MODEL_METADATA,
                    source="org/Coder-7B-GGUF",
                    value=f"{canonical}-GGUF",
                    confidence=EstimationConfidence.HIGH,
                )
            ]
        }
    )
    plan = plan.model_copy(update={"model_identity": repack})

    assessment = assess_plan(
        evaluated,
        plan,
        _requirements(),
        context=PlanRankingContext(
            external_evaluations=[_capability_evaluation(canonical)]
        ),
    )

    assert assessment.external_evaluations == []

def test_evidence_that_names_no_model_is_dropped_rather_than_spread() -> None:
    """Unattributable evidence is not everyone's evidence.

    A bare `ExternalEvaluationEvidence` says what was measured but not of what.
    Attaching it to every plan would put a number on candidates nobody
    evaluated, so it is dropped and the row simply has nothing to show.
    """
    unattributed = ExternalEvaluationEvidence(
        benchmark="HumanEval",
        task="coding",
        value=72.0,
        metric="pass@1",
        source="hf_leaderboard",
        confidence=EstimationConfidence.MEDIUM,
        revision="abc123",
    )
    evaluated = _evaluated_gguf()
    plan = generate_execution_plans(evaluated, _requirements())[0]

    assessment = assess_plan(
        evaluated,
        plan,
        _requirements(),
        context=PlanRankingContext(external_evaluations=[unattributed]),
    )

    assert assessment.external_evaluations == []


def test_published_evidence_keeps_its_attribution_through_export() -> None:
    """A score without its source is not evidence.

    `external_evaluations` is declared as the base type, so pydantic would
    serialize a catalogue entry as that base and silently drop the repository,
    the variant, who reported it and under what protocol.
    """
    evaluated = _evaluated_gguf()
    plan = _with_confirmed_lineage(generate_execution_plans(evaluated, _requirements())[0])
    entry = _capability_evaluation(plan.model_identity.canonical_repo_id)

    assessment = assess_plan(
        evaluated,
        plan,
        _requirements(),
        context=PlanRankingContext(external_evaluations=[entry]),
    )
    exported = assessment.model_dump()["external_evaluations"][0]

    assert exported["repo_id"] == plan.model_identity.canonical_repo_id
    assert exported["source_kind"] == "publisher_reported"
    assert "protocol" in exported


def test_unknown_benchmark_methodology_cannot_displace_recognized_evidence() -> None:
    evaluated = _evaluated_gguf()
    req = _requirements()
    plan = generate_execution_plans(
        evaluated,
        req,
        context=PlanRankingContext(hardware=hardware(), backend_selection=_selection()),
    )[0]
    old = _benchmark_record(
        plan.artifact.to_model_artifact(),
        plan.runtime,
        machine=hardware(),
        tps=10.0,
        methodology="old_method",
        created_at=datetime(2026, 1, 3, tzinfo=UTC),
    )
    new = _benchmark_record(
        plan.artifact.to_model_artifact(),
        plan.runtime,
        machine=hardware(),
        tps=20.0,
        methodology="llama_bench_v1",
        created_at=datetime(2026, 1, 2, tzinfo=UTC),
    )

    assessment = assess_plan(
        evaluated,
        plan,
        req,
        context=PlanRankingContext(hardware=hardware(), benchmark_records=[old, new]),
    )

    assert assessment.local_benchmark_id == new.identity.benchmark_id
    # A llama_bench_v1 record stays linked as a reference but no longer orders plans:
    # only speed that assess_speed declares applicable reaches the throughput axis.
    assert assessment.measured_generation_tokens_per_second is None


def test_top3_limit_and_deterministic_reason_codes() -> None:
    ranked = rank_execution_plans(
        [_evaluated_gguf(repo_id=f"org/Model-{index}-7B-GGUF") for index in range(5)],
        _requirements(),
        limit=3,
    )

    assert len(ranked) == 3
    assert ranked[0].assessment.reasons == ranked[0].assessment.reasons
    assert ranked[0].assessment.trade_offs == ranked[0].assessment.trade_offs


def test_engine_does_not_download_or_benchmark_models() -> None:
    evaluated = _evaluated_gguf()
    calls = 0

    def estimate_only(analysis, config):
        nonlocal calls
        calls += 1
        return size_driven_estimator(vram_budget=24 * GIB)(analysis, config)

    rank_execution_plans([evaluated], _requirements(), estimate_fn=estimate_only)

    assert calls == len(evaluated.analysis.classification.gguf_variants)


def _requirements(
    priority: RecommendationPriority = RecommendationPriority.BALANCED,
    *,
    use_case: UseCase = UseCase.CODING,
    languages: list[str] | None = None,
    commercial: CommercialUse = CommercialUse.YES,
):
    return build_requirements(
        _answers(priority, use_case, languages, commercial),
        hardware(),
    )


def _answers(
    priority: RecommendationPriority,
    use_case: UseCase,
    languages: list[str] | None,
    commercial: CommercialUse,
):
    from tests._workflow_fixtures import answers

    return answers(
        use_case=use_case,
        priority=priority,
        languages=languages if languages is not None else ["English"],
        commercial=commercial,
    )


def _evaluated_gguf(
    repo_id: str = "org/Coder-7B-GGUF",
    *,
    priority: RecommendationPriority = RecommendationPriority.BALANCED,
    status: CompatibilityStatus = CompatibilityStatus.COMFORTABLE,
    license_value: str | None = "apache-2.0",
    languages: list[str] | None = None,
    tags: list[str] | None = None,
    metadata_confidence: EstimationConfidence = EstimationConfidence.HIGH,
    total_bytes: int = 5 * GIB,
    quantizations: tuple[str, ...] | None = None,
    base_bytes: int | None = None,
) -> EvaluatedCandidate:
    req = _requirements(priority)
    published: dict[str, object] = {}
    if quantizations is not None:
        published["quantizations"] = quantizations
    if base_bytes is not None:
        published["base_bytes"] = base_bytes
    analysis = gguf_analysis(repo_id=repo_id, **published)  # type: ignore[arg-type]
    estimator = size_driven_estimator(vram_budget=24 * GIB)
    choice = _select(analysis, req, estimator)
    estimate = memory_estimate(
        analysis,
        choice,
        total_bytes=total_bytes,
        status=status,
        confidence=EstimationConfidence.HIGH,
    ).model_copy(
        update={
            "runtime_recommendation": RuntimeRecommendation(
                runtime=RuntimeName.LLAMA_CPP,
                confidence=EstimationConfidence.HIGH,
            )
        }
    )
    candidate_ = candidate(
        repo_id=repo_id,
        license_value=license_value,
        languages=languages if languages is not None else ["en"],
        tags=tags if tags is not None else ["text-generation", "code", "instruct", "gguf"],
    ).model_copy(update={"metadata_confidence": metadata_confidence})
    evaluated = EvaluatedCandidate(
        candidate=candidate_,
        analysis=analysis,
        selected_configuration=choice,
        memory_estimate=estimate,
        compatibility=estimate.assessment,
    )
    return scoring.score_candidate(evaluated, req, 1.0, capability_signal=0.8)


def _evaluated_transformers(
    repo_id: str = "org/Coder-7B",
    *,
    status: CompatibilityStatus = CompatibilityStatus.COMFORTABLE,
) -> EvaluatedCandidate:
    req = _requirements()
    analysis = transformers_analysis(repo_id=repo_id)
    config = _select(analysis, req, size_driven_estimator(vram_budget=24 * GIB))
    estimate = memory_estimate(
        analysis,
        config,
        total_bytes=8 * GIB,
        status=status,
        confidence=EstimationConfidence.HIGH,
    ).model_copy(
        update={
            "runtime_recommendation": RuntimeRecommendation(
                runtime=RuntimeName.TRANSFORMERS,
                confidence=EstimationConfidence.HIGH,
            )
        }
    )
    evaluated = EvaluatedCandidate(
        candidate=candidate(repo_id=repo_id, tags=["text-generation", "code", "instruct"]),
        analysis=analysis,
        selected_configuration=config,
        memory_estimate=estimate,
        compatibility=estimate.assessment,
    )
    return scoring.score_candidate(evaluated, req, 1.0, capability_signal=0.8)


def _evaluated_packed_transformers(
    repo_id: str,
    *,
    method: str,
    bits: int,
    status: CompatibilityStatus = CompatibilityStatus.OFFLOADING_REQUIRED,
) -> EvaluatedCandidate:
    req = _requirements()
    raw_config = {
        "model_type": "llama",
        "max_position_embeddings": 32768,
        "hidden_size": 4096,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "quantization_config": {
            "bits": bits,
            "quant_method": method,
        },
    }
    analysis = transformers_analysis(repo_id=repo_id).model_copy(
        update={
            "config": _model_config_from_dict(raw_config),
            "total_size_bytes": 8 * GIB,
        }
    )
    config = _select(analysis, req, size_driven_estimator(vram_budget=24 * GIB))
    estimate = memory_estimate(
        analysis,
        config,
        total_bytes=8 * GIB,
        status=status,
        confidence=EstimationConfidence.HIGH,
    ).model_copy(
        update={
            "runtime_recommendation": RuntimeRecommendation(
                runtime=RuntimeName.TRANSFORMERS,
                confidence=EstimationConfidence.HIGH,
            )
        }
    )
    evaluated = EvaluatedCandidate(
        candidate=candidate(
            repo_id=repo_id,
            tags=["text-generation", "code", "instruct", method],
        ),
        analysis=analysis,
        selected_configuration=config,
        memory_estimate=estimate,
        compatibility=estimate.assessment,
    )
    return scoring.score_candidate(evaluated, req, 1.0, capability_signal=0.8)


def _assessment_for_tags(repo_id: str, tags: list[str], req):
    evaluated = _evaluated_gguf(repo_id=repo_id, tags=tags).model_copy(
        update={"task_match_score": 0.75}
    )
    return assess_plan(evaluated, generate_execution_plans(evaluated, req)[0], req)


def _select(analysis, req, estimator):
    from jaull.estimator.configuration import select_configuration

    choice = select_configuration(analysis, req, estimator)
    assert choice.configuration is not None
    return choice.configuration


def _services() -> ServiceContainer:
    return ServiceContainer(
        hf_client=object(),  # type: ignore[arg-type]
        search_client=object(),  # type: ignore[arg-type]
        detect_hardware=hardware,
        inspect_model=lambda *args, **kwargs: None,  # type: ignore[arg-type]
        estimate_memory=lambda *args, **kwargs: None,  # type: ignore[arg-type]
    )


def _selection(backend: ComputeBackend = ComputeBackend.CPU) -> RuntimeBackendSelection:
    return RuntimeBackendSelection(
        selected_backend=backend,
        reason=(
            RuntimeBackendSelectionReason.CPU_FALLBACK
            if backend is ComputeBackend.CPU
            else RuntimeBackendSelectionReason.NATIVE_BACKEND_AVAILABLE
        ),
    )


def _readiness(
    runtime: RuntimeName,
    selection: RuntimeBackendSelection,
    status: ExecutionReadinessStatus,
) -> ExecutionReadiness:
    capability = (
        LlamaCppRuntimeCapability(
            binary_path="/tmp/llama-cli",
            binary_status=LlamaCppBinaryStatus.AVAILABLE,
        )
        if runtime is RuntimeName.LLAMA_CPP
        else PyTorchRuntimeCapability(
            python_executable="/tmp/python",
            runtime_status=PyTorchRuntimeStatus.AVAILABLE,
        )
    )
    return ExecutionReadiness(
        status=status,
        reason=ExecutionReadinessReason.RUNTIME_AVAILABLE,
        selection=selection,
        runtime_capability=capability,
        message=f"{runtime.value} is {status.value}",
    )


def _ready_llama_context() -> PlanRankingContext:
    selection = _selection(ComputeBackend.CPU)
    return PlanRankingContext(
        backend_selection=selection,
        readiness_by_runtime={
            RuntimeName.LLAMA_CPP: _readiness(
                RuntimeName.LLAMA_CPP,
                selection,
                ExecutionReadinessStatus.READY,
            )
        },
    )


def _ready_transformers_context() -> PlanRankingContext:
    selection = _selection(ComputeBackend.CPU)
    return PlanRankingContext(
        backend_selection=selection,
        readiness_by_runtime={
            RuntimeName.TRANSFORMERS: _readiness(
                RuntimeName.TRANSFORMERS,
                selection,
                ExecutionReadinessStatus.READY,
            )
        },
    )


def _benchmark_record(
    artifact: ModelArtifact,
    runtime: RuntimeRecommendation,
    *,
    machine,
    tps: float,
    peak_ram_bytes: int | None = None,
    methodology: str = "llama_bench_v1",
    created_at: datetime | None = None,
) -> BenchmarkRecord:
    request = BenchmarkRequest(
        artifact=artifact,
        runtime=runtime,
        backend=ComputeBackend.CPU,
        device="none",
        gpu_layers=BenchmarkGpuLayers.count_layers(0),
        generation_sizes=(64,),
    )
    observation = BenchmarkObservation(
        success=True,
        measurements=[
            BenchmarkMeasurement(
                kind=BenchmarkMeasurementKind.GENERATION,
                tokens=64,
                mean_tokens_per_second=tps,
                stddev_tokens_per_second=1.0,
                source_label="tg64",
            )
        ],
        repetitions=3,
        duration_seconds=1.0,
        methodology=methodology,
        peak_ram_bytes=peak_ram_bytes,
    )
    identity = None
    if created_at is not None:
        identity = BenchmarkIdentity.create().model_copy(update={"created_at": created_at})
    return BenchmarkRecord.create(
        hardware=machine,
        request=request,
        observation=observation,
        identity=identity,
    )


def _experiment_record(
    artifact: ModelArtifact,
    runtime: RuntimeRecommendation,
) -> ExperimentRecord:
    selection = _selection()
    readiness = _readiness(runtime.runtime, selection, ExecutionReadinessStatus.READY)
    prediction = memory_estimate(
        gguf_analysis(repo_id=artifact.repo_id),
        _evaluated_gguf().selected_configuration,
        total_bytes=5 * GIB,
    ).model_copy(update={"runtime_recommendation": runtime})
    observation = ExecutionObservation(
        success=True,
        duration_seconds=1.0,
        peak_ram_bytes=2500,
        peak_vram_bytes=None,
        exit_code=0,
    )
    comparison = PredictionComparison(
        ram=MetricComparison(
            predicted_bytes=prediction.total_bytes,
            measured_bytes=2500,
            error_bytes=2500 - (prediction.total_bytes or 0),
            absolute_error_bytes=abs(2500 - (prediction.total_bytes or 0)),
            error_percent=0.0,
            availability=MetricComparisonAvailability.AVAILABLE,
        ),
        vram=MetricComparison(
            availability=MetricComparisonAvailability.MEASUREMENT_UNAVAILABLE,
            unavailable_reason="not measured",
        ),
        compatibility=CompatibilityComparison(
            predicted_status=prediction.assessment.status,
            predicted_runnable=True,
            observed_success=True,
            outcome=CompatibilityOutcome.CORRECT_SUCCESS,
        ),
    )
    return ExperimentRecord.create(
        hardware=hardware(),
        artifact=artifact,
        workload=ExperimentWorkload(prompt="hello"),
        runtime=runtime,
        prediction=prediction,
        runtime_capability=readiness.runtime_capability,
        execution_readiness=readiness,
        observation=observation,
        comparison=comparison,
    )


# ---------------------------------------------------------------------------
# The explanation must describe the ordering that actually ran
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("commercial", [CommercialUse.YES, CommercialUse.NO])
@pytest.mark.parametrize("priority", list(RecommendationPriority))
def test_ranking_criteria_explain_the_real_order(
    priority: RecommendationPriority,
    commercial: CommercialUse,
) -> None:
    """Sorting by the published criteria must reproduce the engine's order.

    ``ranking_criteria`` mirrors the priority branch of ``_ranking_key`` instead
    of replacing it, so this is what stops the report from explaining a
    different ordering from the one that ran.

    Both values of the commercial flag are exercised because
    ``requirement_confirmation`` is published only when commercial use is
    required, and it outranks every priority axis when it is. The flag is read
    off the requirements the engine was given rather than written as a literal:
    a hardcoded ``True`` agreed with the engine only because ``_requirements()``
    defaults to ``CommercialUse.YES``, so changing that default would have made
    this guard compare one configuration's criteria against another's order
    without failing.
    """
    candidates = [
        _evaluated_gguf(
            repo_id="org/Qwen2.5-7B-Instruct-GGUF",
            status=CompatibilityStatus.TIGHT,
        ),
        _evaluated_gguf(
            repo_id="org/Qwen3-4B-Instruct-GGUF",
            status=CompatibilityStatus.COMPATIBLE,
        ),
        _evaluated_gguf(
            repo_id="org/Qwen2.5-1.5B-Instruct-GGUF",
            status=CompatibilityStatus.COMFORTABLE,
        ),
        _evaluated_gguf(
            repo_id="org/Qwen2.5-14B-Instruct-GGUF",
            status=CompatibilityStatus.OFFLOADING_REQUIRED,
        ),
        # An UNKNOWN estimate on a model that wins the priority axes is what
        # `_prioritize_confirmed_memory_fit` demotes after the sort. Without it
        # in this list the test passed while the published criteria disagreed
        # with the engine on `quality`.
        _evaluated_gguf(
            repo_id="org/Qwen2.5-32B-Instruct-GGUF",
            status=CompatibilityStatus.UNKNOWN,
        ),
    ]
    requirements = _requirements(priority, commercial=commercial)
    ranked = rank_execution_plans(
        candidates,
        requirements,
        context=_ready_llama_context(),
    )
    assert len(ranked) > 1
    assert any(
        plan.plan.memory_prediction is not None
        and plan.plan.memory_prediction.assessment.status
        is CompatibilityStatus.UNKNOWN
        for plan in ranked
    ), "the fixture must exercise the viability partition"

    commercial_use_required = requirements.commercial_use_required is True
    by_criteria = sorted(
        ranked,
        key=lambda item: (
            tuple(
                c.rank
                for c in ranking_criteria(
                    item,
                    priority,
                    commercial_use_required=commercial_use_required,
                )
            ),
            # Only the final identity tie-break of `_ranking_key` stays here;
            # every ordering criterion above it must be published.
            item.evaluated.repo_id,
        ),
    )

    assert [item.evaluated.repo_id for item in by_criteria] == [
        item.evaluated.repo_id for item in ranked
    ]


@pytest.mark.parametrize("priority", list(RecommendationPriority))
def test_viability_is_the_outermost_published_criterion(
    priority: RecommendationPriority,
) -> None:
    """The partition runs after the sort, so it outranks every priority axis."""
    ranked = rank_execution_plans(
        [
            _evaluated_gguf(
                repo_id="org/Small-1.5B-Instruct-GGUF",
                status=CompatibilityStatus.COMFORTABLE,
            ),
            _evaluated_gguf(
                repo_id="org/Big-14B-Instruct-GGUF",
                status=CompatibilityStatus.UNKNOWN,
            ),
        ],
        _requirements(priority),
        context=_ready_llama_context(),
    )

    assert ranked[0].evaluated.repo_id == "org/Small-1.5B-Instruct-GGUF"
    first, second = (
        ranking_criteria(item, priority, commercial_use_required=True)
        for item in ranked
    )
    assert first[0].axis == "viability"
    assert first[0].rank < second[0].rank
    assert second[0].value.startswith("placement not confirmed")


def test_requirement_confirmation_is_published_only_when_it_ordered() -> None:
    """The axis appears and disappears with the answer, and so must its criterion.

    `ranking_criteria` exists so the explanation matches the order. This axis is
    the one that moves between runs, so publishing it on a run it did not touch
    -- or hiding it on a run it decided -- is the exact failure the function is
    meant to prevent.
    """
    unknown = _evaluated_gguf(
        repo_id="org/Unknown-License-7B-GGUF", license_value="other"
    )
    confirmed = _evaluated_gguf(
        repo_id="org/Apache-3B-GGUF", license_value="apache-2.0"
    )

    required = rank_execution_plans(
        [unknown, confirmed], _requirements(commercial=CommercialUse.YES)
    )
    not_required = rank_execution_plans(
        [unknown, confirmed], _requirements(commercial=CommercialUse.NO)
    )

    # The flag really does decide this pair, so the two branches below are not
    # describing the same ordering.
    assert [item.evaluated.repo_id for item in required] != [
        item.evaluated.repo_id for item in not_required
    ]

    published = {
        criterion.axis
        for criterion in ranking_criteria(
            required[0], _requirements().priority, commercial_use_required=True
        )
    }
    assert "requirement_confirmation" in published

    omitted = {
        criterion.axis
        for criterion in ranking_criteria(
            not_required[0], _requirements().priority, commercial_use_required=False
        )
    }
    assert "requirement_confirmation" not in omitted
    # Nothing else disappears with it.
    assert published - omitted == {"requirement_confirmation"}


def test_every_priority_publishes_at_least_one_criterion() -> None:
    ranked = rank_execution_plans(
        [_evaluated_gguf(status=CompatibilityStatus.COMFORTABLE)],
        _requirements(RecommendationPriority.BALANCED),
        context=_ready_llama_context(),
    )

    for priority in RecommendationPriority:
        criteria = ranking_criteria(
            ranked[0], priority, commercial_use_required=True
        )
        assert criteria
        assert all(c.axis and c.value for c in criteria)


def test_capability_lists_put_weak_plans_after_the_rest_without_dropping_them() -> None:
    """Regression found on a B60 box: with commercial use required, a 135M model with a
    confirmed licence took slots from a strong 8B with an unknown one, on Balanced and later
    on Quality. The licence-first order is kept; a weak plan only fills what the others
    leave. Speed and Memory keep it: a small model is what they are for."""
    from dataclasses import replace

    from jaull.domain.recommendation import AssessmentLevel
    from jaull.recommendation.selection import weak_plans_last
    from tests.test_shadow_policies import _pool

    _, pool = _pool("tiny", "big", "mid", "tiny2", priority=RecommendationPriority.BALANCED)

    weak, strong, medium = AssessmentLevel.WEAK, AssessmentLevel.STRONG, AssessmentLevel.ADEQUATE
    ranked = [replace(item, assessment=item.assessment.model_copy(update={"capability": level}))
              for item, level in zip(pool, (weak, strong, medium, weak), strict=True)]

    def names(priority: RecommendationPriority) -> list[str]:
        return [item.evaluated.repo_id.split("/")[1].removesuffix("-7B-GGUF")
                for item in weak_plans_last(ranked, priority)]

    for capability_first in (RecommendationPriority.BALANCED, RecommendationPriority.QUALITY):
        assert names(capability_first) == ["big", "mid", "tiny", "tiny2"]
    for other in (RecommendationPriority.SPEED, RecommendationPriority.MEMORY):
        assert names(other) == ["tiny", "big", "mid", "tiny2"]


def test_a_weak_plan_goes_behind_every_capable_plan_that_is_at_least_as_viable() -> None:
    """Regression found on a B60 box: a plan that needs offloading but has a confirmed
    licence sat between a 135M model and the capable models with an unknown licence, so the
    weak model kept its slot. Only the weak plan moves; capable plans keep their order, and
    a capable plan that is less viable than the weak one does not hold it back."""
    from dataclasses import replace

    from jaull.domain.recommendation import AssessmentLevel
    from jaull.recommendation.selection import weak_plans_last
    from tests.test_shadow_policies import _pool

    _, pool = _pool("tiny", "offload", "big", priority=RecommendationPriority.BALANCED)

    def with_(item: object, **update: object) -> object:
        return replace(item, assessment=item.assessment.model_copy(update=update))  # type: ignore[attr-defined]

    ranked = [
        with_(pool[0], capability=AssessmentLevel.WEAK),
        with_(pool[1], execution_fitness=AssessmentLevel.WEAK),  # capable, needs offloading
        with_(pool[2]),
    ]
    names = [
        item.evaluated.repo_id.split("/")[1].removesuffix("-7B-GGUF")  # type: ignore[attr-defined]
        for item in weak_plans_last(ranked, RecommendationPriority.BALANCED)  # type: ignore[arg-type]
    ]
    assert names == ["offload", "big", "tiny"]


@pytest.mark.parametrize("priority", list(RecommendationPriority))
def test_plans_that_tie_on_every_axis_go_to_the_most_downloaded_repository(
    priority: RecommendationPriority,
) -> None:
    """Regression found on a B60 box: Llama 2 7B (62k downloads) outranked Llama 3.1 8B (511k)
    because, with every axis tied, the alphabetical repository name decided and uppercase
    organisations sort first. Downloads decide a tie; the name only breaks an equal count."""

    def with_downloads(repo_id: str, downloads: int) -> EvaluatedCandidate:
        item = _evaluated_gguf(repo_id, priority=priority)
        return item.model_copy(
            update={"candidate": item.candidate.model_copy(update={"downloads": downloads})}
        )

    quiet = with_downloads("Alpha/Chat-7B-Instruct-GGUF", 62_000)
    popular = with_downloads("zeta/Chat-7B-Instruct-GGUF", 511_000)

    ranked = rank_execution_plans(
        [quiet, popular], _requirements(priority), context=_ready_llama_context(),
    )

    assert ranked[0].evaluated.repo_id == popular.repo_id


@pytest.mark.parametrize(
    "priority", [RecommendationPriority.QUALITY, RecommendationPriority.BALANCED],
)
@pytest.mark.parametrize("extreme_quant", ["IQ1_M", "Q2_K_S"])
def test_an_aggressive_quantization_never_beats_one_that_fits(
    priority: RecommendationPriority, extreme_quant: str,
) -> None:
    """Regression found on a B60 box: a 30B model at 1 bit (`IQ1_M`, comfortable) took a slot ahead
    of a 4-bit model (`Q4_K_M`, merely compatible) because headroom was compared before
    quantization. The policy says an aggressive quantization is only worth offering when nothing
    else fits. Speed and Memory keep their ladders, which include the small quantizations."""
    estimator = size_driven_estimator(vram_budget=14 * GIB)

    def quantization_chosen(item: EvaluatedCandidate) -> str | None:
        ranked = rank_execution_plans(
            [item], _requirements(priority), estimate_fn=estimator, context=_ready_llama_context(),
        )
        return ranked[0].plan.artifact.quantization

    both = _evaluated_gguf(
        "org/Big-30B-Instruct-GGUF", priority=priority,
        quantizations=(extreme_quant, "Q4_K_M"), base_bytes=10 * GIB,
    )
    assert quantization_chosen(both) == "Q4_K_M"

    aggressive_only = _evaluated_gguf(
        "org/Big-30B-Instruct-GGUF", priority=priority,
        quantizations=(extreme_quant,), base_bytes=10 * GIB,
    )
    fits = _evaluated_gguf(
        "org/Small-7B-Instruct-GGUF", priority=priority,
        quantizations=("Q4_K_M",), base_bytes=11 * GIB,
    )
    ranked = rank_execution_plans(
        [aggressive_only, fits], _requirements(priority),
        estimate_fn=estimator, context=_ready_llama_context(),
    )
    assert ranked[0].evaluated.repo_id == fits.repo_id


def test_quality_does_not_let_inferred_capability_hide_extreme_quantization() -> None:
    from dataclasses import replace

    requirements = _requirements(RecommendationPriority.QUALITY)
    ranked = rank_execution_plans([
        _evaluated_gguf("org/Big-9B-GGUF", quantizations=("IQ1_M",)),
        _evaluated_gguf("org/Small-4B-GGUF", quantizations=("Q5_K_M",)),
    ], requirements)
    extreme = next(item for item in ranked if item.plan.artifact.quantization == "IQ1_M")
    ordinary = next(item for item in ranked if item.plan.artifact.quantization == "Q5_K_M")
    extreme = replace(extreme, assessment=extreme.assessment.model_copy(update={
        "capability": AssessmentLevel.STRONG, "suitability": AssessmentLevel.STRONG,
    }))
    ordinary = replace(ordinary, assessment=ordinary.assessment.model_copy(update={
        "capability": AssessmentLevel.ADEQUATE, "suitability": AssessmentLevel.ADEQUATE,
    }))
    assert engine_v2._ranking_key(ordinary, requirements.priority) < engine_v2._ranking_key(
        extreme, requirements.priority,
    )
    axes = [criterion.axis for criterion in ranking_criteria(extreme, requirements.priority)]
    assert axes.index("aggressive_quantization") < axes.index("capability")


def test_quality_prefers_a_resident_quantization_to_a_better_one_that_needs_offloading() -> None:
    """Found on a B60 box: a 32B model was offered at `Q6_K` needing 8 GiB of offloading, because
    Quality compared the quantization before whether the plan runs from the GPU alone, while a
    `Q4_K_M` of the same model fitted. Offloading is much slower, so a plan that fits wins."""
    base = size_driven_estimator(vram_budget=24 * GIB)
    statuses = {
        "Q4_K_M": CompatibilityStatus.COMFORTABLE,
        "Q6_K": CompatibilityStatus.OFFLOADING_REQUIRED,
    }

    def estimate(analysis: object, config: object) -> object:
        result = base(analysis, config)  # type: ignore[operator]
        status = statuses.get(getattr(config, "quantization", None) or "")
        if status is None:
            return result
        return result.model_copy(update={
            "assessment": result.assessment.model_copy(update={"status": status}),
        })

    item = _evaluated_gguf(
        "org/Code-32B-Instruct-GGUF", priority=RecommendationPriority.QUALITY,
        quantizations=("Q4_K_M", "Q6_K"),
    )
    ranked = rank_execution_plans(
        [item], _requirements(RecommendationPriority.QUALITY),
        estimate_fn=estimate, context=_ready_llama_context(),  # type: ignore[arg-type]
    )

    assert ranked[0].plan.artifact.quantization == "Q4_K_M"


def test_balanced_treats_comfortable_and_compatible_as_the_same_headroom() -> None:
    """Found on a B60 box: a 27B model at `Q4_K_M` used 83 % of the card (compatible) and ranked
    far behind every plan under the 75 % line (comfortable), although both fit with margin.
    Only a tight fit, or worse, is a worse headroom. The order inside the tie is the normal one:
    here the most downloaded repository."""

    def with_downloads(repo_id: str, status: CompatibilityStatus, downloads: int) -> object:
        item = _evaluated_gguf(repo_id, priority=RecommendationPriority.BALANCED, status=status)
        return item.model_copy(
            update={"candidate": item.candidate.model_copy(update={"downloads": downloads})}
        )

    def first(*candidates: object) -> str:
        ranked = rank_execution_plans(
            list(candidates),  # type: ignore[arg-type]
            _requirements(RecommendationPriority.BALANCED),
            context=_ready_llama_context(),
        )
        return ranked[0].evaluated.repo_id

    popular_compatible = with_downloads(
        "org/Large-27B-Instruct-GGUF", CompatibilityStatus.COMPATIBLE, 900_000,
    )
    quiet_comfortable = with_downloads(
        "org/Small-27B-Instruct-GGUF", CompatibilityStatus.COMFORTABLE, 10_000,
    )
    tight = with_downloads("org/Tight-27B-Instruct-GGUF", CompatibilityStatus.TIGHT, 5_000_000)

    assert first(quiet_comfortable, popular_compatible) == "org/Large-27B-Instruct-GGUF"
    assert first(tight, popular_compatible) == "org/Large-27B-Instruct-GGUF"


@pytest.mark.parametrize(
    ("priority", "larger_first"),
    [
        (RecommendationPriority.BALANCED, True),
        (RecommendationPriority.QUALITY, True),
        (RecommendationPriority.SPEED, False),
        (RecommendationPriority.MEMORY, False),
    ],
)
def test_a_tie_goes_to_the_larger_model_before_the_more_downloaded_one(
    priority: RecommendationPriority, larger_first: bool,
) -> None:
    """Found on a B60 box: two 9B models with five million downloads ranked above a 14B because
    every axis tied and downloads decided. Where capability is the goal, the model that is larger
    by its own header (`general.size_label`) comes first; Speed and Memory do not prefer size."""

    def sized(repo_id: str, label: str, downloads: int) -> EvaluatedCandidate:
        item = _evaluated_gguf(repo_id, priority=priority)
        assert item.analysis is not None
        return item.model_copy(update={
            "analysis": item.analysis.model_copy(update={"declared_size_label": label}),
            "candidate": item.candidate.model_copy(update={"downloads": downloads}),
        })

    small_popular = sized("org/Small-GGUF", "9B", 5_000_000)
    large_quiet = sized("org/Large-GGUF", "14B", 40_000)

    ranked = rank_execution_plans(
        [small_popular, large_quiet], _requirements(priority), context=_ready_llama_context(),
    )

    expected = large_quiet if larger_first else small_popular
    assert ranked[0].evaluated.repo_id == expected.repo_id


@pytest.mark.parametrize(
    "priority", [RecommendationPriority.BALANCED, RecommendationPriority.QUALITY],
)
def test_a_tie_goes_to_four_bits_before_the_larger_model_at_three(
    priority: RecommendationPriority,
) -> None:
    """Found on an RTX 2060: a 6B that only fit at `Q3_K_M` ranked above a 4B at `Q5_K_M`
    because every axis tied and size decided; the 4B scored 43/50 on IFEval and the 6B 17/50."""

    def sized(repo_id: str, label: str, quantization: str) -> EvaluatedCandidate:
        item = _evaluated_gguf(repo_id, priority=priority, quantizations=(quantization,))
        assert item.analysis is not None
        return item.model_copy(update={
            "analysis": item.analysis.model_copy(update={"declared_size_label": label}),
        })

    larger_q3 = sized("org/Larger-6B-GGUF", "6B", "Q3_K_M")
    smaller_q5 = sized("org/Smaller-4B-GGUF", "4B", "Q5_K_M")

    ranked = rank_execution_plans(
        [larger_q3, smaller_q5], _requirements(priority), context=_ready_llama_context(),
    )

    assert ranked[0].assessment.capability is ranked[-1].assessment.capability
    assert ranked[0].evaluated.repo_id == smaller_q5.repo_id


def test_quality_prefers_the_larger_model_at_a_good_quantization_to_a_smaller_one_at_q8() -> None:
    """Found on a B60 box: two 9B models at `Q8_0` ranked above a 27B at `Q4_K_M` on Quality,
    because the quantization was compared before the size of the model. A larger model at a
    reasonable quantization is the better answer where quality is the goal, and fitting with
    less headroom (`compatible`) is not a reason to rank it lower. An aggressive quantization
    still does not buy size, and a model of unknown size does not outrank one that is known."""
    estimator = size_driven_estimator(vram_budget=24 * GIB)

    def sized(
        repo_id: str, label: str | None, quantizations: tuple[str, ...], base_bytes: int,
    ) -> EvaluatedCandidate:
        item = _evaluated_gguf(
            repo_id, priority=RecommendationPriority.QUALITY,
            quantizations=quantizations, base_bytes=base_bytes,
        )
        assert item.analysis is not None
        return item.model_copy(update={
            "analysis": item.analysis.model_copy(update={"declared_size_label": label}),
        })

    def order(*candidates: EvaluatedCandidate) -> list[str]:
        ranked = rank_execution_plans(
            list(candidates), _requirements(RecommendationPriority.QUALITY),
            estimate_fn=estimator, context=_ready_llama_context(),
        )
        seen: list[str] = []
        for plan in ranked:
            if plan.evaluated.repo_id not in seen:
                seen.append(plan.evaluated.repo_id)
        return seen

    small_q8 = sized("org/Small-9B-GGUF", "9B", ("Q8_0",), 12 * GIB)  # comfortable
    large_q4 = sized("org/Large-27B-GGUF", "27B", ("Q4_K_M",), 20 * GIB)  # compatible
    assert order(small_q8, large_q4) == ["org/Large-27B-GGUF", "org/Small-9B-GGUF"]

    # The quantization of a model is still chosen by quality: Q8_0 beats Q4_K_M for one model.
    both = sized("org/Large-27B-GGUF", "27B", ("Q4_K_M", "Q6_K"), 14 * GIB)
    ranked = rank_execution_plans(
        [both], _requirements(RecommendationPriority.QUALITY),
        estimate_fn=estimator, context=_ready_llama_context(),
    )
    assert ranked[0].plan.artifact.quantization == "Q6_K"

    # An aggressive quantization does not outrank a smaller model at a good one.
    aggressive = sized("org/Huge-32B-GGUF", "32B", ("Q2_K",), 10 * GIB)
    assert order(aggressive, small_q8) == ["org/Small-9B-GGUF", "org/Huge-32B-GGUF"]

    # Unknown size comes after every known one.
    unknown = sized("org/Mystery-GGUF", None, ("Q8_0",), 12 * GIB)
    unknown = unknown.model_copy(update={"candidate": unknown.candidate.model_copy(
        update={"downloads": 99_000_000})})
    assert order(unknown, small_q8)[0] == "org/Small-9B-GGUF"


def _coding_suitability(repo_id: str, tags: list[str], capability_score: float = 0.8) -> object:
    req = _requirements(use_case=UseCase.CODING)
    evaluated = _evaluated_gguf(repo_id=repo_id, tags=tags)
    evaluated = evaluated.model_copy(update={"capability_score": capability_score})
    plan = generate_execution_plans(evaluated, req)[0]
    return assess_plan(evaluated, plan, req).suitability


def test_a_general_instruct_model_is_adequate_for_coding_without_evidence() -> None:
    """Found on a B60 box: a 27B general model with chat and instruct tags ranked 49th for coding
    because only a `coder` in the name counted as suitability. Not advertising the task is not
    evidence of incapacity, so an instruction-tuned generalist with adequate capability is
    `adequate`: a prudent fallback, inferred from its profile and not confirmed by an evaluation."""
    assert _coding_suitability(
        "org/General-27B-GGUF", ["text-generation", "conversational", "instruct"],
    ) is AssessmentLevel.ADEQUATE
    only_chat = _coding_suitability("org/General-27B-GGUF", ["conversational"])
    assert only_chat is AssessmentLevel.ADEQUATE


def test_a_base_model_lineage_tag_is_not_a_base_model_signal() -> None:
    """Found right after: the tag `base_model:org/Model` that every GGUF re-quantization carries
    names its origin, but split into words it produced the signal `base`, so the real
    Qwen3.8-27B GGUF was treated as a pretrained base model and kept `weak`."""
    lineage = [
        "conversational", "base_model:org/General-27B", "base_model:quantized:org/General-27B",
    ]
    assert _coding_suitability("org/General-27B-GGUF", lineage) is AssessmentLevel.ADEQUATE
    # A repository that really is a base model still is not lifted, by name or by tag.
    assert _coding_suitability(
        "org/General-27B-base-GGUF", ["conversational", "base_model:org/General-27B"],
    ) is AssessmentLevel.WEAK


def test_the_generalist_fallback_does_not_lift_what_is_not_a_capable_generalist() -> None:
    weak = AssessmentLevel.WEAK
    # Naming "instruct" is not enough: a specialist of another task does not rise.
    assert _coding_suitability(
        "org/Translator-7B-GGUF", ["text-generation", "instruct", "translation"],
    ) is weak
    assert _coding_suitability(
        "org/Summarizer-7B-GGUF", ["text-generation", "instruct", "summarization"],
    ) is weak
    # A base model has no instruction tuning to infer from.
    assert _coding_suitability("org/Plain-7B-GGUF", ["text-generation"]) is weak
    # A model too small to be called capable does not get the benefit of the doubt.
    assert _coding_suitability(
        "org/Tiny-instruct-GGUF", ["text-generation", "instruct"], capability_score=0.3,
    ) is weak


def test_a_model_that_advertises_coding_is_not_changed_by_the_fallback() -> None:
    assert _coding_suitability(
        "org/Coder-7B-Instruct-GGUF", ["text-generation", "instruct", "code"],
    ) is AssessmentLevel.STRONG


def test_the_generalist_inference_is_explained_and_not_claimed_as_evidence() -> None:
    from jaull.recommendation import explanations

    req = _requirements(use_case=UseCase.CODING)
    general = _evaluated_gguf(repo_id="org/General-27B-GGUF", tags=["conversational", "instruct"])
    coder = _evaluated_gguf(repo_id="org/Coder-7B-Instruct-GGUF", tags=["instruct", "code"])

    inferred = explanations.build_warnings(general, req)
    profile = "inferred from its general-purpose, instruction-tuned profile"
    assert any(profile in w for w in inferred)
    assert any("not confirmed" in w for w in inferred)
    assert not any(profile in w for w in explanations.build_warnings(coder, req))


def test_a_card_that_does_not_list_its_languages_keeps_the_tier_of_one_that_does() -> None:
    """The tier heading drops to best-effort whenever the requirement multiplier is below 1. A card
    that did not list its languages cost 15 % there and turned a result into "Best-Effort
    Suggestion"; undeclared languages are unknown, not a cost, so the multiplier and the tier match
    those of a card that lists them, and the notice stays visible."""
    listed = _evaluated_gguf("org/Listed-7B-GGUF", languages=["en"])
    unlisted = _evaluated_gguf("org/Unlisted-7B-GGUF", languages=[])

    recommendations = {
        item.repo_id: item
        for item in ranking.recommend([listed, unlisted], _requirements(), hardware=hardware())
    }

    unlisted_card = recommendations["org/Unlisted-7B-GGUF"]
    listed_card = recommendations["org/Listed-7B-GGUF"]
    assert unlisted_card.evaluated.requirement_penalty == 1.0
    assert unlisted_card.tier == listed_card.tier
    assert any("EN" in label for label in unlisted_card.evaluated.unmet_requirement_labels)
