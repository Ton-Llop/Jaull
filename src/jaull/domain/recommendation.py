"""Evidence-based recommendation domain models."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SerializeAsAny

from jaull.domain.estimation import EstimationConfidence
from jaull.domain.execution_plans import ExecutionPlan
from jaull.domain.requirements import UseCase


class RecommendationEvidenceCategory(StrEnum):
    IDENTITY = "identity"
    METADATA = "metadata"
    HARDWARE = "hardware"
    EXECUTION = "execution"
    LOCAL = "local"
    EXTERNAL = "external"
    INFERENCE = "inference"


class RecommendationEvidenceSource(StrEnum):
    SEARCH_METADATA = "search_metadata"
    MODEL_CARD_METADATA = "model_card_metadata"
    MODEL_ANALYSIS = "model_analysis"
    MEMORY_ESTIMATOR = "memory_estimator"
    RUNTIME_CAPABILITY = "runtime_capability"
    EXECUTION_READINESS = "execution_readiness"
    LOCAL_EXPERIMENT = "local_experiment"
    LOCAL_BENCHMARK = "local_benchmark"
    EXTERNAL_EVALUATION = "external_evaluation"
    HEURISTIC = "heuristic"
    POLICY = "policy"


class RecommendationEvidence(BaseModel):
    model_config = ConfigDict(frozen=True)

    category: RecommendationEvidenceCategory
    key: str
    value: str
    source: RecommendationEvidenceSource
    confidence: EstimationConfidence = EstimationConfidence.UNKNOWN
    observed: bool = False
    provenance: dict[str, str | int | float | bool | None] = Field(default_factory=dict)


class ExternalEvaluationEvidence(BaseModel):
    model_config = ConfigDict(frozen=True)

    benchmark: str
    task: str
    value: float | str
    metric: str
    source: str
    confidence: EstimationConfidence = EstimationConfidence.UNKNOWN
    verified: bool | None = None
    revision: str | None = None
    date: str | None = None
    notes: list[str] = Field(default_factory=list)


class AssessmentLevel(StrEnum):
    STRONG = "strong"
    ADEQUATE = "adequate"
    WEAK = "weak"
    BLOCKED = "blocked"
    UNKNOWN = "unknown"


class RecommendationPosition(StrEnum):
    BEST_OVERALL = "best_overall"
    HIGHER_QUALITY = "higher_quality"
    FASTER = "faster"
    LIGHTER = "lighter"
    ALTERNATIVE = "alternative"


class HardConstraintCode(StrEnum):
    MEMORY_INSUFFICIENT = "memory_insufficient"
    LICENSE_INCOMPATIBLE = "license_incompatible"
    LANGUAGE_INCOMPATIBLE = "language_incompatible"
    RUNTIME_NOT_READY = "runtime_not_ready"
    ARTIFACT_RUNTIME_INCOMPATIBLE = "artifact_runtime_incompatible"
    # No runtime was planned at all, e.g. the memory estimate is incomplete.
    RUNTIME_UNDETERMINED = "runtime_undetermined"
    UNSUPPORTED_TASK = "unsupported_task"


class HardConstraint(BaseModel):
    model_config = ConfigDict(frozen=True)

    code: HardConstraintCode
    message: str
    evidence_key: str | None = None


class LocalQualityReference(BaseModel):
    """Diagnostic pointer to an immutable run, not a current-plan quality verdict."""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    identity_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    record_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    artifact_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    suite: str
    classification: str = Field(pattern=r"^(plumbing|limited|full)$")
    samples_used: int = Field(gt=0)
    samples_available: int = Field(gt=0)
    metrics: dict[str, float] = Field(default_factory=dict)
    blockers: tuple[str, ...] = ()


QualityTargetProfile = Literal["ifeval-instructions-en-v1", "humaneval-python-en-v1"]


class ApplicableQuality(BaseModel):
    """One measured figure that may order this exact artifact against its cohort.

    Scope is ``controlled_artifact``: the bytes under the evaluation's own fixed
    protocol, not the configuration proposed to the user. Equal ``cohort`` means
    the comparator would accept the two records as comparable.
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    suite: str
    metric: str
    value: float = Field(ge=0.0, le=1.0)
    correct: int = Field(ge=0)
    samples: int = Field(gt=0)
    cohort: str = Field(pattern=r"^[0-9a-f]{64}$")
    record_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    scope: str = (
        "This exact artifact under the fixed evaluation protocol, not the proposed "
        "context, placement or runtime configuration."
    )


class QualityAssessment(BaseModel):
    """Separate metadata prior from historical evidence; never an aggregate score.

    Published provenance remains in PlanAssessment.external_evaluations. Local
    references resolve to full immutable records, including protocol and hardware.
    Neither source is automatically applicable to the requested task/plan.
    """

    model_config = ConfigDict(frozen=True)

    use_case: UseCase | None = None
    languages: tuple[str, ...] = ()
    requested_profile: QualityTargetProfile | None = None
    # `controlled_artifact` only for a complete audited run of the requested
    # profile's suite on these exact bytes; see `applicable`.
    applicability: Literal["absent", "reference_only", "controlled_artifact"] = "absent"
    applicable: ApplicableQuality | None = None
    metadata_prior: AssessmentLevel = AssessmentLevel.UNKNOWN
    confidence: EstimationConfidence = EstimationConfidence.LOW
    local_references: tuple[LocalQualityReference, ...] = ()
    limitations: tuple[str, ...] = (
        "Parameter count is a scale prior, not measured quality.",
        "No audited comparable quality protocol is enabled for this assessment.",
    )


class LocalSpeedReference(BaseModel):
    """Diagnostic pointer to a stored benchmark of this exact artifact, not a speed verdict.

    tg128 and pp512 stay separate: a maximum across lengths would let a prefill
    figure stand in for generation speed. Either is absent when the record does
    not carry exactly one such measurement.
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    benchmark_id: str
    created_at: datetime
    artifact_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    tg128_tokens_per_second: float | None = Field(default=None, ge=0.0)
    tg128_stddev_tokens_per_second: float | None = Field(default=None, ge=0.0)
    pp512_tokens_per_second: float | None = Field(default=None, ge=0.0)
    pp512_stddev_tokens_per_second: float | None = Field(default=None, ge=0.0)
    repetitions: int | None = Field(default=None, ge=1)
    blockers: tuple[str, ...] = ()


class ApplicableSpeed(BaseModel):
    """Median run-level tg128 of this exact plan under llama_bench_v2.

    Equal ``cohort`` means same machine, build, protocol, backend, device and
    workload, so two plans' figures may order them. The artifact and offload are
    left out on purpose: they are what Fastest compares.
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    metric: Literal["tg128"] = "tg128"
    tokens_per_second: float = Field(gt=0.0)
    stddev_tokens_per_second: float | None = Field(default=None, ge=0.0)
    # Secondary, never a substitute for generation speed.
    pp512_tokens_per_second: float | None = Field(default=None, ge=0.0)
    repetitions: int = Field(ge=1)
    cohort: str = Field(pattern=r"^[0-9a-f]{64}$")
    # Retained for old assessments: the newest contributing run, not the aggregate's identity.
    benchmark_id: str
    benchmark_ids: tuple[str, ...] = ()
    run_count: int = Field(default=1, ge=1)
    observed_min: float | None = Field(default=None, gt=0.0)
    observed_max: float | None = Field(default=None, gt=0.0)
    scope: str = (
        "This plan's exact artifact and offload under the controlled llama_bench_v2 "
        "protocol on the recording machine, not tuned production throughput. All valid "
        "runs of the newest applicable cohort contribute. The observed range is not a "
        "confidence interval; at least three distinct calls are required to order plans."
    )

    @property
    def ranking_ready(self) -> bool:
        return (
            self.run_count >= 3
            and len(set(self.benchmark_ids)) == self.run_count
            and self.observed_min is not None and self.observed_max is not None
            and self.observed_min <= self.tokens_per_second <= self.observed_max
        )


class PredictedSpeed(BaseModel):
    """tg128 derived from the file size and this machine's calibrated bandwidth, not measured.

    Only made for a dense GGUF of 1 GB or more, Q4_K to Q8_0, on the CPU alone: the scope
    in which the predictor was validated on three machines (within ±15 %, slightly low).
    """

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)

    metric: Literal["tg128"] = "tg128"
    tokens_per_second: float = Field(gt=0.0)
    bandwidth_bytes_per_second: float = Field(gt=0.0)
    calibration_benchmark_id: str
    provenance: Literal["derived"] = "derived"
    scope: str = (
        "Estimated from this file's size and a llama-bench run of the calibration model on "
        "this machine. Validated within ±15 % for dense GGUF models of 1 GB or more, Q4_K "
        "to Q8_0, on the CPU; not a measurement of this plan."
    )


class SpeedAssessment(BaseModel):
    """Stored measurements of this plan's artifact, kept apart from the ranking.

    The counterpart of ``QualityAssessment`` for Fastest. ``performance_evidence``
    says how well a plan is backed; this says what was measured and whether it may
    be compared. Only a llama_bench_v2 run whose reported settings match the
    protocol, on this plan's artifact, offload, machine and device, is applicable.
    """

    model_config = ConfigDict(frozen=True)

    # `measured_plan` describes applicability, not sufficient repeats to order plans.
    applicability: Literal["absent", "reference_only", "measured_plan"] = "absent"
    applicable: ApplicableSpeed | None = None
    # Newest first, benchmark ID breaking ties: the order Fastest v1 would read.
    references: tuple[LocalSpeedReference, ...] = ()
    # A CPU plan's estimate when it has no measurement; it never stands in for one.
    predicted: PredictedSpeed | None = None
    limitations: tuple[str, ...] = (
        "Only a llama_bench_v2 run that proves its settings on this exact plan applies.",
    )


class PlanAssessment(BaseModel):
    """Multidimensional assessment of one concrete execution plan.

    Deliberately no global numeric score: ranking policy consumes the dimensions,
    but explanations keep the axes visible.
    """

    model_config = ConfigDict(frozen=True)

    plan_id: str
    hard_constraints: list[HardConstraint] = Field(default_factory=list)
    capability: AssessmentLevel = AssessmentLevel.UNKNOWN
    quality: QualityAssessment = Field(default_factory=QualityAssessment)
    speed: SpeedAssessment = Field(default_factory=SpeedAssessment)
    suitability: AssessmentLevel = AssessmentLevel.UNKNOWN
    execution_fitness: AssessmentLevel = AssessmentLevel.UNKNOWN
    feasibility: AssessmentLevel = AssessmentLevel.UNKNOWN
    executability: AssessmentLevel = AssessmentLevel.UNKNOWN
    # Operational, not a ranking axis: whether this installation could launch the
    # plan right now. A plan whose runtime is not installed is still a good plan
    # for this hardware, so ranking policy must never read this field.
    runtime_readiness: AssessmentLevel = AssessmentLevel.UNKNOWN
    performance_evidence: AssessmentLevel = AssessmentLevel.UNKNOWN
    resource_evidence: AssessmentLevel = AssessmentLevel.UNKNOWN
    license_fit: AssessmentLevel = AssessmentLevel.UNKNOWN
    language_fit: AssessmentLevel = AssessmentLevel.UNKNOWN
    confidence: EstimationConfidence = EstimationConfidence.UNKNOWN
    evidence: list[RecommendationEvidence] = Field(default_factory=list)
    # Serialized as the concrete type it holds, not as the declared base: a
    # catalogue entry carries the repository, the variant, who reported it and
    # under what protocol, and pydantic would drop all of that on export. A
    # published score with its attribution removed is worse than no score.
    external_evaluations: list[SerializeAsAny[ExternalEvaluationEvidence]] = Field(
        default_factory=list
    )
    reasons: list[str] = Field(default_factory=list)
    trade_offs: list[str] = Field(default_factory=list)
    rejection_reasons: list[str] = Field(default_factory=list)
    measured_memory_bytes: int | None = Field(default=None, ge=0)
    estimated_memory_bytes: int | None = Field(default=None, ge=0)
    measured_generation_tokens_per_second: float | None = Field(default=None, ge=0.0)
    local_experiment_id: str | None = None
    local_benchmark_id: str | None = None

    @property
    def rejected(self) -> bool:
        return bool(self.hard_constraints)


class ExecutionPlanRecommendation(BaseModel):
    model_config = ConfigDict(frozen=True)

    rank: int
    plan: ExecutionPlan
    assessment: PlanAssessment
    reasons: list[str] = Field(default_factory=list)
    trade_offs: list[str] = Field(default_factory=list)
    confidence: EstimationConfidence = EstimationConfidence.UNKNOWN


__all__ = [
    "ApplicableQuality",
    "ApplicableSpeed",
    "AssessmentLevel",
    "ExecutionPlanRecommendation",
    "ExternalEvaluationEvidence",
    "HardConstraint",
    "HardConstraintCode",
    "LocalQualityReference",
    "LocalSpeedReference",
    "PlanAssessment",
    "PredictedSpeed",
    "QualityAssessment",
    "QualityTargetProfile",
    "RecommendationEvidence",
    "RecommendationEvidenceCategory",
    "RecommendationEvidenceSource",
    "RecommendationPosition",
    "SpeedAssessment",
]
