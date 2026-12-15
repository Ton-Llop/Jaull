from __future__ import annotations

import pytest

from jaull.application.recommendation import policies as workflow_policies
from jaull.application.recommendation.service import recommend
from jaull.application.requirements import build_requirements
from jaull.domain.candidates import EvaluatedCandidate
from jaull.domain.estimation import (
    CompatibilityStatus,
    EstimationConfidence,
)
from jaull.domain.inference import InferenceConfiguration, WeightPrecision
from jaull.domain.licenses import LicenseCategory
from jaull.domain.requirements import RecommendationPriority, UseCase
from jaull.recommendation import explanations, policies, ranker, scoring
from jaull.recommendation.capability import CapabilitySignal
from jaull.recommendation.models import ScoreBreakdown
from tests._workflow_fixtures import (
    GIB,
    answers,
    candidate,
    hardware,
    memory_estimate,
    transformers_analysis,
)


def _req(
    priority: RecommendationPriority = RecommendationPriority.BALANCED,
    use_case: UseCase = UseCase.CODING,
    languages: list[str] | None = None,
    **kwargs: object,
) -> object:
    return build_requirements(
        answers(priority=priority, use_case=use_case, languages=languages, **kwargs),  # type: ignore[arg-type]
        hardware(),
    )


def _evaluated(
    repo_id: str = "org/Model-7B-Coder-Instruct",
    status: CompatibilityStatus = CompatibilityStatus.COMPATIBLE,
    total_gib: int = 8,
    downloads: int = 10_000,
    license_value: str | None = "apache-2.0",
    languages: list[str] | None = None,
    tags: list[str] | None = None,
    confidence: EstimationConfidence = EstimationConfidence.HIGH,
    base_model: str | None = None,
) -> EvaluatedCandidate:
    analysis = transformers_analysis(repo_id=repo_id, license_value=license_value)
    config = InferenceConfiguration(context_length=4096)
    estimate = memory_estimate(
        analysis,
        config,
        total_bytes=total_gib * GIB,
        status=status,
        confidence=confidence,
    )
    return EvaluatedCandidate(
        candidate=candidate(
            repo_id=repo_id,
            license_value=license_value,
            languages=languages if languages is not None else ["es", "en"],
            tags=tags if tags is not None else ["text-generation", "code"],
            downloads=downloads,
            base_model=base_model,
        ),
        analysis=analysis,
        selected_configuration=config,
        memory_estimate=estimate,
        compatibility=estimate.assessment,
    )


# ---------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("priority", list(RecommendationPriority))
def test_weights_always_sum_to_one(priority: RecommendationPriority) -> None:
    weights = ranker.weights_for(priority)
    assert sum(weights.values()) == pytest.approx(1.0)


def test_priority_changes_the_weights() -> None:
    balanced = ranker.weights_for(RecommendationPriority.BALANCED)
    memory = ranker.weights_for(RecommendationPriority.MEMORY)
    quality = ranker.weights_for(RecommendationPriority.QUALITY)
    # Memory priority pushes both memory-fit and concurrency-fit above balanced.
    assert memory["memory_fit"] > balanced["memory_fit"]
    assert memory["concurrency_fit"] > balanced["concurrency_fit"]
    assert quality["task_match"] > balanced["task_match"]
    assert quality["capability"] > balanced["capability"]


def test_recommend_uses_injected_capability_analyzer() -> None:
    class FixedAnalyzer:
        def analyze(self, candidate: object, analysis: object) -> CapabilitySignal:
            return CapabilitySignal(score=0.91, parameter_count=7_000_000_000)

    results = recommend(
        [_evaluated()],
        _req(),  # type: ignore[arg-type]
        capability_analyzer=FixedAnalyzer(),
    )

    assert results[0].evaluated.capability_score == 0.91
    assert results[0].score.capability == 0.91


# ---------------------------------------------------------------------------
# Sub-scores
# ---------------------------------------------------------------------------
def test_task_match_rewards_matching_keywords() -> None:
    req = _req(use_case=UseCase.CODING)
    coder = candidate(repo_id="org/Qwen-Coder-7B", tags=["text-generation", "code"])
    generic = candidate(repo_id="org/Plain-7B", tags=["text-generation"])
    assert scoring.task_match(coder, req) > scoring.task_match(generic, req)  # type: ignore[arg-type]


def test_task_match_penalises_a_clearly_different_target() -> None:
    req = _req(use_case=UseCase.GENERAL_CHAT)
    coder = candidate(repo_id="org/StarCoder-7B", tags=["text-generation", "coder"])
    chat = candidate(repo_id="org/Chat-7B-Instruct", tags=["text-generation", "chat"])
    assert scoring.task_match(chat, req) > scoring.task_match(coder, req)  # type: ignore[arg-type]


def test_task_match_uses_tokenized_signals_not_substrings() -> None:
    req = _req(use_case=UseCase.GENERAL_CHAT)
    accidental = candidate(
        repo_id="org/Litigator-7B",
        tags=["text-generation", "utility"],
    )
    explicit = candidate(
        repo_id="org/Chat-7B",
        tags=["text-generation", "chat"],
    )

    assert scoring.task_match(explicit, req) > scoring.task_match(accidental, req)  # type: ignore[arg-type]


def test_language_match_rewards_declared_languages() -> None:
    req = _req(languages=["Spanish", "English"])
    both = candidate(languages=["es", "en"])
    neither = candidate(languages=["zh"])
    assert scoring.language_match(both, req) == 1.0  # type: ignore[arg-type]
    assert scoring.language_match(neither, req) == 0.0  # type: ignore[arg-type]


def test_undeclared_languages_score_between_match_and_mismatch() -> None:
    """Missing metadata must not be punished harder than a real mismatch."""
    req = _req(languages=["Spanish"])
    silent = candidate(languages=[])
    wrong = candidate(languages=["zh"])
    assert scoring.language_match(wrong, req) < scoring.language_match(silent, req)  # type: ignore[arg-type]
    assert scoring.language_match(silent, req) < 1.0  # type: ignore[arg-type]


def test_commercial_license_scores_above_unknown_and_restricted() -> None:
    req = _req()
    permissive = scoring.license_score(candidate(license_value="apache-2.0"), req)  # type: ignore[arg-type]
    unknown = scoring.license_score(candidate(license_value=None), req)  # type: ignore[arg-type]
    restricted = scoring.license_score(candidate(license_value="cc-by-nc-4.0"), req)  # type: ignore[arg-type]
    assert permissive > unknown > restricted


def test_popularity_is_log_compressed() -> None:
    small = candidate(downloads=100, likes=1)
    huge = candidate(downloads=100_000_000, likes=1)
    base = scoring.max_log_downloads([small, huge])
    # Six orders of magnitude must not become a six-orders-of-magnitude score gap.
    assert scoring.popularity(huge, base) < scoring.popularity(small, base) * 4


# ---------------------------------------------------------------------------
# Composite ranking
# ---------------------------------------------------------------------------
def test_hardware_fit_dominates_popularity() -> None:
    """A wildly popular model that barely fits must lose to a comfortable one."""
    popular_tight = _evaluated(
        repo_id="org/Popular-Coder", status=CompatibilityStatus.TIGHT,
        downloads=50_000_000,
    )
    quiet_comfortable = _evaluated(
        repo_id="org/Quiet-Coder", status=CompatibilityStatus.COMFORTABLE,
        downloads=1_000,
    )
    results = recommend([popular_tight, quiet_comfortable], _req())  # type: ignore[arg-type]
    assert results[0].repo_id == "org/Quiet-Coder"


def test_insufficient_model_is_never_the_primary_recommendation() -> None:
    insufficient = _evaluated(
        repo_id="org/Huge", status=CompatibilityStatus.INSUFFICIENT
    )
    fine = _evaluated(repo_id="org/Fits", status=CompatibilityStatus.COMPATIBLE)
    results = recommend([insufficient, fine], _req())  # type: ignore[arg-type]
    assert results[0].repo_id == "org/Fits"
    assert all(r.status is not CompatibilityStatus.INSUFFICIENT for r in results)


def test_insufficient_only_yields_no_recommendations() -> None:
    only_bad = _evaluated(repo_id="org/Huge", status=CompatibilityStatus.INSUFFICIENT)
    assert recommend([only_bad], _req()) == []  # type: ignore[arg-type]


def test_unknown_compatibility_cannot_lead() -> None:
    unknown = _evaluated(
        repo_id="org/Mystery",
        status=CompatibilityStatus.UNKNOWN,
        confidence=EstimationConfidence.UNKNOWN,
    )
    known = _evaluated(repo_id="org/Known", status=CompatibilityStatus.TIGHT)
    results = recommend([unknown, known], _req())  # type: ignore[arg-type]
    assert results[0].repo_id == "org/Known"
    assert not ranker.can_be_primary(unknown)


def test_known_memory_fit_precedes_higher_scoring_unknown_in_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fallback results preserve score values while presenting known fits first."""
    unknown = _evaluated(
        repo_id="org/Unknown-High-Score",
        status=CompatibilityStatus.UNKNOWN,
        confidence=EstimationConfidence.UNKNOWN,
    )
    compatible = _evaluated(
        repo_id="org/Compatible-Lower-Score",
        status=CompatibilityStatus.COMPATIBLE,
    )
    unknown_score = ScoreBreakdown(total=0.99)
    compatible_score = ScoreBreakdown(total=0.20)
    monkeypatch.setattr(
        ranker,
        "sort_candidates",
        lambda *args, **kwargs: [
            (unknown, unknown_score),
            (compatible, compatible_score),
        ],
    )

    ranked = ranker.select_ranked(
        [unknown, compatible],
        RecommendationPriority.BALANCED,
        limit=5,
    )

    assert [item.candidate.repo_id for item, _ in ranked] == [
        "org/Compatible-Lower-Score",
        "org/Unknown-High-Score",
    ]
    assert [score.total for _, score in ranked] == [0.20, 0.99]


def test_unknown_compatibility_lowers_the_reported_confidence() -> None:
    unknown = _evaluated(
        repo_id="org/Mystery",
        status=CompatibilityStatus.UNKNOWN,
        confidence=EstimationConfidence.UNKNOWN,
    )
    results = recommend([unknown], _req())  # type: ignore[arg-type]
    assert results == [] or results[0].confidence is EstimationConfidence.UNKNOWN


def test_low_confidence_cannot_outrank_a_well_measured_model() -> None:
    """A model we barely measured must not win on the strength of not knowing.

    A tiny repository with no license and half a config scores well on hardware
    fit precisely because so little about it is known; the confidence multiplier
    is what stops that from becoming a recommendation.
    """
    measured = _evaluated(
        repo_id="org/Known-Coder",
        status=CompatibilityStatus.COMPATIBLE,
        confidence=EstimationConfidence.HIGH,
    )
    guessed = _evaluated(
        repo_id="org/Mystery-Coder",
        status=CompatibilityStatus.COMFORTABLE,
        confidence=EstimationConfidence.UNKNOWN,
        license_value=None,
        languages=[],
    )
    results = recommend([guessed, measured], _req())  # type: ignore[arg-type]
    assert results[0].repo_id == "org/Known-Coder"


def test_confidence_multiplier_is_monotonic() -> None:
    order = [
        EstimationConfidence.HIGH,
        EstimationConfidence.MEDIUM,
        EstimationConfidence.LOW,
        EstimationConfidence.UNKNOWN,
    ]
    values = [policies.CONFIDENCE_MULTIPLIER[c] for c in order]
    assert values == sorted(values, reverse=True)
    assert values[0] == 1.0


def test_ties_break_deterministically() -> None:
    a = _evaluated(repo_id="org/aaa")
    b = _evaluated(repo_id="org/bbb")
    first = [r.repo_id for r in recommend([a, b], _req())]  # type: ignore[arg-type]
    second = [r.repo_id for r in recommend([b, a], _req())]  # type: ignore[arg-type]
    assert first == second


def test_at_most_configured_recommendations_are_returned() -> None:
    many = [
        _evaluated(repo_id=f"org/model-{index}", downloads=index * 1000)
        for index in range(10)
    ]
    results = recommend(many, _req())  # type: ignore[arg-type]
    assert len(results) <= workflow_policies.MAX_RECOMMENDATIONS
    assert len(results) == workflow_policies.MAX_RECOMMENDATIONS


def test_ranks_are_sequential_and_primary_is_first() -> None:
    results = recommend(
        [_evaluated(repo_id=f"org/m{i}") for i in range(3)], _req()  # type: ignore[arg-type]
    )
    assert [r.rank for r in results] == [1, 2, 3]
    assert results[0].is_primary


def test_families_are_collapsed_into_one_recommendation() -> None:
    """The original repo and its GGUF conversion are the same model."""
    original = _evaluated(repo_id="org/Model-7B")
    conversion = _evaluated(repo_id="other/Model-7B-GGUF", base_model="org/Model-7B")
    results = recommend([original, conversion], _req())  # type: ignore[arg-type]
    assert len(results) == 1
    assert results[0].related_repositories


def test_similar_names_alone_do_not_merge_models() -> None:
    a = _evaluated(repo_id="org/Qwen2.5-7B")
    b = _evaluated(repo_id="org/Qwen2.5-7B-Coder")
    results = recommend([a, b], _req())  # type: ignore[arg-type]
    assert len(results) == 2


def test_alternative_label_only_set_when_the_difference_is_real() -> None:
    primary = _evaluated(repo_id="org/A", total_gib=8)
    smaller = _evaluated(repo_id="org/B", total_gib=3)
    identical = _evaluated(repo_id="org/C", total_gib=8)
    assert (
        ranker.alternative_label(primary, smaller) == "Smaller and faster option"
    )
    # Same capability, same memory, same footprint → generic label.
    assert ranker.alternative_label(primary, identical) == "Alternative"


def _with_scores(
    item: EvaluatedCandidate, *, capability: float, memory_fit: float
) -> EvaluatedCandidate:
    return item.model_copy(
        update={"capability_score": capability, "memory_fit_score": memory_fit}
    )


def test_alternative_label_requires_capability_evidence() -> None:
    """A candidate with a larger memory footprint but *lower* capability_score
    cannot be labelled "higher capability" — that was the bug that made
    Qwen 7B AWQ read as "Higher quality" over Qwen 3B GGUF."""
    primary = _with_scores(
        _evaluated(repo_id="org/A", total_gib=6),
        capability=0.78,
        memory_fit=0.9,
    )
    other_bigger_but_weaker = _with_scores(
        _evaluated(repo_id="org/B", total_gib=10),
        capability=0.64,
        memory_fit=0.4,
    )
    label = ranker.alternative_label(primary, other_bigger_but_weaker)
    assert label is not None
    lowered = label.lower()
    # Must not claim "higher capability" or "higher quality" — those need
    # a real capability_score gap.
    assert "higher" not in lowered
    assert "quality" not in lowered


def test_alternative_label_promotes_real_capability_gap() -> None:
    primary = _with_scores(
        _evaluated(repo_id="org/A", total_gib=4),
        capability=0.55,
        memory_fit=0.95,
    )
    stronger = _with_scores(
        _evaluated(repo_id="org/B", total_gib=8),
        capability=0.80,
        memory_fit=0.55,
    )
    assert (
        ranker.alternative_label(primary, stronger)
        == "Higher estimated capability, tighter fit"
    )


# ---------------------------------------------------------------------------
# Explanations
# ---------------------------------------------------------------------------
def test_positive_reasons_are_produced() -> None:
    results = recommend([_evaluated()], _req())  # type: ignore[arg-type]
    reasons = results[0].reasons
    assert any("programming" in r for r in reasons)
    assert any("Apache" in r or "apache" in r for r in reasons)


@pytest.mark.parametrize(
    ("status", "expected", "forbidden"),
    [
        (
            CompatibilityStatus.COMFORTABLE,
            "Q6_K variant fits comfortably",
            "selected for evaluation",
        ),
        (
            CompatibilityStatus.COMPATIBLE,
            "Q6_K variant fits in the detected memory.",
            "selected for evaluation",
        ),
        (
            CompatibilityStatus.TIGHT,
            "Q6_K variant fits with limited memory headroom.",
            "selected for evaluation",
        ),
        (
            CompatibilityStatus.OFFLOADING_REQUIRED,
            "Q6_K variant requires an offloaded memory placement.",
            "fits in the detected memory",
        ),
        (
            CompatibilityStatus.UNKNOWN,
            "Q6_K variant selected for evaluation.",
            "fits",
        ),
        (
            CompatibilityStatus.INSUFFICIENT,
            "",
            "fits",
        ),
    ],
)
def test_configuration_memory_reason_follows_compatibility_status(
    status: CompatibilityStatus,
    expected: str,
    forbidden: str,
) -> None:
    evaluated = _evaluated(status=status).model_copy(
        update={
            "selected_configuration": InferenceConfiguration(
                context_length=4096,
                quantization="Q6_K",
            )
        }
    )

    reasons = explanations.build_reasons(evaluated, _req())  # type: ignore[arg-type]

    assert (
        any(expected in reason for reason in reasons)
        if expected
        else not any("Q6_K variant" in reason for reason in reasons)
    )
    assert not any(forbidden in reason.lower() for reason in reasons)


def test_precision_memory_reason_uses_the_same_compatibility_policy() -> None:
    evaluated = _evaluated(status=CompatibilityStatus.UNKNOWN).model_copy(
        update={
            "selected_configuration": InferenceConfiguration(
                context_length=4096,
                precision=WeightPrecision.INT4,
            )
        }
    )

    reasons = explanations.build_reasons(evaluated, _req())  # type: ignore[arg-type]

    assert "Int4 precision selected for evaluation." in reasons
    assert not any("fits" in reason.lower() for reason in reasons)


def test_tight_fit_produces_a_warning() -> None:
    results = recommend(
        [_evaluated(status=CompatibilityStatus.TIGHT)], _req()  # type: ignore[arg-type]
    )
    assert any("limited free VRAM" in w for w in results[0].warnings)


def test_offloading_produces_a_warning() -> None:
    results = recommend(
        [_evaluated(status=CompatibilityStatus.OFFLOADING_REQUIRED)], _req()  # type: ignore[arg-type]
    )
    assert any("offloading" in w for w in results[0].warnings)


def test_unknown_license_produces_a_warning() -> None:
    results = recommend([_evaluated(license_value=None)], _req())  # type: ignore[arg-type]
    assert any("No license is declared" in w for w in results[0].warnings)


def test_custom_license_is_reported_but_not_judged() -> None:
    results = recommend([_evaluated(license_value="llama3.1")], _req())  # type: ignore[arg-type]
    assert results[0].license_category is LicenseCategory.UNKNOWN
    assert any("review its terms" in w for w in results[0].warnings)


def test_unconfirmed_language_produces_a_warning() -> None:
    results = recommend(
        [_evaluated(languages=["zh"])], _req(languages=["Spanish"])  # type: ignore[arg-type]
    )
    assert any("not confirmed" in w for w in results[0].warnings)


def _quantized(quantization: str, warnings: list[str] | None = None) -> EvaluatedCandidate:
    return _evaluated().model_copy(update={
        "selected_configuration": InferenceConfiguration(
            context_length=4096, quantization=quantization,
        ),
        "warnings": warnings or [],
    })


def test_an_aggressive_quantization_is_the_first_warning() -> None:
    warnings = explanations.build_warnings(_quantized("Q1_0"), _req())  # type: ignore[arg-type]

    assert warnings[0].startswith("Q1_0 is an aggressive quantization")
    assert explanations.aggressive_quantization_warning(warnings) == warnings[0]


def test_a_moderate_quantization_gets_no_aggressive_warning() -> None:
    warnings = explanations.build_warnings(_quantized("Q4_K_M"), _req())  # type: ignore[arg-type]

    assert explanations.aggressive_quantization_warning(warnings) is None


def test_the_ladder_warning_is_moved_first_and_not_repeated() -> None:
    ladder = ("Q2_K is an aggressive quantization; it was chosen because nothing larger fits, "
              "and quality loss may be noticeable.")
    evaluated = _quantized("Q2_K", warnings=["Something else.", ladder])

    warnings = explanations.build_warnings(evaluated, _req())  # type: ignore[arg-type]

    assert warnings[0] == ladder
    assert sum("aggressive quantization" in w for w in warnings) == 1


def test_no_results_explanation_lists_what_was_missing() -> None:
    lines = explanations.no_results_explanation(
        [_evaluated(status=CompatibilityStatus.INSUFFICIENT)]
    )
    assert "No fully compatible models were found." in lines
    assert any("More RAM" in line for line in lines)
    # It must not tell the user to buy hardware.
    assert not any("buy" in line.lower() for line in lines)


def test_reasons_are_rule_based_not_generated() -> None:
    """Same input, same sentences — no sampling anywhere in the pipeline."""
    req = _req()
    first = recommend([_evaluated()], req)[0].reasons  # type: ignore[arg-type]
    second = recommend([_evaluated()], req)[0].reasons  # type: ignore[arg-type]
    assert first == second
