"""The report must describe the run it actually performed.

Built from the RTX 4060 case that exposed these defects: an 8 GiB card, the
`coding` use case and `quality` priority, where the published report

* listed every evaluated candidate with all scores at ``0.0`` and
  ``requirement_penalty`` at ``1.0`` with no unmet requirements, while the
  recommendation built from the *same* candidate reported a ``0.51`` penalty
  and two of them;
* printed a composite score beside each rank, so the highest-scoring model
  appeared fourth;
* blamed missing model-card metadata for every low-confidence estimate;
* said "No precision fits the detected memory" for a model whose own
  ``alternatives_considered`` showed three precisions at ``offloading_required``.

Each test below pins one of those. Together with
``test_recommendation_shortlist_regression`` they split the contract: that file
owns the *order*, this one owns what the report *says* about it. The last test
here is the hinge — the explanations may change, the decisions may not.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from _workflow_fixtures import (
    GIB,
    FakeSearchClient,
    answers,
    candidate,
    gguf_analysis,
    hardware,
    transformers_analysis,
)
from jaull.domain.requirements import RecommendationPriority, UseCase
from jaull.reporting.recommendation import report_to_dict, report_to_markdown
from jaull.workflow import orchestrator
from jaull.workflow.state import RecommendationWorkflowState
from test_workflow_orchestrator import _container

VRAM_BYTES = 8 * GIB

# A spread that reaches the branches the report has to describe: one model that
# fits comfortably, one that only just fits and whose declared language cannot be
# confirmed, and one that does not fit at all. The ladder-exhausted wording is
# covered directly below, because the fixture estimator never returns
# `offloading_required`.
#
# Every licence here is confirmed on purpose. `requirement_confirmation` orders
# a confirmed licence ahead of an unknown one on a commercial-use run, and it
# outranks every priority axis, so an unknown licence in this fixture would
# reorder the shortlist and this file would stop testing what it is for: the
# report's *description* of an order, not the order itself.
#
# What that costs is covered elsewhere on purpose:
#   - the ordering policy, in `test_recommendation_engine_v2`
#     ::test_confirmed_commercial_license_precedes_unknown_license;
#   - the wording for an unrecognised licence, in
#     `test_an_unrecognised_licence_is_described_as_unconfirmed` below, which
#     exists because this fixture stopped producing one.
SHORTLIST: tuple[tuple[str, int, list[str], str | None], ...] = (
    ("org/Coder-3B-Instruct-GGUF", int(2.0 * GIB), ["en"], "apache-2.0"),
    ("org/Coder-7B-Instruct-GGUF", int(7.6 * GIB), [], "apache-2.0"),
    ("org/Coder-32B-Instruct-GGUF", int(40.0 * GIB), ["en"], "apache-2.0"),
)


def _run() -> RecommendationWorkflowState:
    search = FakeSearchClient(
        default=[
            candidate(
                repo_id=repo_id,
                tags=["text-generation", "instruct", "gguf", "code"],
                languages=languages,
                license_value=license_value,
            )
            for repo_id, _bytes, languages, license_value in SHORTLIST
        ]
    )
    analyses = {
        repo_id: gguf_analysis(
            repo_id=repo_id, quantizations=("Q4_K_M",), base_bytes=size
        )
        for repo_id, size, *_rest in SHORTLIST
    }
    return orchestrator.run_workflow(
        answers(
            use_case=UseCase.CODING,
            priority=RecommendationPriority.QUALITY,
            languages=["English"],
        ),
        hardware(vram_gib=8, ram_gib=32),
        _container(search, analyses=analyses, vram_budget=VRAM_BYTES),
    )


# ---------------------------------------------------------------------------
# 1. Evaluated candidates carry the numbers the ranker used
# ---------------------------------------------------------------------------


def test_evaluated_candidates_publish_real_scores() -> None:
    """Not the model defaults. Every score at 0.0 was the symptom."""
    payload = report_to_dict(_run())
    scored = [
        item for item in payload["evaluated_candidates"] if not item["failed"]
    ]

    assert scored
    for item in scored:
        assert item["scores"] is not None
        assert any(value > 0.0 for value in item["scores"].values()), item["repo_id"]


def test_a_candidate_does_not_contradict_its_own_recommendation() -> None:
    """The same repo appeared twice in one document with different penalties."""
    payload = report_to_dict(_run())
    by_repo = {item["repo_id"]: item for item in payload["evaluated_candidates"]}

    for rec in payload["recommendations"]:
        evaluated = by_repo[rec["repo_id"]]
        breakdown = rec["score_breakdown"]

        assert evaluated["requirement_penalty"] == breakdown["hard_penalty"]
        assert evaluated["unmet_requirements"] == breakdown["unmet_requirements"]
        for axis in ("capability", "memory_fit", "task_match", "license"):
            assert evaluated["scores"][axis] == breakdown[axis], (rec["repo_id"], axis)


def test_selected_unknown_plan_does_not_inherit_preliminary_fit_claim() -> None:
    from jaull.domain.estimation import CompatibilityStatus
    from jaull.recommendation.explanations import build_reasons

    state = _run()
    rec = state.recommendations[0]
    assert rec.plan is not None
    assert rec.plan.memory_prediction is not None
    assert state.requirements is not None
    preliminary = build_reasons(rec.evaluated, state.requirements)
    assert any("fits" in reason for reason in preliminary)

    estimate = rec.plan.memory_prediction
    unknown = estimate.model_copy(
        update={
            "assessment": estimate.assessment.model_copy(
                update={"status": CompatibilityStatus.UNKNOWN}
            )
        }
    )
    selected = build_reasons(
        rec.evaluated, state.requirements, selected_estimate=unknown
    )
    assert not any("fits" in reason for reason in selected)
    assert any("selected for evaluation" in reason for reason in selected)


def test_a_failed_candidate_is_unscored_rather_than_zero() -> None:
    """``null`` says "never evaluated"; 0.0 reads as "scored badly"."""
    search = FakeSearchClient(
        default=[candidate(repo_id="org/Adapter-7B", tags=["text-generation"])]
    )
    state = orchestrator.run_workflow(
        answers(use_case=UseCase.CODING),
        hardware(vram_gib=8),
        _container(
            search,
            analyses={"org/Adapter-7B": transformers_analysis("org/Adapter-7B")},
            vram_budget=VRAM_BYTES,
            inspect_error=RuntimeError("boom"),
        ),
    )
    payload = report_to_dict(state)

    for item in payload["evaluated_candidates"]:
        if item["failed"]:
            assert item["scores"] is None
            assert item["requirement_penalty"] is None
            assert item["unmet_requirements"] is None


# ---------------------------------------------------------------------------
# 2. The score does not pretend to order anything
# ---------------------------------------------------------------------------


def test_the_json_marks_the_composite_as_diagnostic() -> None:
    payload = report_to_dict(_run())

    for rec in payload["recommendations"]:
        assert rec["score_role"] == "diagnostic"
        assert rec["ranking"]["ordered_by"] == "quality"
        assert rec["ranking"]["criteria"]
        assert "does not determine the order" in rec["ranking"]["note"]
        # Kept for compatibility: existing consumers still find both keys.
        assert "score" in rec
        assert "score_breakdown" in rec


def test_the_markdown_explains_the_position_instead_of_the_score() -> None:
    """A bare `Score: 44/100` above `Score: 65/100` read as a broken tool."""
    markdown = report_to_markdown(_run())

    assert "**Why this position?**" in markdown
    assert "This is not what ordered the list." in markdown
    # The old headline line is gone; the composite survives only as diagnostic.
    assert "\n- Score: " not in markdown


def test_published_criteria_are_the_axes_that_ordered() -> None:
    state = _run()
    payload = report_to_dict(state)
    axes = [c["axis"] for c in payload["recommendations"][0]["ranking"]["criteria"]]

    # Base criteria only; measured quality and speed act in a separate policy stage,
    # so neither is an axis here (performance_evidence used to leak speed into it).
    assert axes == [
        "viability",
        "plan_constraints",
        "requirement_confirmation",
        "aggressive_quantization",
        "suitability",
        "capability",
        "runnability",
        "low_bit_quantization",
        "model_size",
        "quantization_quality",
        "execution_fitness",
        "plan_confidence",
        "quantization_preference",
        "popularity",
    ]
    assert payload["recommendations"][0]["ranking"]["quality_policy"]["measurement"] is None


def test_export_separates_measured_quality_from_the_base_criteria() -> None:
    from jaull.application.recommendation.service import recommend
    from jaull.domain.model import ModelConfig
    from jaull.recommendation.engine_v2 import PlanRankingContext
    from tests.test_ifeval_applicability import _full_record, _gguf
    from tests.test_recommendation_engine_v2 import _requirements

    requirements = _requirements(RecommendationPriority.QUALITY, use_case=UseCase.GENERAL_CHAT)
    records = [_full_record(), _full_record(stronger=True)]
    larger = _gguf("org/A-7B-GGUF", "a" * 64)
    smaller = _gguf("org/B-0.5B-GGUF", "9" * 64)
    assert smaller.analysis is not None
    smaller = smaller.model_copy(update={"analysis": smaller.analysis.model_copy(update={
        "config": ModelConfig(hidden_size=512, num_hidden_layers=12, intermediate_size=2048,
                              vocab_size=32000, num_attention_heads=8),
    })})
    pools: list = []
    shown = recommend(
        [larger, smaller], requirements, hardware=hardware(),
        plan_context=PlanRankingContext(hardware=hardware(), quality_records=records),
        on_ranked_plans=pools.append,
    )
    state = RecommendationWorkflowState(requirements=requirements, recommendations=shown,
                                        ranked_plans=tuple(pools[0]))
    before = state.model_dump_json()
    payload = report_to_dict(state)
    first, second = payload["recommendations"]
    assert [rec.repo_id for rec in shown] == [smaller.repo_id, larger.repo_id]
    assert [item.evaluated.repo_id for item in pools[0]] == [larger.repo_id, smaller.repo_id]
    assert next(c["value"] for c in first["ranking"]["criteria"] if c["axis"] == "capability") \
        == "weak"
    assert next(c["value"] for c in second["ranking"]["criteria"] if c["axis"] == "capability") \
        == "strong"
    policy = first["ranking"]["quality_policy"]
    assert policy["base_pool_position"] == 2 and policy["quality_pool_position"] == 1
    assert policy["artifact_sha256"] == "9" * 64
    assert shown[0].plan_assessment is not None
    measured = shown[0].plan_assessment.quality.applicable
    assert measured is not None
    assert policy["measurement"] == measured.model_dump(mode="json")
    assert "measured_quality" not in [c["axis"] for c in first["ranking"]["criteria"]]
    assert "Base order" in first["ranking"]["note"]
    markdown = report_to_markdown(state)
    assert "Base criteria" in markdown and "Measured-quality policy" in markdown
    assert "pool #2 -> #1" in markdown
    assert measured.record_sha256 in markdown and measured.cohort in markdown
    assert state.model_dump_json() == before
    # Missing or pre-activation snapshots must not claim the current policy's swaps happened.
    for historical in (
        state.model_copy(update={"ranked_plans": ()}),
        state.model_copy(update={"recommendations": shown[::-1]}),
    ):
        for rec in report_to_dict(historical)["recommendations"]:
            stage = rec["ranking"]["quality_policy"]
            assert stage["base_pool_position"] is None
            assert stage["quality_pool_position"] is None


# ---------------------------------------------------------------------------
# 3. The explanations say what is true
# ---------------------------------------------------------------------------


def test_an_unrecognised_licence_is_described_as_unconfirmed() -> None:
    """An unknown licence is uncertainty, not a proven restriction.

    The shortlist above stopped carrying an `"other"` licence when
    `requirement_confirmation` started ordering on it, and nothing else covered
    this wording: `test_recommendation_ranking` only exercises a *missing*
    licence, which produces a different sentence.
    """
    search = FakeSearchClient(
        default=[
            candidate(
                repo_id="org/Unrecognised-3B-Instruct-GGUF",
                tags=["text-generation", "instruct", "gguf", "code"],
                languages=["en"],
                license_value="other",
            )
        ]
    )
    state = orchestrator.run_workflow(
        answers(
            use_case=UseCase.CODING,
            priority=RecommendationPriority.QUALITY,
            languages=["English"],
        ),
        hardware(vram_gib=8, ram_gib=32),
        _container(
            search,
            analyses={
                "org/Unrecognised-3B-Instruct-GGUF": gguf_analysis(
                    repo_id="org/Unrecognised-3B-Instruct-GGUF",
                    quantizations=("Q4_K_M",),
                    base_bytes=int(2.0 * GIB),
                )
            },
            vram_budget=VRAM_BYTES,
        ),
    )
    payload = report_to_dict(state)

    assert payload["recommendations"]
    rec = payload["recommendations"][0]
    assert rec["license_category"] == "unknown"

    warnings = " ".join(rec["warnings"])
    assert "custom or unrecognised" in warnings
    # Uncertainty, never a verdict: an unknown licence is not a restricted one.
    assert "restricts commercial use" not in warnings

    unmet = " ".join(rec["score_breakdown"]["unmet_requirements"])
    assert "could not be confirmed" in unmet


def test_low_confidence_is_not_blamed_on_the_model_card() -> None:
    """``runtime_overhead`` is ASSUMED unconditionally, so the old sentence
    fired on models with a complete card and an exact parameter count."""
    payload = report_to_dict(_run())
    warnings = [w for rec in payload["recommendations"] for w in rec["warnings"]]

    assert not any(
        "Confidence is low because part of the model metadata was missing" in warning
        for warning in warnings
    )
    low_confidence = [
        rec for rec in payload["recommendations"] if rec["confidence"] == "low"
    ]
    for rec in low_confidence:
        assert any(
            "Confidence is low" in warning for warning in rec["warnings"]
        ), rec["repo_id"]


def test_the_confidence_warning_names_the_component_that_capped_it() -> None:
    """The fixture above reports high confidence, so exercise the branch directly.

    A complete model card and an exact parameter count still yield LOW, because
    ``runtime_overhead`` is ASSUMED unconditionally. The warning has to say that
    rather than send the reader to fix a model card that is already fine.
    """
    from jaull.recommendation.explanations import _confidence_warning

    evaluated = _run().recommendations[0].evaluated
    estimate = evaluated.memory_estimate
    assert estimate is not None
    assert estimate.runtime_overhead.component.source.value == "assumed"

    warning = _confidence_warning(evaluated)

    assert "runtime overhead" in warning
    assert "heuristic" in warning
    assert "metadata was missing" not in warning


def test_runtime_recommendation_warnings_reach_user_facing_warnings() -> None:
    state = _run()
    evaluated = state.recommendations[0].evaluated
    estimate = evaluated.memory_estimate
    assert estimate is not None

    expected = (
        "Running this configuration requires the 'bitsandbytes' package, "
        "which is not available in the probed PyTorch environment."
    )
    from jaull.domain.estimation import EstimationConfidence
    from jaull.domain.runtime import RuntimeName, RuntimeRecommendation

    updated_runtime = RuntimeRecommendation(
        runtime=RuntimeName.TRANSFORMERS,
        confidence=EstimationConfidence.LOW,
        warnings=[expected],
    )
    updated_estimate = estimate.model_copy(
        update={"runtime_recommendation": updated_runtime}
    )
    updated = evaluated.model_copy(update={"memory_estimate": updated_estimate})

    from jaull.recommendation.explanations import build_warnings

    warnings = build_warnings(updated, state.requirements)

    assert expected in warnings


def test_unrelated_offloading_warning_does_not_hide_memory_warning() -> None:
    from jaull.domain.estimation import CompatibilityStatus
    from test_recommendation_engine_v2 import _evaluated_transformers, _requirements

    evaluated = _evaluated_transformers(
        status=CompatibilityStatus.OFFLOADING_REQUIRED
    )
    unrelated = "The selected backend does not support offloading efficiently."
    updated = evaluated.model_copy(
        update={"warnings": [unrelated]}
    )

    from jaull.recommendation.explanations import build_warnings

    warnings = build_warnings(updated, _requirements())

    assert unrelated in warnings
    assert any(
        warning.startswith("Model does not fit in VRAM alone")
        for warning in warnings
    )


def test_an_offloadable_model_is_not_reported_as_not_fitting() -> None:
    """It fits; it just does not fit in VRAM alone.

    The old text was "No precision fits the detected memory, including int4"
    even when every rung had come back ``offloading_required``.
    """
    from jaull.domain.estimation import CompatibilityStatus
    from jaull.estimator.configuration import _exhausted_ladder_message

    message = _exhausted_ladder_message(
        [CompatibilityStatus.OFFLOADING_REQUIRED, CompatibilityStatus.INSUFFICIENT],
        CompatibilityStatus.OFFLOADING_REQUIRED,
        unit="precision",
        aggressive=", including int4",
    )

    assert "offloading" in message
    assert "including int4" not in message
    # An estimated placement is not a verified run, and the text must not imply one.
    assert "placement estimate, not a verified run" in message


def test_the_message_describes_the_option_it_reports_not_the_best_one_seen() -> None:
    """``best_effort`` keeps the *first* rung tried, not the best one.

    With float16 INSUFFICIENT returned while int8/int4 came back
    ``offloading_required``, the text claimed offloading viability for a
    configuration the estimator had marked as too large.
    """
    from jaull.domain.estimation import CompatibilityStatus
    from jaull.estimator.configuration import _exhausted_ladder_message

    message = _exhausted_ladder_message(
        [
            CompatibilityStatus.INSUFFICIENT,
            CompatibilityStatus.OFFLOADING_REQUIRED,
            CompatibilityStatus.OFFLOADING_REQUIRED,
        ],
        CompatibilityStatus.INSUFFICIENT,
        unit="precision",
        aggressive=", including int4",
    )

    assert message.startswith(
        "The reported configuration is estimated not to fit the detected memory."
    )
    assert "Other options on the ladder" in message
    assert "The reported option is estimated to fit" not in message
    # "No precision fits" is a claim about the whole ladder. Making it here and
    # then reporting that other rungs do fit with offloading contradicts itself.
    assert "No precision fits" not in message


def test_the_global_claim_is_only_made_when_the_whole_ladder_failed() -> None:
    from jaull.domain.estimation import CompatibilityStatus
    from jaull.estimator.configuration import _exhausted_ladder_message

    everything_too_large = _exhausted_ladder_message(
        [CompatibilityStatus.INSUFFICIENT] * 3,
        CompatibilityStatus.INSUFFICIENT,
        unit="precision",
        aggressive=", including int4",
    )

    assert everything_too_large == (
        "No precision fits the detected memory, including int4."
    )


def test_unknown_is_reported_as_unconfirmed_not_as_proven_too_large() -> None:
    from jaull.domain.estimation import CompatibilityStatus
    from jaull.estimator.configuration import _exhausted_ladder_message

    unknown = _exhausted_ladder_message(
        [CompatibilityStatus.UNKNOWN],
        CompatibilityStatus.UNKNOWN,
        unit="GGUF variant",
        aggressive="",
    )
    too_large = _exhausted_ladder_message(
        [CompatibilityStatus.INSUFFICIENT],
        CompatibilityStatus.INSUFFICIENT,
        unit="GGUF variant",
        aggressive="",
    )
    offloadable = _exhausted_ladder_message(
        [CompatibilityStatus.OFFLOADING_REQUIRED],
        CompatibilityStatus.OFFLOADING_REQUIRED,
        unit="GGUF variant",
        aggressive="",
    )

    assert "could be confirmed to fit" in unknown
    assert "not a demonstration that it does not fit" in unknown
    assert unknown != too_large != offloadable
    assert "offloading" in offloadable


# ---------------------------------------------------------------------------
# 4. The hinge: explanations may change, decisions may not
# ---------------------------------------------------------------------------


def test_reporting_changes_did_not_move_a_single_decision() -> None:
    """Everything this block touched is presentation.

    If a future edit to the wording also changes an order, a score, a chosen
    configuration or an estimate, that is a behavioural change wearing a
    reporting commit's clothes, and this fails.
    """
    payload = report_to_dict(_run())

    assert [rec["repo_id"] for rec in payload["recommendations"]] == [
        "org/Coder-7B-Instruct-GGUF",
        "org/Coder-3B-Instruct-GGUF",
    ]

    primary = payload["recommendations"][0]
    assert primary["compatibility"] == "tight"
    # 46 before undeclared languages stopped counting as a metadata penalty (47) and stopped
    # costing 15 % in the requirement multiplier (55): the composite is diagnostic and both terms
    # feed it; the order below is unchanged.
    assert primary["score"] == 55
    # 0.85 while an undeclared language list cost 15 %; it is unknown now and costs nothing.
    assert primary["score_breakdown"]["hard_penalty"] == 1.0
    assert primary["memory"]["inference_configuration"]["quantization"] == "Q4_K_M"
    assert primary["memory"]["memory"]["total_bytes"] == 8160437862

    second = payload["recommendations"][1]
    assert second["compatibility"] == "comfortable"
    assert second["score"] == 64
    assert second["memory"]["memory"]["total_bytes"] == 2147483648


def test_the_composite_score_really_does_disagree_with_the_order() -> None:
    """This fixture reproduces the confusion, so the fix is not cosmetic.

    ``quality`` compares capability before memory headroom, so the 7B leads on
    46/100 while the 3B sits second on 64/100. Printing those two numbers under
    the ranks, with nothing else, is what made the tool look broken. The order
    is right; the old presentation was not.
    """
    payload = report_to_dict(_run())
    scores = [rec["score"] for rec in payload["recommendations"]]

    assert scores != sorted(scores, reverse=True), (
        "the fixture no longer exercises the score/position disagreement"
    )
