"""CPU generation speed predicted from bandwidth (docs/TFG/preregistre-velocitat-cpu.md)."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from typing import Any

import pytest

from jaull.domain.hardware import ComputeBackend
from jaull.domain.model import ModelConfig
from jaull.domain.recommendation import PredictedSpeed
from jaull.domain.requirements import RecommendationPriority, UseCase
from jaull.estimator.generation_speed import (
    effective_bandwidth,
    is_dense,
    predicted_tokens_per_second,
)
from jaull.recommendation import policies
from jaull.recommendation.engine_v2 import _ranking_key, ranking_criteria
from jaull.recommendation.local_evidence import predict_cpu_speed
from tests.test_fastest_v2_applicability import _v2

GB = 1_000_000_000


def _calibration(tps: float = 18.3, **changes: Any) -> Any:
    _, record = _v2()
    artifact = record.artifact.model_copy(update={
        "repo_id": policies.CPU_SPEED_CALIBRATION_REPO,
        "filename": "SmolLM2-1.7B-Instruct-Q8_0.gguf",
        "quantization": "Q8_0", "size_bytes": int(1.82 * GB),
    })
    observation = record.observation.model_copy(update={"measurements": [
        m.model_copy(update={"mean_tokens_per_second": tps}) if m.tokens == 128 else m
        for m in record.observation.measurements
    ]})
    return record.model_copy(update={"artifact": artifact, "observation": observation, **changes})


def _cpu_plan(size: int = int(4.37 * GB), quantization: str = "Q4_K_M") -> Any:
    plan, _ = _v2()
    return plan.model_copy(update={"artifact": plan.artifact.model_copy(update={
        "size_bytes": size, "quantization": quantization,
    })})


def test_bandwidth_over_bytes() -> None:
    bandwidth = effective_bandwidth(int(1.82 * GB), 18.3)
    assert bandwidth == pytest.approx(33.3 * GB, rel=1e-3)
    assert predicted_tokens_per_second(int(4.37 * GB), bandwidth) == pytest.approx(7.62, abs=0.01)


@pytest.mark.parametrize("flags,label,repo,dense", [
    ({}, "7B", "org/Mistral-7B-GGUF", True),
    ({"num_experts": 8}, "7B", "org/Model-GGUF", False),
    ({}, "30B-A3B", "org/Model-GGUF", False),
    ({}, None, "org/Mixtral-8x7B-GGUF", False),
    ({}, None, "org/Qwen3-30B-A3B-GGUF", False),
])
def test_only_a_model_with_no_sign_of_experts_is_dense(flags, label, repo, dense) -> None:
    from tests.test_ifeval_applicability import _gguf

    analysis = _gguf(repo, "a" * 64).analysis
    analysis = analysis.model_copy(update={
        "config": ModelConfig(raw_flags=flags), "declared_size_label": label,
    })
    assert is_dense(analysis, repo) is dense
    assert not is_dense(analysis.model_copy(update={"config": None}), repo)


def test_a_cpu_plan_in_scope_gets_the_calibrated_prediction() -> None:
    plan, calibration = _cpu_plan(), _calibration()
    predicted = predict_cpu_speed(plan, [calibration])
    assert predicted is not None
    assert predicted.tokens_per_second == pytest.approx(1.82 * 18.3 / 4.37, rel=1e-3)
    assert predicted.calibration_benchmark_id == calibration.identity.benchmark_id
    assert predicted.provenance == "derived"


def test_the_newest_calibration_run_is_used() -> None:
    old = _calibration(10.0)
    new = _calibration(20.0, identity=old.identity.model_copy(update={
        "benchmark_id": "newer", "created_at": old.identity.created_at + timedelta(days=1),
    }))
    assert predict_cpu_speed(_cpu_plan(), [new, old]).calibration_benchmark_id == "newer"


@pytest.mark.parametrize("size,quantization", [
    (int(0.9 * GB), "Q4_K_M"), (int(4 * GB), "Q3_K_M"), (int(4 * GB), "IQ4_XS"),
])
def test_no_prediction_outside_the_validated_scope(size, quantization) -> None:
    assert predict_cpu_speed(_cpu_plan(size, quantization), [_calibration()]) is None


def test_no_prediction_without_a_usable_calibration_run() -> None:
    plan = _cpu_plan()
    calibration = _calibration()
    other_model = calibration.model_copy(update={
        "artifact": calibration.artifact.model_copy(update={"repo_id": "org/Other-GGUF"}),
    })
    failed = calibration.model_copy(update={
        "observation": calibration.observation.model_copy(update={"success": False}),
    })
    v1 = calibration.model_copy(update={
        "observation": calibration.observation.model_copy(update={"methodology": "llama_bench_v1"}),
    })
    on_gpu = calibration.model_copy(update={"requested_backend": ComputeBackend.CUDA})
    other_machine = calibration.model_copy(update={"hardware": calibration.hardware.model_copy(
        update={"cpu": calibration.hardware.cpu.model_copy(update={"physical_cores": 64})},
    )})
    for record in (other_model, failed, v1, on_gpu, other_machine):
        assert predict_cpu_speed(plan, [record]) is None
    assert predict_cpu_speed(plan, []) is None


def test_no_prediction_for_a_plan_that_is_not_on_the_cpu() -> None:
    plan = _cpu_plan()
    selection = plan.backend_selection.model_copy(update={"selected_backend": ComputeBackend.CUDA})
    assert predict_cpu_speed(
        plan.model_copy(update={"backend_selection": selection}), [_calibration()],
    ) is None


def test_results_show_the_estimate_only_when_nothing_was_measured() -> None:
    from jaull.presentation.speed import speed_readout
    from tests.test_recommendation_engine_v2 import _requirements

    plan, calibration = _cpu_plan(), _calibration()
    predicted = predict_cpu_speed(plan, [calibration])
    readout = speed_readout(plan, _requirements(), [calibration], predicted)
    assert readout.label == f"~{predicted.tokens_per_second:.1f} tok/s (estimate)"
    assert readout.source == "predicted" and not readout.measured
    assert calibration.identity.benchmark_id in readout.details
    assert speed_readout(plan, _requirements(), [calibration]).source == "unknown"


def _with_prediction(item: Any, tps: float | None) -> Any:
    predicted = None if tps is None else PredictedSpeed(
        tokens_per_second=tps, bandwidth_bytes_per_second=33.3 * GB,
        calibration_benchmark_id="cal",
    )
    speed = item.assessment.speed.model_copy(update={"predicted": predicted})
    return replace(item, assessment=item.assessment.model_copy(update={"speed": speed}))


def _sorted(items: list[Any], priority: RecommendationPriority) -> list[str]:
    ordered = sorted(items, key=lambda item: _ranking_key(item, priority))
    by_criteria = sorted(
        items, key=lambda item: tuple(c.rank for c in ranking_criteria(item, priority)),
    )
    assert by_criteria == ordered  # The explanation and the key never disagree.
    return [item.plan.plan_id for item in ordered]


def test_speed_puts_the_fastest_predicted_cpu_plan_first() -> None:
    from tests.test_shadow_policies import _pool

    _, (a, b, c) = _pool("A", "B", "C", priority=RecommendationPriority.SPEED)
    items = [_with_prediction(a, 6.0), _with_prediction(b, 15.0), _with_prediction(c, None)]
    assert _sorted(items, RecommendationPriority.SPEED) == [
        items[1].plan.plan_id, items[0].plan.plan_id, items[2].plan.plan_id,
    ]


def test_balanced_chat_moves_a_plan_slower_than_reading_behind() -> None:
    from tests.test_shadow_policies import _pool

    _, (a, b) = _pool("A", "B", priority=RecommendationPriority.BALANCED)
    slow, fast = _with_prediction(a, 4.4), _with_prediction(b, 12.0)
    chat = [replace(item, use_case=UseCase.GENERAL_CHAT) for item in (slow, fast)]
    assert _sorted(chat, RecommendationPriority.BALANCED)[0] == fast.plan.plan_id
    criteria = {c.axis: c for c in ranking_criteria(chat[0], RecommendationPriority.BALANCED)}
    assert criteria["reading_speed"].value == "~4.4 tok/s predicted (slower than reading)"
    coding = [replace(item, use_case=UseCase.CODING) for item in (slow, fast)]
    assert all(
        {c.axis: c.rank for c in ranking_criteria(item, RecommendationPriority.BALANCED)}[
            "reading_speed"] == 0
        for item in coding
    )


@pytest.mark.parametrize("experts,dense", [(False, True), (True, False), (None, False)])
def test_a_gguf_without_config_json_is_judged_by_the_estimates_config(experts, dense) -> None:
    """Found on the laptop: GGUF repositories have no config.json, so none was ever predicted."""
    from tests.test_ifeval_applicability import _gguf

    analysis = _gguf("org/Mistral-7B-GGUF", "a" * 64).analysis
    assert analysis is not None
    analysis = analysis.model_copy(update={"config": None, "declared_size_label": "7B"})
    assert is_dense(analysis, "org/Mistral-7B-GGUF", mixture_of_experts=experts) is dense


def test_a_measured_plan_keeps_its_prediction_for_the_order() -> None:
    """Codex's review: without one, Speed put a plan measured at 10 tok/s after a 4 tok/s guess."""
    from jaull.recommendation.engine_v2 import PlanRankingContext, assess_plan
    from tests.test_fastest_v2_applicability import _requirements
    from tests.test_recommendation_engine_v2 import _evaluated_gguf

    plan, record = _v2()
    measured = [record.model_copy(update={"identity": record.identity.model_copy(
        update={"benchmark_id": f"run-{n}",
                "created_at": record.identity.created_at - timedelta(minutes=n)})})
        for n in range(3)]
    evaluated = _evaluated_gguf()
    assert evaluated.analysis is not None
    evaluated = evaluated.model_copy(update={
        "analysis": evaluated.analysis.model_copy(update={"config": ModelConfig()}),
    })
    context = PlanRankingContext(hardware=plan.hardware, backend_selection=plan.backend_selection,
                                 benchmark_records=(*measured, _calibration()))
    speed = assess_plan(evaluated, plan, _requirements(), context=context).speed
    assert speed.applicable is not None
    assert speed.predicted is not None
