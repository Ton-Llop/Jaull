"""D136 (no size tie-break in Balanced) and D137 (code-first coverage for coding)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from jaull.discovery.candidate_filter import shortlist
from jaull.domain.requirements import RecommendationPriority, UseCase
from jaull.recommendation.engine_v2 import _model_size_rank
from tests._workflow_fixtures import candidate, hardware
from tests.test_discovery_search import _requirements

GENERALIST = "Qwen/Qwen2.5-3B-Instruct-GGUF"
CODER = "Qwen/Qwen2.5-Coder-3B-Instruct-GGUF"
SIX_B = SimpleNamespace(plan=SimpleNamespace(
    model_identity=SimpleNamespace(parameter_count=6_000_000_000),
))


def test_only_quality_breaks_ties_by_model_size() -> None:
    assert _model_size_rank(SIX_B, RecommendationPriority.QUALITY) == -6_000_000_000


@pytest.mark.parametrize("priority", [
    RecommendationPriority.BALANCED, RecommendationPriority.SPEED, RecommendationPriority.MEMORY,
])
def test_other_priorities_ignore_model_size(priority) -> None:
    assert _model_size_rank(SIX_B, priority) == 0


def _shortlist(use_case: UseCase, pool: list) -> tuple[list[str], dict]:
    audit: dict = {}
    selected = shortlist(pool, _requirements(use_case), 12,
                         hardware=hardware(vram_gib=6, ram_gib=16), audit=audit)
    return [c.repo_id for c in selected], audit


def _coverage_pick(use_case: UseCase, pool: list) -> str:
    _, audit = _shortlist(use_case, pool)
    picks = [step["repo_id"] for step in audit["steps"] if step["stage"] == "coverage"]
    return next(repo for repo in picks if repo in (GENERALIST, CODER, f"{GENERALIST}-B"))


def _pool(coder_tags: list[str]) -> list:
    return [
        candidate(GENERALIST, tags=["gguf", "instruct"], downloads=1_000_000, likes=500),
        candidate(CODER, tags=coder_tags, downloads=100_000, likes=100),
    ]


def test_coding_gives_the_coverage_slot_to_the_code_model() -> None:
    assert _coverage_pick(UseCase.CODING, _pool(["gguf", "code", "instruct"])) == CODER
    assert _coverage_pick(UseCase.GENERAL_CHAT, _pool(["gguf", "code", "instruct"])) == GENERALIST


def test_the_repository_name_is_a_code_signal_without_the_tag() -> None:
    assert _coverage_pick(UseCase.CODING, _pool(["gguf", "instruct"])) == CODER


def test_the_generalist_is_still_inspected_for_coding() -> None:
    selected, audit = _shortlist(UseCase.CODING, _pool(["gguf", "code", "instruct"]))
    assert GENERALIST in selected and CODER in selected
    assert audit["code_first_coverage"] is True


def test_coding_without_code_models_keeps_the_usual_coverage() -> None:
    pool = [
        candidate(GENERALIST, tags=["gguf", "instruct"], downloads=1_000_000, likes=500),
        candidate(f"{GENERALIST}-B", tags=["gguf", "instruct"], downloads=100_000, likes=100),
    ]
    assert _coverage_pick(UseCase.CODING, pool) == _coverage_pick(UseCase.GENERAL_CHAT, pool)
    assert _coverage_pick(UseCase.CODING, pool) == GENERALIST


def _first_coverage(use_case: UseCase, pool: list, **kwargs) -> str:
    audit: dict = {}
    shortlist(pool, _requirements(use_case), 12, hardware=hardware(vram_gib=6, ram_gib=16),
              audit=audit, **kwargs)
    return next(step["repo_id"] for step in audit["steps"] if step["stage"] == "coverage")


def test_a_code_model_for_another_task_does_not_take_the_coverage_slot() -> None:
    translator = "org/Code-Translate-3B-Instruct-GGUF"
    pool = [
        candidate(GENERALIST, tags=["gguf", "instruct"], downloads=1_000_000, likes=500),
        candidate(translator, tags=["gguf", "code", "translation"], downloads=100_000, likes=100),
    ]
    picked = _first_coverage(UseCase.CODING, pool,
                             targets_other_task=lambda c: "Translate" in c.repo_id)
    assert picked == GENERALIST


def test_a_code_name_without_a_text_signal_does_not_take_an_unknown_size_slot() -> None:
    gguf = "org/Helper-Instruct-GGUF"
    pool = [
        candidate(gguf, tags=["gguf", "instruct"], downloads=1_000_000, likes=500),
        candidate("org/Code-Helper", tags=["custom"], pipeline_tag=None, downloads=100_000,
                  likes=100),
    ]
    assert _first_coverage(UseCase.CODING, pool) == gguf
