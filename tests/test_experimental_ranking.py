"""The experimental policies of docs/TFG/preregistre-ordenacio.md, off unless asked for."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from jaull.discovery.candidate_filter import shortlist
from jaull.domain.requirements import RecommendationPriority, UseCase
from jaull.recommendation.engine_v2 import _model_size_rank
from jaull.recommendation.policies import EXPERIMENTAL_RANKING_ENV, experimental_ranking
from tests._workflow_fixtures import candidate, hardware
from tests.test_discovery_search import _requirements

GENERALIST = "Qwen/Qwen2.5-3B-Instruct-GGUF"
CODER = "Qwen/Qwen2.5-Coder-3B-Instruct-GGUF"


@pytest.mark.parametrize("value,expected", [("", None), ("p1", "p1"), (" P3 ", "p3")])
def test_the_switch_is_off_unless_set(monkeypatch, value, expected) -> None:
    monkeypatch.setenv(EXPERIMENTAL_RANKING_ENV, value)
    assert experimental_ranking() == expected


def test_an_unknown_policy_is_an_error(monkeypatch) -> None:
    monkeypatch.setenv(EXPERIMENTAL_RANKING_ENV, "p2")
    with pytest.raises(ValueError, match="p1"):
        experimental_ranking()


@pytest.mark.parametrize("policy", ["p1", "p3"])
def test_p1_drops_the_size_tie_break_in_balanced_only(monkeypatch, policy) -> None:
    item = SimpleNamespace(plan=SimpleNamespace(
        model_identity=SimpleNamespace(parameter_count=6_000_000_000),
    ))
    monkeypatch.delenv(EXPERIMENTAL_RANKING_ENV, raising=False)
    assert _model_size_rank(item, RecommendationPriority.BALANCED) == -6_000_000_000
    monkeypatch.setenv(EXPERIMENTAL_RANKING_ENV, policy)
    assert _model_size_rank(item, RecommendationPriority.BALANCED) == 0
    assert _model_size_rank(item, RecommendationPriority.QUALITY) == -6_000_000_000


def _coverage_pick(use_case: UseCase) -> str:
    pool = [
        candidate(GENERALIST, tags=["gguf", "instruct"], downloads=1_000_000, likes=500),
        candidate(CODER, tags=["gguf", "code", "instruct"], downloads=100_000, likes=100),
    ]
    audit: dict = {}
    shortlist(pool, _requirements(use_case), 12, hardware=hardware(vram_gib=6, ram_gib=16),
              audit=audit)
    picks = [step["repo_id"] for step in audit["steps"] if step["stage"] == "coverage"]
    return next(repo for repo in picks if repo in (GENERALIST, CODER))


def test_p3_gives_the_coverage_slot_to_the_code_model_for_coding(monkeypatch) -> None:
    monkeypatch.delenv(EXPERIMENTAL_RANKING_ENV, raising=False)
    assert _coverage_pick(UseCase.CODING) == GENERALIST
    monkeypatch.setenv(EXPERIMENTAL_RANKING_ENV, "p1")
    assert _coverage_pick(UseCase.CODING) == GENERALIST
    monkeypatch.setenv(EXPERIMENTAL_RANKING_ENV, "p3")
    assert _coverage_pick(UseCase.CODING) == CODER
    assert _coverage_pick(UseCase.GENERAL_CHAT) == GENERALIST
