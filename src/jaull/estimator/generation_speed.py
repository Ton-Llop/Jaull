"""Generation speed on the CPU from memory bandwidth.

With llama.cpp on the CPU, generating one token reads every weight of a dense model
from RAM once, so speed is bandwidth over the file's bytes. The bandwidth is not a
spec-sheet figure: it is what one llama-bench measurement on the same machine implies.
"""

from __future__ import annotations

import re

from jaull.domain.model import ModelAnalysis
from jaull.estimator.kv_cache import is_mixture_of_experts

# `8x7B` (experts times size) or `30B-A3B` (total and active): a mixture of experts reads
# only the active experts per token, so the file size does not set its speed.
_MOE_NAME_RE = re.compile(
    r"\d+x\d+(?:\.\d+)?[BM]|(?<![A-Za-z0-9])A\d+(?:\.\d+)?[BM]", re.IGNORECASE,
)


def is_dense(
    analysis: ModelAnalysis, repo_id: str, *, mixture_of_experts: bool | None = None,
) -> bool:
    """A known config with no sign of a mixture of experts, in it, its declared size or its name.

    ``mixture_of_experts`` is the estimate's reading of the config it used, for a repository
    without a config.json of its own (every GGUF one): its header or its base model's config.
    """
    if analysis.config is not None:
        experts = is_mixture_of_experts(analysis.config)
    elif mixture_of_experts is not None:
        experts = mixture_of_experts
    else:
        return False
    return not (
        experts
        or _MOE_NAME_RE.search(analysis.declared_size_label or "")
        or _MOE_NAME_RE.search(repo_id.rsplit("/", maxsplit=1)[-1])
    )


def effective_bandwidth(file_bytes: int, tokens_per_second: float) -> float:
    """Bytes per second that one measured generation speed implies."""
    return file_bytes * tokens_per_second


def predicted_tokens_per_second(file_bytes: int, bandwidth: float) -> float:
    """Generation speed of a dense model of ``file_bytes`` at ``bandwidth`` bytes per second."""
    if file_bytes <= 0:
        raise ValueError("file_bytes must be positive")
    return bandwidth / file_bytes


__all__ = ["effective_bandwidth", "is_dense", "predicted_tokens_per_second"]
