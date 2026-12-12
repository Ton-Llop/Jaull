"""Every weight, threshold and table the recommender uses.

Centralised so the ranking is auditable: no scoring rule anywhere else in the
package is allowed to hard-code a number.
"""

from __future__ import annotations

import os

from jaull.domain import licenses
from jaull.domain.estimation import CompatibilityStatus, EstimationConfidence
from jaull.domain.requirements import RecommendationPriority

# --------------------------------------------------------------------------
# Composite score weights. They sum to 1.0 and are renormalised after the
# per-priority modifiers below, so tweaking one never silently rescales the
# total.
# --------------------------------------------------------------------------
# Fase 5 split hardware_fit into two axes: memory (does it fit at all with one
# user) and concurrency (does it fit with the requested number of concurrent
# sessions). `capability` is new — a family + parameter-count signal so a
# stronger model wins ties even when the hardware fit is identical.
BASE_WEIGHTS: dict[str, float] = {
    "memory_fit": 0.25,
    "concurrency_fit": 0.10,
    "capability": 0.15,
    "task_match": 0.20,
    "language_match": 0.12,
    "license": 0.08,
    "metadata_quality": 0.07,
    "popularity": 0.03,
}

# Multipliers applied to BASE_WEIGHTS before renormalisation.
PRIORITY_MODIFIERS: dict[RecommendationPriority, dict[str, float]] = {
    # Quality: model capability matters more than every last MiB of headroom.
    RecommendationPriority.QUALITY: {
        "task_match": 1.4,
        "capability": 1.4,
        "memory_fit": 0.85,
    },
    RecommendationPriority.BALANCED: {},
    # Speed and memory both reward headroom on memory and on concurrency.
    RecommendationPriority.SPEED: {
        "memory_fit": 1.3,
        "concurrency_fit": 1.3,
        "popularity": 0.8,
    },
    RecommendationPriority.MEMORY: {
        "memory_fit": 1.5,
        "concurrency_fit": 1.3,
        "task_match": 0.85,
    },
}

# Artifact realism scales memory_fit so a real quantised artifact beats a
# theoretical bytes-per-parameter estimate at the same nominal footprint.
ARTIFACT_REALISM_SCORES: dict[str, float] = {
    "real_gguf": 1.0,
    "real_quant_tag": 1.0,
    "native_dtype": 0.75,
    "theoretical": 0.4,
    "unknown": 0.6,
}

# Tags that confirm a real quantised artifact exists in the repository.
REAL_QUANT_TAGS: frozenset[str] = frozenset(
    {
        "bnb-4bit",
        "bnb-8bit",
        "gptq",
        "awq",
        "compressed-tensors",
        "int4",
        "4-bit",
        "8-bit",
    }
)

CONFIDENCE_SCORE: dict[EstimationConfidence, float] = {
    EstimationConfidence.HIGH: 1.0,
    EstimationConfidence.MEDIUM: 0.7,
    EstimationConfidence.LOW: 0.4,
    EstimationConfidence.UNKNOWN: 0.15,
}

# Applied to the whole composite score, on top of the metadata_quality weight.
#
# Without this, a model we could barely measure competes on equal terms with one
# we measured properly: a tiny repository with no license, no declared languages
# and half a config.json scores well on hardware fit precisely *because* so
# little is known about it. Scaling the total keeps an uncertain answer from
# outranking a well-understood one, which is the whole point of an explainable
# recommender.
CONFIDENCE_MULTIPLIER: dict[EstimationConfidence, float] = {
    EstimationConfidence.HIGH: 1.0,
    EstimationConfidence.MEDIUM: 0.92,
    EstimationConfidence.LOW: 0.78,
    EstimationConfidence.UNKNOWN: 0.55,
}

# A model may not be recommended as the primary pick below this status.
WORST_PRIMARY_STATUS = CompatibilityStatus.OFFLOADING_REQUIRED

# A known placement result is materially different from an incomplete memory
# estimate. Both can remain useful recommendations, but the latter must not
# displace a configuration whose viability has actually been established.
CONFIRMED_MEMORY_STATUSES: frozenset[CompatibilityStatus] = frozenset(
    {
        CompatibilityStatus.COMFORTABLE,
        CompatibilityStatus.COMPATIBLE,
        CompatibilityStatus.TIGHT,
        CompatibilityStatus.OFFLOADING_REQUIRED,
    }
)


def has_confirmed_memory_compatibility(status: CompatibilityStatus) -> bool:
    """Whether ``status`` establishes a concrete, non-insufficient placement."""
    return status in CONFIRMED_MEMORY_STATUSES


# --------------------------------------------------------------------------
# Licensing.
#
# This is a conservative lookup, not legal advice: it answers "is this license
# widely understood to permit commercial use?" and defaults to `unknown`
# whenever it is not certain.
# --------------------------------------------------------------------------
LICENSE_SCORE: dict[licenses.LicenseCategory, float] = {
    licenses.LicenseCategory.COMMERCIAL_ALLOWED: 1.0,
    licenses.LicenseCategory.UNKNOWN: 0.45,
    licenses.LicenseCategory.COMMERCIAL_RESTRICTED: 0.1,
}


# --------------------------------------------------------------------------
# Popularity. Downloads span many orders of magnitude, so the raw number is
# log-compressed and then normalised across the candidate set. Combined with a
# 5 % weight this keeps popularity a tie-breaker rather than a ranking.
# --------------------------------------------------------------------------
POPULARITY_LIKES_WEIGHT = 0.3


# --------------------------------------------------------------------------
# Predicted generation speed on the CPU (docs/TFG/preregistre-velocitat-cpu.md).
#
# The prediction is only made inside the scope it was validated in: dense GGUF
# models of 1 GB or more, Q4_K to Q8_0, on the CPU alone. The machine's bandwidth
# comes from a llama-bench run of the calibration model on that same machine.
# --------------------------------------------------------------------------
CPU_SPEED_CALIBRATION_REPO = "bartowski/SmolLM2-1.7B-Instruct-GGUF"
CPU_SPEED_CALIBRATION_QUANTIZATION = "Q8_0"
CPU_SPEED_MIN_FILE_BYTES = 1_000_000_000
CPU_SPEED_QUANTIZATIONS: frozenset[str] = frozenset(
    {"Q4_K_S", "Q4_K_M", "Q5_K_S", "Q5_K_M", "Q6_K", "Q8_0"}
)
# Silent reading runs at about 240 words per minute (Brysbaert, 2019): some 4 words,
# or 5 tokens, per second. A chat that generates slower makes the reader wait.
READING_SPEED_TOKENS_PER_SECOND = 5.0


# --------------------------------------------------------------------------
# Experimental policies of docs/TFG/preregistre-ordenacio.md, off unless the
# campaign sets the variable: P1 drops the model-size tie-break in Balanced,
# P3 adds a code-first coverage slot to the preselection for coding.
# --------------------------------------------------------------------------
EXPERIMENTAL_RANKING_ENV = "JAULL_EXPERIMENTAL_RANKING"
EXPERIMENTAL_RANKING_POLICIES: frozenset[str] = frozenset({"p1", "p3"})


def experimental_ranking() -> str | None:
    """The experimental policy the environment asks for, or ``None`` for the current one."""
    value = os.environ.get(EXPERIMENTAL_RANKING_ENV, "").strip().lower()
    if not value:
        return None
    if value not in EXPERIMENTAL_RANKING_POLICIES:
        raise ValueError(
            f"{EXPERIMENTAL_RANKING_ENV}={value!r}: expected one of "
            f"{sorted(EXPERIMENTAL_RANKING_POLICIES)}"
        )
    return value


__all__ = [
    "ARTIFACT_REALISM_SCORES",
    "BASE_WEIGHTS",
    "CONFIDENCE_SCORE",
    "CONFIRMED_MEMORY_STATUSES",
    "CPU_SPEED_CALIBRATION_QUANTIZATION",
    "CPU_SPEED_CALIBRATION_REPO",
    "CPU_SPEED_MIN_FILE_BYTES",
    "CPU_SPEED_QUANTIZATIONS",
    "EXPERIMENTAL_RANKING_ENV",
    "EXPERIMENTAL_RANKING_POLICIES",
    "LICENSE_SCORE",
    "POPULARITY_LIKES_WEIGHT",
    "PRIORITY_MODIFIERS",
    "READING_SPEED_TOKENS_PER_SECOND",
    "REAL_QUANT_TAGS",
    "WORST_PRIMARY_STATUS",
    "experimental_ranking",
    "has_confirmed_memory_compatibility",
]
