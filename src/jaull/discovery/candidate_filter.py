"""Preliminary filtering of search results, before any expensive inspection.

Two rules shape this module:

* Reject only what is genuinely unusable — private repos, the wrong modality, a
  license that contradicts a hard requirement.
* Never reject a model merely for having thin metadata. Incomplete cards are the
  norm on the Hub; those candidates continue with a recorded penalty and a lower
  confidence instead of disappearing.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import Any

from jaull.domain import licenses
from jaull.domain.candidates import ModelCandidate
from jaull.domain.drafters import DRAFTER_HUB_TAGS
from jaull.domain.enums import RepositoryType
from jaull.domain.estimation import (
    EstimationConfidence,
    HardwareFitMode,
    HardwareFitPlacementMethod,
)
from jaull.domain.hardware import (
    AcceleratorType,
    BackendAvailability,
    ComputeBackend,
    HardwareProfile,
    planning_accelerator_memory_bytes,
)
from jaull.domain.policies import TEXT_GENERATION_PIPELINE
from jaull.domain.requirements import RecommendationPriority, UseCase, UserRequirements
from jaull.domain.runtime_support import (
    QUANTIZED_TRANSFORMERS_BACKENDS,
    available_compute_backends,
)
from jaull.estimator import policies as estimator_policies

# Tags that mean "this is not a plain text-generation model". This commit only
# supports text, so these are rejections rather than penalties.
_MULTIMODAL_TAGS: frozenset[str] = frozenset(
    {
        "image-to-text",
        "text-to-image",
        "text-to-speech",
        "text-to-video",
        "automatic-speech-recognition",
        "audio-classification",
        "image-classification",
        "visual-question-answering",
        "image-text-to-text",
        "video-text-to-text",
        "multimodal",
        "vision",
    }
)

# Of those, the tags of a vision-language model: it reads images but its output is text. In GGUF
# the language model and the vision projector (`mmproj`) are separate files, and llama.cpp loads
# only the former for text use, so such a repository is a plain text model for this version.
# `text-to-image`, speech and classification tags are never text models.
_VISION_LANGUAGE_TAGS: frozenset[str] = frozenset({"image-text-to-text", "video-text-to-text"})

_VISION_LANGUAGE_GGUF_NOTE = (
    "Vision-language model in GGUF: only its text part is sized and run; "
    "the vision projector is a separate file."
)

# An adapter needs a base model to mean anything; without one there is nothing
# to estimate.
_ADAPTER_TAGS: frozenset[str] = frozenset({"peft", "lora", "adapter", "adapter-transformers"})

_GIB = 1024**3

# Cheap bytes-per-parameter assumptions for shortlist ordering only. They are
# deliberately separate from final MemoryEstimate results: the shortlist only
# decides which repos are worth inspecting, then the estimator reads real
# artifacts/configs and replaces these hints.
_COARSE_BYTES_PER_PARAM: dict[str, float] = {
    "q2": 0.35,
    "q3": 0.45,
    "q4": 0.60,
    "q5": 0.72,
    "q6": 0.86,
    "q8": 1.05,
    "int4": 0.60,
    "awq": 0.60,
    "gptq": 0.60,
    "int8": 1.05,
    "float16": 2.0,
    "bfloat16": 2.0,
}

_COARSE_DEFAULT_QUANTIZATION = estimator_policies.DEFAULT_GGUF_QUANTIZATION.lower()
_COARSE_DEFAULT_BYTES_PER_PARAM = _COARSE_BYTES_PER_PARAM["q4"]
_MIN_GPU_OFFLOAD_WEIGHT_FRACTION = 0.10
_MAX_TOO_LARGE_FALLBACKS = 2
_CUDA_ONLY_QUANTIZATIONS = frozenset({"awq", "gptq"})
_PACKED_FORMAT_TAGS = frozenset({"awq", "gptq", "compressed-tensors"})
# Shortlist scores are sums of the same terms, so candidates that are equally good have
# equal scores; the epsilon only absorbs floating-point noise. Only inside such a tie may
# the family-diversity preference decide, never to overrule a better score.
_SCORE_TIE_EPSILON = 1e-9
# Exploration may look beyond popularity, but not across an arbitrary evidence gap.
# Quality gates on downloads alone; other priorities retain the full relevance score.
_MAX_EXPLORATION_SCORE_GAP = math.log(100)

_QUANT_RE = re.compile(r"(?<![a-z0-9])q([2-8])(?:_k(?:_[ms])?|_0)?(?![a-z0-9])")

_SCALE_BUCKETS: tuple[tuple[float, str], ...] = (
    (1.0, "tiny"),
    (4.0, "small"),
    (14.0, "medium"),
    (32.0, "large"),
)

# Sizes above this are not "small": the lower bound of the scale query and of the shortlist's
# small/larger split.
LARGER_THAN_SMALL_BILLIONS = _SCALE_BUCKETS[1][0]
# On constrained machines, 1.5B and 3B must not compete for one coverage slot.
_SMALL_MODEL_COVERAGE_SPLIT_BILLIONS = 2.0


def needs_small_model_coverage(max_billions: float | None) -> bool:
    """Keep small alternatives when the coarse budget reaches at most the medium class.

    This controls discovery coverage, not final ranking or memory feasibility.
    Machines reaching the large class retain their existing inspection policy.
    """
    return max_billions is not None and 0 < max_billions <= _SCALE_BUCKETS[2][0]


def size_bands(max_billions: float) -> list[tuple[float, float]]:
    """Bounded size buckets, including small alternatives on constrained machines.

    Larger machines keep the existing bands above 4B. Smaller ones also search
    the tiny/small classes so popular 7B repositories cannot fill every page.
    """
    if max_billions <= 0:
        return []
    cover_small = needs_small_model_coverage(max_billions)
    lower = 0.0 if cover_small else LARGER_THAN_SMALL_BILLIONS
    upper_bounds = [upper for upper, _ in _SCALE_BUCKETS]
    if cover_small:
        upper_bounds.append(_SMALL_MODEL_COVERAGE_SPLIT_BILLIONS)
    inner = (
        upper for upper in sorted(upper_bounds)
        if lower < upper < max_billions
    )
    edges = [lower, *inner, max_billions]
    return [(low, high) for low, high in pairwise(edges) if high > low]


_FIT_BONUS: dict[HardwareFitMode | None, float] = {
    HardwareFitMode.GPU_RESIDENT: 4.0,
    HardwareFitMode.GPU_OFFLOAD: 3.0,
    HardwareFitMode.CPU_RAM: 1.5,
    None: 0.0,
    HardwareFitMode.TOO_LARGE: -9.0,
}


@dataclass
class FilterOutcome:
    """What survived, and why the rest did not."""

    kept: list[ModelCandidate] = field(default_factory=list)
    rejected: list[tuple[str, str]] = field(default_factory=list)

    def reject(self, repo_id: str, reason: str) -> None:
        self.rejected.append((repo_id, reason))


@dataclass(frozen=True)
class CoarsePlacementHint:
    """Shortlist-only placement hint derived without deep inspection."""

    mode: HardwareFitMode | None
    placement_method: HardwareFitPlacementMethod
    confidence: EstimationConfidence
    estimated_weight_bytes: int | None = None
    estimated_total_bytes: int | None = None
    gpu_required_bytes: int | None = None
    ram_required_bytes: int | None = None
    gpu_weight_bytes: int = 0
    ram_weight_bytes: int = 0
    quantization_hint: str | None = None
    reason: str = ""


def deduplicate(candidates: list[ModelCandidate]) -> list[ModelCandidate]:
    """Collapse repeated sightings of a repo, preserving first-seen order.

    A repository showing up in several queries is a signal, not a reason to
    inspect it twice — the merged candidate keeps every query label.
    """
    merged: dict[str, ModelCandidate] = {}
    order: list[str] = []
    for candidate in candidates:
        if not candidate.repo_id:
            continue
        existing = merged.get(candidate.repo_id)
        if existing is None:
            merged[candidate.repo_id] = candidate
            order.append(candidate.repo_id)
        else:
            merged[candidate.repo_id] = existing.merged_with(candidate)
    return [merged[repo_id] for repo_id in order]


_QUANTIZED_BASE_PREFIX = "base_model:quantized:"


@dataclass(frozen=True)
class Reuploads:
    """GGUF candidates merged by base model, and the copies set aside for each one kept."""

    kept: list[ModelCandidate]
    # Keyed by the casefolded repository of the kept copy; most downloaded first.
    alternatives: dict[str, list[ModelCandidate]]


def collapse_quantized_reuploads(candidates: list[ModelCandidate]) -> Reuploads:
    """Keep one GGUF candidate for each model that several repositories merely re-quantize.

    The Hub marks a quantization of ``X`` with a ``base_model:quantized:X`` tag, so ten GGUF
    repositories of the same model share one value. Search pages are short and sorted by
    downloads, and these copies filled them. The most downloaded copy stays, at its own place in
    the order, and takes the inspection slot. The others are not discarded: sharing a base does
    not mean sharing quantizations, so they are returned as ``alternatives`` to be inspected if
    the kept copy has nothing that fits. Only that tag merges candidates: a fine-tune (it
    quantizes another repository, or carries ``base_model:finetune:``), a merge or an unrelated
    model keeps its own slot.
    """
    best: dict[str, ModelCandidate] = {}
    for candidate in candidates:
        base = _quantized_base(candidate)
        if base is None:
            continue
        current = best.get(base)
        if current is None or _more_popular(candidate, current):
            best[base] = candidate
    kept = [
        candidate
        for candidate in candidates
        if (base := _quantized_base(candidate)) is None or best[base] is candidate
    ]
    alternatives: dict[str, list[ModelCandidate]] = {}
    for candidate in candidates:
        base = _quantized_base(candidate)
        if base is not None and best[base] is not candidate:
            alternatives.setdefault(best[base].repo_id.casefold(), []).append(candidate)
    for siblings in alternatives.values():
        siblings.sort(key=lambda item: (-item.downloads, -item.likes, item.repo_id))
    return Reuploads(kept=kept, alternatives=alternatives)


def _quantized_base(candidate: ModelCandidate) -> str | None:
    """The base repository of a GGUF re-upload, from its `base_model:quantized:` tag.

    Only GGUF copies merge with each other: an AWQ, FP8 or MLX build of the same base is another
    artifact, often one this machine cannot run, and must not hide the GGUF repository.
    """
    if "gguf" not in {tag.lower() for tag in candidate.tags}:
        return None
    for tag in candidate.tags:
        if tag.lower().startswith(_QUANTIZED_BASE_PREFIX):
            return tag[len(_QUANTIZED_BASE_PREFIX):].lower()
    return None


def _more_popular(candidate: ModelCandidate, other: ModelCandidate) -> bool:
    return (candidate.downloads, candidate.likes, other.repo_id) > (
        other.downloads, other.likes, candidate.repo_id,
    )


def filter_candidates(
    candidates: list[ModelCandidate], requirements: UserRequirements
) -> FilterOutcome:
    """Apply the preliminary rules, returning survivors and rejection reasons."""
    outcome = FilterOutcome()

    for candidate in candidates:
        rejection = _rejection_reason(candidate, requirements)
        if rejection is not None:
            outcome.reject(candidate.repo_id, rejection)
            continue
        outcome.kept.append(_apply_penalties(candidate))

    return outcome


def _rejection_reason(
    candidate: ModelCandidate, requirements: UserRequirements
) -> str | None:
    if candidate.private:
        return "Repository is private."
    if candidate.gated:
        return "Repository is gated and cannot be inspected without access."

    if candidate.repository_type is RepositoryType.ADAPTER:
        return "Repository is an adapter, not a standalone model."

    tags = {tag.lower() for tag in candidate.tags}

    if tags & DRAFTER_HUB_TAGS:
        return "Repository declares a draft model; it requires a separate target model."

    if (candidate.library_name or "").casefold() in {"diffusers", "diffusion-single-file"} or (
        tags & {"diffusers", "diffusion-single-file"}
    ):
        return "Repository declares a diffusion library; this version only recommends text models."

    text_use_of_vision_model = _is_vision_language_gguf(candidate)

    if tags & _MULTIMODAL_TAGS and not text_use_of_vision_model:
        return "Model is multimodal; this version only recommends text models."

    pipeline = candidate.pipeline_tag
    if pipeline and pipeline != TEXT_GENERATION_PIPELINE and not text_use_of_vision_model:
        return f"Pipeline {pipeline!r} is not text generation."

    if tags & _ADAPTER_TAGS and not candidate.base_model_repo_id:
        return "Adapter without a resolvable base model."
    # Inspection rejects every adapter, base model or not, so one that declares
    # its relation here would only spend a deep-inspection slot to be rejected.
    # This Hub tag states the relation itself; a bare `lora`/`peft` tag does not,
    # since a merged fine-tune can carry those and still be a complete model.
    if any(tag.startswith("base_model:adapter:") for tag in tags):
        return "Repository is an adapter, not a standalone model."

    if requirements.commercial_use_required:
        category = licenses.classify_license(candidate.license)
        if category is licenses.LicenseCategory.COMMERCIAL_RESTRICTED:
            return (
                f"License {candidate.license!r} is not generally suitable for "
                "commercial use."
            )

    return None


def _apply_penalties(candidate: ModelCandidate) -> ModelCandidate:
    """Keep the candidate but record what makes it less trustworthy."""
    penalties = list(candidate.penalties)
    confidence = candidate.metadata_confidence

    if not candidate.license:
        penalties.append("No license declared in the model card.")
        confidence = _lower(confidence)
    # Undeclared languages are not a penalty: most cards omit the field, so it says nothing about
    # the model. They stay "unknown" in the language fit, the requirement check and the
    # explanation, which is where a requested language is reported as not confirmed.
    if candidate.pipeline_tag is None:
        # A warning, not a loss of confidence: the pipeline tag names the task, which the
        # suitability already weighs (the task match loses its pipeline bonus). It does not say
        # anything about the format or the runtime, which the inspection confirms.
        penalties.append("No pipeline tag declared; task match is inferred from tags.")
    if _is_vision_language_gguf(candidate):
        # A reservation to show, not a loss of confidence: the sizing is of the text part.
        penalties.append(_VISION_LANGUAGE_GGUF_NOTE)

    if not penalties:
        return candidate
    return candidate.model_copy(
        update={"penalties": penalties, "metadata_confidence": confidence}
    )


# Parameter counts are conventionally encoded in the repository name
# ("Qwen2.5-Coder-7B-Instruct"). Matched case-insensitively on a word boundary
# so "7B" is found but "B7" or a bare "7" is not.
_PARAM_COUNT_RE = re.compile(r"(?<![A-Za-z0-9.])(\d+(?:\.\d+)?)\s*[bB](?![a-zA-Z])")


def parameter_count_hint(repo_id: str) -> float | None:
    """Best-effort parameter count in billions, read from the repository name.

    A naming *heuristic*, used only to decide which candidates are worth
    inspecting. It never reaches a reported figure: once a candidate is
    inspected, every number comes from real file sizes and configuration
    metadata. Returns ``None`` when the name says nothing.
    """
    matches = _PARAM_COUNT_RE.findall(repo_id)
    if not matches:
        return None
    try:
        # Largest match wins: "Qwen3-Coder-30B-A3B" is a 30B model.
        return max(float(value) for value in matches)
    except ValueError:  # pragma: no cover - regex already constrains the shape
        return None


def shortlist(
    candidates: list[ModelCandidate],
    requirements: UserRequirements,
    limit: int,
    budget_bytes: int | None = None,
    *,
    hardware: HardwareProfile | None = None,
    targets_other_task: Callable[[ModelCandidate], bool] | None = None,
    audit: dict[str, Any] | None = None,
    reach_slots: int = 0,
) -> list[ModelCandidate]:
    """Choose which candidates are worth the cost of deep inspection.

    Deep inspection is the expensive stage, so the budget has to go to the most
    plausible repositories. This is a *cheap* pre-ranking over search metadata
    only — the real, hardware-aware ranking happens later and can still demote
    anything selected here.

    Popularity carries real weight at this stage, and deliberately so: it is the
    only pre-inspection signal separating a maintained release from a
    19-download experiment. It stays a secondary signal in the final ranking,
    where hardware fit dominates.

    When ``budget_bytes`` is known, models whose name implies they cannot
    possibly fit are pushed down. Without this the whole inspection budget goes
    to the most-downloaded 30B repositories on a machine that can only run a
    3B one, and the run returns almost nothing.

    ``reach_slots`` bounds how many of the exploration slots may go to a larger model that fits
    only at the lowest quantization of the priority's ladder (see ``reach_billions``). It does
    nothing without ``hardware``.
    """
    if hardware is not None:
        return _hardware_aware_shortlist(
            candidates, requirements, limit, hardware, targets_other_task, audit, reach_slots,
        )

    preferred = requirements.preferred_formats[:1]
    budget_gib = budget_bytes / 1024**3 if budget_bytes else None

    def key(candidate: ModelCandidate) -> tuple[float, str]:
        score = _cheap_desirability(candidate, preferred)
        score += _size_bonus(candidate, budget_gib)
        return (-score, candidate.repo_id)

    return sorted(candidates, key=key)[:limit]


def coarse_placement_hint(
    candidate: ModelCandidate,
    requirements: UserRequirements,
    hardware: HardwareProfile,
    *,
    quantization: str | None = None,
) -> CoarsePlacementHint:
    """Estimate a candidate's coarse execution envelope without inspecting it.

    This is intentionally less precise than ``MemoryEstimate``. It uses only
    search metadata already present on ``ModelCandidate`` plus physical memory
    capacity from the hardware scan, so it cannot increase Hub calls or turn the
    shortlist into deep inspection of every candidate.

    ``quantization`` replaces the one the repository name implies, to ask what the same model
    would need at another precision (the reach stage asks it for the ladder's last rung).
    """
    billions = parameter_count_hint(candidate.repo_id)
    if billions is None:
        return CoarsePlacementHint(
            mode=None,
            placement_method=HardwareFitPlacementMethod.NONE,
            confidence=EstimationConfidence.UNKNOWN,
            reason="No parameter-count hint is available before inspection.",
        )

    quantization = quantization or _quantization_hint(candidate)
    bytes_per_param = _bytes_per_parameter_hint(quantization)
    weights = max(1, int(billions * 1_000_000_000 * bytes_per_param))
    kv_cache = _coarse_kv_cache_bytes(billions, requirements)
    overhead = _coarse_overhead_bytes(weights)
    ram_total = hardware.memory.total_bytes
    vram_total = _candidate_vram_bytes(candidate, hardware)
    unified = _has_unified_memory(hardware)

    cpu_total = _with_safety_margin(weights + kv_cache + overhead)
    if (
        quantization in _CUDA_ONLY_QUANTIZATIONS
        and not _is_gguf_candidate(candidate)
        and ComputeBackend.CUDA not in available_compute_backends(hardware)
    ):
        # Fitting in memory is not being able to run: Jaull's AWQ/GPTQ loader needs CUDA,
        # on any placement.
        return CoarsePlacementHint(
            mode=HardwareFitMode.TOO_LARGE,
            placement_method=HardwareFitPlacementMethod.NONE,
            confidence=EstimationConfidence.LOW,
            estimated_weight_bytes=weights,
            estimated_total_bytes=cpu_total,
            quantization_hint=quantization,
            reason="AWQ/GPTQ loading requires an available CUDA backend.",
        )
    if vram_total is None or unified:
        if cpu_total <= ram_total:
            return CoarsePlacementHint(
                mode=HardwareFitMode.CPU_RAM,
                placement_method=HardwareFitPlacementMethod.ESTIMATED_BYTES,
                confidence=EstimationConfidence.LOW,
                estimated_weight_bytes=weights,
                estimated_total_bytes=cpu_total,
                ram_required_bytes=cpu_total,
                ram_weight_bytes=weights,
                quantization_hint=quantization,
                reason="Coarse estimate fits system memory.",
            )
        return CoarsePlacementHint(
            mode=HardwareFitMode.TOO_LARGE,
            placement_method=HardwareFitPlacementMethod.NONE,
            confidence=EstimationConfidence.LOW,
            estimated_weight_bytes=weights,
            estimated_total_bytes=cpu_total,
            ram_required_bytes=cpu_total,
            ram_weight_bytes=weights,
            quantization_hint=quantization,
            reason="Coarse estimate exceeds system memory.",
        )

    reserve = estimator_policies.DEVICE_RESERVE_DEFAULT_BYTES
    resident_gpu_required = _with_safety_margin(weights + kv_cache + overhead + reserve)
    if resident_gpu_required <= vram_total:
        return CoarsePlacementHint(
            mode=HardwareFitMode.GPU_RESIDENT,
            placement_method=HardwareFitPlacementMethod.ESTIMATED_BYTES,
            confidence=EstimationConfidence.LOW,
            estimated_weight_bytes=weights,
            estimated_total_bytes=resident_gpu_required,
            gpu_required_bytes=resident_gpu_required,
            gpu_weight_bytes=weights,
            quantization_hint=quantization,
            reason="Coarse estimate fits fully in GPU memory.",
        )

    offload = _coarse_offload_hint(weights, kv_cache, overhead, vram_total, ram_total)
    if offload is not None:
        return replace(offload, quantization_hint=quantization)

    if cpu_total <= ram_total:
        return CoarsePlacementHint(
            mode=HardwareFitMode.CPU_RAM,
            placement_method=HardwareFitPlacementMethod.ESTIMATED_BYTES,
            confidence=EstimationConfidence.LOW,
            estimated_weight_bytes=weights,
            estimated_total_bytes=cpu_total,
            ram_required_bytes=cpu_total,
            ram_weight_bytes=weights,
            quantization_hint=quantization,
            reason="Coarse GPU placement is not viable, but CPU RAM is plausible.",
        )

    return CoarsePlacementHint(
        mode=HardwareFitMode.TOO_LARGE,
        placement_method=HardwareFitPlacementMethod.NONE,
        confidence=EstimationConfidence.LOW,
        estimated_weight_bytes=weights,
        estimated_total_bytes=cpu_total,
        gpu_required_bytes=resident_gpu_required,
        ram_required_bytes=cpu_total,
        ram_weight_bytes=weights,
        quantization_hint=quantization,
        reason="No coarse GPU or CPU placement fits the planning budget.",
    )


def _hardware_aware_shortlist(
    candidates: list[ModelCandidate],
    requirements: UserRequirements,
    limit: int,
    hardware: HardwareProfile,
    targets_other_task: Callable[[ModelCandidate], bool] | None = None,
    audit: dict[str, Any] | None = None,
    reach_slots: int = 0,
) -> list[ModelCandidate]:
    if audit is not None:
        audit.clear()
        audit.update(
            version=1, limit=limit, candidates={}, steps=[],
            hardware=hardware.model_dump(mode="json"),
            requirements=requirements.model_dump(mode="json"),
        )
    if limit <= 0:
        return []

    preferred = requirements.preferred_formats[:1]
    entries: list[_ShortlistEntry] = []
    for candidate in candidates:
        hint = coarse_placement_hint(candidate, requirements, hardware)
        entries.append(
            _ShortlistEntry(
                candidate=candidate,
                hint=hint,
                score=_cheap_desirability(candidate, preferred) + _FIT_BONUS[hint.mode],
                other_task=bool(targets_other_task and targets_other_task(candidate)),
            )
        )
    entries.sort(key=lambda entry: (entry.other_task, -entry.score, entry.candidate.repo_id))
    if audit is not None:
        audit["candidates"] = {
            entry.candidate.repo_id: {
                "input": entry.candidate.model_dump(mode="json"),
                "other_task": entry.other_task,
                "text_execution_signal": _has_text_execution_signal(entry.candidate),
                "parameter_billions_hint": parameter_count_hint(entry.candidate.repo_id),
                "family_key": _family_key(entry.candidate),
                "placement": {
                    "mode": entry.hint.mode.value if entry.hint.mode else "unknown",
                    "reason": entry.hint.reason,
                    "quantization_hint": entry.hint.quantization_hint,
                },
                "score_components": _cheap_desirability_components(entry.candidate, preferred),
                "fit_bonus": _FIT_BONUS[entry.hint.mode],
                "score": entry.score,
            }
            for entry in entries
        }

    def record_pick(entry: _ShortlistEntry, stage: str, **details: Any) -> None:
        if audit is not None:
            audit["steps"].append({
                "position": len(selected), "repo_id": entry.candidate.repo_id,
                "stage": stage, **details,
            })
    too_large_entries = [
        entry for entry in entries if entry.hint.mode is HardwareFitMode.TOO_LARGE
    ]
    plausible_entries = [
        entry for entry in entries if entry.hint.mode is not HardwareFitMode.TOO_LARGE
    ]

    selected: list[_ShortlistEntry] = []
    selected_redundancy: set[tuple[str, str, HardwareFitMode | None]] = set()
    selected_families: set[str] = set()
    selected_versions: set[tuple[str, float | None]] = set()

    cover_small = needs_small_model_coverage(largest_fitting_billions(hardware, requirements))
    buckets = _group_shortlist_buckets(plausible_entries, hardware, cover_small=cover_small)
    for bucket in buckets:
        bucket.sort(key=lambda entry: (entry.other_task, -entry.score, entry.candidate.repo_id))
    if cover_small:
        # Keep a larger candidate first even with a one-slot budget, then reserve
        # one slot per small class before filling the remaining budget as usual.
        buckets.sort(key=lambda bucket: (
            _mode_order(bucket[0].hint.mode, hardware), _is_small(bucket[0]),
        ))

    # Coverage: one candidate from each size class of the best placement class this machine
    # offers (what can use its accelerator, or system memory when it has none), plus one
    # whose size the name does not reveal. Going round every class repeatedly spent a
    # quarter of the budget on models far below the machine's capacity and on ones that
    # cannot use its accelerator at all.
    placed_classes = [
        _mode_order(bucket[0].hint.mode, hardware)
        for bucket in buckets
        if bucket and bucket[0].hint.mode is not None
    ]
    best_class = min(placed_classes, default=None)
    # D137: for coding, each size class's coverage slot goes to a candidate with a code signal
    # when the class has one. Generalists keep the relevance and exploration slots.
    code_first = requirements.use_case is UseCase.CODING
    if audit is not None and code_first:
        audit["code_first_coverage"] = True
    larger_in_best_class = any(
        bucket
        and bucket[0].hint.mode is not None
        and _mode_order(bucket[0].hint.mode, hardware) == best_class
        and not _is_small(bucket[0])
        for bucket in buckets
    )
    for bucket in buckets:
        if len(selected) >= limit:
            break
        if not bucket:
            continue
        mode = bucket[0].hint.mode
        if mode is None:
            # Explore unknown sizes only with a usable-format or declared text-task signal.
            bucket.sort(key=lambda entry: (
                not _has_text_execution_signal(entry.candidate),
                entry.other_task, -entry.score, entry.candidate.repo_id,
            ))
            if not _has_text_execution_signal(bucket[0].candidate):
                continue
        cover_offload = (
            requirements.priority is RecommendationPriority.QUALITY
            and mode is HardwareFitMode.GPU_OFFLOAD
            and best_class == 0
            and not _is_small(bucket[0])
        )
        if mode is not None and _mode_order(mode, hardware) != best_class and not cover_offload:
            continue
        if cover_offload and "gguf" in preferred:
            # Spend scarce offload coverage on the requested compact format,
            # not a more popular native checkpoint of the same size.
            bucket.sort(key=lambda entry: (
                entry.other_task, not _is_gguf_candidate(entry.candidate),
                -entry.score, entry.candidate.repo_id,
            ))
        if larger_in_best_class and not cover_small and _is_small(bucket[0]):
            continue
        # A code signal only chooses among the candidates that pass the bucket's earlier criteria
        # as well as its first does: task, text-execution signal, and format where preferred.
        gate_args = {"unknown_size": mode is None,
                     "gguf_first": cover_offload and "gguf" in preferred}
        first_gate = _coverage_gate(bucket[0], **gate_args)
        coded = [
            entry for entry in bucket
            if _has_code_signal(entry.candidate)
            and _coverage_gate(entry, **gate_args) == first_gate
        ] if code_first else []
        if coded:
            # Choose among the code candidates only, by the usual rule, so that a better-scored
            # generalist cannot come back through the family tie-break.
            picked = _pop_bucket_candidate(coded, selected_redundancy, selected_families)
            if picked is not None:
                bucket.remove(picked)
        else:
            picked = _pop_bucket_candidate(bucket, selected_redundancy, selected_families)
        if picked is not None:
            selected_versions.add(_version_key(picked))
            _remember_selection(picked, selected, selected_redundancy, selected_families)
            record_pick(picked, "coverage")

    # Relevance: placement class first, with larger-than-small priority only on
    # larger machines; constrained machines keep both sizes competing for the
    # remaining slots. Then repositories that do not advertise another task
    # before those that do, and score within it, apart from the bounded exploration below.
    # A second version of a model already chosen (same family and size) waits behind the
    # other candidates of its group; it is reserve, not merged, and fills a slot only if the
    # budget is not used up.
    remaining = [entry for bucket in buckets for entry in bucket]
    # Quality needs comparisons across actual sizes, not just one winner from
    # the broad 14-32B class. Keep this bounded and retain the relevance/fit gates.
    quality_scale_coverage = (
        requirements.priority is RecommendationPriority.QUALITY
    )
    exploration_left = limit // (2 if quality_scale_coverage else 4)
    if audit is not None:
        audit.update(
            cover_small=cover_small, best_placement_class=best_class,
            quality_scale_coverage=quality_scale_coverage,
            exploration_budget=exploration_left,
            max_exploration_score_gap=_MAX_EXPLORATION_SCORE_GAP,
            reach_slots=0 if quality_scale_coverage else max(0, reach_slots),
        )
    # Reach: a larger model that the coarse hint puts out of the accelerator at the default
    # precision, but that fits it whole at the lowest quantization the priority's ladder would
    # recommend. It takes an exploration slot, never a relevance one, and Quality needs none
    # because its exploration above already covers larger sizes.
    reach_left = 0 if quality_scale_coverage else max(0, reach_slots)
    floor = _ladder_floor(requirements)
    while remaining and len(selected) < limit:
        if reach_left and exploration_left:
            reached = _next_reach_entry(
                remaining, requirements, hardware, floor, selected_redundancy, selected_families,
            )
            if reached is not None:
                remaining.remove(reached)
                selected_versions.add(_version_key(reached))
                _remember_selection(reached, selected, selected_redundancy, selected_families)
                record_pick(reached, "reach", floor_quantization=floor, floor_mode="gpu_resident")
                reach_left -= 1
                exploration_left -= 1
                continue
            reach_left = 0
        remaining.sort(
            key=lambda entry: (
                _mode_order(entry.hint.mode, hardware),
                _is_small(entry) if not cover_small else False,
                entry.other_task,
                -entry.score,
                entry.candidate.repo_id,
            )
        )
        top = remaining[0]
        top_class = _mode_order(top.hint.mode, hardware)
        group = [
            entry
            for entry in remaining
            if _mode_order(entry.hint.mode, hardware) == top_class
            and (cover_small or _is_small(entry) == _is_small(top))
            and entry.other_task == top.other_task
        ]
        decision: dict[str, Any] = {}
        if audit is not None:
            decision = {
                "relevance_leader": top.candidate.repo_id,
                "relevance_group": [entry.candidate.repo_id for entry in group],
                "exploration_left": exploration_left,
                "selected_versions": sorted(selected_versions, key=str),
            }
        explored = False
        if exploration_left:
            exploration_group = group
            if quality_scale_coverage and top.hint.mode is HardwareFitMode.GPU_RESIDENT:
                # Coarse offload is not a measured rejection. Inspect plausible
                # accelerator alternatives before concluding small models are best.
                exploration_group = [entry for entry in remaining
                                     if entry.hint.mode in {
                                         HardwareFitMode.GPU_RESIDENT, HardwareFitMode.GPU_OFFLOAD,
                                     }
                                     and not _is_small(entry)
                                     and entry.other_task == top.other_task]
            def exploration_score(entry: _ShortlistEntry) -> float:
                if quality_scale_coverage:
                    # Likes and repeated query hits still order candidates, but must not
                    # turn the 100x download guard into a much stricter compound gate.
                    return math.log1p(max(0, entry.candidate.downloads))
                return entry.score - _FIT_BONUS[entry.hint.mode]

            exploration_floor = exploration_score(group[0]) - _MAX_EXPLORATION_SCORE_GAP
            novel = [entry for entry in exploration_group
                     if ((_version_key(entry) not in selected_versions)
                         if quality_scale_coverage
                         else (_redundancy_key(entry) not in selected_redundancy))
                     and exploration_score(entry) >= exploration_floor]
            if audit is not None:
                decision.update(
                    exploration_group=[entry.candidate.repo_id for entry in exploration_group],
                    exploration_score_axis="log_downloads" if quality_scale_coverage
                    else "desirability_without_fit_bonus",
                    exploration_reference=group[0].candidate.repo_id,
                    exploration_score_floor=exploration_floor,
                    eligible_novel_candidates=[entry.candidate.repo_id for entry in novel],
                )
            if novel:
                # Spread bounded Quality exploration across sizes before repeating one.
                selected_sizes = [
                    parameter_count_hint(entry.candidate.repo_id) for entry in selected
                ]
                if audit is not None and quality_scale_coverage:
                    decision["selected_size_billions"] = selected_sizes
                group = sorted(novel, key=lambda entry: (
                    selected_sizes.count(parameter_count_hint(entry.candidate.repo_id))
                    if quality_scale_coverage else 0,
                    -(parameter_count_hint(entry.candidate.repo_id) or 0)
                    if quality_scale_coverage
                    else -_scale_order(parameter_count_hint(entry.candidate.repo_id)),
                    -entry.score, entry.candidate.repo_id,
                ))
                exploration_left -= 1
                explored = True
        first = next(
            (entry for entry in group if _version_key(entry) not in selected_versions), group[0],
        )
        tied = [first] + [
            entry
            for entry in group
            if entry is not first and abs(entry.score - first.score) <= _SCORE_TIE_EPSILON
            and (not (quality_scale_coverage and explored)
                 or parameter_count_hint(entry.candidate.repo_id)
                 == parameter_count_hint(first.candidate.repo_id))
            and (_version_key(first) in selected_versions
                 or _version_key(entry) not in selected_versions)
        ]
        chosen = _pop_bucket_candidate(tied, selected_redundancy, selected_families)
        if chosen is None:
            break
        remaining.remove(chosen)
        selected_versions.add(_version_key(chosen))
        _remember_selection(chosen, selected, selected_redundancy, selected_families)
        record_pick(chosen, "exploration" if explored else "relevance", **decision)

    too_large_entries.sort(key=lambda entry: (-entry.score, entry.candidate.repo_id))
    too_large_budget = min(_MAX_TOO_LARGE_FALLBACKS, limit - len(selected))
    if selected:
        too_large_entries = too_large_entries[:too_large_budget]
    else:
        too_large_entries = too_large_entries[: min(limit, _MAX_TOO_LARGE_FALLBACKS)]
    for entry in too_large_entries:
        if len(selected) >= limit:
            break
        _remember_selection(entry, selected, selected_redundancy, selected_families)
        record_pick(entry, "too_large_fallback")

    return [entry.candidate for entry in selected[:limit]]


@dataclass(frozen=True)
class _ShortlistEntry:
    candidate: ModelCandidate
    hint: CoarsePlacementHint
    score: float
    # The repository advertises a different task than the use case (a coder for chat).
    other_task: bool = False


def _version_key(entry: _ShortlistEntry) -> tuple[str, float | None]:
    """Two repositories with the same key are versions of one model, not different options."""
    return (_family_key(entry.candidate), parameter_count_hint(entry.candidate.repo_id))


def _has_text_execution_signal(candidate: ModelCandidate) -> bool:
    return _is_gguf_candidate(candidate) or candidate.pipeline_tag == TEXT_GENERATION_PIPELINE


def _cheap_desirability(
    candidate: ModelCandidate, preferred_formats: list[str]
) -> float:
    return sum(_cheap_desirability_components(candidate, preferred_formats).values())


def _cheap_desirability_components(
    candidate: ModelCandidate, preferred_formats: list[str],
) -> dict[str, float]:
    tags = {tag.lower() for tag in candidate.tags}
    return {
        "downloads": math.log1p(max(0, candidate.downloads)),
        "likes": 0.5 * math.log1p(max(0, candidate.likes)),
        "preferred_format": 2.0 if preferred_formats and preferred_formats[0] in tags else 0.0,
        "query_coverage": 0.75 * (len(candidate.source_queries) - 1),
        "penalties": -0.5 * len(candidate.penalties),
    }


def _coarse_offload_hint(
    weights: int,
    kv_cache: int,
    overhead: int,
    vram_total: int,
    ram_total: int,
) -> CoarsePlacementHint | None:
    reserve = estimator_policies.DEVICE_RESERVE_DEFAULT_BYTES
    gpu_fixed = kv_cache + reserve
    if _with_safety_margin(gpu_fixed) >= vram_total:
        return None

    gpu_weight_bytes = _max_gpu_weight_bytes(weights, kv_cache, overhead, vram_total)
    ram_weight_bytes = weights - gpu_weight_bytes
    if (
        ram_weight_bytes <= 0
        or gpu_weight_bytes / weights < _MIN_GPU_OFFLOAD_WEIGHT_FRACTION
    ):
        return None

    gpu_overhead = _split_proportionally(overhead, gpu_weight_bytes, weights)
    ram_overhead = overhead - gpu_overhead
    gpu_required = _with_safety_margin(gpu_fixed + gpu_weight_bytes + gpu_overhead)
    ram_required = _with_safety_margin(ram_weight_bytes + ram_overhead)
    if gpu_required <= vram_total and ram_required <= ram_total:
        return CoarsePlacementHint(
            mode=HardwareFitMode.GPU_OFFLOAD,
            placement_method=HardwareFitPlacementMethod.ESTIMATED_BYTES,
            confidence=EstimationConfidence.LOW,
            estimated_weight_bytes=weights,
            estimated_total_bytes=gpu_required + ram_required,
            gpu_required_bytes=gpu_required,
            ram_required_bytes=ram_required,
            gpu_weight_bytes=gpu_weight_bytes,
            ram_weight_bytes=ram_weight_bytes,
            reason="Coarse byte placement fits GPU weights plus host spillover.",
        )
    return None


def _group_shortlist_buckets(
    entries: list[_ShortlistEntry], hardware: HardwareProfile, *, cover_small: bool = False,
) -> list[list[_ShortlistEntry]]:
    buckets: dict[tuple[int, int], list[_ShortlistEntry]] = {}
    for entry in entries:
        billions = parameter_count_hint(entry.candidate.repo_id)
        scale = _scale_order(billions)
        if cover_small:
            scale *= 2
            if (
                billions is not None
                and _SMALL_MODEL_COVERAGE_SPLIT_BILLIONS < billions <= LARGER_THAN_SMALL_BILLIONS
            ):
                scale += 1
        key = (
            _mode_order(entry.hint.mode, hardware),
            scale,
        )
        buckets.setdefault(key, []).append(entry)
    return [buckets[key] for key in sorted(buckets)]


_CODE_NAME_RE = re.compile(r"(?<![a-z])(?:code|coder|coding)(?![a-z])", re.IGNORECASE)


def _coverage_gate(
    entry: _ShortlistEntry, *, unknown_size: bool, gguf_first: bool,
) -> tuple[bool, bool, bool]:
    """The criteria a coverage bucket is sorted by before the score."""
    return (
        unknown_size and not _has_text_execution_signal(entry.candidate),
        entry.other_task,
        gguf_first and not _is_gguf_candidate(entry.candidate),
    )


def _has_code_signal(candidate: ModelCandidate) -> bool:
    """The Hub's `code` tag, or code/coder/coding as a word of the repository name."""
    return any(tag.lower() == "code" for tag in candidate.tags) or bool(
        _CODE_NAME_RE.search(candidate.repo_id.rsplit("/", maxsplit=1)[-1])
    )


def _pop_bucket_candidate(
    bucket: list[_ShortlistEntry],
    selected_redundancy: set[tuple[str, str, HardwareFitMode | None]],
    selected_families: set[str],
) -> _ShortlistEntry | None:
    """Take the best-scored entry; only among exact ties prefer one not yet represented.

    The bucket is sorted best first. Preferring an unseen family *over* a better score
    let a 39-download repository whose name started with a new word displace every
    official model of an already-picked family.
    """
    if not bucket:
        return None
    best = bucket[0].score
    tied = [
        index for index, entry in enumerate(bucket)
        if entry.score >= best - _SCORE_TIE_EPSILON and entry.other_task == bucket[0].other_task
    ]
    best_index = tied[0]
    for index in tied:
        entry = bucket[index]
        if (
            _redundancy_key(entry) not in selected_redundancy
            and _family_key(entry.candidate) not in selected_families
        ):
            best_index = index
            break
    else:
        for index in tied:
            if _redundancy_key(bucket[index]) not in selected_redundancy:
                best_index = index
                break
    return bucket.pop(best_index)


def _remember_selection(
    entry: _ShortlistEntry,
    selected: list[_ShortlistEntry],
    selected_redundancy: set[tuple[str, str, HardwareFitMode | None]],
    selected_families: set[str],
) -> None:
    selected.append(entry)
    selected_redundancy.add(_redundancy_key(entry))
    selected_families.add(_family_key(entry.candidate))


def _mode_order(mode: HardwareFitMode | None, hardware: HardwareProfile) -> int:
    if _planning_vram_bytes(hardware) is None or _has_unified_memory(hardware):
        order: dict[HardwareFitMode | None, int] = {
            HardwareFitMode.CPU_RAM: 0,
            None: 1,
            HardwareFitMode.GPU_RESIDENT: 2,
            HardwareFitMode.GPU_OFFLOAD: 3,
            HardwareFitMode.TOO_LARGE: 4,
        }
    else:
        order = {
            HardwareFitMode.GPU_RESIDENT: 0,
            HardwareFitMode.GPU_OFFLOAD: 1,
            HardwareFitMode.CPU_RAM: 2,
            None: 3,
            HardwareFitMode.TOO_LARGE: 4,
        }
    return order[mode]


def _is_small(entry: _ShortlistEntry) -> bool:
    return _scale_bucket(parameter_count_hint(entry.candidate.repo_id)) in {"tiny", "small"}


def _scale_order(billions: float | None) -> int:
    bucket = _scale_bucket(billions)
    order = {
        "tiny": 0,
        "small": 1,
        "medium": 2,
        "large": 3,
        "huge": 4,
        "unknown": 5,
    }
    return order[bucket]


def _redundancy_key(
    entry: _ShortlistEntry,
) -> tuple[str, str, HardwareFitMode | None]:
    return (
        _family_key(entry.candidate),
        _scale_bucket(parameter_count_hint(entry.candidate.repo_id)),
        entry.hint.mode,
    )


def _family_key(candidate: ModelCandidate) -> str:
    model_name = candidate.repo_id.rsplit("/", maxsplit=1)[-1].lower()
    normalized = re.sub(r"[-_.]+", " ", model_name)
    tokens = [
        token
        for token in normalized.split()
        if token
        and token
        not in {
            "instruct",
            "chat",
            "assistant",
            "gguf",
            "awq",
            "gptq",
            "safetensors",
            "model",
        }
        and parameter_count_hint(token) is None
        and not re.fullmatch(r"q[2-8](?:_k(?:_[ms])?|_0)?", token)
    ]
    return tokens[0] if tokens else candidate.repo_id.split("/", maxsplit=1)[0].lower()


def _scale_bucket(billions: float | None) -> str:
    if billions is None:
        return "unknown"
    for upper, label in _SCALE_BUCKETS:
        if billions <= upper:
            return label
    return "huge"


def _quantization_hint(candidate: ModelCandidate) -> str:
    # A repository with no hint is only a 4-bit file if it is GGUF; a Transformers
    # checkpoint is stored in half precision, three times the size.
    return _declared_quantization(candidate) or (
        _COARSE_DEFAULT_QUANTIZATION if _is_gguf_candidate(candidate) else "float16"
    )


def _declared_quantization(candidate: ModelCandidate) -> str | None:
    """The precision the repository says it holds, or ``None`` when it does not say."""
    # A GGUF repository can tag every precision it offers. Only its own name
    # identifies a single-precision build; generic repositories use the planning default.
    haystack = (candidate.repo_id if _is_gguf_candidate(candidate)
                else " ".join([candidate.repo_id, *candidate.tags])).lower()
    if "awq" in haystack:
        return "awq"
    if "gptq" in haystack:
        return "gptq"
    if "int8" in haystack or "8-bit" in haystack:
        return "int8"
    if "int4" in haystack or "4-bit" in haystack:
        return "int4"
    if "bfloat16" in haystack or "bf16" in haystack:
        return "bfloat16"
    if "float16" in haystack or "fp16" in haystack:
        return "float16"
    if match := _QUANT_RE.search(haystack):
        return f"q{match.group(1)}"
    return None


def _is_gguf_candidate(candidate: ModelCandidate) -> bool:
    """Whether the repository is a GGUF build, by its name or by a tag.

    A GGUF tag on a repository not named for it can be a stray: a checkpoint in a packed
    Transformers format (AWQ, GPTQ, compressed-tensors) that also tags "gguf" is that checkpoint,
    and Jaull's loader for it needs CUDA. The name settles the question when it says GGUF.
    """
    if "gguf" in candidate.repo_id.lower():
        return True
    tags = [tag.lower() for tag in candidate.tags]
    return any("gguf" in tag for tag in tags) and not _PACKED_FORMAT_TAGS.intersection(tags)


def _ladder_floor(requirements: UserRequirements) -> str:
    """The lowest quantization the priority's ladder would recommend, as a coarse-table key."""
    return estimator_policies.QUANTIZATION_LADDERS[requirements.priority][-1].lower()


def reach_billions(
    hardware: HardwareProfile, requirements: UserRequirements,
) -> float | None:
    """``largest_fitting_billions`` at the last rung of the priority's quantization ladder.

    The default ceiling assumes Q4, but the ladder goes down to Q3_K_M (Q2_K for Memory), so a
    model that fits only there would never be searched. This is the bound of one extra search
    band, not a replacement: the bands below keep the default ceiling, because the small-model
    coverage rules read it and would change on other machines.
    """
    return largest_fitting_billions(
        hardware, requirements, quantization=_ladder_floor(requirements),
    )


def _next_reach_entry(
    remaining: list[_ShortlistEntry],
    requirements: UserRequirements,
    hardware: HardwareProfile,
    floor: str,
    selected_redundancy: set[tuple[str, str, HardwareFitMode | None]],
    selected_families: set[str],
) -> _ShortlistEntry | None:
    """The best candidate that fits the accelerator whole at ``floor`` but not at its default.

    A repository that names its own quantization is that build (a Q4_K_M repository is not a
    Q3 one), and only GGUF files come in the precisions the ladder walks. Small models never
    need it.
    """
    eligible = [
        entry
        for entry in remaining
        if entry.hint.mode is HardwareFitMode.GPU_OFFLOAD
        and not entry.other_task
        and not _is_small(entry)
        and _is_gguf_candidate(entry.candidate)
        and _declared_quantization(entry.candidate) is None
        and _family_key(entry.candidate) not in selected_families
        and _redundancy_key(entry) not in selected_redundancy
        and coarse_placement_hint(
            entry.candidate, requirements, hardware, quantization=floor,
        ).mode is HardwareFitMode.GPU_RESIDENT
    ]
    if not eligible:
        return None
    return min(eligible, key=lambda entry: (-entry.score, entry.candidate.repo_id))


def _is_vision_language_gguf(candidate: ModelCandidate) -> bool:
    """A GGUF repository whose only multimodal signal is a vision-language one.

    Every multimodal tag it carries must be a vision-language tag, and its pipeline, when it
    declares one, must be text generation or a vision-language pipeline. Anything else
    (image generation, speech, classification) keeps being rejected, and so does a
    vision-language model in a format that needs its vision components to load.
    """
    if not _is_gguf_candidate(candidate):
        return False
    multimodal = {tag.lower() for tag in candidate.tags} & _MULTIMODAL_TAGS
    if not multimodal or not multimodal <= _VISION_LANGUAGE_TAGS:
        return False
    pipeline = candidate.pipeline_tag
    return (
        pipeline is None
        or pipeline == TEXT_GENERATION_PIPELINE
        or pipeline in _VISION_LANGUAGE_TAGS
    )


def _candidate_vram_bytes(candidate: ModelCandidate, hardware: HardwareProfile) -> int | None:
    """Largest capacity of one device exposing a backend this format can use.

    Never borrow memory from another device or add VRAM pools. Runtime installation
    is intentionally irrelevant here; this is a metadata-only preselection hint.
    """
    if _is_gguf_candidate(candidate):
        supported = {ComputeBackend.CUDA, ComputeBackend.HIP, ComputeBackend.VULKAN}
    elif _quantization_hint(candidate) in _CUDA_ONLY_QUANTIZATIONS:
        supported = {ComputeBackend.CUDA}
    else:
        supported = set(QUANTIZED_TRANSFORMERS_BACKENDS)
    capacities = [
        accelerator.dedicated_memory_bytes
        for accelerator in hardware.accelerators
        if accelerator.type is AcceleratorType.DEDICATED
        and not accelerator.shared_memory
        and accelerator.dedicated_memory_bytes is not None
        and accelerator.dedicated_memory_bytes > 0
        and any(
            backend.backend in supported
            and backend.availability is BackendAvailability.AVAILABLE
            and not backend.software_renderer
            for backend in accelerator.backends
        )
    ]
    # Preserve the legacy NVML-only contract, but explicit accelerator probe
    # results (including unavailable CUDA) take precedence over legacy snapshots.
    if not hardware.accelerators and ComputeBackend.CUDA in supported:
        capacities.extend(gpu.vram_total_bytes for gpu in hardware.gpus)
    return max(capacities, default=None)


def largest_fitting_billions(
    hardware: HardwareProfile, requirements: UserRequirements, *, quantization: str | None = None,
) -> float | None:
    """The largest parameter count for the resident search envelope.

    Uses the shortlist's own coarse assumptions (default quantization, KV cache,
    overhead, safety margin), using accelerator capacity or currently available
    CPU RAM, so it is as approximate as they are. ``None`` when no
    memory pool is known. ``quantization`` asks the same question at another precision.
    """
    # Search for usable resident choices now; total RAM remains an exploratory
    # envelope in coarse_placement_hint, not the basis for dropping small models.
    pool = _planning_vram_bytes(hardware) or hardware.memory.available_bytes
    if not pool:
        return None
    per_parameter = _bytes_per_parameter_hint(quantization or _COARSE_DEFAULT_QUANTIZATION)
    reserve = estimator_policies.DEVICE_RESERVE_DEFAULT_BYTES

    def needed(billions: float) -> int:
        weights = int(billions * 1e9 * per_parameter)
        return _with_safety_margin(
            _coarse_kv_cache_bytes(billions, requirements)
            + reserve
            + weights
            + _coarse_overhead_bytes(weights)
        )

    low, high = 0.0, 1000.0
    for _ in range(40):
        middle = (low + high) / 2
        if needed(middle) <= pool:
            low = middle
        else:
            high = middle
    return low


def _bytes_per_parameter_hint(quantization: str) -> float:
    if quantization.startswith("q") and len(quantization) >= 2:
        return _COARSE_BYTES_PER_PARAM.get(quantization[:2], _COARSE_DEFAULT_BYTES_PER_PARAM)
    return _COARSE_BYTES_PER_PARAM.get(quantization, _COARSE_DEFAULT_BYTES_PER_PARAM)


def _coarse_kv_cache_bytes(billions: float, requirements: UserRequirements) -> int:
    context_factor = max(1.0, requirements.desired_context / 4096)
    user_factor = max(1, requirements.concurrent_users)
    gib = max(0.15, billions * 0.035 * context_factor * user_factor)
    return int(gib * _GIB)


def _coarse_overhead_bytes(weights: int) -> int:
    return max(
        estimator_policies.OVERHEAD_MIN_BYTES,
        int(
            estimator_policies.OVERHEAD_BASE_BYTES
            + weights * estimator_policies.OVERHEAD_WEIGHT_FRACTION
        ),
    )


def _with_safety_margin(bytes_required: int) -> int:
    return math.ceil(
        bytes_required
        * (1 + estimator_policies.SAFETY_MARGIN_DEFAULT_PERCENT / 100)
    )


def _split_proportionally(total: int, part: int, whole: int) -> int:
    if whole <= 0:
        return 0
    return min(total, max(0, int(total * (part / whole))))


def _max_gpu_weight_bytes(
    weights: int,
    kv_cache: int,
    overhead: int,
    vram_total: int,
) -> int:
    low = 0
    high = weights
    reserve = estimator_policies.DEVICE_RESERVE_DEFAULT_BYTES
    while low < high:
        candidate = (low + high + 1) // 2
        gpu_overhead = _split_proportionally(overhead, candidate, weights)
        gpu_required = _with_safety_margin(kv_cache + reserve + candidate + gpu_overhead)
        if gpu_required <= vram_total:
            low = candidate
        else:
            high = candidate - 1
    return low


def _planning_vram_bytes(hardware: HardwareProfile) -> int | None:
    return planning_accelerator_memory_bytes(hardware)


def _has_unified_memory(hardware: HardwareProfile) -> bool:
    """One shared pool only when no dedicated device with known memory exists.

    A shared-memory iGPU beside a dedicated card does not make the machine a single
    pool; judging every candidate against system RAM would drop the models only the
    card can hold. Same rule as the Hardware Fit analyzer.
    """
    if _planning_vram_bytes(hardware) is not None:
        return False
    return any(accelerator.shared_memory for accelerator in hardware.accelerators)


def _size_bonus(candidate: ModelCandidate, budget_gib: float | None) -> float:
    """Reward names that suggest the model fits; penalise ones that cannot."""
    if budget_gib is None:
        return 0.0
    billions = parameter_count_hint(candidate.repo_id)
    if billions is None:
        return 0.0
    # ~0.6 GiB per billion parameters at 4-bit, the smallest quantization we
    # would realistically recommend. Anything above that cannot fit at all.
    smallest_plausible_gib = billions * 0.6
    if smallest_plausible_gib > budget_gib:
        return -6.0
    if smallest_plausible_gib > budget_gib * 0.7:
        return -1.5
    return 1.5


_CONFIDENCE_LADDER: tuple[EstimationConfidence, ...] = (
    EstimationConfidence.HIGH,
    EstimationConfidence.MEDIUM,
    EstimationConfidence.LOW,
    EstimationConfidence.UNKNOWN,
)


def _lower(confidence: EstimationConfidence) -> EstimationConfidence:
    index = _CONFIDENCE_LADDER.index(confidence)
    return _CONFIDENCE_LADDER[min(index + 1, len(_CONFIDENCE_LADDER) - 1)]


__all__ = [
    "CoarsePlacementHint",
    "FilterOutcome",
    "coarse_placement_hint",
    "deduplicate",
    "filter_candidates",
    "parameter_count_hint",
    "reach_billions",
    "shortlist",
]
