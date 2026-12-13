"""Export a completed guided run as JSON or Markdown.

The estimation section of the payload is delegated to
``jaull.reporting.estimation.estimate_to_json_dict`` so the estimate
serialisation stays defined in exactly one place. Nothing sensitive is
written: no token, no authorization header and no local filesystem path.

Schema 3 (from 2) is **not** backwards compatible for a strict reader, and the
break is deliberate:

* ``evaluated_candidates[].scores``, ``.requirement_penalty`` and
  ``.unmet_requirements`` are ``null`` for a candidate that failed inspection.
  They used to be ``0.0``/``1.0``/``[]`` — the model defaults — which a reader
  could not tell apart from a candidate that was genuinely scored at zero and
  met every requirement.
* ``recommendations[].ranking`` and ``.score_role`` are new. ``score`` and
  ``score_breakdown`` are unchanged and keep their meaning, but ``score_role``
  now states whether the composite ordered this run (no hardware, legacy
  ranker) or merely describes it (the usual plan-based path).

Nothing inside Jaull reads this payload back — ``reporting/writer.py`` only
writes it — so the break is confined to whatever consumes the exported file.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any, NamedTuple

from jaull.domain.estimation import CompatibilityStatus
from jaull.domain.hardware import gpu_label
from jaull.domain.licenses import LEGAL_DISCLAIMER
from jaull.domain.recommendation import AssessmentLevel
from jaull.domain.requirements import RecommendationPriority, UseCase
from jaull.recommendation.diversity import diversify_ranked_plans, tie_key_for
from jaull.recommendation.engine_v2 import (
    CAPABILITY_FIRST_PRIORITIES,
    RankedPlan,
    ranking_criteria,
)
from jaull.recommendation.local_evidence import cpu_speed_predictable
from jaull.recommendation.models import ModelRecommendation
from jaull.recommendation.selection import weak_plans_last
from jaull.recommendation.shadow import POLICY_VERSION, apply_active_policy
from jaull.reporting.estimation import estimate_to_json_dict
from jaull.reporting.recommendation_labels import (
    confidence_rows,
    memory_confidence_rows,
    ranking_axis_label,
    score_rows,
)
from jaull.workflow.state import RecommendationWorkflowState

REPORT_SCHEMA_VERSION = 8


class _PolicyPositions(NamedTuple):
    lexicographic: int
    selected: int
    measured: int


def report_to_dict(state: RecommendationWorkflowState) -> dict[str, Any]:
    """Serialise a run into a stable, JSON-safe dictionary."""
    quality_positions = _policy_positions(state)
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "timestamp": datetime.now(UTC).isoformat(),
        "hardware": _hardware_to_dict(state),
        "user_requirements": _requirements_to_dict(state),
        "search_strategy": {
            "queries": list(state.search_queries),
            "candidate_count": len(state.candidates),
            "evaluated_count": len(state.evaluated_candidates),
            "retained_candidates": _retained_candidates(state),
            **({"inspection_audit": state.inspection_audit}
               if state.inspection_audit is not None else {}),
        },
        "workflow_telemetry": _telemetry_to_dict(state),
        "evaluated_candidates": [
            _evaluated_to_dict(item) for item in state.evaluated_candidates
        ],
        "recommendations": [
            _recommendation_to_dict(
                rec,
                _priority(state),
                use_case=state.requirements.use_case if state.requirements else None,
                commercial_use_required=_commercial_use_required(state),
                quality_position=quality_positions.get(rec.plan.plan_id) if rec.plan else None,
            )
            for rec in state.recommendations
        ],
        "warnings": list(state.warnings),
        "assumptions": (
            list(state.requirements.assumptions) if state.requirements else []
        ),
        "no_results_reason": list(state.no_results_reason),
        "disclaimer": LEGAL_DISCLAIMER,
    }


def _retained_candidates(state: RecommendationWorkflowState) -> list[dict[str, Any]]:
    """Expose inspection coverage, without calling uninspected models incompatible.

    This is the retained pool, not every Hub hit: rejected, collapsed and
    budget-truncated search results are not preserved in workflow state.
    """
    evaluated = {item.repo_id: item for item in state.evaluated_candidates}
    audit = state.inspection_audit or {}
    picks = {step["repo_id"]: step for step in audit.get("steps", [])}
    rows: list[dict[str, Any]] = []
    for candidate in state.candidates:
        item = evaluated.get(candidate.repo_id)
        status = "not_evaluated" if item is None else (
            "inspection_failed" if item.failed else "evaluated"
        )
        row: dict[str, Any] = {
            "repo_id": candidate.repo_id,
            "source_queries": list(candidate.source_queries),
            "downloads": candidate.downloads,
            "evaluation_status": status,
        }
        if state.inspection_shortlist is not None:
            chosen = candidate.repo_id in state.inspection_shortlist
            row["inspection_selection"] = {
                "selected": chosen,
                "position": state.inspection_shortlist.index(candidate.repo_id) + 1
                if chosen else None,
                "reason": picks.get(candidate.repo_id, {}).get(
                    "stage", "bounded_coverage_and_relevance",
                ) if chosen
                else "outside_bounded_inspection_shortlist",
            }
            recorded = audit.get("candidates", {}).get(candidate.repo_id)
            if recorded is not None:
                row["inspection_selection"].update(
                    coarse_placement=recorded["placement"]["mode"],
                    placement_reason=recorded["placement"]["reason"],
                )
            elif state.hardware is not None and state.requirements is not None:
                from jaull.discovery.candidate_filter import coarse_placement_hint

                hint = coarse_placement_hint(candidate, state.requirements, state.hardware)
                row["inspection_selection"]["coarse_placement"] = (
                    hint.mode.value if hint.mode is not None else "unknown"
                )
                row["inspection_selection"]["placement_reason"] = hint.reason
        rows.append(row)
    return rows


def report_to_json(state: RecommendationWorkflowState, indent: int = 2) -> str:
    return json.dumps(report_to_dict(state), indent=indent, sort_keys=False)


def report_to_markdown(state: RecommendationWorkflowState) -> str:
    """A human-readable summary for pasting into notes or a thesis appendix."""
    quality_positions = _policy_positions(state)
    lines: list[str] = ["# jaull recommendation report", ""]
    lines.append(f"Generated: {datetime.now(UTC).isoformat()}")
    lines.append("")

    if state.hardware is not None:
        hw = state.hardware
        gpu = gpu_label(hw)
        lines += [
            "## Hardware",
            "",
            f"- CPU: {hw.cpu.model or 'unknown'}",
            f"- RAM: {_gib(hw.memory.total_bytes)}",
            f"- GPU: {gpu}",
        ]
        if hw.gpus:
            lines.append(f"- VRAM: {_gib(hw.gpus[0].vram_total_bytes)}")
        lines += [f"- Platform: {hw.os} ({hw.arch})", ""]

    if state.requirements is not None:
        req = state.requirements
        lines += [
            "## Requirements",
            "",
            f"- Use case: {req.use_case.value}",
            f"- Priority: {req.priority.value}",
            f"- Languages: {', '.join(req.languages)}",
            f"- Concurrency: {req.concurrency_range}",
            f"- Context: {req.desired_context} tokens",
            f"- Workload mode: {req.workload_mode.value}",
            f"- Commercial use required: {_yes_no(req.commercial_use_required)}",
        ]
        for label, value, unit in (
            ("Expected input", req.expected_input_tokens, "tokens"),
            ("Expected output", req.expected_output_tokens, "tokens"),
            ("Minimum generation", req.min_generation_tps, "tok/s"),
            ("Maximum TTFT", req.max_ttft_ms, "ms"),
        ):
            if value is not None:
                lines.append(f"- {label}: {value} {unit}")
        lines.append("")

    if not state.recommendations:
        lines += ["## Result", ""]
        lines += state.no_results_reason or ["No recommendations were produced."]
        lines.append("")
        return "\n".join(lines)

    has_confirmed = any(
        rec.displayed_status not in {
            CompatibilityStatus.UNKNOWN, CompatibilityStatus.MEMORY_PRESSURE,
        }
        for rec in state.recommendations
    )
    lines += [
        "## Confirmed recommendations" if has_confirmed else "## Recommendations",
        "",
    ]
    if not has_confirmed:
        lines += ["No confirmed recommendations were found.", ""]
    unconfirmed_section_started = False
    for rec in state.recommendations:
        if (
            rec.displayed_status in {
                CompatibilityStatus.UNKNOWN, CompatibilityStatus.MEMORY_PRESSURE,
            }
            and not unconfirmed_section_started
        ):
            unconfirmed_section_started = True
            lines += [
                "## Unconfirmed alternatives",
                "",
                "No confirmed recommendation is implied by this section.",
                "",
            ]
        if rec.displayed_status is CompatibilityStatus.UNKNOWN:
            heading = "Unconfirmed alternative"
        elif rec.displayed_status is CompatibilityStatus.MEMORY_PRESSURE:
            heading = "Experimental CPU alternative"
        elif rec.is_primary:
            heading = rec.tier.replace("_", " ").title()
        else:
            heading = rec.alternative_label or "Alternative"
        lines += [
            f"### {rec.rank}. {rec.repo_id} — {heading}",
            "",
            f"- Compatibility: {rec.displayed_status.value}",
            f"- License: {rec.evaluated.candidate.license or 'not declared'} "
            f"({rec.license_category.value})",
        ]
        config = rec.evaluated.selected_configuration
        if config is not None:
            if config.quantization:
                lines.append(f"- Quantization: {config.quantization}")
            if config.precision:
                lines.append(f"- Precision: {config.precision.value}")
            lines.append(f"- Context: {config.context_length} tokens")
            if config.concurrent_users > 1:
                lines.append(f"- Concurrent users: {config.concurrent_users}")
        artifact = rec.evaluated.artifact_profile
        if artifact is not None:
            quant_suffix = f" {artifact.quantization}" if artifact.quantization else ""
            lines.append(
                f"- Artifact: {artifact.format.value}{quant_suffix} "
                f"— {artifact.confirmation.value}"
            )
        param = rec.evaluated.parameter_count_info
        if param is not None and param.is_known:
            assert param.count is not None
            lines.append(
                f"- Parameter count: {_param_label(param.count)} "
                f"({param.source.value.replace('_', ' ')}, "
                f"{param.confidence.value} confidence)"
            )
        estimate = rec.evaluated.memory_estimate
        runtime_assessment = rec.evaluated.runtime_assessment
        if estimate is not None and estimate.runtime_recommendation is not None:
            runtime = estimate.runtime_recommendation
            if runtime_assessment is not None:
                lines.append(
                    f"- Runtime: {runtime.runtime.value} "
                    f"— {runtime_assessment.executability.value}"
                )
            else:
                lines.append(f"- Runtime: {runtime.runtime.value}")
            if runtime.command_preview:
                lines.append(f"    - `{runtime.command_preview}`")
        if rec.plan is not None and rec.plan.execution_readiness is not None:
            readiness = rec.plan.execution_readiness
            lines.append(
                f"- Runtime readiness: {readiness.status.value}"
                + (f" — {readiness.message}" if readiness.message else "")
            )
        memory_rows = memory_confidence_rows(rec)
        if memory_rows:
            lines += [f"- {label}: {value}" for label, value in memory_rows]
        else:
            lines += [f"- {label}: {value}" for label, value in confidence_rows(rec)
                      if label == "Metadata confidence"]
        lines.append("")
        ranking = _ranking_to_dict(
            rec,
            _priority(state),
            use_case=state.requirements.use_case if state.requirements else None,
            commercial_use_required=_commercial_use_required(state),
            quality_position=quality_positions.get(rec.plan.plan_id) if rec.plan else None,
        )
        criteria = ranking["criteria"]
        if criteria:
            lines += [
                "**Why this position?** "
                + ("Base criteria, compared in order, for " if _policy_key(ranking)
                   else "Compared in order, for ")
                + f"`{_priority(state).value}`:",
                "",
            ]
            lines += [
                f"{index}. {ranking_axis_label(item['axis'])}: {item['value']}"
                for index, item in enumerate(criteria, start=1)
            ]
            if (
                state.requirements is not None
                and state.requirements.use_case is UseCase.CODING
                and _priority(state) in CAPABILITY_FIRST_PRIORITIES
                and rec.plan_assessment is not None
                and rec.plan_assessment.suitability is AssessmentLevel.ADEQUATE
                and rec.plan_assessment.language_fit is not AssessmentLevel.WEAK
            ):
                lines += ["", _CODING_SUITABILITY_NOTE]
            if selection := ranking.get("selection_policy"):
                lines += ["", f"**{_priority(state).value.capitalize()} selection** "
                          "(before measured evidence):",
                          f"- {selection['note']}"]
                if selection["base_pool_position"] is not None:
                    lines.append(
                        f"- Selection order: pool #{selection['base_pool_position']} -> "
                        f"#{selection['selected_pool_position']} (before diversity)."
                    )
            if (key := _policy_key(ranking)) is not None:
                lines += ["", *_policy_markdown(key, ranking[key])]
            lines.append("")
        lines += [
            "<details>", "<summary>Technical details: confidence and diagnostics</summary>", "",
        ]
        lines += [f"- {label}: {value}" for label, value in confidence_rows(rec)]
        lines += [f"- {label}: {value}" for label, value in score_rows(rec)]
        lines += ["", "</details>", ""]
        if rec.reasons:
            lines += ["**Why this model?**", ""]
            lines += [f"- {reason}" for reason in rec.reasons]
            lines.append("")
        if rec.unknown_reason:
            lines += ["**Why unconfirmed?**", "", rec.unknown_reason, ""]
        if rec.warnings:
            lines += ["**Limitations and warnings**", ""]
            lines += [f"- {warning}" for warning in rec.warnings]
            lines.append("")
        if rec.score.unmet_requirements:
            lines += ["**Unmet requirements**", ""]
            lines += [f"- {req}" for req in rec.score.unmet_requirements]
            lines.append("")
        if rec.series_alternatives:
            lines += ["**Series ladder**", ""]
            for alt in rec.series_alternatives:
                lines.append(f"- {alt.repo_id} — {alt.note}")
            lines.append("")

    lines += ["---", "", LEGAL_DISCLAIMER, ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Section builders
# --------------------------------------------------------------------------
def _hardware_to_dict(state: RecommendationWorkflowState) -> dict[str, Any] | None:
    hw = state.hardware
    if hw is None:
        return None
    return {
        "os": hw.os,
        "arch": hw.arch,
        "cpu": hw.cpu.model,
        "physical_cores": hw.cpu.physical_cores,
        "ram_total_bytes": hw.memory.total_bytes,
        "ram_available_bytes": hw.memory.available_bytes,
        "gpus": [
            {
                "name": gpu.name,
                "vram_total_bytes": gpu.vram_total_bytes,
                "vram_available_bytes": gpu.vram_available_bytes,
            }
            for gpu in hw.gpus
        ],
        "accelerators": [
            {
                "name": accelerator.name,
                "vendor": accelerator.vendor.value,
                "type": accelerator.type.value,
                "vendor_id": accelerator.vendor_id,
                "device_id": accelerator.device_id,
                "pci_bus_id": accelerator.pci_bus_id,
                "uuid": accelerator.uuid,
                "dedicated_memory_bytes": accelerator.dedicated_memory_bytes,
                "available_memory_bytes": accelerator.available_memory_bytes,
                "shared_memory": accelerator.shared_memory,
                "detection_sources": list(accelerator.detection_sources),
                "backends": [
                    {
                        "backend": backend.backend.value,
                        "availability": backend.availability.value,
                        "reason": backend.reason.value if backend.reason else None,
                        "source": backend.source,
                        "detail": backend.detail,
                        "api_version": backend.api_version,
                        "device_name": backend.device_name,
                        "driver_name": backend.driver_name,
                        "software_renderer": backend.software_renderer,
                    }
                    for backend in accelerator.backends
                ],
            }
            for accelerator in hw.accelerators
        ],
        "warnings": list(hw.warnings),
    }


def _requirements_to_dict(
    state: RecommendationWorkflowState,
) -> dict[str, Any] | None:
    req = state.requirements
    if req is None:
        return None
    return {
        "use_case": req.use_case.value,
        "priority": req.priority.value,
        "languages": list(req.languages),
        "concurrent_users": req.concurrent_users,
        "concurrency_range": req.concurrency_range,
        "desired_context": req.desired_context,
        "workload_mode": req.workload_mode.value,
        "expected_input_tokens": req.expected_input_tokens,
        "expected_output_tokens": req.expected_output_tokens,
        "min_generation_tps": req.min_generation_tps,
        "max_ttft_ms": req.max_ttft_ms,
        "commercial_use_required": req.commercial_use_required,
        "pipeline_tag": req.pipeline_tag,
        "preferred_formats": list(req.preferred_formats),
    }


def _telemetry_to_dict(state: RecommendationWorkflowState) -> dict[str, Any]:
    """Technical run timing, separate from recommendation semantics."""
    telemetry = state.telemetry
    return {
        "wall_seconds": telemetry.get("duration.total"),
        "phase_seconds": {
            key.removeprefix("duration."): value
            for key, value in telemetry.items()
            if key.startswith("duration.") and key != "duration.total"
        },
        "counters": {
            key.removeprefix("count."): value
            for key, value in telemetry.items()
            if key.startswith("count.")
        },
        "candidate_latency": [
            item.model_dump(mode="json") for item in state.candidate_latency
        ],
    }


def _evaluated_to_dict(item: Any) -> dict[str, Any]:
    return {
        "repo_id": item.repo_id,
        "failed": item.failed,
        "repository_type": (
            item.candidate.repository_type.value
            if item.candidate.repository_type
            else None
        ),
        "license": item.candidate.license,
        "downloads": item.candidate.downloads,
        "compatibility": (
            item.compatibility.status.value if item.compatibility else None
        ),
        # A candidate that failed inspection never reaches feature enrichment,
        # so its fields are still at their defaults. Publishing those as if they
        # were measurements reads as "scored zero on everything"; `null` says
        # what actually happened.
        "scores": None if item.failed else {
            "memory_fit": item.memory_fit_score,
            "concurrency_fit": item.concurrency_fit_score,
            "capability": item.capability_score,
            "artifact_realism": item.artifact_realism_score,
            "hardware_fit": item.hardware_fit_score,
            "task_match": item.task_match_score,
            "language_match": item.language_match_score,
            "license": item.license_score,
            "metadata_quality": item.metadata_quality_score,
            "popularity": item.popularity_score,
        },
        "configuration_reason": item.configuration_reason,
        "alternatives_considered": list(item.alternatives_considered),
        "warnings": list(item.warnings),
        "requirement_penalty": None if item.failed else item.requirement_penalty,
        "unmet_requirements": (
            None if item.failed else list(item.unmet_requirement_labels)
        ),
        "parameter_count": _parameter_count_to_dict(item.parameter_count_info),
        "artifact": _artifact_to_dict(item.artifact_profile),
        "runtime_assessment": _runtime_assessment_to_dict(item.runtime_assessment),
    }


def _parameter_count_to_dict(param: Any) -> dict[str, Any] | None:
    if param is None:
        return None
    return {
        "count": param.count,
        "source": param.source.value,
        "confidence": param.confidence.value,
    }


def _artifact_to_dict(artifact: Any) -> dict[str, Any] | None:
    if artifact is None:
        return None
    return {
        "format": artifact.format.value,
        "quantization": artifact.quantization,
        "confirmation": artifact.confirmation.value,
        "reasons": list(artifact.reasons),
    }


def _runtime_assessment_to_dict(assessment: Any) -> dict[str, Any] | None:
    if assessment is None:
        return None
    return {
        "runtime": assessment.runtime.value,
        "executability": assessment.executability.value,
        "reasons": list(assessment.reasons),
        "warnings": list(assessment.warnings),
    }


def _execution_readiness_to_dict(readiness: Any) -> dict[str, Any] | None:
    if readiness is None:
        return None
    return {
        "status": readiness.status.value,
        "reason": readiness.reason.value,
        "message": readiness.message,
        "selected_backend": readiness.selection.selected_backend.value,
    }


def _priority(state: RecommendationWorkflowState) -> RecommendationPriority:
    if state.requirements is not None:
        return state.requirements.priority
    return RecommendationPriority.BALANCED


def _commercial_use_required(state: RecommendationWorkflowState) -> bool:
    return bool(state.requirements and state.requirements.commercial_use_required)


_CODING_SUITABILITY_NOTE = (
    "Strong and adequate coding suitability share one eligible-task rank unless "
    "the declared languages mismatch. Task keywords are orientation signals, not "
    "measured coding quality; the original suitability level remains visible."
)

_PLAN_RANKING_NOTE = (
    "Position comes from `ranking.criteria`, compared in order. `score` is a "
    "weighted composite kept for compatibility and for comparing candidates "
    "without hardware; it does not determine the order shown here."
)
_MEASURED_RANKING_NOTE = (
    "Base order comes from `ranking.criteria`, compared in order. "
    "`ranking.{key}` then swaps comparable measured plans within one stratum; "
    "diversity selects the displayed recommendations afterwards. `score` is diagnostic "
    "and does not determine the order shown here."
)
_COMPOSITE_RANKING_NOTE = (
    "No hardware profile was available, so no execution plans were assessed. "
    "This run fell back to the legacy ranker, where `score` *is* what ordered "
    "the list."
)


def _policy_positions(state: RecommendationWorkflowState) -> dict[str, _PolicyPositions]:
    if state.requirements is None or state.requirements.priority not in _POLICY_KEYS:
        return {}
    base = {item.plan.plan_id: i + 1 for i, item in enumerate(state.ranked_plans)}
    selected = {
        item.plan.plan_id: i + 1
        for i, item in enumerate(weak_plans_last(state.ranked_plans, state.requirements.priority))
    }
    active = apply_active_policy(state.ranked_plans, state.requirements)
    expected = [item.primary.plan.plan_id for item in diversify_ranked_plans(
        active, limit=len(state.recommendations), tie_key=tie_key_for(state.requirements),
    )]
    shown = [rec.plan.plan_id for rec in state.recommendations if rec.plan is not None]
    # Older snapshots may predate activation; never attribute a swap they did not show.
    if expected != shown:
        return {}
    return {
        item.plan.plan_id: _PolicyPositions(
            base[item.plan.plan_id], selected[item.plan.plan_id], i + 1,
        )
        for i, item in enumerate(active)
    }


def _ranking_to_dict(
    rec: ModelRecommendation,
    priority: RecommendationPriority,
    *,
    use_case: UseCase | None = None,
    commercial_use_required: bool = False,
    quality_position: _PolicyPositions | None = None,
) -> dict[str, Any]:
    # Without a plan there is no v2 assessment and the composite genuinely
    # ordered the list. Labelling that run "diagnostic" would be the same class
    # of untruth this block exists to remove, in the opposite direction.
    if rec.plan is None or rec.plan_assessment is None:
        return {
            "ordered_by": priority.value,
            "criteria": None,
            "ranked_by": "composite_score",
            "note": _COMPOSITE_RANKING_NOTE,
        }
    ranked = RankedPlan(
        evaluated=rec.evaluated, plan=rec.plan, assessment=rec.plan_assessment, use_case=use_case,
    )
    payload: dict[str, Any] = {
        "ordered_by": priority.value,
        "criteria": [
            {"axis": criterion.axis, "value": criterion.value}
            for criterion in ranking_criteria(
                ranked,
                priority,
                commercial_use_required=commercial_use_required,
            )
        ],
        "ranked_by": "plan_criteria",
        "note": _PLAN_RANKING_NOTE,
    }
    if priority in CAPABILITY_FIRST_PRIORITIES:
        payload["selection_policy"] = {
            "version": f"{priority.value}-capability-within-viability-v2",
            "stage": "before_measured_policy",
            "note": (
                "A plan without known strong/adequate capability goes behind every capable "
                "plan that is at least as viable as it (confirmed memory fit, rejection "
                "state, runnability); capable plans keep their order. "
                "Comparable measured evidence is applied afterwards."
            ),
            "base_pool_position": quality_position.lexicographic if quality_position else None,
            "selected_pool_position": quality_position.selected if quality_position else None,
        }
    if (key := _POLICY_KEYS.get(priority)) is not None:
        quality = rec.plan_assessment.quality.applicable
        speed = rec.plan_assessment.speed.applicable
        stage = key.removesuffix("_policy")
        measurements: dict[str, Any] = (
            {"measurement": quality} if stage == "quality"
            else {"measurement": speed} if stage == "speed"
            else {"quality_measurement": quality, "speed_measurement": speed}
        )
        payload["note"] = _MEASURED_RANKING_NOTE.format(key=key)
        payload[key] = {
            "version": POLICY_VERSION,
            "artifact_sha256": rec.plan.artifact.sha256,
            **{name: value.model_dump(mode="json") if value is not None else None
               for name, value in measurements.items()},
            "base_pool_position": quality_position.selected if quality_position else None,
            f"{stage}_pool_position": (
                quality_position.measured if quality_position else None
            ),
        }
    if priority in CAPABILITY_FIRST_PRIORITIES:
        payload["note"] += (
            f" {priority.value.capitalize()} moves plans without known capability behind capable "
            "ones that are at least as viable before the measured stage; selection_policy "
            "records that separate step."
        )
        if priority is RecommendationPriority.QUALITY:
            payload["note"] += (
                " Where the `model_size` criterion puts the larger model first, that is an "
                "explicit heuristic from the declared parameter count, not measured or "
                "demonstrated quality."
            )
    if (
        use_case is UseCase.CODING
        and priority in CAPABILITY_FIRST_PRIORITIES
        and rec.plan_assessment.suitability is AssessmentLevel.ADEQUATE
        and rec.plan_assessment.language_fit is not AssessmentLevel.WEAK
    ):
        payload["note"] += " " + _CODING_SUITABILITY_NOTE
    return payload


#: The measured policy each priority applies after the base criteria (Memory has none).
_POLICY_KEYS = {
    RecommendationPriority.QUALITY: "quality_policy",
    RecommendationPriority.SPEED: "speed_policy",
    RecommendationPriority.BALANCED: "balanced_policy",
}


def _policy_key(ranking: dict[str, Any]) -> str | None:
    return next((key for key in _POLICY_KEYS.values() if key in ranking), None)


def _policy_markdown(key: str, policy: dict[str, Any]) -> list[str]:
    stage = key.removesuffix("_policy")
    lines = [f"**Measured-{stage} policy** (after base criteria, before diversity):"]
    quality = policy.get("measurement") if stage == "quality" else policy.get(
        "quality_measurement")
    speed = policy.get("measurement") if stage == "speed" else policy.get("speed_measurement")
    shown = {"quality": [quality], "speed": [speed], "balanced": [quality, speed]}[stage]
    if all(item is None for item in shown):
        lines.append(
            "- No applicable measurement; this plan keeps its selection-adjusted slot."
            if stage == "balanced" else
            "- No applicable measurement; this plan keeps its base-pool slot."
        )
    if stage in ("quality", "balanced") and quality is not None:
        lines += [
            f"- {quality['suite']} / {quality['metric']}: {quality['value']:.1%} "
            f"({quality['correct']}/{quality['samples']}).",
            f"- Quality cohort: `{quality['cohort']}`; record SHA256: "
            f"`{quality['record_sha256']}`.",
            f"- Scope: {quality['scope']}",
        ]
    if stage in ("speed", "balanced") and speed is not None:
        lines += [
            f"- {speed['metric']} median: {speed['tokens_per_second']:.1f} tok/s "
            f"({speed['run_count']} calls, {speed['repetitions']} repetitions per call).",
            f"- Speed cohort: `{speed['cohort']}`; benchmarks: "
            + ", ".join(f"`{identifier}`" for identifier in
                        (speed['benchmark_ids'] or [speed['benchmark_id']])) + ".",
            f"- Scope: {speed['scope']}",
        ]
        if speed["observed_min"] is not None and speed["observed_max"] is not None:
            lines.append(f"- Observed range: {speed['observed_min']:.1f}-"
                         f"{speed['observed_max']:.1f} tok/s (not a confidence interval).")
        if speed["run_count"] < 3:
            lines.append("- Fewer than three calls: speed cannot reorder this plan.")
    if stage == "balanced" and (quality is None) != (speed is None):
        lines.append("- Balanced needs both axes; with one, this plan keeps its slot.")
    if policy["base_pool_position"] is not None:
        lines.append(f"- {stage.capitalize()} order: pool #{policy['base_pool_position']} -> "
                     f"#{policy[f'{stage}_pool_position']} (before diversity).")
    else:
        lines.append("- Pool positions unavailable; a measurement alone proves no move.")
    return lines


def _awaits_cpu_calibration(rec: ModelRecommendation) -> bool:
    return (
        rec.plan is not None
        and rec.plan_assessment is not None
        and cpu_speed_predictable(rec.plan, rec.evaluated)
    )


def _recommendation_to_dict(
    rec: ModelRecommendation,
    priority: RecommendationPriority,
    *,
    use_case: UseCase | None = None,
    commercial_use_required: bool = False,
    quality_position: _PolicyPositions | None = None,
) -> dict[str, Any]:
    ranking = _ranking_to_dict(
        rec,
        priority,
        use_case=use_case,
        commercial_use_required=commercial_use_required,
        quality_position=quality_position,
    )
    payload: dict[str, Any] = {
        "rank": rec.rank,
        "repo_id": rec.repo_id,
        "tier": rec.tier,
        # `ranking` is what placed this entry. `score` is kept for
        # compatibility with existing consumers but does not order anything
        # once hardware is known: the engine sorts on the criteria below, so
        # a lower-scoring plan can legitimately outrank a higher-scoring one.
        "ranking": ranking,
        "score": rec.score.out_of_100,
        "score_role": (
            "diagnostic" if ranking["ranked_by"] == "plan_criteria" else "ordering"
        ),
        "score_breakdown": {
            "total": rec.score.total,
            "memory_fit": rec.score.memory_fit,
            "concurrency_fit": rec.score.concurrency_fit,
            "capability": rec.score.capability,
            "hardware_fit": rec.score.hardware_fit,
            "task_match": rec.score.task_match,
            "language_match": rec.score.language_match,
            "license": rec.score.license,
            "metadata_quality": rec.score.metadata_quality,
            "popularity": rec.score.popularity,
            "hard_penalty": rec.score.hard_penalty,
            "unmet_requirements": list(rec.score.unmet_requirements),
            "weights": dict(rec.score.weights),
        },
        "compatibility": rec.displayed_status.value,
        "confidence": rec.confidence.value,
        "license": rec.evaluated.candidate.license,
        "license_category": rec.license_category.value,
        "alternative_label": rec.alternative_label,
        "related_repositories": list(rec.related_repositories),
        "series_alternatives": [
            {
                "repo_id": alt.repo_id,
                "parameter_count": alt.parameter_count,
                "parameter_label": alt.parameter_label,
                "status": alt.status.value,
                "total_bytes": alt.total_bytes,
                "note": alt.note,
            }
            for alt in rec.series_alternatives
        ],
        "reasons": list(rec.reasons),
        "warnings": list(rec.warnings),
        "memory": None,
        "parameter_count": _parameter_count_to_dict(
            rec.evaluated.parameter_count_info
        ),
        "artifact": _artifact_to_dict(rec.evaluated.artifact_profile),
        "runtime_assessment": _runtime_assessment_to_dict(
            rec.evaluated.runtime_assessment
        ),
        "execution_readiness": _execution_readiness_to_dict(
            rec.plan.execution_readiness if rec.plan is not None else None
        ),
        # D135: an estimate for a CPU plan from this machine's calibration run, never a
        # measurement; null outside the validated scope or without the calibration run.
        "predicted_speed": (
            rec.plan_assessment.speed.predicted.model_dump(mode="json")
            if rec.plan_assessment is not None and rec.plan_assessment.speed.predicted is not None
            else None
        ),
        # A plan that would get predicted_speed from a calibration run: with none, this PC
        # has no valid one.
        "cpu_speed_scope": _awaits_cpu_calibration(rec),
    }
    if rec.evaluated.memory_estimate is not None:
        payload["memory"] = estimate_to_json_dict(rec.evaluated.memory_estimate)
    return payload


def _gib(value: int | None) -> str:
    if value is None:
        return "unknown"
    return f"{value / 1024**3:.1f} GiB"


def _param_label(count: int) -> str:
    if count >= 1_000_000_000:
        return f"{count / 1_000_000_000:.1f}B".replace(".0B", "B")
    if count >= 1_000_000:
        return f"{count / 1_000_000:.0f}M"
    return f"{count}"


def _yes_no(value: bool | None) -> str:
    if value is None:
        return "not specified"
    return "yes" if value else "no"


__all__ = [
    "REPORT_SCHEMA_VERSION",
    "report_to_dict",
    "report_to_json",
    "report_to_markdown",
]
