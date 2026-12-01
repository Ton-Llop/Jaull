"""``serve`` subcommands: run a model as a local OpenAI-compatible llama-server."""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console

from jaull.advisor.service import AdvisorService
from jaull.application.execution import ExecutionPlanningError, RuntimeMissingError
from jaull.application.model_reference import normalize_repo_id
from jaull.application.serving import ServerSizingError
from jaull.application.serving import policies as serving_policies
from jaull.application.serving.models import ServerPlan, ServerStart
from jaull.artifacts.errors import ArtifactError
from jaull.cli.json_lines import emit
from jaull.domain.hardware import ComputeBackend
from jaull.exceptions import InvalidModelReferenceError, JaullError, QuantizationNotFoundError
from jaull.execution.server_monitor import ServerMonitor
from jaull.execution.server_process import ServerProcessError
from jaull.presentation.console import make_console
from jaull.presentation.serving import (
    certificate_lines,
    opencode_run_command,
    plan_lines,
    start_lines,
    status_lines,
    wsl_run_command,
)


@dataclass(frozen=True)
class ServeOptions:
    quantization: str | None
    users: int = serving_policies.SERVE_DEFAULT_USERS
    context_per_user: int = serving_policies.SERVE_DEFAULT_CONTEXT_PER_USER
    #: Listen on the local network instead of this PC only.
    lan: bool = False
    port: int | None = None
    backend: ComputeBackend | None = None
    revision: str | None = None
    llama_server_path: Path | None = None
    tls_cert: Path | None = None
    tls_key: Path | None = None
    #: Serve llama.cpp's chat page at the root URL (off by default).
    web_ui: bool = False
    #: One pool of ``context_per_user`` tokens for everyone, split as it is used.
    shared_context: bool = False
    #: llama.cpp's prompt cache. Off: more private, much slower on long chats.
    prompt_cache: bool = True
    #: Seconds idle before the model leaves the GPU; None = the default for this GPU, 0 = off.
    sleep_idle_seconds: int | None = None
    #: Add the server to the opencode on this PC (keeping what it has).
    opencode_config: bool = True
    #: How llama-server reads the model (-lm); None = decided by Jaull, "default" = llama.cpp's.
    load_mode: str | None = None
    #: Encrypt with HTTPS. None: yes when sharing on the network, no for this PC alone.
    https: bool | None = None
    #: JSON lines on stdout (progress, plan, then ``started`` or ``error``) for a front end.
    json: bool = False


def run_serve_start(
    reference: str,
    options: ServeOptions,
    advisor: AdvisorService | None = None,
) -> int:
    console = make_console()

    def fail(code: int, message: str, **detail: str) -> int:
        if options.json:
            # ``reason`` (and its details) let a front end act without parsing the message.
            emit("error", message=message, code=code, **detail)
        else:
            _error(console, message)
        return code

    if (options.tls_cert is None) != (options.tls_key is None):
        return fail(2, "TLS needs both --tls-cert and --tls-key.")
    if options.https is False and options.tls_cert is not None:
        return fail(2, "--no-https cannot be combined with --tls-cert and --tls-key.")
    resolved = advisor or AdvisorService.default()
    on_progress: Callable[[str], None] | None = (
        (lambda message: emit("progress", message=message)) if options.json else None
    )
    try:
        repo_id = normalize_repo_id(reference)
        artifact = resolved.prepare_serve_artifact(
            repo_id, quantization=options.quantization, revision=options.revision,
            on_progress=on_progress,
        )
        plan = resolved.plan_server(
            repo_id=repo_id,
            artifact=artifact,
            users=options.users,
            context_per_user=options.context_per_user,
            backend=options.backend,
            llama_server_path=options.llama_server_path,
            shared_context=options.shared_context,
            sleep_idle_seconds=options.sleep_idle_seconds,
            load_mode=options.load_mode,
        )
        if options.json:
            emit("plan", lines=plan_lines(plan))
            emit("progress", message="Starting llama-server")
        else:
            _print_plan(console, plan)
        tls_cert, tls_key = options.tls_cert, options.tls_key
        https = options.https if options.https is not None else options.lan
        if https and tls_cert is None:
            certificate = resolved.create_server_certificate()
            tls_cert, tls_key = certificate.cert_path, certificate.key_path
            made = "Created a self-signed certificate" if certificate.created else (
                "Using the certificate from `jaull serve cert`")
            if not options.json:
                console.print(f"{made}, valid until {certificate.expires:%Y-%m-%d}.",
                              highlight=False, markup=False)
        started = resolved.start_server(
            plan, lan=options.lan, port=options.port,
            tls_cert=tls_cert, tls_key=tls_key, web_ui=options.web_ui,
            prompt_cache=options.prompt_cache, opencode=options.opencode_config,
            # A front end that cancels halfway stops this pid, never another server.
            on_launched=(lambda pid: emit("launched", pid=pid)) if options.json else None,
        )
    except InvalidModelReferenceError as exc:
        return fail(2, str(exc))
    except QuantizationNotFoundError as exc:
        return fail(3, str(exc))
    except ArtifactError as exc:
        return fail(4, str(exc))
    except ServerProcessError as exc:
        return fail(5, str(exc))
    except RuntimeMissingError as exc:
        return fail(6, str(exc), reason="runtime_missing", backend=exc.backend)
    except (ServerSizingError, ExecutionPlanningError, JaullError) as exc:
        return fail(6, str(exc))

    if options.json:
        # The key itself is never printed here: a front end reads it from api_key_path.
        emit(
            "started",
            # Which llama-server is this window's: closing it stops that process and no other.
            pid=started.state.pid,
            alias=started.state.alias,
            url=started.state.url,
            lan_url=started.lan_url,
            api_key_path=str(started.api_key_path),
            # The opencode.json written for this server, to copy to another PC; like the key
            # it is read from its file, not printed.
            opencode_config_path=(
                str(started.client_config) if started.client_config is not None else None
            ),
            web_ui=started.web_ui,
            # With HTTPS, a client trusts this certificate (it covers 127.0.0.1 too).
            tls_cert=str(tls_cert) if started.state.tls and tls_cert is not None else None,
            firewall_rule=started.firewall_rule,
            users=plan.sizing.parallel,
            context_per_user=plan.sizing.context_per_user,
            total_context=plan.sizing.total_context,
            shared_context=options.shared_context,
            # How to run opencode so it trusts the certificate, on this PC and inside WSL.
            opencode_command=opencode_run_command(started.state),
            wsl_command=wsl_run_command(started.state),
            # Jaull itself runs inside WSL: other devices cannot reach the server.
            wsl=started.wsl,
        )
        return 0
    _print_started(console, started)
    notice = resolved.llama_cpp_update_notice()
    if notice is not None:
        console.print(f"\nNote: {notice}", highlight=False)
    return 0


def run_serve_limit(
    reference: str,
    *,
    quantization: str | None,
    users: int,
    backend: ComputeBackend | None = None,
    advisor: AdvisorService | None = None,
    as_json: bool = False,
) -> int:
    """The largest context per person this PC can serve for a model, before any download."""
    console = make_console()

    def fail(code: int, message: str) -> int:
        if as_json:
            sys.stdout.write(json.dumps({"schema_version": 1, "error": message}) + "\n")
        else:
            _error(console, message)
        return code

    resolved = advisor or AdvisorService.default()
    try:
        limit =resolved.server_context_limit(
            normalize_repo_id(reference), quantization=quantization, users=users, backend=backend,
        )
    except InvalidModelReferenceError as exc:
        return fail(2, str(exc))
    except QuantizationNotFoundError as exc:
        return fail(3, str(exc))
    except (ArtifactError, ServerSizingError, ExecutionPlanningError, JaullError) as exc:
        return fail(6, str(exc))
    if as_json:
        payload = {
            "schema_version": 1,
            "users": limit.users,
            # None when not even the smallest context fits.
            "largest_per_user": limit.largest_per_user,
            "native": limit.native,
        }
        sys.stdout.write(json.dumps(payload) + "\n")
        return 0
    who ="one person" if limit.users == 1 else f"each of {limit.users} people"
    if limit.largest_per_user is None:
        console.print(f"This model does not fit for serving {who} on this machine.")
        return 0
    native = f" The model was trained for {limit.native}." if limit.native else ""
    console.print(f"Largest context for {who} on this machine: {limit.largest_per_user} "
                  f"tokens.{native}", highlight=False)
    return 0


def run_serve_stop(advisor: AdvisorService | None = None) -> int:
    console = make_console()
    resolved = advisor or AdvisorService.default()
    try:
        stopped = resolved.stop_server()
    except ServerProcessError as exc:
        _error(console, str(exc))
        return 2
    console.print("Server stopped." if stopped else "No Jaull server is running.")
    return 0


def run_serve_cert(*, renew: bool, advisor: AdvisorService | None = None) -> int:
    console = make_console()
    resolved = advisor or AdvisorService.default()
    try:
        certificate = resolved.create_server_certificate(renew=renew)
    except ServerProcessError as exc:
        _error(console, str(exc))
        return 2
    for line in certificate_lines(certificate):
        console.print(line, highlight=False, markup=False)
    return 0


def _seconds_since(started_at: str) -> int | None:
    """How long the server has been up, from its saved start time; None if it cannot be read."""
    from datetime import UTC, datetime

    try:
        return max(0, int((datetime.now(UTC) - datetime.fromisoformat(started_at)).total_seconds()))
    except (TypeError, ValueError):
        return None


def run_serve_monitor(
    advisor: AdvisorService | None = None,
    *,
    interval: float = 1.0,
    count: int | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """JSON lines, one per ``interval``: what the running server is doing, as the TUI's monitor.

    The same reader and the same rates as the TUI's Server monitor (``ServerMonitor`` and
    ``throughput``); it ends with ``stopped`` when no server runs. ``count`` limits the lines.
    """
    resolved = advisor or AdvisorService.default()
    monitor = resolved.server_monitor()
    status = resolved.server_status()
    if monitor is None or status.state is None:
        emit("stopped", message="No Jaull server is running.")
        return 1
    state = status.state
    emit("server", alias=state.alias, url=state.url, started_at=state.started_at,
         total_context=state.total_context, users=state.parallel,
         context_per_user=state.context_per_user, up_seconds=_seconds_since(state.started_at))
    try:
        _monitor_lines(resolved, monitor, interval=interval, count=count, sleep=sleep)
    except OSError:
        # Whoever read the lines went away (a front end left its monitor page): end quietly.
        return 0
    return 0


def _monitor_lines(
    resolved: AdvisorService,
    monitor: ServerMonitor,
    *,
    interval: float,
    count: int | None,
    sleep: Callable[[float], None],
) -> None:
    from jaull.execution.server_monitor import MonitorError, throughput

    last = None
    lines = 0
    while count is None or lines < count:
        try:
            snapshot = monitor.read()
        except MonitorError as exc:
            if not resolved.server_status().running:
                emit("stopped", message="The server stopped.")
                return
            emit("unavailable", message=str(exc))
        else:
            rates = throughput(last, snapshot) if last is not None else None
            last = snapshot
            free, total = snapshot.ram_available_bytes, snapshot.ram_total_bytes
            emit(
                "snapshot",
                answering=snapshot.requests_processing,
                waiting=snapshot.requests_deferred,
                # None on the first line: a rate needs two readings.
                generation_tokens_per_second=rates.generation if rates else None,
                prompt_tokens_per_second=rates.prompt if rates else None,
                asleep=snapshot.asleep,
                slots=None if snapshot.slots is None else [
                    {"id": slot.id, "n_ctx": slot.n_ctx, "used_tokens": slot.used_tokens,
                     "busy": slot.busy}
                    for slot in snapshot.slots
                ],
                note=snapshot.slots_note,
                process_ram_bytes=snapshot.process_ram_bytes,
                process_vram_bytes=snapshot.process_vram_bytes,
                process_gpu_shared_bytes=snapshot.process_gpu_shared_bytes,
                gpu_memory_source=snapshot.gpu_memory_source,
                ram_available_bytes=snapshot.ram_available_bytes,
                ram_total_bytes=snapshot.ram_total_bytes,
                # The TUI monitor's warning threshold, so a front end need not know it.
                ram_low=(free is not None and total is not None and total > 0
                         and free / total < serving_policies.SERVE_RAM_LOW_FRACTION),
            )
        lines += 1
        if count is None or lines < count:
            sleep(interval)


def run_serve_status(advisor: AdvisorService | None = None, *, as_json: bool = False) -> int:
    console = make_console()
    resolved = advisor or AdvisorService.default()
    try:
        status = resolved.server_status()
    except ServerProcessError as exc:
        if as_json:
            sys.stdout.write(json.dumps({"schema_version": 1, "error": str(exc)}) + "\n")
        else:
            _error(console, str(exc))
        return 2
    ready = status.state is not None and status.running and status.healthy
    if as_json:
        state = status.state
        cert = None
        if state is not None and state.tls and "--ssl-cert-file" in state.argv:
            index = state.argv.index("--ssl-cert-file") + 1
            if index < len(state.argv):
                cert = state.argv[index]
        payload = {
            "schema_version": 1,
            "running": status.running,
            "healthy": status.healthy,
            "pid": state.pid if state else None,
            "alias": state.alias if state else None,
            "url": state.url if state else None,
            "api_key_path": str(resolved.server_api_key_path()),
            "tls_cert": cert,
            # A chat client keeps its history within this (None in states saved before it).
            "context_per_user": state.context_per_user if state else None,
        }
        sys.stdout.write(json.dumps(payload) + "\n")
        return 0 if ready else 1
    for line in status_lines(status):
        console.print(line, highlight=False, markup=False)
    return 0 if ready else 1


def _print_plan(console: Console, plan: ServerPlan) -> None:
    for line in plan_lines(plan):
        console.print(line, highlight=False, markup=False)


def _print_started(console: Console, started: ServerStart) -> None:
    console.print()
    for line in start_lines(started):
        console.print(line, highlight=False, markup=False, soft_wrap=True)


def _error(console: Console, message: str) -> None:
    # Log tails contain brackets; never read them as markup.
    console.print(message, style="red", highlight=False, markup=False)


__all__ = [
    "ServeOptions", "run_serve_cert", "run_serve_start", "run_serve_status", "run_serve_stop",
]
