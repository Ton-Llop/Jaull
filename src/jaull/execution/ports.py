"""Ports for external command execution."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from jaull.domain.execution import ExecutionRequest, ExecutionResult


class ExecutionBackendProtocol(Protocol):
    def execute(
        self,
        request: ExecutionRequest,
        *,
        on_stderr_line: Callable[[str], None] | None = None,
    ) -> ExecutionResult: ...


__all__ = ["ExecutionBackendProtocol"]
