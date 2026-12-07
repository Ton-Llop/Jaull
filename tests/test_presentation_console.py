from __future__ import annotations

import io
import sys

import pytest

from jaull.presentation.console import make_console
from jaull.workflow.download_progress import format_download_progress


def test_a_cp1252_stdout_does_not_crash_on_the_download_bar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Found on Windows: `jaull benchmark --download | Out-File` died on the bar's characters."""
    raw = io.BytesIO()
    stdout = io.TextIOWrapper(raw, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", stdout)

    make_console().print(format_download_progress(512, 1024, 1.0))
    stdout.flush()

    assert raw.getvalue().startswith(b"Downloading artifact ")
