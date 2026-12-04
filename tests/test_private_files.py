"""Secret files are readable by their owner only, on Linux and on Windows."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from jaull.execution import private_files


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
def test_posix_file_is_owner_only_even_when_it_existed(tmp_path: Path) -> None:
    path = tmp_path / "api-key"
    path.write_text("old")
    path.chmod(0o644)

    private_files.write_private(path, "secret\n")

    assert path.read_text(encoding="utf-8") == "secret\n"
    assert path.stat().st_mode & 0o777 == 0o600


def test_windows_replaces_the_inherited_access_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []

    def fake_run(argv, **_kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(private_files.sys, "platform", "win32")
    monkeypatch.setenv("USERNAME", "ana")
    monkeypatch.setenv("USERDOMAIN", "PC")
    monkeypatch.setattr(private_files.subprocess, "run", fake_run)
    path = tmp_path / "server.key"

    private_files.write_private(path, b"key")

    assert path.read_bytes() == b"key"
    assert calls == [["icacls", str(path), "/inheritance:r", "/grant:r", "PC\\ana:F"]]


def test_windows_failure_is_reported_not_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(private_files.sys, "platform", "win32")
    monkeypatch.setenv("USERNAME", "ana")
    monkeypatch.setattr(
        private_files.subprocess,
        "run",
        lambda argv, **_kwargs: subprocess.CompletedProcess(argv, 5, "", "Access is denied."),
    )
    path = tmp_path / "api-key"
    path.write_text("x")

    assert private_files.restrict_to_owner(path) is False
