"""The version is the same in every file that carries it (scripts/version.py, make version)."""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _version_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("version_script", ROOT / "scripts" / "version.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_package_the_desktop_app_and_the_installer_carry_one_version() -> None:
    found = _version_script().versions()
    assert None not in found.values(), found
    assert len(set(found.values())) == 1, found


def test_bump_writes_every_file_and_leaves_the_rest_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = _version_script()
    for name, _ in script.PLACES:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, tmp_path / name)
    monkeypatch.setattr(script, "ROOT", tmp_path)
    before = {name: (tmp_path / name).read_text(encoding="utf-8") for name, _ in script.PLACES}

    assert script.main(["9.9.9"]) == 0

    assert set(script.versions().values()) == {"9.9.9"}
    for name, text in before.items():
        after = (tmp_path / name).read_text(encoding="utf-8")
        changed = [line for old, line in zip(text.splitlines(), after.splitlines(), strict=True)
                   if old != line]
        assert len(changed) == 1 and "9.9.9" in changed[0], (name, changed)
    assert script.main(["not-a-version"]) == 2


@pytest.mark.skipif(shutil.which("make") is None, reason="needs GNU Make")
def test_make_bump_reaches_the_version_script() -> None:
    import subprocess

    shown = subprocess.run(["make", "-n", "bump", "VERSION=9.9.9"], cwd=ROOT, text=True,
                           capture_output=True, check=True).stdout
    assert "scripts/version.py 9.9.9" in shown
