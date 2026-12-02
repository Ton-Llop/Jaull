"""Jaull's version in every file that carries it: show it, check it, or change it everywhere.

    uv run python scripts/version.py              # print each one; exit 1 if they differ
    uv run python scripts/version.py 0.2.2        # write 0.2.2 in all of them

The Python package and its lockfile, the desktop app and its lockfile, and the Windows
installer (its build script and its Inno Setup file) each write the version once. A release
needs them equal; ``make version`` and ``make bump`` call this, and a test keeps them equal.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = re.compile(r"^\d+\.\d+\.\d+$")

# file, pattern whose group 2 is the version (groups 1 and 3 are kept as they are)
PLACES: tuple[tuple[str, str], ...] = (
    ("pyproject.toml", r'(?m)(^\[project\][^\[]*?^version = ")([^"]+)(")'),
    ("uv.lock", r'(name = "jaull"\nversion = ")([^"]+)(")'),
    ("desktop/Cargo.toml", r'(?m)(^\[package\][^\[]*?^version = ")([^"]+)(")'),
    ("desktop/Cargo.lock", r'(name = "jaull-desktop"\nversion = ")([^"]+)(")'),
    ("desktop/installer/build.ps1", r"(\[string\]\$Version = ')([^']+)(')"),
    ("desktop/installer/jaull.iss", r'(#define AppVersion ")([^"]+)(")'),
)


def versions() -> dict[str, str | None]:
    """The version each file carries, or None when its line is not there."""
    found: dict[str, str | None] = {}
    for name, pattern in PLACES:
        match = re.search(pattern, (ROOT / name).read_text(encoding="utf-8"))
        found[name] = match.group(2) if match else None
    return found


def write(version: str) -> None:
    for name, pattern in PLACES:
        path = ROOT / name
        text = path.read_text(encoding="utf-8")
        new, count = re.subn(pattern, lambda m: m.group(1) + version + m.group(3), text, count=1)
        if count != 1:
            raise SystemExit(f"{name}: the version line was not found; nothing more written.")
        path.write_bytes(new.encode("utf-8"))  # keep the file's own line endings


def main(argv: list[str]) -> int:
    if argv:
        if not VERSION.match(argv[0]):
            print(f"Not a version: {argv[0]!r} (expected something like 0.2.2).")
            return 2
        write(argv[0])
    found = versions()
    for name, value in found.items():
        print(f"{value or 'missing':>8}  {name}")
    if len(set(found.values())) != 1 or None in found.values():
        print("The versions differ: run `make bump VERSION=x.y.z`.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
