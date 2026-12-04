"""Files that hold a secret, readable only by the person who runs Jaull.

Mode 0o600 is enough on Linux, but Windows ignores it: a new file takes its folder's access
list, which can include other local groups. There the list is replaced with the current user
before the secret is written.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path

_LOG = logging.getLogger(__name__)


def write_private(path: Path, data: str | bytes) -> None:
    """Write ``data`` to ``path`` so that only the current user can read it."""
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    restrict_to_owner(path)
    if isinstance(data, bytes):
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
    else:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(data)


def restrict_to_owner(path: Path) -> bool:
    """Leave only the current user on the file's access list; False when that failed."""
    if sys.platform != "win32":
        os.chmod(path, 0o600)
        return True
    user = os.environ.get("USERNAME")
    if not user:
        _LOG.warning("Could not limit %s to its owner: USERNAME is not set.", path)
        return False
    domain = os.environ.get("USERDOMAIN")
    account = f"{domain}\\{user}" if domain else user
    result = subprocess.run(
        ["icacls", str(path), "/inheritance:r", "/grant:r", f"{account}:F"],
        capture_output=True,
        text=True,
        check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode != 0:
        _LOG.warning("Could not limit %s to its owner: %s", path, result.stderr.strip())
        return False
    return True


__all__ = ["restrict_to_owner", "write_private"]
