"""Absolute paths that hold Aigis/Claude configuration and credentials.

The project boundary is not enough on its own: a user can open their home
directory, ``%APPDATA%`` or a drive root as the project. If that happens,
``relative_to(project_root)`` would treat global Aigis state as project files.
These paths are therefore denied independently of the project root, for both
writes and reads.

This module is deliberately small and dependency-free so the gate, the Bash
policy and their tests can share exactly the same answer.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

APP_NAMES = ("Aigis", "Aegis", "AgentSafe")
ENV_PREFIXES = ("AIGIS", "AEGIS", "AGENTSAFE")


def _real(path: str | Path) -> str:
    """Return a case-normalized real path without requiring it to exist."""
    try:
        return os.path.normcase(os.path.realpath(os.path.abspath(str(path))))
    except (OSError, ValueError):
        return os.path.normcase(os.path.abspath(str(path)))


def _within(path: str | Path, root: str | Path) -> bool:
    path_text = _real(path)
    root_text = _real(root)
    try:
        return os.path.commonpath([path_text, root_text]) == root_text
    except (OSError, ValueError):
        return False


def install_roots(
    *,
    executable: str | Path | None = None,
    frozen: bool | None = None,
) -> tuple[Path, ...]:
    """Return the packaged Aigis install directory, when running frozen.

    The sidecar lives at ``<install>/resources/sidecar/<name>/<name>.exe``.
    Protecting the install root stops the agent from replacing the executable,
    daemon or app bundle even if the user opens that directory as the project.
    In a source checkout ``sys.frozen`` is false, so nothing is added here.
    """
    is_frozen = bool(getattr(sys, "frozen", False)) if frozen is None else frozen
    if not is_frozen:
        return ()
    raw = sys.executable if executable is None else str(executable)
    try:
        exe = Path(raw).expanduser().resolve()
    except (OSError, ValueError):
        return ()
    for parent in exe.parents:
        if parent.name.casefold() == "resources":
            return (parent.parent,)
    return (exe.parent,)


def sensitive_roots(
    *,
    env: dict[str, str] | None = None,
    home: str | Path | None = None,
) -> tuple[Path, ...]:
    """Return directories/files that must never be exposed to the agent."""
    values = os.environ if env is None else env
    home_path = Path(home) if home is not None else Path.home()
    roots: list[Path] = [home_path / ".claude", home_path / ".claude.json"]

    for base_name in ("APPDATA", "LOCALAPPDATA"):
        base = values.get(base_name)
        if base:
            for app_name in APP_NAMES:
                roots.append(Path(base) / app_name)

    # Claude Code and Aigis state can be redirected. Protect those locations
    # as well; the packaged install directory is derived from the sidecar.
    for var in (
        "CLAUDE_CONFIG_DIR",
        "CLAUDE_HOME",
        *(f"{prefix}_CLAUDE_HOME" for prefix in ENV_PREFIXES),
        *(f"{prefix}_USER_DATA_DIR" for prefix in ENV_PREFIXES),
    ):
        value = values.get(var)
        if value:
            roots.append(Path(value))

    roots.extend(install_roots())

    unique: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        key = _real(root)
        if key not in seen:
            seen.add(key)
            unique.append(root)
    return tuple(unique)


def is_sensitive_path(
    path: str | Path,
    *,
    env: dict[str, str] | None = None,
    home: str | Path | None = None,
) -> bool:
    """True when ``path`` is inside a protected Aigis/Claude state location."""
    for root in sensitive_roots(env=env, home=home):
        if _within(path, root):
            return True
    return False


def contains_sensitive_path(
    path: str | Path,
    *,
    env: dict[str, str] | None = None,
    home: str | Path | None = None,
) -> bool:
    """True when a directory read would traverse a protected location.

    This is used for Read/Glob/Grep roots. Reading a parent directory such as
    the home directory would otherwise be able to enumerate ``~/.claude``.
    """
    for root in sensitive_roots(env=env, home=home):
        if _within(root, path):
            return True
    return False


def describe_sensitive_path(
    path: str | Path,
    *,
    env: dict[str, str] | None = None,
    home: str | Path | None = None,
) -> str | None:
    """Return the matching protected root, if any, for diagnostics."""
    for root in sensitive_roots(env=env, home=home):
        if _within(path, root):
            return str(root)
    return None
