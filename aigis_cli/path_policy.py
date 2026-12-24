"""Shared filesystem-boundary helpers.

Gate, Bash policy and the workspace registry must agree on what "inside a
project" and "inside a control-plane path" mean.  This module keeps the
Windows-specific handling in one place: realpath/junction resolution, case
normalization, path-component normalization and containment checks.

It has no daemon imports so it can be used from tests and helper processes.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path

# Files that configure the agent runtime rather than project content.  These
# stay human-managed even when the current turn has a write lease.
CONTROL_PLANE_FILE_NAMES = frozenset({".mcp.json"})
CLAUDE_SETTINGS_FILE_NAMES = frozenset({"settings.json", "settings.local.json"})
CLAUDE_DIR_NAME = ".claude"

_REMOTE_DRIVE_CACHE: dict[str, bool] = {}


def _is_remote_windows_drive(drive: str) -> bool:
    """Return True for a mapped network drive (DRIVE_REMOTE)."""
    key = drive.upper()
    cached = _REMOTE_DRIVE_CACHE.get(key)
    if cached is not None:
        return cached
    remote = False
    if os.name == "nt":
        try:
            import ctypes

            drive_type = ctypes.windll.kernel32.GetDriveTypeW(f"{key}\\")
            remote = drive_type == 4  # DRIVE_REMOTE
        except (AttributeError, OSError, ValueError):
            remote = False
    _REMOTE_DRIVE_CACHE[key] = remote
    return remote


def is_network_path(path: str | Path) -> bool:
    """True for UNC paths, mapped network drives and ``\\?\\UNC`` paths.

    Network projects need identity and ACL design; the current application
    layer only supports local projects, so callers deny these targets rather
    than treating a path string as an authorization boundary.
    """
    text = os.fspath(path)
    if not text:
        return False
    lowered = text.replace("/", "\\").lower()
    if lowered.startswith("\\\\?\\unc\\"):
        return True
    if lowered.startswith("\\\\?\\"):
        # Extended-length local path, e.g. \\?\D:\project.
        text = text[4:]
    if text.startswith("\\\\") or text.startswith("//"):
        return True
    drive, _ = os.path.splitdrive(text)
    if drive.startswith("\\\\") or drive.startswith("//"):
        return True
    if os.name == "nt" and len(drive) == 2 and drive[1] == ":":
        return _is_remote_windows_drive(drive)
    return False


def resolve_path(
    value: str | Path | None,
    *,
    base: str | Path | None = None,
) -> Path | None:
    """Resolve a path without requiring it to exist.

    ``Path.resolve(strict=False)`` follows existing symlinks and Windows
    junctions.  An unresolved path is rejected instead of falling back to a
    string comparison.
    """
    if isinstance(value, str) and not value.strip():
        return None
    if value is None:
        return None
    try:
        path = Path(value)
        if not path.is_absolute():
            path = Path(base or Path.cwd()) / path
        return path.expanduser().resolve(strict=False)
    except (OSError, RuntimeError, ValueError):
        return None


def path_key(path: str | Path) -> str:
    """Return a case-normalized absolute key for containment comparisons."""
    return os.path.normcase(os.path.abspath(os.fspath(path)))


def is_within(path: str | Path, root: str | Path) -> bool:
    """True when ``path`` is the root itself or below it."""
    path_text = path_key(path)
    root_text = path_key(root)
    try:
        return os.path.commonpath([path_text, root_text]) == root_text
    except (OSError, ValueError):
        return False


def is_within_any(path: str | Path, roots: Iterable[str | Path]) -> bool:
    return any(is_within(path, root) for root in roots)


def relative_parts(
    path: str | Path,
    root: str | Path,
) -> tuple[str, ...] | None:
    """Return path components below ``root``, or ``None`` when outside."""
    if not is_within(path, root):
        return None
    try:
        relative = os.path.relpath(path_key(path), path_key(root))
    except (OSError, ValueError):
        return None
    if relative in (".", ""):
        return ()
    return tuple(Path(relative).parts)


def normalize_component(part: str) -> str:
    """Normalize a Windows path component before policy comparison.

    Windows ignores trailing dots/spaces and treats ``name:stream`` as an
    alternate data stream.  Normalizing each component prevents bypasses such
    as ``.aigis.`` or ``.aigis:secret``.
    """
    return part.rstrip(" .").split(":", 1)[0].casefold()


def has_protected_component(
    path: str | Path,
    root: str | Path,
    names: Iterable[str],
) -> bool:
    """True when any path component below ``root`` is in ``names``."""
    parts = relative_parts(path, root)
    if not parts:
        return False
    protected = {name.casefold() for name in names}
    return any(normalize_component(part) in protected for part in parts)


def is_control_plane_path(
    path: str | Path,
    root: str | Path,
    *,
    dir_names: Iterable[str],
) -> bool:
    """True for state directories and human-managed agent configuration.

    This covers ``.aigis``/``.aegis``/``.agentsafe`` at any depth, ``.git``
    when supplied by the caller, project ``.mcp.json`` and
    ``.claude/settings*.json``.  The whole ``.claude`` directory is not
    blocked because project skills and rules remain ordinary project content.
    """
    parts = relative_parts(path, root)
    if not parts:
        return False
    normalized = [normalize_component(part) for part in parts]
    protected_dirs = {name.casefold() for name in dir_names}
    if any(part in protected_dirs for part in normalized):
        return True
    name = normalized[-1]
    if name in CONTROL_PLANE_FILE_NAMES:
        return True
    if CLAUDE_DIR_NAME in normalized and name in CLAUDE_SETTINGS_FILE_NAMES:
        return True
    return False


def is_control_plane_path_any(
    path: str | Path,
    roots: Iterable[str | Path],
    *,
    dir_names: Iterable[str],
) -> bool:
    return any(
        is_control_plane_path(path, root, dir_names=dir_names)
        for root in roots
    )


def dedupe_roots(
    roots: Iterable[str | Path],
) -> tuple[Path, ...]:
    """Resolve and de-duplicate project roots in their original order."""
    result: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        resolved = resolve_path(root)
        if resolved is None:
            continue
        key = path_key(resolved)
        if key in seen:
            continue
        seen.add(key)
        result.append(resolved)
    return tuple(result)
