#!/usr/bin/env python3
"""Deterministic human handoff exporter for Aigis.

This module reads a project's ``.aigis/conversations.db`` in read-only mode
and writes a small, human-readable projection under ``handoff/``. It never
calls a model, never writes the source database, never applies a Team Guard
proposal, and never executes generated content.

The exporter is intentionally conservative:

* facts come from the ledger and the event stream;
* prompts, assistant text, thinking, tool inputs/results and file contents are
  not copied into the handoff;
* absolute paths and common credential shapes are redacted;
* existing human-maintained files are not overwritten unless ``--force`` is
  supplied.

Run from the repository root::

    python -m aigis_cli.handoff --project-root <project-dir>
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import sqlite3
import stat
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Iterable

from aigis_cli.user_messages import tag_message, user_message

GENERATED_MARKER = (
    "<!-- aigis-handoff:generated; do not edit; rerun the exporter -->"
)
GENERATOR_NAME = "aigis-handoff"
GENERATOR_VERSION = "0.1.0"
SCHEMA_VERSION = 1
STATE_DIR_NAMES = (".aigis", ".aegis", ".agentsafe")
MAX_EVENTS = 50000
MAX_CHANGES = 10000
MAX_TEXT = 500

TRACE_EVENT_TYPES = {
    "user_message",
    "turn_started",
    "turn_ended",
    "gate_decision",
    "file_changed",
    "error",
    "route_fallback",
    "route_exhausted",
    "session_rebuilt",
    "claude_exit",
    "full_trust_enabled",
    "full_trust_expired",
    "full_trust_revoked",
}

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
            re.DOTALL,
        ),
        "[redacted private key]",
    ),
    (
        re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{16,}\b"),
        "[redacted token]",
    ),
    (
        re.compile(r"\bgithub_pat_[A-Za-z0-9_]{16,}\b"),
        "[redacted token]",
    ),
    (
        re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
        "[redacted key]",
    ),
    (
        re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
        "[redacted key]",
    ),
    (
        re.compile(
            r"(?i)\b(api[_-]?key|token|secret|password|passwd|authorization)\b"
            r"\s*[:=]\s*[^\s,;]+"
        ),
        r"\1=[redacted]",
    ),
    (
        re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._-]{10,}\b"),
        "Bearer [redacted]",
    ),
    (
        re.compile(r"\b[A-Za-z]:[\\/][^\s\"'<>|]+"),
        "<absolute path>",
    ),
    (
        re.compile(
            r"(?<![\w:])/(?:home|Users|root|etc|var|tmp|opt|usr|mnt|"
            r"private|srv|workspace|projects)(?:/[^\s\"'<>|:]+)+"
        ),
        "<absolute path>",
    ),
    (
        re.compile(r"\\\\[^\s\"'<>|]+"),
        "<unc path>",
    ),
    (
        re.compile(r"(?<!:)//[^\s\"'<>|]+"),
        "<unc path>",
    ),
    (
        re.compile(r"file:///[^\s\"'<>|]+"),
        "<file url>",
    ),
)


class HandoffError(RuntimeError):
    """A user-visible export error."""

    code = "handoff"
    status = 400


class HandoffInvalidRequestError(HandoffError):
    """The request or an explicitly selected conversation is invalid."""

    code = "invalid_request"
    status = 400


class HandoffReadOnlyError(HandoffError):
    """The project is attached read-only and cannot own a handoff."""

    code = "read_only"
    status = 400


class HandoffUnsafePathError(HandoffError):
    """The output path is sensitive or does not stay inside the project."""

    code = "unsafe_path"
    status = 400


class HandoffTurnRunningError(HandoffError):
    """A turn is using the same conversation; a half-turn export is refused."""

    code = "turn_running"
    status = 409


class HandoffTargetExistsError(HandoffError):
    """A target exists and was not written by the handoff generator."""

    code = "handoff_exists"
    status = 409


def _fail(
    cls: type[HandoffError],
    code: str,
    **params: object,
) -> HandoffError:
    """Build an export error with its user-visible localization payload."""
    message = user_message(f"handoff.{code}", **params)
    exc = cls(message.raw)
    return tag_message(exc, message)  # type: ignore[return-value]


@dataclass
class FileView:
    path: str
    change_type: str
    added: int
    removed: int
    before_exists: bool
    after_exists: bool
    can_revert: bool
    reverted: bool
    truncated: bool
    tool: str
    group_ids: list[str]
    change_ids: list[str]
    first_change_id: str
    last_change_id: str


@dataclass
class GroupView:
    key: str
    kind: str
    turn_index: int | None
    started_at: str
    latest_at: str
    files: list[FileView]
    reverted: bool
    partially_reverted: bool
    can_revert: bool


# -- small helpers ----------------------------------------------------------


def _now(value: datetime | str | None) -> datetime:
    if value is None:
        return datetime.now(timezone.utc)
    if isinstance(value, str):
        text = value.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        parsed = datetime.fromisoformat(text)
    else:
        parsed = value
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="seconds").replace(
        "+00:00", "Z"
    )


def _date_from_iso(value: Any, fallback: str) -> str:
    text = str(value or "")
    if len(text) >= 10 and text[4:5] == "-" and text[7:8] == "-":
        return text[:10]
    return fallback


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_bool(value: Any) -> bool:
    return bool(value)


def _row_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {key: row[key] for key in row.keys()}


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (name,),
    ).fetchone()
    return row is not None


def _table_columns(conn: sqlite3.Connection, name: str) -> set[str]:
    try:
        rows = conn.execute(f"PRAGMA table_info({name})").fetchall()
    except sqlite3.Error:
        return set()
    return {str(row[1]) for row in rows}


def _state_db_path(project_root: Path) -> Path:
    for name in STATE_DIR_NAMES:
        candidate = project_root / name / "conversations.db"
        if candidate.is_file():
            return candidate
    return project_root / STATE_DIR_NAMES[0] / "conversations.db"


def _open_read_only(db: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only=ON")
    return conn


def _is_within(path: Path, root: Path) -> bool:
    try:
        path_text = os.path.normcase(os.path.abspath(str(path)))
        root_text = os.path.normcase(os.path.abspath(str(root)))
        return os.path.commonpath([path_text, root_text]) == root_text
    except (OSError, ValueError):
        return False


def _is_link(path: Path) -> bool:
    """True for symlinks and Windows directory junctions.

    ``Path.is_symlink()`` returns False for junctions on Windows, while
    ``resolve()`` still follows them. The daemon writer must reject both.
    """
    try:
        info = path.lstat()
    except OSError:
        return False
    if stat.S_ISLNK(info.st_mode):
        return True
    attributes = getattr(info, "st_file_attributes", 0)
    return bool(
        attributes & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    )


def _link_between(path: Path, root: Path) -> bool:
    """True when ``path`` or one of its parents is a link.

    Paths inside the project start at the (already resolved) project root.
    External CLI outputs are walked from the filesystem anchor so a link in a
    parent directory is not silently followed.
    """
    absolute = path.absolute()
    try:
        relative = absolute.relative_to(root)
        current = root
    except ValueError:
        current = Path(absolute.anchor)
        relative = absolute.relative_to(current)
    for part in relative.parts:
        current = current / part
        if _is_link(current):
            return True
    return False


def _validate_output(
    project_root: Path,
    output: Path,
    *,
    restrict_to_project: bool = False,
) -> Path:
    raw = output.expanduser()
    if _link_between(raw, project_root):
        raise _fail(HandoffUnsafePathError, "symlink_output")
    resolved = raw.resolve(strict=False)
    if resolved == project_root:
        raise _fail(HandoffError, "output_is_project_root")
    if restrict_to_project and not _is_within(resolved, project_root):
        raise _fail(HandoffUnsafePathError, "output_outside_project")
    if resolved.exists() and not resolved.is_dir():
        try:
            shown = resolved.relative_to(project_root).as_posix()
        except ValueError:
            shown = resolved.name
        raise _fail(HandoffError, "output_not_directory", path=shown)
    for name in STATE_DIR_NAMES:
        if _is_within(resolved, project_root / name):
            raise _fail(HandoffError, "output_in_state_dir", name=name)
    if _is_within(resolved, project_root / ".git"):
        raise _fail(HandoffError, "output_in_git")
    return resolved


def _safe_path(value: Any) -> str:
    text = str(value or "").strip().replace("\\", "/")
    if not text:
        return "<empty path>"
    lowered = text.lower()
    if (
        lowered.startswith("//")
        or text.startswith("/")
        or re.match(r"^[a-z]:/", lowered)
        or re.match(r"^[a-z]:", lowered)
    ):
        return "<external path>"
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        return "<unsafe path>"
    clean = "/".join(parts)
    if len(clean) > 240:
        clean = clean[:237] + "..."
    return clean


def redact_text(
    value: Any,
    *,
    project_root: str | Path | None = None,
    limit: int = MAX_TEXT,
    collapse_whitespace: bool = True,
) -> str:
    """Redact known roots, credentials and absolute-path spellings in text.

    ``collapse_whitespace`` keeps error messages on one line. Trace readers
    can set it to ``False`` so event boundaries survive. This is best-effort
    redaction, not a sandbox: the caller must still not return arbitrary file
    contents or assume every secret shape is covered.
    """
    text = _replace_known_roots(str(value or ""), project_root)
    for pattern, replacement in _SECRET_PATTERNS:
        text = pattern.sub(replacement, text)
    if collapse_whitespace:
        text = text.replace("\r", " ").replace("\n", " ").strip()
    else:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    if len(text) > limit:
        text = text[: limit - 1] + "…"
    return text


def _safe_text(value: Any, *, limit: int = MAX_TEXT) -> str:
    return redact_text(value, limit=limit)


def _known_redaction_roots(
    project_root: str | Path | None,
) -> list[tuple[Path, str]]:
    """Known roots whose full spelling should not survive in text.

    Replacing a root before the generic patterns matters when a user name or
    installation directory contains spaces: a whitespace-based fallback would
    otherwise leave the tail of the path behind. The project root is kept as a
    distinct placeholder; the others are environment locations, not project
    facts.
    """
    entries: list[tuple[Path, str]] = []

    def add(path: Path, placeholder: str) -> None:
        try:
            path = path.expanduser()
        except (OSError, RuntimeError):
            return
        text = str(path)
        # Never replace a filesystem anchor as if it were a project or home
        # path; doing so would erase most of the message. Windows-style roots
        # are still recognized when the tests run on a POSIX host.
        windows_path = PureWindowsPath(text)
        if not text or text == (path.anchor or windows_path.anchor):
            return
        if not path.is_absolute() and not (
            windows_path.drive and windows_path.root
        ):
            return
        entries.append((path, placeholder))

    if project_root is not None:
        add(Path(project_root), "<project>")
    try:
        add(Path.home(), "<home>")
    except (OSError, RuntimeError):
        pass
    for name, placeholder in (
        ("APPDATA", "<appdata>"),
        ("LOCALAPPDATA", "<localappdata>"),
        ("TEMP", "<temp>"),
        ("TMP", "<temp>"),
        ("USERPROFILE", "<home>"),
    ):
        value = os.environ.get(name)
        if value:
            add(Path(value), placeholder)
    if getattr(sys, "frozen", False):
        try:
            from aigis_cli.sensitive_paths import install_roots

            for root in install_roots():
                add(Path(root), "<install>")
        except Exception:
            pass
    return entries


def _replace_known_roots(
    text: str,
    project_root: str | Path | None,
) -> str:
    roots = _known_redaction_roots(project_root)
    roots.sort(key=lambda item: len(str(item[0])), reverse=True)
    flags = re.IGNORECASE if os.name == "nt" else 0
    seen: set[tuple[str, str]] = set()
    for root, placeholder in roots:
        for candidate in (str(root), root.as_posix()):
            if not candidate:
                continue
            key = (candidate.casefold() if flags else candidate, placeholder)
            if key in seen:
                continue
            seen.add(key)
            text = re.sub(re.escape(candidate), placeholder, text, flags=flags)
    return text


def redact_error_text(
    value: Any,
    *,
    project_root: str | Path | None = None,
    limit: int = MAX_TEXT,
) -> str:
    """Return an error message safe to send over the control channel.

    Known roots (project, home, AppData/LocalAppData/Temp, install root) are
    replaced before the generic path patterns. This covers forward-slash and
    POSIX spellings and prevents a spaced user-name segment under a known root
    from leaking its tail. The same credential and absolute-path patterns used
    by the generated files are then applied. This is redaction, not a sandbox:
    the caller still must not return arbitrary file contents.
    """
    return redact_text(
        value,
        project_root=project_root,
        limit=limit,
        collapse_whitespace=True,
    )


def _md_cell(value: Any) -> str:
    text = _safe_text(value)
    return html.escape(text, quote=False).replace("|", "\\|")


def _md_code(value: Any) -> str:
    text = str(value or "").replace("`", "'").replace("\n", " ")
    if len(text) > 240:
        text = text[:237] + "..."
    return f"`{text}`"


def _fmt_ts(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return "-"
    if "T" in text and len(text) >= 19:
        text = text[:10] + " " + text[11:19]
    return text.replace("+00:00", "Z")


def _slug(value: str, limit: int = 48) -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value)).strip("-")
    return (clean[:limit] or "group").strip("-")


def _kind_label(group: GroupView) -> str:
    if group.kind == "agent_turn":
        return f"turn {group.turn_index}" if group.turn_index is not None else "Agent 轮次"
    if group.kind == "human_edit":
        return "Team Guard 人工应用" if group.key.startswith("team-guard:") else "人工修改"
    if group.kind == "revert":
        return "回退记录"
    return "Agent（无轮次）"


def _status_label(group: GroupView) -> str:
    if group.reverted:
        return "已回退"
    if group.partially_reverted:
        return "部分回退"
    return "未回退"


def _change_type(change: dict[str, Any]) -> str:
    old_exists = _as_bool(change.get("old_exists"))
    new_exists = _as_bool(change.get("new_exists"))
    if not old_exists and new_exists:
        return "新增"
    if old_exists and not new_exists:
        return "删除"
    if old_exists and new_exists:
        return "修改"
    return "其他"


def _is_english_locale(locale: str) -> bool:
    return str(locale or "").strip().lower().startswith("en")


def _template_locale(locale: str) -> str:
    """Return the template language that this export actually uses.

    Only two template sets exist; any ``en*`` input selects the English set.
    The manifest records this effective value instead of the raw request so
    it always matches the Markdown that was written.
    """
    return "en-US" if _is_english_locale(locale) else "zh-CN"


def _kind_label_en(group: GroupView) -> str:
    if group.kind == "agent_turn":
        return f"turn {group.turn_index}" if group.turn_index is not None else "Agent turn"
    if group.kind == "human_edit":
        return (
            "Team Guard human apply"
            if group.key.startswith("team-guard:")
            else "Human edit"
        )
    if group.kind == "revert":
        return "Revert record"
    return "Agent (untracked turn)"


def _status_label_en(group: GroupView) -> str:
    if group.reverted:
        return "Reverted"
    if group.partially_reverted:
        return "Partially reverted"
    return "Not reverted"


def _change_type_label_en(value: Any) -> str:
    return {
        "新增": "Added",
        "删除": "Deleted",
        "修改": "Modified",
        "其他": "Other",
    }.get(str(value or ""), str(value or ""))


def _decision_label_en(value: Any) -> str:
    return {
        "allow": "Allow",
        "deny": "Deny",
        "放行": "Allow",
        "拒绝": "Deny",
    }.get(str(value or ""), str(value or ""))


def _group_key(change: dict[str, Any]) -> tuple[str, str, int | None]:
    tool = str(change.get("tool") or "")
    actor = str(change.get("actor") or "agent")
    change_id = str(change.get("id") or "")
    group_id = str(change.get("group_id") or "")
    turn_index = change.get("turn_index")
    if tool == "Revert":
        if group_id:
            return f"revert-group:{group_id}", "revert", None
        return f"revert:{change_id}", "revert", None
    if actor == "user":
        if tool == "TeamGuard" and group_id:
            return f"team-guard:{group_id}", "human_edit", None
        if tool == "Editor":
            return f"human:{change_id}", "human_edit", None
        return f"user:{change_id}", "human_edit", None
    if isinstance(turn_index, int):
        return f"turn:{turn_index}", "agent_turn", turn_index
    if group_id:
        return f"agent-group:{group_id}", "agent_other", None
    return f"agent:{change_id}", "agent_other", None


# -- data loading -----------------------------------------------------------


def _load_conversation(
    conn: sqlite3.Connection,
    conversation_id: str | None,
) -> dict[str, Any]:
    if not _table_exists(conn, "conversations"):
        raise _fail(HandoffError, "invalid_database")
    if conversation_id:
        row = conn.execute(
            """
            SELECT id, created_at, updated_at, focus_root
              FROM conversations
             WHERE id = ?
            """,
            (str(conversation_id),),
        ).fetchone()
    else:
        row = conn.execute(
            """
            SELECT id, created_at, updated_at, focus_root
              FROM conversations
             ORDER BY updated_at DESC, created_at DESC
             LIMIT 1
            """
        ).fetchone()
    if row is None:
        if conversation_id:
            raise _fail(HandoffInvalidRequestError, "conversation_not_found")
        raise _fail(HandoffError, "no_conversation")
    return _row_dict(row)


def _load_changes(
    conn: sqlite3.Connection,
    conversation_id: str,
) -> list[dict[str, Any]]:
    if not _table_exists(conn, "changes"):
        return []
    columns = _table_columns(conn, "changes")
    optional = {
        "actor": "'agent'",
        "reverts_change_id": "NULL",
        "old_sha256": "NULL",
        "new_sha256": "NULL",
        "snapshot_version": "1",
        "group_id": "NULL",
        "revert_batch_id": "NULL",
    }
    select_extra = "".join(
        f", COALESCE({expr}, {expr}) AS {name}"
        for name, expr in optional.items()
        if name not in columns
    )
    rows = conn.execute(
        f"""
        SELECT * FROM (
            SELECT rowid AS change_rowid, * {select_extra}
              FROM changes
             WHERE conversation_id = ?
             ORDER BY created_at DESC, rowid DESC
             LIMIT ?
        )
        ORDER BY created_at ASC, change_rowid ASC
        """,
        (conversation_id, MAX_CHANGES),
    ).fetchall()
    changes: list[dict[str, Any]] = []
    for row in rows:
        data = _row_dict(row)
        data["snapshot_version"] = _as_int(data.get("snapshot_version"), 1)
        data["actor"] = str(data.get("actor") or "agent")
        data["tool"] = str(data.get("tool") or "")
        data["path"] = str(data.get("path") or "")
        data["turn_index"] = (
            _as_int(data["turn_index"])
            if data.get("turn_index") is not None
            else None
        )
        changes.append(data)
    return changes


def _load_events(
    conn: sqlite3.Connection,
    conversation_id: str,
) -> list[dict[str, Any]]:
    if not _table_exists(conn, "events"):
        return []
    placeholders = ",".join("?" for _ in TRACE_EVENT_TYPES)
    rows = conn.execute(
        f"""
        SELECT * FROM (
            SELECT seq, ts, type, data_json
              FROM events
             WHERE conversation_id = ?
               AND type IN ({placeholders})
             ORDER BY seq DESC
             LIMIT ?
        )
        ORDER BY seq ASC
        """,
        (conversation_id, *sorted(TRACE_EVENT_TYPES), MAX_EVENTS),
    ).fetchall()
    events: list[dict[str, Any]] = []
    for row in rows:
        try:
            data = json.loads(row["data_json"])
        except (TypeError, json.JSONDecodeError):
            data = {}
        if not isinstance(data, dict):
            data = {}
        events.append(
            {
                "seq": _as_int(row["seq"]),
                "ts": str(row["ts"] or ""),
                "type": str(row["type"] or ""),
                "data": data,
            }
        )
    return events


def _load_turns(
    conn: sqlite3.Connection,
    conversation_id: str,
) -> dict[int, dict[str, Any]]:
    if not _table_exists(conn, "turns"):
        return {}
    rows = conn.execute(
        """
        SELECT turn_index, access_mode, started_at, ended_at, result_json
          FROM turns
         WHERE conversation_id = ?
         ORDER BY turn_index ASC
        """,
        (conversation_id,),
    ).fetchall()
    turns: dict[int, dict[str, Any]] = {}
    for row in rows:
        data = _row_dict(row)
        index = _as_int(data.get("turn_index"), -1)
        if index < 0:
            continue
        try:
            result = json.loads(data.get("result_json") or "{}")
        except (TypeError, json.JSONDecodeError):
            result = {}
        data["result"] = result if isinstance(result, dict) else {}
        turns[index] = data
    return turns


def _event_turn_index(event: dict[str, Any]) -> int | None:
    data = event.get("data")
    if not isinstance(data, dict):
        return None
    event_type = event.get("type")
    if event_type == "user_message":
        value = data.get("turn_index")
    elif event_type in {"turn_started", "turn_ended"}:
        state = data.get("state")
        value = state.get("turn_index") if isinstance(state, dict) else None
    elif event_type == "gate_decision":
        value = data.get("turn_index")
    elif event_type == "file_changed":
        change = data.get("change")
        value = change.get("turn_index") if isinstance(change, dict) else None
    else:
        value = None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _events_by_turn(events: Iterable[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    grouped: dict[int, list[dict[str, Any]]] = {}
    current: int | None = None
    for event in events:
        explicit = _event_turn_index(event)
        if explicit is not None:
            current = explicit
        target = explicit if explicit is not None else current
        if target is not None:
            grouped.setdefault(target, []).append(event)
        if event.get("type") == "turn_ended" and explicit is not None:
            current = None
    return grouped


def _build_groups(changes: list[dict[str, Any]]) -> list[GroupView]:
    reverted_source_ids = {
        str(change.get("reverts_change_id"))
        for change in changes
        if str(change.get("tool") or "") == "Revert"
        and change.get("reverts_change_id")
    }
    grouped: dict[str, dict[str, Any]] = {}
    for change in changes:
        key, kind, turn_index = _group_key(change)
        group = grouped.setdefault(
            key,
            {
                "key": key,
                "kind": kind,
                "turn_index": turn_index,
                "changes": [],
            },
        )
        group["changes"].append(change)

    groups: list[GroupView] = []
    for group in grouped.values():
        raw_changes: list[dict[str, Any]] = group["changes"]
        per_path: dict[str, list[dict[str, Any]]] = {}
        for change in raw_changes:
            per_path.setdefault(str(change.get("path") or ""), []).append(change)
        files: list[FileView] = []
        for path, path_changes in per_path.items():
            first = path_changes[0]
            last = path_changes[-1]
            change_ids = [str(item.get("id") or "") for item in path_changes]
            group_ids = sorted(
                {
                    str(item.get("group_id"))
                    for item in path_changes
                    if item.get("group_id")
                }
            )
            can_revert = all(
                _as_int(item.get("snapshot_version"), 1) >= 2
                and not _as_bool(item.get("truncated"))
                for item in path_changes
            )
            reverted = any(
                str(item.get("id") or "") in reverted_source_ids
                for item in path_changes
            )
            files.append(
                FileView(
                    path=path,
                    change_type=_change_type(
                        {"old_exists": first.get("old_exists"), "new_exists": last.get("new_exists")}
                    ),
                    added=sum(_as_int(item.get("added")) for item in path_changes),
                    removed=sum(_as_int(item.get("removed")) for item in path_changes),
                    before_exists=_as_bool(first.get("old_exists")),
                    after_exists=_as_bool(last.get("new_exists")),
                    can_revert=can_revert,
                    reverted=reverted,
                    truncated=any(_as_bool(item.get("truncated")) for item in path_changes),
                    tool=str(last.get("tool") or ""),
                    group_ids=group_ids,
                    change_ids=change_ids,
                    first_change_id=str(first.get("id") or ""),
                    last_change_id=str(last.get("id") or ""),
                )
            )
        files.sort(key=lambda item: item.path)
        reverted_count = sum(1 for item in files if item.reverted)
        groups.append(
            GroupView(
                key=group["key"],
                kind=group["kind"],
                turn_index=group["turn_index"],
                started_at=str(raw_changes[0].get("created_at") or ""),
                latest_at=str(raw_changes[-1].get("created_at") or ""),
                files=files,
                reverted=bool(files) and reverted_count == len(files),
                partially_reverted=0 < reverted_count < len(files),
                can_revert=bool(files) and all(item.can_revert for item in files),
            )
        )
    groups.sort(key=lambda item: (item.latest_at, item.key), reverse=True)
    return groups


def _latest_turn(
    turns: dict[int, dict[str, Any]],
    changes: list[dict[str, Any]],
    events_by_turn: dict[int, list[dict[str, Any]]],
) -> int | None:
    if turns:
        return max(turns)
    change_turns = [
        _as_int(change.get("turn_index"))
        for change in changes
        if change.get("turn_index") is not None
    ]
    if change_turns:
        return max(change_turns)
    if events_by_turn:
        return max(events_by_turn)
    return None


def _trace_summary(
    events: list[dict[str, Any]],
    turn: dict[str, Any] | None,
    *,
    english: bool = False,
) -> dict[str, Any]:
    gate_allowed = 0
    gate_denied = 0
    gate_rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    access_mode = str((turn or {}).get("access_mode") or "")
    allow_writes: bool | None = None
    started_at = str((turn or {}).get("started_at") or "")
    ended_at = str((turn or {}).get("ended_at") or "")
    result = (turn or {}).get("result") if isinstance((turn or {}).get("result"), dict) else {}
    usage = result.get("usage") if isinstance(result.get("usage"), dict) else None

    for event in events:
        event_type = str(event.get("type") or "")
        data = event.get("data") if isinstance(event.get("data"), dict) else {}
        if event_type == "user_message":
            if isinstance(data.get("allow_writes"), bool):
                allow_writes = data["allow_writes"]
        elif event_type == "turn_started":
            state = data.get("state") if isinstance(data.get("state"), dict) else {}
            if state.get("access_mode"):
                access_mode = str(state.get("access_mode"))
        elif event_type == "gate_decision":
            decision = str(data.get("decision") or "").lower()
            allowed = decision == "allow"
            if allowed:
                gate_allowed += 1
            else:
                gate_denied += 1
            gate_rows.append(
                {
                    "seq": _as_int(event.get("seq")),
                    "ts": str(event.get("ts") or ""),
                    "decision": "放行" if allowed else "拒绝",
                    "tool": str(data.get("tool") or ""),
                    "code": str(data.get("aigisCode") or ""),
                    "reason": _safe_text(data.get("reason"), limit=300),
                }
            )
        elif event_type in {"error", "route_fallback", "route_exhausted", "session_rebuilt", "claude_exit"}:
            if event_type == "error":
                message = data.get("message")
            elif event_type == "route_fallback":
                from_label = data.get("from_profile_name") or (
                    "current profile" if english else "当前配置"
                )
                to_label = data.get("to_profile_name") or (
                    "next profile" if english else "下一配置"
                )
                reason = data.get("reason") or "error"
                message = (
                    f"{from_label} → {to_label} ({reason})"
                    if english
                    else f"{from_label} → {to_label}（{reason}）"
                )
            elif event_type == "route_exhausted":
                message = data.get("message") or data.get("reason")
            elif event_type == "session_rebuilt":
                message = data.get("reason")
            else:
                message = f"code={data.get('code')}"
            errors.append(
                {
                    "seq": _as_int(event.get("seq")),
                    "ts": str(event.get("ts") or ""),
                    "type": event_type,
                    "message": _safe_text(message),
                }
            )
    if turn:
        for key in ("started_at", "ended_at", "access_mode"):
            if turn.get(key):
                if key == "started_at":
                    started_at = str(turn[key])
                elif key == "ended_at":
                    ended_at = str(turn[key])
                elif key == "access_mode":
                    access_mode = str(turn[key])
    return {
        "gate_allowed": gate_allowed,
        "gate_denied": gate_denied,
        "gates": gate_rows,
        "errors": errors,
        "access_mode": access_mode,
        "allow_writes": allow_writes,
        "started_at": started_at,
        "ended_at": ended_at,
        "result": result,
        "usage": usage,
    }


def _git_state(project_root: Path) -> tuple[str | None, bool | None]:
    try:
        head = subprocess.run(
            ["git", "-C", str(project_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if head.returncode != 0:
            return None, None
        commit = head.stdout.strip() or None
        status = subprocess.run(
            [
                "git",
                "-C",
                str(project_root),
                "status",
                "--porcelain",
                "--untracked-files=no",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
        return commit, dirty
    except (OSError, subprocess.SubprocessError):
        return None, None


# -- rendering --------------------------------------------------------------


def _render_current(
    *,
    project: str,
    source_db: str,
    conversation: dict[str, Any],
    latest_turn: int | None,
    focus_turn: int | None,
    focus_group: GroupView | None,
    groups: list[GroupView],
    changes_rel: str | None,
    trace_rel: str | None,
    trace: dict[str, Any] | None,
    generated_at: str,
    git_head: str | None,
    git_dirty: bool | None,
    latest_event_seq: int,
    latest_change: dict[str, Any] | None,
) -> str:
    conv_short = str(conversation.get("id") or "")[:8]
    lines = [
        GENERATED_MARKER,
        "",
        "# Aigis 当前交接",
        "",
        f"> 生成时间：{generated_at}",
        f"> 生成器：{GENERATOR_NAME} {GENERATOR_VERSION}（确定性投影，不含 AI 摘要）",
        f"> 来源：`{source_db}`（只读）",
        f"> 项目：{_md_code(project)} · 会话：`{conv_short}`",
        "",
        "> 本地化：标题、表头和固定标签使用中文模板。",
        "> 原始数据：路径、变更组标识、提交和记录文本按账本原文保留，未做机器翻译。",
        "",
        "> 本文是账本与事件流的投影，不是安全审计，也不是审批入口。",
        "> Team Guard 的预览、应用和拒绝仍只能在 Aigis 主窗口通过 Electron IPC 完成。",
        "",
        "## 一屏结论",
        "",
        "| 项目 | 状态 |",
        "| --- | --- |",
        f"| 最新轮次 | {latest_turn if latest_turn is not None else '无记录'} |",
        f"| 本次焦点 | {focus_turn if focus_turn is not None else '无轮次'} |",
        f"| 最近变更组 | {len(groups)} 组（这里展示最近 {min(5, len(groups))} 组） |",
        f"| 最近事件序号 | {latest_event_seq or '无记录'} |",
        f"| Git | {_md_cell(git_head[:12] if git_head else '未检测到 Git')}"
        f"{' · 有未提交修改' if git_dirty else ''} |",
        f"| 生成文件 | {_md_cell(changes_rel or '无变更明细')}"
        f" · {_md_cell(trace_rel or '无轨迹摘要')} |",
        "",
    ]
    if latest_change:
        lines.extend(
            [
                f"最近一条账本记录：`{str(latest_change.get('id') or '')[:12]}` · "
                f"{_md_code(_safe_path(latest_change.get('path')))} · "
                f"{_fmt_ts(latest_change.get('created_at'))}",
                "",
            ]
        )

    lines.extend(["## 最近变更组", ""])
    if groups:
        lines.extend(
            [
                "| 组 | 时间 | 文件 | +/− | 状态 | 可回退 |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for group in groups[:5]:
            additions = sum(item.added for item in group.files)
            removals = sum(item.removed for item in group.files)
            lines.append(
                "| "
                + " | ".join(
                    [
                        _md_cell(_kind_label(group)),
                        _md_cell(_fmt_ts(group.latest_at)),
                        str(len(group.files)),
                        f"+{additions}/−{removals}",
                        _md_cell(_status_label(group)),
                        "是" if group.can_revert else "否（快照不完整）",
                    ]
                )
                + " |"
            )
        lines.extend(["", "### 文件", ""])
        for group in groups[:5]:
            for file in group.files[:8]:
                lines.append(
                    f"- {_md_cell(_kind_label(group))} · {_md_code(_safe_path(file.path))}"
                )
            if len(group.files) > 8:
                lines.append(f"- {_md_cell(_kind_label(group))} · 另有 {len(group.files) - 8} 个文件")
        lines.append("")
    else:
        lines.extend(["没有记录到文件变更。", ""])

    lines.extend(["## 优先看", ""])
    priority: list[tuple[str, str]] = []
    if changes_rel:
        if focus_group and any(not file.can_revert for file in focus_group.files):
            reason = "有快照不完整项，先确认哪些能回退"
        elif trace and trace.get("gate_denied"):
            reason = "本轮有门禁拒绝，先核对拒绝原因"
        elif trace and trace.get("errors"):
            reason = "本轮有异常，先看异常摘要"
        elif focus_group and focus_group.files:
            reason = "先核对本轮实际改动"
        else:
            reason = "没有记录变更；确认会话和轮次是否正确"
        priority.append((changes_rel, reason))
    if trace_rel:
        if trace and (trace.get("gate_denied") or trace.get("errors")):
            reason = "门禁/异常的过程摘要；不是 X-Ray 副本"
        else:
            reason = "本轮执行摘要；不是 X-Ray 副本"
        priority.append((trace_rel, reason))
    priority.append(("manifest.json", "核对来源、轮次和文件哈希"))
    for index, (relative, reason) in enumerate(priority[:3], start=1):
        lines.append(f"{index}. {_md_code(relative)}：{reason}")
    if focus_group and focus_group.files:
        lines.extend(["", "### 焦点文件（最多 3 个）", ""])
        for file in focus_group.files[:3]:
            lines.append(
                f"- {_md_code(_safe_path(file.path))}（{_md_cell(file.change_type)}）"
            )
    else:
        lines.extend(["", "当前没有可优先核对的变更。"])
    lines.append("")

    lines.extend(["## 风险 / 注意", ""])
    warnings: list[str] = []
    incomplete = [group for group in groups if not group.can_revert]
    if incomplete:
        warnings.append(
            f"{len(incomplete)} 个变更组存在快照不完整项；这些组不能自动回退。"
        )
    if trace:
        if trace.get("gate_denied"):
            warnings.append(
                f"焦点轮次有 {trace['gate_denied']} 次门禁拒绝；原因见轨迹摘要。"
            )
        if trace.get("errors"):
            warnings.append(f"焦点轮次记录了 {len(trace['errors'])} 条异常。")
    warnings.append(
        "导出器不读取提示词、模型文本/思考、工具输入输出或文件内容；"
        "是否提交或分享 `handoff/` 仍由你决定。"
    )
    warnings.append(
        "本导出不读取 Team Guard 提案库，也不改变提案状态；"
        "提案审阅请回到 Aigis。"
    )
    lines.extend(f"- {item}" for item in warnings)
    lines.extend(["", "## 回退", ""])
    lines.append("- 在 Aigis 变更页按组回退；不要手工修改 handoff 文件。")
    lines.append("- 标为“快照不完整”的组不能自动回退。")
    lines.append("- 回退本身会生成新的账本记录，不会删除历史。")
    lines.extend(["", "## AI summary", ""])
    lines.append("无。首版只导出确定事实；AI 解释尚未实现。")
    lines.extend(["", "## 下一步", ""])
    lines.append("- 在 Aigis 中核对上面的焦点变更；需要更细过程时打开 X-Ray。")
    lines.append("- 如果本文已落后于当前轮次，重新运行导出器，不要手工修补摘要。")
    lines.append("")
    return "\n".join(lines)


def _render_changes(
    *,
    group: GroupView | None,
    project: str,
    generated_at: str,
) -> str:
    lines = [
        GENERATED_MARKER,
        "",
        f"# 变更组：{_kind_label(group) if group else '没有记录'}",
        "",
        f"> 生成时间：{generated_at}",
        f"> 项目：{_md_code(project)}",
        "> 本地化：标题、表头、状态标签和固定字段名使用中文模板。",
        "> 原始数据：文件路径、变更类型、组标识和证据 ID 来自账本，按原文显示，未做机器翻译。",
        "> 这是账本摘要；不包含文件内容或 diff。完整内容请在 Aigis 变更页查看。",
        "",
    ]
    if group is None:
        lines.extend(["当前会话没有可导出的变更组。", ""])
        return "\n".join(lines)
    additions = sum(item.added for item in group.files)
    removals = sum(item.removed for item in group.files)
    lines.extend(
        [
            "## 概览",
            "",
            "| 项目 | 值 |",
            "| --- | --- |",
            f"| 组 | {_md_code(group.key)} |",
            f"| 类型 | {_md_cell(_kind_label(group))} |",
            f"| 轮次 | {group.turn_index if group.turn_index is not None else '无'} |",
            f"| 时间 | {_md_cell(_fmt_ts(group.started_at))} → {_md_cell(_fmt_ts(group.latest_at))} |",
            f"| 文件 | {len(group.files)} |",
            f"| 行数 | +{additions}/−{removals} |",
            f"| 状态 | {_md_cell(_status_label(group))} |",
            f"| 可回退 | {'是' if group.can_revert else '否（快照不完整）'} |",
            "",
            "## 文件",
            "",
        ]
    )
    if group.files:
        lines.extend(
            [
                "| 文件 | 类型 | + | − | 快照 | 可回退 |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for file in group.files:
            lines.append(
                "| {} | {} | {} | {} | {} | {} |".format(
                    _md_code(_safe_path(file.path)),
                    _md_cell(file.change_type),
                    file.added,
                    file.removed,
                    "v2" if file.can_revert else "不完整",
                    "是" if file.can_revert else "否",
                )
            )
    else:
        lines.append("没有文件。")
    lines.extend(["", "## 证据", ""])
    for file in group.files:
        lines.append(
            f"- {_md_code(_safe_path(file.path))} · change "
            f"{_md_code(file.last_change_id[:12])}"
            f"{'（首条 ' + file.first_change_id[:12] + '）' if len(file.change_ids) > 1 else ''}"
        )
        if file.group_ids:
            lines.append(f"  - operation group：{', '.join(_md_code(item) for item in file.group_ids)}")
        if file.truncated:
            lines.append("  - 快照被截断，不能可靠回退。")
    lines.extend(
        [
            "",
            "## 边界",
            "",
            "- 只导出账本元数据，不导出 diff 正文、提示词或模型输出。",
            "- 变更的应用与回退仍然只能在 Aigis 内进行。",
            "- 模板文案已本地化；账本中的原始路径、命令和记录文本保持原文。",
            "",
        ]
    )
    return "\n".join(lines)


def _render_trace(
    *,
    turn_index: int,
    trace: dict[str, Any],
    project: str,
    generated_at: str,
) -> str:
    gate_rows = trace.get("gates") or []
    errors = trace.get("errors") or []
    usage = trace.get("usage") if isinstance(trace.get("usage"), dict) else None
    result = trace.get("result") if isinstance(trace.get("result"), dict) else {}
    access_mode = str(trace.get("access_mode") or "")
    if access_mode in {"writable", "allow_writes", "write"}:
        access_label = "可写"
    elif access_mode in {"read-only", "readonly", "read_only", "ro"}:
        access_label = "只读"
    elif access_mode:
        access_label = access_mode
    else:
        access_label = "未记录"
    is_error = bool(result.get("is_error"))
    subtype = str(result.get("subtype") or "")
    status = "异常结束" if is_error else ("已结束" if trace.get("ended_at") else "未结束")
    lines = [
        GENERATED_MARKER,
        "",
        f"# 执行轨迹摘要：turn {turn_index}",
        "",
        f"> 生成时间：{generated_at}",
        f"> 项目：{_md_code(project)}",
        "> 本地化：标题、摘要字段和访问模式/状态标签使用中文模板。",
        "> 原始数据：gate reason、路由名称、错误 message 和计数来源按账本原文保留，未做机器翻译。",
        "> 这不是 X-Ray 的副本；只汇总门禁、异常和用量，不含提示词、",
        "> 模型文本/思考、工具输入输出。完整过程请在 Aigis 中打开 X-Ray。",
        "",
        "## 摘要",
        "",
        "| 项目 | 值 |",
        "| --- | --- |",
        f"| 时间 | {_md_cell(_fmt_ts(trace.get('started_at')))} → {_md_cell(_fmt_ts(trace.get('ended_at')))} |",
        f"| 访问模式 | {_md_cell(access_label)} |",
        f"| 门禁 | 放行 {trace.get('gate_allowed', 0)} · 拒绝 {trace.get('gate_denied', 0)} |",
        f"| 门禁事件 | {len(gate_rows)} |",
        f"| 异常 | {len(errors)} |",
        f"| 状态 | {_md_cell(status + (f' · {subtype}' if subtype else ''))} |",
        "",
    ]
    if usage:
        models = usage.get("models")
        model_text = ", ".join(str(item) for item in models) if isinstance(models, list) else ""
        lines.extend(
            [
                "## 用量",
                "",
                "| 项目 | 值 |",
                "| --- | --- |",
                f"| 模型 | {_md_cell(model_text or '未记录')} |",
                f"| 输入 token | {_as_int(usage.get('input_tokens'))} |",
                f"| 输出 token | {_as_int(usage.get('output_tokens'))} |",
                f"| 缓存读取 | {_as_int(usage.get('cache_read_tokens'))} |",
                f"| 缓存写入 | {_as_int(usage.get('cache_creation_tokens'))} |",
                f"| 费用 USD | {_md_cell(usage.get('cost_usd', 0))} |",
                "",
            ]
        )
    else:
        lines.extend(["## 用量", "", "本轮没有记录到用量。", ""])

    lines.extend(["## 门禁", ""])
    if gate_rows:
        lines.extend(
            [
                "| 序号 | 时间 | 决定 | 工具 | 代码 | 原因 |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for row in gate_rows:
            lines.append(
                "| {} | {} | {} | {} | {} | {} |".format(
                    row["seq"],
                    _md_cell(_fmt_ts(row["ts"])),
                    _md_cell(row["decision"]),
                    _md_cell(row["tool"]),
                    _md_cell(row["code"]),
                    _md_cell(row["reason"]),
                )
            )
    else:
        lines.append("没有门禁记录。")
    lines.extend(["", "## 异常", ""])
    if errors:
        lines.extend(
            [
                "| 序号 | 时间 | 类型 | 摘要 |",
                "| --- | --- | --- | --- |",
            ]
        )
        for row in errors:
            lines.append(
                "| {} | {} | {} | {} |".format(
                    row["seq"],
                    _md_cell(_fmt_ts(row["ts"])),
                    _md_cell(row["type"]),
                    _md_cell(row["message"]),
                )
            )
    else:
        lines.append("没有记录异常。")
    lines.extend(
        [
            "",
            "## 未包含",
            "",
            "- 用户提示词、助手文本、思考块。",
            "- 工具输入、工具结果、文件内容。",
            "- 完整 X-Ray 事件流；需要时在 Aigis 中打开。",
            "",
        ]
    )
    return "\n".join(lines)


def _render_current_en(
    *,
    project: str,
    source_db: str,
    conversation: dict[str, Any],
    latest_turn: int | None,
    focus_turn: int | None,
    focus_group: GroupView | None,
    groups: list[GroupView],
    changes_rel: str | None,
    trace_rel: str | None,
    trace: dict[str, Any] | None,
    generated_at: str,
    git_head: str | None,
    git_dirty: bool | None,
    latest_event_seq: int,
    latest_change: dict[str, Any] | None,
) -> str:
    conv_short = str(conversation.get("id") or "")[:8]
    lines = [
        GENERATED_MARKER,
        "",
        "# Aigis current handoff",
        "",
        f"> Generated at: {generated_at}",
        f"> Generator: {GENERATOR_NAME} {GENERATOR_VERSION} "
        "(deterministic projection, no AI summary)",
        f"> Source: `{source_db}` (read-only)",
        f"> Project: {_md_code(project)} · Conversation: `{conv_short}`",
        "",
        "> Localized: headings, table headers and fixed labels use the English "
        "template.",
        "> Raw data: paths, group keys, commits and recorded text are preserved "
        "as recorded; not machine-translated.",
        "",
        "> This document projects the ledger and event stream. It is not a "
        "security audit and not an approval channel.",
        "> Team Guard preview, apply, and reject actions still happen only in "
        "the Aigis main window through Electron IPC.",
        "",
        "## At a glance",
        "",
        "| Item | Status |",
        "| --- | --- |",
        f"| Latest turn | {latest_turn if latest_turn is not None else 'No record'} |",
        f"| Focus | {focus_turn if focus_turn is not None else 'No turn'} |",
        f"| Recent change groups | {len(groups)} groups "
        f"(showing the latest {min(5, len(groups))}) |",
        f"| Latest event sequence | {latest_event_seq or 'No record'} |",
        f"| Git | {_md_cell(git_head[:12] if git_head else 'No Git detected')}"
        f"{' · uncommitted changes' if git_dirty else ''} |",
        f"| Generated files | {_md_cell(changes_rel or 'No change details')}"
        f" · {_md_cell(trace_rel or 'No trace summary')} |",
        "",
    ]
    if latest_change:
        lines.extend(
            [
                f"Latest ledger entry: `{str(latest_change.get('id') or '')[:12]}` · "
                f"{_md_code(_safe_path(latest_change.get('path')))} · "
                f"{_fmt_ts(latest_change.get('created_at'))}",
                "",
            ]
        )

    lines.extend(["## Recent change groups", ""])
    if groups:
        lines.extend(
            [
                "| Group | Time | Files | +/− | Status | Revertible |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for group in groups[:5]:
            additions = sum(item.added for item in group.files)
            removals = sum(item.removed for item in group.files)
            lines.append(
                "| "
                + " | ".join(
                    [
                        _md_cell(_kind_label_en(group)),
                        _md_cell(_fmt_ts(group.latest_at)),
                        str(len(group.files)),
                        f"+{additions}/−{removals}",
                        _md_cell(_status_label_en(group)),
                        "Yes" if group.can_revert else "No (incomplete snapshot)",
                    ]
                )
                + " |"
            )
        lines.extend(["", "### Files", ""])
        for group in groups[:5]:
            for file in group.files[:8]:
                lines.append(
                    f"- {_md_cell(_kind_label_en(group))} · "
                    f"{_md_code(_safe_path(file.path))}"
                )
            if len(group.files) > 8:
                lines.append(
                    f"- {_md_cell(_kind_label_en(group))} · "
                    f"{len(group.files) - 8} more files"
                )
        lines.append("")
    else:
        lines.extend(["No file changes recorded.", ""])

    lines.extend(["## Read first", ""])
    priority: list[tuple[str, str]] = []
    if changes_rel:
        if focus_group and any(not file.can_revert for file in focus_group.files):
            reason = "incomplete snapshots; confirm what can be reverted"
        elif trace and trace.get("gate_denied"):
            reason = "this turn had gate denials; review the deny reasons first"
        elif trace and trace.get("errors"):
            reason = "this turn recorded errors; read the error summary first"
        elif focus_group and focus_group.files:
            reason = "review the actual files changed this turn"
        else:
            reason = "no changes recorded; confirm the conversation and turn"
        priority.append((changes_rel, reason))
    if trace_rel:
        if trace and (trace.get("gate_denied") or trace.get("errors")):
            reason = "process summary for gate/error events; not an X-Ray copy"
        else:
            reason = "this turn's execution summary; not an X-Ray copy"
        priority.append((trace_rel, reason))
    priority.append(("manifest.json", "verify source, turn, and file hashes"))
    for index, (relative, reason) in enumerate(priority[:3], start=1):
        lines.append(f"{index}. {_md_code(relative)}: {reason}")
    if focus_group and focus_group.files:
        lines.extend(["", "### Focus files (up to 3)", ""])
        for file in focus_group.files[:3]:
            lines.append(
                f"- {_md_code(_safe_path(file.path))}"
                f" ({_md_cell(_change_type_label_en(file.change_type))})"
            )
    else:
        lines.extend(["", "No changes are available for review."])
    lines.append("")

    lines.extend(["## Risks / notes", ""])
    warnings: list[str] = []
    incomplete = [group for group in groups if not group.can_revert]
    if incomplete:
        warnings.append(
            f"{len(incomplete)} change groups have incomplete snapshots; "
            "they cannot be reverted automatically."
        )
    if trace:
        if trace.get("gate_denied"):
            warnings.append(
                f"The focus turn has {trace['gate_denied']} gate denials; "
                "see the trace summary."
            )
        if trace.get("errors"):
            warnings.append(
                f"The focus turn recorded {len(trace['errors'])} errors."
            )
    warnings.append(
        "The exporter does not read prompts, model text/thinking, tool "
        "inputs/outputs, or file contents; whether to commit or share "
        "`handoff/` is still your decision."
    )
    warnings.append(
        "This export does not read the Team Guard proposal database and does "
        "not change proposal state; review proposals in Aigis."
    )
    lines.extend(f"- {item}" for item in warnings)
    lines.extend(["", "## Revert", ""])
    lines.append(
        "- Revert groups from the Aigis Changes view; do not edit handoff files by hand."
    )
    lines.append(
        '- Groups marked "incomplete snapshot" cannot be reverted automatically.'
    )
    lines.append(
        "- A revert creates a new ledger record; it does not delete history."
    )
    lines.extend(["", "## AI summary", ""])
    lines.append(
        "None. The first version exports only deterministic facts; AI "
        "explanations are not implemented yet."
    )
    lines.extend(["", "## Next", ""])
    lines.append(
        "- Review the focus changes above in Aigis; open X-Ray for finer "
        "process details."
    )
    lines.append(
        "- If this document is behind the current turn, run the exporter "
        "again instead of editing the summary."
    )
    lines.append("")
    return "\n".join(lines)


def _render_changes_en(
    *,
    group: GroupView | None,
    project: str,
    generated_at: str,
) -> str:
    lines = [
        GENERATED_MARKER,
        "",
        f"# Change group: {_kind_label_en(group) if group else 'No record'}",
        "",
        f"> Generated at: {generated_at}",
        f"> Project: {_md_code(project)}",
        "> Localized: headings, table headers, status labels and fixed field "
        "names use the English template.",
        "> Raw data: file paths, change types, group keys and evidence ids come "
        "from the ledger and are shown as recorded; not machine-translated.",
        "> This is a ledger summary; it does not contain file contents or "
        "diffs. View full content in the Aigis Changes view.",
        "",
    ]
    if group is None:
        lines.extend(["The current conversation has no change group to export.", ""])
        return "\n".join(lines)
    additions = sum(item.added for item in group.files)
    removals = sum(item.removed for item in group.files)
    lines.extend(
        [
            "## Overview",
            "",
            "| Item | Value |",
            "| --- | --- |",
            f"| Group | {_md_code(group.key)} |",
            f"| Type | {_md_cell(_kind_label_en(group))} |",
            f"| Turn | {group.turn_index if group.turn_index is not None else 'None'} |",
            f"| Time | {_md_cell(_fmt_ts(group.started_at))} → "
            f"{_md_cell(_fmt_ts(group.latest_at))} |",
            f"| Files | {len(group.files)} |",
            f"| Lines | +{additions}/−{removals} |",
            f"| Status | {_md_cell(_status_label_en(group))} |",
            f"| Revertible | {'Yes' if group.can_revert else 'No (incomplete snapshot)'} |",
            "",
            "## Files",
            "",
        ]
    )
    if group.files:
        lines.extend(
            [
                "| File | Type | + | − | Snapshot | Revertible |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for file in group.files:
            lines.append(
                "| {} | {} | {} | {} | {} | {} |".format(
                    _md_code(_safe_path(file.path)),
                    _md_cell(_change_type_label_en(file.change_type)),
                    file.added,
                    file.removed,
                    "v2" if file.can_revert else "incomplete",
                    "Yes" if file.can_revert else "No",
                )
            )
    else:
        lines.append("No files.")
    lines.extend(["", "## Evidence", ""])
    for file in group.files:
        suffix = (
            f" (first {file.first_change_id[:12]})"
            if len(file.change_ids) > 1
            else ""
        )
        lines.append(
            f"- {_md_code(_safe_path(file.path))} · change "
            f"{_md_code(file.last_change_id[:12])}{suffix}"
        )
        if file.group_ids:
            lines.append(
                "  - operation group: "
                f"{', '.join(_md_code(item) for item in file.group_ids)}"
            )
        if file.truncated:
            lines.append(
                "  - Snapshot was truncated; a reliable revert is not possible."
            )
    lines.extend(
        [
            "",
            "## Boundaries",
            "",
            "- Exports ledger metadata only; no diff bodies, prompts, or model output.",
            "- Applying changes and reverts still happens only inside Aigis.",
            "- Template text is localized; raw paths, commands and recorded text "
            "from the ledger keep their original language.",
            "",
        ]
    )
    return "\n".join(lines)


def _render_trace_en(
    *,
    turn_index: int,
    trace: dict[str, Any],
    project: str,
    generated_at: str,
) -> str:
    gate_rows = trace.get("gates") or []
    errors = trace.get("errors") or []
    usage = trace.get("usage") if isinstance(trace.get("usage"), dict) else None
    result = trace.get("result") if isinstance(trace.get("result"), dict) else {}
    access_mode = str(trace.get("access_mode") or "")
    if access_mode in {"writable", "allow_writes", "write"}:
        access_label = "Writable"
    elif access_mode in {"read-only", "readonly", "read_only", "ro"}:
        access_label = "Read-only"
    elif access_mode:
        access_label = access_mode
    else:
        access_label = "Not recorded"
    is_error = bool(result.get("is_error"))
    subtype = str(result.get("subtype") or "")
    status = (
        "Ended with error"
        if is_error
        else ("Ended" if trace.get("ended_at") else "Not ended")
    )
    lines = [
        GENERATED_MARKER,
        "",
        f"# Execution trace summary: turn {turn_index}",
        "",
        f"> Generated at: {generated_at}",
        f"> Project: {_md_code(project)}",
        "> Localized: headings, summary fields and access/status labels use "
        "the English template.",
        "> Raw data: gate reasons, route names, error messages and recorded "
        "counts are preserved as recorded; not machine-translated.",
        "> This is not an X-Ray copy; it only summarizes gates, errors, and "
        "usage. It does not include prompts,",
        "> model text/thinking, or tool inputs/outputs. Open X-Ray in Aigis "
        "for the full process.",
        "",
        "## Summary",
        "",
        "| Item | Value |",
        "| --- | --- |",
        f"| Time | {_md_cell(_fmt_ts(trace.get('started_at')))} → "
        f"{_md_cell(_fmt_ts(trace.get('ended_at')))} |",
        f"| Access mode | {_md_cell(access_label)} |",
        f"| Gates | allowed {trace.get('gate_allowed', 0)} · "
        f"denied {trace.get('gate_denied', 0)} |",
        f"| Gate events | {len(gate_rows)} |",
        f"| Errors | {len(errors)} |",
        f"| Status | {_md_cell(status + (f' · {subtype}' if subtype else ''))} |",
        "",
    ]
    if usage:
        models = usage.get("models")
        model_text = (
            ", ".join(str(item) for item in models)
            if isinstance(models, list)
            else ""
        )
        lines.extend(
            [
                "## Usage",
                "",
                "| Item | Value |",
                "| --- | --- |",
                f"| Model | {_md_cell(model_text or 'Not recorded')} |",
                f"| Input tokens | {_as_int(usage.get('input_tokens'))} |",
                f"| Output tokens | {_as_int(usage.get('output_tokens'))} |",
                f"| Cache reads | {_as_int(usage.get('cache_read_tokens'))} |",
                f"| Cache writes | {_as_int(usage.get('cache_creation_tokens'))} |",
                f"| Cost USD | {_md_cell(usage.get('cost_usd', 0))} |",
                "",
            ]
        )
    else:
        lines.extend(["## Usage", "", "No usage was recorded for this turn.", ""])

    lines.extend(["## Gates", ""])
    if gate_rows:
        lines.extend(
            [
                "| Seq | Time | Decision | Tool | Code | Reason |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for row in gate_rows:
            lines.append(
                "| {} | {} | {} | {} | {} | {} |".format(
                    row["seq"],
                    _md_cell(_fmt_ts(row["ts"])),
                    _md_cell(_decision_label_en(row["decision"])),
                    _md_cell(row["tool"]),
                    _md_cell(row["code"]),
                    _md_cell(row["reason"]),
                )
            )
    else:
        lines.append("No gate records.")
    lines.extend(["", "## Errors", ""])
    if errors:
        lines.extend(
            [
                "| Seq | Time | Type | Summary |",
                "| --- | --- | --- | --- |",
            ]
        )
        for row in errors:
            lines.append(
                "| {} | {} | {} | {} |".format(
                    row["seq"],
                    _md_cell(_fmt_ts(row["ts"])),
                    _md_cell(row["type"]),
                    _md_cell(row["message"]),
                )
            )
    else:
        lines.append("No errors recorded.")
    lines.extend(
        [
            "",
            "## Not included",
            "",
            "- User prompts, assistant text, and thinking blocks.",
            "- Tool inputs, tool results, and file contents.",
            "- The full X-Ray event stream; open it in Aigis when needed.",
            "",
        ]
    )
    return "\n".join(lines)


# -- writing ----------------------------------------------------------------


def _is_generated_file(path: Path) -> bool:
    try:
        if path.suffix.lower() == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            return isinstance(data, dict) and data.get("generator") == GENERATOR_NAME
        return GENERATED_MARKER in path.read_text(encoding="utf-8", errors="replace")[:2048]
    except (OSError, ValueError, TypeError):
        return False


def _preflight(path: Path, *, force: bool) -> None:
    if not path.exists():
        return
    if path.is_dir():
        raise _fail(
            HandoffTargetExistsError, "target_exists", path=path.name
        )
    if not force and not _is_generated_file(path):
        raise _fail(
            HandoffTargetExistsError, "target_exists", path=path.name
        )


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def _file_entry(path: Path, *, root: Path) -> dict[str, Any]:
    data = path.read_bytes()
    return {
        "path": path.relative_to(root).as_posix(),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def _digest_file(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


def _manifest_path(out: Path, value: Any) -> tuple[Path | None, str | None]:
    """Resolve a manifest-relative file without allowing traversal or links."""
    if not isinstance(value, str) or not value or "\\" in value:
        return None, None
    try:
        relative = PurePosixPath(value)
    except (TypeError, ValueError):
        return None, None
    if (
        relative.is_absolute()
        or not relative.parts
        or relative.as_posix() != value
        or any(part in (".", "..") for part in relative.parts)
        or PureWindowsPath(value).drive
    ):
        return None, None
    candidate = out.joinpath(*relative.parts)
    if _link_between(candidate, out):
        return None, None
    try:
        resolved = candidate.resolve(strict=False)
    except OSError:
        return None, None
    if resolved == out or not _is_within(resolved, out):
        return None, None
    return candidate, relative.as_posix()


def _check_reason(code: str, *, path: str | None = None) -> dict[str, Any]:
    reason: dict[str, Any] = {"code": code}
    if path is not None:
        reason["path"] = path
    return reason


def _check_result(
    out: Path,
    *,
    status: str,
    reasons: list[dict[str, Any]],
    files_checked: int = 0,
    conversation_id: str | None = None,
    latest_turn: int | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "ok": status == "current",
        "status": status,
        "output": str(out),
        "files_checked": files_checked,
        "reasons": reasons,
    }
    # Source conversation metadata is added only after the manifest has been
    # validated. The CLI prints it as-is; the daemon uses it to tell the UI
    # which conversation the handoff belongs to.
    if conversation_id is not None:
        result["conversation_id"] = conversation_id
        result["latest_turn"] = latest_turn
    return result


def _check_latest_change(value: Any) -> tuple[str, str, str] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("latest_change must be an object or null")
    return (
        str(value.get("id") or ""),
        str(value.get("path") or ""),
        str(value.get("created_at") or ""),
    )


def check_handoff(
    project_root: str | Path,
    *,
    output: str | Path | None = None,
) -> dict[str, Any]:
    """Check an existing handoff without writing files or the ledger.

    The result is ``current`` only when the manifest is exporter-generated,
    every listed file matches its recorded size and SHA-256, and the source
    conversation, latest ledger position and git state still match. The check
    is point-in-time and best-effort; it is not a signature and not an OS
    sandbox. A manifest path is untrusted input and is rejected if it is
    absolute, traverses outside the output directory, or crosses a link.
    """
    root = Path(project_root).expanduser().resolve()
    if not root.is_dir():
        raise _fail(HandoffError, "project_missing", path=root)
    out = _validate_output(
        root,
        Path(output) if output is not None else root / "handoff",
    )
    manifest_path = out / "manifest.json"
    if not manifest_path.is_file():
        return _check_result(
            out,
            status="invalid",
            reasons=[_check_reason("manifest_missing")],
        )
    if _link_between(manifest_path, out):
        return _check_result(
            out,
            status="invalid",
            reasons=[_check_reason("manifest_unsafe")],
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return _check_result(
            out,
            status="invalid",
            reasons=[_check_reason("manifest_invalid")],
        )
    if not isinstance(manifest, dict):
        return _check_result(
            out,
            status="invalid",
            reasons=[_check_reason("manifest_invalid")],
        )
    if manifest.get("generator") != GENERATOR_NAME:
        return _check_result(
            out,
            status="invalid",
            reasons=[_check_reason("manifest_generator_mismatch")],
        )
    if manifest.get("schema_version") != SCHEMA_VERSION:
        return _check_result(
            out,
            status="invalid",
            reasons=[_check_reason("manifest_schema_unsupported")],
        )
    conversation = manifest.get("conversation")
    if not isinstance(conversation, dict) or not isinstance(
        conversation.get("id"), str
    ):
        return _check_result(
            out,
            status="invalid",
            reasons=[_check_reason("manifest_invalid")],
        )
    entries = manifest.get("files")
    if not isinstance(entries, list) or not entries:
        return _check_result(
            out,
            status="invalid",
            reasons=[_check_reason("manifest_files_invalid")],
        )
    if not isinstance(manifest.get("latest_event_seq"), int) or isinstance(
        manifest.get("latest_event_seq"), bool
    ):
        return _check_result(
            out,
            status="invalid",
            reasons=[_check_reason("manifest_invalid")],
        )
    latest_turn = manifest.get("latest_turn")
    if latest_turn is not None and (
        not isinstance(latest_turn, int) or isinstance(latest_turn, bool)
    ):
        return _check_result(
            out,
            status="invalid",
            reasons=[_check_reason("manifest_invalid")],
        )
    try:
        manifest_change = _check_latest_change(manifest.get("latest_change"))
    except ValueError:
        return _check_result(
            out,
            status="invalid",
            reasons=[_check_reason("manifest_invalid")],
        )
    manifest_git = manifest.get("git")
    if (
        not isinstance(manifest_git, dict)
        or not isinstance(manifest_git.get("head"), (str, type(None)))
        or not isinstance(manifest_git.get("dirty"), (bool, type(None)))
    ):
        return _check_result(
            out,
            status="invalid",
            reasons=[_check_reason("manifest_invalid")],
        )

    reasons: list[dict[str, Any]] = []
    seen: set[str] = set()
    files_checked = 0
    for entry in entries:
        if not isinstance(entry, dict):
            return _check_result(
                out,
                status="invalid",
                reasons=[_check_reason("manifest_file_entry_invalid")],
            )
        candidate, relative = _manifest_path(out, entry.get("path"))
        if candidate is None or relative is None:
            return _check_result(
                out,
                status="invalid",
                reasons=[_check_reason("manifest_file_path_invalid")],
            )
        if relative in seen or relative == "manifest.json":
            return _check_result(
                out,
                status="invalid",
                reasons=[_check_reason("manifest_file_entry_invalid")],
            )
        seen.add(relative)
        expected_size = entry.get("bytes")
        expected_hash = entry.get("sha256")
        if (
            not isinstance(expected_size, int)
            or isinstance(expected_size, bool)
            or expected_size < 0
            or not isinstance(expected_hash, str)
            or re.fullmatch(r"[0-9a-f]{64}", expected_hash) is None
        ):
            return _check_result(
                out,
                status="invalid",
                reasons=[_check_reason("manifest_file_entry_invalid")],
            )
        files_checked += 1
        if not candidate.is_file():
            reasons.append(_check_reason("file_missing", path=relative))
            continue
        try:
            actual_size, actual_hash = _digest_file(candidate)
        except OSError:
            reasons.append(_check_reason("file_unreadable", path=relative))
            continue
        if actual_size != expected_size:
            reasons.append(_check_reason("file_size_mismatch", path=relative))
        if actual_hash != expected_hash:
            reasons.append(_check_reason("file_changed", path=relative))

    db = _state_db_path(root)
    if not db.is_file():
        return _check_result(
            out,
            status="invalid",
            reasons=[_check_reason("database_missing")],
        )
    try:
        conn = _open_read_only(db)
    except sqlite3.Error:
        return _check_result(
            out,
            status="invalid",
            reasons=[_check_reason("database_invalid")],
        )
    try:
        try:
            current_conversation = _load_conversation(
                conn, str(conversation["id"])
            )
            changes = _load_changes(conn, str(conversation["id"]))
            events = _load_events(conn, str(conversation["id"]))
            turns = _load_turns(conn, str(conversation["id"]))
        except HandoffInvalidRequestError:
            return _check_result(
                out,
                status="stale",
                reasons=reasons
                + [_check_reason("conversation_missing")],
                files_checked=files_checked,
                conversation_id=str(conversation["id"]),
                latest_turn=latest_turn,
            )
        except (sqlite3.Error, HandoffError):
            return _check_result(
                out,
                status="invalid",
                reasons=[_check_reason("database_invalid")],
            )
    finally:
        conn.close()

    if current_conversation.get("updated_at") != conversation.get("updated_at"):
        reasons.append(_check_reason("conversation_changed"))
    current_seq = max(
        (_as_int(event.get("seq")) for event in events),
        default=0,
    )
    if current_seq != manifest.get("latest_event_seq"):
        reasons.append(_check_reason("ledger_changed"))
    current_turn = _latest_turn(turns, changes, _events_by_turn(events))
    if current_turn != latest_turn:
        reasons.append(_check_reason("latest_turn_changed"))
    current_change = changes[-1] if changes else None
    current_change_value = (
        {
            "id": current_change.get("id"),
            "path": _safe_path(current_change.get("path")),
            "created_at": current_change.get("created_at"),
        }
        if current_change is not None
        else None
    )
    if _check_latest_change(current_change_value) != manifest_change:
        reasons.append(_check_reason("latest_change_changed"))

    current_head, current_dirty = _git_state(root)
    if (
        current_head != manifest_git.get("head")
        or current_dirty != manifest_git.get("dirty")
    ):
        reasons.append(_check_reason("git_state_changed"))

    return _check_result(
        out,
        status="stale" if reasons else "current",
        reasons=reasons,
        files_checked=files_checked,
        conversation_id=str(conversation["id"]),
        latest_turn=latest_turn,
    )


# -- public export ----------------------------------------------------------


def export_handoff(
    project_root: str | Path,
    *,
    conversation_id: str | None = None,
    turn: int | None = None,
    output: str | Path | None = None,
    force: bool = False,
    now: datetime | str | None = None,
    restrict_to_project: bool = False,
    locale: str = "zh-CN",
    locale_revision: int | None = None,
) -> dict[str, Any]:
    """Export a deterministic handoff for one project and conversation.

    ``restrict_to_project`` is for the daemon control channel: its output is
    fixed to ``<project>/handoff`` and must not escape through a link or a
    crafted project path. The CLI keeps the explicit ``--output`` option.

    ``locale`` selects the template set; ``locale_revision`` records which
    locale-state revision the caller snapshotted before the export. The CLI
    has no revision and records ``null``. Neither value participates in any
    permission, lease, or gate decision.
    """
    if turn is not None and int(turn) < 1:
        raise _fail(HandoffError, "turn_invalid")
    if locale_revision is not None and (
        isinstance(locale_revision, bool)
        or not isinstance(locale_revision, int)
        or locale_revision < 1
    ):
        raise ValueError("locale_revision must be a positive integer")
    root = Path(project_root).expanduser().resolve()
    if not root.is_dir():
        raise _fail(HandoffError, "project_missing", path=root)
    db = _state_db_path(root)
    if not db.is_file():
        raise _fail(
            HandoffError,
            "database_missing",
            path=db.relative_to(root).as_posix(),
        )
    out = _validate_output(
        root,
        Path(output) if output is not None else root / "handoff",
        restrict_to_project=restrict_to_project,
    )
    generated_dt = _now(now)
    generated_at = _iso(generated_dt)
    fallback_date = generated_dt.date().isoformat()
    # Pick the template set once, before reading any ledger data, so the
    # manifest and every generated file agree on the export language.
    english = _is_english_locale(locale)
    template_locale = _template_locale(locale)

    try:
        conn = _open_read_only(db)
    except sqlite3.Error as exc:
        raise _fail(HandoffError, "database_open_failed", detail=exc) from exc
    try:
        conversation = _load_conversation(conn, conversation_id)
        conv_id = str(conversation["id"])
        changes = _load_changes(conn, conv_id)
        events = _load_events(conn, conv_id)
        turns = _load_turns(conn, conv_id)
    finally:
        conn.close()

    groups = _build_groups(changes)
    by_turn = _events_by_turn(events)
    latest_turn = _latest_turn(turns, changes, by_turn)
    focus_turn = (
        int(turn)
        if turn is not None
        else latest_turn
    )
    focus_group: GroupView | None = None
    if turn is not None:
        focus_group = next(
            (
                group
                for group in groups
                if group.kind == "agent_turn"
                and group.turn_index == int(turn)
            ),
            None,
        )
    elif latest_turn is not None:
        focus_group = next(
            (
                group
                for group in groups
                if group.kind == "agent_turn"
                and group.turn_index == latest_turn
            ),
            None,
        )
    elif groups:
        focus_group = groups[0]

    latest_event_seq = max((_as_int(event.get("seq")) for event in events), default=0)
    latest_change = changes[-1] if changes else None
    source_db = db.relative_to(root).as_posix()

    focus_date = fallback_date
    if focus_group is not None:
        focus_date = _date_from_iso(focus_group.latest_at, fallback_date)
    elif focus_turn is not None and focus_turn in turns:
        focus_date = _date_from_iso(turns[focus_turn].get("started_at"), fallback_date)
    elif latest_change is not None:
        focus_date = _date_from_iso(latest_change.get("created_at"), fallback_date)

    changes_rel: str | None = None
    if focus_group is not None:
        if focus_group.kind == "agent_turn" and focus_group.turn_index is not None:
            changes_name = f"{focus_date}-turn-{focus_group.turn_index}.md"
        else:
            changes_name = (
                f"{focus_date}-{focus_group.kind}-{_slug(focus_group.key)}.md"
            )
    else:
        changes_name = f"{focus_date}-latest.md"
    changes_rel = f"changes/{changes_name}"

    trace: dict[str, Any] | None = None
    trace_rel: str | None = None
    if focus_turn is not None:
        turn_row = turns.get(focus_turn)
        turn_events = by_turn.get(focus_turn, [])
        trace = _trace_summary(
            turn_events,
            turn_row,
            english=english,
        )
        trace_date = _date_from_iso(
            (turn_row or {}).get("started_at")
            or (turn_events[0].get("ts") if turn_events else ""),
            focus_date,
        )
        trace_rel = f"traces/{trace_date}-turn-{focus_turn}.md"

    git_head, git_dirty = _git_state(root)
    project_name = root.name or "project"

    artifacts: dict[str, str] = {
        changes_rel: (
            _render_changes_en(
                group=focus_group,
                project=project_name,
                generated_at=generated_at,
            )
            if english
            else _render_changes(
                group=focus_group,
                project=project_name,
                generated_at=generated_at,
            )
        ),
    }
    if trace_rel is not None and trace is not None and focus_turn is not None:
        artifacts[trace_rel] = (
            _render_trace_en(
                turn_index=focus_turn,
                trace=trace,
                project=project_name,
                generated_at=generated_at,
            )
            if english
            else _render_trace(
                turn_index=focus_turn,
                trace=trace,
                project=project_name,
                generated_at=generated_at,
            )
        )
    current_content = (
        _render_current_en(
            project=project_name,
            source_db=source_db,
            conversation=conversation,
            latest_turn=latest_turn,
            focus_turn=focus_turn,
            focus_group=focus_group,
            groups=groups,
            changes_rel=changes_rel,
            trace_rel=trace_rel,
            trace=trace,
            generated_at=generated_at,
            git_head=git_head,
            git_dirty=git_dirty,
            latest_event_seq=latest_event_seq,
            latest_change=latest_change,
        )
        if english
        else _render_current(
            project=project_name,
            source_db=source_db,
            conversation=conversation,
            latest_turn=latest_turn,
            focus_turn=focus_turn,
            focus_group=focus_group,
            groups=groups,
            changes_rel=changes_rel,
            trace_rel=trace_rel,
            trace=trace,
            generated_at=generated_at,
            git_head=git_head,
            git_dirty=git_dirty,
            latest_event_seq=latest_event_seq,
            latest_change=latest_change,
        )
    )
    artifacts["CURRENT.md"] = current_content

    planned = {out / rel: content for rel, content in artifacts.items()}
    manifest_path = out / "manifest.json"
    for path in list(planned) + [manifest_path]:
        _preflight(path, force=force)

    written: list[dict[str, Any]] = []
    for path in sorted(planned, key=lambda item: item.as_posix()):
        content = planned[path]
        _atomic_write(path, content)
        written.append(_file_entry(path, root=out))

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "generator": GENERATOR_NAME,
        "generator_version": GENERATOR_VERSION,
        "generated_at": generated_at,
        "locale": template_locale,
        "locale_revision": locale_revision,
        "localization": {
            "fixed_text": "localized templates and labels",
            "runtime_data": "preserved as recorded; not machine-translated",
        },
        "project": project_name,
        "source_db": source_db,
        "conversation": {
            "id": conv_id,
            "short_id": conv_id[:8],
            "created_at": conversation.get("created_at"),
            "updated_at": conversation.get("updated_at"),
        },
        "latest_turn": latest_turn,
        "focus_turn": focus_turn,
        "focus_group": focus_group.key if focus_group else None,
        "latest_event_seq": latest_event_seq,
        "latest_change": (
            {
                "id": latest_change.get("id"),
                "path": _safe_path(latest_change.get("path")),
                "created_at": latest_change.get("created_at"),
            }
            if latest_change
            else None
        ),
        "git": {"head": git_head, "dirty": git_dirty},
        "files": written,
        "limits": [
            "deterministic facts only; no AI summary",
            "no prompts, assistant text, thinking, tool inputs/results or file contents",
            "no Team Guard proposal database",
            "not an audit proof and not an approval channel",
        ],
        "compatibility": {
            "fields": "additive only; do not remove fields",
            "deprecated": "mark as deprecated before removal",
        },
        "policy": {
            "auto_commit": False,
            "auto_execute": False,
            "team_guard_apply": "Electron IPC only",
        },
        "notes": (
            "manifest.json is not hashed in its own files list because a "
            "self-hash would be circular; hashes cover generated Markdown files."
        ),
    }
    manifest_content = (
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )
    _atomic_write(manifest_path, manifest_content)
    written.append(_file_entry(manifest_path, root=out))

    return {
        "ok": True,
        "output": str(out),
        "conversation_id": conv_id,
        "latest_turn": latest_turn,
        "focus_turn": focus_turn,
        "files": sorted(item["path"] for item in written),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "从项目 .aigis 账本生成确定性的 handoff/ 人类交接文件。"
            "只读数据库，不调用模型，不自动提交或执行。"
        )
    )
    parser.add_argument("--project-root", required=True, help="项目根目录")
    parser.add_argument("--conversation-id", help="指定会话；默认最近会话")
    parser.add_argument("--turn", type=int, help="指定轮次；默认最近轮次")
    parser.add_argument("--output", help="输出目录；默认 <project>/handoff")
    parser.add_argument(
        "--check",
        action="store_true",
        help="只检查现有 handoff 是否与来源一致，不写文件；0=当前，3=过期，2=无效",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="覆盖没有生成标记的同名文件；不会删除其他文件",
    )
    parser.add_argument(
        "--now",
        help="测试用：固定生成时间（ISO 8601），不改变事实来源",
    )
    args = parser.parse_args(argv)
    try:
        if args.check:
            if (
                args.conversation_id
                or args.turn is not None
                or args.force
                or args.now
            ):
                raise _fail(
                    HandoffInvalidRequestError, "check_conflict"
                )
            checked = check_handoff(args.project_root, output=args.output)
            print(json.dumps(checked, ensure_ascii=False, indent=2))
            if checked["status"] == "current":
                return 0
            if checked["status"] == "stale":
                return 3
            return 2
        result = export_handoff(
            args.project_root,
            conversation_id=args.conversation_id,
            turn=args.turn,
            output=args.output,
            force=args.force,
            now=args.now,
        )
    except HandoffError as exc:
        print(f"handoff: {exc}", file=sys.stderr)
        if isinstance(exc, HandoffTargetExistsError) and not args.force:
            print("handoff: 确认要覆盖时使用 --force。", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - CLI should fail with a short message
        print(f"handoff: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
