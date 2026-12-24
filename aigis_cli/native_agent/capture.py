"""File/Bash change capture and rollback for the native agent.

Write/Edit use direct before/after snapshots. Bash commands use Aigis'
GitShadow before/after trees and record all changed files under one group_id
so they can be reverted together.
"""

from __future__ import annotations

import difflib
import hashlib
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any

from aigis_cli.gate import FILE_WRITE_TOOLS, PROTECTED_DIR_NAMES
from aigis_cli.path_policy import (
    is_control_plane_path,
    is_network_path,
    is_within,
    resolve_path,
)
from aigis_cli.sensitive_paths import describe_sensitive_path
from aigis_cli.shadow import GitShadow, ShadowError
from aigis_cli.store import ConversationStore, now_iso

MAX_SNAPSHOT_BYTES = 2_000_000
BASH_UNAVAILABLE = "Git shadow is unavailable; Bash requires change capture"


class CaptureError(RuntimeError):
    """File/Bash change capture failed closed."""


class RevertUnavailableError(CaptureError):
    """The change has no usable snapshot or target path."""


class RevertConflictError(CaptureError):
    """The file no longer matches the state produced by the change."""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_snapshot(path: Path) -> dict[str, Any]:
    try:
        if not path.exists():
            return {"bytes": b"", "text": "", "exists": False, "available": True}
        if not path.is_file():
            return {"bytes": None, "text": None, "exists": True, "available": False}
        if path.stat().st_size > MAX_SNAPSHOT_BYTES:
            return {"bytes": None, "text": None, "exists": True, "available": False}
        data = path.read_bytes()
        if b"\x00" in data:
            return {"bytes": None, "text": None, "exists": True, "available": False}
        return {
            "bytes": data,
            "text": data.decode("utf-8", errors="replace"),
            "exists": True,
            "available": True,
        }
    except OSError:
        return {"bytes": None, "text": None, "exists": False, "available": False}


def diff_counts(old_text: str, new_text: str) -> tuple[int, int]:
    added = 0
    removed = 0
    diff = difflib.unified_diff(
        old_text.splitlines(),
        new_text.splitlines(),
        lineterm="",
        n=0,
    )
    for line in diff:
        if line.startswith("+") and not line.startswith("+++"):
            added += 1
        elif line.startswith("-") and not line.startswith("---"):
            removed += 1
    return added, removed


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    parent = path.parent
    parent.mkdir(parents=True, exist_ok=True)
    handle = None
    temp_path: str | None = None
    try:
        handle = tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        )
        temp_path = handle.name
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
        handle.close()
        handle = None
        os.replace(temp_path, path)
        temp_path = None
    finally:
        if handle is not None:
            try:
                handle.close()
            except OSError:
                pass
        if temp_path is not None:
            try:
                os.unlink(temp_path)
            except OSError:
                pass


def resolve_write_target(project_root: Path, raw: Any) -> Path:
    root = Path(project_root).expanduser().resolve()
    if not isinstance(raw, str) or not raw.strip():
        raise CaptureError("missing file path for change capture")
    if is_network_path(raw):
        raise CaptureError("network paths cannot be modified")
    resolved = resolve_path(raw, base=root)
    if resolved is None or not is_within(resolved, root):
        raise CaptureError(f"write target is outside the project: {raw}")
    if resolved == root:
        raise CaptureError("cannot modify the project root")
    if is_control_plane_path(resolved, root, dir_names=PROTECTED_DIR_NAMES):
        raise CaptureError(f"write target is a protected control-plane path: {raw}")
    if describe_sensitive_path(resolved) is not None:
        raise CaptureError(f"write target is a sensitive configuration path: {raw}")
    return resolved


def write_change_snapshots(
    changes_root: Path,
    change_id: str,
    old: dict[str, Any],
    new: dict[str, Any],
) -> None:
    changes_root.mkdir(parents=True, exist_ok=True)
    for side, snapshot in (("old", old), ("new", new)):
        if snapshot.get("bytes") is not None:
            (changes_root / f"{change_id}.{side}.bin").write_bytes(snapshot["bytes"])
        if snapshot.get("text") is not None:
            (changes_root / f"{change_id}.{side}.txt").write_bytes(
                snapshot["text"].encode("utf-8")
            )


class ChangeCapture:
    """Capture before/after snapshots for Write/Edit and Bash tool calls."""

    def __init__(self, project_root: Path, state_root: Path, ledger: Any) -> None:
        self.project_root = Path(project_root).expanduser().resolve()
        self.state_root = Path(state_root).expanduser().resolve()
        self.changes_root = self.state_root / "changes"
        self.ledger = ledger
        self._pending: dict[str, dict[str, Any]] = {}
        self._pending_bash: dict[str, dict[str, Any]] = {}
        self._shadow: GitShadow | None = None

    def _shadow_workspace(self) -> GitShadow:
        if self._shadow is None:
            self._shadow = GitShadow(self.project_root, self.state_root)
        return self._shadow

    def capture_before(
        self,
        tool_name: str,
        tool_input: dict[str, Any],
        tool_use_id: str,
        *,
        turn_index: int | None = None,
    ) -> None:
        if tool_name == "Bash":
            if not tool_use_id:
                raise CaptureError("missing tool_use_id for Bash change capture")
            shadow = self._shadow_workspace()
            if not shadow.available:
                raise CaptureError(BASH_UNAVAILABLE)
            try:
                before_tree = shadow.snapshot_tree()
            except ShadowError as exc:
                raise CaptureError(f"Git shadow snapshot failed: {exc}") from exc
            self._pending_bash[tool_use_id] = {
                "before_tree": before_tree,
                "turn_index": turn_index,
                "command": str(tool_input.get("command") or "")[:400],
                "created_at": now_iso(),
            }
            while len(self._pending_bash) > 32:
                first = next(iter(self._pending_bash))
                self._pending_bash.pop(first, None)
            return
        if tool_name not in FILE_WRITE_TOOLS:
            return
        if not isinstance(tool_input, dict):
            raise CaptureError("tool input must be a JSON object")
        if not tool_use_id:
            raise CaptureError("missing tool_use_id for file change capture")
        raw = tool_input.get("file_path") or tool_input.get("path")
        resolved = resolve_write_target(self.project_root, raw)
        self._pending[tool_use_id] = {
            "tool": tool_name,
            "path": resolved,
            "old": read_snapshot(resolved),
            "turn_index": turn_index,
            "created_at": now_iso(),
        }
        while len(self._pending) > 200:
            first = next(iter(self._pending))
            self._pending.pop(first, None)

    def _build_change(
        self,
        *,
        tool: str,
        resolved: Path,
        old: dict[str, Any],
        new: dict[str, Any],
        turn_index: Any,
        group_id: str | None = None,
        force_truncated: bool = False,
    ) -> dict[str, Any] | None:
        if old["exists"] == new["exists"]:
            if (
                old["bytes"] is not None
                and new["bytes"] is not None
                and old["bytes"] == new["bytes"]
            ):
                return None
            if (
                old["text"] is not None
                and new["text"] is not None
                and old["text"] == new["text"]
            ):
                return None
        truncated = bool(force_truncated) or not (
            old["available"] and new["available"]
        )
        if old["text"] is not None and new["text"] is not None:
            added, removed = diff_counts(old["text"], new["text"])
        else:
            added, removed = 0, 0
        try:
            rel = resolved.relative_to(self.project_root).as_posix()
        except ValueError as exc:
            raise CaptureError("write target is outside the project") from exc
        return {
            "id": uuid.uuid4().hex,
            "conversation_id": self.ledger.conversation_id,
            "turn_index": turn_index,
            "tool": tool,
            "actor": "agent",
            "reverts_change_id": None,
            "path": rel,
            "created_at": now_iso(),
            "added": added,
            "removed": removed,
            "old_exists": bool(old["exists"]),
            "new_exists": bool(new["exists"]),
            "truncated": bool(truncated),
            "old_sha256": sha256(old["bytes"]) if old["bytes"] is not None else None,
            "new_sha256": sha256(new["bytes"]) if new["bytes"] is not None else None,
            "snapshot_version": 2,
            "group_id": group_id,
            "revert_batch_id": None,
        }

    def capture_after(
        self,
        tool_name: str,
        tool_input: dict[str, Any],
        tool_use_id: str,
    ) -> dict[str, Any] | list[dict[str, Any]] | None:
        if tool_name == "Bash":
            return self._capture_bash_after(tool_input, tool_use_id)
        del tool_input
        if tool_name not in FILE_WRITE_TOOLS:
            return None
        pending = self._pending.pop(tool_use_id, None)
        if pending is None:
            raise CaptureError(
                f"file change baseline missing for {tool_name} ({tool_use_id or 'no id'})"
            )
        if self.ledger is None:
            raise CaptureError("canonical ledger is unavailable for change capture")
        resolved: Path = pending["path"]
        old: dict[str, Any] = pending["old"]
        new = read_snapshot(resolved)
        change = self._build_change(
            tool=tool_name,
            resolved=resolved,
            old=old,
            new=new,
            turn_index=pending.get("turn_index"),
        )
        if change is None:
            return None
        write_change_snapshots(self.changes_root, change["id"], old, new)
        store: ConversationStore = self.ledger.store
        store.record_change(change)
        return store.get_change(self.ledger.conversation_id, change["id"]) or change

    def _capture_bash_after(
        self,
        tool_input: dict[str, Any],
        tool_use_id: str,
    ) -> list[dict[str, Any]]:
        del tool_input
        pending = self._pending_bash.pop(tool_use_id, None)
        if pending is None:
            raise CaptureError(
                f"bash change baseline missing ({tool_use_id or 'no id'})"
            )
        if self.ledger is None:
            raise CaptureError("canonical ledger is unavailable for change capture")
        shadow = self._shadow_workspace()
        try:
            result = shadow.finish(str(pending["before_tree"]))
        except ShadowError as exc:
            raise CaptureError(f"Git shadow capture failed: {exc}") from exc
        if not result.changes:
            return []
        group_id = uuid.uuid4().hex
        changes: list[dict[str, Any]] = []
        snapshots: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
        for entry in result.changes:
            try:
                resolved = resolve_write_target(self.project_root, entry["path"])
            except CaptureError:
                continue
            old = entry["old"]
            new = entry["new"]
            change = self._build_change(
                tool="Bash",
                resolved=resolved,
                old=old,
                new=new,
                turn_index=pending.get("turn_index"),
                group_id=group_id,
                force_truncated=bool(entry.get("truncated")),
            )
            if change is None:
                continue
            changes.append(change)
            snapshots.append((change, old, new))
        if not changes:
            return []
        for change, old, new in snapshots:
            write_change_snapshots(self.changes_root, change["id"], old, new)
        store: ConversationStore = self.ledger.store
        store.record_changes(changes)
        group = store.list_changes_by_group(self.ledger.conversation_id, group_id)
        return group or changes

    def clear_pending(self) -> None:
        self._pending.clear()
        self._pending_bash.clear()


def revert_change(
    project_root: str | Path,
    conversation_id: str,
    change_id: str,
    *,
    force: bool = False,
    store: ConversationStore | None = None,
) -> dict[str, Any]:
    """Restore one change or its whole Bash group, recording rollback rows."""
    root = Path(project_root).expanduser().resolve()
    own_store = store is None
    if store is None:
        store = ConversationStore(root)
    try:
        target = store.get_change(conversation_id, change_id)
        if target is None:
            raise RevertUnavailableError(f"change not found: {change_id}")
        group_id = target.get("group_id")
        if group_id:
            targets = store.list_changes_by_group(conversation_id, str(group_id))
        else:
            targets = [target]
        if not targets:
            targets = [target]
        if any(not item.get("can_revert") for item in targets):
            raise RevertUnavailableError("change group has no revertable snapshot")
        state_root = root / ".aigis" / "conversations" / conversation_id
        changes_root = state_root / "changes"
        plans: list[dict[str, Any]] = []
        seen_paths: set[str] = set()
        for item in targets:
            resolved = resolve_write_target(root, str(item.get("path") or ""))
            rel = resolved.relative_to(root).as_posix()
            if rel in seen_paths:
                raise RevertUnavailableError(f"duplicate path in change group: {rel}")
            seen_paths.add(rel)
            old_bin = changes_root / f"{item['id']}.old.bin"
            try:
                target_bytes = old_bin.read_bytes()
            except OSError as exc:
                raise RevertUnavailableError("old snapshot is missing") from exc
            old_exists = bool(item.get("old_exists"))
            current = read_snapshot(resolved)
            if not current["available"] or current["bytes"] is None:
                raise RevertUnavailableError("current file is unreadable")
            if current["exists"] == old_exists and (
                not old_exists or current["bytes"] == target_bytes
            ):
                continue
            expected_exists = bool(item.get("new_exists"))
            matches_after = current["exists"] == expected_exists and (
                not expected_exists
                or (
                    bool(item.get("new_sha256"))
                    and sha256(current["bytes"]) == item.get("new_sha256")
                )
            )
            if not matches_after and not force:
                raise RevertConflictError(
                    f"current file no longer matches the change ({rel}); use --force to overwrite"
                )
            old_text = target_bytes.decode("utf-8", errors="replace")
            current_text = current["text"] or ""
            if current["exists"]:
                added, removed = diff_counts(current_text, old_text)
            else:
                added, removed = diff_counts("", old_text)
            plans.append(
                {
                    "target": item,
                    "resolved": resolved,
                    "rel": rel,
                    "current": current,
                    "old_bytes": target_bytes,
                    "old_text": old_text,
                    "old_exists": old_exists,
                    "added": added,
                    "removed": removed,
                }
            )
        if not plans:
            return {
                "change": None,
                "changes": [],
                "noop": True,
                "conversation_id": conversation_id,
            }
        rollback_group_id = uuid.uuid4().hex if len(plans) > 1 else None
        rollback_rows: list[dict[str, Any]] = []
        new_snapshots: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
        for plan in plans:
            item = plan["target"]
            current = plan["current"]
            old_exists = plan["old_exists"]
            rollback_id = uuid.uuid4().hex
            plan["rollback_id"] = rollback_id
            rollback = {
                "id": rollback_id,
                "conversation_id": conversation_id,
                "turn_index": None,
                "tool": "Revert",
                "actor": "user",
                "reverts_change_id": item["id"],
                "path": plan["rel"],
                "created_at": now_iso(),
                "added": plan["added"],
                "removed": plan["removed"],
                "old_exists": bool(current["exists"]),
                "new_exists": old_exists,
                "truncated": False,
                "old_sha256": sha256(current["bytes"]) if current["exists"] else None,
                "new_sha256": sha256(plan["old_bytes"]) if old_exists else None,
                "snapshot_version": 2,
                "group_id": rollback_group_id,
                "revert_batch_id": None,
            }
            new_snapshot = {
                "bytes": plan["old_bytes"],
                "text": plan["old_text"],
                "exists": old_exists,
                "available": True,
            }
            rollback_rows.append(rollback)
            new_snapshots.append((rollback, current, new_snapshot))
            plan["next_snapshot"] = new_snapshot
            write_change_snapshots(
                changes_root, rollback_id, current, new_snapshot
            )
        applied: list[dict[str, Any]] = []
        try:
            for plan in plans:
                resolved: Path = plan["resolved"]
                if plan["old_exists"]:
                    _atomic_write_bytes(resolved, plan["old_bytes"])
                elif resolved.exists():
                    resolved.unlink()
                applied.append(plan)
        except OSError as exc:
            for done in reversed(applied):
                current = done["current"]
                resolved = done["resolved"]
                try:
                    if current["exists"]:
                        _atomic_write_bytes(resolved, current["bytes"] or b"")
                    elif resolved.exists():
                        resolved.unlink()
                except OSError:
                    pass
            raise CaptureError(f"could not restore file: {exc}") from exc
        try:
            store.record_changes(rollback_rows)
            stored_rows: list[dict[str, Any]] = []
            for row in rollback_rows:
                stored = store.get_change(conversation_id, row["id"]) or row
                stored_rows.append(stored)
                store.append_event(
                    conversation_id,
                    "file_changed",
                    {"change": stored},
                )
        except Exception as exc:  # noqa: BLE001 - restore on ledger failure
            for plan in reversed(applied):
                current = plan["current"]
                resolved = plan["resolved"]
                try:
                    if current["exists"]:
                        _atomic_write_bytes(resolved, current["bytes"] or b"")
                    elif resolved.exists():
                        resolved.unlink()
                except OSError:
                    pass
            raise CaptureError(f"could not record rollback: {exc}") from exc
        return {
            "change": stored_rows[0] if len(stored_rows) == 1 else None,
            "changes": stored_rows,
            "noop": False,
            "conversation_id": conversation_id,
        }
    finally:
        if own_store:
            store.close()
