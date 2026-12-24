"""SQLite conversation index for Aigis.

The UI session index is deliberately separate from the long-term memory
router: this database stores conversations, the UI event timeline and file
change metadata under `<project_root>/.aigis/`.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

DEFAULT_TITLE = "新会话"
DEFAULT_TITLE_EN = "New session"
# A conversation created before the UI language changed still carries the old
# language's placeholder title. Keep recognizing both so the first user
# message can replace either one with a real title.
DEFAULT_TITLES = frozenset({DEFAULT_TITLE, DEFAULT_TITLE_EN, ""})
MAX_TITLE_CHARS = 60
STATE_DIR_NAME = ".aigis"
LEGACY_STATE_DIR_NAMES = (".aegis", ".agentsafe")


def _message_columns(payload: Any) -> tuple[str | None, str | None]:
    """Split a daemon ``aigisMessage`` payload into storable columns."""
    if not isinstance(payload, dict):
        return None, None
    code = payload.get("code")
    if not isinstance(code, str) or not code:
        return None, None
    params = payload.get("params")
    encoded = (
        json.dumps(params, ensure_ascii=False, sort_keys=True)
        if isinstance(params, dict) and params
        else "{}"
    )
    return code, encoded


def _stored_message(row: sqlite3.Row) -> dict[str, Any] | None:
    """Rebuild a stored ``aigisMessage`` payload from its columns."""
    code = row["reason_code"]
    if not isinstance(code, str) or not code:
        return None
    try:
        params = json.loads(row["reason_params"]) if row["reason_params"] else {}
    except (TypeError, json.JSONDecodeError):
        params = {}
    if not isinstance(params, dict):
        params = {}
    message: dict[str, Any] = {"code": code}
    if params:
        message["params"] = params
    return message


def resolve_state_dir(project_root: Path) -> Path:
    """Return the project's state directory, adopting pre-rename history.

    On the first Aigis start after an upgrade, rename `.aegis` or `.agentsafe`
    to `.aigis`. If another process still has the old directory open, keep
    using it instead of silently starting from an empty index.
    """
    current = project_root / STATE_DIR_NAME
    if current.exists():
        return current
    for legacy_name in LEGACY_STATE_DIR_NAMES:
        legacy = project_root / legacy_name
        if not legacy.exists():
            continue
        try:
            legacy.rename(current)
            return current
        except OSError:
            return legacy
    return current


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def derive_title(text: str, fallback: str = DEFAULT_TITLE) -> str:
    compact = " ".join((text or "").split()).strip()
    if not compact:
        return fallback
    if len(compact) <= MAX_TITLE_CHARS:
        return compact
    return compact[: MAX_TITLE_CHARS - 1] + "…"


class ConversationStore:
    """Thread-safe store shared by every conversation runtime."""

    def __init__(
        self,
        project_root: str | Path,
        *,
        default_title: str = DEFAULT_TITLE,
    ) -> None:
        self.project_root = Path(project_root).expanduser().resolve()
        self.default_title = default_title or DEFAULT_TITLE
        self.state_dir = resolve_state_dir(self.project_root)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.state_dir / "conversations.db"
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.path),
            check_same_thread=False,
            timeout=15,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._init_schema()

    def set_default_title(self, title: str) -> None:
        """Set the placeholder used by conversations created from now on."""
        self.default_title = title or DEFAULT_TITLE

    # -- schema -------------------------------------------------------------

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                claude_session_id TEXT NOT NULL,
                session_ready INTEGER NOT NULL DEFAULT 0,
                rebuilt INTEGER NOT NULL DEFAULT 0,
                focus_root TEXT,
                backend TEXT NOT NULL DEFAULT 'claude-code'
            );

            CREATE TABLE IF NOT EXISTS events (
                conversation_id TEXT NOT NULL,
                seq INTEGER NOT NULL,
                ts TEXT NOT NULL,
                type TEXT NOT NULL,
                data_json TEXT NOT NULL,
                PRIMARY KEY (conversation_id, seq),
                FOREIGN KEY (conversation_id)
                    REFERENCES conversations(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS turns (
                conversation_id TEXT NOT NULL,
                turn_index INTEGER NOT NULL,
                access_mode TEXT,
                started_at TEXT NOT NULL,
                ended_at TEXT,
                result_json TEXT,
                PRIMARY KEY (conversation_id, turn_index),
                FOREIGN KEY (conversation_id)
                    REFERENCES conversations(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS changes (
                id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                turn_index INTEGER,
                tool TEXT NOT NULL,
                path TEXT NOT NULL,
                created_at TEXT NOT NULL,
                added INTEGER NOT NULL DEFAULT 0,
                removed INTEGER NOT NULL DEFAULT 0,
                old_exists INTEGER NOT NULL DEFAULT 0,
                new_exists INTEGER NOT NULL DEFAULT 0,
                truncated INTEGER NOT NULL DEFAULT 0,
                actor TEXT NOT NULL DEFAULT 'agent',
                reverts_change_id TEXT,
                old_sha256 TEXT,
                new_sha256 TEXT,
                snapshot_version INTEGER NOT NULL DEFAULT 1,
                group_id TEXT,
                revert_batch_id TEXT,
                FOREIGN KEY (conversation_id)
                    REFERENCES conversations(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS revert_batches (
                id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                source_turn_index INTEGER,
                mode TEXT NOT NULL,
                actor TEXT NOT NULL DEFAULT 'user',
                created_at TEXT NOT NULL,
                summary_json TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (conversation_id)
                    REFERENCES conversations(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS revert_batch_items (
                batch_id TEXT NOT NULL,
                path TEXT NOT NULL,
                source_change_id TEXT,
                operation_group_id TEXT,
                status TEXT NOT NULL,
                reason TEXT,
                expected_exists INTEGER NOT NULL DEFAULT 0,
                expected_sha256 TEXT,
                before_exists INTEGER NOT NULL DEFAULT 0,
                before_sha256 TEXT,
                current_sha256 TEXT,
                resulting_change_id TEXT,
                PRIMARY KEY (batch_id, path),
                FOREIGN KEY (batch_id)
                    REFERENCES revert_batches(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_events_conversation_seq
                ON events(conversation_id, seq);
            CREATE INDEX IF NOT EXISTS idx_conversations_updated
                ON conversations(updated_at DESC);
            CREATE INDEX IF NOT EXISTS idx_changes_conversation
                ON changes(conversation_id, created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_revert_batches_conversation
                ON revert_batches(conversation_id, created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_revert_batch_items_batch
                ON revert_batch_items(batch_id);

            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS route_health (
                profile_id TEXT PRIMARY KEY,
                consecutive_failures INTEGER NOT NULL DEFAULT 0,
                opened_until TEXT,
                last_error TEXT,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS usage_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT,
                turn_index INTEGER,
                profile_id TEXT,
                profile_name TEXT,
                model TEXT NOT NULL DEFAULT '',
                input_tokens INTEGER NOT NULL DEFAULT 0,
                output_tokens INTEGER NOT NULL DEFAULT 0,
                cache_creation_tokens INTEGER NOT NULL DEFAULT 0,
                cache_read_tokens INTEGER NOT NULL DEFAULT 0,
                cost_usd REAL NOT NULL DEFAULT 0,
                route_enabled INTEGER NOT NULL DEFAULT 0,
                route_order INTEGER,
                attempt_index INTEGER NOT NULL DEFAULT 1,
                is_error INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_usage_created
                ON usage_records(created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_usage_profile
                ON usage_records(profile_id, created_at DESC);
            """
        )
        self._ensure_columns(
            "conversations",
            {"backend": "TEXT NOT NULL DEFAULT 'claude-code'"},
        )
        self._ensure_columns(
            "changes",
            {
                "actor": "TEXT NOT NULL DEFAULT 'agent'",
                "reverts_change_id": "TEXT",
                "old_sha256": "TEXT",
                "new_sha256": "TEXT",
                "snapshot_version": "INTEGER NOT NULL DEFAULT 1",
                "group_id": "TEXT",
                "revert_batch_id": "TEXT",
            },
        )
        self._ensure_columns(
            "revert_batch_items",
            {
                # Stable code plus scalar params let the UI localize reasons
                # without translating the raw text stored for older clients.
                "reason_code": "TEXT",
                "reason_params": "TEXT",
            },
        )
        self._ensure_columns(
            "usage_records",
            {
                "route_enabled": "INTEGER NOT NULL DEFAULT 0",
                "route_order": "INTEGER",
                "attempt_index": "INTEGER NOT NULL DEFAULT 1",
                "is_error": "INTEGER NOT NULL DEFAULT 0",
            },
        )
        self._ensure_columns(
            "conversations",
            {
                # Existing conversations predate focus sessions and stay
                # neutral: no focus root means the primary project.
                "focus_root": "TEXT",
            },
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_changes_group "
            "ON changes(conversation_id, group_id)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_changes_revert_batch "
            "ON changes(conversation_id, revert_batch_id)"
        )
        self._conn.commit()

    def _ensure_columns(self, table: str, columns: dict[str, str]) -> None:
        existing = {
            str(row["name"])
            for row in self._conn.execute(f"PRAGMA table_info({table})").fetchall()
        }
        for name, definition in columns.items():
            if name not in existing:
                self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")

    # -- project settings ---------------------------------------------------

    def get_setting(self, key: str, default: Any = None) -> Any:
        """Return one project-scoped setting, or default when unset.

        Settings are never stored in the global user-data directory: the
        exact-command auto-allow switch belongs to a project, just like the
        `.aigis` index that records it.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT value_json FROM settings WHERE key = ?",
                (str(key),),
            ).fetchone()
        if row is None:
            return default
        try:
            return json.loads(row["value_json"])
        except (TypeError, ValueError):
            return default

    def set_setting(self, key: str, value: Any) -> None:
        encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO settings (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (str(key), encoded, now_iso()),
            )
            self._conn.commit()

    # -- conversations ------------------------------------------------------

    @staticmethod
    def _normalize_backend(backend: Any) -> str:
        value = str(backend or "claude-code").strip().lower()
        if not value:
            return "claude-code"
        if len(value) > 32 or not all(
            ch.isalnum() or ch in "._-" for ch in value
        ):
            raise ValueError(f"invalid conversation backend: {backend!r}")
        return value

    def create_conversation(
        self,
        *,
        title: str | None = None,
        conversation_id: str | None = None,
        focus_root: str | None = None,
        backend: str = "claude-code",
    ) -> dict[str, Any]:
        conversation_id = conversation_id or str(uuid.uuid4())
        ts = now_iso()
        clean_title = " ".join((title or "").split()).strip() or self.default_title
        clean_focus = str(focus_root).strip() if isinstance(focus_root, str) else ""
        clean_backend = self._normalize_backend(backend)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO conversations
                    (id, title, created_at, updated_at, claude_session_id,
                     session_ready, rebuilt, focus_root, backend)
                VALUES (?, ?, ?, ?, ?, 0, 0, ?, ?)
                """,
                (
                    conversation_id,
                    clean_title,
                    ts,
                    ts,
                    conversation_id,
                    clean_focus or None,
                    clean_backend,
                ),
            )
            self._conn.commit()
            row = self._get_conversation_row(conversation_id)
        if row is None:
            raise RuntimeError("failed to create conversation")
        return self._row_to_conversation(row)

    def ensure_default(self) -> dict[str, Any]:
        conversations = self.list_conversations()
        if conversations:
            return conversations[0]
        return self.create_conversation()

    def list_conversations(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT c.*,
                       (SELECT COUNT(*) FROM events e
                         WHERE e.conversation_id = c.id
                           AND e.type = 'user_message') AS message_count
                FROM conversations c
                ORDER BY c.updated_at DESC
                """
            ).fetchall()
        return [self._row_to_conversation(row) for row in rows]

    def get_conversation(self, conversation_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._get_conversation_row(conversation_id)
        return self._row_to_conversation(row) if row else None

    def _get_conversation_row(self, conversation_id: str) -> sqlite3.Row | None:
        return self._conn.execute(
            """
            SELECT c.*,
                   (SELECT COUNT(*) FROM events e
                     WHERE e.conversation_id = c.id
                       AND e.type = 'user_message') AS message_count
            FROM conversations c
            WHERE c.id = ?
            """,
            (conversation_id,),
        ).fetchone()

    def set_conversation_backend(
        self, conversation_id: str, backend: str
    ) -> bool:
        clean_backend = self._normalize_backend(backend)
        ts = now_iso()
        with self._lock:
            cursor = self._conn.execute(
                """
                UPDATE conversations
                   SET backend = ?, updated_at = ?
                 WHERE id = ?
                """,
                (clean_backend, ts, conversation_id),
            )
            self._conn.commit()
        return cursor.rowcount > 0

    def rename_conversation(self, conversation_id: str, title: str) -> dict[str, Any] | None:
        clean_title = " ".join((title or "").split()).strip()
        if not clean_title:
            return None
        ts = now_iso()
        with self._lock:
            cursor = self._conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                (clean_title[:120], ts, conversation_id),
            )
            self._conn.commit()
            if cursor.rowcount == 0:
                return None
            row = self._get_conversation_row(conversation_id)
        return self._row_to_conversation(row) if row else None

    def delete_conversation(self, conversation_id: str) -> bool:
        with self._lock:
            cursor = self._conn.execute(
                "DELETE FROM conversations WHERE id = ?",
                (conversation_id,),
            )
            self._conn.commit()
        return cursor.rowcount > 0

    def mark_session(
        self,
        conversation_id: str,
        *,
        session_id: str,
        ready: bool,
        rebuilt: bool | None = None,
    ) -> None:
        with self._lock:
            if rebuilt is None:
                self._conn.execute(
                    """
                    UPDATE conversations
                       SET claude_session_id = ?, session_ready = ?, updated_at = ?
                     WHERE id = ?
                    """,
                    (session_id, int(ready), now_iso(), conversation_id),
                )
            else:
                self._conn.execute(
                    """
                    UPDATE conversations
                       SET claude_session_id = ?, session_ready = ?,
                           rebuilt = ?, updated_at = ?
                     WHERE id = ?
                    """,
                    (session_id, int(ready), int(rebuilt), now_iso(), conversation_id),
                )
            self._conn.commit()

    def touch_conversation(
        self,
        conversation_id: str,
        *,
        title_from: str | None = None,
    ) -> None:
        """Update activity time; optionally replace the default title."""
        ts = now_iso()
        with self._lock:
            if title_from:
                row = self._conn.execute(
                    "SELECT title FROM conversations WHERE id = ?",
                    (conversation_id,),
                ).fetchone()
                if row is not None and row["title"] in DEFAULT_TITLES:
                    self._conn.execute(
                        "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                        (derive_title(title_from, self.default_title), ts, conversation_id),
                    )
                else:
                    self._conn.execute(
                        "UPDATE conversations SET updated_at = ? WHERE id = ?",
                        (ts, conversation_id),
                    )
            else:
                self._conn.execute(
                    "UPDATE conversations SET updated_at = ? WHERE id = ?",
                    (ts, conversation_id),
                )
            self._conn.commit()

    # -- events -------------------------------------------------------------

    def append_event(
        self,
        conversation_id: str,
        event_type: str,
        data: dict[str, Any] | None = None,
        *,
        ts: str | None = None,
    ) -> dict[str, Any]:
        event_ts = ts or now_iso()
        payload = json.dumps(data or {}, ensure_ascii=False)
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(MAX(seq), 0) AS seq FROM events WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            seq = int(row["seq"]) + 1
            self._conn.execute(
                """
                INSERT INTO events (conversation_id, seq, ts, type, data_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (conversation_id, seq, event_ts, event_type, payload),
            )
            self._conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (event_ts, conversation_id),
            )
            self._conn.commit()

        if event_type == "user_message":
            self.touch_conversation(
                conversation_id,
                title_from=str((data or {}).get("text", "")),
            )

        return {
            "conversation_id": conversation_id,
            "seq": seq,
            "ts": event_ts,
            "type": event_type,
            "data": data or {},
        }

    def events_since(
        self,
        conversation_id: str,
        since: int,
        *,
        limit: int = 1000,
    ) -> tuple[list[dict[str, Any]], int]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT conversation_id, seq, ts, type, data_json
                FROM events
                WHERE conversation_id = ? AND seq > ?
                ORDER BY seq ASC
                LIMIT ?
                """,
                (conversation_id, since, limit),
            ).fetchall()
        events: list[dict[str, Any]] = []
        for row in rows:
            try:
                data = json.loads(row["data_json"])
            except json.JSONDecodeError:
                data = {"raw": row["data_json"]}
            events.append(
                {
                    "conversation_id": row["conversation_id"],
                    "seq": row["seq"],
                    "ts": row["ts"],
                    "type": row["type"],
                    "data": data,
                }
            )
        last_seq = events[-1]["seq"] if events else since
        return events, last_seq

    def events_before(
        self,
        conversation_id: str,
        before: int,
        *,
        limit: int = 1000,
    ) -> tuple[list[dict[str, Any]], int]:
        """Return the newest events older than ``before``, in ascending order."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT conversation_id, seq, ts, type, data_json
                FROM events
                WHERE conversation_id = ? AND seq < ?
                ORDER BY seq DESC
                LIMIT ?
                """,
                (conversation_id, before, limit),
            ).fetchall()
        events: list[dict[str, Any]] = []
        for row in reversed(rows):
            try:
                data = json.loads(row["data_json"])
            except json.JSONDecodeError:
                data = {"raw": row["data_json"]}
            events.append(
                {
                    "conversation_id": row["conversation_id"],
                    "seq": row["seq"],
                    "ts": row["ts"],
                    "type": row["type"],
                    "data": data,
                }
            )
        first_seq = events[0]["seq"] if events else before
        return events, first_seq

    def events_latest(
        self,
        conversation_id: str,
        *,
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        """Return the newest ``limit`` events in ascending order."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT conversation_id, seq, ts, type, data_json
                FROM events
                WHERE conversation_id = ?
                ORDER BY seq DESC
                LIMIT ?
                """,
                (conversation_id, limit),
            ).fetchall()
        events: list[dict[str, Any]] = []
        for row in reversed(rows):
            try:
                data = json.loads(row["data_json"])
            except json.JSONDecodeError:
                data = {"raw": row["data_json"]}
            events.append(
                {
                    "conversation_id": row["conversation_id"],
                    "seq": row["seq"],
                    "ts": row["ts"],
                    "type": row["type"],
                    "data": data,
                }
            )
        return events

    def trace_events(
        self,
        conversation_id: str,
        *,
        limit: int = 5000,
    ) -> list[dict[str, Any]]:
        """Return the newest trace-relevant events in ascending order.

        Streaming deltas, SDK system notices and tool-progress heartbeats are
        the bulk of a long turn but never become X-Ray entries. Filtering them
        in SQLite keeps the trace view complete without shipping the whole
        turn (or relying on the 20k live window) to the renderer.
        """
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT conversation_id, seq, ts, type, data_json
                FROM events
                WHERE conversation_id = ?
                  AND (
                    type <> 'claude'
                    OR COALESCE(json_extract(data_json, '$.type'), '')
                       IN ('assistant', 'user', 'result')
                  )
                ORDER BY seq DESC
                LIMIT ?
                """,
                (conversation_id, limit),
            ).fetchall()
        events: list[dict[str, Any]] = []
        for row in reversed(rows):
            try:
                data = json.loads(row["data_json"])
            except json.JSONDecodeError:
                data = {"raw": row["data_json"]}
            events.append(
                {
                    "conversation_id": row["conversation_id"],
                    "seq": row["seq"],
                    "ts": row["ts"],
                    "type": row["type"],
                    "data": data,
                }
            )
        return events

    # -- turns --------------------------------------------------------------

    def start_turn(
        self,
        conversation_id: str,
        turn_index: int,
        *,
        access_mode: str | None = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO turns
                    (conversation_id, turn_index, access_mode, started_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(conversation_id, turn_index) DO UPDATE SET
                    access_mode = excluded.access_mode,
                    started_at = excluded.started_at,
                    ended_at = NULL,
                    result_json = NULL
                """,
                (conversation_id, turn_index, access_mode, now_iso()),
            )
            self._conn.commit()

    def end_turn(
        self,
        conversation_id: str,
        turn_index: int,
        *,
        access_mode: str | None = None,
        result: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE turns
                   SET ended_at = ?, access_mode = COALESCE(?, access_mode),
                       result_json = ?
                 WHERE conversation_id = ? AND turn_index = ?
                """,
                (
                    now_iso(),
                    access_mode,
                    json.dumps(result or {}, ensure_ascii=False),
                    conversation_id,
                    turn_index,
                ),
            )
            self._conn.commit()

    # -- file changes -------------------------------------------------------

    def record_change(self, change: dict[str, Any]) -> None:
        self.record_changes([change])

    def record_changes(self, changes: list[dict[str, Any]]) -> None:
        if not changes:
            return
        with self._lock:
            try:
                self._insert_changes(changes)
                self._conn.commit()
            except Exception:
                # A grouped rollback must never leave a partial set of rows.
                self._conn.rollback()
                raise

    def record_revert_batch(
        self,
        batch: dict[str, Any],
        items: list[dict[str, Any]],
        changes: list[dict[str, Any]],
    ) -> None:
        """Persist one human turn-revert batch atomically.

        The successful file writes become normal change rows; the batch and
        every unchanged/conflict/skipped/blocked item live beside them so the
        UI can show the exact boundary of a partial revert.
        """
        with self._lock:
            try:
                self._insert_changes(changes)
                self._conn.execute(
                    """
                    INSERT INTO revert_batches
                        (id, conversation_id, source_turn_index, mode,
                         actor, created_at, summary_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        batch["id"],
                        batch["conversation_id"],
                        batch.get("source_turn_index"),
                        batch.get("mode", "partial_turn"),
                        batch.get("actor", "user"),
                        batch["created_at"],
                        json.dumps(batch.get("summary") or {}, ensure_ascii=False),
                    ),
                )
                self._conn.executemany(
                    """
                    INSERT INTO revert_batch_items
                        (batch_id, path, source_change_id, operation_group_id,
                         status, reason, reason_code, reason_params,
                         expected_exists, expected_sha256,
                         before_exists, before_sha256, current_sha256,
                         resulting_change_id)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            item["batch_id"],
                            item["path"],
                            item.get("source_change_id"),
                            item.get("operation_group_id"),
                            item["status"],
                            item.get("reason"),
                            *_message_columns(item.get("aigisMessage")),
                            int(bool(item.get("expected_exists", False))),
                            item.get("expected_sha256"),
                            int(bool(item.get("before_exists", False))),
                            item.get("before_sha256"),
                            item.get("current_sha256"),
                            item.get("resulting_change_id"),
                        )
                        for item in items
                    ],
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def _insert_changes(self, changes: list[dict[str, Any]]) -> None:
        if not changes:
            return
        self._conn.executemany(
            """
            INSERT INTO changes
                (id, conversation_id, turn_index, tool, path, created_at,
                 added, removed, old_exists, new_exists, truncated,
                 actor, reverts_change_id, old_sha256, new_sha256,
                 snapshot_version, group_id, revert_batch_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    change["id"],
                    change["conversation_id"],
                    change.get("turn_index"),
                    change["tool"],
                    change["path"],
                    change["created_at"],
                    int(change.get("added", 0)),
                    int(change.get("removed", 0)),
                    int(bool(change.get("old_exists", False))),
                    int(bool(change.get("new_exists", False))),
                    int(bool(change.get("truncated", False))),
                    str(change.get("actor", "agent")),
                    change.get("reverts_change_id"),
                    change.get("old_sha256"),
                    change.get("new_sha256"),
                    int(change.get("snapshot_version", 1)),
                    change.get("group_id"),
                    change.get("revert_batch_id"),
                )
                for change in changes
            ],
        )

    def list_changes(
        self,
        conversation_id: str,
        *,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM changes
                 WHERE conversation_id = ?
                 ORDER BY created_at DESC
                 LIMIT ?
                """,
                (conversation_id, limit),
            ).fetchall()
            changes = [self._row_to_change(row) for row in rows]
            return self._decorate_group_revertability(conversation_id, changes)

    def list_changes_by_group(
        self,
        conversation_id: str,
        group_id: str,
    ) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM changes
                 WHERE conversation_id = ? AND group_id = ?
                 ORDER BY created_at ASC, path ASC
                """,
                (conversation_id, group_id),
            ).fetchall()
            changes = [self._row_to_change(row) for row in rows]
            return self._decorate_group_revertability(conversation_id, changes)

    def list_changes_for_turn(
        self,
        conversation_id: str,
        turn_index: int,
    ) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT rowid AS change_rowid, * FROM changes
                 WHERE conversation_id = ? AND turn_index = ?
                 ORDER BY created_at ASC, change_rowid ASC
                """,
                (conversation_id, turn_index),
            ).fetchall()
            changes = [self._row_to_change(row) for row in rows]
            return self._decorate_group_revertability(conversation_id, changes)

    def list_change_groups(
        self,
        conversation_id: str,
        *,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Return the change ledger grouped by turn and standalone actions.

        Groups are newest-first. A turn contains operation groups (the existing
        ``group_id`` atomic unit for Bash/aigis_exec) plus independent files.
        Human edits, reverts and unattributed external changes never share an
        AI turn group.
        """
        safe_limit = max(1, min(int(limit), 500))
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM (
                    SELECT rowid AS change_rowid, * FROM changes
                     WHERE conversation_id = ?
                     ORDER BY created_at DESC, change_rowid DESC
                     LIMIT 10000
                )
                ORDER BY created_at ASC, change_rowid ASC
                """,
                (conversation_id,),
            ).fetchall()
            all_changes = self._decorate_group_revertability(
                conversation_id,
                [self._row_to_change(row) for row in rows],
            )
            prompts = self._turn_prompts(conversation_id)
            batches = self._revert_batch_groups(
                conversation_id,
                limit=safe_limit,
            )
            batch_ids = {
                str(batch["revert_batch_id"])
                for batch in batches
                if batch.get("revert_batch_id")
            }
            reverted_source_ids = {
                str(change["reverts_change_id"])
                for change in all_changes
                if change.get("tool") == "Revert"
                and change.get("reverts_change_id")
            }
            change_rank = {
                str(change["id"]): index
                for index, change in enumerate(all_changes)
            }
            latest_non_revert: dict[str, dict[str, Any]] = {}
            for change in all_changes:
                if change.get("tool") != "Revert":
                    latest_non_revert[str(change["path"])] = change

            grouped: dict[str, dict[str, Any]] = {}
            for change in all_changes:
                batch_id = change.get("revert_batch_id")
                if batch_id and str(batch_id) in batch_ids:
                    # The batch group below is the authoritative view; it also
                    # contains unchanged/conflict/skipped rows that have no
                    # change record.
                    continue
                key, kind, turn_index = self._change_group_key(change)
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

            groups = [
                self._build_change_group(
                    group,
                    prompts=prompts,
                    reverted_source_ids=reverted_source_ids,
                    latest_non_revert=latest_non_revert,
                    change_rank=change_rank,
                )
                for group in grouped.values()
            ]
            groups.extend(batches)

        groups.sort(
            key=lambda group: (str(group["latest_at"]), str(group["key"])),
            reverse=True,
        )
        return groups[:safe_limit]

    @staticmethod
    def _change_group_key(
        change: dict[str, Any],
    ) -> tuple[str, str, int | None]:
        tool = str(change.get("tool") or "")
        actor = str(change.get("actor") or "agent")
        change_id = str(change["id"])
        turn_index = change.get("turn_index")
        if tool == "Revert":
            group_id = change.get("group_id")
            if group_id:
                return f"revert-group:{group_id}", "revert", None
            return f"revert:{change_id}", "revert", None
        if actor == "user":
            group_id = change.get("group_id")
            if tool == "TeamGuard" and group_id:
                # One human-approved proposal is one rollback unit, even when
                # it touched several files. Keep the existing human_edit UI
                # kind instead of introducing a second human-write type.
                return f"team-guard:{group_id}", "human_edit", None
            if tool == "Editor":
                return f"human:{change_id}", "human_edit", None
            return f"user:{change_id}", "human_edit", None
        if isinstance(turn_index, int):
            return f"turn:{turn_index}", "agent_turn", turn_index
        group_id = change.get("group_id")
        if group_id:
            return f"agent-group:{group_id}", "agent_other", None
        return f"agent:{change_id}", "agent_other", None

    def _build_change_group(
        self,
        group: dict[str, Any],
        *,
        prompts: dict[int, str],
        reverted_source_ids: set[str],
        latest_non_revert: dict[str, dict[str, Any]],
        change_rank: dict[str, int],
    ) -> dict[str, Any]:
        changes: list[dict[str, Any]] = group["changes"]
        first = changes[0]
        last = changes[-1]
        per_path: dict[str, list[dict[str, Any]]] = {}
        for change in changes:
            per_path.setdefault(str(change["path"]), []).append(change)

        files: list[dict[str, Any]] = []
        for path, path_changes in per_path.items():
            earliest = path_changes[0]
            latest = path_changes[-1]
            operation_ids = sorted(
                {
                    str(change["group_id"])
                    for change in path_changes
                    if change.get("group_id")
                }
            )
            later_change = latest_non_revert.get(path)
            later_rank = (
                change_rank.get(str(later_change["id"]))
                if later_change is not None
                else None
            )
            superseded = bool(
                later_change is not None
                and later_rank is not None
                and later_rank > change_rank.get(str(latest["id"]), -1)
            )
            reverted = any(
                str(change["id"]) in reverted_source_ids
                for change in path_changes
            )
            can_revert = all(
                int(change.get("snapshot_version") or 1) >= 2
                and not bool(change.get("truncated"))
                for change in (earliest, latest)
            )
            files.append(
                {
                    "path": path,
                    "change_ids": [str(change["id"]) for change in path_changes],
                    "latest_change_id": str(latest["id"]),
                    "latest_change": latest,
                    "change_count": len(path_changes),
                    "added": sum(int(change.get("added") or 0) for change in path_changes),
                    "removed": sum(
                        int(change.get("removed") or 0) for change in path_changes
                    ),
                    "before_exists": bool(earliest.get("old_exists")),
                    "after_exists": bool(latest.get("new_exists")),
                    "before_sha256": earliest.get("old_sha256"),
                    "after_sha256": latest.get("new_sha256"),
                    "can_revert": can_revert,
                    "reverted": reverted,
                    "superseded": superseded,
                    "operation_group_id": (
                        operation_ids[0] if len(operation_ids) == 1 else None
                    ),
                    "operation_group_ids": operation_ids,
                    "tool": str(latest.get("tool") or ""),
                }
            )

        operations: list[dict[str, Any]] = []
        operation_files: dict[str, list[dict[str, Any]]] = {}
        for file in files:
            for group_id in file["operation_group_ids"]:
                operation_files.setdefault(group_id, []).append(file)
        for group_id, grouped_files in operation_files.items():
            operations.append(
                {
                    "group_id": group_id,
                    "file_paths": [file["path"] for file in grouped_files],
                    "file_count": len(grouped_files),
                    "tool": next(
                        (file["tool"] for file in grouped_files if file["tool"]),
                        "Bash",
                    ),
                    "atomic": True,
                    "can_select": all(file["can_revert"] for file in grouped_files),
                }
            )

        reverted_count = sum(1 for file in files if file["reverted"])
        superseded_count = sum(1 for file in files if file["superseded"])
        if files and reverted_count == len(files):
            status = "reverted"
        elif reverted_count > 0:
            status = "partially_reverted"
        elif files and superseded_count == len(files):
            status = "superseded"
        else:
            status = "open"
        turn_index = group.get("turn_index")
        return {
            "key": group["key"],
            "kind": group["kind"],
            "turn_index": turn_index,
            "prompt": (
                prompts.get(turn_index)
                if group["kind"] == "agent_turn" and isinstance(turn_index, int)
                else None
            ),
            "started_at": str(first["created_at"]),
            "latest_at": str(last["created_at"]),
            "change_count": len(changes),
            "file_count": len(files),
            "added": sum(int(change.get("added") or 0) for change in changes),
            "removed": sum(int(change.get("removed") or 0) for change in changes),
            "status": status,
            "files": files,
            "operations": operations,
            "revert_batch_id": None,
            "source_turn_index": turn_index if isinstance(turn_index, int) else None,
        }

    def _turn_prompts(self, conversation_id: str) -> dict[int, str]:
        rows = self._conn.execute(
            """
            SELECT type, data_json FROM events
             WHERE conversation_id = ?
               AND type IN ('user_message', 'turn_started')
             ORDER BY seq ASC
            """,
            (conversation_id,),
        ).fetchall()
        prompts: dict[int, str] = {}
        pending_text: str | None = None
        for row in rows:
            try:
                data = json.loads(row["data_json"])
            except (TypeError, json.JSONDecodeError):
                continue
            if not isinstance(data, dict):
                continue
            if row["type"] == "user_message":
                text = str(data.get("text") or "").strip()
                turn_index = data.get("turn_index")
                if isinstance(turn_index, int):
                    if text:
                        prompts[turn_index] = self._compact_prompt(text)
                    pending_text = None
                elif text:
                    pending_text = text
            elif row["type"] == "turn_started":
                state = data.get("state")
                turn_index = state.get("turn_index") if isinstance(state, dict) else None
                if isinstance(turn_index, int) and pending_text:
                    prompts.setdefault(
                        turn_index,
                        self._compact_prompt(pending_text),
                    )
                pending_text = None
        return prompts

    @staticmethod
    def _compact_prompt(text: str) -> str:
        compact = " ".join(str(text or "").split())
        return compact[:160] + ("…" if len(compact) > 160 else "")

    def _revert_batch_groups(
        self,
        conversation_id: str,
        *,
        limit: int,
    ) -> list[dict[str, Any]]:
        batch_rows = self._conn.execute(
            """
            SELECT * FROM revert_batches
             WHERE conversation_id = ?
             ORDER BY created_at DESC
             LIMIT ?
            """,
            (conversation_id, limit),
        ).fetchall()
        if not batch_rows:
            return []
        batch_ids = [str(row["id"]) for row in batch_rows]
        placeholders = ",".join("?" for _ in batch_ids)
        item_rows = self._conn.execute(
            f"""
            SELECT * FROM revert_batch_items
             WHERE batch_id IN ({placeholders})
             ORDER BY path ASC
            """,
            tuple(batch_ids),
        ).fetchall()
        result_ids = sorted(
            {
                str(row["resulting_change_id"])
                for row in item_rows
                if row["resulting_change_id"]
            }
        )
        change_by_id: dict[str, dict[str, Any]] = {}
        if result_ids:
            change_placeholders = ",".join("?" for _ in result_ids)
            change_rows = self._conn.execute(
                f"""
                SELECT * FROM changes
                 WHERE conversation_id = ? AND id IN ({change_placeholders})
                """,
                (conversation_id, *result_ids),
            ).fetchall()
            change_by_id = {
                str(row["id"]): self._row_to_change(row) for row in change_rows
            }

        items_by_batch: dict[str, list[Any]] = {}
        for row in item_rows:
            items_by_batch.setdefault(str(row["batch_id"]), []).append(row)

        groups: list[dict[str, Any]] = []
        for row in batch_rows:
            batch_id = str(row["id"])
            try:
                summary = json.loads(row["summary_json"])
            except (TypeError, json.JSONDecodeError):
                summary = {}
            if not isinstance(summary, dict):
                summary = {}
            files: list[dict[str, Any]] = []
            for item in items_by_batch.get(batch_id, []):
                change = change_by_id.get(str(item["resulting_change_id"]))
                files.append(
                    {
                        "path": str(item["path"]),
                        "change_ids": [change["id"]] if change else [],
                        "latest_change_id": change["id"] if change else None,
                        "latest_change": change,
                        "change_count": 1 if change else 0,
                        "added": int(change.get("added") or 0) if change else 0,
                        "removed": int(change.get("removed") or 0) if change else 0,
                        "before_exists": bool(item["before_exists"]),
                        "after_exists": bool(change.get("new_exists")) if change else False,
                        "before_sha256": item["before_sha256"],
                        "after_sha256": change.get("new_sha256") if change else None,
                        "can_revert": bool(change and change.get("can_revert")),
                        "reverted": str(item["status"]) == "reverted",
                        "superseded": False,
                        "operation_group_id": item["operation_group_id"],
                        "operation_group_ids": (
                            [str(item["operation_group_id"])]
                            if item["operation_group_id"]
                            else []
                        ),
                        "tool": str(change.get("tool")) if change else "Revert",
                        "status": str(item["status"]),
                        "reason": item["reason"],
                        "aigisMessage": _stored_message(item),
                        "expected_exists": bool(item["expected_exists"]),
                        "expected_sha256": item["expected_sha256"],
                        "current_sha256": item["current_sha256"],
                    }
                )
            groups.append(
                {
                    "key": f"batch:{batch_id}",
                    "kind": "revert",
                    "turn_index": None,
                    "prompt": None,
                    "started_at": str(row["created_at"]),
                    "latest_at": str(row["created_at"]),
                    "change_count": sum(1 for file in files if file["change_count"]),
                    "file_count": len(files),
                    "added": sum(file["added"] for file in files),
                    "removed": sum(file["removed"] for file in files),
                    "status": "revert_batch",
                    "files": files,
                    "operations": [],
                    "revert_batch_id": batch_id,
                    "source_turn_index": row["source_turn_index"],
                    "mode": str(row["mode"]),
                    "summary": summary,
                }
            )
        return groups

    def get_change(self, conversation_id: str, change_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM changes WHERE conversation_id = ? AND id = ?",
                (conversation_id, change_id),
            ).fetchone()
            if row is None:
                return None
            changes = self._decorate_group_revertability(
                conversation_id,
                [self._row_to_change(row)],
            )
        return changes[0]

    def _decorate_group_revertability(
        self,
        conversation_id: str,
        changes: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """A grouped operation is revertible only if every file is."""
        if not changes:
            return changes
        group_ids = sorted(
            {str(change["group_id"]) for change in changes if change.get("group_id")}
        )
        if not group_ids:
            for change in changes:
                change["group_size"] = 1
            return changes
        placeholders = ",".join("?" for _ in group_ids)
        rows = self._conn.execute(
            f"""
            SELECT group_id, snapshot_version, truncated
              FROM changes
             WHERE conversation_id = ? AND group_id IN ({placeholders})
            """,
            (conversation_id, *group_ids),
        ).fetchall()
        stats: dict[str, dict[str, Any]] = {}
        for row in rows:
            group_id = str(row["group_id"])
            entry = stats.setdefault(group_id, {"size": 0, "revertable": True})
            entry["size"] += 1
            entry["revertable"] = entry["revertable"] and (
                int(row["snapshot_version"] or 1) >= 2 and not bool(row["truncated"])
            )
        for change in changes:
            group_id = change.get("group_id")
            if not group_id:
                change["group_size"] = 1
                continue
            entry = stats.get(str(group_id))
            if entry is None:
                change["group_size"] = 1
                continue
            change["group_size"] = int(entry["size"])
            change["can_revert"] = bool(entry["revertable"])
        return changes

    # -- route health -------------------------------------------------------

    def get_route_health(self, profile_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM route_health WHERE profile_id = ?",
                (profile_id,),
            ).fetchone()
        return self._row_to_route_health(row, profile_id)

    def list_route_health(self, profile_ids: list[str]) -> dict[str, dict[str, Any]]:
        ids = [str(item) for item in profile_ids if item]
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM route_health WHERE profile_id IN ({placeholders})",
                ids,
            ).fetchall()
        found = {
            str(row["profile_id"]): self._row_to_route_health(row, str(row["profile_id"]))
            for row in rows
        }
        for profile_id in ids:
            found.setdefault(profile_id, self._row_to_route_health(None, profile_id))
        return found

    def record_route_failure(
        self,
        profile_id: str,
        *,
        threshold: int,
        cooldown_seconds: int,
        error: str | None,
    ) -> dict[str, Any]:
        profile_id = str(profile_id or "")
        if not profile_id:
            raise ValueError("route profile id is required")
        ts = now_iso()
        opened_until = (
            datetime.now(timezone.utc) + timedelta(seconds=cooldown_seconds)
        ).isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO route_health
                    (profile_id, consecutive_failures, opened_until,
                     last_error, updated_at)
                VALUES (?, 1, CASE WHEN 1 >= ? THEN ? ELSE NULL END, ?, ?)
                ON CONFLICT(profile_id) DO UPDATE SET
                    consecutive_failures = route_health.consecutive_failures + 1,
                    opened_until = CASE
                        WHEN route_health.consecutive_failures + 1 >= ?
                        THEN ?
                        ELSE route_health.opened_until
                    END,
                    last_error = excluded.last_error,
                    updated_at = excluded.updated_at
                """,
                (
                    profile_id,
                    max(1, int(threshold)),
                    opened_until,
                    (error or "")[:2000] or None,
                    ts,
                    max(1, int(threshold)),
                    opened_until,
                ),
            )
            self._conn.commit()
        return self.get_route_health(profile_id)

    def record_route_success(self, profile_id: str) -> None:
        profile_id = str(profile_id or "")
        if not profile_id:
            return
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO route_health
                    (profile_id, consecutive_failures, opened_until,
                     last_error, updated_at)
                VALUES (?, 0, NULL, NULL, ?)
                ON CONFLICT(profile_id) DO UPDATE SET
                    consecutive_failures = 0,
                    opened_until = NULL,
                    last_error = NULL,
                    updated_at = excluded.updated_at
                """,
                (profile_id, now_iso()),
            )
            self._conn.commit()

    @staticmethod
    def _row_to_route_health(
        row: sqlite3.Row | None,
        profile_id: str,
    ) -> dict[str, Any]:
        if row is None:
            return {
                "profile_id": profile_id,
                "consecutive_failures": 0,
                "opened_until": None,
                "last_error": None,
                "updated_at": None,
            }
        return {
            "profile_id": str(row["profile_id"]),
            "consecutive_failures": int(row["consecutive_failures"] or 0),
            "opened_until": row["opened_until"],
            "last_error": row["last_error"],
            "updated_at": row["updated_at"],
        }

    # -- usage --------------------------------------------------------------

    def record_usage(self, records: list[dict[str, Any]]) -> None:
        """Persist per-profile/model token usage for one Claude result.

        The caller has already split `modelUsage` entries; this method does no
        de-duplication and never stores prompts or completions.
        """
        if not records:
            return
        rows = []
        for record in records:
            rows.append(
                (
                    record.get("conversation_id"),
                    record.get("turn_index"),
                    (str(record.get("profile_id") or "") or None),
                    str(record.get("profile_name") or ""),
                    str(record.get("model") or ""),
                    max(0, int(record.get("input_tokens") or 0)),
                    max(0, int(record.get("output_tokens") or 0)),
                    max(0, int(record.get("cache_creation_tokens") or 0)),
                    max(0, int(record.get("cache_read_tokens") or 0)),
                    max(0.0, float(record.get("cost_usd") or 0)),
                    1 if record.get("route_enabled") else 0,
                    (
                        max(1, int(record.get("route_order")))
                        if record.get("route_order") is not None
                        else None
                    ),
                    max(1, int(record.get("attempt_index") or 1)),
                    1 if record.get("is_error") else 0,
                    str(record.get("created_at") or now_iso()),
                )
            )
        with self._lock:
            try:
                self._conn.executemany(
                    """
                    INSERT INTO usage_records
                        (conversation_id, turn_index, profile_id, profile_name,
                         model, input_tokens, output_tokens,
                         cache_creation_tokens, cache_read_tokens,
                         cost_usd, route_enabled, route_order, attempt_index,
                         is_error, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def usage_summary(self, *, days: int = 30) -> dict[str, Any]:
        safe_days = max(1, min(int(days), 3650))
        cutoff = (
            datetime.now(timezone.utc) - timedelta(days=safe_days)
        ).isoformat()
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT profile_id, profile_name, model,
                       route_enabled, route_order,
                       SUM(input_tokens) AS input_tokens,
                       SUM(output_tokens) AS output_tokens,
                       SUM(cache_creation_tokens) AS cache_creation_tokens,
                       SUM(cache_read_tokens) AS cache_read_tokens,
                       SUM(cost_usd) AS cost_usd,
                       COUNT(*) AS requests,
                       SUM(is_error) AS failed_requests,
                       MAX(attempt_index) AS max_attempt_index,
                       MAX(created_at) AS last_used_at
                  FROM usage_records
                 WHERE created_at >= ?
                 GROUP BY profile_id, profile_name, model,
                          route_enabled, route_order
                 ORDER BY last_used_at DESC
                """,
                (cutoff,),
            ).fetchall()

        entries: list[dict[str, Any]] = []
        totals = {
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_creation_tokens": 0,
            "cache_read_tokens": 0,
            "cost_usd": 0.0,
            "requests": 0,
        }
        for row in rows:
            entry = {
                "profile_id": row["profile_id"],
                "profile_name": str(row["profile_name"] or "本机环境"),
                "model": str(row["model"] or "unknown"),
                "route_enabled": bool(row["route_enabled"]),
                "route_order": (
                    int(row["route_order"])
                    if row["route_order"] is not None
                    else None
                ),
                "failed_requests": int(row["failed_requests"] or 0),
                "max_attempt_index": int(row["max_attempt_index"] or 1),
                "input_tokens": int(row["input_tokens"] or 0),
                "output_tokens": int(row["output_tokens"] or 0),
                "cache_creation_tokens": int(row["cache_creation_tokens"] or 0),
                "cache_read_tokens": int(row["cache_read_tokens"] or 0),
                "cost_usd": float(row["cost_usd"] or 0),
                "requests": int(row["requests"] or 0),
                "last_used_at": row["last_used_at"],
            }
            prompt_tokens = (
                entry["input_tokens"]
                + entry["cache_creation_tokens"]
                + entry["cache_read_tokens"]
            )
            entry["cache_hit_rate"] = (
                entry["cache_read_tokens"] / prompt_tokens if prompt_tokens else 0.0
            )
            entries.append(entry)
            for key in (
                "input_tokens",
                "output_tokens",
                "cache_creation_tokens",
                "cache_read_tokens",
                "cost_usd",
                "requests",
            ):
                totals[key] += entry[key]

        prompt_total = (
            totals["input_tokens"]
            + totals["cache_creation_tokens"]
            + totals["cache_read_tokens"]
        )
        totals["cache_hit_rate"] = (
            totals["cache_read_tokens"] / prompt_total if prompt_total else 0.0
        )
        return {"days": safe_days, "totals": totals, "entries": entries}

    # -- helpers ------------------------------------------------------------

    @staticmethod
    def _row_to_conversation(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "title": row["title"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "claude_session_id": row["claude_session_id"],
            "session_ready": bool(row["session_ready"]),
            "rebuilt": bool(row["rebuilt"]),
            "focus_root": str(row["focus_root"]) if row["focus_root"] else None,
            "message_count": int(row["message_count"] or 0),
            "backend": (
                str(row["backend"])
                if "backend" in row.keys() and row["backend"]
                else "claude-code"
            ),
        }

    @staticmethod
    def _row_to_change(row: sqlite3.Row) -> dict[str, Any]:
        snapshot_version = int(row["snapshot_version"] or 1)
        truncated = bool(row["truncated"])
        return {
            "id": row["id"],
            "conversation_id": row["conversation_id"],
            "turn_index": row["turn_index"],
            "tool": row["tool"],
            "path": row["path"],
            "created_at": row["created_at"],
            "added": row["added"],
            "removed": row["removed"],
            "old_exists": bool(row["old_exists"]),
            "new_exists": bool(row["new_exists"]),
            "truncated": truncated,
            "actor": str(row["actor"] or "agent"),
            "reverts_change_id": row["reverts_change_id"],
            "old_sha256": row["old_sha256"],
            "new_sha256": row["new_sha256"],
            "snapshot_version": snapshot_version,
            "can_revert": snapshot_version >= 2 and not truncated,
            "group_id": row["group_id"],
            "group_size": 1,
            "revert_batch_id": row["revert_batch_id"],
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()
