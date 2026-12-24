"""Canonical Aigis ledger bridge for the native agent CLI.

The CLI writes to the same ``.aigis/conversations.db`` that the Aigis GUI and
the deterministic handoff exporter consume.  ``trajectory.jsonl`` remains the
raw per-session event stream, while this module mirrors events, turns and
usage into the canonical store.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Iterable

from aigis_cli.store import ConversationStore


def state_db_path(project_root: str | Path) -> Path:
    root = Path(project_root).expanduser().resolve()
    return root / ".aigis" / "conversations.db"


def session_state_root(project_root: str | Path, conversation_id: str) -> Path:
    root = Path(project_root).expanduser().resolve()
    return root / ".aigis" / "conversations" / conversation_id


class NativeLedger:
    """Mirror native session events/turns/usage into Aigis' canonical store."""

    def __init__(
        self,
        project_root: str | Path,
        conversation_id: str,
        *,
        model: str = "",
        provider_profile_id: str | None = None,
        store: ConversationStore | None = None,
    ) -> None:
        self.project_root = Path(project_root).expanduser().resolve()
        self.conversation_id = str(conversation_id)
        self.model = str(model or "")
        self.provider_profile_id = provider_profile_id
        self.store = store or ConversationStore(self.project_root)
        self._turn_index: int | None = None
        self._closed = False
        self.ensure_conversation()

    # -- lifecycle ----------------------------------------------------------

    def ensure_conversation(self) -> None:
        existing = self.store.get_conversation(self.conversation_id)
        if existing is None:
            self.store.create_conversation(
                conversation_id=self.conversation_id,
                backend="native",
            )
        elif existing.get("backend") != "native":
            self.store.set_conversation_backend(self.conversation_id, "native")

    def has_events(self) -> bool:
        return bool(self.store.events_latest(self.conversation_id, limit=1))

    def latest_seq(self) -> int:
        events = self.store.events_latest(self.conversation_id, limit=1)
        if not events:
            return 0
        return int(events[-1].get("seq") or 0)

    def replay_events(self, events: Iterable[dict[str, Any]]) -> None:
        """Import an existing raw trajectory when the DB has no events yet."""
        if self.has_events():
            return
        for event in events:
            if not isinstance(event, dict):
                continue
            self.record_event(event)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.store.close()
        except Exception:  # noqa: BLE001 - best effort on shutdown
            pass

    # -- event mirror -------------------------------------------------------

    def record_event(self, event: dict[str, Any]) -> None:
        event_type = str(event.get("type") or "")
        data = event.get("data")
        if not isinstance(data, dict):
            data = {}
        ts = event.get("ts") if isinstance(event.get("ts"), str) else None

        if event_type == "user_message":
            self._update_turn_index(data.get("turn_index"))
        elif event_type == "turn_started":
            state = data.get("state")
            if isinstance(state, dict):
                self._update_turn_index(state.get("turn_index"))
        elif event_type == "turn_ended":
            state = data.get("state")
            if isinstance(state, dict):
                self._update_turn_index(state.get("turn_index"))

        self.store.append_event(self.conversation_id, event_type, data, ts=ts)

        if event_type == "turn_started":
            state = data.get("state") if isinstance(data.get("state"), dict) else {}
            turn_index = _positive_int(state.get("turn_index"))
            if turn_index is not None:
                self.store.start_turn(
                    self.conversation_id,
                    turn_index,
                    access_mode=(
                        str(state.get("access_mode"))
                        if state.get("access_mode") is not None
                        else None
                    ),
                )
        elif event_type == "turn_ended":
            state = data.get("state") if isinstance(data.get("state"), dict) else {}
            result = data.get("result") if isinstance(data.get("result"), dict) else {}
            turn_index = _positive_int(state.get("turn_index"))
            if turn_index is not None:
                self.store.end_turn(
                    self.conversation_id,
                    turn_index,
                    access_mode=(
                        str(state.get("access_mode"))
                        if state.get("access_mode") is not None
                        else None
                    ),
                    result=result,
                )
        elif event_type == "llm_finished":
            self._record_usage(data, ts=ts)

    def _update_turn_index(self, value: Any) -> None:
        turn_index = _positive_int(value)
        if turn_index is not None:
            self._turn_index = turn_index

    def _record_usage(self, data: dict[str, Any], *, ts: str | None) -> None:
        try:
            self.store.record_usage(
                [
                    {
                        "conversation_id": self.conversation_id,
                        "turn_index": self._turn_index,
                        "profile_id": self.provider_profile_id,
                        "profile_name": "",
                        "model": str(data.get("model") or self.model or ""),
                        "input_tokens": int(data.get("input_tokens") or 0),
                        "output_tokens": int(data.get("output_tokens") or 0),
                        "cache_creation_tokens": int(
                            data.get("cache_creation_tokens") or 0
                        ),
                        "cache_read_tokens": int(data.get("cache_read_tokens") or 0),
                        "cost_usd": 0.0,
                        "route_enabled": 0,
                        "attempt_index": 1,
                        "is_error": 0,
                        "created_at": ts,
                    }
                ]
            )
        except Exception as exc:  # noqa: BLE001 - usage mirror must not break state
            print(f"[ledger] usage mirror failed: {exc}", file=sys.stderr)


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def read_conversation_meta(
    project_root: str | Path,
    conversation_id: str,
) -> dict[str, Any] | None:
    """Return native session metadata when a conversation is native-backed."""
    import json

    path = session_state_root(project_root, conversation_id) / "session.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def list_conversations(project_root: str | Path) -> list[dict[str, Any]]:
    """List canonical conversations with native-session metadata."""
    root = Path(project_root).expanduser().resolve()
    db = state_db_path(root)
    if not db.is_file():
        return []
    store = ConversationStore(root)
    try:
        conversations = store.list_conversations()
    finally:
        store.close()
    result: list[dict[str, Any]] = []
    for conversation in conversations:
        conv_id = str(conversation.get("id") or "")
        meta = read_conversation_meta(root, conv_id)
        item = dict(conversation)
        db_backend = str(conversation.get("backend") or "claude-code")
        meta_backend = str((meta or {}).get("backend") or "")
        if meta_backend == "native" or db_backend == "native":
            item["backend"] = "native"
        else:
            item["backend"] = db_backend or "external"
        item["conversation_id"] = conv_id
        result.append(item)
    return result


def load_events(
    project_root: str | Path,
    conversation_id: str | None,
    *,
    limit: int = 200,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Load a conversation and its newest events (ascending order)."""
    root = Path(project_root).expanduser().resolve()
    db = state_db_path(root)
    if not db.is_file():
        return None, []
    store = ConversationStore(root)
    try:
        if conversation_id:
            conversation = store.get_conversation(conversation_id)
        else:
            conversations = store.list_conversations()
            conversation = conversations[0] if conversations else None
        if conversation is None:
            return None, []
        conv_id = str(conversation.get("id") or "")
        events = store.events_latest(conv_id, limit=max(1, int(limit)))
        return conversation, events
    finally:
        store.close()
