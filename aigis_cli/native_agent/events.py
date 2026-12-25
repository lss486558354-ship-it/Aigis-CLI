"""Event schema and JSONL recorder for the native agent.

The envelope intentionally mirrors Aigis' ``events`` table
(``seq / ts / type / data``) so Phase 4 can map trajectory events into
``conversations.db`` without writing a second parser.
"""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SESSION_CREATED = "session_created"
USER_MESSAGE = "user_message"
TURN_STARTED = "turn_started"
TURN_ENDED = "turn_ended"
TURN_CANCELLED = "turn_cancelled"
LLM_REQUEST_STARTED = "llm_request_started"
LLM_FIRST_TOKEN = "llm_first_token"
LLM_FINISHED = "llm_finished"
LLM_FAILED = "llm_failed"
ASSISTANT_DELTA = "assistant_delta"
ASSISTANT_MESSAGE = "assistant_message"
TOOL_CALL = "tool_call"
GATE_DECISION = "gate_decision"
TOOL_RESULT = "tool_result"
FILE_CHANGED = "file_changed"
WRITE_REQUEST = "write_request"
WRITE_APPROVAL = "write_approval"
CONTEXT_COMPACTED = "context_compacted"
ERROR = "error"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def hash_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def hash_text(text: str | None) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def load_events(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    events: list[dict[str, Any]] = []
    for line in lines:
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and isinstance(event.get("type"), str):
            events.append(event)
    return events


class EventRecorder:
    """Append-only JSONL writer with the same envelope as conversations.db."""

    def __init__(self, path: str | Path, *, conversation_id: str) -> None:
        self.path = Path(path)
        self.conversation_id = conversation_id
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        existing = load_events(self.path)
        self._seq = int(existing[-1].get("seq") or 0) if existing else 0

    @property
    def last_seq(self) -> int:
        return self._seq

    def emit(self, event_type: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            self._seq += 1
            event = {
                "seq": self._seq,
                "ts": utc_now_iso(),
                "type": str(event_type),
                "data": dict(data or {}),
            }
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event, ensure_ascii=False) + "\n")
                handle.flush()
            return event
