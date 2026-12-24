"""Thin adapter between the native agent loop and Aigis' ConversationGate.

Phase 1 only wires ``decide()``.  ``capture_before`` / ``capture_after`` are
reserved call sites so Phase 2 can pass ConversationRuntime's capture
callbacks without changing the loop interface.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class GateDecision:
    tool: str
    tool_use_id: str
    decision: str  # "allow" | "deny"
    reason: str
    code: str = ""
    message: dict[str, Any] | None = None
    target: str | None = None
    access_mode: str | None = None
    turn_index: int | None = None
    latency_ms: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)


def trace_tool_target(tool_name: str, tool_input: dict[str, Any]) -> str | None:
    """Mirror Aigis' trace target extraction without touching file contents."""
    if not isinstance(tool_input, dict):
        return None
    if tool_name == "Bash":
        command = tool_input.get("command")
        if isinstance(command, str) and command.strip():
            return f"<shell> {command[:200]}"
        return None
    if tool_name in ("Glob", "Grep"):
        pattern = tool_input.get("pattern")
        path = tool_input.get("path")
        parts = [str(part) for part in (pattern, path) if isinstance(part, str) and part]
        return " ".join(parts)[:240] if parts else None
    for key in ("file_path", "notebook_path", "path"):
        value = tool_input.get(key)
        if isinstance(value, str) and value.strip():
            return value[:240]
    return None


def _normalize_decision(raw: dict[str, Any]) -> str:
    value = str(raw.get("permissionDecision") or "").strip().lower()
    return "allow" if value == "allow" else "deny"


class ToolGateBridge:
    def __init__(
        self,
        gate: Any,
        *,
        capture_before: Callable[[str, dict[str, Any], str], None] | None = None,
        capture_after: Callable[[str, dict[str, Any], str, Any], None] | None = None,
        on_decision: Callable[[GateDecision], None] | None = None,
    ) -> None:
        self.gate = gate
        self._capture_before = capture_before
        self._capture_after = capture_after
        self._on_decision = on_decision

    @property
    def conversation_id(self) -> str:
        return str(getattr(self.gate, "conversation_id", ""))

    def begin_turn(self, *, allow_writes: bool = False) -> dict[str, Any]:
        return self.gate.begin_turn(allow_writes=allow_writes)

    def end_turn(self) -> dict[str, Any]:
        return self.gate.end_turn()

    def status(self) -> dict[str, Any] | None:
        try:
            return self.gate.status()
        except Exception:  # noqa: BLE001 - status is best effort
            return None

    def decide(
        self,
        tool_name: str,
        tool_input: dict[str, Any],
        *,
        tool_use_id: str = "",
    ) -> GateDecision:
        started = time.monotonic()
        raw: dict[str, Any]
        try:
            raw = self.gate.decide(tool_name, tool_input)
            if not isinstance(raw, dict):
                raise TypeError("gate.decide returned a non-object")
        except Exception as exc:  # noqa: BLE001 - gate failure must fail closed
            raw = {
                "permissionDecision": "deny",
                "permissionDecisionReason": (
                    "Aigis gate failed closed: "
                    f"{type(exc).__name__}: {exc}"
                ),
                "aigisCode": "gate_error",
            }
        latency_ms = (time.monotonic() - started) * 1000.0
        state = self.status() or {}
        message = raw.get("aigisMessage")
        decision = GateDecision(
            tool=tool_name,
            tool_use_id=tool_use_id,
            decision=_normalize_decision(raw),
            reason=str(raw.get("permissionDecisionReason") or ""),
            code=str(raw.get("aigisCode") or ""),
            message=message if isinstance(message, dict) else None,
            target=trace_tool_target(tool_name, tool_input),
            access_mode=(
                str(state.get("access_mode"))
                if state.get("access_mode") is not None
                else None
            ),
            turn_index=(
                int(state["turn_index"])
                if isinstance(state.get("turn_index"), int)
                else None
            ),
            latency_ms=round(latency_ms, 3),
            raw=raw,
        )
        if self._on_decision is not None:
            try:
                self._on_decision(decision)
            except Exception:  # noqa: BLE001 - trace callback must not break the gate
                pass
        return decision

    def capture_before(
        self,
        tool_name: str,
        tool_input: dict[str, Any],
        tool_use_id: str,
    ) -> None:
        if self._capture_before is not None:
            self._capture_before(tool_name, tool_input, tool_use_id)

    def capture_after(
        self,
        tool_name: str,
        tool_input: dict[str, Any],
        tool_use_id: str,
        result: Any,
    ) -> None:
        if self._capture_after is not None:
            self._capture_after(tool_name, tool_input, tool_use_id, result)
