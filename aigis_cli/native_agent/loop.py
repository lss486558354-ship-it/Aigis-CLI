"""Native coding agent loop bound to Aigis' ConversationGate.

Phase 2 scope:
- one user message per ``run_turn`` call;
- ``gate.begin_turn(allow_writes=...)`` and ``gate.end_turn()`` around the turn;
- Read/Glob/Grep plus Write/Edit (write tools are denied by the gate when the
  turn is read-only; unknown tools fail closed);
- every tool call is validated, then checked by ``ConversationGate.decide``;
- Write/Edit changes are captured into ``changes`` and snapshots;
- full JSONL trajectory in the session's own state_root (same root as gate).
"""

from __future__ import annotations

import json
import re
import sys
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aigis_cli.gate import ConversationGate
from aigis_cli.native_agent.capture import CaptureError, ChangeCapture
from aigis_cli.native_agent.context import (
    build_system_prompt,
    estimate_tokens,
    parse_write_request,
    system_prompt_hash,
)
from aigis_cli.native_agent.events import (
    ERROR,
    FILE_CHANGED,
    GATE_DECISION,
    LLM_FAILED,
    LLM_FINISHED,
    LLM_FIRST_TOKEN,
    LLM_REQUEST_STARTED,
    ASSISTANT_MESSAGE,
    SESSION_CREATED,
    TOOL_CALL,
    TOOL_RESULT,
    TURN_CANCELLED,
    TURN_ENDED,
    TURN_STARTED,
    USER_MESSAGE,
    WRITE_REQUEST,
    EventRecorder,
    hash_json,
    hash_text,
    load_events,
    utc_now_iso,
)
from aigis_cli.native_agent.gate_bridge import GateDecision, ToolGateBridge, trace_tool_target
from aigis_cli.native_agent.ledger import NativeLedger
from aigis_cli.native_agent.provider import (
    ProviderCancelled,
    ProviderError,
    ProviderResponse,
    ProviderUsage,
    StreamComplete,
    TextDelta,
    ThinkingDelta,
)
from aigis_cli.native_agent.tools.base import (
    ToolContext,
    ToolRegistry,
    ToolResult,
    ToolValidationError,
    enforce_output_limit,
    validate_tool_input,
)
from aigis_cli.native_agent.tools.fs import build_native_registry

_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_WRITE_TOOLS = frozenset({"Write", "Edit", "Bash"})


class AgentCancelled(Exception):
    def __init__(self, reason: str = "cancelled") -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass
class NativeAgentConfig:
    project_root: Path
    session_id: str = ""
    model: str = ""
    locale: str = "zh-CN"
    max_steps: int = 20
    wall_timeout_seconds: float = 0.0
    max_tool_output_bytes: int = 200_000
    backend: str = "native"
    provider_profile_id: str | None = None
    ledger_enabled: bool = True


@dataclass
class TurnResult:
    session_id: str
    turn_index: int
    exit_reason: str
    final_text: str = ""
    steps: int = 0
    model_calls: int = 0
    tool_calls: int = 0
    denials: int = 0
    usage_totals: dict[str, int] = field(default_factory=dict)
    error: str | None = None
    duration_ms: float = 0.0
    write_request: bool = False
    write_request_reason: str = ""
    permission_denials: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "turn_index": self.turn_index,
            "exit_reason": self.exit_reason,
            "text": self.final_text,
            "final_text": self.final_text,
            "write_request": self.write_request,
            "write_request_reason": self.write_request_reason,
            "permission_denials": list(self.permission_denials),
            "steps": self.steps,
            "model_calls": self.model_calls,
            "tool_calls": self.tool_calls,
            "denials": self.denials,
            "usage_totals": dict(self.usage_totals),
            "error": self.error,
            "duration_ms": self.duration_ms,
        }


def _validate_session_id(session_id: str) -> str:
    if not session_id or not _SESSION_ID_RE.match(session_id):
        raise ValueError(
            "session_id must be 1-128 chars of letters, digits, '.', '_' or '-'"
        )
    if session_id in (".", ".."):
        raise ValueError("invalid session_id")
    return session_id


def session_root_for(project_root: Path, session_id: str) -> Path:
    """Canonical Aigis conversation state root shared with the GUI."""
    return (
        Path(project_root).expanduser().resolve()
        / ".aigis"
        / "conversations"
        / session_id
    )


def _synthetic_tool_result(tool_use_id: str) -> dict[str, Any]:
    return {
        "type": "tool_result",
        "tool_use_id": tool_use_id,
        "content": "Error: tool execution was interrupted before this call completed.",
        "is_error": True,
    }


def clean_content_blocks(content: Any) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    if not isinstance(content, list):
        return cleaned
    for block in content:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "text":
            cleaned.append({"type": "text", "text": str(block.get("text") or "")})
        elif btype == "thinking":
            item: dict[str, Any] = {
                "type": "thinking",
                "thinking": str(block.get("thinking") or ""),
            }
            if block.get("signature"):
                item["signature"] = str(block.get("signature"))
            cleaned.append(item)
        elif btype == "tool_use":
            raw_input = block.get("input")
            cleaned.append(
                {
                    "type": "tool_use",
                    "id": str(block.get("id") or ""),
                    "name": str(block.get("name") or ""),
                    "input": raw_input if isinstance(raw_input, dict) else {},
                }
            )
    return cleaned


def normalize_tool_results(messages: list[dict[str, Any]]) -> None:
    """Repair interrupted tool_use/tool_result pairing for resume."""
    out: list[dict[str, Any]] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        if not isinstance(message, dict):
            index += 1
            continue
        out.append(message)
        content = message.get("content")
        if message.get("role") != "assistant" or not isinstance(content, list):
            index += 1
            continue
        tool_ids = [
            str(block.get("id"))
            for block in content
            if isinstance(block, dict)
            and block.get("type") == "tool_use"
            and block.get("id")
        ]
        if not tool_ids:
            index += 1
            continue
        next_message = messages[index + 1] if index + 1 < len(messages) else None
        next_is_tool_results = (
            isinstance(next_message, dict)
            and next_message.get("role") == "user"
            and isinstance(next_message.get("content"), list)
            and bool(next_message.get("content"))
            and all(
                isinstance(block, dict) and block.get("type") == "tool_result"
                for block in next_message["content"]
            )
        )
        if next_is_tool_results:
            existing = {
                str(block.get("tool_use_id"))
                for block in next_message["content"]
                if isinstance(block, dict) and block.get("tool_use_id")
            }
            missing = [tool_id for tool_id in tool_ids if tool_id not in existing]
            if missing:
                repaired = dict(next_message)
                repaired["content"] = list(next_message["content"]) + [
                    _synthetic_tool_result(tool_id) for tool_id in missing
                ]
                messages[index + 1] = repaired
        else:
            out.append(
                {
                    "role": "user",
                    "content": [_synthetic_tool_result(tool_id) for tool_id in tool_ids],
                }
            )
        index += 1
    messages[:] = out


def messages_from_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rebuild Anthropic-style messages from the JSONL trajectory."""
    messages: list[dict[str, Any]] = []
    pending_results: list[dict[str, Any]] = []

    def flush_results() -> None:
        nonlocal pending_results
        if pending_results:
            messages.append({"role": "user", "content": pending_results})
            pending_results = []

    for event in events:
        event_type = str(event.get("type") or "")
        data = event.get("data") if isinstance(event.get("data"), dict) else {}
        if event_type == USER_MESSAGE:
            flush_results()
            text = data.get("text")
            if isinstance(text, str) and text:
                messages.append({"role": "user", "content": text})
        elif event_type == ASSISTANT_MESSAGE:
            flush_results()
            content = data.get("content")
            if isinstance(content, list) and content:
                clean = clean_content_blocks(content)
                if clean:
                    messages.append({"role": "assistant", "content": clean})
        elif event_type == TOOL_RESULT:
            tool_use_id = str(data.get("tool_use_id") or "")
            if not tool_use_id:
                continue
            block: dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": tool_use_id,
                "content": str(data.get("content") or ""),
            }
            if data.get("is_error"):
                block["is_error"] = True
            pending_results.append(block)
    flush_results()
    normalize_tool_results(messages)
    return messages


def summarize_tool_input(tool_name: str, tool_input: Any) -> str:
    del tool_name
    try:
        text = json.dumps(tool_input, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        text = str(tool_input)
    if len(text) > 300:
        return text[:300] + "…"
    return text


class NativeAgentSession:
    def __init__(
        self,
        *,
        config: NativeAgentConfig,
        provider: Any,
        gate: ConversationGate | None = None,
        registry: ToolRegistry | None = None,
        recorder: EventRecorder | None = None,
        ledger: NativeLedger | None = None,
        clock: Callable[[], float] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> None:
        self.config = config
        self.project_root = Path(config.project_root).expanduser().resolve()
        if not self.project_root.is_dir():
            raise ValueError(f"project root does not exist: {self.project_root}")
        self.session_id = _validate_session_id(
            config.session_id.strip() or uuid.uuid4().hex
        )
        self.state_root = session_root_for(self.project_root, self.session_id)
        self.state_root.mkdir(parents=True, exist_ok=True)
        self.trajectory_path = self.state_root / "trajectory.jsonl"
        self.meta_path = self.state_root / "session.json"
        self.provider = provider
        self.registry = registry if registry is not None else build_native_registry()
        self._clock = clock or time.monotonic
        self._cancel_event = cancel_event or threading.Event()
        existing_events = load_events(self.trajectory_path)
        self.resumed = bool(existing_events)
        self.recorder = recorder or EventRecorder(
            self.trajectory_path,
            conversation_id=self.session_id,
        )
        self._ledger_warned = False
        self.ledger = ledger
        if self.ledger is None and config.ledger_enabled:
            try:
                self.ledger = NativeLedger(
                    self.project_root,
                    self.session_id,
                    model=config.model,
                    provider_profile_id=config.provider_profile_id,
                )
            except Exception as exc:  # noqa: BLE001 - ledger is observability
                self._warn_ledger(exc)
        if self.ledger is not None and existing_events:
            try:
                self.ledger.replay_events(existing_events)
            except Exception as exc:  # noqa: BLE001
                self._warn_ledger(exc)
        if gate is None:
            self.gate = ConversationGate(
                state_root=self.state_root,
                conversation_id=self.session_id,
                project_root=self.project_root,
                description="Aigis",
            )
        else:
            self.gate = gate
        self._current_step: int | None = None
        self._current_turn_index: int | None = None
        self._turn_callbacks: dict[str, Callable[..., Any] | None] = {}
        self._turn_write_request = False
        self._turn_write_request_reason = ""
        self._turn_permission_denials: list[dict[str, Any]] = []
        self._change_capture = (
            ChangeCapture(self.project_root, self.state_root, self.ledger)
            if self.ledger is not None
            else None
        )
        self.bridge = ToolGateBridge(
            self.gate,
            capture_before=self._capture_change_before,
            capture_after=self._capture_change_after,
            on_decision=self._on_gate_decision,
        )
        self.tool_context = ToolContext(
            project_root=self.project_root,
            workspace_roots=(self.project_root,),
            max_output_bytes=config.max_tool_output_bytes,
            cancel_event=self._cancel_event,
        )
        self.messages = (
            messages_from_events(existing_events) if existing_events else []
        )
        if not self.meta_path.exists():
            self.meta_path.write_text(
                json.dumps(
                    {
                        "session_id": self.session_id,
                        "backend": config.backend,
                        "project_root": str(self.project_root),
                        "model": config.model,
                        "created_at": utc_now_iso(),
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        if not self.resumed:
            self._emit(
                SESSION_CREATED,
                {
                    "session_id": self.session_id,
                    "backend": config.backend,
                    "project_root": str(self.project_root),
                    "model": config.model,
                },
            )

    # -- event mirror -------------------------------------------------------

    def _warn_ledger(self, exc: Exception) -> None:
        if self._ledger_warned:
            return
        self._ledger_warned = True
        print(
            f"[ledger] canonical ledger mirror failed: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )

    def _emit(self, event_type: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
        event = self.recorder.emit(event_type, data)
        if self.ledger is not None:
            try:
                self.ledger.record_event(event)
            except Exception as exc:  # noqa: BLE001 - mirror must not break turns
                self._warn_ledger(exc)
        return event

    def _capture_change_before(
        self,
        tool_name: str,
        tool_input: dict[str, Any],
        tool_use_id: str,
    ) -> None:
        if tool_name not in _WRITE_TOOLS:
            return
        if self._change_capture is None:
            raise CaptureError("canonical ledger is unavailable for change capture")
        self._change_capture.capture_before(
            tool_name,
            tool_input,
            tool_use_id,
            turn_index=self._current_turn_index,
        )

    def _capture_change_after(
        self,
        tool_name: str,
        tool_input: dict[str, Any],
        tool_use_id: str,
        result: Any,
    ) -> None:
        del result
        if tool_name not in _WRITE_TOOLS:
            return
        if self._change_capture is None:
            raise CaptureError("canonical ledger is unavailable for change capture")
        captured = self._change_capture.capture_after(
            tool_name,
            tool_input,
            tool_use_id,
        )
        if isinstance(captured, dict):
            captured = [captured]
        for change in captured or []:
            if isinstance(change, dict):
                self._emit(FILE_CHANGED, {"change": change})

    # -- gate callbacks -----------------------------------------------------

    def _on_gate_decision(self, decision: GateDecision) -> None:
        data: dict[str, Any] = {
            "tool": decision.tool,
            "tool_use_id": decision.tool_use_id,
            "decision": decision.decision,
            "reason": decision.reason[:500],
            "access_mode": decision.access_mode,
            "turn_index": decision.turn_index,
            "session_id": self.session_id,
            "backend": self.config.backend,
            "step": self._current_step,
            "decision_latency_ms": decision.latency_ms,
        }
        if decision.target is not None:
            data["target"] = decision.target[:240]
        if decision.code:
            data["aigisCode"] = decision.code[:60]
        if decision.message is not None:
            data["aigisMessage"] = decision.message
        event = self._emit(GATE_DECISION, data)
        callback = self._turn_callbacks.get("on_gate_decision")
        if callback is not None:
            try:
                callback(event)
            except Exception:  # noqa: BLE001 - callback must not break the gate
                pass

    def _emit_unknown_tool_decision(self, tool_name: str, tool_use_id: str) -> None:
        state = self.bridge.status() or {}
        data: dict[str, Any] = {
            "tool": tool_name,
            "tool_use_id": tool_use_id,
            "decision": "deny",
            "reason": f"Unknown tool: {tool_name or '(empty)'} (not available in native read-only agent)",
            "access_mode": state.get("access_mode"),
            "turn_index": state.get("turn_index"),
            "session_id": self.session_id,
            "backend": self.config.backend,
            "step": self._current_step,
            "aigisCode": "unknown_tool",
            "decision_latency_ms": 0.0,
        }
        event = self._emit(GATE_DECISION, data)
        callback = self._turn_callbacks.get("on_gate_decision")
        if callback is not None:
            try:
                callback(event)
            except Exception:  # noqa: BLE001
                pass

    # -- provider call ------------------------------------------------------

    def _collect_response(
        self,
        *,
        system_prompt: str,
        tools: list[dict[str, Any]],
        step: int,
        started: float,
        on_text: Callable[[str], None] | None,
        on_thinking: Callable[[str], None] | None,
    ) -> ProviderResponse:
        stream = self.provider.stream(
            system=system_prompt,
            messages=self.messages,
            tools=tools,
            cancel_event=self._cancel_event,
        )
        response: ProviderResponse | None = None
        first_token_ms: float | None = None
        for item in stream:
            if self._cancel_event.is_set():
                raise ProviderCancelled()
            if isinstance(item, (TextDelta, ThinkingDelta)):
                if first_token_ms is None:
                    first_token_ms = round((self._clock() - started) * 1000.0, 3)
                    self._emit(
                        LLM_FIRST_TOKEN,
                        {"step": step, "first_token_ms": first_token_ms},
                    )
                if isinstance(item, TextDelta):
                    if on_text is not None:
                        on_text(item.text)
                elif on_thinking is not None:
                    on_thinking(item.text)
            elif isinstance(item, StreamComplete):
                response = item.response
                break
        if response is None:
            raise ProviderError(
                "Provider stream ended without a complete response",
                error_type="protocol_error",
                retryable=False,
            )
        return response

    # -- tool dispatch ------------------------------------------------------

    def _handle_tool_use(
        self,
        *,
        step: int,
        raw_block: dict[str, Any],
    ) -> tuple[dict[str, Any], bool]:
        tool_use_id = str(raw_block.get("id") or "")
        tool_name = str(raw_block.get("name") or "")
        raw_input = raw_block.get("input")
        input_error = raw_block.get("input_error")
        spec = self.registry.get(tool_name)
        args_hash = (
            hash_json(raw_input)
            if isinstance(raw_input, dict)
            else hash_text(str(raw_input))
        )
        input_summary = summarize_tool_input(tool_name, raw_input)
        started = self._clock()
        denied = False
        schema_ok = False
        validation_error: str | None = None
        result: ToolResult

        if spec is None:
            validation_error = f"unknown_tool: {tool_name or '(empty)'}"
            call_data: dict[str, Any] = {
                "step": step,
                "tool_use_id": tool_use_id,
                "tool_name": tool_name,
                "args_schema_ok": False,
                "args_hash": args_hash,
                "input_summary": input_summary,
                "validation_error": validation_error,
            }
            self._emit(TOOL_CALL, call_data)
            self._emit_unknown_tool_decision(tool_name, tool_use_id)
            result = ToolResult.error(
                f"Unknown tool: {tool_name or '(empty)'}. "
                "Available tools: Read, Glob, Grep, Write, Edit, Bash.",
                error_type="unknown_tool",
            )
            denied = True
        else:
            if isinstance(input_error, str) and input_error:
                validation_error = input_error
            elif not isinstance(raw_input, dict):
                validation_error = "arguments must be a JSON object"
            else:
                try:
                    validate_tool_input(spec, raw_input)
                    schema_ok = True
                except ToolValidationError as exc:
                    validation_error = str(exc)
            call_data = {
                "step": step,
                "tool_use_id": tool_use_id,
                "tool_name": tool_name,
                "args_schema_ok": schema_ok,
                "args_hash": args_hash,
                "input_summary": input_summary,
            }
            if validation_error is not None:
                call_data["validation_error"] = validation_error
            call_event = self._emit(TOOL_CALL, call_data)
            callback = self._turn_callbacks.get("on_tool_call")
            if callback is not None:
                try:
                    callback(call_event)
                except Exception:  # noqa: BLE001
                    pass
            if validation_error is not None:
                result = ToolResult.error(
                    f"Invalid arguments for {tool_name}: {validation_error}",
                    error_type="invalid_arguments",
                )
            else:
                decision = self.bridge.decide(
                    tool_name,
                    raw_input,
                    tool_use_id=tool_use_id,
                )
                if decision.decision != "allow":
                    denied = True
                    metadata = (
                        {"aigisCode": decision.code} if decision.code else None
                    )
                    denial_record: dict[str, Any] = {
                        "tool_name": tool_name,
                        "tool_use_id": tool_use_id,
                    }
                    if decision.target is not None:
                        denial_record["target"] = decision.target[:240]
                    if decision.code:
                        denial_record["aigisCode"] = decision.code
                    if decision.reason:
                        denial_record["reason"] = decision.reason[:500]
                    self._turn_permission_denials.append(denial_record)
                    result = ToolResult.error(
                        decision.reason
                        or f"Tool {tool_name} was denied by the Aigis gate.",
                        error_type=decision.code or "gate_denied",
                        metadata=metadata,
                    )
                else:
                    capture_ok = True
                    try:
                        self.bridge.capture_before(tool_name, raw_input, tool_use_id)
                    except Exception as exc:  # noqa: BLE001 - fail closed before execution
                        capture_ok = False
                        result = ToolResult.error(
                            f"Change capture failed before {tool_name}: "
                            f"{type(exc).__name__}: {exc}",
                            error_type="capture_failed",
                        )
                    if capture_ok:
                        tool_result: ToolResult | None = None
                        try:
                            tool_result = spec.execute(raw_input, self.tool_context)
                            if not isinstance(tool_result, ToolResult):
                                tool_result = ToolResult(output=str(tool_result))
                        except Exception as exc:  # noqa: BLE001 - errors go to the model
                            tool_result = ToolResult.error(
                                f"Tool {tool_name} failed: {type(exc).__name__}: {exc}",
                                error_type="tool_exception",
                            )
                        finally:
                            try:
                                self.bridge.capture_after(
                                    tool_name,
                                    raw_input,
                                    tool_use_id,
                                    tool_result,
                                )
                            except Exception as exc:  # noqa: BLE001 - surface the gap
                                self._emit(
                                    ERROR,
                                    {
                                        "code": "capture_failed",
                                        "message": (
                                            f"Change capture failed after {tool_name}: "
                                            f"{type(exc).__name__}: {exc}"
                                        )[:500],
                                        "error_type": type(exc).__name__,
                                        "step": step,
                                    },
                                )
                        assert tool_result is not None
                        bounded, truncated = enforce_output_limit(
                            tool_result.output or "",
                            self.config.max_tool_output_bytes,
                        )
                        tool_result.output = bounded
                        tool_result.truncated = bool(
                            tool_result.truncated or truncated
                        )
                        result = tool_result

        duration_ms = round((self._clock() - started) * 1000.0, 3)
        output = result.output or ""
        result_data: dict[str, Any] = {
            "step": step,
            "tool_use_id": tool_use_id,
            "tool_name": tool_name,
            "is_error": bool(result.is_error),
            "content": output,
            "output_bytes": len(output.encode("utf-8", errors="replace")),
            "output_truncated": bool(result.truncated),
            "duration_ms": duration_ms,
        }
        if result.returncode is not None:
            result_data["returncode"] = result.returncode
        if result.error_type:
            result_data["error_type"] = result.error_type
        if result.metadata:
            result_data["metadata"] = result.metadata
        result_event = self._emit(TOOL_RESULT, result_data)
        callback = self._turn_callbacks.get("on_tool_result")
        if callback is not None:
            try:
                callback(result_event)
            except Exception:  # noqa: BLE001
                pass
        block: dict[str, Any] = {
            "type": "tool_result",
            "tool_use_id": tool_use_id,
            "content": output or "(no output)",
        }
        if result.is_error:
            block["is_error"] = True
        return block, denied

    # -- turn ---------------------------------------------------------------

    def _emit_cancelled(
        self,
        *,
        turn_index: int,
        step: int,
        reason: str,
    ) -> None:
        data: dict[str, Any] = {
            "turn_index": turn_index,
            "step": step,
            "reason": reason,
        }
        if reason == "max_steps":
            data["limit"] = self.config.max_steps
        elif reason == "wall_timeout":
            data["limit_seconds"] = self.config.wall_timeout_seconds
        self._emit(TURN_CANCELLED, data)

    def run_turn(
        self,
        text: str,
        *,
        allow_writes: bool = False,
        on_text: Callable[[str], None] | None = None,
        on_thinking: Callable[[str], None] | None = None,
        on_tool_call: Callable[[dict[str, Any]], None] | None = None,
        on_tool_result: Callable[[dict[str, Any]], None] | None = None,
        on_gate_decision: Callable[[dict[str, Any]], None] | None = None,
        on_turn_started: Callable[[dict[str, Any]], None] | None = None,
    ) -> TurnResult:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("message text is empty")
        self._turn_callbacks = {
            "on_tool_call": on_tool_call,
            "on_tool_result": on_tool_result,
            "on_gate_decision": on_gate_decision,
        }
        self._turn_write_request = False
        self._turn_write_request_reason = ""
        self._turn_permission_denials = []
        allow_writes = bool(allow_writes)
        started = self._clock()
        state = self.bridge.begin_turn(allow_writes=allow_writes)
        turn_index = int(state.get("turn_index") or 0)
        self._current_turn_index = turn_index
        self._emit(
            USER_MESSAGE,
            {"text": text, "allow_writes": allow_writes, "turn_index": turn_index},
        )
        self._emit(
            TURN_STARTED,
            {"state": state, "locale": self.config.locale},
        )
        if on_turn_started is not None:
            try:
                on_turn_started(state)
            except Exception:  # noqa: BLE001 - observer callback must not break turn
                pass
        self.messages.append({"role": "user", "content": text})
        system_prompt = build_system_prompt(
            self.project_root,
            locale=self.config.locale,
            allow_writes=allow_writes,
        )
        prompt_hash = system_prompt_hash(system_prompt)
        tools = self.registry.anthropic_tools()
        step = 0
        model_calls = 0
        tool_calls = 0
        denials = 0
        usage_totals = ProviderUsage()
        last_text = ""
        exit_reason = "completed"
        error_message: str | None = None

        try:
            while True:
                if self._cancel_event.is_set():
                    raise AgentCancelled("cancelled")
                elapsed = self._clock() - started
                if self.config.max_steps > 0 and step >= self.config.max_steps:
                    exit_reason = "max_steps"
                    self._emit_cancelled(
                        turn_index=turn_index,
                        step=step,
                        reason="max_steps",
                    )
                    break
                if (
                    self.config.wall_timeout_seconds > 0
                    and elapsed >= self.config.wall_timeout_seconds
                ):
                    exit_reason = "wall_timeout"
                    self._emit_cancelled(
                        turn_index=turn_index,
                        step=step,
                        reason="wall_timeout",
                    )
                    break
                step += 1
                model_calls += 1
                self._current_step = step
                llm_started = self._clock()
                self._emit(
                    LLM_REQUEST_STARTED,
                    {
                        "step": step,
                        "model": self.config.model,
                        "backend": self.config.backend,
                        "provider_profile_id": self.config.provider_profile_id,
                        "message_count": len(self.messages),
                        "tool_count": len(tools),
                        "system_prompt_hash": prompt_hash,
                        "context_tokens_est": estimate_tokens(system_prompt)
                        + estimate_tokens(self.messages),
                    },
                )
                try:
                    response = self._collect_response(
                        system_prompt=system_prompt,
                        tools=tools,
                        step=step,
                        started=llm_started,
                        on_text=on_text,
                        on_thinking=on_thinking,
                    )
                except ProviderCancelled as exc:
                    raise AgentCancelled("cancelled") from exc
                except ProviderError as exc:
                    duration_ms = round((self._clock() - llm_started) * 1000.0, 3)
                    self._emit(
                        LLM_FAILED,
                        {
                            "step": step,
                            "duration_ms": duration_ms,
                            "error_type": exc.error_type,
                            "message": exc.message[:500],
                            "retry_count": exc.retry_count,
                            "aborted": exc.error_type == "cancelled",
                        },
                    )
                    self._emit(
                        ERROR,
                        {
                            "code": exc.error_type,
                            "message": exc.message[:500],
                            "error_type": type(exc).__name__,
                            "step": step,
                        },
                    )
                    exit_reason = "error"
                    error_message = exc.message
                    break
                llm_duration_ms = round((self._clock() - llm_started) * 1000.0, 3)
                usage_totals.add(response.usage)
                raw_blocks: list[dict[str, Any]] = []
                for block in response.content or []:
                    if not isinstance(block, dict):
                        continue
                    item = dict(block)
                    if item.get("type") == "tool_use" and not item.get("id"):
                        item["id"] = f"toolu_{uuid.uuid4().hex[:16]}"
                    raw_blocks.append(item)
                clean_content = clean_content_blocks(raw_blocks)
                raw_text = "\n".join(
                    str(block.get("text") or "")
                    for block in clean_content
                    if block.get("type") == "text"
                ).strip()
                cleaned_text, requested_write, request_reason = parse_write_request(
                    raw_text
                )
                if requested_write:
                    self._turn_write_request = True
                    if request_reason and not self._turn_write_request_reason:
                        self._turn_write_request_reason = request_reason
                    rebuilt: list[dict[str, Any]] = []
                    inserted_text = False
                    for block in clean_content:
                        if block.get("type") == "text":
                            if not inserted_text and cleaned_text:
                                rebuilt.append({"type": "text", "text": cleaned_text})
                                inserted_text = True
                            continue
                        rebuilt.append(block)
                    clean_content = rebuilt or [{"type": "text", "text": ""}]
                else:
                    cleaned_text = raw_text
                if not clean_content:
                    clean_content = [{"type": "text", "text": ""}]
                self.messages.append(
                    {"role": "assistant", "content": clean_content}
                )
                text_chars = sum(
                    len(str(block.get("text") or ""))
                    for block in clean_content
                    if block.get("type") == "text"
                )
                thinking_chars = sum(
                    len(str(block.get("thinking") or ""))
                    for block in clean_content
                    if block.get("type") == "thinking"
                )
                tool_blocks = [
                    block for block in raw_blocks if block.get("type") == "tool_use"
                ]
                self._emit(
                    ASSISTANT_MESSAGE,
                    {
                        "step": step,
                        "content": clean_content,
                        "text_chars": text_chars,
                        "thinking_chars": thinking_chars,
                        "tool_use_count": len(tool_blocks),
                    },
                )
                self._emit(
                    LLM_FINISHED,
                    {
                        "step": step,
                        "duration_ms": llm_duration_ms,
                        "finish_reason": response.finish_reason,
                        "model": response.model or self.config.model,
                        **response.usage.to_dict(),
                        "text_chars": text_chars,
                        "thinking_chars": thinking_chars,
                        "tool_use_count": len(tool_blocks),
                    },
                )
                last_text = cleaned_text
                if not tool_blocks:
                    exit_reason = "completed"
                    break
                result_blocks: list[dict[str, Any]] = []
                for raw_block in tool_blocks:
                    if self._cancel_event.is_set():
                        raise AgentCancelled("cancelled")
                    if (
                        self.config.wall_timeout_seconds > 0
                        and self._clock() - started
                        >= self.config.wall_timeout_seconds
                    ):
                        raise AgentCancelled("wall_timeout")
                    tool_calls += 1
                    result_block, denied = self._handle_tool_use(
                        step=step,
                        raw_block=raw_block,
                    )
                    if denied:
                        denials += 1
                    result_blocks.append(result_block)
                self.messages.append({"role": "user", "content": result_blocks})
        except AgentCancelled as exc:
            if exc.reason == "wall_timeout":
                exit_reason = "wall_timeout"
            else:
                exit_reason = "cancelled"
            self._emit_cancelled(
                turn_index=turn_index,
                step=step,
                reason=exc.reason,
            )
        except KeyboardInterrupt:
            exit_reason = "cancelled"
            self._emit_cancelled(
                turn_index=turn_index,
                step=step,
                reason="keyboard_interrupt",
            )
        except Exception as exc:  # noqa: BLE001 - loop errors are reported and gate closed
            exit_reason = "error"
            error_message = f"{type(exc).__name__}: {exc}"
            self._emit(
                ERROR,
                {
                    "code": "unexpected_error",
                    "message": error_message[:500],
                    "error_type": type(exc).__name__,
                    "step": step,
                },
            )
        finally:
            # If a turn stopped between an assistant tool_use and its results,
            # keep the in-memory history valid for the next turn / resume.
            normalize_tool_results(self.messages)
            denied_write_tools = sorted(
                {
                    str(item.get("tool_name") or "")
                    for item in self._turn_permission_denials
                    if str(item.get("tool_name") or "") in _WRITE_TOOLS
                }
            )
            write_request = bool(
                not allow_writes
                and (self._turn_write_request or bool(denied_write_tools))
            )
            if write_request:
                self._emit(
                    WRITE_REQUEST,
                    {
                        "turn_index": turn_index,
                        "reason": self._turn_write_request_reason,
                        "denied_tools": denied_write_tools,
                    },
                )
            end_state: dict[str, Any] | None = None
            try:
                end_state = self.bridge.end_turn()
            except Exception as exc:  # noqa: BLE001 - still emit turn_ended
                self._emit(
                    ERROR,
                    {
                        "code": "end_turn_failed",
                        "message": f"{type(exc).__name__}: {exc}"[:500],
                        "error_type": type(exc).__name__,
                        "step": step,
                    },
                )
            total_ms = round((self._clock() - started) * 1000.0, 3)
            result = TurnResult(
                session_id=self.session_id,
                turn_index=turn_index,
                exit_reason=exit_reason,
                final_text=last_text,
                steps=step,
                model_calls=model_calls,
                tool_calls=tool_calls,
                denials=denials,
                usage_totals=usage_totals.to_dict(),
                error=error_message,
                duration_ms=total_ms,
                write_request=write_request,
                write_request_reason=self._turn_write_request_reason,
                permission_denials=list(self._turn_permission_denials),
            )
            result_data = result.to_dict()
            self._emit(
                TURN_ENDED,
                {"state": end_state or {}, "result": result_data},
            )
            self._current_step = None
            self._current_turn_index = None
            self._turn_callbacks = {}
            self._turn_write_request = False
            self._turn_write_request_reason = ""
            self._turn_permission_denials = []
        return result

    def record_event(
        self,
        event_type: str,
        data: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append a CLI/audit event to the trajectory and canonical ledger."""
        return self._emit(event_type, data)

    def status(self) -> dict[str, Any] | None:
        return self.bridge.status()

    def cancel(self) -> None:
        """Request cancellation of the current turn."""
        self._cancel_event.set()

    def clear_cancel(self) -> None:
        """Clear a previous cancellation request before a new turn."""
        self._cancel_event.clear()

    def close(self) -> None:
        ledger = self.ledger
        self.ledger = None
        if ledger is not None:
            ledger.close()
