"""Bash tool for the native agent (writable turns; gate still authoritative)."""

from __future__ import annotations

from typing import Any

from aigis_cli.bash_policy import validate_bash_command
from aigis_cli.native_agent.bash_runner import (
    DEFAULT_TIMEOUT_SECONDS,
    MAX_TIMEOUT_SECONDS,
    run_bash_command,
)
from aigis_cli.native_agent.tools.base import ToolContext, ToolResult

BASH_SCHEMA = {
    "type": "object",
    "properties": {
        "command": {
            "type": "string",
            "minLength": 1,
            "description": "Non-interactive shell command to run in the project root.",
        },
        "timeout_seconds": {
            "type": "integer",
            "minimum": 1,
            "maximum": MAX_TIMEOUT_SECONDS,
            "description": (
                f"Timeout in seconds (default {DEFAULT_TIMEOUT_SECONDS}, "
                f"max {MAX_TIMEOUT_SECONDS})."
            ),
        },
    },
    "required": ["command"],
    "additionalProperties": False,
}


def _tool_bash(tool_input: dict[str, Any], context: ToolContext) -> ToolResult:
    command = tool_input.get("command")
    if not isinstance(command, str) or not command.strip():
        return ToolResult.error(
            "command must be a non-empty string.", error_type="invalid_arguments"
        )
    timeout = tool_input.get("timeout_seconds")
    if timeout is None:
        timeout = DEFAULT_TIMEOUT_SECONDS
    # Defense in depth: the gate already ran the same policy before allow.
    policy = validate_bash_command(command, context.project_root)
    if not policy.allowed:
        return ToolResult.error(
            policy.reason or "Bash command denied by Aigis policy.",
            error_type=policy.code or "bash_policy_denied",
            metadata={"policy_code": policy.code},
        )
    try:
        result = run_bash_command(
            command,
            cwd=context.project_root,
            timeout_seconds=timeout,
            cancel_event=context.cancel_event,
            max_output_chars=context.max_output_bytes,
        )
    except Exception as exc:  # noqa: BLE001 - errors go back to the model
        return ToolResult.error(
            f"Bash execution failed: {type(exc).__name__}: {exc}",
            error_type="bash_execution_error",
        )
    exit_code = int(result.get("exit_code") if result.get("exit_code") is not None else -1)
    timed_out = bool(result.get("timed_out"))
    cancelled = bool(result.get("cancelled"))
    truncated = bool(result.get("truncated"))
    stdout = str(result.get("stdout") or "").rstrip()
    stderr = str(result.get("stderr") or "").rstrip()
    parts: list[str] = []
    if stdout:
        parts.append(f"stdout:\n{stdout}")
    if stderr:
        parts.append(f"stderr:\n{stderr}")
    if not parts:
        parts.append("(no output)")
    if timed_out:
        parts.append(f"[command timed out after {timeout}s]")
    if cancelled:
        parts.append("[command cancelled]")
    if truncated:
        parts.append("[output truncated]")
    is_error = exit_code != 0 or timed_out or cancelled
    error_type: str | None = None
    if timed_out:
        error_type = "timeout"
    elif cancelled:
        error_type = "cancelled"
    elif exit_code != 0:
        error_type = "nonzero_exit"
    return ToolResult(
        output="\n".join(parts),
        is_error=is_error,
        returncode=exit_code,
        error_type=error_type,
        truncated=truncated,
        metadata={
            "exit_code": exit_code,
            "duration_ms": int(result.get("duration_ms") or 0),
            "timed_out": timed_out,
            "cancelled": cancelled,
            "truncated": truncated,
            "stdout_bytes": len(stdout.encode("utf-8", errors="replace")),
            "stderr_bytes": len(stderr.encode("utf-8", errors="replace")),
        },
    )
