"""Bounded non-interactive Bash runner for the native agent (Phase 3).

The runner is intentionally not an OS sandbox. It sanitizes provider secrets
from the child environment, runs in the project root, enforces a timeout and
cancellation, and returns bounded/redacted output. Authorization and command
policy remain the gate's responsibility.
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

DEFAULT_TIMEOUT_SECONDS = 120
MAX_TIMEOUT_SECONDS = 600
MAX_OUTPUT_CHARS = 200_000

SENSITIVE_ENV_KEYS = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "CLAUDE_CODE_OAUTH_TOKEN",
    "OPENAI_API_KEY",
    "AZURE_OPENAI_API_KEY",
)
DANGEROUS_ENV_KEYS = ("BASH_ENV", "ENV", "PROMPT_COMMAND")
ANSI_ESCAPE = re.compile(
    r"""
    \x1b\[[0-?]*[ -/]*[@-~]
    | \x1b\][^\x07\x1b]*(?:\x07|\x1b\\)
    | \x1b[@-_]
    """,
    re.VERBOSE,
)
CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def resolve_bash() -> str | None:
    override = (os.environ.get("AIGIS_BASH") or "").strip()
    if override and Path(override).is_file():
        return override
    found = shutil.which("bash")
    if found:
        return found
    repo_root = Path(__file__).resolve().parents[2]
    candidates = (
        repo_root / "app" / "resources" / "git-bash" / "usr" / "bin" / "bash.exe",
        repo_root / "app" / "resources" / "git-bash" / "bin" / "bash.exe",
    )
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def child_env() -> tuple[dict[str, str], tuple[str, ...]]:
    """Return a sanitized environment and secret values to redact."""
    env = {**os.environ}
    secrets: list[str] = []
    for key in SENSITIVE_ENV_KEYS:
        value = env.pop(key, None)
        if value:
            secrets.append(value)
    for key in list(env):
        upper = key.upper()
        if upper in SENSITIVE_ENV_KEYS:
            value = env.pop(key, None)
            if value:
                secrets.append(value)
        elif upper.startswith(("ANTHROPIC_", "CLAUDE_CODE_", "OPENAI_", "AZURE_")):
            value = env.pop(key, None)
            if value and len(value) >= 8:
                secrets.append(value)
    for key in DANGEROUS_ENV_KEYS:
        env.pop(key, None)
    env["AIGIS_NATIVE_BASH"] = "1"
    env["TERM"] = "dumb"
    env["NO_COLOR"] = "1"
    env["FORCE_COLOR"] = "0"
    env["GIT_PAGER"] = "cat"
    env["PAGER"] = "cat"
    return env, tuple(dict.fromkeys(secrets))


def _strip_ansi(text: str) -> str:
    text = ANSI_ESCAPE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return CONTROL_CHARS.sub("", text)


def _redact(text: str, secrets: Iterable[str]) -> str:
    for value in secrets:
        if value:
            text = text.replace(value, "[redacted]")
    return text


class _OutputBudget:
    def __init__(self, limit: int) -> None:
        self._limit = max(1, int(limit))
        self._used = 0
        self._truncated = False
        self._lock = threading.Lock()

    def take(self, size: int) -> int:
        with self._lock:
            remaining = self._limit - self._used
            if remaining <= 0:
                self._truncated = True
                return 0
            if size > remaining:
                self._used = self._limit
                self._truncated = True
                return remaining
            self._used += size
            return size

    @property
    def truncated(self) -> bool:
        with self._lock:
            return self._truncated


class _OutputBuffer:
    def __init__(self, budget: _OutputBudget) -> None:
        self._budget = budget
        self._chunks: list[str] = []
        self._lock = threading.Lock()

    def append(self, chunk: str) -> None:
        allowed = self._budget.take(len(chunk))
        if allowed > 0:
            with self._lock:
                self._chunks.append(chunk[:allowed])

    def value(self) -> str:
        with self._lock:
            return "".join(self._chunks)


def _read_stream(stream: Any, buffer: _OutputBuffer) -> None:
    try:
        while True:
            chunk = stream.read(4096)
            if not chunk:
                break
            buffer.append(chunk)
    except (OSError, ValueError):
        return
    finally:
        try:
            stream.close()
        except (OSError, ValueError):
            pass


def _kill_tree(process: subprocess.Popen[str]) -> None:
    if os.name == "nt":
        if process.poll() is None:
            try:
                subprocess.run(
                    ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    timeout=10,
                )
            except (OSError, subprocess.SubprocessError):
                pass
    else:
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except OSError:
            pass
    try:
        process.kill()
    except OSError:
        pass


def _as_timeout(value: Any) -> int:
    if isinstance(value, bool):
        return DEFAULT_TIMEOUT_SECONDS
    try:
        number = int(value)
    except (TypeError, ValueError):
        return DEFAULT_TIMEOUT_SECONDS
    return max(1, min(MAX_TIMEOUT_SECONDS, number))


def run_bash_command(
    command: str,
    *,
    cwd: str | Path,
    timeout_seconds: Any = DEFAULT_TIMEOUT_SECONDS,
    cancel_event: threading.Event | None = None,
    max_output_chars: int = MAX_OUTPUT_CHARS,
) -> dict[str, Any]:
    """Run one non-interactive Bash command and return bounded output."""
    if not isinstance(command, str) or not command.strip():
        raise ValueError("command must be a non-empty string")
    timeout = _as_timeout(timeout_seconds)
    bash = resolve_bash()
    if bash is None:
        raise RuntimeError(
            "找不到 Bash 可执行文件（Git Bash）；无法运行命令工具。"
        )
    root = Path(cwd).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"project root does not exist: {root}")
    env, secrets = child_env()
    started = time.monotonic()
    if cancel_event is not None and cancel_event.is_set():
        return {
            "exit_code": -1,
            "duration_ms": 0,
            "timed_out": False,
            "cancelled": True,
            "truncated": False,
            "stdout": "",
            "stderr": "",
        }
    try:
        process = subprocess.Popen(
            [bash, "-c", command],
            cwd=str(root),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            start_new_session=os.name != "nt",
        )
    except OSError as exc:
        raise RuntimeError(f"启动 Bash 失败：{exc}") from exc

    budget = _OutputBudget(max_output_chars)
    stdout_buffer = _OutputBuffer(budget)
    stderr_buffer = _OutputBuffer(budget)
    stdout_thread = threading.Thread(
        target=_read_stream,
        args=(process.stdout, stdout_buffer),
        name="aigis-native-bash-stdout",
        daemon=True,
    )
    stderr_thread = threading.Thread(
        target=_read_stream,
        args=(process.stderr, stderr_buffer),
        name="aigis-native-bash-stderr",
        daemon=True,
    )
    stdout_thread.start()
    stderr_thread.start()
    timed_out = False
    cancelled = False
    exit_code = -1
    deadline = time.monotonic() + timeout
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                _kill_tree(process)
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                _kill_tree(process)
                break
            try:
                exit_code = process.wait(timeout=min(0.1, remaining))
                break
            except subprocess.TimeoutExpired:
                continue
    except BaseException:
        _kill_tree(process)
        raise
    if timed_out or cancelled or exit_code == -1:
        try:
            exit_code = process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            exit_code = -1
    stdout_thread.join(timeout=2)
    stderr_thread.join(timeout=2)
    duration_ms = int((time.monotonic() - started) * 1000)
    return {
        "exit_code": exit_code,
        "duration_ms": duration_ms,
        "timed_out": timed_out,
        "cancelled": cancelled,
        "truncated": budget.truncated,
        "stdout": _redact(_strip_ansi(stdout_buffer.value()), secrets),
        "stderr": _redact(_strip_ansi(stderr_buffer.value()), secrets),
    }
