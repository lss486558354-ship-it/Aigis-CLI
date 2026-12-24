"""Terminal-only formatting. Keep event payloads and JSON serialization separate."""

from __future__ import annotations

import difflib
import json
import os
import sys
import unicodedata
from contextvars import ContextVar
from typing import Any, TextIO

# Scoped to one CLI invocation, including commands called from the REPL.
no_color = ContextVar("aigis_no_color", default=False)

_STYLES = {
    "title": "1;36", "bold": "1", "dim": "2", "accent": "36",
    "ok": "32", "warn": "1;33", "error": "1;31", "delete": "31",
}


def _enable_vt(stream: TextIO) -> bool:
    """Preserve existing Windows console flags, fail closed on non-console handles."""
    try:
        import ctypes
        import msvcrt
        from ctypes import wintypes

        handle = wintypes.HANDLE(msvcrt.get_osfhandle(stream.fileno()))
        kernel = ctypes.windll.kernel32
        mode = wintypes.DWORD()
        if not kernel.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        enable_vt = 0x0004
        return bool(mode.value & enable_vt or kernel.SetConsoleMode(handle, mode.value | enable_vt))
    except (ImportError, AttributeError, OSError, ValueError, OverflowError):
        return False


def is_tty(stream: TextIO) -> bool:
    try:
        return stream.isatty() and os.environ.get("TERM", "").lower() != "dumb"
    except (AttributeError, OSError, ValueError):
        return False


def clean(value: object) -> str:
    """Keep text layout but never pass terminal controls from untrusted data."""
    return "".join(
        ch if ch in "\n\t\u200c\u200d" or unicodedata.category(ch) not in ("Cc", "Cf", "Cs") else "�"
        for ch in str(value).replace("\r\n", "\n")
    )


def width(text: str) -> int:
    return sum(
        2 if unicodedata.east_asian_width(ch) in "WF" else 1
        for ch in text if not unicodedata.combining(ch)
    )


def brief(value: object, limit: int = 96) -> str:
    text = " ".join(clean(value).split())
    if width(text) <= limit:
        return text
    used = 0
    for i, ch in enumerate(text):
        used += width(ch)
        if used >= limit:
            return text[:i] + "…"
    return text


def duration(ms: float) -> str:
    return f"{ms:.0f} ms" if ms < 1000 else f"{ms / 1000:.1f} s"


def short_session(session_id: str) -> str:
    return "#" + clean(session_id[:8])


def gate_reason(data: dict[str, Any]) -> str:
    if data.get("aigisCode") == "read_only_turn":
        return "本轮只读，未执行写入。"
    return brief(data.get("reason") or data.get("aigisMessage") or "", 140)


def tool_summary(data: dict[str, Any], target: str = "") -> str:
    """Only show recognized fields. The ledger may have cut JSON at 300 chars."""
    name = brief(data.get("tool_name") or "未知工具", 24)
    raw = data.get("input_summary")
    try:
        args = json.loads(raw) if isinstance(raw, str) else raw
    except (ValueError, RecursionError):
        args = None
    if not isinstance(args, dict):
        args = {}
    if name == "Bash":
        command = args.get("command") or target.removeprefix("<shell> ")
        return f"Bash: {brief(command, 68)}" if command else "Bash"
    if name in ("Glob", "Grep"):
        if not args:
            return f"{name} {brief(target, 68)}".rstrip()
        pattern = brief(args.get("pattern") or "", 36)
        path = brief(args.get("path") or ".", 32)
        return f"{name} {pattern}  ·  {path}"
    path = brief(args.get("file_path") or target or "", 60)
    label = f"{name} {path}".rstrip()
    old, new = args.get("old_string"), args.get("new_string")
    if name == "Edit" and isinstance(old, str) and isinstance(new, str):
        if args.get("replace_all"):
            return label + "  ·  全部替换"
        diff = list(difflib.ndiff(old.splitlines(), new.splitlines()))
        added = sum(line.startswith("+ ") for line in diff)
        removed = sum(line.startswith("- ") for line in diff)
        return f"{label}  ·  预计 +{added} -{removed}"
    return label


def outcome(reason: str) -> str:
    return {
        "completed": "完成", "error": "出错", "wall_timeout": "超时",
        "cancelled": "已取消", "max_steps": "达到步数上限",
    }.get(reason, brief(reason))


class Terminal:
    def __init__(self, stream: TextIO):
        self.stream = stream
        self.tty = is_tty(stream)
        self.color = (
            self.tty and not no_color.get() and "NO_COLOR" not in os.environ
            and (os.name != "nt" or _enable_vt(stream))
        )

    @property
    def columns(self) -> int:
        if self.tty:
            try:
                return os.get_terminal_size(self.stream.fileno()).columns
            except (AttributeError, OSError, ValueError):
                pass
        return 80

    def paint(self, value: object, style: str) -> str:
        text = clean(value)
        if self.color and text:
            return f"\033[{_STYLES[style]}m{text}\033[0m"
        return text

    def line(self, text: str = "") -> None:
        print(text, file=self.stream, flush=True)

    def title(self, text: str) -> None:
        self.line(self.paint("◆ " + text, "title"))

    def notice(self, text: str, style: str = "dim") -> None:
        icon = {"ok": "✓", "error": "✗", "warn": "!"}.get(style, "·")
        self.line(self.paint(f"{icon} {text}", style))

    def table(self, rows: list[tuple[str, ...]]) -> None:
        sizes = [max(map(width, column)) for column in zip(*rows)]
        # Keep identifiers and commands intact. Wrap the trailing description.
        prefix = sum(sizes[:-1]) + 2 * len(sizes)
        stacked = prefix + sizes[-1] > self.columns
        for i, row in enumerate(rows):
            fields = []
            if stacked:
                row, detail = row[:-1], row[-1]
            for j, cell in enumerate(row):
                style = "dim" if i == 0 else "accent" if j == 0 else ""
                text = self.paint(cell, style) if style else clean(cell)
                fields.append(text + " " * (sizes[j] - width(cell)))
            self.line("  " + "  ".join(fields).rstrip())
            if stacked and i:
                self.line("    " + clean(detail))

    def counts(self, change: dict[str, Any]) -> str:
        return self.paint(f"+{change.get('added')}", "ok") + " " + self.paint(
            f"-{change.get('removed')}", "delete"
        )

    def diff_line(self, line: str, index: int) -> str:
        if index < 2:
            return self.paint(line, "bold")
        if line.startswith("@@"):
            return self.paint(line, "accent")
        if line.startswith(("+", "-")):
            return self.paint(line, "ok" if line[0] == "+" else "delete")
        return clean(line)


def error(message: str) -> None:
    Terminal(sys.stderr).notice(brief(message, 240), "error")
