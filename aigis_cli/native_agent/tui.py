"""Full-screen terminal UI for the Aigis native agent CLI.

Uses prompt_toolkit for the layout/input/history/completion and rich for
Markdown and diff styling inside the transcript. The plain line-oriented CLI
remains the fallback for non-TTY usage and tests.
"""

from __future__ import annotations

import io
import os
import re
import shlex
import threading
import time
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from prompt_toolkit import Application
from prompt_toolkit.completion import Completer, Completion, CompleteEvent
from prompt_toolkit.document import Document
from prompt_toolkit.filters import Condition, has_focus
from prompt_toolkit.formatted_text import ANSI, FormattedText
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import (
    ConditionalContainer,
    Dimension,
    Float,
    FloatContainer,
    FormattedTextControl,
    HSplit,
    Layout,
    Window,
)
from prompt_toolkit.styles import Style
from prompt_toolkit.utils import get_cwidth
from prompt_toolkit.widgets import TextArea
from rich.console import Console
from rich.markdown import Markdown
from rich.text import Text
from rich.theme import Theme

from aigis_cli.native_agent.terminal_ui import (
    brief,
    clean,
    duration,
    gate_reason,
    no_color,
    outcome,
    tool_summary,
)

_RICH_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

_COMMANDS: list[tuple[str, str]] = [
    ("/help", "查看命令"),
    ("/status", "查看当前项目、模型和轮次状态"),
    ("/yes", "批准待处理的写入请求（仅下一轮）"),
    ("/no", "取消待处理的写入请求"),
    ("/changes", "查看变更编号"),
    ("/diff", "选择变更查看差异"),
    ("/rollback", "选择要回退的变更"),
    ("/sessions", "查看会话编号"),
    ("/resume", "选择并恢复会话"),
    ("/trace", "选择会话查看轨迹"),
    ("/handoff", "导出或核对交接文件"),
    ("/quit", "退出"),
]

_HELP_TEXT = """命令速览  ·  直接输入需求，默认只读

  授权  /yes  ·  /no        仅授权下一轮写入 / 保持只读
  变更  /changes [--all]    查看变更编号
        /diff [编号]        查看差异
        /rollback [编号]    回退变更
  会话  /sessions           列出会话编号
        /resume [编号]      选择会话，latest 恢复最近一次
  检查  /status             项目、模型、轮次与待确认请求
        /trace [编号]       查看轨迹
  交接  /handoff            导出当前会话
        /handoff check      核对交接文件
  退出  /quit  ·  /exit     结束对话

  / 打开命令菜单，↑↓ 移动，Tab 或 Enter 补全，Esc 取消。
  省略编号时从列表选择，输入数字定位，Enter 确认。
  Ctrl+C 中断或清空输入，Ctrl+D 退出。"""


def _plain(text: str) -> str:
    return _RICH_ANSI_RE.sub("", text)


def _terminal_size() -> tuple[int, int]:
    try:
        size = os.get_terminal_size()
        return max(20, size.columns), max(6, size.lines)
    except (AttributeError, OSError, ValueError):
        return 80, 24


def _fit(text: str, limit: int, *, tail: bool = False) -> str:
    """Clip by terminal cells, reserving one cell for the ellipsis."""
    if limit <= 0:
        return ""
    value = clean(text).replace("\n", " ").replace("\t", " ")
    if get_cwidth(value) <= limit:
        return value
    remaining = limit - 1
    chars = []
    for char in reversed(value) if tail else value:
        remaining -= get_cwidth(char)
        if remaining < 0:
            break
        chars.append(char)
    return "…" + "".join(reversed(chars)) if tail else "".join(chars) + "…"


def _build_style(monochrome: bool) -> Style:
    accent = "bold" if monochrome else "ansicyan bold"
    return Style.from_dict({
        "brand": accent,
        "model": "bold",
        "pending": "bold" if monochrome else "ansiyellow bold",
        "pending-key": "bold",
        "prompt": accent,
        "menu-title": "bold",
        "menu-selected": "reverse bold",
        "menu-command": "bold",
        "status": "",
    })


class SlashCompleter(Completer):
    def get_completions(self, document, complete_event):
        text = document.text
        if document.cursor_position != len(text) or not text.startswith("/"):
            return
        for command, description in _COMMANDS:
            if command.startswith(text.lower()):
                yield Completion(
                    command,
                    start_position=-len(text),
                    display=command,
                    display_meta=description,
                )


@dataclass(frozen=True)
class _Choice:
    ref: str
    title: str
    detail: str


@dataclass
class _Menu:
    """An immutable list of targets and a movable selection, independent of the editor."""

    items: list[_Choice]
    command: str = ""
    flags: str = ""
    index: int = 0
    digits: str = ""
    invalid_number: bool = False

    def move(self, delta: int) -> None:
        self.digits = ""
        self.invalid_number = False
        self.index = (self.index + delta) % len(self.items)

    def number(self, digit: str) -> None:
        self.digits = digit if self.invalid_number else self.digits + digit
        number = int(self.digits)
        self.invalid_number = not 1 <= number <= len(self.items)
        if not self.invalid_number:
            self.index = number - 1

    def render(self, width: int, height: int) -> FormattedText:
        rows = FormattedText([])
        if height < 1:
            return rows
        if height > 1:
            heading = self.command or "命令"
            if "--force" in self.flags:
                heading += "  强制回退"
            count = f"{self.index + 1}/{len(self.items)}"
            rows.append(("class:menu-title", _fit(f"  {heading}  ·  {count}", width) + "\n"))
            height -= 1
        start = max(0, min(self.index - height // 2, len(self.items) - height))
        for i in range(start, min(start + height, len(self.items))):
            if i > start:
                rows.append(("", "\n"))
            item = self.items[i]
            selected = i == self.index and not self.invalid_number
            style = "class:menu-selected" if selected else ""
            prefix = " › " if selected else "   "
            if self.command:
                prefix += f"{i + 1:>2}  "
            available = max(0, width - len(prefix))
            if self.command:
                title_width = max(min(12, available), available - get_cwidth(item.detail) - 2)
            else:
                title_width = min(10, available)
            title = _fit(item.title, title_width, tail=self.command in ("/diff", "/rollback"))
            label = prefix + title + " " * (title_width - get_cwidth(title))
            rows.append((style or "class:menu-command", _fit(label, width)))
            rows.append((style, _fit("  " + item.detail, available - title_width)))
        return rows


class _ActionFilter:
    """Hide ```aigis-action request-write blocks from transcript text."""

    MARKER = "```aigis-action"

    def __init__(self) -> None:
        self._buffer = ""
        self._in_block = False

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        self._buffer += chunk
        out: list[str] = []
        while self._buffer:
            if self._in_block:
                end = self._buffer.find("```")
                if end == -1:
                    return "".join(out)
                self._buffer = self._buffer[end + 3 :]
                self._in_block = False
                continue
            index = self._buffer.find(self.MARKER)
            if index != -1:
                out.append(self._buffer[:index])
                self._buffer = self._buffer[index + len(self.MARKER) :]
                self._in_block = True
                continue
            hold = 0
            max_k = min(len(self._buffer), len(self.MARKER) - 1)
            for size in range(max_k, 0, -1):
                if self.MARKER.startswith(self._buffer[-size:]):
                    hold = size
                    break
            if hold:
                out.append(self._buffer[:-hold])
                self._buffer = self._buffer[-hold:]
            else:
                out.append(self._buffer)
                self._buffer = ""
            break
        return "".join(out)

    def flush(self) -> str:
        rest = "" if self._in_block else self._buffer
        self._in_block = False
        self._buffer = ""
        return rest


@dataclass
class Block:
    block_id: int
    kind: str
    text: str = ""
    meta: dict[str, Any] = field(default_factory=dict)
    version: int = 0
    _cache_key: tuple[int, int, str, bool] | None = None
    _cache_lines: list[str] | None = None


class TranscriptModel:
    """Thread-safe transcript state for the TUI."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.blocks: list[Block] = []
        self._next_id = 1
        self._active_assistant: Block | None = None
        self._tools: dict[str, Block] = {}
        self.pending: dict[str, Any] | None = None
        self.pending_expired = False
        self._monochrome = False

    def _new_block(
        self,
        kind: str,
        text: str = "",
        meta: dict[str, Any] | None = None,
        **extra: Any,
    ) -> Block:
        data = dict(meta or {})
        data.update(extra)
        block = Block(self._next_id, kind, text, data)
        self._next_id += 1
        self.blocks.append(block)
        return block

    def clear(self) -> None:
        with self._lock:
            self.blocks.clear()
            self._active_assistant = None
            self._tools.clear()
            self.pending = None

    def add_user(self, text: str) -> None:
        with self._lock:
            self.finish_assistant()
            self._new_block("user", clean(text))

    def append_assistant(self, chunk: str) -> None:
        if not chunk:
            return
        with self._lock:
            if self._active_assistant is None or self._active_assistant.kind != "assistant_stream":
                self._active_assistant = self._new_block("assistant_stream")
            self._active_assistant.text += chunk
            self._active_assistant.version += 1

    def finish_assistant(self) -> None:
        with self._lock:
            block = self._active_assistant
            self._active_assistant = None
            if block is None:
                return
            if not block.text.strip():
                if block in self.blocks:
                    self.blocks.remove(block)
                return
            block.kind = "assistant"
            block.version += 1

    def add_tool_call(self, data: dict[str, Any]) -> None:
        with self._lock:
            self.finish_assistant()
            tool_id = str(data.get("tool_use_id") or f"tool-{self._next_id}")
            summary = tool_summary(data)
            block = self._new_block(
                "tool",
                meta={
                    "tool_use_id": tool_id,
                    "tool_name": str(data.get("tool_name") or "工具"),
                    "summary": summary,
                    "gate": None,
                    "gate_code": "",
                    "gate_reason": "",
                    "result": None,
                    "error_type": "",
                    "detail": "",
                    "duration_ms": 0.0,
                },
            )
            self._tools[tool_id] = block

    def update_gate(self, event_data: dict[str, Any]) -> None:
        with self._lock:
            tool_id = str(event_data.get("tool_use_id") or "")
            block = self._tools.get(tool_id)
            if block is None:
                call = {"tool_name": event_data.get("tool") or "工具", "tool_use_id": tool_id}
                label = tool_summary(call, str(event_data.get("target") or ""))
                block = self._new_block(
                    "tool",
                    meta={
                        "tool_use_id": tool_id,
                        "tool_name": str(event_data.get("tool") or "工具"),
                        "summary": label,
                        "gate": None,
                        "gate_code": "",
                        "gate_reason": "",
                        "result": None,
                        "error_type": "",
                        "detail": "",
                        "duration_ms": 0.0,
                    },
                )
                self._tools[tool_id] = block
            block.meta["gate"] = str(event_data.get("decision") or "")
            block.meta["gate_code"] = str(event_data.get("aigisCode") or "")
            block.meta["gate_reason"] = gate_reason(event_data)
            if event_data.get("target"):
                block.meta["summary"] = tool_summary(
                    {
                        "tool_name": block.meta.get("tool_name"),
                        "input_summary": block.meta.get("summary"),
                    },
                    str(event_data.get("target") or ""),
                ) or block.meta.get("summary")
            block.version += 1

    def update_tool_result(self, event_data: dict[str, Any]) -> None:
        with self._lock:
            tool_id = str(event_data.get("tool_use_id") or "")
            block = self._tools.get(tool_id)
            if block is None:
                block = self._new_block(
                    "tool",
                    meta={
                        "tool_use_id": tool_id,
                        "tool_name": str(event_data.get("tool_name") or "工具"),
                        "summary": str(event_data.get("tool_name") or "工具"),
                        "gate": None,
                        "gate_code": "",
                        "gate_reason": "",
                        "result": None,
                        "error_type": "",
                        "detail": "",
                        "duration_ms": 0.0,
                    },
                )
                self._tools[tool_id] = block
            block.meta["result"] = "error" if event_data.get("is_error") else "ok"
            block.meta["error_type"] = str(event_data.get("error_type") or "")
            block.meta["duration_ms"] = float(event_data.get("duration_ms") or 0)
            detail = str(event_data.get("content") or "")
            if event_data.get("tool_name") == "Bash" and event_data.get("returncode") is not None:
                block.meta["returncode"] = event_data.get("returncode")
                if "stderr:\n" in detail:
                    detail = detail.split("stderr:\n", 1)[1]
                elif detail.startswith("stdout:\n"):
                    detail = ""
            block.meta["detail"] = detail
            block.version += 1

    def add_system(self, text: str, style: str = "info") -> None:
        with self._lock:
            self.finish_assistant()
            self._new_block(style, clean(text))

    def add_command(self, text: str, *, diff: bool = False) -> None:
        text = clean(text)
        if not text.strip():
            return
        with self._lock:
            self.finish_assistant()
            self._new_block("command", text, diff=diff)

    def add_turn_footer(self, result: Any) -> None:
        with self._lock:
            self.finish_assistant()
            self._new_block(
                "footer",
                meta={
                    "turn_index": int(getattr(result, "turn_index", 0) or 0),
                    "exit_reason": str(getattr(result, "exit_reason", "") or ""),
                    "steps": int(getattr(result, "steps", 0) or 0),
                    "tool_calls": int(getattr(result, "tool_calls", 0) or 0),
                    "denials": int(getattr(result, "denials", 0) or 0),
                    "duration_ms": float(getattr(result, "duration_ms", 0.0) or 0.0),
                    "usage": dict(getattr(result, "usage_totals", {}) or {}),
                },
            )

    def set_pending(self, pending: dict[str, Any] | None) -> None:
        with self._lock:
            self.pending = pending
            self.pending_expired = bool(
                pending is not None
                and time.time() >= float(pending.get("expires_at") or 0)
            )

    def hydrate_session(self, session: Any) -> None:
        """Best-effort replay of recent native trajectory events into blocks."""
        from aigis_cli.native_agent.events import load_events

        try:
            events = load_events(session.trajectory_path)
        except Exception:
            return
        if not events:
            return
        with self._lock:
            self.clear()
            for event in events[-200:]:
                event_type = str(event.get("type") or "")
                data = event.get("data") if isinstance(event.get("data"), dict) else {}
                if event_type == "user_message":
                    text = str(data.get("text") or "")
                    if text:
                        self._new_block("user", clean(text))
                elif event_type == "assistant_message":
                    content = data.get("content")
                    if not isinstance(content, list):
                        continue
                    for item in content:
                        if not isinstance(item, dict):
                            continue
                        if item.get("type") == "text":
                            text = str(item.get("text") or "").strip()
                            if text:
                                self._new_block("assistant", clean(text))
                        elif item.get("type") == "tool_use" and item.get("name"):
                            tool_id = str(item.get("id") or f"hist-{self._next_id}")
                            block = self._new_block(
                                "tool",
                                meta={
                                    "tool_use_id": tool_id,
                                    "tool_name": str(item.get("name")),
                                    "summary": tool_summary(
                                        {
                                            "tool_name": item.get("name"),
                                            "input_summary": item.get("input"),
                                        }
                                    ),
                                    "gate": None,
                                    "gate_code": "",
                                    "gate_reason": "",
                                    "result": None,
                                    "error_type": "",
                                    "detail": "",
                                    "duration_ms": 0.0,
                                },
                            )
                            self._tools[tool_id] = block
                elif event_type == "gate_decision":
                    self.update_gate(data)
                elif event_type == "tool_result":
                    self.update_tool_result(data)
            self._active_assistant = None

    # -- rendering ----------------------------------------------------------

    @staticmethod
    def _console(width: int, *, monochrome: bool) -> Console:
        return Console(
            file=io.StringIO(),
            force_terminal=True,
            color_system=None if monochrome else "standard",
            no_color=monochrome,
            width=max(1, width - 2),
            theme=Theme({
                "markdown.code": "bold",
                "markdown.code_block": "none",
                "markdown.h1": "bold",
                "markdown.h2": "bold",
                "markdown.link": "underline",
            }),
            legacy_windows=False,
            highlight=False,
            emoji=False,
            markup=False,
            soft_wrap=False,
        )

    def _render_block(self, block: Block, width: int) -> list[str]:
        cache_key = (width, block.version, block.kind, self._monochrome)
        if block._cache_key == cache_key and block._cache_lines is not None:
            return block._cache_lines
        console = self._console(width, monochrome=self._monochrome)
        stream = console.file
        kind = block.kind
        if kind == "user":
            console.print(Text.assemble(("› ", "bold cyan"), (block.text, "bold")))
        elif kind == "assistant_stream":
            console.print(Text(clean(block.text) + "▏"))
        elif kind == "assistant":
            console.print(Markdown(clean(block.text), code_theme="ansi_dark", hyperlinks=False))
        elif kind == "tool":
            meta = block.meta
            gate, result = meta.get("gate"), meta.get("result")
            denied = gate not in (None, "allow")
            failed = result == "error"
            if denied or failed:
                symbol, style = "×", "bold red"
            elif result == "ok":
                symbol, style = "✓", "green"
            else:
                symbol, style = "·", "bold cyan"
            states = []
            if denied:
                states.append(("门禁拒绝 " + brief(meta.get("gate_code") or "", 30)).strip())
            else:
                if gate == "allow":
                    states.append("门禁放行")
                if failed:
                    states.append("失败")
                    if meta.get("returncode") is not None:
                        states.append(f"退出码 {meta['returncode']}")
                    if meta.get("error_type"):
                        states.append(brief(meta["error_type"], 28))
                else:
                    states.append("完成" if result == "ok" else "执行中" if gate else "待检查")
            if meta.get("duration_ms"):
                states.append(duration(meta["duration_ms"]))
            status = "  ·  ".join(states)
            summary = str(meta.get("summary") or meta.get("tool_name") or "工具")
            room = console.width - 6 - get_cwidth(status)
            heading = Text.assemble(
                ("  " + symbol + " ", style),
                (_fit(summary, room if room >= 24 else console.width - 4), "bold"),
            )
            heading.append("  " if room >= 24 else "\n    ")
            heading.append(_fit(status, console.width - 4), "bold red" if denied or failed else "")
            console.print(heading)
            details = [meta.get("gate_reason"), meta.get("detail")] if denied else [meta.get("detail")]
            for detail in dict.fromkeys(filter(None, details)):
                console.print(Text(
                    "    " + _fit(brief(detail, 220), console.width - 4),
                    style="red" if denied or failed else "dim",
                ))
        elif kind in ("info", "warning", "error"):
            icon, style = {
                "info": ("·", "cyan"),
                "warning": ("!", "bold yellow"),
                "error": ("×", "bold red"),
            }[kind]
            console.print(Text.assemble((f"  {icon} ", style), block.text))
        elif kind == "command":
            diff = bool(block.meta.get("diff"))
            for line in block.text.splitlines() or [""]:
                if diff:
                    if line.startswith(("+++", "---")):
                        style = "bold"
                    elif line.startswith("@@"):
                        style = "cyan"
                    elif line.startswith("+"):
                        style = "green"
                    elif line.startswith("-"):
                        style = "red"
                    else:
                        style = ""
                    console.print(Text(line or " ", style=style))
                else:
                    console.print(Text(line or " "))
        elif kind == "footer":
            meta = block.meta
            reason = outcome(str(meta.get("exit_reason") or ""))
            usage = meta.get("usage") or {}
            tokens = f"token 入 {usage.get('input_tokens', 0)} / 出 {usage.get('output_tokens', 0)}"
            title = f"  第 {meta.get('turn_index', 0)} 轮  {reason}"
            stats = [
                f"{meta.get('steps', 0)} 步",
                f"工具 {meta.get('tool_calls', 0)}",
            ]
            if meta.get("denials"):
                stats.append(f"拒绝 {meta['denials']}")
            stats.extend([duration(meta.get("duration_ms") or 0), tokens])
            summary = Text()
            summary.append(title, "bold" if meta.get("exit_reason") == "completed" else "bold red")
            used = get_cwidth(title)
            for stat in stats:
                if used + 3 + get_cwidth(stat) > console.width:
                    summary.append("\n  ")
                    used = 2
                else:
                    summary.append(" · ")
                    used += 3
                summary.append(stat)
                used += get_cwidth(stat)
            console.print(summary)
        output = stream.getvalue()  # type: ignore[union-attr]
        lines = output.splitlines()
        block._cache_key = cache_key
        block._cache_lines = lines
        return lines

    def render_lines(self, width: int, *, monochrome: bool = False) -> list[str]:
        with self._lock:
            self._monochrome = monochrome
            lines: list[str] = []
            for block in self.blocks:
                if block.kind in ("user", "assistant_stream", "assistant", "command") and lines:
                    if lines[-1].strip():
                        lines.append("")
                block_lines = self._render_block(block, width)
                lines.extend(block_lines)
                if block.kind in ("user", "assistant_stream", "assistant") and lines and lines[-1].strip():
                    lines.append("")
            while lines and not lines[-1].strip():
                lines.pop()
            return lines

    def plain_text(self, width: int = 80) -> str:
        return "\n".join(_plain(line) for line in self.render_lines(width))


def build_header_lines(
    *,
    project_root: str | Path,
    model: str,
    turn_index: int | None,
    access_mode: str,
    busy: bool,
    pending: dict[str, Any] | None,
    width: int,
) -> tuple[str, str]:
    """Header content: Aigis, project path, model, current turn status."""
    project = str(Path(project_root).expanduser())
    first = " Aigis  " + _fit(project, width - 8, tail=True)
    if isinstance(turn_index, int) and turn_index > 0:
        turn_text = f"第 {turn_index} 轮"
    else:
        turn_text = "尚未开始"
    access = "可写" if access_mode == "writable" else "只读"
    state = "运行中" if busy else "就绪"
    pending_text = ""
    if pending is not None:
        pending_text = " · 写入待批准" if not pending.get("_expired") else " · 写入请求已过期"
    status = f"{turn_text} · {access} · {state}{pending_text}"
    if get_cwidth(status) + 5 > width:
        status = f"{access} {state}{pending_text} {turn_text}"
    name = _fit(model, width - get_cwidth(status) - 4)
    second = f" {name}   {status}" if name else f" {status}"
    return _fit(first, width), _fit(second, width)


def pending_lines(
    pending: dict[str, Any] | None,
    *,
    width: int,
    now: float | None = None,
) -> tuple[str, str] | None:
    if pending is None:
        return None
    current = time.time() if now is None else now
    expired = current >= float(pending.get("expires_at") or 0)
    reason = brief(pending.get("reason") or "模型请求写入权限", 100)
    tools = " / ".join(str(t) for t in (pending.get("denied_tools") or []) if t)
    targets = " / ".join(str(t) for t in (pending.get("targets") or []) if t)
    label = "写入请求已过期" if expired else "写入待批准"
    action = " · ".join(filter(None, (tools, targets)))
    prefix = f" ! {label}  "
    if action:
        prefix += _fit(action, max(10, (width - get_cwidth(prefix)) * 2 // 3)) + " · "
    first = prefix + reason
    if expired:
        second = "   /no 清除  ·  当前只读，请重新发起请求"
    else:
        second = "   /yes 仅批准下一轮写入  ·  /no 保持只读"
    if width < get_cwidth(second):
        second = " /no 清除" if expired else " /yes 下一轮  /no 拒绝"
    return _fit(first, width), _fit(second, width)


class AigisTui:
    def __init__(
        self,
        *,
        session_holder: dict[str, Any],
        session_factory: Callable[[str], Any],
        provider_config: Any,
        project_root: Path,
        monochrome: bool = False,
    ) -> None:
        self.session_holder = session_holder
        self.session = session_holder["session"]
        self.session_factory = session_factory
        self.provider_config = provider_config
        self.project_root = Path(project_root).expanduser().resolve()
        self.monochrome = bool(monochrome or no_color.get() or "NO_COLOR" in os.environ)
        self.model = TranscriptModel()
        self.model._monochrome = self.monochrome
        self._lock = threading.RLock()
        self._busy = False
        self._worker: threading.Thread | None = None
        self._app: Application | None = None
        self._scroll_offset = 0
        self._usage = {"input_tokens": 0, "output_tokens": 0}
        self._menu: _Menu | None = None
        self._completer = SlashCompleter()
        history_path = Path.home() / ".aigis" / "cli_history"
        try:
            history_path.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        self.input_area = TextArea(
            multiline=True,
            prompt=FormattedText([("class:prompt", " › ")]),
            history=FileHistory(str(history_path)),
            # Synchronous filtering keeps the highlight independent of the draft.
            complete_while_typing=False,
            style="class:input",
            wrap_lines=True,
            height=lambda: Dimension.exact(self._input_height()),
            read_only=Condition(lambda: self._busy or self._selecting()),
        )
        self.input_area.buffer.on_text_changed += self._refresh_completions
        self.input_area.buffer.on_cursor_position_changed += self._cursor_moved
        self.header_window = Window(
            FormattedTextControl(self._render_header, focusable=False),
            height=2,
            style="class:header",
            wrap_lines=False,
        )
        self.transcript_window = Window(
            FormattedTextControl(self._render_transcript, focusable=False),
            wrap_lines=False,
            style="class:transcript",
            height=Dimension(min=1, weight=1),
            always_hide_cursor=True,
        )
        self.pending_window = ConditionalContainer(
            Window(
                FormattedTextControl(self._render_pending, focusable=False),
                height=2,
                style="class:pending",
                wrap_lines=False,
            ),
            filter=Condition(lambda: self.model.pending is not None),
        )
        self.status_window = Window(
            FormattedTextControl(self._render_status, focusable=False),
            height=1,
            style="class:status",
            wrap_lines=False,
        )
        popup = ConditionalContainer(
            Window(FormattedTextControl(self._render_menu), wrap_lines=False,
                   always_hide_cursor=True),
            filter=Condition(lambda: self._menu is not None),
        )
        # Bound the overlay to the transcript even when input wraps or approval appears.
        self.body = FloatContainer(
            content=self.transcript_window,
            floats=[Float(content=popup, bottom=0, left=0, right=0, height=self._menu_height)],
        )
        self._bindings = self._build_bindings()
        self._layout = Layout(
            HSplit(
                [
                    self.header_window,
                    self.body,
                    self.pending_window,
                    self.input_area,
                    self.status_window,
                ]
            ),
            focused_element=self.input_area,
        )
        self._style = _build_style(self.monochrome)
        self.model.hydrate_session(self.session)

    # -- lifecycle ----------------------------------------------------------

    def _pre_run(self) -> None:
        self._app.layout.focus(self.input_area)

    def run(self) -> int:
        self._app = Application(
            layout=self._layout,
            key_bindings=self._bindings,
            style=self._style,
            full_screen=True,
            mouse_support=False,
            refresh_interval=1.0,
        )
        try:
            result = self._app.run(pre_run=self._pre_run)
            return int(result or 0)
        finally:
            self._shutdown()

    def _shutdown(self) -> None:
        self._invalidate()
        if self._busy:
            try:
                self.session.cancel()
            except Exception:
                pass
            worker = self._worker
            if worker is not None and worker.is_alive():
                worker.join(timeout=3)

    def _invalidate(self) -> None:
        app = self._app
        if app is None:
            return
        try:
            loop = app.loop
            if loop.is_running():
                loop.call_soon_threadsafe(app.invalidate)
            else:
                app.invalidate()
        except Exception:
            pass

    def _selecting(self) -> bool:
        return bool(self._menu and self._menu.command)

    def _cursor_moved(self, buffer) -> None:
        if not self._selecting() and buffer.cursor_position != len(buffer.text):
            self._menu = None

    def _refresh_completions(self, buffer) -> None:
        if self._selecting():
            return
        matches = self._completer.get_completions(buffer.document, CompleteEvent())
        choices = [_Choice(c.text, c.text, c.display_meta_text) for c in matches]
        self._menu = _Menu(choices) if choices and choices[0].ref != buffer.text.lower() else None

    def _accept_menu(self) -> None:
        menu = self._menu
        if menu is None or menu.invalid_number:
            return
        choice = menu.items[menu.index]
        self._menu = None
        if not menu.command:
            self.input_area.buffer.document = Document(choice.ref, len(choice.ref))
            return
        self._reset_input()
        self._handle_slash(f"{menu.command} {choice.ref} {menu.flags}".strip())

    def _build_bindings(self) -> KeyBindings:
        kb = KeyBindings()
        focused = has_focus(self.input_area)
        menu_open = focused & Condition(lambda: self._menu is not None)
        selecting = focused & Condition(self._selecting)

        @kb.add("up", filter=menu_open)
        @kb.add("down", filter=menu_open)
        def _(event) -> None:
            self._menu.move(-1 if event.key_sequence[-1].key == Keys.Up else 1)

        @kb.add("escape", filter=menu_open, eager=True)
        def _(event) -> None:
            self._menu = None

        @kb.add("left", filter=selecting)
        @kb.add("right", filter=selecting)
        @kb.add("home", filter=selecting)
        @kb.add("end", filter=selecting)
        @kb.add(Keys.Any, filter=selecting)
        def _(event) -> None:
            if len(event.data) == 1 and event.data in "0123456789":
                self._menu.number(event.data)

        @kb.add("backspace", filter=selecting)
        def _(event) -> None:
            menu = self._menu
            digits = menu.digits[:-1]
            menu.move(0)
            for digit in digits:
                menu.number(digit)

        @kb.add("tab", filter=focused)
        def _(event) -> None:
            if not self._menu:
                self._refresh_completions(self.input_area.buffer)
            if not self._selecting():
                self._accept_menu()

        @kb.add("enter", filter=focused)
        def _(event) -> None:
            if self._menu:
                self._accept_menu()
            else:
                self._submit()

        @kb.add("c-j", filter=focused)
        def _(event) -> None:
            if not self._busy and not self._selecting():
                self.input_area.buffer.insert_text("\n")

        @kb.add("c-c")
        def _(event) -> None:
            if self._busy:
                self._cancel_turn()
            elif self._selecting():
                self._menu = None
            elif self.input_area.text:
                self._menu = None
                self.input_area.buffer.reset()
            elif self._app is not None:
                self._app.exit(result=130)

        @kb.add("c-d", filter=focused)
        def _(event) -> None:
            if self._selecting():
                self._menu = None
            elif not self.input_area.text:
                if self._app is not None:
                    self._app.exit(result=0)
            else:
                self.input_area.buffer.delete()

        @kb.add("pageup")
        def _(event) -> None:
            self._scroll_offset += 10
            self._invalidate()

        @kb.add("pagedown")
        def _(event) -> None:
            self._scroll_offset = max(0, self._scroll_offset - 10)
            self._invalidate()

        return kb

    # -- render callbacks ---------------------------------------------------

    def _input_height(self) -> int:
        width, rows = self._current_size()
        cells = max(1, width - 3)
        lines = sum(1 + get_cwidth(line) // cells for line in self.input_area.text.split("\n"))
        return max(1, min(4, lines, rows - 4 - (2 if self.model.pending else 0)))

    def _body_height(self) -> int:
        _, rows = self._current_size()
        return max(1, rows - 3 - self._input_height() - (2 if self.model.pending else 0))

    def _menu_height(self) -> int:
        return min(8, self._body_height(), len(self._menu.items) + 1) if self._menu else 0

    def _render_menu(self) -> FormattedText:
        if self._menu is None:
            return FormattedText([])
        return self._menu.render(self._current_size()[0], self._menu_height())

    def _render_header(self) -> FormattedText:
        width, _ = self._current_size()
        with self._lock:
            state = self.session.status() or {}
            turn = state.get("turn_index")
            access = str(state.get("access_mode") or "read_only")
            busy = self._busy
            pending = self.model.pending
        if pending is not None:
            pending = dict(pending)
            pending["_expired"] = time.time() >= float(pending.get("expires_at") or 0)
        first, second = build_header_lines(
            project_root=self.project_root,
            model=str(self.provider_config.model),
            turn_index=turn if isinstance(turn, int) else None,
            access_mode=access,
            busy=busy,
            pending=pending,
            width=width,
        )
        return FormattedText(
            [
                ("class:brand", first[:6]),
                ("", first[6:] + "\n"),
                ("class:model", second.partition("   ")[0]),
                ("", "".join(second.partition("   ")[1:])),
            ]
        )

    def _current_size(self) -> tuple[int, int]:
        if self._app is not None:
            try:
                size = self._app.output.get_size()
                return max(1, size.columns), max(1, size.rows)
            except Exception:
                pass
        return _terminal_size()

    def _render_transcript(self):
        width, _ = self._current_size()
        available = self._body_height() - self._menu_height()
        if available <= 0:
            return ANSI("")
        lines = self.model.render_lines(width, monochrome=self.monochrome)
        if not lines:
            lines = [
                "",
                "  输入需求开始对话，或输入 / 选择命令。",
                "  默认只读。写入前会请你确认。",
            ]
        max_offset = max(0, len(lines) - available)
        offset = min(max(0, self._scroll_offset), max_offset)
        end = len(lines) - offset
        start = max(0, end - available)
        visible = lines[start:end]
        return ANSI("\n".join(" " + line for line in visible))

    def _render_pending(self) -> FormattedText:
        width, _ = self._current_size()
        with self._lock:
            pending = self.model.pending
            if pending is None:
                return FormattedText([])
            lines = pending_lines(pending, width=width)
        if lines is None:
            return FormattedText([])
        first, second = lines
        return FormattedText(
            [
                ("class:pending", first + "\n"),
                ("class:pending-key", second),
            ]
        )

    def _render_status(self) -> FormattedText:
        width, _ = self._current_size()
        with self._lock:
            busy = self._busy
            usage = self._usage
            pending = self.model.pending
        tokens = (
            f" · token 入 {usage.get('input_tokens', 0)} / 出 {usage.get('output_tokens', 0)}"
            if usage.get("input_tokens") or usage.get("output_tokens")
            else ""
        )
        if self._menu and self._menu.invalid_number:
            hint = f"编号 {self._menu.digits} 无效，请选 1–{len(self._menu.items)}  Esc 取消"
        elif self._selecting():
            hint = "↑↓ 移动  数字定位  Enter 确认  Esc 取消"
        elif self._menu:
            hint = "↑↓ 移动  Tab / Enter 补全  Esc 关闭"
        elif busy:
            hint = "运行中  Ctrl+C 中断  PageUp / PageDown 翻页"
        elif pending is not None and time.time() < float(pending.get("expires_at") or 0):
            hint = "输入 /yes 或 /no 后按 Enter"
        else:
            hint = "/ 命令  Enter 发送  Ctrl+J 换行  Ctrl+D 退出"
        text = _fit(f" {hint}{tokens}", width)
        return FormattedText([("class:status", text)])

    # -- input / commands ---------------------------------------------------

    def _reset_input(self) -> None:
        try:
            self.input_area.buffer.append_to_history()
        except Exception:
            pass
        self.input_area.buffer.reset()
        self._scroll_offset = 0

    def _submit(self) -> None:
        text = self.input_area.text.strip()
        if not text:
            return
        self._handle_line(text)
        if not self._selecting():
            self._reset_input()
        self._invalidate()

    def _handle_line(self, text: str) -> None:
        if text.startswith("/"):
            self._handle_slash(text)
            return
        from aigis_cli.native_agent import cli as cli_mod

        if cli_mod._is_external_aigis_command(text):
            self.model.add_system(
                "这是外部启动命令，不能在 TUI 内执行。请先退出再在终端运行；批准写入请用 /yes。",
                "warning",
            )
            return
        if self._busy:
            self.model.add_system("当前轮仍在运行，Ctrl+C 可中断。", "warning")
            return
        if self.model.pending is not None:
            self._record_pending(approved=False, note="superseded_by_new_user_message")
            self.model.set_pending(None)
        self._start_turn(text, allow_writes=False)

    def _record_pending(self, *, approved: bool, note: str = "") -> None:
        pending = self.model.pending
        if pending is None:
            return
        from aigis_cli.native_agent import cli as cli_mod

        try:
            self.session.record_event(
                "write_approval",
                cli_mod._approval_audit_data(pending, approved=approved, note=note),
            )
        except Exception:
            pass

    def _capture(self, fn: Callable[[], Any]) -> tuple[int, str]:
        out = io.StringIO()
        err = io.StringIO()
        try:
            with redirect_stdout(out), redirect_stderr(err):
                result = fn()
            code = int(result) if isinstance(result, int) else 0
        except Exception as exc:  # noqa: BLE001
            code = 2
            err.write(f"{type(exc).__name__}: {exc}")
        chunks = []
        if out.getvalue().strip():
            chunks.append(out.getvalue().rstrip("\n"))
        if err.getvalue().strip():
            chunks.append(err.getvalue().rstrip("\n"))
        return code, "\n".join(chunks)

    def _open_picker(self, command: str, flags: str = "") -> None:
        from aigis_cli.native_agent import commands

        root = self.session.project_root
        items = []
        try:
            if command in ("/resume", "/trace"):
                for row in commands.list_conversations(root):
                    ref = str(row["conversation_id"])
                    title = brief(row.get("title") or "未命名会话", 160)
                    if ref == self.session.session_id:
                        title = "当前 · " + title
                    updated = str(row.get("updated_at") or "—")[:16].replace("T", " ")
                    count = row.get("message_count") or 0
                    backend = brief(row.get("backend") or "external", 14)
                    items.append(_Choice(ref, title, f"{updated}  {count} 条  {backend}"))
                empty = "当前项目还没有会话。"
            else:
                empty = "当前会话没有变更记录。"
                if commands.state_db_path(root).is_file():
                    store = commands.ConversationStore(root)
                    try:
                        changes = store.list_changes(self.session.session_id, limit=200)
                    finally:
                        store.close()
                    for change in changes:
                        turn = change.get("turn_index")
                        source = f"第 {turn} 轮" if turn is not None else "人工修改"
                        tool = brief(change.get("tool") or "—", 18)
                        state = "可回退" if change.get("can_revert") else "不可回退"
                        items.append(_Choice(
                            str(change["id"]), str(change.get("path") or "—"),
                            f"{state}  {source}  {tool}",
                        ))
        except Exception as exc:
            self.model.add_system(f"{command}  {exc}", "error")
            return
        if items:
            self._menu = _Menu(items, command, flags)
        else:
            self.model.add_system(empty)

    def _handle_slash(self, text: str) -> None:
        from aigis_cli.native_agent import cli as cli_mod
        from aigis_cli.native_agent import commands as commands_mod

        head = text.split(None, 1)[0].lower()
        rest = text[len(head) :].strip()
        if head in ("/quit", "/exit"):
            if self._busy:
                self._cancel_turn()
            if self._app is not None:
                self._app.exit(result=0)
            return
        if self._busy and head not in ("/quit", "/exit"):
            self.model.add_system("当前轮仍在运行，Ctrl+C 可中断后再操作。", "warning")
            return
        if head == "/help":
            self.model.add_command(_HELP_TEXT)
            return
        if head == "/status":
            state = self.session.status() or {}
            turn = state.get("turn_index")
            turn_text = f"第 {turn} 轮" if isinstance(turn, int) and turn > 0 else "尚未开始"
            access = "可写" if state.get("access_mode") == "writable" else "只读"
            pending = self.model.pending
            if pending is None:
                pending_text = "无"
            elif time.time() >= float(pending.get("expires_at") or 0):
                pending_text = "已过期"
            else:
                pending_text = "待确认（/yes 或 /no）"
            lines = [
                f"项目  {self.project_root}",
                f"模型  {self.provider_config.model}",
                f"状态  {turn_text} · {access} · {'运行中' if self._busy else '就绪'}",
                f"请求  {pending_text}",
            ]
            self.model.add_command("\n".join(lines))
            return
        if head in ("/yes", "/continue-writes"):
            pending = self.model.pending
            if pending is None:
                self.model.add_system("当前没有待确认的写入请求。", "warning")
                return
            if time.time() >= float(pending.get("expires_at") or 0):
                self._record_pending(approved=False, note="expired")
                self.model.set_pending(None)
                self.model.add_system("写入请求已过期，保持只读。请重新发起请求。", "warning")
                return
            try:
                self.session.record_event(
                    "write_approval",
                    cli_mod._approval_audit_data(pending, approved=True),
                )
            except Exception:
                pass
            self.model.set_pending(None)
            self.model.add_system("已批准，仅授权下一轮写入。", "info")
            self._start_turn("继续", allow_writes=True)
            return
        if head == "/no":
            if self.model.pending is not None:
                self._record_pending(approved=False, note="rejected")
                self.model.set_pending(None)
                self.model.add_system("已取消待写入请求，保持只读。", "info")
            else:
                self.model.add_system("保持只读。", "info")
            return
        if head in ("/resume", "/trace") and not rest:
            self._open_picker(head)
            return
        if head == "/resume":
            ref = rest.strip()
            try:
                target = commands_mod.resolve_session_ref(self.session.project_root, ref)
            except ValueError as exc:
                self.model.add_system(f"/resume: {exc}", "error")
                return
            trajectory = (
                cli_mod.session_root_for(self.session.project_root, target) / "trajectory.jsonl"
            )
            if not trajectory.is_file():
                self.model.add_system("找不到可恢复的会话，用 /sessions 查看编号。", "error")
                return
            if target == self.session.session_id:
                self.model.add_system("已在该会话中。", "info")
                return
            try:
                new_session = self.session_factory(target)
            except Exception as exc:
                self.model.add_system(f"/resume: {type(exc).__name__}: {exc}", "error")
                return
            old = self.session
            self._record_pending(approved=False, note="session_changed")
            self.session = new_session
            self.session_holder["session"] = new_session
            old.close()
            self.model.set_pending(None)
            self.model.clear()
            self.model.hydrate_session(new_session)
            self.model.add_system("已切换会话，默认只读。", "info")
            return
        if head == "/sessions":
            _, output = self._capture(
                lambda: commands_mod.cmd_sessions_list(self.session.project_root)
            )
            self.model.add_command(output or "没有会话记录。")
            return
        if head == "/trace":
            parts = rest.split()
            conversation_id = parts[0] if parts else self.session.session_id
            _, output = self._capture(
                lambda: commands_mod.cmd_trace_show(
                    self.session.project_root, conversation_id, limit=50
                )
            )
            self.model.add_command(output or "没有轨迹记录。")
            return
        if head == "/changes":
            parts = rest.split()
            _, output = self._capture(
                lambda: commands_mod.cmd_changes_list(
                    self.session.project_root,
                    conversation_id=self.session.session_id,
                    as_json="--json" in parts,
                    all_conversations=("--all" in parts or "all" in parts),
                    interactive_picker=True,
                )
            )
            self.model.add_command(output or "没有变更记录。")
            return
        if head == "/diff":
            parts = rest.split()
            as_json = "--json" in parts
            refs = [token for token in parts if token != "--json"]
            if not refs:
                self._open_picker(head, rest)
                return
            if len(refs) > 1:
                self.model.add_system("用法：/diff [编号]，用 /changes 查看编号。", "error")
                return
            _, output = self._capture(
                lambda: commands_mod.cmd_diff(
                    refs[0],
                    self.session.project_root,
                    conversation_id=self.session.session_id,
                    as_json=as_json,
                )
            )
            self.model.add_command(output, diff=not as_json)
            return
        if head == "/rollback":
            parts = rest.split()
            force = "--force" in parts
            as_json = "--json" in parts
            refs = [token for token in parts if token not in ("--force", "--json")]
            if not refs:
                self._open_picker(head, rest)
                return
            if len(refs) > 1:
                self.model.add_system("用法：/rollback [编号]，用 /changes 查看编号。", "error")
                return
            _, output = self._capture(
                lambda: commands_mod.cmd_rollback(
                    refs[0],
                    self.session.project_root,
                    conversation_id=self.session.session_id,
                    force=force,
                    as_json=as_json,
                )
            )
            self.model.add_command(output)
            return
        if head == "/handoff":
            try:
                tokens = shlex.split(text)
            except ValueError as exc:
                self.model.add_system(f"/handoff: {exc}", "error")
                return
            parse_out, parse_err = io.StringIO(), io.StringIO()
            try:
                with redirect_stdout(parse_out), redirect_stderr(parse_err):
                    code, action, options = cli_mod._parse_repl_handoff(tokens)
            except Exception as exc:  # noqa: BLE001
                self.model.add_system(f"/handoff: {type(exc).__name__}: {exc}", "error")
                return
            if parse_err.getvalue().strip():
                self.model.add_system(parse_err.getvalue().strip(), "error")
                return
            if code != 0:
                return
            if action == "export":
                _, output = self._capture(
                    lambda: commands_mod.cmd_handoff_export(
                        self.session.project_root,
                        conversation_id=self.session.session_id,
                        turn=options.get("turn"),
                        output=options.get("output"),
                        force=bool(options.get("force")),
                        as_json=bool(options.get("json")),
                    )
                )
            else:
                _, output = self._capture(
                    lambda: commands_mod.cmd_handoff_check(
                        self.session.project_root,
                        output=options.get("output"),
                        as_json=bool(options.get("json")),
                    )
                )
            self.model.add_command(output)
            return
        self.model.add_system("未知命令。输入 /help 查看可用命令。", "warning")

    # -- turn worker --------------------------------------------------------

    def _start_turn(self, text: str, *, allow_writes: bool) -> None:
        if self._busy:
            self.model.add_system("当前轮仍在运行，Ctrl+C 可中断。", "warning")
            return
        self.model.add_user(text)
        self._busy = True
        self._scroll_offset = 0
        try:
            self.session.clear_cancel()
        except Exception:
            pass
        session = self.session
        action_filter = _ActionFilter()

        def on_text(chunk: str) -> None:
            visible = action_filter.feed(chunk)
            if visible:
                self.model.append_assistant(visible)
                self._invalidate()

        def on_tool_call(event: dict[str, Any]) -> None:
            self.model.add_tool_call(event.get("data") or {})
            self._invalidate()

        def on_gate_decision(event: dict[str, Any]) -> None:
            self.model.update_gate(event.get("data") or {})
            self._invalidate()

        def on_tool_result(event: dict[str, Any]) -> None:
            self.model.update_tool_result(event.get("data") or {})
            self._invalidate()

        def worker() -> None:
            from aigis_cli.native_agent import cli as cli_mod

            result = None
            error_text: str | None = None
            try:
                result = session.run_turn(
                    text,
                    allow_writes=allow_writes,
                    on_text=on_text,
                    on_tool_call=on_tool_call,
                    on_tool_result=on_tool_result,
                    on_gate_decision=on_gate_decision,
                )
            except Exception as exc:  # noqa: BLE001
                error_text = f"{type(exc).__name__}: {exc}"
            finally:
                tail = action_filter.flush()
                if tail:
                    self.model.append_assistant(tail)
                self.model.finish_assistant()
                if result is not None:
                    self.model.add_turn_footer(result)
                    usage = result.usage_totals or {}
                    self._usage["input_tokens"] += int(usage.get("input_tokens", 0) or 0)
                    self._usage["output_tokens"] += int(usage.get("output_tokens", 0) or 0)
                    self.model.set_pending(
                        cli_mod._build_write_pending(result) if result.write_request else None
                    )
                    if result.error:
                        self.model.add_system(result.error, "error")
                else:
                    self.model.add_system(error_text or "运行失败。", "error")
                self._busy = False
                self._invalidate()

        thread = threading.Thread(
            target=worker,
            name=f"aigis-tui-turn-{self.session.session_id[:8]}",
            daemon=True,
        )
        self._worker = thread
        thread.start()
        self._invalidate()

    def _cancel_turn(self) -> None:
        if not self._busy:
            return
        try:
            self.session.cancel()
        except Exception:
            pass
        self.model.add_system("正在中断当前轮…", "warning")
        self._invalidate()


def run_tui(
    *,
    session_holder: dict[str, Any],
    session_factory: Callable[[str], Any],
    provider_config: Any,
    project_root: Path,
    monochrome: bool = False,
) -> int:
    return AigisTui(
        session_holder=session_holder,
        session_factory=session_factory,
        provider_config=provider_config,
        project_root=project_root,
        monochrome=monochrome,
    ).run()
