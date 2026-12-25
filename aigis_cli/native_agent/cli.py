"""CLI front-end for the Aigis native agent."""

from __future__ import annotations

import argparse
import re
import shlex
import sys
import time
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aigis_cli.native_agent.commands import (  # noqa: E402
    cmd_changes_list,
    cmd_diff,
    cmd_handoff_check,
    cmd_handoff_export,
    cmd_rollback,
    cmd_sessions_list,
    cmd_sessions_show,
    cmd_trace_show,
    resolve_session_ref,
)
from aigis_cli.native_agent import tts  # noqa: E402
from aigis_cli.native_agent.events import GATE_DECISION, TOOL_CALL, TOOL_RESULT  # noqa: E402
from aigis_cli.native_agent.loop import (  # noqa: E402
    NativeAgentConfig,
    NativeAgentSession,
    TurnResult,
    parse_auto_compact_ratio_text,
    session_root_for,
)
from aigis_cli.native_agent.provider import (  # noqa: E402
    AnthropicMessagesProvider,
    ProviderConfig,
)

from aigis_cli.native_agent.terminal_ui import (  # noqa: E402
    Terminal, brief, clean, duration, error, gate_reason, is_tty, no_color,
    outcome, short_session, tool_summary, width,
)

SUBCOMMANDS = ("sessions", "trace", "handoff", "changes", "diff", "rollback")
PENDING_TTL_SECONDS = 10 * 60
_EXTERNAL_AIGIS_FLAGS = frozenset(
    {
        "-p",
        "--print",
        "--allow-writes",
        "--resume",
        "-h",
        "--help",
        "--model",
        "--base-url",
        "--project-root",
        "--max-steps",
        "--wall-timeout",
        "--locale",
        "--no-color",
        "--ui",
    }
)


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aigis",
        description="Aigis CLI · 默认只读，交互中输入 /help 查看命令。",
        epilog=(
            "常用子命令（支持 --json）\n"
            "  aigis changes [--all]   查看变更编号\n"
            "  aigis diff [编号]       查看差异，默认最近一条\n"
            "  aigis rollback [编号]   回退变更，默认最近一条\n"
            "  aigis sessions list     查看会话编号\n"
            "  aigis sessions show N   查看第 N 个会话\n"
            "  aigis trace show        查看最近轨迹\n"
            "  aigis handoff export    导出交接文件\n"
            "  aigis handoff check     核对交接文件\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--project-root",
        default=".",
        help="项目根目录，默认为当前目录。",
    )
    parser.add_argument("--no-color", action="store_true", help="关闭 ANSI 颜色和样式。")
    parser.add_argument(
        "--ui",
        choices=("auto", "tui", "plain"),
        default="auto",
        help="界面：auto 交互终端启用全屏 TUI，重定向用 plain；也可强制 tui 或 plain。",
    )
    parser.add_argument("--model", default=None, help="模型名，默认使用 ANTHROPIC_MODEL。")
    parser.add_argument(
        "--base-url",
        default=None,
        help="兼容 Anthropic 的服务地址，默认使用 ANTHROPIC_BASE_URL。",
    )
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument(
        "--context-window",
        type=int,
        default=None,
        help="覆盖模型上下文窗口 token 数；默认按模型名推断（如 [1m] / [128k]）。",
    )
    parser.add_argument(
        "--auto-compact-ratio",
        type=float,
        default=None,
        help="自动压缩上下文比例（0.1–0.95），默认 0.8。",
    )
    parser.add_argument(
        "--wall-timeout",
        type=float,
        default=1800.0,
        help="每轮最长秒数，0 表示不限。",
    )
    parser.add_argument("--timeout", type=float, default=120.0, help="HTTP 超时秒数。")
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--locale", default="zh-CN")
    parser.add_argument(
        "--resume",
        default=None,
        metavar="编号",
        help="按 sessions 编号恢复会话，latest 表示最近一次。",
    )
    parser.add_argument(
        "--allow-writes",
        action="store_true",
        help="仅授权单次运行写入（需搭配 -p）。",
    )
    parser.add_argument(
        "-p",
        "--print",
        dest="prompt",
        default=None,
        help="执行一次并退出。",
    )
    return parser


def _build_subcommand_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aigis",
        description="查看 Aigis 会话、轨迹、变更和交接文件。",
    )
    groups = parser.add_subparsers(dest="group", required=True)

    sessions = groups.add_parser("sessions", help="列出或查看会话。")
    session_actions = sessions.add_subparsers(dest="action", required=True)
    sessions_list = session_actions.add_parser("list", help="列出会话编号。")
    sessions_list.add_argument("--project-root", default=".")
    sessions_list.add_argument("--json", action="store_true", help="输出 JSON。")
    sessions_show = session_actions.add_parser("show", help="按编号查看会话。")
    sessions_show.add_argument("conversation_id", metavar="编号", help="会话编号或 latest。")
    sessions_show.add_argument("--project-root", default=".")
    sessions_show.add_argument("--json", action="store_true", help="输出 JSON。")

    trace = groups.add_parser("trace", help="查看会话轨迹。")
    trace_actions = trace.add_subparsers(dest="action", required=True)
    trace_show = trace_actions.add_parser("show", help="查看最近事件。")
    trace_show.add_argument("--project-root", default=".")
    trace_show.add_argument("--conversation-id", default=None)
    trace_show.add_argument("--limit", type=int, default=100)
    trace_show.add_argument("--json", action="store_true", help="输出 JSON。")

    handoff = groups.add_parser("handoff", help="导出或核对交接文件。")
    handoff_actions = handoff.add_subparsers(dest="action", required=True)
    handoff_export = handoff_actions.add_parser("export", help="导出交接文件。")
    handoff_export.add_argument("--project-root", default=".")
    handoff_export.add_argument("--conversation-id", default=None)
    handoff_export.add_argument("--turn", type=int, default=None)
    handoff_export.add_argument("--output", default=None)
    handoff_export.add_argument("--force", action="store_true")
    handoff_export.add_argument("--json", action="store_true", help="输出 JSON。")
    handoff_check = handoff_actions.add_parser("check", help="核对交接文件。")
    handoff_check.add_argument("--project-root", default=".")
    handoff_check.add_argument("--output", default=None)
    handoff_check.add_argument("--json", action="store_true", help="输出 JSON。")

    changes = groups.add_parser("changes", help="查看文件变更。")
    change_actions = changes.add_subparsers(dest="action", required=True)
    changes_list = change_actions.add_parser("list", help="列出变更编号。")
    changes_list.add_argument("--project-root", default=".")
    changes_list.add_argument("--conversation-id", default=None)
    changes_list.add_argument("--json", action="store_true", help="输出 JSON。")
    changes_list.add_argument("--all", action="store_true")

    diff = groups.add_parser("diff", help="查看变更差异。")
    diff.add_argument("change_id", nargs="?", default=None, metavar="编号", help="默认 latest。")
    diff.add_argument("--project-root", default=".")
    diff.add_argument("--conversation-id", default=None)
    diff.add_argument("--json", action="store_true", help="输出 JSON。")

    rollback = groups.add_parser("rollback", help="回退指定变更。")
    rollback.add_argument("change_id", nargs="?", default=None, metavar="编号", help="默认 latest。")
    rollback.add_argument("--project-root", default=".")
    rollback.add_argument("--conversation-id", default=None)
    rollback.add_argument("--force", action="store_true")
    rollback.add_argument("--json", action="store_true", help="输出 JSON。")
    for command in (
        sessions_list, sessions_show, trace_show, handoff_export, handoff_check,
        changes_list, diff, rollback,
    ):
        command.add_argument("--no-color", action="store_true", help="关闭 ANSI 颜色和样式。")
    return parser


def _run_subcommand(argv: list[str]) -> int:
    if argv and argv[0] == "changes" and (len(argv) == 1 or argv[1].startswith("-")):
        argv = [argv[0], "list", *argv[1:]]
    parser = _build_subcommand_parser()
    args = parser.parse_args(argv)
    project_root = Path(getattr(args, "project_root", ".")).expanduser().resolve()
    if not project_root.is_dir():
        error(f"找不到项目目录 {project_root.name}，请检查启动目录。")
        return 2
    if args.group == "sessions":
        if args.action == "list":
            return cmd_sessions_list(project_root, as_json=bool(args.json))
        return cmd_sessions_show(
            args.conversation_id, project_root, as_json=bool(args.json)
        )
    if args.group == "trace":
        return cmd_trace_show(
            project_root,
            args.conversation_id,
            limit=int(args.limit),
            as_json=bool(args.json),
        )
    if args.group == "handoff":
        if args.action == "export":
            return cmd_handoff_export(
                project_root,
                conversation_id=args.conversation_id,
                turn=args.turn,
                output=args.output,
                force=bool(args.force),
                as_json=bool(args.json),
            )
        return cmd_handoff_check(
            project_root,
            output=args.output,
            as_json=bool(args.json),
        )
    if args.group == "changes":
        return cmd_changes_list(
            project_root,
            conversation_id=args.conversation_id,
            as_json=bool(args.json),
            all_conversations=bool(getattr(args, "all", False)),
        )
    if args.group == "diff":
        return cmd_diff(
            args.change_id,
            project_root,
            conversation_id=args.conversation_id,
            as_json=bool(args.json),
        )
    if args.group == "rollback":
        return cmd_rollback(
            args.change_id,
            project_root,
            conversation_id=args.conversation_id,
            force=bool(args.force),
            as_json=bool(args.json),
        )
    return 2


class _ActionBlockFilter:
    """Hide ```aigis-action request-write blocks from streamed terminal text."""

    MARKER = "```aigis-action"

    def __init__(self) -> None:
        self._buffer = ""
        self._in_block = False

    def reset(self) -> None:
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


class _Printer:
    """Keep answers on stdout. All transient UI and diagnostics go to stderr."""

    def __init__(self) -> None:
        self._filter = _ActionBlockFilter()
        self._text_started = False
        self._newline = False
        self._waiting = False
        self._call: dict[str, Any] = {}
        self._gate: dict[str, Any] = {}

    def begin_turn(self) -> None:
        self._filter.reset()
        self._text_started = False
        self._call = {}
        self._gate = {}
        ui = Terminal(sys.stderr)
        if ui.tty and is_tty(sys.stdout):
            self._waiting = True
            print(ui.paint("  · 等待模型响应…", "dim"), end="", file=sys.stderr, flush=True)

    def _clear_wait(self) -> None:
        if self._waiting:
            print("\r" + " " * 20 + "\r", end="", file=sys.stderr, flush=True)
            self._waiting = False

    def _write(self, visible: str) -> None:
        if not visible:
            return
        self._clear_wait()
        if not self._text_started and is_tty(sys.stdout) and is_tty(sys.stderr):
            Terminal(sys.stderr).title("Aigis")
        self._text_started = True
        self._newline = visible.endswith("\n")
        sys.stdout.write(clean(visible))
        sys.stdout.flush()

    def on_text(self, chunk: str) -> None:
        self._write(self._filter.feed(chunk))

    def end_text(self) -> None:
        self._clear_wait()
        self._write(self._filter.flush())
        if self._text_started and not self._newline:
            print(flush=True)
        self._text_started = False

    def on_tool_call(self, event: dict[str, Any]) -> None:
        if event.get("type") != TOOL_CALL:
            return
        self.end_text()
        self._call = event.get("data") or {}
        self._gate = {}

    def on_gate_decision(self, event: dict[str, Any]) -> None:
        if event.get("type") != GATE_DECISION:
            return
        self.end_text()
        self._gate = data = event.get("data") or {}
        call = self._call or {"tool_name": data.get("tool")}
        label = tool_summary(call, data.get("target") or "")
        ui = Terminal(sys.stderr)
        if data.get("decision") == "allow":
            ui.line("  " + ui.paint("› " + label, "accent") + ui.paint("  · 门禁放行", "dim"))
        else:
            code = brief(data.get("aigisCode") or "", 40)
            reason = gate_reason(data)
            ui.notice(f"{label}  · 门禁拒绝" + (f"  {code}" if code else ""), "error")
            if reason:
                ui.line(ui.paint("  └ " + reason, "error"))

    def on_tool_result(self, event: dict[str, Any]) -> None:
        if event.get("type") != TOOL_RESULT:
            return
        self.end_text()
        data = event.get("data") or {}
        ui = Terminal(sys.stderr)
        failed = data.get("is_error")
        denied = bool(self._gate and self._gate.get("decision") != "allow")
        label = "已拒绝" if denied else "失败" if failed else "完成"
        if not self._gate:
            label = tool_summary(self._call or data) + "  · " + label
        elapsed = duration(data.get("duration_ms") or 0)
        if failed and not denied:
            kind = brief(data.get("error_type") or "", 36)
            detail = self._call.get("validation_error") or data.get("content") or ""
            if data.get("tool_name") == "Bash" and data.get("returncode") is not None:
                kind = f"退出码 {data['returncode']}  {kind}"
                if "stderr:\n" in detail:
                    detail = detail.split("stderr:\n", 1)[1]
                elif detail.startswith("stdout:\n"):
                    detail = ""
            label += f"  {kind}  {brief(detail, 128)}".rstrip()
        style = "error" if failed or denied else "ok"
        icon = "✗" if failed or denied else "✓"
        ui.line("    " + ui.paint(f"{icon} {label}", style) + ui.paint("  · " + elapsed, "dim"))
        self._call = {}
        self._gate = {}


def _show_request(ui: Terminal, result: TurnResult, interactive: bool) -> None:
    denials = [d for d in result.permission_denials if isinstance(d, dict)]
    reason = result.write_request_reason or next(
        (gate_reason(d) for d in denials if d.get("reason")), "需要写入权限才能继续。"
    )
    title = "写入待批准" if interactive else "写入未授权"
    ui.line(ui.paint(f"╭─ ! {title}  ·  当前只读", "warn"))
    ui.line("│  原因  " + brief(reason, 160))
    for item in denials:
        tool = brief(item.get("tool_name") or "未知工具", 24)
        target = brief(item.get("target") or "", 88)
        ui.line("│  拒绝  " + ui.paint(f"{tool} {target}".rstrip(), "error"))
    if interactive:
        ui.line("│  " + ui.paint("/yes", "warn") + "  继续，仅授权下一轮写入")
        ui.line("╰─ " + ui.paint("/no", "bold") + "   取消请求，保持只读")
    else:
        ui.line("╰─ 单次运行已结束。可在交互模式中重新提出需求。")


def _run_prompt(
    session: NativeAgentSession,
    printer: _Printer,
    prompt: str,
    *,
    allow_writes: bool = False,
    interactive: bool = True,
) -> tuple[int, TurnResult]:
    project_root = getattr(session, "project_root", None)
    if project_root is not None:
        try:
            state = session.status() or {}
            writable = (
                bool(allow_writes) or state.get("access_mode") == "writable"
            )
            tts.announce_turn_started(project_root, writable=writable)
        except Exception:  # noqa: BLE001 - TTS must never affect the turn
            pass
    printer.begin_turn()
    try:
        result = session.run_turn(
            prompt,
            allow_writes=allow_writes,
            on_text=printer.on_text,
            on_tool_call=printer.on_tool_call,
            on_tool_result=printer.on_tool_result,
            on_gate_decision=printer.on_gate_decision,
        )
    finally:
        printer.end_text()
        if project_root is not None:
            try:
                tts.announce_turn_done(project_root)
            except Exception:  # noqa: BLE001
                pass
    ui = Terminal(sys.stderr)
    usage = result.usage_totals
    tokens = f"token 入 {usage.get('input_tokens', 0)} / 出 {usage.get('output_tokens', 0)}"
    style = "ok" if result.exit_reason == "completed" else "error"
    head = f"第 {result.turn_index} 轮  {outcome(result.exit_reason)}"
    stats = f"  ·  {result.steps} 步  ·  工具 {result.tool_calls}"
    denied = f"  ·  拒绝 {result.denials}"
    usage_line = f"{duration(result.duration_ms)}  ·  {tokens}"
    sep = "  ·  " if width(head + stats + denied + "  ·  " + usage_line) <= ui.columns else "\n  "
    ui.line(
        ui.paint(head, style) + ui.paint(stats, "dim")
        + ui.paint(denied, "error" if result.denials else "dim")
        + ui.paint(sep + usage_line, "dim")
    )
    if result.error:
        error(result.error)
    if result.write_request:
        _show_request(ui, result, interactive)
    return (0 if result.exit_reason == "completed" else 1), result


def _parse_repl_handoff(parts: list[str]) -> tuple[int, str, dict[str, Any]]:
    """Parse ``/handoff ...`` using simple human defaults (export current)."""
    action = "export"
    rest = list(parts[1:])
    if rest and rest[0] in ("export", "check"):
        action = rest[0]
        rest = rest[1:]
    options: dict[str, Any] = {
        "turn": None,
        "output": None,
        "force": False,
        "json": False,
    }
    index = 0
    while index < len(rest):
        token = rest[index]
        if token == "--json":
            options["json"] = True
            index += 1
        elif token == "--force" and action == "export":
            options["force"] = True
            index += 1
        elif token in ("--turn", "--output"):
            if index + 1 >= len(rest):
                error(f"/handoff 缺少 {token} 的值。")
                return 2, action, {}
            value = rest[index + 1]
            if token == "--turn":
                try:
                    options["turn"] = int(value)
                except ValueError:
                    error("/handoff 的轮次须为整数。")
                    return 2, action, {}
            else:
                options["output"] = value
            index += 2
        else:
            error(f"/handoff 不支持 {token}，输入 /handoff 导出或 /handoff check 核对。")
            return 2, action, {}
    return 0, action, options


def _is_external_aigis_command(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    parts = stripped.split(None, 1)
    first = parts[0].strip("\"'").replace("\\", "/").lower()
    if not (
        first in ("aigis", "aigis.cmd")
        or re.fullmatch(r"(?:\./|/)?aigis(?:\.cmd)?", first)
    ):
        return False
    if len(parts) == 1:
        return True
    rest = parts[1].strip()
    try:
        tokens = shlex.split(rest)
    except ValueError:
        tokens = rest.split()
    if not tokens:
        return True
    head = tokens[0].lower()
    return head in _EXTERNAL_AIGIS_FLAGS or head in SUBCOMMANDS


def _build_write_pending(result: TurnResult) -> dict[str, Any]:
    denials = [
        item for item in (result.permission_denials or []) if isinstance(item, dict)
    ]
    denied_tools = sorted(
        {
            str(item.get("tool_name") or "")
            for item in denials
            if item.get("tool_name")
        }
    )
    targets = sorted(
        {str(item.get("target") or "") for item in denials if item.get("target")}
    )
    now = time.time()
    return {
        "pending_id": uuid.uuid4().hex[:12],
        "created_at": now,
        "expires_at": now + PENDING_TTL_SECONDS,
        "turn_index": result.turn_index,
        "reason": result.write_request_reason or "",
        "denied_tools": denied_tools,
        "targets": targets,
        "source": "tool_denied" if denied_tools else "request_write_block",
    }


def _approval_audit_data(
    pending: dict[str, Any],
    *,
    approved: bool,
    note: str = "",
) -> dict[str, Any]:
    data: dict[str, Any] = {
        "pending_id": pending.get("pending_id"),
        "approved": bool(approved),
        "approved_by": "user" if approved else None,
        "requested_turn_index": pending.get("turn_index"),
        "denied_tools": list(pending.get("denied_tools") or []),
        "targets": list(pending.get("targets") or []),
        "reason": pending.get("reason") or "",
        "source": pending.get("source"),
        "scope": "turn",
    }
    if note:
        data["note"] = note
    return data


def _show_help(ui: Terminal) -> None:
    ui.title("命令速览  ·  直接输入需求，默认只读")
    ui.table([
        ("分组", "命令", "用途"),
        ("授权", "/yes  ·  /no", "仅授权下一轮写入  /  保持只读"),
        ("变更", "/changes [--all]", "查看当前或所有会话的变更编号"),
        ("", "/diff [编号]", "查看差异"),
        ("", "/rollback [编号]", "回退变更，建议先查看差异"),
        ("会话", "/sessions", "列出会话编号"),
        ("", "/resume [编号]", "恢复会话"),
        ("检查", "/status", "查看模式、上下文、语音和待确认请求"),
        ("", "/compact [比例]", "查看上下文或设置自动压缩比例（如 80%）"),
        ("语音", "/tts-on  ·  /tts-off", "开关语音播报（默认关闭；GUI 内优先 GUI 播报）"),
        ("", "/tts-test  ·  /tts-status", "试听 / 查看音色、语速、音调与播报通道"),
        ("", "/tts-voice <名字>", "切换音色（xiaoxiao / yunxi / yunyang / yunjian / xiaoyi）"),
        ("", "/tts-rate <±N%>", "语速，例如 -10%"),
        ("", "/tts-pitch <±NHz>", "音调，例如 +20Hz"),
        ("", "/trace [编号]", "查看当前或指定会话的轨迹"),
        ("交接", "/handoff", "导出当前会话"),
        ("", "/handoff check", "核对交接文件"),
        ("退出", "/quit  ·  /exit", "结束对话"),
    ])
    ui.notice("变更和恢复会话可省略编号，或用 latest 选择最近一条。")


def _show_status(ui: Terminal, session: NativeAgentSession, model: str, pending: dict | None) -> None:
    state = session.status() or {}
    access = "可写" if state.get("access_mode") == "writable" else "只读"
    ui.title(f"当前状态  ·  {short_session(session.session_id)}  ·  第 {state.get('turn_index', 0)} 轮")
    ui.line(f"  项目  {brief(session.project_root.name, 40)}  ·  模型  {brief(model, 48)}")
    request = "没有待确认请求"
    if pending is not None:
        request = (
            "写入请求已过期" if time.time() >= float(pending.get("expires_at") or 0)
            else "写入待确认（/yes 或 /no）"
        )
    ui.line(f"  权限  {access}  ·  " + ui.paint(request, "warn" if pending else "dim"))
    try:
        stats = session.context_stats()
        limit = stats.get("auto_compact_limit", 0)
        ratio = int(round(float(stats.get("auto_compact_ratio", 0)) * 100))
        compacted = " · 已压缩" if stats.get("context_compacted") else ""
        ui.line(
            f"  上下文  {stats.get('context_tokens_est', 0)} / 自动压缩 {limit} tokens（{ratio}%）{compacted}"
        )
    except Exception:  # noqa: BLE001
        pass
    try:
        tts_cfg = tts.load_config(tts.state_dir_for(session.project_root))
        tts_state = "开启" if tts_cfg.get("enabled") else "关闭（默认）"
        channel = "Aigis GUI 优先" if tts.gui_priority_active() else "CLI TTS"
        ui.line(f"  语音  播报{tts_state} · 通道 {channel}")
    except Exception:  # noqa: BLE001
        pass


def _run_repl(
    session_holder: dict[str, NativeAgentSession],
    printer: _Printer,
    provider_config: ProviderConfig,
    session_factory,
) -> int:
    session = session_holder["session"]
    ui = Terminal(sys.stderr)
    pending_write: dict[str, Any] | None = None
    while True:
        try:
            prompt = ""
            if is_tty(sys.stdin) and is_tty(sys.stdout):
                prompt = Terminal(sys.stdout).paint("aigis❯ ", "title")
            line = input(prompt)
        except EOFError:
            print("", file=sys.stderr)
            return 0
        except KeyboardInterrupt:
            print("\n已退出。", file=sys.stderr)
            return 130
        text = line.strip()
        if not text:
            continue
        if text in ("/quit", "/exit"):
            return 0
        if text == "/help":
            _show_help(ui)
            continue
        if text == "/status":
            _show_status(ui, session, provider_config.model, pending_write)
            continue
        if text == "/compact" or text.startswith("/compact "):
            arg = text.split(maxsplit=1)[1].strip() if len(text.split(maxsplit=1)) > 1 else ""
            if not arg:
                _show_status(ui, session, provider_config.model, pending_write)
                continue
            try:
                ratio = parse_auto_compact_ratio_text(arg)
                stats = session.set_auto_compact_ratio(ratio)
            except ValueError as exc:
                error(f"/compact: {exc}")
                continue
            ui.notice(
                "自动压缩比例已设为 "
                f"{int(round(ratio * 100))}% · 上限 {stats.get('auto_compact_limit', 0)} tokens",
                "ok",
            )
            continue
        head = text.split(None, 1)[0].lower()
        if head in tts.TTS_COMMANDS:
            arg = text[len(head):].strip()
            message, level = tts.handle_command(session.project_root, head, arg)
            style = {"info": "ok", "warning": "warn", "error": "error"}.get(
                level, "dim"
            )
            ui.notice(message, style)
            continue
        if text == "/sessions":
            cmd_sessions_list(session.project_root)
            continue
        if text == "/resume" or text.startswith("/resume "):
            parts = text.split(maxsplit=1)
            ref = parts[1].strip() if len(parts) > 1 else ""
            try:
                target = resolve_session_ref(session.project_root, ref or "last")
            except ValueError as exc:
                error(f"/resume: {exc}")
                continue
            trajectory = (
                session_root_for(session.project_root, target) / "trajectory.jsonl"
            )
            if not trajectory.is_file():
                error("找不到可恢复的会话，用 /sessions 查看编号。")
                continue
            if target == session.session_id:
                ui.notice("已在该会话中。")
                continue
            try:
                new_session = session_factory(target)
            except Exception as exc:  # noqa: BLE001
                error(f"/resume: {type(exc).__name__}: {exc}")
                continue
            old = session
            session = new_session
            session_holder["session"] = new_session
            old.close()
            pending_write = None
            ui.notice(f"已切换到会话 {short_session(target)} · 只读", "ok")
            continue
        if text == "/trace" or text.startswith("/trace "):
            parts = text.split()
            conversation_id = parts[1] if len(parts) > 1 else session.session_id
            cmd_trace_show(session.project_root, conversation_id, limit=50)
            continue
        if text == "/handoff" or text.startswith("/handoff "):
            try:
                tokens = shlex.split(text)
            except ValueError as exc:
                error(f"/handoff: {exc}")
                continue
            code, action, options = _parse_repl_handoff(tokens)
            if code != 0:
                continue
            if action == "export":
                cmd_handoff_export(
                    session.project_root,
                    conversation_id=session.session_id,
                    turn=options.get("turn"),
                    output=options.get("output"),
                    force=bool(options.get("force")),
                    as_json=bool(options.get("json")),
                )
            else:
                cmd_handoff_check(
                    session.project_root,
                    output=options.get("output"),
                    as_json=bool(options.get("json")),
                )
            continue
        if text in ("/yes", "/continue-writes"):
            if pending_write is None:
                error(f"{text}: 当前没有待确认的写入请求。")
                continue
            if time.time() >= float(pending_write.get("expires_at") or 0):
                try:
                    session.record_event(
                        "write_approval",
                        _approval_audit_data(
                            pending_write,
                            approved=False,
                            note="expired",
                        ),
                    )
                except Exception:  # noqa: BLE001 - audit event must not break REPL
                    pass
                pending_write = None
                ui.notice("写入请求已过期，保持只读。请重新发起请求。", "warn")
                continue
            try:
                session.record_event(
                    "write_approval",
                    _approval_audit_data(pending_write, approved=True),
                )
            except Exception:  # noqa: BLE001
                pass
            pending_write = None
            ui.notice("已批准，仅授权下一轮写入。", "ok")
            _code, result = _run_prompt(session, printer, "继续", allow_writes=True)
            pending_write = _build_write_pending(result) if result.write_request else None
            continue
        if text == "/no":
            if pending_write is not None:
                try:
                    session.record_event(
                        "write_approval",
                        _approval_audit_data(
                            pending_write,
                            approved=False,
                            note="rejected",
                        ),
                    )
                except Exception:  # noqa: BLE001
                    pass
                pending_write = None
                ui.notice("已取消待写入请求，保持只读。", "ok")
            else:
                ui.notice("保持只读。")
            continue
        if text == "/changes" or text.startswith("/changes "):
            parts = text.split()
            cmd_changes_list(
                session.project_root,
                conversation_id=session.session_id,
                as_json="--json" in parts[1:],
                all_conversations=("--all" in parts[1:] or "all" in parts[1:]),
            )
            continue
        if text == "/diff" or text.startswith("/diff "):
            args = text.split()[1:]
            as_json = "--json" in args
            refs = [token for token in args if token != "--json"]
            if len(refs) > 1:
                error("用法：/diff [编号]，用 /changes 查看编号。")
                continue
            cmd_diff(
                refs[0] if refs else None,
                session.project_root,
                conversation_id=session.session_id,
                as_json=as_json,
            )
            continue
        if text == "/rollback" or text.startswith("/rollback "):
            args = text.split()[1:]
            force = "--force" in args
            as_json = "--json" in args
            refs = [token for token in args if token not in ("--force", "--json")]
            if len(refs) > 1:
                error("用法：/rollback [编号]，用 /changes 查看编号。")
                continue
            cmd_rollback(
                refs[0] if refs else None,
                session.project_root,
                conversation_id=session.session_id,
                force=force,
                as_json=as_json,
            )
            continue
        if _is_external_aigis_command(text):
            ui.notice("这是外部启动命令。请先 /quit 再在终端运行。批准待处理请求请用 /yes。", "warn")
            continue
        if pending_write is not None:
            try:
                session.record_event(
                    "write_approval",
                    _approval_audit_data(
                        pending_write,
                        approved=False,
                        note="superseded_by_new_user_message",
                    ),
                )
            except Exception:  # noqa: BLE001
                pass
            pending_write = None
            ui.notice("新消息已取消上次写入请求，本轮只读。")
        _code, result = _run_prompt(session, printer, text, allow_writes=False)
        pending_write = _build_write_pending(result) if result.write_request else None


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    raw_args = list(sys.argv[1:] if argv is None else argv)
    disabled = "--no-color" in raw_args or "--json" in raw_args
    token = no_color.set(disabled)
    try:
        if raw_args[:1] == ["--no-color"] and len(raw_args) > 1 and raw_args[1] in SUBCOMMANDS:
            raw_args = raw_args[1:]
        if raw_args and raw_args[0] in SUBCOMMANDS:
            return _run_subcommand(raw_args)
        return _run_agent(raw_args)
    finally:
        no_color.reset(token)


def _run_agent(raw_args: list[str]) -> int:
    parser = _build_parser()
    args = parser.parse_args(raw_args)
    project_root = Path(args.project_root).expanduser().resolve()
    if not project_root.is_dir():
        error(f"找不到项目目录 {project_root.name}，请检查启动目录。")
        return 2
    if args.prompt is not None and not args.prompt.strip():
        error("请输入需求。")
        return 2
    if args.allow_writes and args.prompt is None:
        error("--allow-writes 需搭配 -p。交互模式下，收到写入请求后输入 /yes。")
        return 2
    if args.ui == "tui" and args.prompt is not None:
        error("全屏 TUI 仅用于交互模式，不能搭配 -p。")
        return 2
    if args.ui == "tui" and not (is_tty(sys.stdin) and is_tty(sys.stdout)):
        error("全屏 TUI 需要交互式终端；重定向或管道请使用 --ui plain。")
        return 2
    use_tui = (
        args.prompt is None
        and args.ui != "plain"
        and is_tty(sys.stdin)
        and is_tty(sys.stdout)
    )
    try:
        provider_config = ProviderConfig.from_env(
            model=args.model,
            base_url=args.base_url,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            max_retries=args.max_retries,
        )
    except ValueError as exc:
        error(f"请检查模型服务配置：{exc}")
        return 2

    session_id = (args.resume or "").strip()
    if session_id:
        try:
            session_id = resolve_session_ref(project_root, session_id)
        except ValueError as exc:
            error(f"无法恢复会话：{exc}")
            return 2
        trajectory = session_root_for(project_root, session_id) / "trajectory.jsonl"
        if not trajectory.is_file():
            error("找不到会话，请用 aigis sessions list 查看编号。")
            return 2

    def session_factory(sid: str) -> NativeAgentSession:
        config = NativeAgentConfig(
            project_root=project_root,
            session_id=sid,
            model=provider_config.model,
            locale=args.locale,
            max_steps=max(1, int(args.max_steps)),
            wall_timeout_seconds=max(0.0, float(args.wall_timeout)),
            provider_profile_id=provider_config.provider_profile_id,
            context_window=(
                int(args.context_window)
                if args.context_window is not None
                else 200_000
            ),
            auto_compact_ratio=(
                float(args.auto_compact_ratio)
                if args.auto_compact_ratio is not None
                else 0.8
            ),
            context_window_explicit=args.context_window is not None,
            auto_compact_ratio_explicit=args.auto_compact_ratio is not None,
        )
        return NativeAgentSession(
            config=config,
            provider=AnthropicMessagesProvider(provider_config),
        )

    try:
        session = session_factory(session_id)
    except Exception as exc:  # noqa: BLE001 - CLI should show a readable error
        error(f"无法启动会话： {type(exc).__name__}: {exc}")
        return 2

    holder = {"session": session}
    try:
        if use_tui:
            try:
                from aigis_cli.native_agent.tui import run_tui

                return run_tui(
                    session_holder=holder,
                    session_factory=session_factory,
                    provider_config=provider_config,
                    project_root=project_root,
                    monochrome=bool(args.no_color),
                )
            except Exception as exc:  # noqa: BLE001 - fall back for auto mode
                if args.ui == "tui":
                    error(f"无法启动全屏 TUI：{type(exc).__name__}: {exc}")
                    return 2
                error(
                    "全屏 TUI 启动失败，已切换普通模式："
                    f"{type(exc).__name__}: {exc}"
                )
        state = session.status() or {}
        turn_index = state.get("turn_index")
        turn_text = (
            f"第 {turn_index} 轮"
            if isinstance(turn_index, int) and turn_index > 0
            else "尚未开始"
        )
        writable = bool(args.allow_writes) or state.get("access_mode") == "writable"
        mode = "可写" if writable else "只读"
        ui = Terminal(sys.stderr)
        hint = "  ·  /help 查看命令" if args.prompt is None else ""
        ui.title(f"Aigis  ·  {brief(str(project_root), 96)}")
        ui.line(
            f"  {brief(provider_config.model, 36)}  ·  {turn_text}  ·  "
            + ui.paint(mode, "warn" if writable else "ok")
            + ui.paint(hint, "dim")
        )
        printer = _Printer()
        if args.prompt is not None:
            code, _result = _run_prompt(
                session,
                printer,
                args.prompt,
                allow_writes=bool(args.allow_writes),
                interactive=False,
            )
            return code
        return _run_repl(holder, printer, provider_config, session_factory)
    finally:
        holder["session"].close()


if __name__ == "__main__":
    raise SystemExit(main())
