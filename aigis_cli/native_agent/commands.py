"""Terminal commands for inspecting Aigis ledgers and handoff artifacts."""

from __future__ import annotations

import difflib
import json
import sys
from pathlib import Path
from typing import Any

from aigis_cli.handoff import (
    HandoffError,
    HandoffTargetExistsError,
    check_handoff,
    export_handoff,
)
from aigis_cli.native_agent.capture import CaptureError, RevertConflictError, revert_change
from aigis_cli.native_agent.ledger import (
    list_conversations,
    load_events,
    read_conversation_meta,
    session_state_root,
    state_db_path,
)
from aigis_cli.native_agent.terminal_ui import (
    Terminal, brief, duration, error, gate_reason, outcome, short_session, tool_summary,
)
from aigis_cli.store import ConversationStore

TRACE_EVENT_TYPES = frozenset(
    {
        "session_created",
        "user_message",
        "turn_started",
        "turn_ended",
        "turn_cancelled",
        "assistant_message",
        "llm_failed",
        "tool_call",
        "gate_decision",
        "tool_result",
        "error",
        "file_changed",
        "write_request",
        "write_approval",
    }
)


def _project_root(value: str | Path | None) -> Path:
    return Path(value or ".").expanduser().resolve()


def _print_json(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2))


def _latest_seq(project_root: Path, conversation_id: str) -> int:
    _, events = load_events(project_root, conversation_id, limit=1)
    return int(events[-1].get("seq") or 0) if events else 0


def resolve_session_ref(project_root: str | Path | None, ref: str | None) -> str:
    """Resolve ``last``/1-based index/short prefix/raw id to a session id."""
    root = _project_root(project_root)
    conversations = list_conversations(root)
    text = "" if ref is None else str(ref).strip()
    if text in ("", "last", "latest"):
        if not conversations:
            raise ValueError("当前项目还没有会话。")
        return str(conversations[0]["conversation_id"])
    if text.isdigit():
        index = int(text)
        if 1 <= index <= len(conversations):
            return str(conversations[index - 1]["conversation_id"])
        raise ValueError(f"会话编号超出范围，请选择 1 到 {len(conversations)}。")
    matches = [
        str(item.get("conversation_id") or "")
        for item in conversations
        if str(item.get("conversation_id") or "").startswith(text)
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError("匹配到多个会话，请按会话列表中的编号选择。")
    return text


def cmd_sessions_list(project_root: str | Path | None = None, *, as_json: bool = False) -> int:
    root = _project_root(project_root)
    conversations = list_conversations(root)
    if as_json:
        _print_json(conversations)
        return 0
    if not conversations:
        print("当前项目还没有会话。输入 aigis 开始对话。")
        return 0
    ui = Terminal(sys.stdout)
    ui.title(f"会话  ·  {len(conversations)} 条")
    rows = [("编号", "来源", "消息", "最近更新", "标题")]
    for index, item in enumerate(conversations, start=1):
        updated = str(item.get("updated_at") or "")[:16].replace("T", " ")
        rows.append((
            f"{index}.", brief(item.get("backend") or "external", 14),
            str(int(item.get("message_count") or 0)), brief(updated) or "—",
            brief(item.get("title") or "", 32) or "未命名会话",
        ))
    ui.table(rows)
    ui.notice("交互中用 /resume 编号 恢复会话，/trace 编号 查看轨迹。")
    return 0


def cmd_sessions_show(
    conversation_ref: str,
    project_root: str | Path | None = None,
    *,
    as_json: bool = False,
) -> int:
    root = _project_root(project_root)
    try:
        conversation_id = resolve_session_ref(root, conversation_ref)
    except ValueError:
        conversation_id = conversation_ref
    conversation, _ = load_events(root, conversation_id, limit=1)
    if conversation is None:
        error("找不到该会话，请用 /sessions 查看编号。")
        return 2
    conv_id = str(conversation.get("id") or conversation_id)
    meta = read_conversation_meta(root, conv_id) or {}
    state_root = root / ".aigis" / "conversations" / conv_id
    db_backend = str(conversation.get("backend") or "claude-code")
    meta_backend = str(meta.get("backend") or "")
    backend = "native" if (meta_backend == "native" or db_backend == "native") else (meta_backend or db_backend or "external")
    payload = {
        "id": conv_id,
        "title": conversation.get("title"),
        "created_at": conversation.get("created_at"),
        "updated_at": conversation.get("updated_at"),
        "message_count": conversation.get("message_count"),
        "backend": backend,
        "model": meta.get("model"),
        "state_root": str(state_root),
        "trajectory": str(state_root / "trajectory.jsonl"),
        "latest_seq": _latest_seq(root, conv_id),
        "database": str(state_db_path(root)),
    }
    if as_json:
        _print_json(payload)
        return 0
    ui = Terminal(sys.stdout)
    ui.title(f"会话 {short_session(conv_id)}  ·  {brief(payload['title'] or '未命名会话', 48)}")
    ui.line(f"  来源  {brief(backend)}  ·  模型  {brief(payload['model'] or '—')}")
    ui.line(f"  消息  {payload['message_count']} 条  ·  最新事件  #{payload['latest_seq']}")
    ui.notice(f"创建于 {brief(payload['created_at'])}  ·  更新于 {brief(payload['updated_at'])}")
    return 0


def _summarize_event(event: dict[str, Any]) -> str:
    kind = event.get("type")
    data = event.get("data") if isinstance(event.get("data"), dict) else {}
    if kind == "user_message":
        return f"用户  {data.get('text') or ''}"
    if kind == "assistant_message":
        text = " ".join(
            str(block.get("text") or "") for block in data.get("content") or []
            if isinstance(block, dict) and block.get("type") == "text"
        )
        return f"Aigis  {text or '发起工具调用'}"
    if kind == "tool_call":
        return f"工具  {tool_summary(data)}"
    if kind == "tool_result":
        status = "失败" if data.get("is_error") else "完成"
        reason = data.get("error_type") or ""
        return f"{data.get('tool_name')} {status}  ·  {duration(data.get('duration_ms') or 0)}  {reason}"
    if kind == "gate_decision":
        decision = "放行" if data.get("decision") == "allow" else "拒绝"
        reason = gate_reason(data) if decision == "拒绝" else ""
        return f"门禁{decision} {data.get('tool')}  {data.get('target') or ''}  {reason}"
    if kind in ("turn_started", "turn_ended"):
        state = data.get("state") or {}
        result = data.get("result") or {}
        turn = result.get("turn_index", state.get("turn_index", "—"))
        if kind == "turn_started":
            access = "可写" if state.get("access_mode") == "writable" else "只读"
            return f"第 {turn} 轮开始  ·  {access}"
        return (
            f"第 {turn} 轮{outcome(result.get('exit_reason', ''))}  ·  {result.get('steps', 0)} 步"
            f"  ·  工具 {result.get('tool_calls', 0)}  ·  拒绝 {result.get('denials', 0)}"
        )
    if kind == "turn_cancelled":
        return f"已取消  {data.get('reason') or ''}"
    if kind in ("llm_failed", "error"):
        return f"错误  {data.get('error_type') or data.get('code') or ''}  {data.get('message') or ''}"
    if kind == "session_created":
        return f"新会话  {data.get('backend') or ''}  {data.get('model') or ''}"
    if kind == "file_changed":
        change = data.get("change") or {}
        return f"变更  {change.get('path')}  +{change.get('added')} -{change.get('removed')}"
    if kind == "write_request":
        return "请求写入  " + (data.get("reason") or " / ".join(data.get("denied_tools") or []))
    if kind == "write_approval":
        status = "已批准下一轮写入" if data.get("approved") else {
            "expired": "写入请求已过期", "superseded_by_new_user_message": "新消息已替代写入请求",
        }.get(data.get("note"), "已取消写入")
        return status + "  " + " / ".join(data.get("targets") or [])
    return str(kind)


def cmd_trace_show(
    project_root: str | Path | None = None,
    conversation_id: str | None = None,
    *,
    limit: int = 100,
    as_json: bool = False,
) -> int:
    root = _project_root(project_root)
    if not state_db_path(root).is_file():
        error("当前项目还没有会话记录。输入 aigis 开始对话。")
        return 2
    if conversation_id:
        try:
            conversation_id = resolve_session_ref(root, conversation_id)
        except ValueError:
            pass
    conversation, events = load_events(root, conversation_id, limit=max(1, int(limit)))
    if conversation is None:
        if conversation_id:
            error("找不到该会话，请用 /sessions 查看编号。")
        else:
            error("当前项目还没有会话。")
        return 2
    selected = [
        event for event in events if str(event.get("type") or "") in TRACE_EVENT_TYPES
    ]
    if as_json:
        _print_json(selected)
        return 0
    if not selected:
        print("当前会话还没有可展示的轨迹。")
        return 0
    ui = Terminal(sys.stdout)
    ui.title(f"最近轨迹  ·  {len(selected)} 条")
    for event in selected:
        data = event.get("data") or {}
        failed = (event["type"] in ("error", "llm_failed") or data.get("is_error")
                  or data.get("decision") == "deny")
        seq = ui.paint(f"#{event.get('seq', '—')!s:>4}", "dim")
        detail = brief(_summarize_event(event), 100)
        ui.line(f"  {seq}  " + (ui.paint(detail, "error") if failed else detail))
    return 0


def cmd_handoff_export(
    project_root: str | Path | None = None,
    *,
    conversation_id: str | None = None,
    turn: int | None = None,
    output: str | Path | None = None,
    force: bool = False,
    as_json: bool = False,
) -> int:
    root = _project_root(project_root)
    if conversation_id:
        try:
            conversation_id = resolve_session_ref(root, conversation_id)
        except ValueError:
            pass
    try:
        result = export_handoff(
            root,
            conversation_id=conversation_id,
            turn=turn,
            output=output,
            force=force,
        )
    except HandoffError as exc:
        error(f"交接失败 · {exc}")
        if isinstance(exc, HandoffTargetExistsError) and not force:
            Terminal(sys.stderr).notice("交接目录中已有文件。请先核对内容，确认覆盖可用 --force。", "warn")
        return 2
    except Exception as exc:  # noqa: BLE001 - CLI should show a short error
        error(f"交接失败 · {exc}")
        return 1
    if as_json:
        _print_json(result)
    else:
        files = result.get("files") or []
        output = Path(str(result.get("output") or ""))
        try:
            display = output.resolve().relative_to(root).as_posix()
        except (OSError, ValueError):
            display = str(output)
        Terminal(sys.stdout).notice(
            f"已导出交接文件  ·  {brief(display, 48)}  ·  第 {result.get('focus_turn')} 轮  ·  {len(files)} 个文件",
            "ok",
        )
    return 0


def cmd_handoff_check(
    project_root: str | Path | None = None,
    *,
    output: str | Path | None = None,
    as_json: bool = False,
) -> int:
    root = _project_root(project_root)
    try:
        checked = check_handoff(root, output=output)
    except HandoffError as exc:
        error(f"交接失败 · {exc}")
        return 2
    except Exception as exc:  # noqa: BLE001
        error(f"交接失败 · {exc}")
        return 1
    status = str(checked.get("status") or "")
    if as_json:
        _print_json(checked)
    else:
        files = checked.get("files_checked", 0)
        reasons = checked.get("reasons") or []
        reason_text = ""
        if reasons:
            reason_text = "原因 " + ",".join(
                str(reason.get("code") if isinstance(reason, dict) else reason)
                for reason in reasons[:5]
            )
        output = Path(str(checked.get("output") or ""))
        try:
            display = output.resolve().relative_to(root).as_posix()
        except (OSError, ValueError):
            display = str(output)
        label = {
            "current": "交接文件已是最新", "stale": "交接文件已过期，请重新导出",
            "missing": "尚未导出交接文件", "invalid": "交接文件无效，请核对后重新导出",
        }.get(status, "交接文件未通过核对")
        turn = checked.get("latest_turn")
        turn_text = f"  ·  第 {turn} 轮" if turn is not None else ""
        Terminal(sys.stdout).notice(
            f"{label}  ·  {brief(display, 48)}{turn_text}  ·  {files} 个文件"
            + ("  ·  " + brief(reason_text) if reason_text else ""),
            "ok" if status == "current" else "warn",
        )
    if status == "current":
        return 0
    if status == "stale":
        return 3
    return 2


def _conversation_id_for(
    store: ConversationStore,
    conversation_id: str | None,
) -> str | None:
    if conversation_id:
        conversation = store.get_conversation(conversation_id)
        return str(conversation["id"]) if conversation else None
    conversations = store.list_conversations()
    return str(conversations[0]["id"]) if conversations else None


def _print_change_line(
    ui: Terminal,
    index: int,
    change: dict[str, Any],
    ref_by_id: dict[str, int],
    *,
    indent: str = "  ",
) -> None:
    can_revert = "可回退" if change.get("can_revert") else "不可回退"
    target_id = str(change.get("reverts_change_id") or "")
    revert_of = (
        f"  回退自 #{ref_by_id[target_id]}"
        if target_id and target_id in ref_by_id
        else ""
    )
    turn = change.get("turn_index")
    turn_text = f"第 {turn} 轮" if turn is not None else "人工修改"
    tool = ui.paint(f"{index}. {brief(change.get('tool'), 20)}", "accent")
    path = brief(change.get("path") or "—", 56)
    status = ui.paint(can_revert, "ok" if change.get("can_revert") else "dim")
    ui.line(f"{indent}{tool}  {path}  {ui.counts(change)}  {turn_text}  {status}{revert_of}")


def _resolve_change_ref(
    store: ConversationStore,
    change_ref: str | None,
    conversation_id: str | None = None,
    *,
    action: str = "查看",
) -> tuple[str | None, dict[str, Any] | None, str, int]:
    """Resolve 1-based index / latest / id or unique prefix to a change.

    Returns ``(conversation_id, change, message, status_code)``.  A missing
    change set is not an error (status 0) for human-friendly empty states.
    """
    ref = "" if change_ref is None else str(change_ref).strip()
    lower_ref = ref.lower()

    if conversation_id:
        conversation = store.get_conversation(conversation_id)
        if conversation is None:
            return None, None, f"会话不存在：{conversation_id}", 2
        conv_id = str(conversation["id"])
        changes = store.list_changes(conv_id, limit=200)
        if not changes:
            return conv_id, None, f"当前会话没有可{action}的变更。", 0
        if lower_ref in ("", "last", "latest"):
            return conv_id, changes[0], "", 0
        if lower_ref.isdigit():
            index = int(lower_ref)
            if 1 <= index <= len(changes):
                return conv_id, changes[index - 1], "", 0
            return (
                conv_id,
                None,
                f"没有第 {index} 条变更（当前共 {len(changes)} 条）。用 changes 查看编号。",
                2,
            )
        matches = [
            (idx, item)
            for idx, item in enumerate(changes, start=1)
            if str(item.get("id") or "").lower().startswith(lower_ref)
        ]
        if len(matches) == 1:
            return conv_id, matches[0][1], "", 0
        if len(matches) > 1:
            labels = ", ".join(f"#{idx}" for idx, _ in matches[:8])
            return (
                conv_id,
                None,
                f"变更引用“{ref}”不唯一，可能是：{labels}。请用 /changes 中的编号。",
                2,
            )
        return conv_id, None, f"未找到变更：{ref}。用 changes 查看编号。", 2

    conversations = store.list_conversations()
    if not conversations:
        return None, None, f"当前没有会话或可{action}的变更。", 0
    if lower_ref not in ("", "last", "latest") and not lower_ref.isdigit():
        exact: list[tuple[str, dict[str, Any]]] = []
        prefix: list[tuple[str, dict[str, Any]]] = []
        for conversation in conversations:
            cid = str(conversation.get("id") or "")
            for item in store.list_changes(cid, limit=200):
                item_id = str(item.get("id") or "").lower()
                if item_id == lower_ref:
                    exact.append((cid, item))
                elif item_id.startswith(lower_ref):
                    prefix.append((cid, item))
        if len(exact) == 1:
            return exact[0][0], exact[0][1], "", 0
        if not exact and len(prefix) == 1:
            return prefix[0][0], prefix[0][1], "", 0
        if len(exact) + len(prefix) > 1:
            return None, None, f"变更引用“{ref}”不唯一，请用 /changes 中的编号。", 2
        return None, None, f"未找到变更：{ref}。用 /changes 查看编号。", 2
    conv_id = str(conversations[0]["id"])
    changes = store.list_changes(conv_id, limit=200)
    if not changes:
        return conv_id, None, f"当前会话没有可{action}的变更。", 0
    if lower_ref in ("", "last", "latest"):
        return conv_id, changes[0], "", 0
    index = int(lower_ref)
    if 1 <= index <= len(changes):
        return conv_id, changes[index - 1], "", 0
    return (
        conv_id,
        None,
        f"没有第 {index} 条变更（当前共 {len(changes)} 条）。用 /changes 查看编号。",
        2,
    )


def cmd_changes_list(
    project_root: str | Path | None = None,
    *,
    conversation_id: str | None = None,
    as_json: bool = False,
    all_conversations: bool = False,
    interactive_picker: bool = False,
) -> int:
    root = _project_root(project_root)
    if not state_db_path(root).is_file():
        error("当前项目还没有会话记录。输入 aigis 开始对话。")
        return 2
    store = ConversationStore(root)
    try:
        if all_conversations:
            conversations = store.list_conversations()
            groups: list[dict[str, Any]] = []
            for session_index, conversation in enumerate(conversations, start=1):
                cid = str(conversation.get("id") or "")
                changes = store.list_changes(cid, limit=200)
                if changes:
                    groups.append(
                        {
                            "session_index": session_index,
                            "conversation_id": cid,
                            "title": conversation.get("title"),
                            "changes": changes,
                        }
                    )
            if as_json:
                _print_json(groups)
                return 0
            if not groups:
                print("所有会话都没有变更记录。")
                return 0
            ui = Terminal(sys.stdout)
            ui.title(f"所有会话最近变更  ·  {len(groups)} 个会话")
            for group in groups:
                changes = group["changes"]
                ref_by_id = {
                    str(item.get("id") or ""): idx
                    for idx, item in enumerate(changes, start=1)
                }
                title = brief(group["title"] or "未命名会话", 48)
                ui.line(ui.paint(f"会话 {group['session_index']}. {title}（{len(changes)} 条）", "bold"))
                for idx, change in enumerate(changes, start=1):
                    _print_change_line(ui, idx, change, ref_by_id, indent="  ")
            return 0

        conv_id = _conversation_id_for(store, conversation_id)
        if conv_id is None:
            if conversation_id:
                error("会话不存在，请用 /sessions 查看编号。")
            else:
                print("当前没有会话或变更记录。")
            return 0 if not conversation_id else 2
        changes = store.list_changes(conv_id, limit=200)
        if not changes:
            if as_json:
                _print_json([])
                return 0
            print("当前会话没有变更记录。")
            other_count = sum(
                len(store.list_changes(str(item.get("id") or ""), limit=200))
                for item in store.list_conversations()
                if str(item.get("id") or "") != conv_id
            )
            if other_count:
                print(
                    f"历史会话中还有 {other_count} 条变更；"
                    "输入 /changes --all 查看，或用 /sessions 查看会话编号。"
                )
            return 0
    finally:
        store.close()
    if as_json:
        _print_json(changes)
        return 0
    ref_by_id = {
        str(item.get("id") or ""): idx for idx, item in enumerate(changes, start=1)
    }
    ui = Terminal(sys.stdout)
    ui.title(f"最近变更  ·  共 {len(changes)} 条")
    for idx, change in enumerate(changes, start=1):
        _print_change_line(ui, idx, change, ref_by_id)
    if interactive_picker:
        ui.notice("用 /diff 或 /rollback 选择变更，也可直接输入编号。")
    else:
        ui.notice("交互中用 /diff [编号] 查看差异，省略编号查看最近一条。")
    return 0


def cmd_diff(
    change_ref: str | None = None,
    project_root: str | Path | None = None,
    *,
    conversation_id: str | None = None,
    as_json: bool = False,
) -> int:
    root = _project_root(project_root)
    if not state_db_path(root).is_file():
        error("当前项目还没有会话记录。输入 aigis 开始对话。")
        return 2
    store = ConversationStore(root)
    try:
        conv_id, change, message, code = _resolve_change_ref(
            store, change_ref, conversation_id, action="查看"
        )
    finally:
        store.close()
    if change is None or conv_id is None:
        if code:
            error(message)
        else:
            print(message or "当前没有可查看的变更。")
        return code
    change_id = str(change.get("id") or "")
    changes_root = session_state_root(root, conv_id) / "changes"
    old_path = changes_root / f"{change_id}.old.txt"
    new_path = changes_root / f"{change_id}.new.txt"
    try:
        old_text = old_path.read_text(encoding="utf-8") if old_path.is_file() else ""
        new_text = new_path.read_text(encoding="utf-8") if new_path.is_file() else ""
    except OSError as exc:
        error(f"无法读取变更快照：{exc}")
        return 2
    rel = str(change.get("path") or "")
    diff_lines = list(
        difflib.unified_diff(
            old_text.splitlines(),
            new_text.splitlines(),
            fromfile=f"a/{rel}" if change.get("old_exists") else "/dev/null",
            tofile=f"b/{rel}" if change.get("new_exists") else "/dev/null",
            lineterm="",
        )
    )
    truncated = len(diff_lines) > 1000
    diff_text = "\n".join(diff_lines[:1000])
    if as_json:
        _print_json(
            {
                "conversation_id": conv_id,
                "change": change,
                "diff": diff_text,
                "truncated": truncated,
            }
        )
        return 0
    ui = Terminal(sys.stdout)
    heading = ui.paint(f"◆ {brief(change.get('tool'))}  {brief(rel, 54)}", "title")
    turn = change.get("turn_index")
    source = f"第 {turn} 轮" if turn is not None else "人工修改"
    ui.line(f"{heading}  {ui.counts(change)}  ·  {source}")
    if change.get("truncated"):
        ui.notice("快照已截断，差异可能不完整。", "warn")
    if diff_text:
        ui.line("\n".join(ui.diff_line(line, i) for i, line in enumerate(diff_lines[:1000])))
        if truncated:
            ui.notice("差异仅显示前 1000 行。", "warn")
    else:
        ui.notice("没有可显示的文本差异。")
    return 0


def cmd_rollback(
    change_ref: str | None = None,
    project_root: str | Path | None = None,
    *,
    conversation_id: str | None = None,
    force: bool = False,
    as_json: bool = False,
) -> int:
    root = _project_root(project_root)
    if not state_db_path(root).is_file():
        error("当前项目还没有会话记录。输入 aigis 开始对话。")
        return 2
    store = ConversationStore(root)
    try:
        conv_id, change, message, code = _resolve_change_ref(
            store, change_ref, conversation_id, action="回退"
        )
    finally:
        store.close()
    if change is None or conv_id is None:
        if code:
            error(message)
        else:
            print(message or "当前没有可回退的变更。")
        return code
    change_id = str(change.get("id") or "")
    try:
        result = revert_change(root, conv_id, change_id, force=force)
    except RevertConflictError as exc:
        error(f"文件已再次修改，回退已停止。请用 /diff 核对差异。 · {exc}")
        return 2
    except CaptureError as exc:
        error(f"回退失败 · {exc}")
        return 2
    if as_json:
        _print_json(result)
        return 0
    ui = Terminal(sys.stdout)
    if result.get("noop"):
        ui.notice(f"{brief(change.get('path'))} 已处于改前状态，无需回退。")
    else:
        rollback_rows = [
            row for row in (result.get("changes") or []) if isinstance(row, dict)
        ]
        if len(rollback_rows) > 1:
            paths = ", ".join(str(row.get("path") or "") for row in rollback_rows)
            ui.notice(f"已回退 {len(rollback_rows)} 个文件  ·  {brief(paths, 120)}", "ok")
        else:
            ui.notice(f"已回退  ·  {brief(change.get('tool'))} {brief(change.get('path'))}", "ok")
            if rollback_rows and rollback_rows[0].get("id"):
                ui.notice("已记录为 Revert 变更，可用 /changes 查看。")
    return 0
