"""Phase 1 / 1.5 tests for the read-only native agent and canonical ledger."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import sqlite3
import sys
import time
import tempfile
import threading
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aigis_cli.native_agent import cli as native_cli  # noqa: E402
from aigis_cli.native_agent import terminal_ui  # noqa: E402
from aigis_cli.native_agent.capture import CaptureError  # noqa: E402
from aigis_cli.native_agent.context import (  # noqa: E402
    build_system_prompt,
    parse_write_request,
)
from aigis_cli.native_agent.events import (  # noqa: E402
    ASSISTANT_MESSAGE,
    GATE_DECISION,
    LLM_FINISHED,
    LLM_REQUEST_STARTED,
    TOOL_CALL,
    TOOL_RESULT,
    TURN_CANCELLED,
    TURN_ENDED,
    TURN_STARTED,
    load_events,
)
from aigis_cli.native_agent.ledger import (  # noqa: E402
    list_conversations,
    state_db_path,
)
from aigis_cli.native_agent.loop import (  # noqa: E402
    NativeAgentConfig,
    NativeAgentSession,
)
from aigis_cli.native_agent.provider import (  # noqa: E402
    AnthropicMessagesProvider,
    ProviderCancelled,
    ProviderConfig,
    ProviderError,
    ProviderResponse,
    ProviderUsage,
    StreamComplete,
    TextDelta,
    parse_sse_lines,
)
from aigis_cli.native_agent.tools.base import (  # noqa: E402
    ToolContext,
    ToolValidationError,
    validate_tool_input,
)
from aigis_cli.native_agent.tools.fs import (  # noqa: E402
    build_native_registry,
    build_readonly_registry,
)
from aigis_cli.store import ConversationStore  # noqa: E402


def response(
    content: list[dict],
    *,
    usage: ProviderUsage | None = None,
    finish_reason: str = "end_turn",
    deltas: list[tuple[str, str]] | None = None,
) -> list:
    events: list = []
    for kind, text in deltas or []:
        if kind == "text":
            events.append(TextDelta(text))
    events.append(
        StreamComplete(
            ProviderResponse(
                content=content,
                finish_reason=finish_reason,
                usage=usage or ProviderUsage(input_tokens=10, output_tokens=2),
                model="fake-model",
            )
        )
    )
    return events


def tool_use(name: str, tool_input: dict, tool_use_id: str) -> dict:
    return {
        "type": "tool_use",
        "id": tool_use_id,
        "name": name,
        "input": tool_input,
    }


class FakeProvider:
    def __init__(self, script: list) -> None:
        self.script = list(script)
        self.requests: list[dict] = []

    def stream(self, *, system, messages, tools=None, cancel_event=None):
        self.requests.append(
            {
                "system": system,
                "messages": copy.deepcopy(messages),
                "tools": copy.deepcopy(tools or []),
            }
        )
        if not self.script:
            raise ProviderError("no scripted response left", error_type="test_error")
        item = self.script.pop(0)
        if callable(item):
            item = item(messages, tools)
        if isinstance(item, BaseException):
            raise item
        for event in item:
            if cancel_event is not None and cancel_event.is_set():
                raise ProviderCancelled()
            yield event


class NativeAgentTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.project = self.base / "project"
        self.project.mkdir()
        (self.project / "hello.txt").write_text("line1\nline2\n", encoding="utf-8")
        (self.project / "sub").mkdir()
        (self.project / "sub" / "a.py").write_text("print('hi')\n", encoding="utf-8")
        (self.project / ".git").mkdir()
        (self.project / ".git" / "config").write_text("[core]\n", encoding="utf-8")
        (self.base / "outside.txt").write_text("secret-outside\n", encoding="utf-8")

    def tearDown(self) -> None:
        for session in reversed(getattr(self, "_sessions", [])):
            try:
                session.close()
            except Exception:
                pass
        self.temp.cleanup()

    def _track(self, session: NativeAgentSession) -> NativeAgentSession:
        if not hasattr(self, "_sessions"):
            self._sessions = []
        self._sessions.append(session)
        return session

    def make_session(
        self,
        script: list,
        *,
        session_id: str = "test-session",
        clock=None,
        cancel_event=None,
        **kwargs,
    ):
        provider = FakeProvider(script)
        config = NativeAgentConfig(
            project_root=self.project,
            session_id=session_id,
            model="fake-model",
            **kwargs,
        )
        session = self._track(
            NativeAgentSession(
                config=config,
                provider=provider,
                clock=clock,
                cancel_event=cancel_event,
            )
        )
        return session, provider

    @staticmethod
    def events(session: NativeAgentSession) -> list[dict]:
        return load_events(session.trajectory_path)

    def test_system_prompt_is_native_read_only(self) -> None:
        prompt = build_system_prompt(self.project)
        self.assertIn("只读模式", prompt)
        self.assertIn("Read", prompt)
        self.assertIn("request-write", prompt)
        self.assertNotIn("Claude Code", prompt)
        self.assertIn("Bash", prompt.split("## 工具", 1)[1])
        self.assertIn("只读轮会被门禁拒绝", prompt.split("## 工具", 1)[1])
        writable = build_system_prompt(self.project, allow_writes=True)
        self.assertIn("可写模式", writable)
        self.assertIn("Write", writable.split("## 工具", 1)[1])
        self.assertIn("Edit", writable.split("## 工具", 1)[1])
        self.assertIn("Bash", writable.split("## 工具", 1)[1])
        self.assertNotIn("```aigis-action", writable)
        self.assertNotIn("Claude Code", writable)

    def test_parse_write_request_strips_only_valid_blocks(self) -> None:
        text = (
            "先说明。\n```aigis-action\n"
            '{"action":"request-write","reason":"需要创建文件"}\n```'
        )
        cleaned, requested, reason = parse_write_request(text)
        self.assertTrue(requested)
        self.assertEqual(cleaned, "先说明。")
        self.assertEqual(reason, "需要创建文件")
        malformed = "示例\n```aigis-action\n{not json}\n```"
        cleaned2, requested2, _ = parse_write_request(malformed)
        self.assertFalse(requested2)
        self.assertEqual(cleaned2, malformed)
        other = 'x\n```aigis-action\n{"action":"open-settings"}\n```'
        cleaned3, requested3, _ = parse_write_request(other)
        self.assertFalse(requested3)
        self.assertEqual(cleaned3, other)

    def test_read_only_loop_uses_gate_and_records_full_trajectory(self) -> None:
        session, provider = self.make_session(
            [
                response(
                    [tool_use("Read", {"file_path": "hello.txt"}, "tu1")],
                    usage=ProviderUsage(input_tokens=10, output_tokens=2),
                ),
                response(
                    [{"type": "text", "text": "done"}],
                    usage=ProviderUsage(input_tokens=12, output_tokens=3),
                    deltas=[("text", "done")],
                ),
            ]
        )
        chunks: list[str] = []
        tool_results: list[dict] = []
        gates: list[dict] = []
        result = session.run_turn(
            "read hello",
            on_text=chunks.append,
            on_tool_result=tool_results.append,
            on_gate_decision=gates.append,
        )
        self.assertEqual(result.exit_reason, "completed")
        self.assertEqual(result.final_text, "done")
        self.assertEqual(result.steps, 2)
        self.assertEqual(result.tool_calls, 1)
        self.assertEqual(result.denials, 0)
        self.assertEqual(chunks, ["done"])
        self.assertEqual(result.usage_totals["input_tokens"], 22)
        self.assertEqual(result.usage_totals["output_tokens"], 5)

        self.assertEqual(len(tool_results), 1)
        self.assertFalse(tool_results[0]["data"]["is_error"])
        self.assertIn("1: line1", tool_results[0]["data"]["content"])
        self.assertEqual(gates[0]["data"]["decision"], "allow")

        # Gate state and trajectory live under the same session state_root.
        self.assertTrue((session.state_root / ".longrun" / "state.json").is_file())
        self.assertEqual(session.trajectory_path.parent, session.state_root)

        # Second provider request contains the tool result from the gate path.
        second_messages = provider.requests[1]["messages"]
        self.assertEqual(second_messages[-1]["role"], "user")
        tool_block = second_messages[-1]["content"][0]
        self.assertEqual(tool_block["type"], "tool_result")
        self.assertEqual(tool_block["tool_use_id"], "tu1")
        self.assertIn("line1", tool_block["content"])

        events = self.events(session)
        types = [event["type"] for event in events]
        for expected in (
            "session_created",
            "user_message",
            "turn_started",
            LLM_REQUEST_STARTED,
            ASSISTANT_MESSAGE,
            LLM_FINISHED,
            TOOL_CALL,
            GATE_DECISION,
            TOOL_RESULT,
            TURN_ENDED,
        ):
            self.assertIn(expected, types)
        seqs = [event["seq"] for event in events]
        self.assertEqual(seqs, list(range(1, len(events) + 1)))
        gate_event = [e for e in events if e["type"] == GATE_DECISION][0]
        self.assertEqual(gate_event["data"]["tool"], "Read")
        self.assertEqual(gate_event["data"]["tool_use_id"], "tu1")
        self.assertEqual(gate_event["data"]["decision"], "allow")
        self.assertEqual(gate_event["data"]["turn_index"], 1)
        self.assertIn("decision_latency_ms", gate_event["data"])

        ended = [e for e in events if e["type"] == TURN_ENDED][-1]
        self.assertEqual(ended["data"]["result"]["exit_reason"], "completed")
        self.assertEqual(ended["data"]["result"]["usage_totals"]["input_tokens"], 22)
        # gate.end_turn() revoked any lease.
        state = session.status() or {}
        self.assertEqual(state.get("access_mode"), "read_only")

    def test_gate_denies_outside_project_and_control_plane(self) -> None:
        session, _ = self.make_session(
            [
                response(
                    [
                        tool_use("Read", {"file_path": "../outside.txt"}, "tu1"),
                        tool_use("Read", {"file_path": ".git/config"}, "tu2"),
                    ]
                ),
                response([{"type": "text", "text": "denied"}], deltas=[("text", "denied")]),
            ]
        )
        results: list[dict] = []
        result = session.run_turn("denied reads", on_tool_result=results.append)
        self.assertEqual(result.exit_reason, "completed")
        self.assertEqual(result.denials, 2)
        contents = [event["data"]["content"] for event in results]
        for content in contents:
            self.assertNotIn("secret-outside", content)
            self.assertNotIn("[core]", content)
        events = self.events(session)
        gate_events = [e for e in events if e["type"] == GATE_DECISION]
        self.assertEqual(len(gate_events), 2)
        self.assertEqual(gate_events[0]["data"]["decision"], "deny")
        self.assertEqual(gate_events[0]["data"]["aigisCode"], "read_outside_workspace")
        self.assertEqual(gate_events[1]["data"]["decision"], "deny")
        self.assertEqual(gate_events[1]["data"]["aigisCode"], "control_plane_read")
        result_events = [e for e in events if e["type"] == TOOL_RESULT]
        self.assertTrue(all(e["data"]["is_error"] for e in result_events))
        self.assertTrue(
            all(e["data"].get("metadata", {}).get("aigisCode") for e in result_events)
        )

    def test_readonly_turn_denies_write_edit_bash_and_unknown_tool(self) -> None:
        session, provider = self.make_session(
            [
                response(
                    [
                        tool_use(
                            "Write",
                            {"file_path": "hello.txt", "content": "changed"},
                            "tu1",
                        ),
                        tool_use(
                            "Edit",
                            {
                                "file_path": "hello.txt",
                                "old_string": "line1",
                                "new_string": "changed",
                            },
                            "tu2",
                        ),
                        tool_use("Bash", {"command": "echo pwned > pwned.txt"}, "tu3"),
                        tool_use("WebFetch", {"url": "https://example.test"}, "tu4"),
                    ]
                ),
                response([{"type": "text", "text": "ok"}]),
            ]
        )
        self.assertEqual(
            session.registry.names(),
            ("Read", "Glob", "Grep", "Write", "Edit", "Bash"),
        )
        results: list[dict] = []
        result = session.run_turn("try writes", on_tool_result=results.append)
        self.assertEqual(result.exit_reason, "completed")
        self.assertEqual(result.tool_calls, 4)
        self.assertEqual(result.denials, 4)
        self.assertTrue(result.write_request)
        self.assertEqual(
            (self.project / "hello.txt").read_text(encoding="utf-8"),
            "line1\nline2\n",
        )
        self.assertFalse((self.project / "pwned.txt").exists())
        denied_tools = [item.get("tool_name") for item in result.permission_denials]
        self.assertEqual(denied_tools, ["Write", "Edit", "Bash"])
        self.assertTrue(
            all(
                item.get("aigisCode") == "read_only_turn"
                for item in result.permission_denials
            )
        )
        self.assertIn(
            "<shell> echo pwned > pwned.txt",
            result.permission_denials[2].get("target"),
        )
        events = self.events(session)
        tool_results = [e for e in events if e["type"] == TOOL_RESULT]
        self.assertEqual(len(tool_results), 4)
        self.assertEqual(tool_results[0]["data"]["error_type"], "read_only_turn")
        self.assertEqual(tool_results[1]["data"]["error_type"], "read_only_turn")
        self.assertEqual(tool_results[2]["data"]["error_type"], "read_only_turn")
        self.assertEqual(tool_results[3]["data"]["error_type"], "unknown_tool")
        self.assertIn("Available tools", tool_results[3]["data"]["content"])
        gate_events = [e for e in events if e["type"] == GATE_DECISION]
        self.assertEqual(len(gate_events), 4)
        self.assertEqual(
            [e["data"]["aigisCode"] for e in gate_events[:3]],
            ["read_only_turn", "read_only_turn", "read_only_turn"],
        )
        self.assertEqual(gate_events[3]["data"]["aigisCode"], "unknown_tool")
        calls = [e for e in events if e["type"] == TOOL_CALL]
        self.assertEqual(
            [c["data"]["args_schema_ok"] for c in calls],
            [True, True, True, False],
        )
        write_requests = [e for e in events if e["type"] == "write_request"]
        self.assertEqual(len(write_requests), 1)
        self.assertEqual(
            write_requests[0]["data"]["denied_tools"], ["Bash", "Edit", "Write"]
        )
        ended = [e for e in events if e["type"] == TURN_ENDED][-1]["data"]["result"]
        self.assertTrue(ended["write_request"])
        self.assertEqual(
            [item["tool_name"] for item in ended["permission_denials"]],
            ["Write", "Edit", "Bash"],
        )
        last_content = provider.requests[1]["messages"][-1]["content"]
        self.assertEqual(len(last_content), 4)
        self.assertTrue(all(block["is_error"] for block in last_content))
        self.assertEqual(self.query_db("SELECT COUNT(*) AS n FROM changes")[0]["n"], 0)

    def test_bad_arguments_fail_closed_without_gate_allow(self) -> None:
        session, _ = self.make_session(
            [
                response(
                    [
                        tool_use("Read", {"offset": 1}, "tu1"),
                        {
                            "type": "tool_use",
                            "id": "tu2",
                            "name": "Read",
                            "input": {},
                            "input_error": "invalid tool input JSON: Expecting value",
                        },
                    ]
                ),
                response([{"type": "text", "text": "ok"}]),
            ]
        )
        results: list[dict] = []
        result = session.run_turn("bad args", on_tool_result=results.append)
        self.assertEqual(result.exit_reason, "completed")
        self.assertEqual(result.tool_calls, 2)
        self.assertEqual(len(results), 2)
        self.assertTrue(all(event["data"]["is_error"] for event in results))
        self.assertTrue(
            all(event["data"]["error_type"] == "invalid_arguments" for event in results)
        )
        events = self.events(session)
        calls = [e for e in events if e["type"] == TOOL_CALL]
        self.assertEqual(len(calls), 2)
        for event in calls:
            self.assertFalse(event["data"]["args_schema_ok"])
            self.assertIn("validation_error", event["data"])
        self.assertEqual([e for e in events if e["type"] == GATE_DECISION], [])

    def test_max_steps_cancels_and_closes_turn(self) -> None:
        session, provider = self.make_session(
            [
                response([tool_use("Read", {"file_path": "hello.txt"}, "tu1")]),
                response([tool_use("Read", {"file_path": "hello.txt"}, "tu2")]),
                response([{"type": "text", "text": "never"}]),
            ],
            max_steps=2,
        )
        result = session.run_turn("loop")
        self.assertEqual(result.exit_reason, "max_steps")
        self.assertEqual(result.steps, 2)
        self.assertEqual(len(provider.requests), 2)
        events = self.events(session)
        cancelled = [e for e in events if e["type"] == TURN_CANCELLED]
        self.assertEqual(len(cancelled), 1)
        self.assertEqual(cancelled[0]["data"]["reason"], "max_steps")
        ended = [e for e in events if e["type"] == TURN_ENDED]
        self.assertEqual(ended[-1]["data"]["result"]["exit_reason"], "max_steps")
        self.assertEqual((session.status() or {}).get("access_mode"), "read_only")

    def test_wall_timeout_cancels_and_closes_turn(self) -> None:
        now = [0.0]

        def slow_response(messages, tools):
            now[0] += 10.0
            return response([tool_use("Read", {"file_path": "hello.txt"}, "tu1")])

        session, _ = self.make_session(
            [slow_response, response([{"type": "text", "text": "never"}])],
            clock=lambda: now[0],
            wall_timeout_seconds=5.0,
            max_steps=5,
        )
        result = session.run_turn("slow")
        self.assertEqual(result.exit_reason, "wall_timeout")
        events = self.events(session)
        cancelled = [e for e in events if e["type"] == TURN_CANCELLED]
        self.assertEqual(len(cancelled), 1)
        self.assertEqual(cancelled[0]["data"]["reason"], "wall_timeout")
        self.assertEqual(
            [e for e in events if e["type"] == TURN_ENDED][-1]["data"]["result"]["exit_reason"],
            "wall_timeout",
        )

    def test_cancel_event_and_keyboard_interrupt_close_turn(self) -> None:
        cancel_event = threading.Event()
        session, _ = self.make_session(
            [ProviderCancelled("cancelled")],
            cancel_event=cancel_event,
        )
        result = session.run_turn("cancel me")
        self.assertEqual(result.exit_reason, "cancelled")
        events = self.events(session)
        cancelled = [e for e in events if e["type"] == TURN_CANCELLED]
        self.assertEqual(cancelled[0]["data"]["reason"], "cancelled")
        self.assertEqual(
            [e for e in events if e["type"] == TURN_ENDED][-1]["data"]["result"]["exit_reason"],
            "cancelled",
        )

        session2, _ = self.make_session(
            [KeyboardInterrupt()],
            session_id="test-keyboard",
        )
        result2 = session2.run_turn("ctrl-c")
        self.assertEqual(result2.exit_reason, "cancelled")
        events2 = self.events(session2)
        cancelled2 = [e for e in events2 if e["type"] == TURN_CANCELLED]
        self.assertEqual(cancelled2[0]["data"]["reason"], "keyboard_interrupt")
        self.assertTrue(
            any(e["type"] == TURN_ENDED for e in events2)
        )
        self.assertEqual((session2.status() or {}).get("access_mode"), "read_only")

    def test_resume_replays_trajectory_and_continues_gate_turns(self) -> None:
        first_session, _ = self.make_session(
            [response([{"type": "text", "text": "first answer"}])],
            session_id="test-resume",
        )
        first_result = first_session.run_turn("first question")
        self.assertEqual(first_result.exit_reason, "completed")
        first_events = self.events(first_session)
        last_seq = first_events[-1]["seq"]

        second_provider = FakeProvider(
            [response([{"type": "text", "text": "second answer"}])]
        )
        second_session = self._track(
            NativeAgentSession(
                config=NativeAgentConfig(
                    project_root=self.project,
                    session_id="test-resume",
                    model="fake-model",
                ),
                provider=second_provider,
            )
        )
        self.assertTrue(second_session.resumed)
        self.assertEqual(
            second_session.messages,
            [
                {"role": "user", "content": "first question"},
                {"role": "assistant", "content": [{"type": "text", "text": "first answer"}]},
            ],
        )
        self.assertEqual(
            len([e for e in self.events(second_session) if e["type"] == "session_created"]),
            1,
        )
        second_result = second_session.run_turn("second question")
        self.assertEqual(second_result.exit_reason, "completed")
        self.assertEqual(second_result.turn_index, 2)
        sent_messages = second_provider.requests[0]["messages"]
        self.assertEqual(sent_messages[0], {"role": "user", "content": "first question"})
        self.assertEqual(sent_messages[-1], {"role": "user", "content": "second question"})
        events = self.events(second_session)
        new_events = events[len(first_events) :]
        self.assertEqual(new_events[0]["seq"], last_seq + 1)
        seqs = [e["seq"] for e in events]
        self.assertEqual(seqs, list(range(1, len(events) + 1)))

    def query_db(self, sql: str, params: tuple = ()) -> list[dict]:
        conn = sqlite3.connect(str(state_db_path(self.project)))
        conn.row_factory = sqlite3.Row
        try:
            return [dict(row) for row in conn.execute(sql, params).fetchall()]
        finally:
            conn.close()

    def test_native_ledger_mirrors_events_turns_usage_and_handoff(self) -> None:
        session, _ = self.make_session(
            [
                response(
                    [tool_use("Read", {"file_path": "hello.txt"}, "tu1")],
                    usage=ProviderUsage(input_tokens=10, output_tokens=2),
                ),
                response(
                    [{"type": "text", "text": "done"}],
                    usage=ProviderUsage(input_tokens=12, output_tokens=3),
                ),
            ]
        )
        result = session.run_turn("read hello for the ledger")
        self.assertEqual(result.exit_reason, "completed")
        self.assertEqual(
            session.state_root,
            self.project / ".aigis" / "conversations" / "test-session",
        )
        self.assertTrue(state_db_path(self.project).is_file())
        self.assertTrue((session.state_root / "trajectory.jsonl").is_file())

        conversations = self.query_db("SELECT * FROM conversations")
        self.assertEqual(len(conversations), 1)
        self.assertEqual(conversations[0]["id"], "test-session")
        self.assertEqual(conversations[0]["backend"], "native")
        self.assertIn("read hello", conversations[0]["title"])

        events = self.query_db(
            "SELECT seq, type, data_json FROM events WHERE conversation_id = ? ORDER BY seq",
            ("test-session",),
        )
        types = [event["type"] for event in events]
        for expected in (
            "session_created",
            "user_message",
            "turn_started",
            "gate_decision",
            "tool_result",
            "turn_ended",
        ):
            self.assertIn(expected, types)
        gate_payload = json.loads(
            [event for event in events if event["type"] == "gate_decision"][0][
                "data_json"
            ]
        )
        self.assertEqual(gate_payload["decision"], "allow")
        self.assertEqual(gate_payload["tool"], "Read")

        turns = self.query_db("SELECT * FROM turns WHERE conversation_id = ?", ("test-session",))
        self.assertEqual(len(turns), 1)
        self.assertEqual(turns[0]["turn_index"], 1)
        self.assertIsNotNone(turns[0]["ended_at"])
        self.assertEqual(
            json.loads(turns[0]["result_json"])["exit_reason"], "completed"
        )

        usage = self.query_db(
            "SELECT * FROM usage_records WHERE conversation_id = ? ORDER BY id",
            ("test-session",),
        )
        self.assertEqual(len(usage), 2)
        self.assertEqual(sum(row["input_tokens"] for row in usage), 22)
        self.assertEqual(sum(row["output_tokens"] for row in usage), 5)
        self.assertTrue(all(row["turn_index"] == 1 for row in usage))

        listed = list_conversations(self.project)
        self.assertEqual(len(listed), 1)
        self.assertEqual(listed[0]["backend"], "native")

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(
                native_cli.main(
                    ["sessions", "list", "--project-root", str(self.project)]
                ),
                0,
            )
        self.assertIn("最近更新", out.getvalue())
        self.assertRegex(out.getvalue(), r"1\. +native")
        self.assertNotIn("test-session", out.getvalue())

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(
                native_cli.main(
                    ["sessions", "list", "--json", "--project-root", str(self.project)]
                ),
                0,
            )
        self.assertEqual(json.loads(out.getvalue())[0]["id"], "test-session")

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(
                native_cli.main(
                    [
                        "sessions",
                        "show",
                        "1",
                        "--project-root",
                        str(self.project),
                    ]
                ),
                0,
            )
        self.assertIn("来源  native", out.getvalue())
        self.assertNotIn(str(self.project), out.getvalue())
        self.assertIn("最新事件", out.getvalue())

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(
                native_cli.main(
                    [
                        "trace",
                        "show",
                        "--project-root",
                        str(self.project),
                        "--limit",
                        "50",
                    ]
                ),
                0,
            )
        trace_out = out.getvalue()
        self.assertIn("门禁放行 Read", trace_out)
        self.assertIn("Read 完成", trace_out)

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(
                native_cli.main(
                    ["handoff", "export", "--project-root", str(self.project)]
                ),
                0,
            )
        self.assertIn("已导出交接文件", out.getvalue())
        self.assertTrue((self.project / "handoff" / "manifest.json").is_file())

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(
                native_cli.main(
                    ["handoff", "check", "--project-root", str(self.project)]
                ),
                0,
            )
        self.assertIn("交接文件已是最新", out.getvalue())

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(
                native_cli.main(
                    [
                        "handoff",
                        "export",
                        "--json",
                        "--project-root",
                        str(self.project),
                    ]
                ),
                0,
            )
        exported = json.loads(out.getvalue())
        self.assertTrue(exported["ok"])
        self.assertEqual(exported["conversation_id"], "test-session")

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(
                native_cli.main(
                    [
                        "handoff",
                        "check",
                        "--json",
                        "--project-root",
                        str(self.project),
                    ]
                ),
                0,
            )
        self.assertEqual(json.loads(out.getvalue())["status"], "current")

    def test_native_ledger_does_not_duplicate_events_on_resume(self) -> None:
        first, _ = self.make_session(
            [response([{"type": "text", "text": "one"}])],
            session_id="ledger-resume",
        )
        first.run_turn("first")
        second, _ = self.make_session(
            [response([{"type": "text", "text": "two"}])],
            session_id="ledger-resume",
        )
        second.run_turn("second")
        events = self.query_db(
            "SELECT type FROM events WHERE conversation_id = ?",
            ("ledger-resume",),
        )
        types = [event["type"] for event in events]
        self.assertEqual(types.count("session_created"), 1)
        self.assertEqual(types.count("user_message"), 2)
        turns = self.query_db(
            "SELECT turn_index FROM turns WHERE conversation_id = ? ORDER BY turn_index",
            ("ledger-resume",),
        )
        self.assertEqual([row["turn_index"] for row in turns], [1, 2])

    def test_resume_repairs_interrupted_tool_use(self) -> None:
        session_id = "test-repair"
        state_root = self.project / ".aigis" / "conversations" / session_id
        state_root.mkdir(parents=True)
        lines = [
            {
                "seq": 1,
                "ts": "2026-12-24T00:00:00+00:00",
                "type": "user_message",
                "data": {"text": "read it", "allow_writes": False, "turn_index": 1},
            },
            {
                "seq": 2,
                "ts": "2026-12-24T00:00:01+00:00",
                "type": "assistant_message",
                "data": {
                    "step": 1,
                    "content": [tool_use("Read", {"file_path": "hello.txt"}, "tu1")],
                },
            },
        ]
        (state_root / "trajectory.jsonl").write_text(
            "\n".join(json.dumps(line) for line in lines) + "\n",
            encoding="utf-8",
        )
        session, _ = self.make_session([], session_id=session_id)
        self.assertTrue(session.resumed)
        self.assertEqual(session.messages[0]["role"], "user")
        self.assertEqual(session.messages[1]["role"], "assistant")
        self.assertEqual(session.messages[2]["role"], "user")
        repaired = session.messages[2]["content"][0]
        self.assertEqual(repaired["type"], "tool_result")
        self.assertEqual(repaired["tool_use_id"], "tu1")
        self.assertTrue(repaired["is_error"])
        self.assertIn("interrupted", repaired["content"])

    def test_write_turn_captures_change_diff_and_rollback(self) -> None:
        session, _ = self.make_session(
            [
                response(
                    [
                        tool_use(
                            "Write",
                            {"file_path": "new.txt", "content": "hello\nworld\n"},
                            "tu1",
                        )
                    ]
                ),
                response([{"type": "text", "text": "written"}], deltas=[("text", "written")]),
            ]
        )
        result = session.run_turn("create file", allow_writes=True)
        self.assertEqual(result.exit_reason, "completed")
        self.assertFalse(result.write_request)
        self.assertEqual(result.permission_denials, [])
        self.assertEqual(
            (self.project / "new.txt").read_text(encoding="utf-8"),
            "hello\nworld\n",
        )
        events = self.events(session)
        types = [event["type"] for event in events]
        self.assertIn("file_changed", types)
        self.assertNotIn("write_request", types)
        changes = self.query_db("SELECT * FROM changes ORDER BY created_at")
        self.assertEqual(len(changes), 1)
        change = changes[0]
        self.assertEqual(change["conversation_id"], "test-session")
        self.assertEqual(change["tool"], "Write")
        self.assertEqual(change["path"], "new.txt")
        self.assertEqual(change["added"], 2)
        self.assertEqual(change["removed"], 0)
        self.assertEqual(change["turn_index"], 1)
        self.assertFalse(bool(change["old_exists"]))
        self.assertTrue(bool(change["new_exists"]))
        changes_root = session.state_root / "changes"
        self.assertTrue((changes_root / f"{change['id']}.old.bin").is_file())
        self.assertTrue((changes_root / f"{change['id']}.new.txt").is_file())
        db_events = self.query_db(
            "SELECT type, data_json FROM events WHERE conversation_id = ? AND type = 'file_changed'",
            ("test-session",),
        )
        self.assertEqual(len(db_events), 1)
        self.assertEqual(
            json.loads(db_events[0]["data_json"])["change"]["path"], "new.txt"
        )

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = native_cli.main(
                ["changes", "--project-root", str(self.project)]
            )
        self.assertEqual(rc, 0)
        self.assertIn("1. Write", out.getvalue())
        self.assertIn("new.txt", out.getvalue())
        self.assertNotIn(change["id"], out.getvalue())

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = native_cli.main(
                ["changes", "--json", "--project-root", str(self.project)]
            )
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out.getvalue())[0]["id"], change["id"])

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = native_cli.main(
                ["diff", "1", "--project-root", str(self.project)]
            )
        self.assertEqual(rc, 0)
        self.assertIn("+hello", out.getvalue())
        self.assertIn("+world", out.getvalue())
        self.assertNotIn("\033", out.getvalue())
        machine = io.StringIO()
        with contextlib.redirect_stdout(machine):
            rc = native_cli.main(["diff", "latest", "--json", "--project-root", str(self.project)])
        self.assertEqual(rc, 0)
        payload = json.loads(machine.getvalue())
        self.assertEqual(set(payload), {"conversation_id", "change", "diff", "truncated"})
        self.assertEqual(payload["change"]["id"], change["id"])
        self.assertIn(payload["diff"], out.getvalue())
        self.assertFalse(payload["truncated"])

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = native_cli.main(
                ["diff", "--project-root", str(self.project)]
            )
        self.assertEqual(rc, 0)
        self.assertIn("+hello", out.getvalue())

        (self.project / "new.txt").write_text("manual\n", encoding="utf-8")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = native_cli.main(
                ["rollback", "1", "--project-root", str(self.project)]
            )
        self.assertEqual(rc, 2)
        self.assertIn("no longer matches", err.getvalue())
        self.assertTrue((self.project / "new.txt").exists())

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = native_cli.main(
                [
                    "rollback",
                    "--force",
                    "--project-root",
                    str(self.project),
                ]
            )
        self.assertEqual(rc, 0)
        self.assertIn("已回退", out.getvalue())
        self.assertFalse((self.project / "new.txt").exists())
        rows = self.query_db("SELECT * FROM changes ORDER BY created_at")
        self.assertEqual(len(rows), 2)
        rollback_row = [row for row in rows if row["tool"] == "Revert"][0]
        self.assertEqual(rollback_row["actor"], "user")
        self.assertEqual(rollback_row["reverts_change_id"], change["id"])
        self.assertFalse(bool(rollback_row["new_exists"]))

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = native_cli.main(
                ["handoff", "export", "--project-root", str(self.project)]
            )
        self.assertEqual(rc, 0)
        self.assertTrue((self.project / "handoff" / "manifest.json").is_file())

    def test_edit_tool_updates_file_and_captures_change(self) -> None:
        (self.project / "target.txt").write_text("one\ntwo\none\n", encoding="utf-8")
        session, _ = self.make_session(
            [
                response(
                    [
                        tool_use(
                            "Edit",
                            {
                                "file_path": "target.txt",
                                "old_string": "one",
                                "new_string": "ONE",
                                "replace_all": True,
                            },
                            "tu1",
                        )
                    ]
                ),
                response([{"type": "text", "text": "edited"}]),
            ]
        )
        result = session.run_turn("edit the file", allow_writes=True)
        self.assertEqual(result.exit_reason, "completed")
        self.assertEqual(
            (self.project / "target.txt").read_text(encoding="utf-8"),
            "ONE\ntwo\nONE\n",
        )
        changes = self.query_db("SELECT * FROM changes")
        self.assertEqual(len(changes), 1)
        change = changes[0]
        self.assertEqual(change["tool"], "Edit")
        self.assertEqual(change["added"], 2)
        self.assertEqual(change["removed"], 2)
        self.assertTrue(bool(change["old_exists"]))
        self.assertTrue(bool(change["new_exists"]))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = native_cli.main(
                ["diff", "--project-root", str(self.project)]
            )
        self.assertEqual(rc, 0)
        self.assertIn("-one", out.getvalue())
        self.assertIn("+ONE", out.getvalue())

    def test_request_write_block_strips_and_writable_continuation(self) -> None:
        block = (
            "请确认。\n```aigis-action\n"
            '{"action":"request-write","reason":"需要创建 out.txt"}\n```'
        )
        session, _ = self.make_session(
            [
                response([{"type": "text", "text": block}]),
                response(
                    [
                        tool_use(
                            "Write",
                            {"file_path": "out.txt", "content": "x\n"},
                            "tu1",
                        )
                    ]
                ),
                response([{"type": "text", "text": "done"}]),
            ]
        )
        first = session.run_turn("please write")
        self.assertTrue(first.write_request)
        self.assertEqual(first.final_text, "请确认。")
        self.assertEqual(first.write_request_reason, "需要创建 out.txt")
        self.assertFalse((self.project / "out.txt").exists())
        events = self.events(session)
        assistant_events = [e for e in events if e["type"] == ASSISTANT_MESSAGE]
        self.assertNotIn(
            "aigis-action", json.dumps(assistant_events[0]["data"], ensure_ascii=False)
        )
        self.assertTrue(any(e["type"] == "write_request" for e in events))
        ended1 = [e for e in events if e["type"] == TURN_ENDED][-1]["data"]
        self.assertEqual(ended1["state"]["access_mode"], "read_only")
        self.assertTrue(ended1["result"]["write_request"])

        second = session.run_turn("继续", allow_writes=True)
        self.assertEqual(second.exit_reason, "completed")
        self.assertFalse(second.write_request)
        self.assertEqual(
            (self.project / "out.txt").read_text(encoding="utf-8"), "x\n"
        )
        events2 = self.events(session)
        started = [e for e in events2 if e["type"] == TURN_STARTED][-1]["data"]["state"]
        self.assertEqual(started["access_mode"], "writable")
        ended2 = [e for e in events2 if e["type"] == TURN_ENDED][-1]["data"]["state"]
        self.assertEqual(ended2["access_mode"], "read_only")

    def test_writable_turn_blocks_control_plane_and_outside(self) -> None:
        session, _ = self.make_session(
            [
                response(
                    [
                        tool_use(
                            "Write",
                            {"file_path": ".git/config", "content": "bad"},
                            "tu1",
                        ),
                        tool_use(
                            "Edit",
                            {
                                "file_path": "../outside.txt",
                                "old_string": "secret-outside",
                                "new_string": "pwned",
                            },
                            "tu2",
                        ),
                        tool_use(
                            "Write",
                            {"file_path": ".aigis/conversations.db", "content": "bad"},
                            "tu3",
                        ),
                    ]
                ),
                response([{"type": "text", "text": "denied"}]),
            ]
        )
        result = session.run_turn("bad writes", allow_writes=True)
        self.assertEqual(result.exit_reason, "completed")
        self.assertEqual(result.denials, 3)
        self.assertFalse(result.write_request)
        self.assertEqual(
            (self.project / ".git" / "config").read_text(encoding="utf-8"),
            "[core]\n",
        )
        self.assertEqual(
            (self.base / "outside.txt").read_text(encoding="utf-8"),
            "secret-outside\n",
        )
        self.assertEqual(self.query_db("SELECT COUNT(*) AS n FROM changes")[0]["n"], 0)
        events = self.events(session)
        gates = [e for e in events if e["type"] == GATE_DECISION]
        self.assertEqual(len(gates), 3)
        self.assertTrue(all(e["data"]["decision"] == "deny" for e in gates))
        self.assertEqual(gates[0]["data"]["aigisCode"], "control_plane_write")
        self.assertEqual(gates[2]["data"]["aigisCode"], "control_plane_write")

    def test_write_edit_tools_validate_and_block_paths(self) -> None:
        registry = build_native_registry()
        context = ToolContext(project_root=self.project)
        write = registry.get("Write")
        edit = registry.get("Edit")
        assert write is not None and edit is not None
        with self.assertRaises(ToolValidationError):
            validate_tool_input(write, {"file_path": "a.txt"})
        with self.assertRaises(ToolValidationError):
            validate_tool_input(edit, {"file_path": "a.txt", "old_string": ""})
        written = write.execute({"file_path": "sub/new.txt", "content": "a\nb\n"}, context)
        self.assertFalse(written.is_error)
        self.assertEqual(
            (self.project / "sub" / "new.txt").read_text(encoding="utf-8"),
            "a\nb\n",
        )
        for bad_path in ("../outside.txt", ".git/config", ".aigis/conversations.db"):
            blocked = write.execute({"file_path": bad_path, "content": "x"}, context)
            self.assertTrue(blocked.is_error)
            self.assertIn("invalid", blocked.error_type or "")
        self.assertEqual(
            (self.base / "outside.txt").read_text(encoding="utf-8"),
            "secret-outside\n",
        )
        (self.project / "dup.txt").write_text("x x\n", encoding="utf-8")
        not_unique = edit.execute(
            {"file_path": "dup.txt", "old_string": "x", "new_string": "y"}, context
        )
        self.assertTrue(not_unique.is_error)
        self.assertEqual(not_unique.error_type, "edit_not_unique")
        not_found = edit.execute(
            {"file_path": "dup.txt", "old_string": "zzz", "new_string": "y"},
            context,
        )
        self.assertTrue(not_found.is_error)
        self.assertEqual(not_found.error_type, "edit_not_found")
        replaced = edit.execute(
            {
                "file_path": "dup.txt",
                "old_string": "x",
                "new_string": "y",
                "replace_all": True,
            },
            context,
        )
        self.assertFalse(replaced.is_error)
        self.assertEqual(
            (self.project / "dup.txt").read_text(encoding="utf-8"), "y y\n"
        )
        binary = self.project / "binary.bin"
        binary.write_bytes(b"\x00\x01x")
        binary_edit = edit.execute(
            {"file_path": "binary.bin", "old_string": "x", "new_string": "y"},
            context,
        )
        self.assertTrue(binary_edit.is_error)
        self.assertEqual(binary_edit.error_type, "binary_file")

    def test_terminal_styles_respect_stream_and_environment(self) -> None:
        tty = io.StringIO()
        tty.isatty = lambda: True
        with patch.dict(os.environ, {"TERM": "xterm"}), patch.object(
            terminal_ui, "_enable_vt", return_value=True
        ):
            os.environ.pop("NO_COLOR", None)
            ui = terminal_ui.Terminal(tty)
            self.assertEqual(ui.paint("成功", "ok"), "\033[32m成功\033[0m")
            self.assertIn("\033[36m", ui.diff_line("@@ -1 +1 @@", 2))
            self.assertIn("\033[31m", ui.diff_line("--- deleted", 3))
            self.assertIn("\033[32m", ui.diff_line("+++ added", 4))
            self.assertIn("\033[1m", ui.diff_line("+++ b/file", 1))
            self.assertFalse(terminal_ui.Terminal(io.StringIO()).color)
            for env in ({"NO_COLOR": ""}, {"TERM": "dumb"}):
                with patch.dict(os.environ, env):
                    self.assertFalse(terminal_ui.Terminal(tty).color)
            self.assertTrue(terminal_ui.Terminal(tty).color)
        self.assertEqual(terminal_ui.width("a中"), 3)
        self.assertEqual(terminal_ui.brief("中文示例", 5), "中文…")

    def test_terminal_subcommands_no_color_and_json_are_scoped(self) -> None:
        session, _ = self.make_session([response([{"type": "text", "text": "hello"}])])
        session.run_turn("test")
        with patch.dict(os.environ, {"TERM": "xterm"}), patch.object(
            terminal_ui, "_enable_vt", return_value=True
        ):
            os.environ.pop("NO_COLOR", None)
            for args in (
                ["--no-color", "sessions", "list"],
                ["sessions", "list", "--no-color"],
                ["sessions", "list", "--json"],
                ["sessions", "list"],
            ):
                tty = io.StringIO()
                tty.isatty = lambda: True
                with contextlib.redirect_stdout(tty):
                    self.assertEqual(native_cli.main([*args, "--project-root", str(self.project)]), 0)
                text = tty.getvalue()
                if "--json" in args:
                    self.assertEqual(json.loads(text)[0]["id"], session.session_id)
                self.assertEqual("\x1b[" in text, len(args) == 2)

    def test_terminal_tool_labels_do_not_echo_payloads(self) -> None:
        def label(name, values):
            return terminal_ui.tool_summary({"tool_name": name, "input_summary": json.dumps(values)})

        self.assertEqual(label("Read", {"file_path": "hello.txt"}), "Read hello.txt")
        self.assertEqual(label("Write", {"file_path": "out.txt", "content": "hidden"}), "Write out.txt")
        edit = label("Edit", {"file_path": "hello.txt", "old_string": "x", "new_string": "y"})
        self.assertIn("Edit hello.txt", edit)
        self.assertIn("+1 -1", edit)
        bash = label("Bash", {"command": "echo \x1b[31mtest\n" + "x" * 300})
        self.assertTrue(bash.startswith("Bash: echo"))
        self.assertTrue(bash.endswith("…"))
        self.assertNotIn("\x1b", bash)
        self.assertNotIn("\n", bash)
        self.assertEqual(terminal_ui.tool_summary(
            {"tool_name": "Write", "input_summary": '{"content": "secret…'}, "long.txt"
        ), "Write long.txt")

    def test_terminal_stream_wait_and_error_output(self) -> None:
        out, err = io.StringIO(), io.StringIO()
        out.isatty = err.isatty = lambda: True
        with (
            patch.dict(os.environ, {"TERM": "xterm", "NO_COLOR": "1"}),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            printer = native_cli._Printer()
            printer.begin_turn()
            self.assertIn("等待模型响应", err.getvalue())
            printer.on_text("检查")
            printer.on_tool_call({"type": TOOL_CALL, "data": {
                "tool_name": "Read", "input_summary": '{"file_path":"missing.txt"}'
            }})
            printer.on_gate_decision({"type": GATE_DECISION, "data": {
                "tool": "Read", "decision": "allow"
            }})
            printer.on_tool_result({"type": TOOL_RESULT, "data": {
                "tool_name": "Read", "is_error": True, "content": "文件不存在",
                "duration_ms": 15, "error_type": "not_found",
            }})
            printer.on_tool_result({"type": TOOL_RESULT, "data": {
                "tool_name": "Bash", "is_error": True, "returncode": 2,
                "content": "stdout:\nverbose output\nstderr:\n无法打开文件",
            }})
            printer.on_text("结束\n")
            printer.end_text()
        self.assertEqual(out.getvalue(), "检查\n结束\n")
        self.assertIn("\r", err.getvalue())
        self.assertIn("退出码 2", err.getvalue())
        self.assertIn("无法打开文件", err.getvalue())
        self.assertNotIn("verbose output", err.getvalue())
        self.assertNotIn("\033", err.getvalue())
        for fragment in ("Read missing.txt", "门禁放行", "失败", "文件不存在", "15 ms"):
            self.assertIn(fragment, err.getvalue())

    def test_terminal_prompt_requires_interactive_streams(self) -> None:
        session, _ = self.make_session([])
        config = ProviderConfig(base_url="http://example.test", model="fake-model")
        for interactive in (False, True):
            stdin, out, err = io.StringIO(), io.StringIO(), io.StringIO()
            stdin.isatty = out.isatty = lambda: interactive
            with (
                patch.dict(os.environ, {"TERM": "xterm", "NO_COLOR": "1"}),
                patch.object(sys, "stdin", stdin),
                contextlib.redirect_stdout(out),
                contextlib.redirect_stderr(err),
                patch("builtins.input", return_value="/quit") as read,
            ):
                rc = native_cli._run_repl(
                    {"session": session}, native_cli._Printer(), config, lambda sid: session,
                )
            self.assertEqual(rc, 0)
            read.assert_called_once_with("aigis❯ " if interactive else "")

    def test_terminal_noninteractive_request_and_turn_summary(self) -> None:
        session, _ = self.make_session([
            response([tool_use("Write", {"file_path": "out.txt", "content": "private" * 100}, "tu")]),
            response([{"type": "text", "text": "请确认"}], deltas=[("text", "请确认")]),
        ])
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc, result = native_cli._run_prompt(session, native_cli._Printer(), "写入", interactive=False)
        self.assertEqual(rc, 0)
        self.assertTrue(result.write_request)
        self.assertEqual(out.getvalue(), "请确认\n")
        for fragment in ("Write out.txt", "门禁拒绝", "单次运行已结束", "2 步", "工具 1",
                         "拒绝 1", "token 入 20 / 出 4"):
            self.assertIn(fragment, err.getvalue())
        for fragment in ("private", "等待模型", "\r", "\x1b", "/yes", "/no "):
            self.assertNotIn(fragment, err.getvalue())
        self.assertFalse((self.project / "out.txt").exists())

    def test_cli_stream_filter_hides_action_block(self) -> None:
        filt = native_cli._ActionBlockFilter()
        chunks = [
            "hello ",
            "```aigis",
            '-action\n{"action":',
            '"request-write"}\n```',
            " world",
        ]
        output = "".join(filt.feed(chunk) for chunk in chunks) + filt.flush()
        self.assertEqual(output, "hello  world")
        filt2 = native_cli._ActionBlockFilter()
        output2 = (
            filt2.feed("before\n")
            + filt2.feed('```aigis-action\n{"action":"request-write"}\n```')
            + filt2.flush()
        )
        self.assertEqual(output2, "before\n")
        interrupted = native_cli._ActionBlockFilter()
        visible = interrupted.feed('说明\n```aigis-action\n{"action":"request-write"')
        self.assertEqual(visible + interrupted.flush(), "说明\n")

    def test_cli_gate_without_reason_and_repl_help(self) -> None:
        session, _ = self.make_session([])
        err = io.StringIO()
        printer = native_cli._Printer()
        with contextlib.redirect_stderr(err):
            printer.on_gate_decision({
                "type": "gate_decision", "data": {"tool": "Read", "decision": "allow"}
            })
            with patch("builtins.input", side_effect=["/help", "/status", "/quit"]):
                native_cli._run_repl(
                    {"session": session}, printer,
                    ProviderConfig(base_url="http://example.test", model="fake-model"),
                    lambda sid: session,
                )
        output = err.getvalue()
        for label in ("放行", "/yes", "/no", "/diff [编号]", "/rollback [编号]", "/handoff", "fake-model"):
            self.assertIn(label, output)
        self.assertNotIn(session.session_id, output)
        self.assertNotIn(str(self.project), output)


    def test_cli_allow_writes_requires_prompt(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = native_cli.main(
                ["--allow-writes", "--project-root", str(self.project)]
            )
        self.assertEqual(rc, 2)
        self.assertIn("需搭配 -p", err.getvalue())

    def test_repl_bare_yes_confirms_write_request(self) -> None:
        nl = chr(10)
        block = (
            "准备创建 out.txt。" + nl + "```aigis-action" + nl
            + '{"action":"request-write","reason":"创建 out.txt"}' + nl + "```"
        )
        session, provider = self.make_session(
            [
                response([{"type": "text", "text": block}]),
                response(
                    [
                        tool_use(
                            "Write",
                            {"file_path": "out.txt", "content": "from repl" + nl},
                            "tu1",
                        )
                    ]
                ),
                response([{"type": "text", "text": "done"}], deltas=[("text", "done")]),
            ]
        )
        config = ProviderConfig(base_url="http://example.test", model="fake-model")
        holder = {"session": session}
        stdout = io.StringIO()
        stderr = io.StringIO()
        with patch("builtins.input", side_effect=["创建 out.txt", "/yes", "/quit"]):
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                rc = native_cli._run_repl(
                    holder,
                    native_cli._Printer(),
                    config,
                    lambda sid: session,
                )
        self.assertEqual(rc, 0)
        self.assertEqual(
            (self.project / "out.txt").read_text(encoding="utf-8"),
            "from repl" + nl,
        )
        self.assertIn("写入待批准", stderr.getvalue())
        self.assertIn("/yes", stderr.getvalue())
        self.assertIn("仅授权下一轮写入", stderr.getvalue())
        self.assertIn("创建 out.txt", stderr.getvalue())
        self.assertIn("已批准", stderr.getvalue())
        self.assertIn("/no", stderr.getvalue())
        self.assertIn("保持只读", stderr.getvalue())
        self.assertNotIn("--allow-writes", stderr.getvalue())
        self.assertNotIn("aigis-action", stdout.getvalue())
        self.assertIn("done", stdout.getvalue())
        changes = self.query_db("SELECT tool, path FROM changes")
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0]["tool"], "Write")
        self.assertEqual(changes[0]["path"], "out.txt")
        self.assertEqual(len(provider.requests), 3)

    def test_session_refs_and_resume_last(self) -> None:
        from aigis_cli.native_agent.commands import resolve_session_ref

        first, _ = self.make_session(
            [response([{"type": "text", "text": "one"}])],
            session_id="sess-one",
        )
        first.run_turn("first")
        second, _ = self.make_session(
            [response([{"type": "text", "text": "two"}])],
            session_id="sess-two",
        )
        second.run_turn("second")
        self.assertEqual(resolve_session_ref(self.project, "last"), "sess-two")
        self.assertEqual(resolve_session_ref(self.project, "1"), "sess-two")
        self.assertEqual(resolve_session_ref(self.project, "2"), "sess-one")
        self.assertEqual(resolve_session_ref(self.project, "sess-o"), "sess-one")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(
                native_cli.main(
                    ["sessions", "list", "--project-root", str(self.project)]
                ),
                0,
            )
        self.assertIn("最近更新", out.getvalue())
        self.assertRegex(out.getvalue(), r"1\. +native")
        self.assertRegex(out.getvalue(), r"2\. +native")
        self.assertNotIn("sess-one", out.getvalue())
        self.assertNotIn("sess-two", out.getvalue())

        resumed_provider = FakeProvider(
            [response([{"type": "text", "text": "resumed"}], deltas=[("text", "resumed")])]
        )
        fake_config = ProviderConfig(
            base_url="http://example.test", model="fake-model"
        )
        out = io.StringIO()
        err = io.StringIO()
        with patch.object(
            native_cli.ProviderConfig,
            "from_env",
            return_value=fake_config,
        ), patch.object(
            native_cli,
            "AnthropicMessagesProvider",
            lambda cfg: resumed_provider,
        ):
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = native_cli.main(
                    [
                        "--resume",
                        "last",
                        "--project-root",
                        str(self.project),
                        "-p",
                        "again",
                    ]
                )
        self.assertEqual(rc, 0)
        self.assertEqual(out.getvalue(), "resumed\n")
        self.assertIn("Aigis", err.getvalue())
        self.assertIn(str(self.project), err.getvalue())
        self.assertIn("fake-model", err.getvalue())
        self.assertIn("第 1 轮", err.getvalue())
        self.assertIn("只读", err.getvalue())
        self.assertNotIn("原生 Agent", err.getvalue())
        self.assertNotIn("等待模型", err.getvalue())
        self.assertNotIn("\x1b", err.getvalue())
        self.assertEqual(len(resumed_provider.requests), 1)
        sent = resumed_provider.requests[0]["messages"]
        self.assertEqual(sent[0], {"role": "user", "content": "second"})
        self.assertEqual(sent[-1], {"role": "user", "content": "again"})
        rows = self.query_db(
            "SELECT turn_index FROM turns WHERE conversation_id = ? ORDER BY turn_index",
            ("sess-two",),
        )
        self.assertEqual([row["turn_index"] for row in rows], [1, 2])

    def test_empty_change_states_changes_all_and_ambiguous_refs(self) -> None:
        old, _ = self.make_session(
            [
                response(
                    [
                        tool_use(
                            "Write",
                            {"file_path": "old.txt", "content": "x" + chr(10)},
                            "tu1",
                        )
                    ]
                ),
                response([{"type": "text", "text": "ok"}]),
            ],
            session_id="sess-old",
        )
        old.run_turn("old write", allow_writes=True)
        latest, _ = self.make_session(
            [response([{"type": "text", "text": "hi"}])],
            session_id="sess-new",
        )
        latest.run_turn("hi")

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = native_cli.main(["changes", "--project-root", str(self.project)])
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("当前会话没有变更记录。", text)
        self.assertIn("历史会话中还有 1 条变更", text)
        self.assertIn("changes --all", text)

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = native_cli.main(["diff", "--project-root", str(self.project)])
        self.assertEqual(rc, 0)
        self.assertIn("当前会话没有可查看的变更。", out.getvalue())

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = native_cli.main(["rollback", "--project-root", str(self.project)])
        self.assertEqual(rc, 0)
        self.assertIn("当前会话没有可回退的变更。", out.getvalue())

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = native_cli.main(
                ["changes", "--all", "--project-root", str(self.project)]
            )
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("所有会话最近变更", text)
        self.assertIn("old.txt", text)

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = native_cli.main(
                [
                    "changes",
                    "--all",
                    "--json",
                    "--project-root",
                    str(self.project),
                ]
            )
        self.assertEqual(rc, 0)
        groups = json.loads(out.getvalue())
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["conversation_id"], "sess-old")
        self.assertEqual(groups[0]["changes"][0]["path"], "old.txt")

        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = native_cli.main(
                [
                    "diff",
                    "2",
                    "--conversation-id",
                    "sess-old",
                    "--project-root",
                    str(self.project),
                ]
            )
        self.assertEqual(rc, 2)
        self.assertIn("没有第 2 条变更（当前共 1 条）", err.getvalue())

        amb, _ = self.make_session(
            [
                response(
                    [
                        tool_use(
                            "Write",
                            {"file_path": "a1.txt", "content": "1" + chr(10)},
                            "tu1",
                        )
                    ]
                ),
                response([{"type": "text", "text": "ok"}]),
                response(
                    [
                        tool_use(
                            "Write",
                            {"file_path": "a2.txt", "content": "2" + chr(10)},
                            "tu2",
                        )
                    ]
                ),
                response([{"type": "text", "text": "ok"}]),
            ],
            session_id="sess-amb",
        )
        amb.run_turn("first", allow_writes=True)
        amb.run_turn("second", allow_writes=True)
        conn = sqlite3.connect(str(state_db_path(self.project)))
        try:
            ids = [
                row[0]
                for row in conn.execute(
                    "SELECT id FROM changes WHERE conversation_id = ? ORDER BY created_at",
                    ("sess-amb",),
                )
            ]
            self.assertEqual(len(ids), 2)
            for index, change_id in enumerate(ids):
                conn.execute(
                    "UPDATE changes SET id = ? WHERE id = ?",
                    (f"aaaa{index}" + change_id[5:], change_id),
                )
            conn.commit()
        finally:
            conn.close()
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = native_cli.main(
                [
                    "diff",
                    "aaaa",
                    "--conversation-id",
                    "sess-amb",
                    "--project-root",
                    str(self.project),
                ]
            )
        self.assertEqual(rc, 2)
        self.assertIn("不唯一", err.getvalue())
        self.assertIn("#1", err.getvalue())
        self.assertIn("#2", err.getvalue())

    def test_repl_intercepts_external_aigis_command(self) -> None:
        session, provider = self.make_session(
            [
                response(
                    [{"type": "text", "text": "normal answer"}],
                    deltas=[("text", "normal answer")],
                )
            ]
        )
        holder = {"session": session}
        stdout = io.StringIO()
        stderr = io.StringIO()
        with patch(
            "builtins.input",
            side_effect=[
                'aigis --allow-writes -p "create x"',
                "aigis 是什么",
                "/quit",
            ],
        ):
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                rc = native_cli._run_repl(
                    holder,
                    native_cli._Printer(),
                    ProviderConfig(base_url="http://example.test", model="fake-model"),
                    lambda sid: session,
                )
        self.assertEqual(rc, 0)
        self.assertIn("外部启动命令", stderr.getvalue())
        self.assertIn("normal answer", stdout.getvalue())
        self.assertEqual(len(provider.requests), 1)
        self.assertEqual(
            provider.requests[0]["messages"][-1],
            {"role": "user", "content": "aigis 是什么"},
        )

    def test_repl_yes_records_structured_pending_and_audit(self) -> None:
        session, _ = self.make_session(
            [
                response(
                    [
                        tool_use(
                            "Write",
                            {"file_path": "out.txt", "content": "x" + chr(10)},
                            "tu1",
                        )
                    ]
                ),
                response([{"type": "text", "text": "请确认写入"}]),
                response(
                    [
                        tool_use(
                            "Write",
                            {"file_path": "out.txt", "content": "x" + chr(10)},
                            "tu2",
                        )
                    ]
                ),
                response([{"type": "text", "text": "done"}], deltas=[("text", "done")]),
            ]
        )
        holder = {"session": session}
        stdout = io.StringIO()
        stderr = io.StringIO()
        with patch("builtins.input", side_effect=["写 out.txt", "/yes", "/quit"]):
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                rc = native_cli._run_repl(
                    holder,
                    native_cli._Printer(),
                    ProviderConfig(base_url="http://example.test", model="fake-model"),
                    lambda sid: session,
                )
        self.assertEqual(rc, 0)
        self.assertEqual(
            (self.project / "out.txt").read_text(encoding="utf-8"), "x" + chr(10)
        )
        events = self.query_db(
            "SELECT type, data_json FROM events WHERE conversation_id = ? ORDER BY seq",
            ("test-session",),
        )
        approvals = [
            json.loads(event["data_json"])
            for event in events
            if event["type"] == "write_approval"
        ]
        self.assertEqual(len(approvals), 1)
        approval = approvals[0]
        self.assertTrue(approval["approved"])
        self.assertEqual(approval["approved_by"], "user")
        self.assertEqual(approval["denied_tools"], ["Write"])
        self.assertEqual(approval["targets"], ["out.txt"])
        self.assertIn("拒绝  Write out.txt", stderr.getvalue())
        self.assertIn("门禁拒绝", stderr.getvalue())
        self.assertIn("门禁放行", stderr.getvalue())
        self.assertNotIn(approval["pending_id"], stderr.getvalue())
        self.assertTrue(approval["pending_id"])
        self.assertEqual(approval["requested_turn_index"], 1)
        self.assertEqual(approval["scope"], "turn")
        self.assertEqual(approval["source"], "tool_denied")

    def test_repl_no_and_expired_pending_clear_without_writing(self) -> None:
        nl = chr(10)
        block = (
            "请确认。" + nl + "```aigis-action" + nl
            + '{"action":"request-write","reason":"创建 out.txt"}' + nl + "```"
        )
        session, provider = self.make_session(
            [response([{"type": "text", "text": block}])]
        )
        holder = {"session": session}
        stdout = io.StringIO()
        stderr = io.StringIO()
        with patch("builtins.input", side_effect=["创建 out.txt", "/no", "/yes", "/quit"]):
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                rc = native_cli._run_repl(
                    holder,
                    native_cli._Printer(),
                    ProviderConfig(base_url="http://example.test", model="fake-model"),
                    lambda sid: session,
                )
        self.assertEqual(rc, 0)
        self.assertFalse((self.project / "out.txt").exists())
        self.assertIn("已取消待写入请求", stderr.getvalue())
        self.assertIn("当前没有待确认的写入请求", stderr.getvalue())
        self.assertEqual(len(provider.requests), 1)
        events = self.query_db(
            "SELECT type, data_json FROM events WHERE conversation_id = ? ORDER BY seq",
            ("test-session",),
        )
        approvals = [
            json.loads(event["data_json"])
            for event in events
            if event["type"] == "write_approval"
        ]
        self.assertEqual(len(approvals), 1)
        self.assertFalse(approvals[0]["approved"])
        self.assertEqual(approvals[0]["note"], "rejected")

        session2, provider2 = self.make_session(
            [response([{"type": "text", "text": block}])],
            session_id="test-expired",
        )
        holder2 = {"session": session2}
        stdout2 = io.StringIO()
        stderr2 = io.StringIO()
        with patch.object(native_cli, "PENDING_TTL_SECONDS", 0):
            with patch("builtins.input", side_effect=["创建 out.txt", "/yes", "/quit"]):
                with contextlib.redirect_stdout(stdout2), contextlib.redirect_stderr(stderr2):
                    rc2 = native_cli._run_repl(
                        holder2,
                        native_cli._Printer(),
                        ProviderConfig(
                            base_url="http://example.test", model="fake-model"
                        ),
                        lambda sid: session2,
                    )
        self.assertEqual(rc2, 0)
        self.assertFalse((self.project / "out.txt").exists())
        self.assertIn("已过期", stderr2.getvalue())
        self.assertEqual(len(provider2.requests), 1)

    def test_bash_tool_runner_policy_timeout_cancel_and_secrets(self) -> None:
        from aigis_cli.native_agent.bash_runner import run_bash_command

        registry = build_native_registry()
        context = ToolContext(project_root=self.project)
        bash = registry.get("Bash")
        assert bash is not None
        ok = bash.execute({"command": "echo hi > bash_out.txt"}, context)
        self.assertFalse(ok.is_error)
        self.assertEqual(ok.metadata["exit_code"], 0)
        self.assertEqual(
            (self.project / "bash_out.txt").read_text(encoding="utf-8"),
            "hi" + chr(10),
        )
        denied = bash.execute({"command": 'python -c "print(1)"'}, context)
        self.assertTrue(denied.is_error)
        self.assertIn("policy_code", denied.metadata)

        timed_out = run_bash_command(
            "sleep 5", cwd=self.project, timeout_seconds=1
        )
        self.assertTrue(timed_out["timed_out"])
        self.assertLess(timed_out["duration_ms"], 4500)
        self.assertNotEqual(timed_out["exit_code"], 0)

        cancel_event = threading.Event()
        cancel_event.set()
        cancelled = run_bash_command(
            "echo hi", cwd=self.project, cancel_event=cancel_event
        )
        self.assertTrue(cancelled["cancelled"])
        self.assertEqual(cancelled["exit_code"], -1)

        with patch.dict(
            os.environ, {"ANTHROPIC_AUTH_TOKEN": "super-secret-token-123"}
        ):
            secret = run_bash_command(
                'echo "$ANTHROPIC_AUTH_TOKEN"', cwd=self.project
            )
        self.assertNotIn("super-secret-token-123", secret["stdout"])
        self.assertEqual(secret["stdout"].strip(), "")

    def test_writable_bash_captures_group_changes_and_rollback(self) -> None:
        session, _ = self.make_session(
            [
                response(
                    [
                        tool_use(
                            "Bash",
                            {
                                "command": (
                                    "echo hello > bash1.txt && echo world > bash2.txt"
                                )
                            },
                            "tu1",
                        )
                    ]
                ),
                response([{"type": "text", "text": "done"}]),
            ]
        )
        result = session.run_turn("create two files", allow_writes=True)
        self.assertEqual(result.exit_reason, "completed")
        self.assertFalse(result.write_request)
        self.assertEqual(
            (self.project / "bash1.txt").read_text(encoding="utf-8"),
            "hello" + chr(10),
        )
        self.assertEqual(
            (self.project / "bash2.txt").read_text(encoding="utf-8"),
            "world" + chr(10),
        )
        changes = self.query_db("SELECT * FROM changes ORDER BY path")
        self.assertEqual(len(changes), 2)
        self.assertTrue(all(row["tool"] == "Bash" for row in changes))
        self.assertEqual({row["path"] for row in changes}, {"bash1.txt", "bash2.txt"})
        self.assertTrue(changes[0]["group_id"])
        self.assertEqual(changes[0]["group_id"], changes[1]["group_id"])
        events = self.events(session)
        file_changes = [e for e in events if e["type"] == "file_changed"]
        self.assertEqual(len(file_changes), 2)
        self.assertTrue(
            any(e["data"].get("error_type") is None for e in events if e["type"] == "tool_result")
        )
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = native_cli.main(
                ["rollback", "1", "--project-root", str(self.project)]
            )
        self.assertEqual(rc, 0)
        self.assertIn("已回退 2 个文件", out.getvalue())
        self.assertFalse((self.project / "bash1.txt").exists())
        self.assertFalse((self.project / "bash2.txt").exists())
        rows = self.query_db("SELECT * FROM changes ORDER BY created_at")
        self.assertEqual(len(rows), 4)
        reverts = [row for row in rows if row["tool"] == "Revert"]
        self.assertEqual(len(reverts), 2)
        self.assertTrue(all(row["actor"] == "user" for row in reverts))
        self.assertTrue(all(row["group_id"] for row in reverts))

    def test_repl_yes_approves_bash_and_audits_command_target(self) -> None:
        session, _ = self.make_session(
            [
                response(
                    [
                        tool_use(
                            "Bash",
                            {"command": "echo hi > via_bash.txt"},
                            "tu1",
                        )
                    ]
                ),
                response([{"type": "text", "text": "need write"}]),
                response(
                    [
                        tool_use(
                            "Bash",
                            {"command": "echo hi > via_bash.txt"},
                            "tu2",
                        )
                    ]
                ),
                response([{"type": "text", "text": "done"}], deltas=[("text", "done")]),
            ]
        )
        holder = {"session": session}
        stdout = io.StringIO()
        stderr = io.StringIO()
        with patch("builtins.input", side_effect=["run bash", "/yes", "/quit"]):
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                rc = native_cli._run_repl(
                    holder,
                    native_cli._Printer(),
                    ProviderConfig(base_url="http://example.test", model="fake-model"),
                    lambda sid: session,
                )
        self.assertEqual(rc, 0)
        self.assertEqual(
            (self.project / "via_bash.txt").read_text(encoding="utf-8"),
            "hi" + chr(10),
        )
        events = self.query_db(
            "SELECT type, data_json FROM events WHERE conversation_id = ? ORDER BY seq",
            ("test-session",),
        )
        approvals = [
            json.loads(event["data_json"])
            for event in events
            if event["type"] == "write_approval"
        ]
        self.assertEqual(len(approvals), 1)
        self.assertTrue(approvals[0]["approved"])
        self.assertEqual(approvals[0]["denied_tools"], ["Bash"])
        self.assertEqual(
            approvals[0]["targets"], ["<shell> echo hi > via_bash.txt"]
        )

    def test_writable_bash_denied_by_policy_has_no_changes(self) -> None:
        session, _ = self.make_session(
            [
                response(
                    [
                        tool_use(
                            "Bash",
                            {"command": 'python -c "print(1)"'},
                            "tu1",
                        )
                    ]
                ),
                response([{"type": "text", "text": "denied"}]),
            ]
        )
        result = session.run_turn("run inline python", allow_writes=True)
        self.assertEqual(result.exit_reason, "completed")
        self.assertEqual(result.denials, 1)
        self.assertFalse(result.write_request)
        events = self.events(session)
        gates = [e for e in events if e["type"] == "gate_decision"]
        self.assertEqual(gates[0]["data"]["decision"], "deny")
        self.assertEqual(self.query_db("SELECT COUNT(*) AS n FROM changes")[0]["n"], 0)

    def test_conversation_backend_field_and_legacy_migration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state_dir = root / ".aigis"
            state_dir.mkdir()
            conn = sqlite3.connect(str(state_dir / "conversations.db"))
            conn.execute(
                "CREATE TABLE conversations ("
                "id TEXT PRIMARY KEY, title TEXT NOT NULL, "
                "created_at TEXT NOT NULL, updated_at TEXT NOT NULL, "
                "claude_session_id TEXT NOT NULL, session_ready INTEGER NOT NULL DEFAULT 0, "
                "rebuilt INTEGER NOT NULL DEFAULT 0, focus_root TEXT)"
            )
            conn.execute(
                "INSERT INTO conversations VALUES ("
                "'legacy', 'old', '2026-01-01T00:00:00+00:00', "
                "'2026-01-01T00:00:00+00:00', 'legacy', 0, 0, NULL)"
            )
            conn.commit()
            conn.close()
            store = ConversationStore(root)
            try:
                legacy = store.get_conversation("legacy")
                self.assertIsNotNone(legacy)
                self.assertEqual(legacy["backend"], "claude-code")
                native = store.create_conversation(
                    conversation_id="native-1", backend="native"
                )
                self.assertEqual(native["backend"], "native")
                self.assertEqual(
                    store.get_conversation("native-1")["backend"], "native"
                )
                default = store.create_conversation(conversation_id="default-1")
                self.assertEqual(default["backend"], "claude-code")
                self.assertTrue(
                    store.set_conversation_backend("default-1", "native")
                )
                self.assertEqual(
                    store.get_conversation("default-1")["backend"], "native"
                )
                with self.assertRaises(ValueError):
                    store.create_conversation(
                        conversation_id="bad", backend="bad backend"
                    )
            finally:
                store.close()

    def test_readonly_tools_behave_and_validate(self) -> None:
        registry = build_readonly_registry()
        context = ToolContext(project_root=self.project)
        read = registry.get("Read")
        glob_tool = registry.get("Glob")
        grep = registry.get("Grep")
        assert read is not None and glob_tool is not None and grep is not None

        with self.assertRaises(ToolValidationError):
            validate_tool_input(read, {"offset": 1})
        with self.assertRaises(ToolValidationError):
            validate_tool_input(read, {"file_path": "hello.txt", "limit": "two"})
        with self.assertRaises(ToolValidationError):
            validate_tool_input(read, {"file_path": "hello.txt", "unknown": 1})

        read_result = read.execute({"file_path": "hello.txt", "offset": 2, "limit": 1}, context)
        self.assertFalse(read_result.is_error)
        self.assertEqual(read_result.output, "2: line2")
        self.assertFalse(read_result.truncated)
        partial = read.execute({"file_path": "hello.txt", "offset": 1, "limit": 1}, context)
        self.assertTrue(partial.truncated)
        self.assertIn("1: line1", partial.output)
        self.assertIn("showing lines 1-1 of 2", partial.output)

        glob_result = glob_tool.execute({"pattern": "**/*.py"}, context)
        self.assertFalse(glob_result.is_error)
        self.assertIn("sub/a.py", glob_result.output)
        self.assertNotIn(".git/config", glob_result.output)
        no_root_match = glob_tool.execute({"pattern": "*.py"}, context)
        self.assertEqual(no_root_match.output, "No files matched.")
        (self.project / "root_level.py").write_text("x = 1" + chr(10), encoding="utf-8")
        deep_glob_root = glob_tool.execute({"pattern": "**/*.py"}, context)
        self.assertIn("root_level.py", deep_glob_root.output)
        self.assertIn("sub/a.py", deep_glob_root.output)
        shallow = glob_tool.execute({"pattern": "*.py"}, context)
        self.assertEqual(shallow.output, "root_level.py")
        root_only = glob_tool.execute({"pattern": "*"}, context)
        self.assertIn("hello.txt", root_only.output)
        self.assertIn("root_level.py", root_only.output)
        self.assertNotIn("sub/a.py", root_only.output)

        grep_result = grep.execute({"pattern": "print", "path": "."}, context)
        self.assertFalse(grep_result.is_error)
        self.assertIn("sub/a.py:1: print('hi')", grep_result.output)

        denied = read.execute({"file_path": "../outside.txt"}, context)
        self.assertTrue(denied.is_error)
        self.assertNotIn("secret-outside", denied.output)

        binary = self.project / "binary.bin"
        binary.write_bytes(b"\x00\x01\x02")
        self.assertTrue(read.execute({"file_path": "binary.bin"}, context).is_error)

    def test_sse_parser_handles_text_tool_use_bad_json_and_usage(self) -> None:
        sse = [
            "event: message_start\n",
            'data: {"type":"message_start","message":{"model":"test-model","usage":{"input_tokens":12,"cache_read_input_tokens":3,"cache_creation_input_tokens":2}}}\n',
            "\n",
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n",
            "\n",
            'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}\n',
            "\n",
            'data: {"type":"content_block_stop","index":0}\n',
            "\n",
            'data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"tu1","name":"Read","input":{}}}\n',
            "\n",
            'data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\\"file_path\\":"}}\n',
            "\n",
            'data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"\\"a.txt\\"}"}}\n',
            "\n",
            'data: {"type":"content_block_stop","index":1}\n',
            "\n",
            'data: {"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"tu2","name":"Grep","input":{}}}\n',
            "\n",
            'data: {"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\\"pattern\\": \\"x\\""}}\n',
            "\n",
            'data: {"type":"content_block_stop","index":2}\n',
            "\n",
            'data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":9}}\n',
            "\n",
            'data: {"type":"message_stop"}\n',
            "\n",
        ]
        deltas: list[str] = []
        complete = None
        for item in parse_sse_lines(sse):
            if isinstance(item, TextDelta):
                deltas.append(item.text)
            elif isinstance(item, StreamComplete):
                complete = item.response
        self.assertEqual(deltas, ["Hello"])
        self.assertIsNotNone(complete)
        assert complete is not None
        self.assertEqual(complete.finish_reason, "tool_use")
        self.assertEqual(complete.model, "test-model")
        self.assertEqual(complete.usage.input_tokens, 12)
        self.assertEqual(complete.usage.output_tokens, 9)
        self.assertEqual(complete.usage.cache_read_tokens, 3)
        self.assertEqual(complete.usage.cache_creation_tokens, 2)
        self.assertEqual(complete.content[0], {"type": "text", "text": "Hello"})
        self.assertEqual(complete.content[1]["input"], {"file_path": "a.txt"})
        self.assertEqual(complete.content[2]["input"], {})
        self.assertIn("input_error", complete.content[2])

    def test_provider_retry_and_auth_error(self) -> None:
        sse = [
            'data: {"type":"message_start","message":{"model":"m","usage":{"input_tokens":1}}}\n',
            "\n",
            'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n',
            "\n",
            'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}\n',
            "\n",
            'data: {"type":"content_block_stop","index":0}\n',
            "\n",
            'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}\n',
            "\n",
            'data: {"type":"message_stop"}\n',
            "\n",
        ]

        class FakeHTTPResponse:
            def __init__(self, lines: list[str], content_type: str = "text/event-stream") -> None:
                self._lines = lines
                self.headers = {"Content-Type": content_type}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def __iter__(self):
                return iter(self._lines)

            def read(self):
                return "".join(self._lines).encode("utf-8")

        config = ProviderConfig(
            base_url="https://example.test",
            model="m",
            api_key="test-key",
            max_retries=1,
            retry_backoff=0.0,
        )
        provider = AnthropicMessagesProvider(config)
        with patch(
            "urllib.request.urlopen",
            side_effect=[urllib.error.URLError("boom"), FakeHTTPResponse(sse)],
        ) as mocked:
            items = list(
                provider.stream(
                    system="s",
                    messages=[{"role": "user", "content": "hi"}],
                    tools=[],
                )
            )
        self.assertEqual(mocked.call_count, 2)
        texts = [item.text for item in items if isinstance(item, TextDelta)]
        self.assertEqual(texts, ["hi"])
        self.assertTrue(any(isinstance(item, StreamComplete) for item in items))

        http_error = urllib.error.HTTPError(
            "https://example.test/v1/messages",
            401,
            "Unauthorized",
            hdrs=None,
            fp=io.BytesIO(
                b'{"error":{"type":"authentication_error","message":"bad key"}}'
            ),
        )
        with patch("urllib.request.urlopen", side_effect=[http_error]) as mocked:
            with self.assertRaises(ProviderError) as caught:
                list(provider.stream(system="s", messages=[{"role": "user", "content": "hi"}]))
        self.assertEqual(mocked.call_count, 1)
        self.assertEqual(caught.exception.error_type, "auth_error")
        self.assertEqual(caught.exception.retry_count, 0)


    def test_tui_header_transcript_and_pending_render(self) -> None:
        from types import SimpleNamespace
        from aigis_cli.native_agent import tui as tui_mod

        first, second = tui_mod.build_header_lines(
            project_root=self.project,
            model="deepseek-flash",
            turn_index=3,
            access_mode="read_only",
            busy=False,
            pending={"_expired": False},
            width=100,
        )
        header = first + chr(10) + second
        self.assertIn("Aigis", header)
        self.assertIn(str(self.project), header)
        self.assertIn("deepseek-flash", header)
        self.assertIn("第 3 轮", header)
        self.assertIn("只读", header)
        self.assertIn("就绪", header)
        self.assertIn("写入待批准", header)
        self.assertNotIn("原生 Agent", header)

        pending = {
            "reason": "更新 hello.txt",
            "denied_tools": ["Write"],
            "targets": ["hello.txt"],
            "expires_at": 2000,
        }
        active = tui_mod.pending_lines(pending, width=100, now=1000)
        self.assertIsNotNone(active)
        self.assertIn("/yes", active[1])
        self.assertIn("/no", active[1])
        expired = tui_mod.pending_lines(pending, width=100, now=3000)
        self.assertIsNotNone(expired)
        self.assertIn("过期", expired[0])

        model = tui_mod.TranscriptModel()
        model.add_user("读取 hello.txt")
        model.append_assistant("处理中")
        model.finish_assistant()
        model.add_tool_call({
            "tool_use_id": "t1",
            "tool_name": "Read",
            "input_summary": '{"file_path":"hello.txt"}',
        })
        model.update_gate({
            "tool_use_id": "t1",
            "tool": "Read",
            "decision": "allow",
            "target": "hello.txt",
        })
        model.update_tool_result({
            "tool_use_id": "t1",
            "tool_name": "Read",
            "is_error": False,
            "content": "line1",
            "duration_ms": 12,
        })
        model.append_assistant("**完成**")
        model.finish_assistant()
        model.add_turn_footer(SimpleNamespace(
            turn_index=3,
            exit_reason="completed",
            steps=2,
            tool_calls=1,
            denials=0,
            duration_ms=120,
            usage_totals={"input_tokens": 10, "output_tokens": 5},
        ))
        rendered = model.plain_text(100)
        for fragment in (
            "读取 hello.txt",
            "Read hello.txt",
            "门禁放行",
            "完成",
            "line1",
            "第 3 轮",
            "2 步",
            "token 入 10 / 出 5",
        ):
            self.assertIn(fragment, rendered)
        self.assertNotIn("原生 Agent", rendered)
        self.assertNotIn("未知工具", rendered)

        filt = tui_mod._ActionFilter()
        pieces = (
            filt.feed("before ```aigis-action")
            + filt.feed('{"action":"request-write"}``` after')
            + filt.flush()
        )
        self.assertEqual(pieces, "before  after")

    def _make_tui(self):
        from types import SimpleNamespace
        from aigis_cli.native_agent import tui

        session = SimpleNamespace(
            project_root=self.project, session_id="current",
            status=lambda: {"turn_index": 5, "access_mode": "read_only"},
        )
        with patch.object(Path, "home", return_value=self.base):
            return tui.AigisTui(
                session_holder={"session": session}, session_factory=lambda _: session,
                provider_config=SimpleNamespace(model="模型" * 40),
                project_root=self.project,
            )

    def test_tui_completion_float_keys_and_cancel(self) -> None:
        from prompt_toolkit.document import Document
        from prompt_toolkit.formatted_text import fragment_list_to_text
        from prompt_toolkit.keys import Keys
        from prompt_toolkit.layout import FloatContainer
        from types import SimpleNamespace

        ui = self._make_tui()
        self.assertIsInstance(ui.body, FloatContainer)
        self.assertIs(ui.body.content, ui.transcript_window)

        def key(code):
            binding = ui._bindings.get_bindings_for_keys((code,))[-1]
            binding.handler(SimpleNamespace(key_sequence=[SimpleNamespace(key=code)]))

        buffer = ui.input_area.buffer
        buffer.document = Document("/", 1)
        menu = ui._render_menu()
        self.assertIn("查看命令", fragment_list_to_text(menu))
        self.assertTrue(any("menu-selected" in style for style, _ in menu))
        key(Keys.Down)
        self.assertEqual(buffer.text, "/")
        self.assertEqual(ui._menu.items[ui._menu.index].ref, "/status")
        key(Keys.ControlI)
        self.assertEqual(buffer.text, "/status")
        self.assertIsNone(ui._menu)
        buffer.document = Document("/re", 3)
        self.assertEqual([item.ref for item in ui._menu.items], ["/resume"])
        key(Keys.Escape)
        self.assertIsNone(ui._menu)
        self.assertEqual(buffer.text, "/re")
        buffer.document = Document("/res", 4)
        key(Keys.ControlM)
        self.assertEqual(buffer.text, "/resume")
        self.assertIsNone(ui._menu)
        buffer.document = Document("/resume 2", 9)
        self.assertIsNone(ui._menu)

    def test_tui_session_picker_preserves_input_and_uses_selected_id(self) -> None:
        from aigis_cli.native_agent import commands
        from prompt_toolkit.document import Document
        from prompt_toolkit.formatted_text import fragment_list_to_text
        from prompt_toolkit.keys import Keys

        ui = self._make_tui()
        sessions = [
            dict(conversation_id=f"session-{i}", title=f"设计稿 {i}", backend="native",
                 updated_at="2026-12-25T09:30:00", message_count=17)
            for i in range(1, 14)
        ]
        with patch.object(commands, "list_conversations", return_value=sessions), patch.object(
            commands, "resolve_session_ref", side_effect=ValueError("测试停止切换")
        ) as resolve:
            ui.input_area.buffer.document = Document("/resume", 7)
            ui._submit()
            resolve.assert_not_called()
            menu = fragment_list_to_text(ui._render_menu())
            for part in ("设计稿 1", "2026-12-25 09:30", "17 条", "native"):
                self.assertIn(part, menu)
            ui._menu.move(1)
            ui._bindings.get_bindings_for_keys((Keys.Escape,))[-1].handler(None)
            self.assertIsNone(ui._menu)
            self.assertEqual(ui.input_area.buffer.document, Document("/resume", 7))
            ui._submit()
            ui._menu.number("1")
            ui._menu.number("2")
            self.assertIn("设计稿 12", fragment_list_to_text(ui._render_menu()))
            resolve.assert_not_called()
            ui._accept_menu()
            resolve.assert_called_once_with(self.project, "session-12")
            self.assertEqual(ui.input_area.text, "")
            for ref in ("2", "latest"):
                ui._handle_line("/resume " + ref)
                resolve.assert_called_with(self.project, ref)
                self.assertIsNone(ui._menu)

            with patch.object(commands, "cmd_trace_show", return_value=0) as trace:
                ui._handle_line("/trace")
                ui._menu.move(1)
                ui._accept_menu()
                trace.assert_called_with(self.project, "session-2", limit=50)
                ui._handle_line("/trace 3")
                trace.assert_called_with(self.project, "3", limit=50)

    def test_tui_change_picker_defers_rollback_and_keeps_flags(self) -> None:
        from aigis_cli.native_agent import commands

        ui = self._make_tui()
        changes = [
            dict(id="change-a", path="src/a.py", can_revert=False),
            dict(id="change-b", path="src/b.py", tool="Write", can_revert=True),
        ]
        with patch.object(commands, "state_db_path", return_value=Path(__file__)), patch.object(
            commands, "ConversationStore"
        ) as store, patch.object(commands, "cmd_rollback", return_value=0) as rollback, patch.object(
            commands, "cmd_diff", return_value=0
        ) as diff:
            store.return_value.list_changes.return_value = changes
            ui._handle_line("/rollback --force --json")
            store.return_value.list_changes.assert_called_once_with("current", limit=200)
            store.return_value.close.assert_called_once()
            ui._menu.number("9")
            ui._accept_menu()
            self.assertTrue(ui._menu.invalid_number)
            ui._menu.number("2")
            rollback.assert_not_called()
            changes.reverse()
            ui._accept_menu()
            rollback.assert_called_once_with(
                "change-b", self.project, conversation_id="current", force=True, as_json=True,
            )
            ui._handle_line("/diff")
            diff.assert_not_called()
            ui._accept_menu()
            diff.assert_called_once_with(
                "change-b", self.project, conversation_id="current", as_json=False,
            )
            ui._handle_line("/diff 2")
            diff.assert_called_with("2", self.project, conversation_id="current", as_json=False)
            ui._handle_line("/rollback 1")
            rollback.assert_called_with(
                "1", self.project, conversation_id="current", force=False, as_json=False,
            )
            changes.clear()
            ui._handle_line("/rollback")
            self.assertIsNone(ui._menu)
            self.assertEqual(rollback.call_count, 2)
            self.assertIn("没有变更记录", ui.model.plain_text())

    def test_tui_cell_width_pending_and_monochrome(self) -> None:
        from prompt_toolkit.document import Document
        from prompt_toolkit.formatted_text import fragment_list_to_text
        from prompt_toolkit.utils import get_cwidth
        from aigis_cli.native_agent import tui

        with patch.dict(os.environ, {"NO_COLOR": "1"}):
            ui = self._make_tui()
        self.assertTrue(ui.monochrome)
        self.assertTrue(ui._style.get_attrs_for_style_str("class:menu-selected").reverse)
        ui.project_root = self.project / ("目录" * 50) / "项目"
        ui.model.set_pending(dict(expires_at=time.time() + 600, reason="写入" * 80))
        ui.input_area.buffer.document = Document("/", 1)
        for width, rows in ((80, 24), (120, 24), (32, 8)):
            with patch.object(ui, "_current_size", return_value=(width, rows)):
                for render in (ui._render_header, ui._render_menu, ui._render_pending, ui._render_status):
                    lines = fragment_list_to_text(render()).splitlines()
                    self.assertTrue(all(get_cwidth(line) <= width for line in lines), lines)
                header = fragment_list_to_text(ui._render_header())
                self.assertIn("项目", header)
                self.assertIn("写入待批准", header)
                self.assertLessEqual(ui._menu_height() + ui._input_height() + 5, rows)
                self.assertIn("›", fragment_list_to_text(ui._render_menu()))
        ui.model.add_tool_call({"tool_name": "Write", "tool_use_id": "t"})
        ui.model.update_gate({"tool_use_id": "t", "decision": "deny", "aigisCode": "read_only_turn"})
        ui.model.render_lines(80, monochrome=False)
        plain = "\n".join(ui.model.render_lines(80, monochrome=True))
        self.assertIn("门禁拒绝", plain)
        self.assertIn("只读", plain)
        self.assertNotIn("\x1b", plain)
        self.assertNotIn("📋", fragment_list_to_text(ui._render_pending()))

    def test_tui_turn_worker_updates_transcript_and_pending(self) -> None:
        from types import SimpleNamespace
        from aigis_cli.native_agent import tui as tui_mod

        seen = {}

        class FakeTuiSession:
            session_id = "sess-tui"
            project_root = self.project
            trajectory_path = self.project / ".aigis" / "missing-trajectory.jsonl"

            def status(self):
                return {"turn_index": 1, "access_mode": "read_only"}

            def clear_cancel(self):
                seen["cleared"] = True

            def cancel(self):
                seen["cancelled"] = True

            def close(self):
                pass

            def record_event(self, *args, **kwargs):
                seen.setdefault("events", []).append((args, kwargs))

            def run_turn(
                self,
                text,
                allow_writes=False,
                on_text=None,
                on_tool_call=None,
                on_tool_result=None,
                on_gate_decision=None,
            ):
                seen["text"] = text
                seen["allow_writes"] = allow_writes
                on_text("先读取文件")
                on_tool_call({"data": {
                    "tool_use_id": "t1",
                    "tool_name": "Read",
                    "input_summary": '{"file_path":"a.txt"}',
                }})
                on_gate_decision({"data": {
                    "tool_use_id": "t1",
                    "tool": "Read",
                    "decision": "allow",
                    "target": "a.txt",
                }})
                on_tool_result({"data": {
                    "tool_use_id": "t1",
                    "tool_name": "Read",
                    "is_error": False,
                    "content": "ok",
                    "duration_ms": 5,
                }})
                on_text("读取完成")
                return SimpleNamespace(
                    turn_index=1,
                    exit_reason="completed",
                    steps=2,
                    tool_calls=1,
                    denials=0,
                    duration_ms=20,
                    error=None,
                    write_request=True,
                    write_request_reason="更新 a.txt",
                    permission_denials=[{"tool_name": "Write", "target": "a.txt"}],
                    usage_totals={"input_tokens": 10, "output_tokens": 5},
                )

        session = FakeTuiSession()
        tui = tui_mod.AigisTui(
            session_holder={"session": session},
            session_factory=lambda sid: session,
            provider_config=SimpleNamespace(model="fake-model"),
            project_root=self.project,
            monochrome=True,
        )
        tui._handle_line("读取 a.txt")
        self.assertIsNotNone(tui._worker)
        tui._worker.join(timeout=3)
        self.assertFalse(tui._busy)
        self.assertEqual(seen["text"], "读取 a.txt")
        self.assertFalse(seen["allow_writes"])
        self.assertTrue(seen["cleared"])
        self.assertIsNotNone(tui.model.pending)
        self.assertEqual(tui.model.pending["reason"], "更新 a.txt")
        self.assertEqual(tui.model.pending["denied_tools"], ["Write"])
        rendered = tui.model.plain_text(100)
        for fragment in (
            "读取 a.txt",
            "先读取文件",
            "读取完成",
            "Read a.txt",
            "门禁放行",
            "第 1 轮",
            "token 入 10 / 出 5",
        ):
            self.assertIn(fragment, rendered)
        self.assertNotIn("原生 Agent", rendered)

    def test_tui_cli_dispatch_and_non_tty_error(self) -> None:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = native_cli.main(
                ["--ui", "tui", "--project-root", str(self.project)]
            )
        self.assertEqual(rc, 2)
        self.assertIn("TUI", err.getvalue())

        fake_config = ProviderConfig(
            base_url="http://example.test", model="fake-model"
        )
        called = {}
        stdin, stdout, stderr = io.StringIO(), io.StringIO(), io.StringIO()
        stdin.isatty = stdout.isatty = lambda: True
        stderr.isatty = lambda: False

        def fake_run_tui(**kwargs):
            called.update(kwargs)
            return 0

        with patch.dict(os.environ, {"TERM": "xterm"}):
            with patch.object(
                native_cli.ProviderConfig, "from_env", return_value=fake_config
            ), patch.object(
                native_cli,
                "AnthropicMessagesProvider",
                lambda cfg: FakeProvider([]),
            ), patch(
                "aigis_cli.native_agent.tui.run_tui", fake_run_tui
            ), patch.object(
                sys, "stdin", stdin
            ), patch.object(
                sys, "stdout", stdout
            ), patch.object(
                sys, "stderr", stderr
            ):
                rc = native_cli.main(["--project-root", str(self.project)])
        self.assertEqual(rc, 0)
        self.assertEqual(called["project_root"], self.project.resolve())
        self.assertEqual(called["provider_config"].model, "fake-model")
        self.assertIn("session", called["session_holder"])

if __name__ == "__main__":
    unittest.main()
