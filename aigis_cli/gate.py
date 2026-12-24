"""Turn-scoped write gate built on the v3 runtime contract.

v1.0.1 uses the v3 state machine and its single-turn write lease, but keeps
Aigis's conversation/session index separate from v3's long-task memory.
For now the gate uses an in-memory memory backend; the conversation index and
long-term memory routing are layered on later.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from aigis_cli._longrun.memory_client import InMemoryBackend
from aigis_cli._longrun.state_machine import StateCorruptError
from aigis_cli._longrun.workflow_manager import (
    ArchivePayloadMissing,
    LongRunAgent,
    LongRunError,
    PendingArchiveError,
    StateConflict,
    StateLockTimeout,
)

from aigis_cli.bash_policy import (
    normalize_custom_command,
    validate_bash_command,
    validate_read_only_verify_command,
)
from aigis_cli.path_policy import (
    dedupe_roots,
    is_control_plane_path,
    is_control_plane_path_any,
    is_network_path,
    is_within,
    is_within_any,
    path_key,
    resolve_path,
)
from aigis_cli.sensitive_paths import (
    contains_sensitive_path,
    describe_sensitive_path,
)
from aigis_cli.user_messages import UserMessage, tag_message, user_message

READ_TOOLS = frozenset({"Read", "Glob", "Grep"})
AI_EXEC_TOOL = "mcp__aigis__aigis_exec"
MEMORY_LIST_TOOL = "mcp__aigis__memory_list"
MEMORY_READ_TOOL = "mcp__aigis__memory_read"
MEMORY_TOOLS = frozenset({MEMORY_LIST_TOOL, MEMORY_READ_TOOL})
TEAM_GUARD_PROPOSE_TOOL = "mcp__aigis__team_guard_propose"
TRACE_SEARCH_TOOL = "mcp__aigis__trace_search"
TRACE_TIMELINE_TOOL = "mcp__aigis__trace_timeline"
TRACE_TOOLS = frozenset({TRACE_SEARCH_TOOL, TRACE_TIMELINE_TOOL})
MCP_TOOL_PREFIX = "mcp__"
COMMAND_TOOLS = frozenset({"Bash", AI_EXEC_TOOL})
WRITE_TOOLS = frozenset({"Write", "Edit", "NotebookEdit", "Bash", AI_EXEC_TOOL})
KNOWN_TOOLS = (
    READ_TOOLS
    | WRITE_TOOLS
    | MEMORY_TOOLS
    | TRACE_TOOLS
    | {TEAM_GUARD_PROPOSE_TOOL}
)
FILE_WRITE_TOOLS = frozenset({"Write", "Edit", "NotebookEdit"})
# Runtime state, Git metadata and MCP/settings configuration.  File tools must
# never read them directly: they can carry gate tokens, audit data or runtime
# configuration that is human-managed.
PROTECTED_DIR_NAMES = frozenset({".git", ".aigis", ".aegis", ".agentsafe"})
ONE_SHOT_BASH_TTL_SECONDS = 120.0


class CheckpointRecoveryError(RuntimeError):
    """Human-confirmed checkpoint archive failed; pending stays untouched."""

    def __init__(self, code: str, *, status: int = 409) -> None:
        message = user_message(f"checkpoint.{code}")
        super().__init__(message.raw)
        tag_message(self, message)
        self.code = f"checkpoint.{code}"
        self.status = status


class ConversationGate:
    """One gate per Aigis conversation."""

    def __init__(
        self,
        *,
        state_root: str | Path,
        conversation_id: str,
        project_root: str | Path | None = None,
        workspace_roots: Iterable[str | Path] | None = None,
        description: str = "Aigis conversation",
        custom_commands: Callable[[], Iterable[tuple[str, ...]]] | None = None,
        auto_allow_custom_commands: Callable[[], bool] | None = None,
        read_only: bool = False,
        full_trust_provider: Callable[[], Any] | None = None,
    ) -> None:
        self.conversation_id = conversation_id
        self._custom_commands = custom_commands or (lambda: ())
        # Project-level opt-in: exact argv already in the human-managed
        # custom whitelist may run during an otherwise read-only turn.
        self._auto_allow_custom_commands = auto_allow_custom_commands
        self.read_only = read_only
        # Returns a FullTrustLease only while every binding still matches.
        # A provider failure must fail closed, never open the gate.
        self._full_trust_provider = full_trust_provider
        self._one_shot_bash: dict[str, Any] | None = None
        self.project_root = (
            Path(project_root).expanduser().resolve() if project_root is not None else None
        )
        # All workspace projects are readable, but only the active project is
        # writable.  Every root's control plane stays private.
        root_candidates: list[str | Path] = list(workspace_roots or ())
        if self.project_root is not None:
            root_candidates.insert(0, self.project_root)
        self._registered_roots = dedupe_roots(root_candidates)
        self._lock = threading.RLock()
        self._agent = LongRunAgent(
            memory=InMemoryBackend(),
            root=state_root,
            strict_memory=False,
        )
        self._description = description or "Aigis conversation"
        self._started = self._agent.status() is not None
        # A daemon crash or a force quit can leave a writable lease on disk.
        # Revoke it before serving any new turn.
        if self._started:
            state = self._agent.status()
            if state is not None and state.get("access_mode") == "writable":
                try:
                    self._agent.end_turn("daemon restart: revoke stale write lease")
                except LongRunError:
                    pass

    # -- turn lifecycle -----------------------------------------------------

    def begin_turn(
        self,
        *,
        allow_writes: bool = False,
        one_shot_bash: str | None = None,
    ) -> dict[str, Any]:
        """Start a user turn. Any previous write lease is revoked first.

        Attached projects are daemon-level read-only: even a caller that asks
        for writes cannot open a lease in the gate.

        ``one_shot_bash`` is a human-confirmed exact command. It permits one
        matching Bash call in this otherwise read-only turn; it never opens a
        general write lease.
        """
        with self._lock:
            self._one_shot_bash = None
            approval: dict[str, Any] | None = None
            if one_shot_bash is not None:
                if self.read_only:
                    raise tag_message(
                        ValueError("附加项目只读，不能批准一次性命令。"),
                        user_message("main.retry.read_only"),
                    )
                if self.project_root is None:
                    raise tag_message(
                        ValueError("一次性命令需要已打开的项目目录。"),
                        user_message("gate.one_shot_project_required"),
                    )
                normalized, argv = normalize_custom_command(
                    one_shot_bash, self.project_root
                )
                approval = {
                    "command": normalized,
                    "argv": argv,
                    "expires_at": time.monotonic() + ONE_SHOT_BASH_TTL_SECONDS,
                }

            if not self._started:
                self._agent.start_task(
                    self._description,
                    task_id=self.conversation_id,
                )
                self._started = True
            else:
                self._agent.begin_turn("user message")

            state = self._agent.status()
            if state is None:
                raise LongRunError("gate state missing after begin_turn")

            if allow_writes and not self.read_only:
                if state.get("archive_pending"):
                    # Aigis never creates checkpoints, so this can only come
                    # from external state. Keep the turn read-only; decide()
                    # denies every write with an auditable reason.
                    pass
                else:
                    self._agent.enable_writes("user authorized current turn")
                    state = self._agent.status()
                    if state is None:
                        raise LongRunError("gate state missing after enable_writes")

            if approval is not None:
                approval["turn_index"] = state.get("turn_index")
                self._one_shot_bash = approval
            return state

    def end_turn(self) -> dict[str, Any]:
        """End the turn. The lease is revoked even if it was never used."""
        with self._lock:
            self._one_shot_bash = None
            if self._started:
                try:
                    self._agent.end_turn("turn complete")
                except LongRunError:
                    pass
            state = self._agent.status()
            if state is None:
                raise LongRunError("gate state missing after end_turn")
            return state

    def suspend_writes(self, reason: str = "human editing") -> dict[str, Any]:
        """Revoke this turn's AI write lease without ending the turn.

        The built-in editor uses this when a human starts editing. This is
        application-level coordination, not an OS lock: a tool call that was
        already executing may still finish. Full Trust is evaluated before
        the per-turn lease, so the daemon layer must revoke it separately.
        """
        with self._lock:
            self._one_shot_bash = None
            state = self._agent.status()
            if state is None:
                return {}
            had_lease = state.get("write_lease_turn") is not None or state.get(
                "access_mode"
            ) == "writable"
            if had_lease:
                try:
                    self._agent.disable_writes(
                        str(reason or "human editing")[:120]
                    )
                except LongRunError as exc:
                    message = user_message(
                        "gate.write_lease_revoke_failed", detail=exc
                    )
                    raise tag_message(
                        RuntimeError(message.raw), message
                    ) from exc
                state = self._agent.status() or {}
            if state.get("write_lease_turn") is not None:
                message = user_message("gate.write_lease_still_active")
                raise tag_message(RuntimeError(message.raw), message)
            return state

    # -- checkpoint recovery ------------------------------------------------

    def checkpoint_status(self) -> dict[str, Any]:
        """Redacted checkpoint posture for the human recovery UI."""
        with self._lock:
            return _checkpoint_view(self._checkpoint_state())

    def recover_pending_checkpoint(self) -> dict[str, Any]:
        """Archive one committed checkpoint after human confirmation.

        Only LongRun's ``retry_pending_checkpoint`` repair path is used: the
        committed checkpoint is archived and the pending flag is cleared.
        ``resume()`` is deliberately not called, so the previous turn is not
        replayed and no new turn starts. A stale write lease and one-shot
        command approval are revoked first. Missing archive and journal
        payloads fail closed instead of being rendered from a guess.
        """
        if self.read_only:
            raise CheckpointRecoveryError("read_only", status=400)
        with self._lock:
            self._one_shot_bash = None
            state = self._checkpoint_state()
            if state is None:
                raise CheckpointRecoveryError("no_task", status=409)
            if not state.get("archive_pending"):
                raise CheckpointRecoveryError("no_pending", status=409)

            has_lease = (
                state.get("access_mode") == "writable"
                or state.get("write_lease_turn") is not None
            )
            if has_lease and state.get("status") not in {"completed", "failed"}:
                try:
                    state = self._agent.end_turn(
                        "checkpoint recovery: revoke stale write lease"
                    )
                except (StateCorruptError, LongRunError) as exc:
                    raise CheckpointRecoveryError(
                        "lease_revoke_failed", status=409
                    ) from exc
                if not state.get("archive_pending"):
                    raise CheckpointRecoveryError("no_pending", status=409)
            # A terminal task cannot start another turn, so a leftover lease
            # is inert; the pending archive is still repairable.

            try:
                bundle = self._agent.retry_pending_checkpoint(
                    strict_payload=True
                )
            except ArchivePayloadMissing as exc:
                raise CheckpointRecoveryError(
                    "payload_missing", status=422
                ) from exc
            except (StateConflict, StateLockTimeout) as exc:
                raise CheckpointRecoveryError(
                    "state_conflict", status=409
                ) from exc
            except PendingArchiveError as exc:
                raise CheckpointRecoveryError(
                    "pending_failed", status=409
                ) from exc
            except (StateCorruptError, LongRunError, OSError) as exc:
                raise CheckpointRecoveryError("failed", status=500) from exc

            after = self._checkpoint_state()
            if after is None or after.get("archive_pending"):
                raise CheckpointRecoveryError("still_pending", status=409)
            return {
                "recovered": True,
                "payload_degraded": bool(bundle.payload_degraded),
                **_checkpoint_view(after),
            }

    def _checkpoint_state(self) -> dict[str, Any] | None:
        try:
            return self._agent.status()
        except StateCorruptError as exc:
            raise CheckpointRecoveryError("failed", status=500) from exc

    def _workspace_path_roots(self) -> tuple[Path, ...]:
        """Readable project roots, including the active root."""
        roots: list[str | Path] = list(
            getattr(self, "_registered_roots", ()) or ()
        )
        if self.project_root is not None:
            roots.insert(0, self.project_root)
        return dedupe_roots(roots)

    # -- hook decision ------------------------------------------------------

    def decide(
        self,
        tool_name: str,
        tool_input: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return a hook-compatible decision for one tool call."""
        with self._lock:
            tool_input = tool_input or {}
            if tool_name in READ_TOOLS:
                return self._decide_read(tool_name, tool_input)
            if tool_name in MEMORY_TOOLS:
                # The broker is a separate authority: it checks the project
                # switch, the active turn and a human grant on every call.
                # Memory reads do not touch the filesystem or open a lease.
                return _decision(
                    "allow",
                    user_message("gate.memory_broker"),
                    code="memory_tool",
                )
            if tool_name in TRACE_TOOLS:
                # The trace broker is the authority: it checks the project
                # switch, the conversation-scoped token and the index on every
                # call. This path returns metadata only and opens no lease.
                if self.read_only:
                    return _decision(
                        "deny",
                        user_message("gate.trace_read_only"),
                        code="read_only_project",
                    )
                return _decision(
                    "allow",
                    user_message("gate.trace_tool"),
                    code="trace_tool",
                )
            if tool_name == TEAM_GUARD_PROPOSE_TOOL:
                # Creation is not review. The create-only broker does not
                # expose preview/apply/reject, and the target root can only be
                # a registered project name chosen by the daemon.
                if self.read_only:
                    return _decision(
                        "deny",
                        user_message("gate.team_guard_read_only"),
                        code="read_only_project",
                    )
                return _decision(
                    "allow",
                    user_message("gate.team_guard_propose"),
                    code="team_guard_propose",
                )

            state = self._agent.status()
            if state is None:
                return _decision(
                    "deny",
                    user_message("gate.no_active_turn"),
                    code="no_active_turn",
                )

            if tool_name not in KNOWN_TOOLS:
                if tool_name.startswith(MCP_TOOL_PREFIX):
                    reason = user_message("gate.unknown_mcp_tool")
                else:
                    reason = user_message("gate.unknown_tool")
                return _decision("deny", reason, code="unknown_tool")

            if self.read_only:
                return _decision(
                    "deny",
                    user_message("gate.read_only_project", tool=tool_name),
                    code="read_only_project",
                )

            if state.get("archive_pending"):
                # v4 hard-stops writes while a committed checkpoint is still
                # waiting for memory archive. Aigis does not generate this
                # state, but must fail closed if it ever sees one. Full Trust
                # and one-shot Bash are checked later and cannot bypass this.
                return _decision(
                    "deny",
                    user_message("gate.archive_pending"),
                    code="archive_pending",
                )

            # Full Trust is a bounded authorization override, not a bypass.
            # It is evaluated inside this gate so on_allow/on_complete still
            # create snapshots and execution leases for every allowed call.
            full_trust = self._full_trust_lease()
            if full_trust is not None:
                return self._decide_full_trust(
                    tool_name,
                    tool_input or {},
                    state,
                    full_trust,
                )

            if tool_name == "Bash":
                one_shot = self._one_shot_bash_decision(tool_input or {}, state)
                if one_shot is not None:
                    return one_shot

            writable = state.get("access_mode") == "writable"
            leased = state.get("write_lease_turn") == state.get("turn_index")
            if not (writable and leased):
                if tool_name in COMMAND_TOOLS:
                    verify = self._read_only_verify_decision(
                        tool_name,
                        tool_input or {},
                    )
                    if verify is not None:
                        return verify
                    auto = self._exact_command_auto_decision(
                        tool_name,
                        tool_input or {},
                        state,
                    )
                    if auto is not None:
                        return auto
                return _decision(
                    "deny",
                    user_message("gate.read_only_turn", tool=tool_name),
                    code="read_only_turn",
                )

            if tool_name in FILE_WRITE_TOOLS:
                denial = self._file_write_denial(tool_name, tool_input or {})
                if denial is not None:
                    return denial
                return _decision(
                    "allow",
                    user_message("gate.turn_writable", turn=state.get("turn_index")),
                )

            if tool_name in COMMAND_TOOLS:
                label = "AI 执行终端" if tool_name == AI_EXEC_TOOL else "Bash"
                if self.project_root is None:
                    return _decision(
                        "deny",
                        user_message("gate.command_needs_project", label=label),
                    )
                try:
                    custom_commands = self._custom_commands()
                except Exception:  # noqa: BLE001 - policy failure must fail closed
                    custom_commands = ()
                policy = validate_bash_command(
                    (tool_input or {}).get("command"),
                    self.project_root,
                    custom_commands=custom_commands,
                )
                if not policy.allowed:
                    return _decision(
                        "deny", policy.message or policy.reason, code=policy.code
                    )
                return _decision(
                    "allow",
                    user_message(
                        "gate.turn_writable_command",
                        turn=state.get("turn_index"),
                        reason=policy.message.raw if policy.message else policy.reason,
                    ),
                    code=policy.code,
                )

            return _decision(
                "deny",
                user_message("gate.unknown_tool"),
                code="unknown_tool",
            )

    def _full_trust_lease(self) -> Any | None:
        """Return the active Full Trust lease, failing closed on provider errors."""
        provider = getattr(self, "_full_trust_provider", None)
        if provider is None:
            return None
        try:
            return provider()
        except Exception:  # noqa: BLE001 - authorization lookup must fail closed
            return None

    def _file_write_denial(
        self,
        tool_name: str,
        tool_input: dict[str, Any],
    ) -> dict[str, Any] | None:
        target = _tool_path(tool_name, tool_input)
        if target is None:
            return _decision(
                "deny",
                user_message("gate.file_write_missing_target"),
            )
        resolved = self._resolve_target(target)
        if resolved is None:
            return _decision(
                "deny",
                user_message("gate.file_write_outside_project"),
            )
        if is_network_path(resolved):
            return _decision(
                "deny",
                user_message("gate.network_path_write"),
                code="network_path_write",
            )
        if _is_protected_target(resolved, self.project_root):
            return _decision(
                "deny",
                user_message("gate.control_plane_write"),
                code="control_plane_write",
            )
        protected_root = describe_sensitive_path(resolved)
        if protected_root is not None:
            return _decision(
                "deny",
                user_message("gate.global_config_write", root=protected_root),
            )
        return None

    def _decide_full_trust(
        self,
        tool_name: str,
        tool_input: dict[str, Any],
        state: dict[str, Any],
        lease: Any,
    ) -> dict[str, Any]:
        """Allow a write tool under a bounded human authorization.

        Control-plane protections are still enforced: Full Trust changes who
        authorizes a tool call, not what the gate is allowed to touch. Command
        tools are allowed regardless of the shell policy, but GateServer still
        requires a baseline snapshot and an execution lease.
        """
        if tool_name in FILE_WRITE_TOOLS:
            denial = self._file_write_denial(tool_name, tool_input)
            if denial is not None:
                return denial
            return _decision(
                "allow",
                user_message(
                    "gate.full_trust_file_write", turn=state.get("turn_index")
                ),
                code="full_trust_file_write",
                full_trust=lease,
            )
        if tool_name in COMMAND_TOOLS:
            label = "AI 执行终端" if tool_name == AI_EXEC_TOOL else "Bash"
            if self.project_root is None:
                return _decision(
                    "deny",
                    user_message(
                        "gate.full_trust_command_needs_project", label=label
                    ),
                )
            return _decision(
                "allow",
                user_message(
                    "gate.full_trust_command",
                    turn=state.get("turn_index"),
                    label=label,
                ),
                code="full_trust_bash",
                full_trust=lease,
            )
        return _decision(
            "allow",
            user_message("gate.full_trust_tool", turn=state.get("turn_index")),
            code="full_trust_tool",
            full_trust=lease,
        )

    def _read_only_verify_decision(
        self,
        tool_name: str,
        tool_input: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Allow only the narrow read-only `node --check` verification path."""
        if tool_name not in COMMAND_TOOLS or self.project_root is None:
            return None
        decision = validate_read_only_verify_command(
            tool_input.get("command"),
            self.project_root,
        )
        if decision is None or not decision.allowed or decision.message is None:
            return None
        return _decision("allow", decision.message, code=decision.code)

    def _one_shot_bash_decision(
        self,
        tool_input: dict[str, Any],
        state: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Consume a matching human-approved Bash call, once.

        A mismatch does not consume the approval. A match is re-validated
        against the built-in policy before it is allowed, so approving an
        unknown command can never override a built-in denial.
        """
        approval = self._one_shot_bash
        if approval is None or self.read_only or self.project_root is None:
            return None
        if approval.get("turn_index") != state.get("turn_index"):
            return None
        if time.monotonic() > float(approval.get("expires_at") or 0):
            self._one_shot_bash = None
            return None
        try:
            _, argv = normalize_custom_command(
                tool_input.get("command"), self.project_root
            )
        except (OSError, ValueError):
            return None
        if argv != approval.get("argv"):
            return None

        self._one_shot_bash = None
        try:
            custom_commands = self._custom_commands()
        except Exception:  # noqa: BLE001 - policy failure must fail closed
            custom_commands = ()
        policy = validate_bash_command(
            tool_input.get("command"),
            self.project_root,
            custom_commands=custom_commands,
        )
        if not policy.allowed:
            return _decision(
                "deny",
                user_message(
                    "gate.one_shot_denied",
                    reason=policy.message.raw if policy.message else policy.reason,
                ),
                code="one_shot_denied",
            )
        return _decision(
            "allow",
            user_message("gate.one_shot_allowed"),
            code="one_shot_allowed",
        )

    def _exact_command_auto_enabled(self) -> bool:
        """Read the project switch, failing closed on any provider error."""
        provider = getattr(self, "_auto_allow_custom_commands", None)
        if provider is None:
            return False
        try:
            return provider() is True
        except Exception:  # noqa: BLE001 - a broken setting must not open the gate
            return False

    def _exact_command_auto_decision(
        self,
        tool_name: str,
        tool_input: dict[str, Any],
        state: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Allow one human-approved exact argv during a read-only turn.

        Only `custom_allowed` verdicts qualify. Built-in denies, built-in
        allows, shell syntax, wildcard paths and every non-command tool keep
        the normal read-only behavior. The call still passes through
        GateServer's on_allow hook, so Bash needs a Git shadow and
        aigis_exec needs its one-shot execution lease.
        """
        if self.read_only or self.project_root is None:
            return None
        if not self._exact_command_auto_enabled():
            return None
        try:
            custom_commands = self._custom_commands()
        except Exception:  # noqa: BLE001 - policy failure must fail closed
            return None
        try:
            policy = validate_bash_command(
                tool_input.get("command"),
                self.project_root,
                custom_commands=custom_commands,
            )
        except Exception:  # noqa: BLE001 - policy failure must fail closed
            return None
        if not policy.allowed or policy.code != "custom_allowed":
            return None
        label = "AI 执行终端" if tool_name == AI_EXEC_TOOL else "Bash"
        return _decision(
            "allow",
            user_message(
                "gate.custom_auto_allowed",
                turn=state.get("turn_index"),
                label=label,
            ),
            code="custom_auto_allowed",
        )

    def _decide_read(
        self,
        tool_name: str,
        tool_input: dict[str, Any],
    ) -> dict[str, Any]:
        for target, recursive in _read_targets(tool_name, tool_input, self.project_root):
            if is_network_path(target):
                return _decision(
                    "deny",
                    user_message("gate.network_path_read"),
                    code="network_path_read",
                )
            if not is_within_any(target, self._workspace_path_roots()):
                return _decision(
                    "deny",
                    user_message("gate.read_outside_workspace"),
                    code="read_outside_workspace",
                )
            if self._is_control_plane_target(target):
                return _decision(
                    "deny",
                    user_message("gate.control_plane_read"),
                    code="control_plane_read",
                )
            protected_root = describe_sensitive_path(target)
            if protected_root is not None:
                return _decision(
                    "deny",
                    user_message("gate.global_config_read", root=protected_root),
                )
            if recursive and contains_sensitive_path(target):
                return _decision(
                    "deny",
                    user_message("gate.recursive_sensitive_read"),
                )
        return _decision("allow", "")

    def _resolve_target(self, target: str) -> Path | None:
        if self.project_root is None:
            return None
        if is_network_path(target):
            return Path(target)
        candidate = Path(target)
        if not candidate.is_absolute():
            candidate = self.project_root / candidate
        if is_network_path(self.project_root):
            return candidate
        path = resolve_path(target, base=self.project_root)
        if path is None or not is_within(path, self.project_root):
            return None
        return path

    def _is_control_plane_target(self, path: Path) -> bool:
        """True for state/configuration paths in any registered project."""
        return is_control_plane_path_any(
            path,
            self._workspace_path_roots(),
            dir_names=PROTECTED_DIR_NAMES,
        )

    def full_trust_active(self) -> bool:
        """Whether this conversation may rely on a Full Trust allow."""
        return self._full_trust_lease() is not None

    def status(self) -> dict[str, Any] | None:
        with self._lock:
            return self._agent.status()


def _checkpoint_view(state: dict[str, Any] | None) -> dict[str, Any]:
    """Expose checkpoint metadata only; never history or payload text."""
    if state is None:
        return {
            "archive_pending": False,
            "turn_index": None,
            "access_mode": None,
            "write_lease_turn": None,
            "task_status": None,
        }
    return {
        "archive_pending": bool(state.get("archive_pending")),
        "turn_index": state.get("turn_index"),
        "access_mode": state.get("access_mode"),
        "write_lease_turn": state.get("write_lease_turn"),
        "task_status": state.get("status"),
    }


def _tool_path(tool_name: str, tool_input: dict[str, Any]) -> str | None:
    if tool_name == "NotebookEdit":
        raw = tool_input.get("notebook_path") or tool_input.get("file_path")
    else:
        raw = tool_input.get("file_path") or tool_input.get("path")
    if not isinstance(raw, str) or not raw.strip():
        return None
    return raw


def _read_targets(
    tool_name: str,
    tool_input: dict[str, Any],
    project_root: Path | None,
) -> list[tuple[Path, bool]]:
    """Return (path, recursive) pairs that a read tool would touch."""
    targets: list[tuple[Path, bool]] = []
    if tool_name == "Read":
        raw = tool_input.get("file_path") or tool_input.get("path")
        resolved = _resolve_read_path(raw, project_root)
        if resolved is not None:
            targets.append((resolved, False))
        return targets

    raw_path = tool_input.get("path")
    resolved_path = _resolve_read_path(raw_path, project_root)
    if resolved_path is not None:
        targets.append((resolved_path, True))
    if tool_name == "Glob":
        pattern = tool_input.get("pattern")
        if isinstance(pattern, str) and pattern.strip():
            resolved_pattern = _resolve_read_path(pattern, resolved_path or project_root)
            if resolved_pattern is not None and resolved_pattern != resolved_path:
                targets.append((resolved_pattern, True))
    return targets


def _resolve_read_path(raw: Any, project_root: Path | None) -> Path | None:
    if isinstance(raw, str) and raw.strip():
        base = project_root or Path.cwd()
        # Do not let Path.resolve touch a remote share before the gate has
        # classified it; an unreachable UNC host can block for seconds.
        if is_network_path(raw):
            return Path(raw)
        if is_network_path(base):
            candidate = Path(raw)
            if not candidate.is_absolute():
                candidate = Path(base) / candidate
            return candidate
        return resolve_path(raw, base=base)
    return project_root


def _is_protected_target(path: Path, project_root: Path | None) -> bool:
    """True for paths the agent must never write, even with a write lease."""
    if project_root is None:
        return True
    if not is_within(path, project_root):
        return True
    if path_key(path) == path_key(project_root):
        return True
    return is_control_plane_path(
        path,
        project_root,
        dir_names=PROTECTED_DIR_NAMES,
    )


def _decision(
    decision: str,
    reason: str | UserMessage,
    *,
    code: str = "",
    full_trust: Any | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "permissionDecision": decision,
        "permissionDecisionReason": (
            reason.raw if isinstance(reason, UserMessage) else reason
        ),
    }
    if isinstance(reason, UserMessage):
        payload["aigisMessage"] = reason.public()
    if code:
        # Internal trace metadata. The hook client forwards only the two
        # canonical permission fields to Claude Code.
        payload["aigisCode"] = code
    if full_trust is not None:
        # Audit-only metadata; also stripped by the hook client.
        payload["aigisFullTrust"] = {
            "trust_id": str(getattr(full_trust, "trust_id", "")),
            "revision": int(getattr(full_trust, "revision", 0) or 0),
            "expires_at": float(getattr(full_trust, "expires_at", 0) or 0),
        }
    return payload
