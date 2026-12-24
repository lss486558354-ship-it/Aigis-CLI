"""Git-backed shadow snapshots for indirect Bash file changes.

The shadow repository lives under the conversation state directory and uses
the project as its work tree. It never touches the project's real ``.git``
directory. A snapshot is a Git tree object, so before/after content survives
long enough to build per-file diffs and cross-file rollbacks without copying
the whole tree into SQLite.

The daemon commits nothing and keeps no branches: every snapshot is just
``git add -A`` plus ``git write-tree``. Git objects are deduplicated by
content, and the state directory is excluded from the snapshot itself.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MAX_SNAPSHOT_BYTES = 2_000_000
MAX_SNAPSHOT_TOTAL_BYTES = 64_000_000
MAX_CHANGED_FILES = 500
GIT_TIMEOUT_SECONDS = 45
EXCLUDE_LINES = (
    ".aigis/",
    ".aegis/",
    ".agentsafe/",
    ".git/",
    ".git",
    "node_modules/",
    ".venv/",
    "venv/",
    "__pycache__/",
    ".pytest_cache/",
    ".ruff_cache/",
    ".mypy_cache/",
    ".next/",
    "coverage/",
)
ZERO_OID = "0" * 40


class ShadowError(RuntimeError):
    """Raised when a shadow repository cannot be created or read."""


class ShadowUnavailableError(ShadowError):
    """Raised when Git is not installed on this machine."""


@dataclass(frozen=True)
class ShadowResult:
    changes: list[dict[str, Any]]
    total: int
    truncated: bool


@dataclass
class _Pending:
    before_tree: str
    started_at: float
    command: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class GitShadow:
    """Content-addressed project snapshots for one conversation."""

    def __init__(self, project_root: str | Path, state_root: str | Path) -> None:
        self.project_root = Path(project_root).expanduser().resolve()
        self.git_dir = Path(state_root).expanduser().resolve() / "shadow.git"
        self._git = shutil.which("git")
        self._lock = threading.RLock()
        self._ready = False

    @property
    def available(self) -> bool:
        return self._git is not None

    def snapshot_tree(self) -> str:
        """Stage the work tree and return its tree object id."""
        with self._lock:
            self._ensure_ready()
            self._remove_stale_index_lock()
            self._run(
                ["add", "-A", "--", "."],
                cwd=self.project_root,
            )
            result = self._run(["write-tree"])
            tree = result.stdout.strip()
            if not tree:
                raise ShadowError("git write-tree returned an empty tree")
            return tree

    def finish(self, before_tree: str) -> ShadowResult:
        """Diff the work tree against ``before_tree`` and load snapshots."""
        after_tree = self.snapshot_tree()
        with self._lock:
            raw = self._run_bytes(
                [
                    "diff-tree",
                    "-r",
                    "-z",
                    "--no-renames",
                    "--raw",
                    before_tree,
                    after_tree,
                ]
            )
            entries = _parse_raw_diff(raw)
            total = len(entries)
            truncated = total > MAX_CHANGED_FILES
            remaining = MAX_SNAPSHOT_TOTAL_BYTES
            budget_hit = False
            changes: list[dict[str, Any]] = []
            for entry in entries[:MAX_CHANGED_FILES]:
                limit = 0 if budget_hit else remaining
                old, old_budget_hit = self._snapshot_for(
                    entry["old_mode"],
                    entry["old_oid"],
                    byte_limit=limit,
                )
                if old_budget_hit:
                    budget_hit = True
                if old["bytes"] is not None:
                    remaining = max(0, remaining - len(old["bytes"]))

                limit = 0 if budget_hit else remaining
                new, new_budget_hit = self._snapshot_for(
                    entry["new_mode"],
                    entry["new_oid"],
                    byte_limit=limit,
                )
                if new_budget_hit:
                    budget_hit = True
                if new["bytes"] is not None:
                    remaining = max(0, remaining - len(new["bytes"]))

                if (
                    old["exists"] == new["exists"]
                    and old["bytes"] is not None
                    and new["bytes"] is not None
                    and old["bytes"] == new["bytes"]
                ):
                    # Permission-only or metadata-only changes do not belong
                    # in the file diff/rollback list.
                    total -= 1
                    continue
                changes.append(
                    {
                        "path": entry["path"],
                        "old": old,
                        "new": new,
                        "truncated": truncated
                        or budget_hit
                        or not (old["available"] and new["available"]),
                    }
                )
            if truncated and not changes:
                raise ShadowError(
                    f"Bash 命令更改了 {total} 个文件，超过可记录上限 {MAX_CHANGED_FILES}"
                )
            return ShadowResult(
                changes=changes,
                total=total,
                truncated=truncated or budget_hit,
            )

    def _ensure_ready(self) -> None:
        if self._ready:
            return
        if self._git is None:
            raise ShadowUnavailableError("未找到 git，可写 Bash 需要 Git 影子快照。")
        if not (self.git_dir / "HEAD").exists():
            self.git_dir.parent.mkdir(parents=True, exist_ok=True)
            try:
                subprocess.run(
                    [self._git, "init", "--bare", "--quiet", str(self.git_dir)],
                    cwd=str(self.project_root),
                    env=self._env(),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=GIT_TIMEOUT_SECONDS,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise ShadowError(f"创建 Git 影子仓库失败：{exc}") from exc
            if not (self.git_dir / "HEAD").exists():
                raise ShadowError("Git 影子仓库创建后缺少 HEAD。")
        self._config("core.bare", "false")
        self._config("core.worktree", str(self.project_root))
        self._config("core.autocrlf", "false")
        self._config("core.fileMode", "false")
        self._config("core.quotepath", "false")
        self._config("user.name", "Aigis Shadow")
        self._config("user.email", "aigis-shadow@localhost")
        self._config("commit.gpgsign", "false")
        info_dir = self.git_dir / "info"
        info_dir.mkdir(parents=True, exist_ok=True)
        exclude = info_dir / "exclude"
        content = "\n".join(EXCLUDE_LINES) + "\n"
        try:
            current = exclude.read_text(encoding="utf-8") if exclude.exists() else ""
            if current != content:
                exclude.write_text(content, encoding="utf-8")
        except OSError as exc:
            raise ShadowError(f"写入 Git 影子排除规则失败：{exc}") from exc
        self._ready = True

    def _config(self, key: str, value: str) -> None:
        result = self._run(["config", key, value], check=False)
        if result.returncode != 0:
            raise ShadowError(
                f"配置 Git 影子仓库失败（{key}）：{result.stderr.strip()}"
            )

    def _remove_stale_index_lock(self) -> None:
        lock = self.git_dir / "index.lock"
        try:
            lock.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            raise ShadowError(f"无法清理 Git 影子仓库锁：{exc}") from exc

    def _snapshot_for(
        self,
        mode: str,
        oid: str,
        *,
        byte_limit: int | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Load one side; the flag says the shared byte budget was exceeded."""
        if not oid or oid == ZERO_OID or mode in {"000000", "120000", "160000"}:
            return (
                {
                    "bytes": b"" if mode == "000000" else None,
                    "text": "" if mode == "000000" else None,
                    "exists": mode != "000000",
                    "available": mode == "000000",
                },
                False,
            )
        size_result = self._run(["cat-file", "-s", oid])
        try:
            size = int(size_result.stdout.strip())
        except ValueError:
            return _unavailable(True), False
        if size > MAX_SNAPSHOT_BYTES:
            return _unavailable(True), False
        if byte_limit is not None and size > byte_limit:
            return _unavailable(True), True
        data_result = self._run_bytes(["cat-file", "blob", oid])
        data = data_result
        if b"\x00" in data:
            return _unavailable(True), False
        return (
            {
                "bytes": data,
                "text": data.decode("utf-8", errors="replace"),
                "exists": True,
                "available": True,
            },
            False,
        )

    def _env(self) -> dict[str, str]:
        env = {
            key: value
            for key, value in os.environ.items()
            if not key.upper().startswith("GIT_")
        }
        env["GIT_OPTIONAL_LOCKS"] = "0"
        env["GIT_TERMINAL_PROMPT"] = "0"
        env["LC_ALL"] = "C"
        return env

    def _base_args(self) -> list[str]:
        assert self._git is not None
        return [
            self._git,
            f"--git-dir={self.git_dir}",
            f"--work-tree={self.project_root}",
        ]

    def _run(
        self,
        args: list[str],
        *,
        cwd: Path | None = None,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        try:
            result = subprocess.run(
                self._base_args() + args,
                cwd=str(cwd or self.project_root),
                env=self._env(),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=GIT_TIMEOUT_SECONDS,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ShadowError(f"Git 影子快照失败：{exc}") from exc
        if check and result.returncode != 0:
            detail = (result.stderr or result.stdout).strip()
            raise ShadowError(f"Git 影子快照失败：{detail[:500]}")
        return result

    def _run_bytes(self, args: list[str]) -> bytes:
        try:
            result = subprocess.run(
                self._base_args() + args,
                cwd=str(self.project_root),
                env=self._env(),
                capture_output=True,
                timeout=GIT_TIMEOUT_SECONDS,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ShadowError(f"读取 Git 影子快照失败：{exc}") from exc
        if result.returncode != 0:
            detail = result.stderr.decode("utf-8", errors="replace").strip()
            raise ShadowError(f"读取 Git 影子快照失败：{detail[:500]}")
        return result.stdout


def _unavailable(exists: bool) -> dict[str, Any]:
    return {
        "bytes": None,
        "text": None,
        "exists": exists,
        "available": False,
    }


def _parse_raw_diff(raw: bytes) -> list[dict[str, str]]:
    entries: list[dict[str, str]] = []
    position = 0
    while position < len(raw):
        header_end = raw.find(b"\x00", position)
        if header_end < 0:
            break
        header = raw[position:header_end].decode("utf-8", errors="replace")
        path_start = header_end + 1
        path_end = raw.find(b"\x00", path_start)
        if path_end < 0:
            break
        path = raw[path_start:path_end].decode("utf-8", errors="replace")
        position = path_end + 1
        fields = header.split()
        if len(fields) < 5 or not fields[0].startswith(":"):
            continue
        old_mode = fields[0][1:]
        new_mode = fields[1]
        old_oid = fields[2]
        new_oid = fields[3]
        status = fields[4]
        if status.startswith("U"):
            continue
        entries.append(
            {
                "path": path.replace("\\", "/"),
                "old_mode": old_mode,
                "new_mode": new_mode,
                "old_oid": old_oid,
                "new_oid": new_oid,
                "status": status,
            }
        )
    return entries
