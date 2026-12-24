"""Conservative command policy for the Bash tool.

The gate still owns the write lease. This module adds a second layer for
authorized turns: only known executables run, shell composition is parsed,
and path arguments must stay inside the opened project. It is intentionally
strict and is not a container sandbox.

Read-only turns deny Bash before this module is consulted.
"""

from __future__ import annotations

import ntpath
import os
import re
import shlex
import shutil
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from aigis_cli.path_policy import is_control_plane_path, is_within
from aigis_cli.sensitive_paths import is_sensitive_path
from aigis_cli.user_messages import UserMessage, tag_message, user_message

MAX_COMMAND_CHARS = 20_000
MAX_SEGMENTS = 64
MAX_TOKENS = 512
MAX_CUSTOM_COMMAND_CHARS = 4_096
MAX_CUSTOM_TOKENS = 64
MAX_CUSTOM_TOKEN_CHARS = 1_024
CUSTOM_DENIED_EXTENSIONS = (
    ".bat",
    ".cmd",
    ".com",
    ".hta",
    ".jar",
    ".js",
    ".jse",
    ".msi",
    ".ps1",
    ".psm1",
    ".scr",
    ".vbe",
    ".vbs",
    ".wsf",
    ".wsh",
)

PROTECTED_DIR_NAMES = frozenset({".git", ".aigis", ".aegis", ".agentsafe"})
SPECIAL_DEVICE_PATHS = frozenset(
    {
        "/dev/null",
        "/dev/zero",
        "/dev/stdin",
        "/dev/stdout",
        "/dev/stderr",
        "nul",
        "con",
        "prn",
        "aux",
    }
)
WINDOWS_DEVICE_RE = re.compile(r"^(?:nul|con|prn|aux|com[1-9]|lpt[1-9])(?:\..*)?$", re.IGNORECASE)
URL_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
ASSIGNMENT_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$", re.DOTALL)
WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")

DENIED_ENV_NAMES = frozenset(
    {
        "PATH",
        "PATHEXT",
        "HOME",
        "USERPROFILE",
        "HOMEDRIVE",
        "HOMEPATH",
        "SHELL",
        "COMSPEC",
        "SYSTEMROOT",
        "WINDIR",
        "TMP",
        "TEMP",
        "PWD",
        "OLDPWD",
        "CDPATH",
        "IFS",
        "BASH_ENV",
        "ENV",
        "SHELLOPTS",
        "BASHOPTS",
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_CONFIG",
        "GIT_CONFIG_GLOBAL",
        "GIT_CONFIG_SYSTEM",
        "GIT_CONFIG_NOSYSTEM",
        "PAGER",
        "MANPAGER",
        "BROWSER",
        "EDITOR",
        "VISUAL",
        "LESS",
        "MORE",
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHONSTARTUP",
        "PYTHONINSPECT",
        "NODE_OPTIONS",
        "NODE_PATH",
        "LD_PRELOAD",
        "LD_LIBRARY_PATH",
        "DYLD_INSERT_LIBRARIES",
        "SSL_CERT_FILE",
        "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE",
        "NPM_CONFIG_PREFIX",
        "NPM_CONFIG_GLOBALCONFIG",
        "NPM_CONFIG_USERCONFIG",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
    }
)
DENIED_ENV_PREFIXES = ("GIT_", "LD_", "DYLD_", "PYTHON", "NODE_", "NPM_CONFIG_", "BASH_FUNC_")

# Shells, wrappers and commands whose whole purpose is to escape arguments.
DENIED_COMMANDS = frozenset(
    {
        "sudo",
        "su",
        "doas",
        "runas",
        "sh",
        "bash",
        "zsh",
        "dash",
        "fish",
        "csh",
        "tcsh",
        "ksh",
        "cmd",
        "cmd.exe",
        "powershell",
        "powershell.exe",
        "pwsh",
        "pwsh.exe",
        "wsl",
        "env",
        "xargs",
        "eval",
        "exec",
        "source",
        ".",
        "nohup",
        "timeout",
        "start",
        "invoke-expression",
        "iex",
        "curl",
        "wget",
        "ssh",
        "scp",
        "sftp",
        "ftp",
        "nc",
        "ncat",
        "telnet",
        "socat",
        "rsync",
        "dd",
        "mkfs",
        "mount",
        "umount",
        "shutdown",
        "reboot",
        "poweroff",
        "halt",
        "logoff",
        "taskkill",
        "kill",
        "killall",
        "pkill",
        "reg",
        "regedit",
        "sc",
        "schtasks",
        "at",
        "crontab",
        "systemctl",
        "service",
        "net",
        "netsh",
        "diskpart",
        "format",
        "cipher",
        "takeown",
        "icacls",
        "attrib",
        "setx",
        "set",
        "export",
        "unset",
        "alias",
        "unalias",
        "history",
        "fc",
        "ln",
        "install",
        "chown",
        "chgrp",
        "truncate",
        "unlink",
        "sed",
    }
)

READ_ONLY_COMMANDS = frozenset(
    {
        "pwd",
        "ls",
        "dir",
        "vdir",
        "cat",
        "type",
        "tac",
        "head",
        "tail",
        "wc",
        "sort",
        "uniq",
        "cut",
        "tr",
        "nl",
        "rev",
        "grep",
        "egrep",
        "fgrep",
        "rg",
        "find",
        "file",
        "stat",
        "du",
        "df",
        "tree",
        "which",
        "whereis",
        "basename",
        "dirname",
        "realpath",
        "readlink",
        "printf",
        "echo",
        "true",
        "false",
        "test",
        "[",
        "date",
        "whoami",
        "id",
        "uname",
        "hostname",
        "comm",
        "join",
        "paste",
        "column",
        "jq",
        "cmp",
        "diff",
        "md5sum",
        "sha1sum",
        "sha224sum",
        "sha256sum",
        "sha384sum",
        "sha512sum",
        "od",
        "hexdump",
        "strings",
        "cd",
    }
)

WRITE_COMMANDS = frozenset(
    {
        "mkdir",
        "rmdir",
        "touch",
        "cp",
        "mv",
        "rm",
        "chmod",
        "tee",
    }
)

FILE_COMMANDS = frozenset({"mkdir", "rmdir", "touch", "cp", "mv", "rm", "chmod", "tee"})

DEVELOPER_COMMANDS = frozenset(
    {
        "npm",
        "npx",
        "pnpm",
        "yarn",
        "bun",
        "node",
        "deno",
        "ts-node",
        "tsx",
        "vite",
        "vitest",
        "jest",
        "mocha",
        "tsc",
        "eslint",
        "prettier",
        "webpack",
        "rollup",
        "electron",
        "electron-builder",
        "electron-vite",
        "python",
        "python3",
        "py",
        "pip",
        "pip3",
        "uv",
        "poetry",
        "conda",
        "pytest",
        "mypy",
        "ruff",
        "black",
        "isort",
        "pylint",
        "flake8",
        "cargo",
        "rustc",
        "rustup",
        "go",
        "dotnet",
        "java",
        "javac",
        "mvn",
        "gradle",
        "gradlew",
        "make",
        "cmake",
        "ninja",
        "gcc",
        "g++",
        "clang",
        "clang++",
        "gdb",
        "valgrind",
        "php",
        "composer",
        "ruby",
        "bundle",
        "rspec",
        "flutter",
        "dart",
        "swift",
        "xcodebuild",
        "msbuild",
        "nuget",
        "git",
        "yq",
        "xxd",
    }
)

CUSTOM_EXTRA_DENIED_COMMANDS = frozenset(
    {
        "awk",
        "bitsadmin",
        "busybox",
        "call",
        "certutil",
        "copy",
        "cscript",
        "del",
        "deltree",
        "erase",
        "expect",
        "explorer",
        "for",
        "gawk",
        "if",
        "installutil",
        "lua",
        "mawk",
        "mklink",
        "move",
        "mshta",
        "msiexec",
        "nawk",
        "openssl",
        "osascript",
        "perl",
        "popd",
        "psexec",
        "pushd",
        "rd",
        "regasm",
        "regsvcs",
        "regsvr32",
        "ren",
        "rename",
        "robocopy",
        "rundll32",
        "subst",
        "tclsh",
        "wish",
        "wmic",
        "wscript",
        "xcopy",
    }
)
CUSTOM_DENIED_COMMANDS = DENIED_COMMANDS | CUSTOM_EXTRA_DENIED_COMMANDS
KNOWN_BUILTIN_COMMANDS = (
    READ_ONLY_COMMANDS
    | WRITE_COMMANDS
    | DEVELOPER_COMMANDS
    | DENIED_COMMANDS
    | frozenset({"git", "cd"})
)

READ_ONLY_GIT_SUBCOMMANDS = frozenset(
    {
        "status",
        "diff",
        "log",
        "show",
        "rev-parse",
        "ls-files",
        "ls-tree",
        "cat-file",
        "blame",
        "grep",
        "describe",
        "shortlog",
        "whatchanged",
        "show-ref",
        "for-each-ref",
        "check-ignore",
        "check-attr",
        "merge-base",
        "fsck",
    }
)
WRITE_GIT_SUBCOMMANDS = frozenset(
    {
        "add",
        "commit",
        "reset",
        "restore",
        "checkout",
        "switch",
        "merge",
        "rebase",
        "cherry-pick",
        "revert",
        "stash",
        "rm",
        "mv",
        "branch",
        "tag",
        "init",
        "apply",
        "am",
    }
)
DENIED_GIT_SUBCOMMANDS = frozenset(
    {
        "push",
        "pull",
        "fetch",
        "clone",
        "remote",
        "submodule",
        "worktree",
        "config",
        "credential",
        "clean",
        "filter-branch",
        "filter-repo",
        "gc",
        "prune",
        "repack",
        "reflog",
        "update-ref",
        "symbolic-ref",
        "notes",
        "replace",
        "help",
        "instaweb",
        "daemon",
        "http-backend",
        "shell",
        "upload-pack",
        "receive-pack",
        "archive",
        "bundle",
        "bisect",
        "maintenance",
        "sparse-checkout",
        "mergetool",
        "difftool",
        "p4",
        "svn",
    }
)
DENIED_GIT_OPTIONS = frozenset(
    {
        "--git-dir",
        "--work-tree",
        "--exec-path",
        "--config-env",
        "--unsafe-paths",
        "--open-files-in-pager",
        "--ext-diff",
        "--textconv",
        "-C",
        "-c",
        "-O",
        "--namespace",
        "--super-prefix",
    }
)

REDIRECT_IN = frozenset({"<"})
REDIRECT_OUT = frozenset({">", ">>", ">|", "&>", "&>>"})
FD_DUP = frozenset({">&", ">&-"})
SEPARATORS = frozenset({";", "&&", "||", "|"})
SHELL_PUNCTUATION = frozenset(";&|<>()")
SHELL_PATTERN_CHARS = frozenset("*?[]{}")
TOKEN_LIMITS = 4096


@dataclass(frozen=True)
class BashPolicyDecision:
    allowed: bool
    reason: str
    read_only: bool
    # Structured for internal decisions only. The hook contract still uses
    # permissionDecision/Reason; this code lets the daemon offer a human
    # allowlist action only for a genuine "unknown command" denial.
    code: str = ""
    # Localization payload carried through the gate into X-Ray events.
    message: UserMessage | None = None


READ_ONLY_VERIFY_SUFFIXES = frozenset({".js", ".cjs", ".mjs"})
_READ_ONLY_VERIFY_SHELL_CHARS = frozenset(";&|<>$`\n\r")


def validate_read_only_verify_command(
    command: object,
    project_root: str | Path,
) -> BashPolicyDecision | None:
    """Allow only a single `node --check <project file>` syntax check.

    This is intentionally narrower than the general command policy. It exists
    so a read-only audit turn can run a non-destructive syntax check without
    opening Bash, a local server, a package manager, or arbitrary developer
    commands. Anything that does not match exactly returns ``None`` and falls
    back to the normal read-only denial.

    The executable must be the bare system ``node``/``node.exe`` name and must
    resolve outside the project. A project-local ``node.exe`` is never treated
    as the trusted interpreter: an AI could otherwise place a malicious binary
    in a writable turn and invoke it during a later read-only turn.
    """
    if not isinstance(command, str) or not command.strip():
        return None
    raw = command.strip()
    if "\x00" in raw or any(char in raw for char in _READ_ONLY_VERIFY_SHELL_CHARS):
        return None
    try:
        tokens = shlex.split(raw, posix=False)
    except ValueError:
        return None
    if len(tokens) != 3:
        return None

    executable = tokens[0].strip("\"'")
    if executable.lower() not in {"node", "node.exe"}:
        return None
    if "/" in executable or "\\" in executable:
        return None
    try:
        root = Path(project_root).expanduser().resolve()
    except (OSError, TypeError, ValueError):
        return None
    resolved_executable = shutil.which(executable)
    if not resolved_executable:
        return None
    try:
        executable_path = Path(resolved_executable).resolve(strict=True)
    except (OSError, ValueError):
        return None
    if not executable_path.is_file():
        return None
    if os.name == "nt" and executable_path.suffix.lower() != ".exe":
        return None
    if is_within(executable_path, root) or is_sensitive_path(executable_path):
        return None

    if tokens[1] != "--check":
        return None

    path_token = tokens[2]
    if (
        len(path_token) >= 2
        and path_token[0] == path_token[-1]
        and path_token[0] in "\"'"
    ):
        path_token = path_token[1:-1]
    if (
        not path_token
        or path_token.startswith("-")
        or any(char in path_token for char in "\"'`$;&|<>")
    ):
        return None

    candidate = Path(path_token)
    if not candidate.is_absolute():
        candidate = root / candidate
    try:
        resolved = candidate.resolve(strict=True)
    except (OSError, ValueError):
        return None
    if not resolved.is_file() or not is_within(resolved, root):
        return None
    if resolved.suffix.lower() not in READ_ONLY_VERIFY_SUFFIXES:
        return None
    if is_sensitive_path(resolved):
        return None
    if is_control_plane_path(
        resolved,
        root,
        dir_names=(".git", ".aigis", ".aegis", ".agentsafe"),
    ):
        return None
    return BashPolicyDecision(
        True,
        "read-only node --check",
        True,
        code="read_only_verify",
        message=user_message("gate.read_only_verify", path=str(resolved)),
    )


def validate_bash_command(
    command: object,
    project_root: str | Path,
    *,
    custom_commands: Iterable[Sequence[str]] = (),
) -> BashPolicyDecision:
    """Validate one Bash tool command against the Aigis command policy.

    The built-in policy always runs first. A human-defined exact command is
    considered only when the built-in policy denies the command, and it never
    upgrades a command to read-only. This keeps read-only turns closed: the
    gate rejects Bash before this function is called at all.
    """
    try:
        root = Path(project_root).expanduser().resolve()
    except (OSError, TypeError, ValueError):
        return _deny(user_message("bash.invalid_project_root"), read_only=False)
    if is_sensitive_path(root):
        return _deny(
            user_message("bash.sensitive_project_root"),
            read_only=False,
        )
    decision = _validate_builtin_command(command, project_root)
    if decision.allowed or not custom_commands:
        return decision
    matched = _match_custom_command(command, project_root, custom_commands)
    return matched if matched is not None else decision


def _validate_builtin_command(command: object, project_root: str | Path) -> BashPolicyDecision:
    """Validate one Bash tool command against the built-in policy only."""
    if not isinstance(command, str) or not command.strip():
        return _deny(user_message("bash.empty_command"), read_only=False)
    if len(command) > MAX_COMMAND_CHARS:
        return _deny(
            user_message("bash.command_too_long", limit=MAX_COMMAND_CHARS),
            read_only=False,
        )
    if "\x00" in command:
        return _deny(user_message("bash.nul_character"), read_only=False)

    raw = command.replace("\r\n", "\n").replace("\r", "\n")
    if "$" in raw or "`" in raw:
        return _deny(
            user_message("bash.shell_expansion"),
            read_only=False,
        )
    if "<<<" in raw:
        return _deny(user_message("bash.here_string"), read_only=False)
    if "<<" in raw:
        return _deny(user_message("bash.here_document"), read_only=False)
    if "<(" in raw or ">(" in raw:
        return _deny(user_message("bash.process_substitution"), read_only=False)

    root = Path(project_root).expanduser().resolve()
    cwd = root
    read_only = True
    segment_count = 0

    try:
        lines = list(_logical_lines(raw))
    except ValueError as exc:
        return _deny(user_message("bash.unclosed_quote", detail=exc), read_only=False)
    if not lines:
        return _deny(user_message("bash.empty_command"), read_only=False)

    try:
        for line in lines:
            tokens = _tokenize(line)
            segment_count += 1
            if segment_count > MAX_SEGMENTS:
                return _deny(user_message("bash.too_many_segments"), read_only=False)

            current: list[str] = []
            redirects: list[tuple[str, str]] = []
            index = 0
            while index < len(tokens):
                token = tokens[index]
                if token in SEPARATORS:
                    if not current:
                        return _deny(user_message("bash.empty_segment"), read_only=False)
                    result = _validate_segment(
                        current,
                        redirects,
                        cwd=cwd,
                        root=root,
                    )
                    if not result.allowed:
                        return BashPolicyDecision(
                            result.allowed,
                            result.reason,
                            result.read_only,
                            result.code,
                            result.message,
                        )
                    read_only = read_only and result.read_only
                    cwd = result.cwd
                    current = []
                    redirects = []
                    index += 1
                    continue

                if token in {"&", ";;", "|&", "<>", "<<<", "(", ")"}:
                    return _deny(
                        user_message("bash.unsupported_operator", token=token),
                        read_only=False,
                    )
                if token in FD_DUP:
                    if current and current[-1].isdigit():
                        current.pop()
                    if index + 1 < len(tokens) and (
                        tokens[index + 1].isdigit() or tokens[index + 1] == "-"
                    ):
                        index += 2
                        continue
                    return _deny(
                        user_message("bash.invalid_fd_redirect"), read_only=False
                    )
                if token in REDIRECT_IN or token in REDIRECT_OUT:
                    if current and current[-1].isdigit():
                        current.pop()
                    if index + 1 >= len(tokens):
                        return _deny(
                            user_message("bash.redirect_missing_target"),
                            read_only=False,
                        )
                    target = tokens[index + 1]
                    if _has_shell_pattern(target) or not _check_redirect_target(
                        target, cwd=cwd, root=root, is_output=token in REDIRECT_OUT
                    ):
                        return _deny(
                            user_message(
                                "bash.redirect_outside_project", target=target
                            ),
                            read_only=False,
                        )
                    redirects.append((token, target))
                    if token in REDIRECT_OUT:
                        read_only = False
                    index += 2
                    continue

                if token and all(char in SHELL_PUNCTUATION for char in token):
                    return _deny(
                        user_message("bash.unrecognized_operator", token=token),
                        read_only=False,
                    )

                if token.startswith("-") and len(token) > 2:
                    # Catches --output=/outside and attached -I/outside style
                    # path options without mistaking ordinary flags for paths.
                    value = token.split("=", 1)[1] if "=" in token else token[2:]
                    if _looks_like_path(value) and not _check_path_value(
                        value, cwd=cwd, root=root, require_project=True
                    ):
                        return _deny(
                            user_message(
                                "bash.option_path_outside_project", token=token
                            ),
                            read_only=False,
                        )
                current.append(token)
                index += 1
                if len(current) > TOKEN_LIMITS:
                    return _deny(user_message("bash.too_many_arguments"), read_only=False)

            if not current:
                if redirects:
                    return _deny(user_message("bash.redirect_missing_command"), read_only=False)
                continue
            result = _validate_segment(
                current,
                redirects,
                cwd=cwd,
                root=root,
            )
            if not result.allowed:
                return BashPolicyDecision(
                    result.allowed,
                    result.reason,
                    result.read_only,
                    result.code,
                    result.message,
                )
            read_only = read_only and result.read_only
            cwd = result.cwd
    except ValueError as exc:
        return _deny(
            user_message("bash.parse_failed", detail=exc),
            read_only=False,
            code="invalid",
        )

    message = user_message(
        "bash.allowed_read_only" if read_only else "bash.allowed_project_paths"
    )
    return BashPolicyDecision(
        allowed=True,
        reason=message.raw,
        read_only=read_only,
        code="builtin_allowed",
        message=message,
    )


def normalize_custom_command(
    command: object,
    project_root: str | Path,
) -> tuple[str, tuple[str, ...]]:
    """Validate a human-defined exact command and return its normalized argv.

    Custom rules are deliberately narrow: one command, no shell syntax, no
    globs, no environment assignment, no known built-in command and no path
    outside the current project. The returned display string is only for the
    UI; matching always compares the argv tuple.
    """
    if not isinstance(command, str) or not command.strip():
        raise _custom_error("custom.empty_command")
    raw = command.strip()
    if len(raw) > MAX_CUSTOM_COMMAND_CHARS:
        raise _custom_error("custom.command_too_long", limit=MAX_CUSTOM_COMMAND_CHARS)
    if any(ord(char) < 32 or ord(char) == 127 for char in raw):
        raise _custom_error("custom.control_character")
    if "$" in raw or "`" in raw:
        raise _custom_error("custom.shell_expansion")
    if any(char in raw for char in ";&|<>()"):
        raise _custom_error("custom.shell_operators")
    if _has_shell_pattern(raw):
        raise _custom_error("custom.glob")

    try:
        argv = _tokenize(raw)
    except ValueError as exc:
        raise _custom_error("custom.parse_failed", detail=exc) from exc
    if not argv:
        raise _custom_error("custom.empty_command")
    if len(argv) > MAX_CUSTOM_TOKENS:
        raise _custom_error("custom.too_many_arguments", limit=MAX_CUSTOM_TOKENS)
    if any(not token for token in argv):
        raise _custom_error("custom.empty_argument")
    if any(len(token) > MAX_CUSTOM_TOKEN_CHARS for token in argv):
        raise _custom_error("custom.argument_too_long")

    executable = argv[0]
    if executable.startswith("-"):
        raise _custom_error("custom.invalid_executable")
    if "/" in executable or "\\" in executable:
        raise _custom_error("custom.direct_path")
    if ASSIGNMENT_RE.match(executable):
        raise _custom_error("custom.env_assignment")

    lowered = executable.lower()
    for extension in CUSTOM_DENIED_EXTENSIONS:
        if lowered.endswith(extension):
            raise _custom_error("custom.denied_extension", extension=extension)
    name = lowered[:-4] if lowered.endswith(".exe") else lowered
    if name in CUSTOM_DENIED_COMMANDS or name in KNOWN_BUILTIN_COMMANDS:
        raise _custom_error("custom.builtin_managed")

    root = Path(project_root).expanduser().resolve()
    resolved = shutil.which(executable)
    if not resolved:
        raise _custom_error("custom.not_found")
    resolved_path = Path(resolved).expanduser()
    try:
        resolved_path = resolved_path.resolve()
    except (OSError, ValueError) as exc:
        raise _custom_error("custom.unresolved_executable") from exc
    if resolved_path.suffix.lower() in CUSTOM_DENIED_EXTENSIONS:
        raise _custom_error("custom.resolved_denied_extension")
    if _is_within(resolved_path, root):
        raise _custom_error("custom.inside_project")
    if is_sensitive_path(resolved_path):
        raise _custom_error("custom.sensitive_path")

    for token in argv[1:]:
        if any(ord(char) < 32 or ord(char) == 127 for char in token):
            raise _custom_error("custom.argument_control_character")
        if token.startswith("-") and len(token) > 2:
            value = token.split("=", 1)[1] if "=" in token else token[2:]
            if _looks_like_path(value) and not _check_path_value(
                value, cwd=root, root=root, require_project=True
            ):
                raise _custom_error("custom.path_outside_project", path=token)
        if _looks_like_path(token) and not _check_path_value(
            token, cwd=root, root=root, require_project=True
        ):
            raise _custom_error("custom.path_outside_project", path=token)

    return shlex.join(argv), tuple(argv)


def _match_custom_command(
    command: object,
    project_root: str | Path,
    custom_commands: Iterable[Sequence[str]],
) -> BashPolicyDecision | None:
    """Return an allow decision when the command matches an exact rule."""
    try:
        _, argv = normalize_custom_command(command, project_root)
    except (ValueError, OSError):
        return None
    for candidate in custom_commands:
        try:
            if tuple(str(part) for part in candidate) == argv:
                message = user_message("bash.custom_command_allowed")
                return BashPolicyDecision(
                    allowed=True,
                    reason=message.raw,
                    read_only=False,
                    code="custom_allowed",
                    message=message,
                )
        except TypeError:
            continue
    return None


@dataclass(frozen=True)
class _SegmentResult:
    allowed: bool
    reason: str
    read_only: bool
    cwd: Path
    code: str = ""
    message: UserMessage | None = None


def _validate_segment(
    tokens: list[str],
    redirects: list[tuple[str, str]],
    *,
    cwd: Path,
    root: Path,
) -> _SegmentResult:
    argv = list(tokens)
    index = 0
    while index < len(argv):
        match = ASSIGNMENT_RE.match(argv[index])
        if match is None:
            break
        name = match.group(1).upper()
        if name in DENIED_ENV_NAMES or any(
            name.startswith(prefix) for prefix in DENIED_ENV_PREFIXES
        ):
            return _segment_deny(
                user_message("bash.env_override", name=match.group(1)),
                cwd=cwd,
            )
        index += 1
    argv = argv[index:]
    if not argv:
        return _segment_deny(user_message("bash.missing_executable"), cwd=cwd)

    raw_command = argv[0]
    command = raw_command.lower()
    if "/" in raw_command or "\\" in raw_command:
        return _segment_deny(
            user_message("bash.direct_path"),
            cwd=cwd,
        )
    if command in DENIED_COMMANDS:
        return _segment_deny(
            user_message("bash.denied_command", command=raw_command),
            cwd=cwd,
        )

    if command == "cd":
        if len(argv) != 2 or argv[1].startswith("-"):
            return _segment_deny(
                user_message("bash.cd_single_target"),
                cwd=cwd,
            )
        target = _resolve_path(argv[1], cwd=cwd, root=root, require_project=True)
        if target is None:
            return _segment_deny(
                user_message("bash.cd_outside_project"),
                cwd=cwd,
            )
        return _SegmentResult(True, "", True, target)

    if command == "git":
        result = _validate_git(argv, cwd=cwd, root=root)
        return result

    if command == "find":
        for arg in argv[1:]:
            if arg in {
                "-delete",
                "-exec",
                "-execdir",
                "-ok",
                "-okdir",
                "-fprint",
                "-fprint0",
                "-fprintf",
                "-fls",
            }:
                return _segment_deny(
                    user_message("bash.find_action_denied"),
                    cwd=cwd,
                )
    if command == "rg":
        for arg in argv[1:]:
            if arg in {"--pre", "--pre-glob"} or arg.startswith("--pre="):
                return _segment_deny(
                    user_message("bash.rg_pre_denied"),
                    cwd=cwd,
                )
    if command == "sort":
        for arg in argv[1:]:
            if arg in {"-o", "--output"} or arg.startswith("--output=") or (
                arg.startswith("-o") and len(arg) > 2
            ):
                return _segment_deny(
                    user_message("bash.sort_output_redirect"),
                    cwd=cwd,
                )
            if arg in {"--compress-program"} or arg.startswith("--compress-program="):
                return _segment_deny(
                    user_message("bash.sort_compress_program"),
                    cwd=cwd,
                )
    if command == "diff":
        for arg in argv[1:]:
            if arg in {"-o", "--output"} or arg.startswith("--output=") or (
                arg.startswith("-o") and len(arg) > 2
            ):
                return _segment_deny(
                    user_message("bash.diff_output_redirect"),
                    cwd=cwd,
                )
    if command == "date":
        for arg in argv[1:]:
            if arg in {"-s", "--set"} or arg.startswith("--set="):
                return _segment_deny(
                    user_message("bash.date_set_denied"),
                    cwd=cwd,
                )
    if command == "hostname" and len(argv) > 1:
        return _segment_deny(
            user_message("bash.hostname_write_denied"),
            cwd=cwd,
        )
    if command == "tree":
        for arg in argv[1:]:
            if arg in {"-o"} or arg.startswith("--output"):
                return _segment_deny(
                    user_message("bash.tree_output_redirect"),
                    cwd=cwd,
                )
    if command == "file":
        for arg in argv[1:]:
            if arg == "-C" or arg.startswith("--compile"):
                return _segment_deny(
                    user_message("bash.file_compile_denied"),
                    cwd=cwd,
                )
    if command in {"python", "python3", "py"}:
        if _has_inline_code(argv[1:]) or "-" in argv[1:]:
            return _segment_deny(
                user_message("bash.python_inline_denied"),
                cwd=cwd,
            )
    if command == "node":
        if _has_inline_code(argv[1:], flags={"-e", "--eval", "-p", "--print"}) or "-" in argv[1:]:
            return _segment_deny(
                user_message("bash.node_inline_denied"),
                cwd=cwd,
            )
    if command == "deno":
        if len(argv) > 1 and argv[1] in {"eval", "repl"}:
            return _segment_deny(
                user_message("bash.deno_eval_denied"),
                cwd=cwd,
            )
    if command == "ruby" and _has_inline_code(argv[1:], flags={"-e"}):
        return _segment_deny(user_message("bash.ruby_inline_denied"), cwd=cwd)
    if command == "php" and _has_inline_code(argv[1:], flags={"-r"}):
        return _segment_deny(user_message("bash.php_inline_denied"), cwd=cwd)
    if command == "perl" and _has_inline_code(argv[1:], flags={"-e", "-E"}):
        return _segment_deny(user_message("bash.perl_inline_denied"), cwd=cwd)

    if command in READ_ONLY_COMMANDS:
        for arg in argv[1:]:
            if _looks_like_path(arg) and not _check_path_value(
                arg, cwd=cwd, root=root, require_project=True
            ):
                return _segment_deny(
                    user_message("bash.read_path_outside_project", path=arg),
                    cwd=cwd,
                )
        return _SegmentResult(True, "", True, cwd)

    if command in WRITE_COMMANDS:
        if not _validate_file_command(command, argv[1:], cwd=cwd, root=root):
            return _segment_deny(
                user_message(
                    "bash.write_path_outside_project", command=raw_command
                ),
                cwd=cwd,
            )
        return _SegmentResult(True, "", False, cwd)

    if command in DEVELOPER_COMMANDS:
        for arg in argv[1:]:
            if _looks_like_path(arg) and not _check_path_value(
                arg, cwd=cwd, root=root, require_project=True
            ):
                return _segment_deny(
                    user_message(
                        "bash.developer_path_outside_project", path=arg
                    ),
                    cwd=cwd,
                )
        return _SegmentResult(True, "", False, cwd)

    return _segment_deny(
        user_message("bash.unknown_command", command=raw_command),
        cwd=cwd,
        code="unknown_command",
    )


def _validate_git(argv: list[str], *, cwd: Path, root: Path) -> _SegmentResult:
    index = 1
    while index < len(argv) and argv[index].startswith("-"):
        option = argv[index]
        if option == "--no-pager":
            index += 1
            continue
        return _segment_deny(
            user_message("bash.git_global_option_denied", option=option),
            cwd=cwd,
        )
    if index >= len(argv):
        return _segment_deny(user_message("bash.git_missing_subcommand"), cwd=cwd)
    subcommand = argv[index].lower()
    if subcommand in DENIED_GIT_SUBCOMMANDS:
        return _segment_deny(
            user_message("bash.git_subcommand_denied", subcommand=subcommand),
            cwd=cwd,
        )
    if subcommand not in READ_ONLY_GIT_SUBCOMMANDS and subcommand not in WRITE_GIT_SUBCOMMANDS:
        return _segment_deny(
            user_message("bash.git_subcommand_unknown", subcommand=subcommand),
            cwd=cwd,
        )
    if subcommand in WRITE_GIT_SUBCOMMANDS and any(
        _has_shell_pattern(arg) for arg in argv[index + 1 :]
    ):
        return _segment_deny(
            user_message("bash.git_write_no_glob"),
            cwd=cwd,
        )

    for arg in argv[1:]:
        denied_option = arg in DENIED_GIT_OPTIONS or any(
            arg.startswith(option + "=") for option in DENIED_GIT_OPTIONS
        )
        if not denied_option:
            denied_option = any(
                option.startswith("-")
                and not option.startswith("--")
                and arg.startswith(option)
                for option in DENIED_GIT_OPTIONS
            )
        if denied_option:
            return _segment_deny(
                user_message("bash.git_option_denied", option=arg),
                cwd=cwd,
            )
        if _looks_like_path(arg) and not _check_path_value(
            arg, cwd=cwd, root=root, require_project=True
        ):
            return _segment_deny(
                user_message("bash.git_path_outside_project", path=arg),
                cwd=cwd,
            )

    read_only = subcommand in READ_ONLY_GIT_SUBCOMMANDS
    if any(arg == "--output" or arg.startswith("--output=") for arg in argv[1:]):
        read_only = False
    return _SegmentResult(True, "", read_only, cwd)


def _validate_file_command(
    command: str,
    args: list[str],
    *,
    cwd: Path,
    root: Path,
) -> bool:
    if command == "rm" and any(arg == "--no-preserve-root" for arg in args):
        return False
    saw_path = False
    for index, arg in enumerate(args):
        if arg == "--":
            continue
        if arg.startswith("-") and arg != "-":
            # Attached option values can be destinations too, for example
            # `cp --target-directory=.git` or `mv -t.git file`.
            if _has_shell_pattern(arg):
                return False
            if len(arg) > 2:
                value = arg.split("=", 1)[1] if "=" in arg else arg[2:]
                if not _check_path_value(
                    value, cwd=cwd, root=root, require_project=True
                ):
                    return False
            continue
        if command == "chmod" and index == 0:
            continue
        if _has_shell_pattern(arg):
            # Globs and brace expansion can silently match .git/.aigis.
            return False
        saw_path = True
        resolved = _resolve_path(arg, cwd=cwd, root=root, require_project=True)
        if resolved is None:
            return False
        if resolved == root and command in {"rm", "rmdir", "mv", "chmod"}:
            return False
        if _is_protected(resolved, root):
            return False
    return saw_path


def _has_inline_code(args: list[str], flags: set[str] | None = None) -> bool:
    flags = flags or {"-c"}
    for arg in args:
        if arg in flags:
            return True
        for flag in flags:
            if flag.startswith("--"):
                if arg.startswith(flag + "="):
                    return True
            elif arg.startswith(flag) and len(arg) > len(flag):
                return True
    return False


def _tokenize(line: str) -> list[str]:
    if not line.strip():
        return []
    lexer = shlex.shlex(
        line,
        posix=True,
        punctuation_chars=";&|<>()\n",
    )
    lexer.whitespace_split = True
    lexer.commenters = ""
    tokens = list(lexer)
    if len(tokens) > TOKEN_LIMITS:
        raise ValueError("too many tokens")
    return tokens


def _logical_lines(command: str) -> list[str]:
    """Split newlines outside quotes; bash runs each resulting line."""

    lines: list[str] = []
    current: list[str] = []
    quote: str | None = None
    escaped = False
    for char in command:
        if escaped:
            if char != "\n":
                current.append("\\")
                current.append(char)
            escaped = False
            continue
        if char == "\\" and quote != "'":
            escaped = True
            continue
        if quote is not None:
            current.append(char)
            if char == quote:
                quote = None
            continue
        if char in {"'", '"'}:
            quote = char
            current.append(char)
            continue
        if char == "\n":
            lines.append("".join(current))
            current = []
            continue
        current.append(char)
    if quote is not None:
        raise ValueError("unclosed quote")
    if escaped:
        current.append("\\")
    lines.append("".join(current))
    return [line for line in lines if line.strip()]


def _has_shell_pattern(value: str) -> bool:
    return any(char in SHELL_PATTERN_CHARS for char in value)


def _looks_like_path(value: str) -> bool:
    if not value or value == "-" or URL_RE.match(value):
        return False
    if value in {".", ".."} or value.startswith("~"):
        return True
    first = (
        value.replace("\\", "/")
        .split("/", 1)[0]
        .rstrip(" .")
        .split(":", 1)[0]
        .lower()
    )
    if first in PROTECTED_DIR_NAMES or first in {".mcp.json", ".claude"}:
        return True
    if value.startswith("/") or value.startswith("\\"):
        return True
    if WINDOWS_DRIVE_RE.match(value):
        return True
    return "/" in value or "\\" in value


def _check_path_value(
    value: str,
    *,
    cwd: Path,
    root: Path,
    require_project: bool,
    protect: bool = True,
) -> bool:
    if _is_special_device(value):
        return True
    if "=" in value and not WINDOWS_DRIVE_RE.match(value):
        value = value.split("=", 1)[1]
    if URL_RE.match(value):
        return True
    resolved = _resolve_path(value, cwd=cwd, root=root, require_project=require_project)
    if resolved is None:
        return False
    if protect and _is_protected(resolved, root):
        return False
    return True


def _resolve_path(
    value: str,
    *,
    cwd: Path,
    root: Path,
    require_project: bool,
) -> Path | None:
    if not value or "\x00" in value:
        return None
    if _is_special_device(value):
        return cwd
    if value.startswith("~"):
        return None
    if URL_RE.match(value):
        return cwd
    if value.startswith(("/", "\\")):
        # Git Bash absolute paths and UNC paths are outside the project on
        # Windows; a POSIX absolute path is handled by Path below.
        if os.name == "nt":
            return None
    if os.name == "nt" and WINDOWS_DRIVE_RE.match(value):
        if not ntpath.isabs(value):
            return None
    candidate_text = value
    candidate = Path(candidate_text)
    if not candidate.is_absolute():
        candidate = cwd / candidate
    try:
        candidate = candidate.expanduser().resolve(strict=False)
        if require_project and not _is_within(candidate, root):
            return None
        # The project root itself may be the user's home or a drive root.
        # Global Aigis/Claude state is never a valid Bash path, even then.
        if is_sensitive_path(candidate):
            return None
        return candidate
    except (OSError, ValueError):
        return None


def _is_within(path: Path, root: Path) -> bool:
    return is_within(path, root)


def _is_protected(path: Path, root: Path) -> bool:
    """Protect state, Git metadata and human-managed runtime config."""
    return is_control_plane_path(
        path,
        root,
        dir_names=PROTECTED_DIR_NAMES,
    )


def _is_special_device(value: str) -> bool:
    lowered = value.lower()
    if lowered in SPECIAL_DEVICE_PATHS:
        return True
    name = lowered.replace("\\", "/").rsplit("/", 1)[-1]
    return bool(WINDOWS_DEVICE_RE.match(name))


def _check_redirect_target(
    target: str,
    *,
    cwd: Path,
    root: Path,
    is_output: bool,
) -> bool:
    if _is_special_device(target):
        return True
    resolved = _resolve_path(target, cwd=cwd, root=root, require_project=True)
    if resolved is None:
        return False
    if _is_protected(resolved, root):
        return False
    if not is_output and resolved == root:
        return False
    return True


def _segment_deny(
    reason: str | UserMessage,
    *,
    cwd: Path,
    code: str = "denied",
    message: UserMessage | None = None,
) -> _SegmentResult:
    if isinstance(reason, UserMessage):
        message = reason
        reason = reason.raw
    return _SegmentResult(False, reason, False, cwd, code, message)


def _deny(
    reason: str | UserMessage,
    *,
    read_only: bool,
    code: str = "denied",
    message: UserMessage | None = None,
) -> BashPolicyDecision:
    if isinstance(reason, UserMessage):
        message = reason
        reason = reason.raw
    return BashPolicyDecision(False, reason, read_only, code, message)


def _custom_error(code: str, **params: object) -> ValueError:
    """Build a tagged ValueError for the custom allowlist editor."""
    message = user_message(code, **params)
    return tag_message(ValueError(message.raw), message)  # type: ignore[return-value]
