"""Read-only filesystem tools: Read, Glob, Grep."""

from __future__ import annotations

import fnmatch
import os
import re
import tempfile
from pathlib import Path, PurePosixPath

from aigis_cli.gate import PROTECTED_DIR_NAMES
from aigis_cli.native_agent.tools.base import ToolContext, ToolRegistry, ToolResult, ToolSpec
from aigis_cli.native_agent.tools.bash import BASH_SCHEMA, _tool_bash
from aigis_cli.path_policy import (
    is_control_plane_path,
    is_network_path,
    is_within,
    is_within_any,
    resolve_path,
)
from aigis_cli.sensitive_paths import describe_sensitive_path

MAX_READ_BYTES = 2_000_000
MAX_READ_LINES = 5_000
MAX_GLOB_RESULTS = 1_000
MAX_GREP_RESULTS = 500
MAX_GREP_FILE_BYTES = 2_000_000
MAX_WRITE_BYTES = 2_000_000


def _blocked(path: Path, context: ToolContext) -> str | None:
    if not is_within_any(path, context.workspace_roots):
        return "Path is outside the project workspace."
    if is_network_path(path):
        return "Network paths are not readable."
    if any(
        is_control_plane_path(path, root, dir_names=PROTECTED_DIR_NAMES)
        for root in context.workspace_roots
    ):
        return "Path is a protected control-plane path."
    if describe_sensitive_path(path) is not None:
        return "Path is a sensitive configuration path."
    return None


def _resolve_inside(raw: object, context: ToolContext) -> tuple[Path | None, str | None]:
    if not isinstance(raw, str) or not raw.strip():
        return None, "A non-empty path is required."
    if is_network_path(raw):
        return None, "Network paths are not readable."
    resolved = resolve_path(raw, base=context.project_root)
    if resolved is None:
        return None, f"Could not resolve path: {raw}"
    reason = _blocked(resolved, context)
    if reason is not None:
        return None, reason
    return resolved, None


def _relative_project_path(path: Path, context: ToolContext) -> str:
    try:
        rel = os.path.relpath(path, context.project_root)
    except (OSError, ValueError):
        return str(path)
    return Path(rel).as_posix()


def _walk_sorted(root: Path, context: ToolContext):
    """os.walk without following symlinks, pruning blocked directories."""
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        current = Path(dirpath)
        kept: list[str] = []
        for name in sorted(dirnames):
            child = current / name
            if child.is_symlink():
                continue
            resolved = resolve_path(child)
            if resolved is None or _blocked(resolved, context) is not None:
                continue
            kept.append(name)
        dirnames[:] = kept
        yield current, sorted(filenames)


def _tool_read(tool_input: dict, context: ToolContext) -> ToolResult:
    resolved, error = _resolve_inside(tool_input.get("file_path"), context)
    if error is not None or resolved is None:
        return ToolResult.error(error or "Invalid path.", error_type="invalid_path")
    if not resolved.exists():
        return ToolResult.error(f"File not found: {tool_input.get('file_path')}", error_type="not_found")
    if resolved.is_dir():
        return ToolResult.error(
            f"Path is a directory, not a file: {tool_input.get('file_path')}",
            error_type="is_directory",
        )
    try:
        size = resolved.stat().st_size
    except OSError as exc:
        return ToolResult.error(f"Could not stat file: {exc}", error_type="io_error")
    if size > MAX_READ_BYTES:
        return ToolResult.error(
            f"File is too large to read ({size} bytes; limit {MAX_READ_BYTES}).",
            error_type="file_too_large",
        )
    try:
        raw = resolved.read_bytes()
    except OSError as exc:
        return ToolResult.error(f"Could not read file: {exc}", error_type="io_error")
    if b"\x00" in raw[:8192]:
        return ToolResult.error("File appears to be binary.", error_type="binary_file")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return ToolResult.error("File is not valid UTF-8 text.", error_type="not_utf8")
    lines = text.splitlines()
    offset = int(tool_input.get("offset") or 1)
    limit = int(tool_input.get("limit") or 2000)
    limit = max(1, min(limit, MAX_READ_LINES))
    if offset < 1:
        return ToolResult.error("offset must be >= 1.", error_type="invalid_arguments")
    if offset > len(lines) and lines:
        return ToolResult.error(
            f"offset {offset} is beyond the end of the file ({len(lines)} lines).",
            error_type="offset_out_of_range",
        )
    selected = lines[offset - 1 : offset - 1 + limit]
    numbered = [f"{offset + index}: {line}" for index, line in enumerate(selected)]
    output = "\n".join(numbered)
    truncated = offset - 1 + len(selected) < len(lines)
    if truncated:
        output += (
            f"\n... [showing lines {offset}-{offset - 1 + len(selected)} of {len(lines)}; "
            "use offset to read more]"
        )
    return ToolResult(
        output=output if output else "(empty file)",
        metadata={
            "path": _relative_project_path(resolved, context),
            "total_lines": len(lines),
            "lines_returned": len(selected),
            "offset": offset,
            "bytes": size,
        },
        truncated=truncated,
    )


def _match_glob(rel_path: str, pattern: str) -> bool:
    """Match a project-relative path with globstar semantics.

    ``*`` matches within one path segment; ``**`` matches zero or more
    segments, so ``**/*.py`` includes root-level files as well as nested
    files while ``*.py`` only matches root-level files.
    """
    path_parts = [part for part in rel_path.replace("\\", "/").split("/") if part]
    pat_parts = [part for part in pattern.replace("\\", "/").split("/") if part]
    if not path_parts or not pat_parts:
        return False

    memo: dict[tuple[int, int], bool] = {}

    def match(path_index: int, pat_index: int) -> bool:
        key = (path_index, pat_index)
        if key in memo:
            return memo[key]
        if pat_index == len(pat_parts):
            result = path_index == len(path_parts)
        elif pat_parts[pat_index] == "**":
            result = match(path_index, pat_index + 1) or (
                path_index < len(path_parts) and match(path_index + 1, pat_index)
            )
        elif path_index >= len(path_parts):
            result = False
        elif fnmatch.fnmatchcase(path_parts[path_index], pat_parts[pat_index]):
            result = match(path_index + 1, pat_index + 1)
        else:
            result = False
        memo[key] = result
        return result

    return match(0, 0)


def _validate_glob_pattern(pattern: str) -> str | None:
    text = pattern.strip().replace("\\", "/")
    if not text:
        return "pattern must not be empty."
    if text.startswith(("/", "~")):
        return "pattern must be relative to the project."
    first = text.split("/", 1)[0]
    if ":" in first:
        return "pattern must not contain a drive or protocol."
    if any(part == ".." for part in PurePosixPath(text).parts):
        return "pattern must not contain '..'."
    return None


def _tool_glob(tool_input: dict, context: ToolContext) -> ToolResult:
    raw_pattern = tool_input.get("pattern")
    if not isinstance(raw_pattern, str):
        return ToolResult.error("pattern must be a string.", error_type="invalid_arguments")
    pattern_error = _validate_glob_pattern(raw_pattern)
    if pattern_error is not None:
        return ToolResult.error(pattern_error, error_type="invalid_arguments")
    pattern = raw_pattern.strip().replace("\\", "/")
    raw_path = tool_input.get("path")
    if raw_path is not None:
        base, error = _resolve_inside(raw_path, context)
        if error is not None or base is None:
            return ToolResult.error(error or "Invalid path.", error_type="invalid_path")
    else:
        base = context.project_root
    if not base.is_dir():
        return ToolResult.error(
            f"Search path is not a directory: {raw_path or base}",
            error_type="not_a_directory",
        )
    matches: list[str] = []
    truncated = False
    for dirpath, filenames in _walk_sorted(base, context):
        current = Path(dirpath)
        for name in filenames:
            full = current / name
            if full.is_symlink():
                continue
            resolved = resolve_path(full)
            if resolved is None or _blocked(resolved, context) is not None:
                continue
            try:
                rel_base = full.relative_to(base).as_posix()
            except ValueError:
                continue
            if not _match_glob(rel_base, pattern):
                continue
            matches.append(_relative_project_path(resolved, context))
            if len(matches) >= MAX_GLOB_RESULTS:
                truncated = True
                break
        if truncated:
            break
    matches.sort()
    return ToolResult(
        output="\n".join(matches) if matches else "No files matched.",
        metadata={
            "count": len(matches),
            "root": _relative_project_path(base, context),
            "truncated": truncated,
        },
        truncated=truncated,
    )


def _iter_search_files(base: Path, context: ToolContext):
    if base.is_file():
        if not base.is_symlink():
            yield base
        return
    for dirpath, filenames in _walk_sorted(base, context):
        current = Path(dirpath)
        for name in filenames:
            full = current / name
            if full.is_symlink():
                continue
            resolved = resolve_path(full)
            if resolved is None or _blocked(resolved, context) is not None:
                continue
            yield full


def _tool_grep(tool_input: dict, context: ToolContext) -> ToolResult:
    raw_pattern = tool_input.get("pattern")
    if not isinstance(raw_pattern, str) or not raw_pattern:
        return ToolResult.error("pattern must be a non-empty regex string.", error_type="invalid_arguments")
    try:
        regex = re.compile(raw_pattern)
    except re.error as exc:
        return ToolResult.error(f"Invalid regular expression: {exc}", error_type="invalid_arguments")
    raw_path = tool_input.get("path")
    if raw_path is not None:
        base, error = _resolve_inside(raw_path, context)
        if error is not None or base is None:
            return ToolResult.error(error or "Invalid path.", error_type="invalid_path")
    else:
        base = context.project_root
    if not base.exists():
        return ToolResult.error(f"Path not found: {raw_path or base}", error_type="not_found")
    glob_filter = tool_input.get("glob")
    if glob_filter is not None:
        if not isinstance(glob_filter, str) or not glob_filter.strip():
            return ToolResult.error("glob must be a non-empty string.", error_type="invalid_arguments")
        glob_error = _validate_glob_pattern(glob_filter)
        if glob_error is not None:
            return ToolResult.error(glob_error, error_type="invalid_arguments")
        glob_filter = glob_filter.strip().replace("\\", "/")
    max_results = int(tool_input.get("max_results") or 100)
    max_results = max(1, min(max_results, MAX_GREP_RESULTS))
    matches: list[str] = []
    truncated = False
    for full in _iter_search_files(base, context):
        resolved = resolve_path(full)
        if resolved is None or _blocked(resolved, context) is not None:
            continue
        if glob_filter is not None:
            try:
                rel_base = full.relative_to(base).as_posix()
            except ValueError:
                rel_base = full.name
            if not _match_glob(rel_base, glob_filter):
                continue
        try:
            size = resolved.stat().st_size
        except OSError:
            continue
        if size > MAX_GREP_FILE_BYTES:
            continue
        try:
            raw = resolved.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw[:8192]:
            continue
        text = raw.decode("utf-8", errors="replace")
        display_path = _relative_project_path(resolved, context)
        for line_number, line in enumerate(text.splitlines(), start=1):
            if regex.search(line):
                matches.append(f"{display_path}:{line_number}: {line[:500]}")
                if len(matches) >= max_results:
                    truncated = True
                    break
        if truncated:
            break
    return ToolResult(
        output="\n".join(matches) if matches else "No matches found.",
        metadata={
            "count": len(matches),
            "truncated": truncated,
        },
        truncated=truncated,
    )


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    parent = path.parent
    parent.mkdir(parents=True, exist_ok=True)
    handle = None
    temp_path: str | None = None
    try:
        handle = tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        )
        temp_path = handle.name
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
        handle.close()
        handle = None
        os.replace(temp_path, path)
        temp_path = None
    finally:
        if handle is not None:
            try:
                handle.close()
            except OSError:
                pass
        if temp_path is not None:
            try:
                os.unlink(temp_path)
            except OSError:
                pass


def _tool_write(tool_input: dict, context: ToolContext) -> ToolResult:
    content = tool_input.get("content")
    if not isinstance(content, str):
        return ToolResult.error("content must be a string.", error_type="invalid_arguments")
    data = content.encode("utf-8")
    if len(data) > MAX_WRITE_BYTES:
        return ToolResult.error(
            f"Content is too large to write ({len(data)} bytes; limit {MAX_WRITE_BYTES}).",
            error_type="file_too_large",
        )
    resolved, error = _resolve_inside(tool_input.get("file_path"), context)
    if error is not None or resolved is None:
        return ToolResult.error(error or "Invalid path.", error_type="invalid_path")
    if resolved == context.project_root:
        return ToolResult.error("Cannot write to the project root itself.", error_type="invalid_path")
    if resolved.exists() and resolved.is_dir():
        return ToolResult.error(
            f"Path is a directory, not a file: {tool_input.get('file_path')}",
            error_type="is_directory",
        )
    try:
        _atomic_write_bytes(resolved, data)
    except OSError as exc:
        return ToolResult.error(f"Could not write file: {exc}", error_type="io_error")
    rel = _relative_project_path(resolved, context)
    return ToolResult(
        output=f"Wrote {rel} ({len(data)} bytes)",
        metadata={"path": rel, "bytes": len(data), "action": "write"},
    )


def _tool_edit(tool_input: dict, context: ToolContext) -> ToolResult:
    old_string = tool_input.get("old_string")
    new_string = tool_input.get("new_string")
    replace_all = bool(tool_input.get("replace_all", False))
    if not isinstance(old_string, str) or not old_string:
        return ToolResult.error(
            "old_string must be a non-empty string.", error_type="invalid_arguments"
        )
    if not isinstance(new_string, str):
        return ToolResult.error("new_string must be a string.", error_type="invalid_arguments")
    resolved, error = _resolve_inside(tool_input.get("file_path"), context)
    if error is not None or resolved is None:
        return ToolResult.error(error or "Invalid path.", error_type="invalid_path")
    if not resolved.exists():
        return ToolResult.error(
            f"File not found: {tool_input.get('file_path')}", error_type="not_found"
        )
    if resolved.is_dir():
        return ToolResult.error(
            f"Path is a directory, not a file: {tool_input.get('file_path')}",
            error_type="is_directory",
        )
    try:
        size = resolved.stat().st_size
    except OSError as exc:
        return ToolResult.error(f"Could not stat file: {exc}", error_type="io_error")
    if size > MAX_WRITE_BYTES:
        return ToolResult.error(
            f"File is too large to edit ({size} bytes; limit {MAX_WRITE_BYTES}).",
            error_type="file_too_large",
        )
    try:
        raw = resolved.read_bytes()
    except OSError as exc:
        return ToolResult.error(f"Could not read file: {exc}", error_type="io_error")
    if b"\x00" in raw[:8192]:
        return ToolResult.error("File appears to be binary.", error_type="binary_file")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return ToolResult.error("File is not valid UTF-8 text.", error_type="not_utf8")
    occurrences = text.count(old_string)
    if occurrences == 0:
        return ToolResult.error(
            "old_string was not found in the file.", error_type="edit_not_found"
        )
    if occurrences > 1 and not replace_all:
        return ToolResult.error(
            f"old_string occurs {occurrences} times; provide more context or set replace_all.",
            error_type="edit_not_unique",
        )
    updated = (
        text.replace(old_string, new_string)
        if replace_all
        else text.replace(old_string, new_string, 1)
    )
    try:
        _atomic_write_bytes(resolved, updated.encode("utf-8"))
    except OSError as exc:
        return ToolResult.error(f"Could not write file: {exc}", error_type="io_error")
    rel = _relative_project_path(resolved, context)
    replaced = occurrences if replace_all else 1
    return ToolResult(
        output=f"Edited {rel} ({replaced} replacement(s))",
        metadata={
            "path": rel,
            "replacements": replaced,
            "bytes": len(updated.encode("utf-8")),
            "action": "edit",
        },
    )


READ_SCHEMA = {
    "type": "object",
    "properties": {
        "file_path": {
            "type": "string",
            "minLength": 1,
            "description": "Path to the file, absolute or relative to the project root.",
        },
        "offset": {
            "type": "integer",
            "minimum": 1,
            "description": "1-based line number to start reading from.",
        },
        "limit": {
            "type": "integer",
            "minimum": 1,
            "maximum": MAX_READ_LINES,
            "description": "Maximum number of lines to return (default 2000).",
        },
    },
    "required": ["file_path"],
    "additionalProperties": False,
}

GLOB_SCHEMA = {
    "type": "object",
    "properties": {
        "pattern": {
            "type": "string",
            "minLength": 1,
            "description": "Glob pattern relative to the project or path, e.g. '**/*.py'.",
        },
        "path": {
            "type": "string",
            "minLength": 1,
            "description": "Optional directory to search under; defaults to the project root.",
        },
    },
    "required": ["pattern"],
    "additionalProperties": False,
}

GREP_SCHEMA = {
    "type": "object",
    "properties": {
        "pattern": {
            "type": "string",
            "minLength": 1,
            "description": "Regular expression to search for.",
        },
        "path": {
            "type": "string",
            "minLength": 1,
            "description": "Optional file or directory to search; defaults to the project root.",
        },
        "glob": {
            "type": "string",
            "minLength": 1,
            "description": "Optional glob filter for searched file paths.",
        },
        "max_results": {
            "type": "integer",
            "minimum": 1,
            "maximum": MAX_GREP_RESULTS,
            "description": "Maximum number of matching lines to return (default 100).",
        },
    },
    "required": ["pattern"],
    "additionalProperties": False,
}


WRITE_SCHEMA = {
    "type": "object",
    "properties": {
        "file_path": {
            "type": "string",
            "minLength": 1,
            "description": "Path to the file, absolute or relative to the project root.",
        },
        "content": {
            "type": "string",
            "description": "Complete UTF-8 text content to write.",
        },
    },
    "required": ["file_path", "content"],
    "additionalProperties": False,
}

EDIT_SCHEMA = {
    "type": "object",
    "properties": {
        "file_path": {
            "type": "string",
            "minLength": 1,
            "description": "Path to the UTF-8 text file, absolute or relative to the project root.",
        },
        "old_string": {
            "type": "string",
            "minLength": 1,
            "description": "Exact text to replace.",
        },
        "new_string": {
            "type": "string",
            "description": "Replacement text.",
        },
        "replace_all": {
            "type": "boolean",
            "description": "Replace every exact match instead of requiring a unique match.",
        },
    },
    "required": ["file_path", "old_string", "new_string"],
    "additionalProperties": False,
}


def build_readonly_registry() -> ToolRegistry:
    """Only Read/Glob/Grep exist. Write/Edit/Bash are intentionally absent."""
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="Read",
            description="Read a UTF-8 text file from the project with line numbers.",
            input_schema=READ_SCHEMA,
            handler=_tool_read,
        )
    )
    registry.register(
        ToolSpec(
            name="Glob",
            description="List project files matching a glob pattern.",
            input_schema=GLOB_SCHEMA,
            handler=_tool_glob,
        )
    )
    registry.register(
        ToolSpec(
            name="Grep",
            description="Search project text files with a regular expression.",
            input_schema=GREP_SCHEMA,
            handler=_tool_grep,
        )
    )
    return registry


def build_native_registry() -> ToolRegistry:
    """Read tools plus Write/Edit; the gate still denies writes when read-only."""
    registry = build_readonly_registry()
    registry.register(
        ToolSpec(
            name="Write",
            description="Create or overwrite a UTF-8 text file inside the project.",
            input_schema=WRITE_SCHEMA,
            handler=_tool_write,
        )
    )
    registry.register(
        ToolSpec(
            name="Edit",
            description="Replace exact text in a UTF-8 file inside the project.",
            input_schema=EDIT_SCHEMA,
            handler=_tool_edit,
        )
    )
    registry.register(
        ToolSpec(
            name="Bash",
            description=(
                "Run a non-interactive shell command in the project root. "
                "Allowed only in writable turns and subject to Aigis command policy."
            ),
            input_schema=BASH_SCHEMA,
            handler=_tool_bash,
        )
    )
    return registry
