"""Tool contracts and strict JSON-schema validation for the native agent."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class ToolValidationError(ValueError):
    """Raised when model-provided tool arguments do not match the schema."""


@dataclass
class ToolResult:
    output: str
    is_error: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    returncode: int | None = None
    error_type: str | None = None
    truncated: bool = False

    @classmethod
    def error(
        cls,
        message: str,
        *,
        error_type: str = "tool_error",
        metadata: dict[str, Any] | None = None,
    ) -> "ToolResult":
        return cls(
            output=message,
            is_error=True,
            metadata=dict(metadata or {}),
            error_type=error_type,
        )


@dataclass
class ToolContext:
    project_root: Path
    workspace_roots: tuple[Path, ...] = ()
    max_output_bytes: int = 200_000
    cancel_event: Any = None

    def __post_init__(self) -> None:
        self.project_root = Path(self.project_root).expanduser().resolve()
        roots = [Path(root).expanduser().resolve() for root in self.workspace_roots]
        if self.project_root not in roots:
            roots.insert(0, self.project_root)
        self.workspace_roots = tuple(roots)


@dataclass
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[[dict[str, Any], ToolContext], ToolResult]

    def to_anthropic(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }

    def execute(self, tool_input: dict[str, Any], context: ToolContext) -> ToolResult:
        return self.handler(tool_input, context)


def validate_tool_input(spec: ToolSpec, tool_input: Any) -> None:
    """Validate the subset of JSON Schema used by the built-in tools."""
    if not isinstance(tool_input, dict):
        raise ToolValidationError("arguments must be a JSON object")
    schema = spec.input_schema or {}
    properties = schema.get("properties") or {}
    if not isinstance(properties, dict):
        properties = {}
    required = schema.get("required") or []
    if isinstance(required, list):
        for key in required:
            if isinstance(key, str) and key not in tool_input:
                raise ToolValidationError(f"missing required argument: {key}")
    if schema.get("additionalProperties") is False:
        extra = sorted(set(tool_input) - set(properties))
        if extra:
            raise ToolValidationError(f"unknown argument(s): {', '.join(extra)}")
    for key, value in tool_input.items():
        prop = properties.get(key)
        if not isinstance(prop, dict):
            continue
        expected = prop.get("type")
        if expected == "string":
            if not isinstance(value, str):
                raise ToolValidationError(f"argument {key} must be a string")
            minimum_length = prop.get("minLength")
            if isinstance(minimum_length, int) and len(value) < minimum_length:
                raise ToolValidationError(
                    f"argument {key} must be at least {minimum_length} character(s)"
                )
            enum = prop.get("enum")
            if isinstance(enum, list) and value not in enum:
                raise ToolValidationError(f"argument {key} must be one of {enum}")
        elif expected == "integer":
            if isinstance(value, bool) or not isinstance(value, int):
                raise ToolValidationError(f"argument {key} must be an integer")
            minimum = prop.get("minimum")
            if isinstance(minimum, int) and value < minimum:
                raise ToolValidationError(f"argument {key} must be >= {minimum}")
            maximum = prop.get("maximum")
            if isinstance(maximum, int) and value > maximum:
                raise ToolValidationError(f"argument {key} must be <= {maximum}")
        elif expected == "boolean":
            if not isinstance(value, bool):
                raise ToolValidationError(f"argument {key} must be a boolean")


def enforce_output_limit(text: str, max_bytes: int) -> tuple[str, bool]:
    """Bound tool output by UTF-8 byte length, keeping valid UTF-8."""
    if max_bytes <= 0:
        return text, False
    data = text.encode("utf-8", errors="replace")
    if len(data) <= max_bytes:
        return text, False
    truncated = data[:max_bytes].decode("utf-8", errors="ignore")
    omitted = len(data) - len(truncated.encode("utf-8", errors="ignore"))
    return f"{truncated}\n... [truncated {omitted} bytes]", True


class ToolRegistry:
    """Read-only tool registry. Unknown tools are rejected by the loop."""

    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._specs:
            raise ValueError(f"duplicate tool: {spec.name}")
        self._specs[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._specs.get(name)

    def names(self) -> tuple[str, ...]:
        return tuple(self._specs)

    def specs(self) -> list[ToolSpec]:
        return list(self._specs.values())

    def anthropic_tools(self) -> list[dict[str, Any]]:
        return [spec.to_anthropic() for spec in self._specs.values()]
