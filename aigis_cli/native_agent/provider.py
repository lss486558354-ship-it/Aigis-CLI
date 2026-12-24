"""Thin Anthropic Messages-compatible provider for the native agent.

Only the Anthropic Messages protocol is implemented in Phase 1.  The loop
knows nothing about DeepSeek or any specific gateway: provider selection and
configuration stay behind this small interface.
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator

DEFAULT_ANTHROPIC_VERSION = "2023-06-01"
RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


class ProviderError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        error_type: str = "provider_error",
        status_code: int | None = None,
        retryable: bool = False,
        retry_count: int = 0,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.error_type = error_type
        self.status_code = status_code
        self.retryable = retryable
        self.retry_count = retry_count


class ProviderCancelled(ProviderError):
    def __init__(self, message: str = "cancelled") -> None:
        super().__init__(message, error_type="cancelled", retryable=False)


@dataclass
class ProviderUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0

    def add(self, other: "ProviderUsage") -> None:
        self.input_tokens += max(0, int(other.input_tokens))
        self.output_tokens += max(0, int(other.output_tokens))
        self.cache_read_tokens += max(0, int(other.cache_read_tokens))
        self.cache_creation_tokens += max(0, int(other.cache_creation_tokens))

    def to_dict(self) -> dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_creation_tokens": self.cache_creation_tokens,
        }


@dataclass
class ProviderConfig:
    base_url: str
    model: str
    api_key: str | None = None
    auth_token: str | None = None
    max_tokens: int = 4096
    temperature: float | None = None
    timeout: float = 120.0
    max_retries: int = 2
    retry_backoff: float = 0.5
    anthropic_version: str = DEFAULT_ANTHROPIC_VERSION
    provider_profile_id: str | None = None

    @classmethod
    def from_env(
        cls,
        *,
        model: str | None = None,
        base_url: str | None = None,
        max_tokens: int | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ) -> "ProviderConfig":
        env = os.environ
        resolved_base = (base_url or env.get("ANTHROPIC_BASE_URL") or "").strip()
        resolved_model = (
            model
            or env.get("ANTHROPIC_MODEL")
            or env.get("ANTHROPIC_DEFAULT_SONNET_MODEL")
            or env.get("ANTHROPIC_DEFAULT_OPUS_MODEL")
            or ""
        ).strip()
        if not resolved_base:
            raise ValueError("ANTHROPIC_BASE_URL is not set (or pass --base-url).")
        if not resolved_model:
            raise ValueError("ANTHROPIC_MODEL is not set (or pass --model).")
        auth_token = (env.get("ANTHROPIC_AUTH_TOKEN") or "").strip() or None
        api_key = (env.get("ANTHROPIC_API_KEY") or "").strip() or None
        return cls(
            base_url=resolved_base,
            model=resolved_model,
            api_key=api_key,
            auth_token=auth_token,
            max_tokens=int(max_tokens or 4096),
            timeout=float(timeout if timeout is not None else 120.0),
            max_retries=int(max_retries if max_retries is not None else 2),
            provider_profile_id=(env.get("AIGIS_PROVIDER_PROFILE") or "").strip() or None,
        )

    def endpoint(self) -> str:
        base = self.base_url.rstrip("/")
        if base.endswith("/v1/messages"):
            return base
        if base.endswith("/v1"):
            return base + "/messages"
        return base + "/v1/messages"

    def headers(self) -> dict[str, str]:
        headers = {
            "content-type": "application/json",
            "accept": "text/event-stream",
            "accept-encoding": "identity",
            "anthropic-version": self.anthropic_version,
        }
        if self.auth_token:
            headers["authorization"] = f"Bearer {self.auth_token}"
        if self.api_key:
            headers["x-api-key"] = self.api_key
        return headers


@dataclass
class TextDelta:
    text: str


@dataclass
class ThinkingDelta:
    text: str


@dataclass
class ProviderResponse:
    content: list[dict[str, Any]]
    finish_reason: str = "end_turn"
    usage: ProviderUsage = field(default_factory=ProviderUsage)
    model: str = ""
    stop_sequence: str | None = None


@dataclass
class StreamComplete:
    response: ProviderResponse


def _as_int(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def normalize_usage(raw: Any) -> ProviderUsage:
    if not isinstance(raw, dict):
        return ProviderUsage()
    cache_read = raw.get("cache_read_input_tokens")
    if cache_read is None:
        cache_read = raw.get("cache_read_tokens")
    cache_creation = raw.get("cache_creation_input_tokens")
    if cache_creation is None:
        cache_creation = raw.get("cache_creation_tokens")
    return ProviderUsage(
        input_tokens=_as_int(raw.get("input_tokens")),
        output_tokens=_as_int(raw.get("output_tokens")),
        cache_read_tokens=_as_int(cache_read),
        cache_creation_tokens=_as_int(cache_creation),
    )


class _StreamAccumulator:
    def __init__(self, *, model: str = "") -> None:
        self.model = model
        self._blocks: dict[int, dict[str, Any]] = {}
        self._order: list[int] = []
        self.usage = ProviderUsage()
        self.finish_reason = ""
        self.stop_sequence: str | None = None
        self.saw_any_event = False
        self.saw_message_stop = False

    def _slot(self, index: int, block: dict[str, Any]) -> None:
        self._blocks[index] = block
        if index not in self._order:
            self._order.append(index)

    def _merge_usage(self, raw: Any) -> None:
        if not isinstance(raw, dict):
            return
        mapping = (
            ("input_tokens", ("input_tokens",)),
            ("output_tokens", ("output_tokens",)),
            (
                "cache_read_tokens",
                ("cache_read_input_tokens", "cache_read_tokens"),
            ),
            (
                "cache_creation_tokens",
                ("cache_creation_input_tokens", "cache_creation_tokens"),
            ),
        )
        for attr, keys in mapping:
            for key in keys:
                if raw.get(key) is not None:
                    value = _as_int(raw.get(key))
                    setattr(self.usage, attr, max(getattr(self.usage, attr), value))
                    break

    @staticmethod
    def _finalize_tool_block(block: dict[str, Any]) -> None:
        raw_json = str(block.pop("input_json", "") or "")
        initial = block.pop("input_initial", None)
        if raw_json.strip():
            try:
                parsed = json.loads(raw_json)
            except json.JSONDecodeError as exc:
                block["input"] = {}
                block["input_error"] = f"invalid tool input JSON: {exc.msg}"
                return
            if not isinstance(parsed, dict):
                block["input"] = {}
                block["input_error"] = "tool input JSON must be an object"
                return
            block["input"] = parsed
        else:
            block["input"] = initial if isinstance(initial, dict) else {}

    def handle(self, event_name: str | None, data_text: str) -> list[Any]:
        events: list[Any] = []
        text = (data_text or "").strip()
        if not text or text == "[DONE]":
            return events
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ProviderError(
                f"Invalid SSE JSON: {exc}",
                error_type="protocol_error",
                retryable=False,
            ) from None
        if not isinstance(payload, dict):
            raise ProviderError(
                "SSE payload is not a JSON object",
                error_type="protocol_error",
                retryable=False,
            )
        ptype = str(payload.get("type") or event_name or "")
        if ptype == "error":
            error = payload.get("error") if isinstance(payload.get("error"), dict) else {}
            raise ProviderError(
                str(error.get("message") or payload.get("message") or "provider stream error"),
                error_type=str(error.get("type") or "stream_error"),
                retryable=False,
            )
        if ptype == "message_start":
            self.saw_any_event = True
            message = payload.get("message") if isinstance(payload.get("message"), dict) else {}
            if message.get("model"):
                self.model = str(message["model"])
            self._merge_usage(message.get("usage"))
            if message.get("stop_reason") is not None:
                self.finish_reason = str(message.get("stop_reason") or "")
            return events
        if ptype == "content_block_start":
            self.saw_any_event = True
            index = _as_int(payload.get("index"))
            block = payload.get("content_block") if isinstance(payload.get("content_block"), dict) else {}
            btype = str(block.get("type") or "")
            if btype == "text":
                initial = str(block.get("text") or "")
                self._slot(index, {"type": "text", "text": initial})
                if initial:
                    events.append(TextDelta(initial))
            elif btype == "thinking":
                initial = str(block.get("thinking") or "")
                self._slot(
                    index,
                    {
                        "type": "thinking",
                        "thinking": initial,
                        "signature": str(block.get("signature") or ""),
                    },
                )
                if initial:
                    events.append(ThinkingDelta(initial))
            elif btype == "tool_use":
                initial_input = block.get("input")
                self._slot(
                    index,
                    {
                        "type": "tool_use",
                        "id": str(block.get("id") or ""),
                        "name": str(block.get("name") or ""),
                        "input_json": "",
                        "input_initial": (
                            initial_input if isinstance(initial_input, dict) else None
                        ),
                    },
                )
            return events
        if ptype == "content_block_delta":
            self.saw_any_event = True
            index = _as_int(payload.get("index"))
            delta = payload.get("delta") if isinstance(payload.get("delta"), dict) else {}
            block = self._blocks.get(index)
            if block is None:
                return events
            dtype = str(delta.get("type") or "")
            if dtype == "text_delta" and block.get("type") == "text":
                chunk = str(delta.get("text") or "")
                block["text"] = str(block.get("text") or "") + chunk
                if chunk:
                    events.append(TextDelta(chunk))
            elif dtype == "thinking_delta" and block.get("type") == "thinking":
                chunk = str(delta.get("thinking") or "")
                block["thinking"] = str(block.get("thinking") or "") + chunk
                if chunk:
                    events.append(ThinkingDelta(chunk))
            elif dtype == "signature_delta" and block.get("type") == "thinking":
                block["signature"] = str(block.get("signature") or "") + str(
                    delta.get("signature") or ""
                )
            elif dtype == "input_json_delta" and block.get("type") == "tool_use":
                block["input_json"] = str(block.get("input_json") or "") + str(
                    delta.get("partial_json") or ""
                )
            return events
        if ptype == "content_block_stop":
            index = _as_int(payload.get("index"))
            block = self._blocks.get(index)
            if (
                block is not None
                and block.get("type") == "tool_use"
                and not block.get("finalized")
            ):
                self._finalize_tool_block(block)
                block["finalized"] = True
            return events
        if ptype == "message_delta":
            self.saw_any_event = True
            delta = payload.get("delta") if isinstance(payload.get("delta"), dict) else {}
            if delta.get("stop_reason") is not None:
                self.finish_reason = str(delta.get("stop_reason") or "")
            if delta.get("stop_sequence") is not None:
                self.stop_sequence = str(delta.get("stop_sequence") or "")
            self._merge_usage(payload.get("usage"))
            return events
        if ptype == "message_stop":
            self.saw_any_event = True
            self.saw_message_stop = True
            return events
        return events

    def finish(self) -> list[Any]:
        content: list[dict[str, Any]] = []
        for index in sorted(self._order):
            block = self._blocks.get(index)
            if not block:
                continue
            btype = block.get("type")
            if btype == "text":
                text = str(block.get("text") or "")
                if text:
                    content.append({"type": "text", "text": text})
            elif btype == "thinking":
                item: dict[str, Any] = {
                    "type": "thinking",
                    "thinking": str(block.get("thinking") or ""),
                }
                if block.get("signature"):
                    item["signature"] = str(block["signature"])
                content.append(item)
            elif btype == "tool_use":
                if not block.get("finalized"):
                    self._finalize_tool_block(block)
                    block["finalized"] = True
                item = {
                    "type": "tool_use",
                    "id": str(block.get("id") or ""),
                    "name": str(block.get("name") or ""),
                    "input": block.get("input") if isinstance(block.get("input"), dict) else {},
                }
                if block.get("input_error"):
                    item["input_error"] = str(block["input_error"])
                content.append(item)
        if not content and not self.saw_any_event:
            raise ProviderError(
                "Provider stream ended without any events",
                error_type="protocol_error",
                retryable=True,
            )
        response = ProviderResponse(
            content=content,
            finish_reason=self.finish_reason or "end_turn",
            usage=self.usage,
            model=self.model,
            stop_sequence=self.stop_sequence,
        )
        return [StreamComplete(response)]


def parse_sse_lines(
    lines: Iterable[str | bytes],
    *,
    cancel_event: threading.Event | None = None,
    default_model: str = "",
) -> Iterator[Any]:
    accumulator = _StreamAccumulator(model=default_model)
    event_name: str | None = None
    data_lines: list[str] = []
    for raw in lines:
        if cancel_event is not None and cancel_event.is_set():
            raise ProviderCancelled()
        line = (
            raw.decode("utf-8", errors="replace")
            if isinstance(raw, bytes)
            else str(raw)
        ).rstrip("\r\n")
        if line == "":
            if data_lines:
                data_text = "\n".join(data_lines)
                data_lines = []
                name = event_name
                event_name = None
                for item in accumulator.handle(name, data_text):
                    yield item
            continue
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event_name = line[6:].strip()
            continue
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
            continue
    if cancel_event is not None and cancel_event.is_set():
        raise ProviderCancelled()
    if data_lines:
        for item in accumulator.handle(event_name, "\n".join(data_lines)):
            yield item
    for item in accumulator.finish():
        yield item


def parse_message_payload(
    payload: dict[str, Any],
    *,
    default_model: str = "",
) -> tuple[list[Any], ProviderResponse]:
    if not isinstance(payload, dict):
        raise ProviderError("Response payload is not an object", error_type="protocol_error")
    content: list[dict[str, Any]] = []
    deltas: list[Any] = []
    for raw_block in payload.get("content") or []:
        if not isinstance(raw_block, dict):
            continue
        btype = str(raw_block.get("type") or "")
        if btype == "text":
            text = str(raw_block.get("text") or "")
            content.append({"type": "text", "text": text})
            if text:
                deltas.append(TextDelta(text))
        elif btype == "thinking":
            text = str(raw_block.get("thinking") or "")
            item: dict[str, Any] = {"type": "thinking", "thinking": text}
            if raw_block.get("signature"):
                item["signature"] = str(raw_block["signature"])
            content.append(item)
            if text:
                deltas.append(ThinkingDelta(text))
        elif btype == "tool_use":
            raw_input = raw_block.get("input")
            content.append(
                {
                    "type": "tool_use",
                    "id": str(raw_block.get("id") or ""),
                    "name": str(raw_block.get("name") or ""),
                    "input": raw_input if isinstance(raw_input, dict) else {},
                }
            )
    response = ProviderResponse(
        content=content,
        finish_reason=str(payload.get("stop_reason") or "end_turn"),
        usage=normalize_usage(payload.get("usage")),
        model=str(payload.get("model") or default_model),
    )
    return deltas, response


def _header(response: Any, name: str) -> str:
    headers = getattr(response, "headers", None)
    if headers is None:
        return ""
    try:
        value = headers.get(name)
        if value is None:
            value = headers.get(name.lower())
        return str(value or "")
    except Exception:  # noqa: BLE001 - header lookup is best effort
        return ""


def _http_error_to_provider_error(
    exc: urllib.error.HTTPError,
    *,
    retry_count: int,
) -> ProviderError:
    status = int(getattr(exc, "code", 0) or 0)
    detail = ""
    try:
        raw = exc.read(4000)
        text = raw.decode("utf-8", errors="replace").strip()
        if text:
            try:
                payload = json.loads(text)
                if isinstance(payload, dict):
                    error = payload.get("error") if isinstance(payload.get("error"), dict) else payload
                    detail = str(error.get("message") or error.get("type") or text)
                else:
                    detail = text
            except ValueError:
                detail = text
    except Exception:  # noqa: BLE001 - body may be unreadable
        detail = str(getattr(exc, "reason", "") or "")
    if status in (401, 403):
        error_type = "auth_error"
    elif status == 429:
        error_type = "rate_limit"
    elif status >= 500:
        error_type = "server_error"
    else:
        error_type = "http_error"
    message = f"HTTP {status}: {detail[:500]}" if detail else f"HTTP {status}"
    return ProviderError(
        message,
        error_type=error_type,
        status_code=status,
        retryable=status in RETRYABLE_STATUS,
        retry_count=retry_count,
    )


def _sleep_with_cancel(
    seconds: float,
    cancel_event: threading.Event | None,
) -> None:
    deadline = time.monotonic() + max(0.0, seconds)
    while True:
        if cancel_event is not None and cancel_event.is_set():
            raise ProviderCancelled()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(0.1, remaining))


class AnthropicMessagesProvider:
    """Streaming Anthropic Messages client implemented with the stdlib."""

    def __init__(self, config: ProviderConfig) -> None:
        self.config = config

    def _request_body(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
    ) -> bytes:
        body: dict[str, Any] = {
            "model": self.config.model,
            "max_tokens": int(self.config.max_tokens),
            "messages": messages,
            "stream": True,
        }
        if system:
            body["system"] = system
        if tools:
            body["tools"] = tools
        if self.config.temperature is not None:
            body["temperature"] = float(self.config.temperature)
        return json.dumps(body, ensure_ascii=False).encode("utf-8")

    def _open(self, body: bytes) -> Any:
        request = urllib.request.Request(
            self.config.endpoint(),
            data=body,
            headers=self.config.headers(),
            method="POST",
        )
        return urllib.request.urlopen(request, timeout=self.config.timeout)

    def stream(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[Any]:
        body = self._request_body(system=system, messages=messages, tools=tools)
        max_retries = max(0, int(self.config.max_retries))
        last_error: ProviderError | None = None
        for attempt in range(max_retries + 1):
            if cancel_event is not None and cancel_event.is_set():
                raise ProviderCancelled()
            emitted = False
            try:
                with self._open(body) as response:
                    content_type = _header(response, "Content-Type").lower()
                    if "application/json" in content_type:
                        raw_body = response.read()
                        try:
                            payload = json.loads(raw_body.decode("utf-8", errors="replace"))
                        except ValueError as exc:
                            raise ProviderError(
                                f"Invalid JSON response: {exc}",
                                error_type="protocol_error",
                                retryable=True,
                            ) from None
                        deltas, result = parse_message_payload(
                            payload, default_model=self.config.model
                        )
                        for delta in deltas:
                            emitted = True
                            yield delta
                        yield StreamComplete(result)
                        return
                    for item in parse_sse_lines(
                        response,
                        cancel_event=cancel_event,
                        default_model=self.config.model,
                    ):
                        emitted = True
                        yield item
                    return
            except ProviderCancelled:
                raise
            except ProviderError as exc:
                exc.retry_count = attempt
                last_error = exc
                if emitted or not exc.retryable or attempt >= max_retries:
                    raise
            except urllib.error.HTTPError as exc:
                error = _http_error_to_provider_error(exc, retry_count=attempt)
                last_error = error
                if emitted or not error.retryable or attempt >= max_retries:
                    raise error from None
            except (urllib.error.URLError, TimeoutError, socket.timeout, ConnectionError, OSError) as exc:
                reason = getattr(exc, "reason", exc)
                error = ProviderError(
                    f"Network error: {reason}",
                    error_type="network_error",
                    retryable=True,
                    retry_count=attempt,
                )
                last_error = error
                if emitted or attempt >= max_retries:
                    raise error from exc
            assert last_error is not None
            _sleep_with_cancel(
                self.config.retry_backoff * (2 ** attempt),
                cancel_event,
            )
        if last_error is not None:
            raise last_error
        raise ProviderError("Provider request failed", error_type="provider_error")


class Provider:
    """Structural protocol documented for type checkers and tests."""

    def stream(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[Any]:
        raise NotImplementedError
