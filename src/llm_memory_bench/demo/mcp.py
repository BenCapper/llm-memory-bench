"""Small, independently managed Streamable HTTP MCP client sessions."""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import AsyncExitStack
from types import SimpleNamespace
from typing import Any


logger = logging.getLogger(__name__)


def _is_cancel_scope_mismatch(exc: BaseException) -> bool:
    """Identify AnyIO's known teardown error from a cancelled MCP stream.

    The MCP streamable HTTP client is implemented with AnyIO task groups.  If
    a tool request is cancelled while the stream is shutting down, AnyIO can
    report that its cancel scope is being exited from a different current
    scope.  The stream is already being torn down at that point, so this is a
    non-fatal cleanup condition rather than a failed tool operation.
    """

    if isinstance(exc, BaseExceptionGroup):
        return bool(exc.exceptions) and all(
            _is_cancel_scope_mismatch(child) for child in exc.exceptions
        )
    return (
        isinstance(exc, RuntimeError)
        and "cancel scope" in str(exc).lower()
        and "current task" in str(exc).lower()
    )


async def _close_stack(
    stack: AsyncExitStack,
    exc_type: Any,
    exc: Any,
    tb: Any,
) -> None:
    """Close an MCP stack while isolating the known AnyIO teardown race."""

    try:
        await stack.__aexit__(exc_type, exc, tb)
    except BaseException as close_error:
        if not _is_cancel_scope_mismatch(close_error):
            raise
        logger.warning("Ignoring known MCP stream cleanup race: %s", close_error)


def result_text(result: Any) -> str:
    """Return stable readable text from an MCP result."""

    structured = getattr(result, "structuredContent", None)
    if structured is None:
        structured = getattr(result, "structured_content", None)
    if structured is not None:
        return json.dumps(structured, ensure_ascii=False, default=str)
    parts = [
        block.text
        for block in (getattr(result, "content", []) or [])
        if getattr(block, "text", None) is not None
    ]
    return "\n".join(parts) if parts else "(MCP tool returned no readable content)"


def result_is_error(result: Any) -> bool:
    """Support both Python MCP field naming conventions."""

    return bool(getattr(result, "isError", getattr(result, "is_error", False)))


def _is_transient_tool_failure(result: Any) -> bool:
    """Identify Kubernetes MCP failures that are safe to retry.

    The Kubernetes MCP server currently collapses temporary API/DNS failures
    into ``{"code": 500, "reason": ""}``. Do not retry meaningful tool
    errors such as validation or authorization failures.
    """

    if not result_is_error(result):
        return False
    text = result_text(result)
    lowered = text.lower()
    if "cluster may be unreachable" in lowered:
        return True
    try:
        payload = json.loads(text)
    except (TypeError, json.JSONDecodeError):
        return False
    return (
        isinstance(payload, dict)
        and payload.get("code") == 500
        and not str(payload.get("reason") or "").strip()
    )


def _diagnostic_error_result(
    name: str,
    *,
    attempts: int,
    raw: str,
    exception: BaseException | None = None,
) -> Any:
    """Keep opaque MCP failures useful to the agent and the UI."""

    cause = f"{type(exception).__name__}: {exception}" if exception else raw
    text = (
        f"MCP tool {name!r} failed after {attempts} attempt(s). "
        "The MCP server reported a transient Kubernetes/API failure without "
        "a detailed reason. Retry the same operation after checking current "
        "live resource state. "
        f"Original server response: {cause}"
    )
    return SimpleNamespace(
        isError=True,
        content=[SimpleNamespace(text=text)],
        raw_mcp_response=raw,
    )


class MCPToolSession:
    """One MCP client session for one side-specific endpoint."""

    def __init__(
        self,
        endpoint: str,
        *,
        timeout_seconds: float = 30.0,
        sse_read_timeout_seconds: float = 300.0,
    ):
        if not endpoint:
            raise ValueError("MCP endpoint must not be empty")
        if timeout_seconds <= 0 or sse_read_timeout_seconds <= 0:
            raise ValueError("MCP timeouts must be positive")
        self.endpoint = endpoint
        self.timeout_seconds = timeout_seconds
        self.sse_read_timeout_seconds = sse_read_timeout_seconds
        self._stack: AsyncExitStack | None = None
        self._session: Any = None

    async def __aenter__(self) -> "MCPToolSession":
        try:
            from mcp import ClientSession
            from mcp.client.streamable_http import streamablehttp_client
        except ImportError as exc:
            raise RuntimeError(
                "The MCP client dependency is required for demo tool sessions."
            ) from exc

        self._stack = AsyncExitStack()
        await self._stack.__aenter__()
        try:
            transport = await self._stack.enter_async_context(
                streamablehttp_client(
                    self.endpoint,
                    timeout=self.timeout_seconds,
                    sse_read_timeout=self.sse_read_timeout_seconds,
                )
            )
            read_stream, write_stream, _ = transport
            self._session = await self._stack.enter_async_context(
                ClientSession(read_stream, write_stream)
            )
            await self._session.initialize()
            return self
        except BaseException as exc:
            await _close_stack(self._stack, type(exc), exc, exc.__traceback__)
            self._stack = None
            self._session = None
            raise

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            if self._stack is not None:
                await _close_stack(self._stack, exc_type, exc, tb)
        finally:
            self._stack = None
            self._session = None

    async def reconnect(self) -> None:
        """Replace the transport and MCP client with a fresh session.

        Kubernetes MCP can retain a broken Kubernetes API client after a
        transient API-server or network failure. Reusing the same stream for
        a retry does not reliably recover from that state. The session object
        remains owned by its caller, so reconnecting replaces only its
        internal transport and leaves the surrounding async-exit lifecycle
        intact.
        """

        if self._stack is None:
            raise RuntimeError("MCP session is not connected")
        await self.__aexit__(None, None, None)
        await self.__aenter__()

    async def list_tools(self) -> list[Any]:
        return list((await self._require_session().list_tools()).tools)

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        # A short retry window absorbs transient API-server/DNS failures
        # without hiding durable tool errors from the agent.  Do not reconnect
        # here: the stream's AnyIO task group is owned by the surrounding MCP
        # context, and closing/re-entering it from an active tool-call task can
        # raise "cancel scope ... different task" and abort the whole paired
        # run.  A transient server error is safe to retry on the live session;
        # if it persists, return it to the agent as a normal tool error.
        for attempt in range(3):
            try:
                result = await self._require_session().call_tool(name, arguments)
            except (ConnectionError, OSError, TimeoutError) as exc:
                if attempt == 2:
                    return _diagnostic_error_result(
                        name,
                        attempts=attempt + 1,
                        raw="(no MCP response)",
                        exception=exc,
                    )
                await asyncio.sleep(0.5 * (2**attempt))
                continue
            if not _is_transient_tool_failure(result):
                return result
            if attempt == 2:
                return _diagnostic_error_result(
                    name,
                    attempts=attempt + 1,
                    raw=result_text(result),
                )
            logger.warning(
                "Retrying transient MCP tool failure for %s (attempt %s/3)",
                name,
                attempt + 1,
            )
            await asyncio.sleep(0.5 * (2**attempt))
        raise RuntimeError("MCP tool retry loop exited unexpectedly")

    def _require_session(self) -> Any:
        if self._session is None:
            raise RuntimeError("MCP session is not connected")
        return self._session
