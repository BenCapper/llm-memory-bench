import asyncio
from types import SimpleNamespace

import pytest

from llm_memory_bench.demo.mcp import (
    MCPToolSession,
    _is_transient_tool_failure,
    result_is_error,
    result_text,
)


class _ClosingStack:
    def __init__(self, error=None):
        self.error = error
        self.closed = False

    async def __aexit__(self, *_args):
        self.closed = True
        if self.error is not None:
            raise self.error
        return False


def test_result_text_prefers_structured_content():
    result = SimpleNamespace(structuredContent={"ok": True}, content=[])

    assert result_text(result) == '{"ok": true}'


def test_result_text_joins_text_blocks():
    result = SimpleNamespace(
        content=[SimpleNamespace(text="first"), SimpleNamespace(text="second")]
    )

    assert result_text(result) == "first\nsecond"


def test_result_text_handles_empty_result():
    assert result_text(SimpleNamespace(content=[])) == "(MCP tool returned no readable content)"


def test_result_is_error_supports_mcp_field_names():
    assert result_is_error(SimpleNamespace(isError=True)) is True
    assert result_is_error(SimpleNamespace(is_error=True)) is True
    assert result_is_error(SimpleNamespace(isError=False)) is False


def test_empty_server_500_is_transient_but_other_errors_are_not():
    assert _is_transient_tool_failure(
        SimpleNamespace(isError=True, content=[SimpleNamespace(text='{"code": 500, "reason": ""}')])
    ) is True
    assert _is_transient_tool_failure(
        SimpleNamespace(isError=True, content=[SimpleNamespace(text='{"code": 403, "reason": "forbidden"}')])
    ) is False


class _RetryingSession:
    def __init__(self):
        self.calls = 0

    async def call_tool(self, _name, _arguments):
        self.calls += 1
        if self.calls < 3:
            return SimpleNamespace(
                isError=True,
                content=[SimpleNamespace(text='{"code": 500, "reason": ""}')],
            )
        return SimpleNamespace(isError=False, content=[SimpleNamespace(text="ok")])


def test_call_tool_retries_empty_server_500():
    session = MCPToolSession("http://example/mcp")
    session._session = _RetryingSession()

    result = asyncio.run(session.call_tool("resources_create_or_update", {}))

    assert result_text(result) == "ok"
    assert session._session.calls == 3


def test_call_tool_returns_persistent_transient_error_without_reconnect():
    session = MCPToolSession("http://example/mcp")

    class _UnavailableSession:
        async def call_tool(self, _name, _arguments):
            return SimpleNamespace(
                isError=True,
                content=[SimpleNamespace(text='{"code": 500, "reason": ""}')],
            )

    session._session = _UnavailableSession()

    async def reconnect_should_not_run():
        raise AssertionError("active MCP tool calls must not reconnect the session")

    session.reconnect = reconnect_should_not_run

    result = asyncio.run(session.call_tool("resources_create_or_update", {}))

    assert result_is_error(result) is True
    assert "resources_create_or_update" in result_text(result)
    assert "Original server response" in result_text(result)


def test_call_tool_reports_transport_exception_as_agent_readable_error():
    session = MCPToolSession("http://example/mcp")

    class _BrokenSession:
        async def call_tool(self, _name, _arguments):
            raise TimeoutError("MCP request timed out")

    session._session = _BrokenSession()

    result = asyncio.run(session.call_tool("pods_get", {}))

    assert result_is_error(result) is True
    assert "pods_get" in result_text(result)
    assert "MCP request timed out" in result_text(result)


def test_call_tool_does_not_reconnect_for_meaningful_error():
    session = MCPToolSession("http://example/mcp")

    class _ForbiddenSession:
        async def call_tool(self, _name, _arguments):
            return SimpleNamespace(
                isError=True,
                content=[SimpleNamespace(text='{"code": 403, "reason": "forbidden"}')],
            )

    session._session = _ForbiddenSession()
    reconnects = 0

    async def reconnect():
        nonlocal reconnects
        reconnects += 1

    session.reconnect = reconnect

    result = asyncio.run(session.call_tool("resources_get", {}))

    assert result_is_error(result) is True
    assert reconnects == 0


def test_session_requires_positive_timeouts():
    with pytest.raises(ValueError, match="positive"):
        MCPToolSession("http://example/mcp", timeout_seconds=0)


def test_session_rejects_operations_before_connection():
    session = MCPToolSession("http://example/mcp")

    with pytest.raises(RuntimeError, match="not connected"):
        asyncio.run(session.list_tools())


def test_session_ignores_known_anyio_cleanup_scope_race():
    session = MCPToolSession("http://example/mcp")
    stack = _ClosingStack(
        RuntimeError("Attempted to exit a cancel scope that isn't the current tasks's current cancel scope")
    )
    session._stack = stack

    asyncio.run(session.__aexit__(None, None, None))

    assert stack.closed is True
    assert session._stack is None
    assert session._session is None


def test_session_ignores_cancel_scope_race_wrapped_in_exception_group():
    session = MCPToolSession("http://example/mcp")
    stack = _ClosingStack(
        ExceptionGroup(
            "unhandled errors in a TaskGroup",
            [
                RuntimeError(
                    "Attempted to exit a cancel scope that isn't the current tasks's current cancel scope"
                )
            ],
        )
    )
    session._stack = stack

    asyncio.run(session.__aexit__(None, None, None))

    assert stack.closed is True
    assert session._stack is None
    assert session._session is None


def test_session_still_raises_unrelated_cleanup_errors():
    session = MCPToolSession("http://example/mcp")
    stack = _ClosingStack(RuntimeError("transport closed unexpectedly"))
    session._stack = stack

    with pytest.raises(RuntimeError, match="transport closed unexpectedly"):
        asyncio.run(session.__aexit__(None, None, None))

    assert stack.closed is True
    assert session._stack is None
    assert session._session is None

