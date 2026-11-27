"""Live memory-backend contracts and the MemoryHub compatibility adapter."""

from __future__ import annotations

import asyncio
import json
import os
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from contextlib import AsyncExitStack
from typing import Any, Literal

from .mcp import MCPToolSession, result_is_error, result_text

MemoryCapability = Literal["recall", "retain", "reflect"]


class LiveMemoryBackend(ABC):
    """Run-scoped live memory integration used by the operational demo."""

    name: str

    def __init__(self, *, config: dict[str, Any], timeout_seconds: float):
        self.config = config
        self.timeout_seconds = timeout_seconds

    @abstractmethod
    async def __aenter__(self) -> "LiveMemoryBackend":
        ...

    @abstractmethod
    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        ...

    @abstractmethod
    def tools(self, capabilities: set[MemoryCapability]) -> list[dict[str, Any]]:
        """Return provider-facing tools for the requested capabilities."""
        ...

    @abstractmethod
    def role_for_tool(self, name: str) -> MemoryCapability | None:
        ...

    @abstractmethod
    async def call(self, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        ...

    async def wait_for_writes(self) -> dict[str, Any]:
        """Wait for asynchronous persistence where a backend requires it."""
        return {"status": "not_required"}

    async def verify_visibility(self) -> dict[str, Any]:
        """Confirm that newly retained information is available to recall."""
        return {"status": "not_supported"}

    async def clear(self) -> dict[str, Any]:
        """Clear the configured isolated context when the backend supports it."""
        return {"status": "not_supported"}


class HindsightBackend(LiveMemoryBackend):
    """Live adapter for native bank-scoped Hindsight MCP."""

    name = "hindsight"

    def __init__(self, *, config: dict[str, Any], timeout_seconds: float):
        super().__init__(config=config, timeout_seconds=timeout_seconds)
        self._stack: AsyncExitStack | None = None
        self._session: MCPToolSession | None = None
        self._tools: dict[str, str] = {}
        self._operation_ids: list[str] = []

    async def __aenter__(self) -> "HindsightBackend":
        endpoint_env = str(self.config.get("endpoint_env", "HINDSIGHT_MCP_URL"))
        endpoint = os.getenv(endpoint_env)
        if not endpoint:
            raise ValueError(f"Set {endpoint_env} for Hindsight MCP")
        bank_id = self.config.get("bank_id")
        if bank_id:
            endpoint = endpoint.format(bank_id=bank_id)
        operation_status_env = self.config.get("operation_status_url_env")
        if operation_status_env and not self.config.get("operation_status_url"):
            self.config["operation_status_url"] = os.getenv(str(operation_status_env))
        self._stack = AsyncExitStack()
        await self._stack.__aenter__()
        try:
            self._session = await self._stack.enter_async_context(
                MCPToolSession(
                    endpoint,
                    timeout_seconds=self.timeout_seconds,
                    sse_read_timeout_seconds=self.timeout_seconds,
                )
            )
            return self
        except BaseException as exc:
            await self._stack.__aexit__(type(exc), exc, exc.__traceback__)
            self._stack = None
            self._session = None
            raise

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is None and self._operation_ids:
            persistence = await self.wait_for_writes()
            if persistence.get("status") != "completed":
                raise RuntimeError("Hindsight retention did not complete: " + json.dumps(persistence))
        if self._stack is not None:
            await self._stack.__aexit__(exc_type, exc, tb)
        self._stack = None
        self._session = None

    def tools(self, capabilities: set[MemoryCapability]) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        if "retain" in capabilities:
            self._tools["retain"] = "retain"
            result.append({
                "name": "retain",
                "description": "Store durable information in the current Hindsight bank.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "content": {"type": "string"},
                        "context": {"type": "string"},
                        "tags": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["content"],
                    "additionalProperties": True,
                },
            })
        if "recall" in capabilities:
            self._tools["recall"] = "recall"
            result.append({
                "name": "recall",
                "description": "Retrieve relevant information from the current Hindsight bank.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "budget": {"type": "string"},
                        "max_tokens": {"type": "integer"},
                    },
                    "required": ["query"],
                    "additionalProperties": True,
                },
            })
        if "reflect" in capabilities:
            self._tools["reflect"] = "reflect"
            result.append({
                "name": "reflect",
                "description": "Analyze relevant information in the current Hindsight bank.",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                    "additionalProperties": True,
                },
            })
        return result

    def role_for_tool(self, name: str) -> MemoryCapability | None:
        role = self._tools.get(name)
        return role if role in {"recall", "retain", "reflect"} else None

    async def call(self, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        if self._session is None:
            return "Hindsight is not connected.", True
        role = self.role_for_tool(name)
        if role is None:
            return f"Hindsight tool {name!r} is not configured.", True
        try:
            result = await asyncio.wait_for(
                self._session.call_tool(name, arguments), timeout=self.timeout_seconds
            )
        except Exception as exc:
            return f"Hindsight {role} failed: {type(exc).__name__}: {exc}", True
        text = result_text(result)
        if role == "retain" and not result_is_error(result):
            operation_id = self._operation_id(text)
            if operation_id:
                self._operation_ids.append(operation_id)
        return text, result_is_error(result)

    async def wait_for_writes(self) -> dict[str, Any]:
        """Poll configured Hindsight operation URLs, if the API is exposed."""
        if not self._operation_ids:
            return {"status": "no_operations", "operations": 0}
        template = self.config.get("operation_status_url")
        if not template:
            return {
                "status": "unverified",
                "operations": len(self._operation_ids),
                "reason": "operation_status_url is not configured",
            }
        started = time.monotonic()
        deadline = started + self.timeout_seconds
        pending = set(self._operation_ids)
        terminal = {"completed", "failed", "error", "cancelled"}
        while pending and time.monotonic() < deadline:
            for operation_id in list(pending):
                payload = await asyncio.to_thread(
                    self._get_json,
                    str(template).format(
                        operation_id=operation_id,
                        bank_id=self.config.get("bank_id", ""),
                    ),
                )
                status = str(payload.get("status", "")).lower()
                if status in terminal:
                    pending.remove(operation_id)
                    if status != "completed":
                        return {
                            "status": "failed",
                            "operations": len(self._operation_ids),
                            "failed_operation": operation_id,
                            "operation_status": status,
                        }
            if pending:
                await asyncio.sleep(min(1.0, max(0.0, deadline - time.monotonic())))
        return {
            "status": "completed" if not pending else "timed_out",
            "operations": len(self._operation_ids),
            "pending": sorted(pending),
            "elapsed_seconds": round(time.monotonic() - started, 3),
        }

    @staticmethod
    def _operation_id(text: str) -> str | None:
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return None
        if isinstance(payload, dict):
            value = payload.get("operation_id") or payload.get("operationId")
            return str(value) if value else None
        return None

    @staticmethod
    def _get_json(url: str) -> dict[str, Any]:
        try:
            with urllib.request.urlopen(url, timeout=10) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Hindsight operation status request failed: {exc}") from exc
        if not isinstance(payload, dict):
            raise RuntimeError("Hindsight operation status returned a non-object response")
        return payload


class MemoryHubBackend(LiveMemoryBackend):
    """Live adapter for MemoryHub's registered session and action tool."""

    name = "memoryhub"

    def __init__(
        self,
        *,
        config: dict[str, Any],
        api_key: str | None,
        timeout_seconds: float,
    ):
        super().__init__(config=config, timeout_seconds=timeout_seconds)
        self.api_key = api_key
        self.project_id = config.get("project_id")
        self.endpoint: str | None = None
        self.action_tool = str(config.get("action_tool", "memory"))
        self._stack: AsyncExitStack | None = None
        self._session: MCPToolSession | None = None
        self._tools: dict[str, str] = {}

    async def __aenter__(self) -> "MemoryHubBackend":
        if not self.api_key:
            raise ValueError("MemoryHub API key is required for the memory side")
        endpoint_env = str(self.config.get("endpoint_env", "MEMORYHUB_MCP_URL"))
        self.endpoint = os.getenv(endpoint_env)
        if not self.endpoint:
            raise ValueError(f"Set {endpoint_env} for MemoryHub MCP")
        if not self.project_id:
            raise ValueError("MemoryHub project_id is required")
        self._stack = AsyncExitStack()
        await self._stack.__aenter__()
        try:
            self._session = await self._stack.enter_async_context(
                MCPToolSession(
                    self.endpoint,
                    timeout_seconds=self.timeout_seconds,
                    sse_read_timeout_seconds=self.timeout_seconds,
                )
            )
            tools = {str(tool.name) for tool in await self._session.list_tools()}
            if "register_session" not in tools or self.action_tool not in tools:
                raise ValueError(
                    "MemoryHub MCP must expose register_session and the configured action tool"
                )
            registered = await asyncio.wait_for(
                self._session.call_tool("register_session", {"api_key": self.api_key}),
                timeout=self.timeout_seconds,
            )
            if result_is_error(registered):
                raise RuntimeError(
                    "MemoryHub session registration failed: " + result_text(registered)
                )
            return self
        except BaseException as exc:
            await self._stack.__aexit__(type(exc), exc, exc.__traceback__)
            self._stack = None
            self._session = None
            raise

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._stack is not None:
            await self._stack.__aexit__(exc_type, exc, tb)
        self._stack = None
        self._session = None

    def tools(self, capabilities: set[MemoryCapability]) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        if "recall" in capabilities:
            name = str(self.config.get("recall_tool", "memoryhub_search"))
            self._tools[name] = "recall"
            result.append({
                "name": name,
                "description": "Search the configured project for relevant operational guidance.",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                    "additionalProperties": False,
                },
            })
        if "retain" in capabilities:
            name = str(self.config.get("retain_tool", "memoryhub_write"))
            self._tools[name] = "retain"
            result.append({
                "name": name,
                "description": "Store a durable, scenario-specific operational fact.",
                "parameters": {
                    "type": "object",
                    "properties": {"content": {"type": "string"}},
                    "required": ["content"],
                    "additionalProperties": False,
                },
            })
        return result

    def role_for_tool(self, name: str) -> MemoryCapability | None:
        role = self._tools.get(name)
        return role if role in {"recall", "retain", "reflect"} else None

    async def call(self, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        if self._session is None:
            return "MemoryHub is not connected.", True
        role = self.role_for_tool(name)
        if role == "recall":
            query = arguments.get("query")
            if not isinstance(query, str) or not query.strip():
                return "Memory recall requires a non-empty query.", True
            payload = {
                "action": "search",
                "query": query.strip(),
                "scope": "project",
                "project_id": self.project_id,
                "options": {"max_results": self.config.get("max_results", 5)},
            }
        elif role == "retain":
            content = arguments.get("content")
            if not isinstance(content, str) or not content.strip():
                return "Memory retention requires non-empty content.", True
            payload = {
                "action": "write",
                "content": content.strip(),
                "scope": "project",
                "project_id": self.project_id,
            }
        else:
            return f"Memory tool {name!r} is not configured.", True
        try:
            result = await asyncio.wait_for(
                self._session.call_tool(self.action_tool, payload),
                timeout=self.timeout_seconds,
            )
        except Exception as exc:
            return f"MemoryHub {role} failed: {type(exc).__name__}: {exc}", True
        return result_text(result), result_is_error(result)

    async def clear(self) -> dict[str, Any]:
        if self._session is None:
            raise RuntimeError("MemoryHub is not connected")
        memory_ids: list[str] = []
        cursor: str | None = None
        while True:
            result = await self._session.call_tool(
                self.action_tool,
                {
                    "action": "list",
                    "scope": "project",
                    "project_id": self.project_id,
                    "options": {"max_results": 200, "cursor": cursor, "current_only": True},
                },
            )
            if result_is_error(result):
                raise RuntimeError("MemoryHub list failed: " + result_text(result))
            try:
                payload = json.loads(result_text(result))
            except json.JSONDecodeError as exc:
                raise RuntimeError("MemoryHub list returned invalid JSON") from exc
            items = payload.get("results", []) if isinstance(payload, dict) else []
            memory_ids.extend(
                str(item["id"])
                for item in items
                if isinstance(item, dict) and item.get("id")
            )
            cursor = payload.get("cursor") if isinstance(payload, dict) else None
            if not cursor:
                break
        for memory_id in dict.fromkeys(memory_ids):
            deleted = await self._session.call_tool(
                self.action_tool,
                {"action": "delete", "memory_id": memory_id, "project_id": self.project_id},
            )
            if result_is_error(deleted):
                raise RuntimeError(f"MemoryHub delete failed for {memory_id}")
        return {"deleted": len(set(memory_ids)), "verified_empty": True}


def backend_config(spec: Any) -> dict[str, Any]:
    """Normalize new and legacy demo configuration into backend settings."""
    configured = dict(getattr(spec, "memory_backend", {}) or {})
    legacy = dict(getattr(spec, "memoryhub", {}) or {})
    for key, value in legacy.items():
        configured.setdefault(key, value)
    provider = str(configured.get("provider", "memoryhub")).lower()
    provider_config = configured.get("providers", {}).get(provider, {})
    if isinstance(provider_config, dict):
        merged = dict(configured)
        merged.update(provider_config)
        configured = merged
    configured["provider"] = provider
    configured.setdefault("project_id", getattr(spec, "memoryhub_project_id", None))
    if isinstance(configured.get("isolation"), dict):
        configured.setdefault("isolation_id", configured["isolation"].get("id"))
    return configured


def create_live_backend(
    spec: Any,
    *,
    api_key: str | None,
    timeout_seconds: float,
) -> LiveMemoryBackend:
    config = backend_config(spec)
    provider = str(config.get("provider", "memoryhub")).lower()
    if provider == "memoryhub":
        return MemoryHubBackend(config=config, api_key=api_key, timeout_seconds=timeout_seconds)
    if provider == "hindsight":
        return HindsightBackend(config=config, timeout_seconds=timeout_seconds)
    raise ValueError(f"Unsupported live demo memory backend: {provider}")


def list_live_backends() -> list[str]:
    """Return live backends available to the paired demo runtime."""
    return ["memoryhub", "hindsight"]


def clear_memory_backend(spec: Any, api_key: str | None) -> dict[str, Any]:
    """Clear the configured backend's isolated demo context."""
    return asyncio.run(_clear_memory_backend(spec, api_key))


def clear_memoryhub_project(spec: Any, api_key: str | None) -> dict[str, Any]:
    """Compatibility helper retained for the current UI reset flow."""
    return asyncio.run(_clear_memory_backend(spec, api_key))


async def _clear_memory_backend(spec: Any, api_key: str | None) -> dict[str, Any]:
    backend = create_live_backend(
        spec,
        api_key=api_key,
        timeout_seconds=spec.limits.tool_timeout_seconds,
    )
    async with backend:
        return await backend.clear()
