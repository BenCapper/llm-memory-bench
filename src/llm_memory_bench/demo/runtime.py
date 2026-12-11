"""Scenario-scoped MCP tools and mutation guards for paired demos."""

from __future__ import annotations

import asyncio
import os
from contextlib import AsyncExitStack
from typing import Any

import yaml

from .mcp import MCPToolSession, result_is_error, result_text
from .memory import (
    MemoryCapability,
    backend_config,
    clear_memoryhub_project,
    create_live_backend,
)
from .specs import DemoSideSpec, DemoSpec

MEMORYHUB_SEARCH_NAME = "memoryhub_search"
MEMORYHUB_WRITE_NAME = "memoryhub_write"


class DemoToolRuntime:
    """Expose only the tools configured for one demo side."""

    def __init__(
        self,
        *,
        side: str,
        spec: DemoSpec,
        memoryhub_api_key: str | None = None,
        memory_api_key: str | None = None,
        timeout_seconds: float | None = None,
    ):
        if side not in spec.sides:
            raise ValueError(f"Unknown demo side: {side}")
        self.side = side
        self.spec = spec
        self.side_spec: DemoSideSpec = spec.sides[side]
        self.namespace = self.side_spec.namespace
        self.timeout_seconds = timeout_seconds or spec.limits.tool_timeout_seconds
        self.memory_api_key = memory_api_key if memory_api_key is not None else memoryhub_api_key
        self._stack: AsyncExitStack | None = None
        self.kubernetes: MCPToolSession | None = None
        self.memory_backend = None
        self._tools: dict[str, dict[str, Any]] = {}
        self._memory_roles: dict[str, MemoryCapability] = {}
        self.memory_recall_completed = False
        self.memory_write_enabled = False
        self.memory_write_completed = False

    async def __aenter__(self) -> "DemoToolRuntime":
        self._stack = AsyncExitStack()
        await self._stack.__aenter__()
        try:
            endpoint = os.getenv(self.side_spec.kubernetes_endpoint_env)
            if not endpoint:
                raise ValueError(
                    f"Set {self.side_spec.kubernetes_endpoint_env} for the {self.side} MCP endpoint"
                )
            self.kubernetes = await self._open_session(endpoint)
            discovered = await self.kubernetes.list_tools()
            by_name = {str(tool.name): self._tool_definition(tool) for tool in discovered}
            missing = set(self.side_spec.kubernetes_tools) - set(by_name)
            if missing:
                raise ValueError(
                    f"MCP endpoint for {self.side} is missing configured tools: "
                    + ", ".join(sorted(missing))
                )
            self._tools.update({name: by_name[name] for name in self.side_spec.kubernetes_tools})

            capabilities = self.memory_capabilities
            if capabilities:
                self.memory_backend = create_live_backend(
                    self.spec,
                    api_key=self.memory_api_key,
                    timeout_seconds=self.timeout_seconds,
                )
                await self._stack.enter_async_context(self.memory_backend)
                for tool in self.memory_backend.tools(capabilities):
                    self._tools[tool["name"]] = tool
                    role = self.memory_backend.role_for_tool(tool["name"])
                    if role:
                        self._memory_roles[tool["name"]] = role
            return self
        except BaseException as exc:
            await self._stack.__aexit__(type(exc), exc, exc.__traceback__)
            self._stack = None
            self.kubernetes = None
            self.memory_backend = None
            raise

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._stack is not None:
            await self._stack.__aexit__(exc_type, exc, tb)
        self._stack = None
        self.kubernetes = None
        self.memory_backend = None

    @property
    def memory_capabilities(self) -> set[MemoryCapability]:
        configured = set(self.side_spec.memory_capabilities)
        legacy = set(self.side_spec.memoryhub_tools)
        capabilities: set[MemoryCapability] = set(configured)  # type: ignore[arg-type]
        if MEMORYHUB_SEARCH_NAME in legacy:
            capabilities.add("recall")
        if MEMORYHUB_WRITE_NAME in legacy:
            capabilities.add("retain")
        return capabilities

    @property
    def recall_tool_name(self) -> str | None:
        discovered = next(
            (name for name, role in self._memory_roles.items() if role == "recall"),
            None,
        )
        if discovered:
            return discovered
        if MEMORYHUB_SEARCH_NAME in self._tools:
            return MEMORYHUB_SEARCH_NAME
        return None

    @property
    def retain_tool_name(self) -> str | None:
        configured = next(
            (name for name, role in self._memory_roles.items() if role == "retain"),
            None,
        )
        if configured:
            return configured
        if MEMORYHUB_WRITE_NAME in self._tools:
            return MEMORYHUB_WRITE_NAME
        return None

    def memory_role_for_tool(self, name: str) -> MemoryCapability | None:
        role = self._memory_roles.get(name)
        if role:
            return role
        if name == MEMORYHUB_SEARCH_NAME and name in self._tools:
            return "recall"
        if name == MEMORYHUB_WRITE_NAME and name in self._tools:
            return "retain"
        return None

    @property
    def recall_completed(self) -> bool:
        return self.memory_recall_completed

    @property
    def memory_search_completed(self) -> bool:
        """Deprecated alias retained for older callers."""
        return self.memory_recall_completed

    @memory_search_completed.setter
    def memory_search_completed(self, value: bool) -> None:
        self.memory_recall_completed = value

    def tools_for_turn(self) -> list[dict[str, Any]]:
        """Hide memory-side mutation tools until the required search succeeds."""

        allowed: set[str] | None = None
        if self.requires_recall_before_change and not self.memory_recall_completed:
            allowed = set(self.spec.read_only_tools)
            recall_name = self.recall_tool_name
            if recall_name:
                allowed.add(recall_name)
        if self._requires_memory_write and not self.memory_write_enabled:
            allowed = (allowed or set(self._tools)) - {
                name for name, role in self._memory_roles.items() if role == "retain"
            }
            if MEMORYHUB_WRITE_NAME in self._tools:
                allowed.discard(MEMORYHUB_WRITE_NAME)
        if allowed is not None:
            return [tool for name, tool in self._tools.items() if name in allowed]
        return list(self._tools.values())

    @property
    def requires_recall_before_change(self) -> bool:
        return (
            self.side == "memory"
            and self.spec.memory_search_required_before_change
            and "recall" in self.memory_capabilities
            and self.recall_tool_name is not None
        )

    @property
    def _requires_memory_write(self) -> bool:
        return (
            self.side == "memory"
            and "retain" in self.memory_capabilities
            and not self.memory_write_completed
        )

    def enable_memory_writes(self) -> None:
        """Unlock durable writes after independent verification passes."""
        self.memory_write_enabled = True

    async def call(self, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        """Execute one configured tool after applying scenario guards."""

        if name in self._memory_roles:
            if self.memory_backend is None:
                return "Memory backend is not configured for this side.", True
            if self._memory_roles[name] == "retain" and not self.memory_write_enabled:
                return "Blocked: verify recovery before writing memory.", True
            result = await self.memory_backend.call(name, arguments)
            if self._memory_roles[name] == "recall" and not result[1]:
                self.memory_recall_completed = True
            if self._memory_roles[name] == "retain" and not result[1]:
                self.memory_write_completed = True
            return result
        if name not in self._tools:
            return f"Blocked: {name!r} is not enabled for this demo side.", True
        if name in self.spec.change_making_tools:
            if self.requires_recall_before_change and not self.memory_recall_completed:
                return "Blocked: recall the configured memory backend before making a Kubernetes change.", True
            allowed, reason = self._validate_change(name, arguments)
            if not allowed:
                return f"Blocked: {reason}", True
        if self.kubernetes is None:
            return "Kubernetes MCP is not connected.", True
        arguments = self._enforce_namespace(name, arguments)
        try:
            result = await asyncio.wait_for(
                self.kubernetes.call_tool(name, arguments), timeout=self.timeout_seconds
            )
        except Exception as exc:
            return f"Tool failed: {type(exc).__name__}: {exc}", True
        return result_text(result), result_is_error(result)

    def _validate_change(self, name: str, arguments: dict[str, Any]) -> tuple[bool, str]:
        if name != "resources_create_or_update":
            return False, f"change tool {name!r} has no demo-specific write guard"
        resource_text = arguments.get("resource")
        if not isinstance(resource_text, str) or not resource_text.strip():
            return False, "the apply manifest must be a non-empty string"
        try:
            manifest = yaml.safe_load(resource_text)
        except yaml.YAMLError as exc:
            return False, f"the apply manifest is invalid YAML: {exc}"
        if not isinstance(manifest, dict):
            return False, "the apply manifest must describe one Kubernetes resource"
        metadata = manifest.get("metadata")
        if not isinstance(metadata, dict):
            return False, "the resource manifest must include metadata"
        if metadata.get("namespace") != self.namespace:
            return False, f"the manifest namespace must be {self.namespace!r}"
        resource_id = f"{str(manifest.get('kind', '')).lower()}/{metadata.get('name', '')}"
        if resource_id not in set(self.spec.change_resources):
            return False, f"resource {resource_id!r} is not writable in this demo"
        api_version = manifest.get("apiVersion")
        if not isinstance(api_version, str) or not api_version.strip():
            return False, "the manifest must include a non-empty apiVersion"
        allowed_versions = self.spec.change_resource_api_versions.get(resource_id)
        if allowed_versions and api_version not in allowed_versions:
            return False, (
                f"apiVersion {api_version!r} is not allowed for {resource_id!r}; "
                f"expected one of {', '.join(allowed_versions)}"
            )
        return True, ""

    def _enforce_namespace(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        properties = self._tools[name].get("parameters", {}).get("properties", {})
        names = {key for key in ("namespace", "namespace_name") if key in properties}
        arguments = dict(arguments)
        for key in names:
            if arguments.get(key) and arguments[key] != self.namespace:
                raise ValueError(f"this side is restricted to namespace {self.namespace!r}")
            arguments[key] = self.namespace
        return arguments

    async def _open_session(self, endpoint: str) -> MCPToolSession:
        if self._stack is None:
            raise RuntimeError("runtime is not entering")
        return await self._stack.enter_async_context(
            MCPToolSession(
                endpoint,
                timeout_seconds=self.timeout_seconds,
                sse_read_timeout_seconds=self.timeout_seconds,
            )
        )

    @staticmethod
    def _tool_definition(tool: Any) -> dict[str, Any]:
        schema = getattr(tool, "inputSchema", None)
        if schema is None:
            schema = getattr(tool, "input_schema", None)
        return {
            "name": str(tool.name),
            "description": str(getattr(tool, "description", "")),
            "parameters": schema or {"type": "object", "properties": {}},
        }
