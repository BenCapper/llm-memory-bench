import asyncio
import urllib.error
import urllib.request

import pytest

from llm_memory_bench.demo.memory import (
    HindsightBackend,
    MemoryHubBackend,
    backend_config,
)
from llm_memory_bench.demo import load_demo_spec


SPEC = load_demo_spec("scenarios/openshift/network-policy.yaml")


def test_backend_config_normalizes_current_demo_configuration():
    config = backend_config(SPEC)
    assert config["provider"] == "memoryhub"
    assert config["project_id"] == "openshift-networkpolicy-demo"
    assert config["endpoint_env"] == "MEMORYHUB_MCP_URL"

    hindsight_spec = SPEC.model_copy(
        update={"memory_backend": {**SPEC.memory_backend, "provider": "hindsight"}}
    )
    hindsight = backend_config(hindsight_spec)
    assert hindsight["endpoint_env"] == "HINDSIGHT_MCP_URL"
    assert hindsight["bank_url_env"] == "HINDSIGHT_BANK_URL"
    assert hindsight["operation_status_url_env"] == "HINDSIGHT_OPERATION_STATUS_URL"


def test_memoryhub_tools_are_selected_by_capability():
    backend = MemoryHubBackend(
        config={"project_id": "demo"},
        api_key="test",
        timeout_seconds=1,
    )
    tools = backend.tools({"retain"})
    assert [tool["name"] for tool in tools] == ["memoryhub_write"]
    assert backend.role_for_tool("memoryhub_write") == "retain"
    assert backend.role_for_tool("memoryhub_search") is None


def test_hindsight_exposes_native_tools_by_capability():
    backend = HindsightBackend(config={}, timeout_seconds=1)
    tools = backend.tools({"recall", "reflect"})
    assert {tool["name"] for tool in tools} == {"recall", "reflect"}
    assert backend.role_for_tool("recall") == "recall"
    assert backend.role_for_tool("retain") is None


def test_hindsight_closes_mcp_stack_when_retention_polling_fails():
    class ClosingStack:
        def __init__(self):
            self.closed = False

        async def __aexit__(self, *_args):
            self.closed = True
            return False

    async def fail_to_persist():
        raise RuntimeError("persistence check failed")

    backend = HindsightBackend(config={}, timeout_seconds=1)
    stack = ClosingStack()
    backend._stack = stack
    backend._operation_ids.append("operation-1")
    backend.wait_for_writes = fail_to_persist

    with pytest.raises(RuntimeError, match="persistence check failed"):
        asyncio.run(backend.__aexit__(None, None, None))

    assert stack.closed is True
    assert backend._stack is None
    assert backend._session is None


def test_hindsight_clear_delegates_to_the_bank_delete_helper(monkeypatch):
    backend = HindsightBackend(
        config={
            "bank_id": "bank-1",
            "bank_url": "http://hindsight/v1/default/banks/{bank_id}",
        },
        timeout_seconds=1,
    )
    recorded = {}

    def fake_delete(url, bank_id):
        recorded["url"] = url
        recorded["bank_id"] = bank_id
        return {"deleted": 1, "verified_empty": True, "status": "deleted", "bank_id": bank_id}

    monkeypatch.setattr(backend, "_delete_bank", fake_delete)

    result = asyncio.run(backend.clear())

    assert result["status"] == "deleted"
    assert recorded["url"] == "http://hindsight/v1/default/banks/bank-1"
    assert recorded["bank_id"] == "bank-1"


def test_hindsight_clear_without_bank_url_is_configured_or_rejected(monkeypatch):
    monkeypatch.delenv("HINDSIGHT_BANK_URL", raising=False)

    unconfigured = HindsightBackend(config={}, timeout_seconds=1)
    assert asyncio.run(unconfigured.clear())["status"] == "not_configured"

    missing_url = HindsightBackend(config={"bank_id": "bank-1"}, timeout_seconds=1)
    with pytest.raises(ValueError, match="HINDSIGHT_BANK_URL"):
        asyncio.run(missing_url.clear())


def test_hindsight_delete_bank_treats_404_as_already_absent(monkeypatch):
    backend = HindsightBackend(config={}, timeout_seconds=1)

    def raise_404(request, timeout=None):
        raise urllib.error.HTTPError(request.full_url, 404, "Not Found", None, None)

    monkeypatch.setattr(urllib.request, "urlopen", raise_404)

    result = backend._delete_bank("http://hindsight/v1/default/banks/bank-1", "bank-1")

    assert result == {"deleted": 0, "verified_empty": True, "status": "already_absent"}


def test_hindsight_delete_bank_surfaces_other_http_failures(monkeypatch):
    backend = HindsightBackend(config={}, timeout_seconds=1)

    def raise_500(request, timeout=None):
        raise urllib.error.HTTPError(request.full_url, 500, "Server Error", None, None)

    monkeypatch.setattr(urllib.request, "urlopen", raise_500)

    with pytest.raises(RuntimeError, match="HTTP 500"):
        backend._delete_bank("http://hindsight/v1/default/banks/bank-1", "bank-1")
