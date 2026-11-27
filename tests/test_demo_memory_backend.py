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
