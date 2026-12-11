"""Contracts and execution support for paired operational demos."""

from .results import DemoRunResult, DemoSideResult, VerificationResult
from .config import load_demo_spec
from .runtime import (
    DemoToolRuntime,
    MEMORYHUB_SEARCH_NAME,
    MEMORYHUB_WRITE_NAME,
    clear_memoryhub_project,
)
from .memory import (
    LiveMemoryBackend,
    MemoryCapability,
    MemoryHubBackend,
    HindsightBackend,
    clear_memory_backend,
    memory_backend_has_memories,
    list_live_backends,
    create_live_backend,
)
from .agent import DemoAgent, DemoAgentResult, DemoToolCall
from .verification import OpenShiftVerifier
from .driver import MEMORY_PREPARATION_INSTRUCTIONS, memory_preparation_instructions, run_demo
from .specs import DemoLimits, DemoSideSpec, DemoSpec

__all__ = [
    "DemoLimits",
    "DemoRunResult",
    "DemoSideResult",
    "DemoSideSpec",
    "DemoSpec",
    "VerificationResult",
    "load_demo_spec",
    "DemoToolRuntime",
    "MEMORYHUB_SEARCH_NAME",
    "MEMORYHUB_WRITE_NAME",
    "clear_memoryhub_project",
    "LiveMemoryBackend",
    "MemoryCapability",
    "MemoryHubBackend",
    "HindsightBackend",
    "clear_memory_backend",
    "memory_backend_has_memories",
    "list_live_backends",
    "create_live_backend",
    "DemoAgent",
    "DemoAgentResult",
    "DemoToolCall",
    "OpenShiftVerifier",
    "run_demo",
    "MEMORY_PREPARATION_INSTRUCTIONS",
    "memory_preparation_instructions",
]
