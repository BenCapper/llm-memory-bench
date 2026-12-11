import pytest

from llm_memory_bench.demo.driver import (
    aggregate_demo_trials,
    count_successful_memory_writes,
    memory_preparation_instructions,
    normalize_provider_model,
    resolve_memoryhub_key,
)
from llm_memory_bench.demo.results import DemoRunResult, DemoSideResult, VerificationResult


def test_openai_catalog_model_prefix_is_normalized():
    assert normalize_provider_model("openai", "openai/gpt-4.1") == "gpt-4.1"
    assert normalize_provider_model("anthropic", "anthropic/claude-sonnet-4") == "anthropic/claude-sonnet-4"


def test_demo_defaults_to_memoryhub_api_key(monkeypatch):
    monkeypatch.delenv("CUSTOM_MEMORY_KEY", raising=False)
    monkeypatch.setenv("MEMORYHUB_API_KEY", "configured")
    assert resolve_memoryhub_key() == "configured"

    monkeypatch.setenv("CUSTOM_MEMORY_KEY", "custom")
    assert resolve_memoryhub_key("CUSTOM_MEMORY_KEY") == "custom"


def test_demo_trial_aggregation_preserves_paired_differences():
    def trial(memory_turns, baseline_turns):
        return DemoRunResult(
            demo_id="demo",
            demo_version="1",
            provider="openai",
            model="gpt-4o",
            memory_system="memoryhub",
            memory_mode="prompt",
            sides={
                "memory": DemoSideResult(
                    side="memory",
                    namespace="demo-memory",
                    status="completed",
                    turns=memory_turns,
                    elapsed_seconds=float(memory_turns),
                    verification=VerificationResult(status="passed", passed=True),
                ),
                "baseline": DemoSideResult(
                    side="baseline",
                    namespace="demo-baseline",
                    status="completed",
                    turns=baseline_turns,
                    elapsed_seconds=float(baseline_turns),
                    verification=VerificationResult(status="passed", passed=True),
                ),
            },
        )

    aggregate = aggregate_demo_trials([trial(4, 10), trial(6, 8)])

    assert aggregate["memory"]["turns"]["mean"] == 5.0
    assert aggregate["baseline"]["turns"]["median"] == 9.0
    assert aggregate["paired_difference_baseline_minus_memory"]["turns"] == [6.0, 2.0]


def test_memory_write_count_excludes_failed_retain_calls():
    class Call:
        def __init__(self, is_error, memory_role="retain"):
            self.is_error = is_error
            self.memory_role = memory_role

    assert count_successful_memory_writes(
        [Call(False), Call(True), Call(False, memory_role="recall")]
    ) == 1


def test_demo_trial_pairing_aligns_by_trial_not_position():
    def result(sides):
        return DemoRunResult(
            demo_id="demo",
            demo_version="1",
            provider="openai",
            model="gpt-4o",
            memory_system="memoryhub",
            memory_mode="prompt",
            sides=sides,
        )

    def side(name, namespace, turns):
        return DemoSideResult(
            side=name,
            namespace=namespace,
            status="completed",
            turns=turns,
            elapsed_seconds=float(turns),
            verification=VerificationResult(status="passed", passed=True),
        )

    memory_only = result({"memory": side("memory", "demo-memory", 4)})
    baseline_only = result({"baseline": side("baseline", "demo-baseline", 8)})
    complete = result(
        {
            "memory": side("memory", "demo-memory", 6),
            "baseline": side("baseline", "demo-baseline", 10),
        }
    )

    # A positional zip would pair trial 1's memory turns with trial 2's
    # baseline turns and report a bogus difference; trial-aligned pairing
    # must drop incomplete trials instead.
    aggregate = aggregate_demo_trials([memory_only, baseline_only])
    assert aggregate["paired_difference_baseline_minus_memory"]["turns"] == []

    aggregate = aggregate_demo_trials([complete, baseline_only])
    assert aggregate["paired_difference_baseline_minus_memory"]["turns"] == [4.0]


def test_preparation_instructions_track_configured_turn_budget():
    default = memory_preparation_instructions()
    assert "at most 60 turns" in default
    assert "Use turns 1 to 56" in default
    assert "turns 57 to 60" in default

    custom = memory_preparation_instructions(30)
    assert "at most 30 turns" in custom
    assert "Use turns 1 to 26" in custom
    assert "turns 27 to 30" in custom
    assert "57 to 60" not in custom

    with pytest.raises(ValueError, match="positive"):
        memory_preparation_instructions(0)
