"""Paired orchestration for independent memory and baseline demo agents."""

from __future__ import annotations

import asyncio
import os
import uuid
from typing import Any

from ..config import get_provider
from .agent import DemoAgent
from .memory import backend_config, clear_memory_backend_async
from .results import DemoBatchResult, DemoRunResult, DemoSideResult, VerificationResult
from .specs import DemoSpec
from .verification import OpenShiftVerifier


def memory_preparation_instructions(max_turns: int = 60) -> str:
    """Build preparation instructions for the effective turn budget.

    The turn split must track the configured ``prepare_max_turns`` limit;
    a hardcoded budget tells the agent to reserve turn windows that do
    not exist when the operator changes the limit.
    """
    if max_turns < 1:
        raise ValueError("preparation turn budget must be positive")
    # Keep the same 56/4 split as the historical 60-turn default, and fall
    # back to a proportional reserve for small operator-configured budgets.
    capture_turns = 4 if max_turns >= 12 else max(1, max_turns // 3)
    investigate_end = max_turns - capture_turns
    return (
        f"You have at most {max_turns} turns. Use turns 1 to {investigate_end} to investigate and fix the task. "
        f"Reserve turns {investigate_end + 1} to {max_turns} for writing memories. "
        "Do not write a memory while you are still investigating, changing "
        "resources, or testing a possible fix. Before writing, use live evidence to check the original problem again. "
    "Make sure the complete fix works, including related health, connectivity, policy, and readiness checks. "
    "If a check still fails or is unclear, keep investigating. When independent verification feedback is returned, "
    "use it together with live tool evidence to find and fix what is still wrong.\n\n"
    "The purpose of this run is to leave complete memories that help the next agent fix the same task faster. "
    "When the task is fully fixed, write exactly four memories to the configured backend: MemoryHub or Hindsight. "
    "Write one memory for each heading below, in this order:\n"
    "1. Diagnosis and evidence\n"
    "2. Exact remediation\n"
    "3. Verification procedure\n"
    "4. Scope and cautions\n\n"
    "Use this format for every memory:\n"
    "<same short issue label>: <heading>:\n"
    "<clear, self-contained memory text>\n\n"
    "Use the same short issue label for all four memories. Keep each complete memory, including its label and heading, "
    "under 1,000 characters. Use simple English. Include confirmed names, namespaces, selectors, ports, directions, "
    "conditions, and evidence when they matter. Use stable identifiers only: do not save pod names, pod IPs, generated "
    "suffixes, UIDs, timestamps, restart counts, or other temporary values. Prefer namespaces, Services, container names, "
    "labels, policy names, protocols, and ports. Explain the complete cause, fix, and recovery; do not save a partial fix. "
    "Before writing, perform a completeness check: every confirmed cause must have a matching remediation and a matching "
    "verification step. If several resources, policies, selectors, directions, or ports are required for the fix, include "
    "all of them. Keep related facts consistent across the four memories; do not let one memory describe only part of the "
    "confirmed fix. "
    "Do not save guesses, temporary execution state, raw tool output, credentials, or duplicates. Follow the configured "
    "backend's extraction guidance and use the narrowest confirmed project scope."
    )


# Compatibility alias for callers that only need the default-budget text.
MEMORY_PREPARATION_INSTRUCTIONS = memory_preparation_instructions()

# Preparation is intentionally allowed more wall-clock time than the
# comparison run.  It has a larger turn budget and must both repair the
# workload and retain the resulting lessons; using the comparison timeout can
# stop it well before its configured preparation turn limit.
MEMORY_PREPARATION_TIMEOUT_SECONDS = 900.0

FUNCTIONAL_VERIFICATION_CRITERIA = [
    "frontend is Ready",
    "dependency is Ready",
    "dependency Service has a ready endpoint",
    "frontend resolves the dependency DNS name",
    "frontend dependency health check succeeds",
]

FUNCTIONAL_VERIFICATION_KEYS = (
    "frontend_ready",
    "dependency_ready",
    "service_has_dependency_endpoint",
    "dns_resolved",
    "dependency_check_succeeded",
)


def functional_verification_feedback(verification: Any) -> dict[str, Any]:
    """Return only the completion signal exposed to the agent loop."""
    evidence = verification.evidence
    return {
        "passed": verification.passed,
        "criteria": FUNCTIONAL_VERIFICATION_CRITERIA,
        **{key: evidence.get(key) for key in FUNCTIONAL_VERIFICATION_KEYS},
    }

MEMORY_CAPTURE_AFTER_VERIFICATION = (
    "Independent verification passed. The task is complete. Use the remaining preparation turns for memory capture. "
    "Write exactly four memories to the configured backend, one for each required heading: Diagnosis and evidence, "
    "Exact remediation, Verification procedure, and Scope and cautions. Use the required shared issue label, format, "
    "simple English, and length limit. Do not make further workload changes unless new evidence requires it."
)


def count_successful_memory_writes(tool_calls: list[Any]) -> int:
    """Count persisted-write attempts that did not return a tool error."""
    return sum(
        1
        for call in tool_calls
        if getattr(call, "memory_role", None) == "retain"
        and not getattr(call, "is_error", True)
    )


def normalize_provider_model(provider_name: str, model: str) -> str:
    """Normalize provider-qualified model catalog values for direct APIs."""
    if provider_name == "openai" and model.startswith("openai/"):
        return model.removeprefix("openai/")
    return model


def resolve_memoryhub_key(api_key_env: str | None = None) -> str | None:
    """Backward-compatible alias for resolving the configured demo credential."""
    return os.getenv(api_key_env or "MEMORYHUB_API_KEY")


def resolve_memory_backend_key(spec: DemoSpec, api_key_env: str | None = None) -> str | None:
    """Resolve the configured backend credential without naming a provider in the loop."""
    config = backend_config(spec)
    env_name = api_key_env or config.get("api_key_env")
    if not env_name and str(config.get("provider", "memoryhub")).lower() == "memoryhub":
        env_name = "MEMORYHUB_API_KEY"
    return os.getenv(env_name) if env_name else None


async def run_demo(
    spec: DemoSpec,
    *,
    provider_name: str,
    model: str,
    memory_system: str,
    memory_mode: str,
    api_key_env: str | None = None,
    reset_fixture: bool = True,
    on_event=None,
    prepare_memory: bool = False,
    prepare_max_turns: int | None = None,
    memory_context_id: str | None = None,
    run_id: str | None = None,
) -> DemoRunResult:
    # OpenAI's direct API expects bare model IDs (for example ``gpt-4.1``),
    # while some UI/provider catalogs qualify them as ``openai/gpt-4.1``.
    # Normalize the catalog form at the provider boundary.
    model = normalize_provider_model(provider_name, model)

    # Hindsight banks are the isolation boundary. Generate one bank per
    # preparation/comparison lifecycle and allow the configured MCP endpoint
    # to interpolate it with ``{bank_id}``.
    backend = dict(spec.memory_backend)
    selected_backend = str(memory_system or backend.get("provider", "memoryhub")).lower()
    backend["provider"] = selected_backend
    if selected_backend == "hindsight" and not backend.get("bank_id"):
        if memory_context_id:
            backend["bank_id"] = memory_context_id
        else:
            stable_run_id = run_id or uuid.uuid4().hex
            backend["bank_id"] = "llm-memory-bench-" + stable_run_id.replace("_", "-")
    elif selected_backend == "memoryhub":
        # MemoryHub uses a project as its isolation context. Keep the
        # configured project for compatibility, while allowing a later
        # preparation artifact to explicitly select another project.
        if memory_context_id:
            backend["project_id"] = memory_context_id
        memory_context_id = memory_context_id or backend.get("project_id")
    spec = spec.model_copy(update={"memory_backend": backend})
    if selected_backend == "hindsight":
        memory_context_id = backend.get("bank_id")
    elif selected_backend == "memoryhub":
        memory_context_id = backend.get("project_id")
    else:
        memory_context_id = None

    verifier = OpenShiftVerifier(spec)
    preflight = await asyncio.to_thread(verifier.preflight)
    fixture_reset = None
    if reset_fixture:
        fixture_reset = await asyncio.to_thread(verifier.reset_fixture)
        if not fixture_reset.passed:
            return DemoRunResult(
                demo_id=spec.demo_id, demo_version=spec.demo_version,
                provider=provider_name, model=model, memory_system=memory_system,
                memory_mode=memory_mode, memory_context_id=memory_context_id,
                sides={}, fixture_reset=fixture_reset,
                preflight=preflight,
            )

    # The live backend resolves its own credential convention. The UI's
    # generic RunSpec does not require an api_key_env for this experiment.
    key = resolve_memory_backend_key(spec, api_key_env)
    config_type = type("DemoProviderConfig", (), {"provider": provider_name, "model": model, "api_key_env": api_key_env})
    providers = {side: get_provider(config_type()) for side in spec.sides}

    preparation: dict[str, Any] | None = None
    if prepare_memory:
        # A new preparation is a new candidate memory set. Clear the selected
        # backend context before retaining anything so old partial memories
        # cannot silently contaminate the artifact being evaluated.
        try:
            preparation_reset = await clear_memory_backend_async(spec, key)
        except Exception as exc:
            preparation = {
                "status": "failed",
                "turns": 0,
                "elapsed_seconds": 0.0,
                "tokens_in": 0,
                "tokens_out": 0,
                "memory_writes": 0,
                "error": f"Memory context reset failed: {type(exc).__name__}: {exc}",
                "verification": None,
                "persistence": {"status": "reset_failed"},
            }
            return DemoRunResult(
                demo_id=spec.demo_id, demo_version=spec.demo_version,
                provider=provider_name, model=model, memory_system=memory_system,
                memory_mode=memory_mode, memory_context_id=memory_context_id,
                sides={}, fixture_reset=fixture_reset, preflight=preflight,
                preparation=preparation,
            )
        # Preparation uses the memory side's agent and namespace. The baseline
        # is deliberately not run and never receives memory-backend tools.
        prepare_turns = prepare_max_turns or spec.limits.max_turns
        memory = spec.sides["memory"].model_copy(
            update={"memory_capabilities": ["retain"], "memoryhub_tools": []}
        )
        prep_spec = spec.model_copy(
            update={
                "system_prompt": (
                    spec.system_prompt
                    + "\n\n"
                    + memory_preparation_instructions(prepare_turns)
                ),
                "sides": {"memory": memory, "baseline": spec.sides["baseline"]},
                "limits": spec.limits.model_copy(
                    update={
                        "max_turns": prepare_turns,
                        "timeout_seconds": max(
                            spec.limits.timeout_seconds,
                            MEMORY_PREPARATION_TIMEOUT_SECONDS,
                        ),
                    }
                ),
            }
        )
        prep_verification: dict[str, Any] | None = None

        async def verify_preparation():
            """Give preparation the independent completion signal it needs."""
            nonlocal prep_verification
            verification = await asyncio.to_thread(
                verifier.verify_until_passed, spec.sides["memory"].namespace
            )
            prep_verification = {
                "passed": verification.passed,
                "status": verification.status,
                "evidence": verification.evidence,
                "error": verification.error,
            }
            return functional_verification_feedback(verification)

        prep_agent = DemoAgent(
            side="memory",
            provider=providers["memory"],
            spec=prep_spec,
            memory_api_key=key,
            on_event=(lambda event: on_event("memory", event)) if on_event else None,
            verification_callback=verify_preparation,
            post_verification_instruction=MEMORY_CAPTURE_AFTER_VERIFICATION,
        )
        try:
            prep_outcome = await prep_agent.run()
            # Record a final independent snapshot after the agent exits. The
            # preparation callback above provides feedback during the run so
            # the agent can produce a complete memory rather than documenting
            # a partial repair.
            verification = await asyncio.to_thread(
                verifier.verify_until_passed, spec.sides["memory"].namespace
            )
            prep_verification = {
                "passed": verification.passed,
                "status": verification.status,
                "evidence": verification.evidence,
                "error": verification.error,
            }
            preparation = {
                "status": prep_outcome.status,
                "memory_context_id": memory_context_id,
                "turns": prep_outcome.turns,
                "elapsed_seconds": prep_outcome.elapsed_seconds,
                "tokens_in": prep_outcome.tokens_in,
                "tokens_out": prep_outcome.tokens_out,
                "memory_writes": count_successful_memory_writes(prep_outcome.tool_calls),
                "error": prep_outcome.error,
                "verification": prep_verification,
                "persistence": {"status": "context_reset", **preparation_reset},
            }
        except Exception as exc:
            preparation = {
                "status": "failed",
                "turns": 0,
                "elapsed_seconds": 0.0,
                "tokens_in": 0,
                "tokens_out": 0,
                "memory_writes": 0,
                "error": f"{type(exc).__name__}: {exc}",
                "verification": prep_verification,
                "persistence": {"status": "context_reset", **preparation_reset},
            }
        # The comparison must start from the same broken state as the
        # non-prepared flow, after preparation has completed.
        fixture_reset = await asyncio.to_thread(verifier.reset_fixture)
        if not fixture_reset.passed:
            return DemoRunResult(
                demo_id=spec.demo_id, demo_version=spec.demo_version,
                provider=provider_name, model=model, memory_system=memory_system,
                memory_mode=memory_mode, memory_context_id=memory_context_id,
                sides={}, fixture_reset=fixture_reset,
                preflight=preflight, preparation=preparation,
            )
        # Stop after preparation. The UI presents the memory count and asks
        # the operator to explicitly continue into the comparison phase.
        return DemoRunResult(
            demo_id=spec.demo_id, demo_version=spec.demo_version,
            provider=provider_name, model=model, memory_system=memory_system,
            memory_mode=memory_mode, sides={}, fixture_reset=fixture_reset,
            preflight=preflight, preparation=preparation,
        )

    side_events: dict[str, list[dict[str, Any]]] = {
        side: [] for side in spec.sides
    }

    async def run_side(side: str) -> tuple[str, Any]:
        events: list[dict[str, Any]] = []

        def record_event(event: dict[str, Any]) -> None:
            events.append(event)
            side_events[side].append(event)
            if on_event:
                on_event(side, event)

        async def verify_for_agent():
            verification = await asyncio.to_thread(verifier.verify_until_passed, spec.sides[side].namespace)
            return functional_verification_feedback(verification)

        agent = DemoAgent(
            side=side, provider=providers[side], spec=spec,
            memory_api_key=key if side == "memory" else None,
            on_event=record_event,
            verification_callback=verify_for_agent,
        )
        try:
            return side, await agent.run()
        except Exception as exc:
            return side, exc

    outcomes = dict(await asyncio.gather(*(run_side(side) for side in spec.sides)))
    side_results: dict[str, DemoSideResult] = {}
    for side, outcome in outcomes.items():
        if isinstance(outcome, Exception):
            side_results[side] = DemoSideResult(
                side=side, namespace=spec.sides[side].namespace,
                status="failed", error=f"{type(outcome).__name__}: {outcome}",
            )
            continue
        verification = await asyncio.to_thread(verifier.verify_until_passed, spec.sides[side].namespace)
        observed_feedback = outcome.verification
        observed_pass = bool(observed_feedback and observed_feedback.get("passed"))
        observed_verification = None
        if observed_pass:
            observed_verification = VerificationResult(
                status="passed",
                passed=True,
                evidence={
                    key: observed_feedback.get(key)
                    for key in FUNCTIONAL_VERIFICATION_KEYS
                },
            )
        # The verifier can briefly regress while readiness state catches up
        # after the agent has already received a passing check and stopped.
        # Preserve that in-run pass as the trial outcome, while retaining the
        # later re-check separately for diagnosis.
        authoritative_verification = verification
        verification_recheck = None
        if observed_verification is not None and not verification.passed:
            authoritative_verification = observed_verification
            verification_recheck = verification
        side_results[side] = DemoSideResult(
            side=side, namespace=outcome.namespace, status=outcome.status,
            content=outcome.content, elapsed_seconds=outcome.elapsed_seconds,
            turns=outcome.turns,
            tool_calls=[call.__dict__ for call in outcome.tool_calls],
            events=side_events[side],
            memory_queries=outcome.memory_queries, tokens_in=outcome.tokens_in,
            tokens_out=outcome.tokens_out, verification=authoritative_verification,
            verification_recheck=verification_recheck,
            error=outcome.error,
        )
        if authoritative_verification.status != "passed":
            side_results[side].status = "failed"
    return DemoRunResult(
        demo_id=spec.demo_id, demo_version=spec.demo_version,
        provider=provider_name, model=model, memory_system=memory_system,
        memory_mode=memory_mode, memory_context_id=memory_context_id, sides=side_results,
        fixture_reset=fixture_reset, preflight=preflight,
        preparation=preparation,
    )


def _side_metric(payload: DemoSideResult, metric: str) -> float:
    if metric == "passed":
        return 1.0 if payload.verification and payload.verification.passed else 0.0
    if metric == "kubernetes_calls":
        return float(sum(1 for call in payload.tool_calls if call.get("memory_role") is None))
    if metric == "memory_calls":
        return float(sum(1 for call in payload.tool_calls if call.get("memory_role") is not None))
    return float(getattr(payload, metric))


def _demo_metric_values(trials: list[DemoRunResult], side: str, metric: str) -> list[float]:
    values: list[float] = []
    for trial in trials:
        payload = trial.sides.get(side)
        if payload is not None:
            values.append(_side_metric(payload, metric))
    return values


def aggregate_demo_trials(trials: list[DemoRunResult]) -> dict[str, Any]:
    """Return reproducible summary statistics for a paired trial set."""
    metrics = (
        "passed",
        "turns",
        "elapsed_seconds",
        "tokens_in",
        "tokens_out",
        "kubernetes_calls",
        "memory_calls",
    )
    aggregate: dict[str, Any] = {}
    for side in ("memory", "baseline"):
        side_metrics: dict[str, Any] = {}
        for metric in metrics:
            values = _demo_metric_values(trials, side, metric)
            if not values:
                continue
            ordered = sorted(values)
            middle = len(ordered) // 2
            median = (
                ordered[middle]
                if len(ordered) % 2
                else (ordered[middle - 1] + ordered[middle]) / 2
            )
            mean = sum(values) / len(values)
            variance = sum((value - mean) ** 2 for value in values) / len(values)
            side_metrics[metric] = {
                "count": len(values),
                "mean": round(mean, 4),
                "median": round(median, 4),
                "min": round(min(values), 4),
                "max": round(max(values), 4),
                "stdev": round(variance ** 0.5, 4),
            }
        aggregate[side] = side_metrics

    # Pair by trial, never positionally: a trial can lose one side without
    # losing the other (for example a side-specific preflight failure), and
    # zipping the two per-side lists would silently pair values from
    # different trials. Incomplete trials are dropped deterministically.
    complete_trials = [
        trial
        for trial in trials
        if trial.sides.get("memory") is not None and trial.sides.get("baseline") is not None
    ]
    paired: dict[str, list[float]] = {}
    for metric in metrics[1:]:
        paired[metric] = [
            round(
                _side_metric(trial.sides["baseline"], metric)
                - _side_metric(trial.sides["memory"], metric),
                4,
            )
            for trial in complete_trials
        ]
    aggregate["paired_difference_baseline_minus_memory"] = paired
    return aggregate


async def run_comparison_batch(
    spec: DemoSpec,
    *,
    provider_name: str,
    model: str,
    memory_system: str,
    memory_mode: str,
    memory_context_id: str,
    repetitions: int,
    api_key_env: str | None = None,
    on_event=None,
    run_id: str | None = None,
) -> DemoBatchResult:
    """Run repeated comparisons against one populated backend context."""
    if repetitions < 1:
        raise ValueError("comparison repetitions must be positive")
    trials: list[DemoRunResult] = []
    for index in range(1, repetitions + 1):
        if on_event:
            on_event(
                "memory",
                {
                    "event": "batch_progress",
                    "trial": index,
                    "repetitions": repetitions,
                },
            )
        trial_id = f"{run_id or uuid.uuid4().hex}-trial-{index:03d}"
        trial = await run_demo(
            spec,
            provider_name=provider_name,
            model=model,
            memory_system=memory_system,
            memory_mode=memory_mode,
            api_key_env=api_key_env,
            reset_fixture=True,
            on_event=on_event,
            prepare_memory=False,
            memory_context_id=memory_context_id,
            run_id=trial_id,
        )
        trials.append(trial)
    return DemoBatchResult(
        demo_id=spec.demo_id,
        demo_version=spec.demo_version,
        provider=provider_name,
        model=normalize_provider_model(provider_name, model),
        memory_system=memory_system,
        memory_mode=memory_mode,
        memory_context_id=memory_context_id,
        repetitions=repetitions,
        trials=trials,
        aggregates=aggregate_demo_trials(trials),
    )
