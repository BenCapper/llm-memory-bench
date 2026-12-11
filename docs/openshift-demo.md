# OpenShift memory demo

The OpenShift demo measures whether an agent with useful memories can resolve a
live operational problem more reliably or efficiently than an otherwise
identical agent without memory.

It runs the same scenario in two isolated namespaces:

- `demo-memory`: the agent has Kubernetes tools and the selected memory backend.
- `demo-baseline`: the agent has the same Kubernetes tools but no memory tools.

The demo is configured by a scenario YAML file. The current scenario is
`scenarios/openshift/network-policy.yaml`.

## Scenario

Each namespace contains a frontend workload and a dependency workload. The
fixture deliberately makes the frontend unhealthy by applying two independent
NetworkPolicy problems:

1. `dependency-ingress` permits TCP 8080 only from `app=frontend-v1`, while
   the live frontend uses `app=frontend`.
2. `frontend-egress` permits DNS traffic but does not permit TCP 8080 to pods
   labelled `app=dependency`.

The agent must inspect live resources, update only the two configured
NetworkPolicies, and confirm that the frontend recovers.

The fixture reset restores those policies to the broken state in both
namespaces. It does not clear the memory backend.

## Execution modes

The UI exposes three demo phases.

### Preparation only

Preparation runs one agent on the memory side. It receives Kubernetes tools and
retain/write capability, but does not receive recall/search capability. This
keeps the preparation run responsible for solving the incident and creating a
new memory set rather than benefiting from an existing set.

Before preparation starts, the selected backend context is cleared. The agent
has up to 60 preparation turns by default and a longer wall-clock timeout than
comparison runs. The preparation instructions ask it to:

- investigate and repair the workload;
- use independent verification feedback while working;
- reserve the final turns for memory capture;
- write four complete memories using the headings `Diagnosis and evidence`,
  `Exact remediation`, `Verification procedure`, and `Scope and cautions`;
- avoid temporary pod names, IPs, UIDs, timestamps, credentials, guesses, and
  partial fixes.

Preparation stops after the memory-side run. It does not run the baseline side.
The UI reports the independent verification result and the number of
successful retain calls. Failed retain calls are not counted as saved memories.

### Single comparison

A single comparison runs both sides once against a freshly reset OpenShift
fixture. The selected backend must already contain memories. The application
checks the live backend before starting rather than relying only on a local
preparation record.

The memory side can recall from the selected backend before making a change.
The baseline side cannot access the backend. Each side uses its own namespace
and MCP endpoint.

### Comparison batch

A comparison batch repeats the paired comparison against the same populated
backend context. Each trial resets both namespaces to the broken fixture first.
The number of repetitions is configurable in the sidebar; the default is five.

The batch preserves every trial, including tool traces, verification evidence,
turns, elapsed time, token counts, and errors. The UI presents pass rates,
aggregate statistics, distributions, standard deviations, and per-trial tables.
The complete result can be downloaded with the generated graphs, tables, JSON,
and traces.

## Independent verification

`OpenShiftVerifier` uses `oc` directly and does not depend on either MCP server.
This keeps the completion check independent of the agent's tools.

The functional completion criteria are:

- the frontend pod is Ready;
- the dependency pod is Ready;
- the dependency Service has an endpoint for the dependency pod;
- the frontend logs show that the dependency DNS name resolved;
- the frontend logs show a successful dependency health check.

After a change, the verifier polls for up to the configured convergence window
(10 seconds by default) so Kubernetes readiness and application probes have
time to update. A failed snapshot is sent back to the agent as functional
feedback. The feedback contains the completion criteria and the relevant
boolean evidence, not NetworkPolicy conformance details.

The verifier also performs a final independent snapshot after an agent exits.
This distinguishes agent completion from actual functional recovery. A later
snapshot is retained separately when it differs from a pass already observed
during the agent loop.

## Agent and tool flow

For each side, the flow is:

1. Reset the two namespaces to the broken fixture state.
2. Open the side-specific Kubernetes MCP session.
3. Discover the configured tools and reject an endpoint that is missing one.
4. Open the memory session only for the memory side and only with the
   capabilities allowed by the phase.
5. Run the bounded agent loop.
6. Retry transient Kubernetes MCP failures such as an empty HTTP 500 response
   a small number of times. Durable tool errors are returned to the agent.
7. Run independent verification after the agent reports completion.
8. Save the full serializable result and raw/log artifacts.

MCP teardown handles the known AnyIO cancel-scope cleanup race so a successful
agent result is not replaced by a cleanup-only exception. Genuine backend
retention failures and timeouts remain visible as preparation errors.

## Memory backends

The scenario is backend-neutral. The UI can select MemoryHub or Hindsight.
The scenario YAML supplies provider-specific endpoint environment variables and
the application supplies the selected project or bank context at runtime.

### MemoryHub

- MCP endpoint: `MEMORYHUB_MCP_URL`
- API key: `MEMORYHUB_API_KEY`
- isolation: MemoryHub project ID
- preparation operation: retain/write
- comparison operation: recall/search

### Hindsight

- MCP endpoint: `HINDSIGHT_MCP_URL`
- bank API template: `HINDSIGHT_BANK_URL`
- operation status template:
  `HINDSIGHT_OPERATION_STATUS_URL`
- isolation: Hindsight bank ID
- preparation operation: retain, followed by retention polling
- comparison operation: Hindsight recall/reflect tools as configured

The comparison preflight checks the live selected context for at least one
memory. This prevents a run from being presented as a memory comparison when
the backend is empty or the context is invalid.

## Reset controls

The OpenShift demo has separate reset actions:

- **Reset OpenShift** patches both namespaces back to the broken fixture and
  verifies that the expected unhealthy state is present. Memories are kept.
- **Reset memory** clears the selected MemoryHub project or Hindsight bank.
  OpenShift is not changed.

The controls are intentionally scoped to the OpenShift demo. Starting a new
preparation run clears the selected backend context first, because old partial
memories would contaminate the new preparation result.

## OpenShift permissions

The two MCP server service accounts run in the `kubernetes-mcp-server`
namespace. Each account has a separate Role and RoleBinding in only its own
demo namespace.

Read access is limited to the resources needed for diagnosis:

- pods, pod logs, Services, Endpoints;
- EndpointSlices;
- Deployments;
- NetworkPolicies.

Write access is limited to `patch` and `update` on these named resources:

- `networkpolicy/dependency-ingress`;
- `networkpolicy/frontend-egress`.

The deployment also grants narrowly scoped discovery access to Kubernetes API
discovery endpoints. The baseline service account has no memory-backend
capabilities.

The MCP image and its server instructions are defined in
`deploy/kubernetes-mcp-sides.yaml`. The current deployment references the
custom image `quay.io/rh_et_wd/kubernetes-mcp-server:local`; deployments should
replace this mutable tag with a reproducible version or digest for production
use.

## Deployment configuration

`deploy/openshift-demo.yaml` provides the demo application configuration and
references credentials from the `memoryhub-demo-credentials` Secret. The
application needs:

- an OpenAI/provider credential for the agent model;
- the selected MemoryHub credential when MemoryHub is used;
- the Hindsight endpoint and bank configuration when Hindsight is used;
- reachable Kubernetes MCP endpoints for both namespaces.

Credentials are environment/Secret values only. They are not part of the
scenario YAML or result artifacts.

## Adding another OpenShift scenario

Create a new scenario YAML with the same top-level contract:

1. Give it a unique `demo_id` and `demo_version`.
2. Define the task prompt and system instructions.
3. Define exactly `memory` and `baseline` sides with separate namespaces and
   MCP endpoint environment variables.
4. Classify tools as read-only or change-making.
5. List the exact resources that may be changed.
6. Define the fixture reset patches.
7. Define functional verification selectors, logs, and success criteria.
8. Define backend isolation and provider endpoint settings.

Keep the verifier functional and scenario-specific. Do not assume that a
policy shape, label, port, Service name, or DNS configuration is universal;
derive it from the live fixture and the scenario configuration.

## Result interpretation

The primary comparison is pass rate under independent verification. Token,
turn, elapsed-time, and tool-call metrics explain efficiency and variability,
but they do not replace functional success.

Preparation quality matters: a failed or partial memory can make the memory
side slower or less reliable than baseline. Results should therefore identify
the backend, preparation context, trial count, pass rates, and any backend/MCP
errors separately from agent failures.
