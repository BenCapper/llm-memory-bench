"""Independent direct-oc fixture reset and OpenShift verification."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any

from .results import VerificationResult
from .specs import DemoSpec


class OpenShiftVerifier:
    """Verify live demo state without using either MCP server."""

    def __init__(self, spec: DemoSpec, *, oc_timeout_seconds: float = 20.0):
        self.spec = spec
        self.timeout = oc_timeout_seconds
        self.context_env = str(spec.verification.get("context_env", "OPENSHIFT_CONTEXT"))
        self.context = os.getenv(self.context_env)
        self.kubeconfig = os.getenv("KUBECONFIG")
        self.service_account_dir = Path(
            os.getenv(
                "OPENSHIFT_SERVICE_ACCOUNT_DIR",
                "/var/run/secrets/kubernetes.io/serviceaccount",
            )
        )

    def preflight(self) -> dict[str, Any]:
        return {"server": self._oc(["whoami", "--show-server"]).strip()}

    def verify(self, namespace: str, *, include_logs: bool = True) -> VerificationResult:
        config = self.spec.verification
        try:
            frontend = self._active_pod(namespace, config["frontend_pod_selector"])
            dependency = self._active_pod(namespace, config["dependency_pod_selector"])
            service = self._oc_json(["-n", namespace, "get", "endpoints", config["service"]])
        except Exception as exc:
            return VerificationResult(
                status="unavailable", passed=False, error=f"{type(exc).__name__}: {exc}"
            )

        dependency_ip = dependency.get("status", {}).get("podIP")
        endpoints = [
            address.get("ip")
            for subset in service.get("subsets", [])
            for address in subset.get("addresses", [])
            if address.get("ip")
        ]
        latest_log = ""
        if include_logs and frontend.get("metadata", {}).get("name"):
            latest_log = self._oc([
                "-n", namespace, "logs", frontend["metadata"]["name"],
                "-c", config["frontend_container"],
                f"--tail={self.spec.verification.get('log_tail_lines', 100)}",
            ])
        log_lines = [
            line for line in latest_log.splitlines()
            if line.startswith(tuple(config.get("dependency_log_prefixes", [])))
        ]
        latest_check = log_lines[-1] if log_lines else ""
        dns_resolved = bool(
            latest_check.startswith(config["dependency_success_log_prefix"])
            or config["dns_resolved_log_marker"] in latest_check
        )
        succeeded = latest_check.startswith(config["dependency_success_log_prefix"])
        frontend_ready = self._ready(frontend)
        dependency_ready = self._ready(dependency)
        evidence = {
            "frontend_ready": frontend_ready,
            "dependency_ready": dependency_ready,
            "frontend_phase": frontend.get("status", {}).get("phase"),
            "frontend_restarts": self._restarts(frontend),
            "service_endpoint_count": len(endpoints),
            "service_has_dependency_endpoint": bool(dependency_ip and dependency_ip in endpoints),
            "dns_resolved": dns_resolved,
            "dependency_check_succeeded": succeeded,
            "latest_dependency_log": latest_check,
        }
        passed = all([
            evidence["frontend_ready"],
            evidence["dependency_ready"],
            evidence["service_has_dependency_endpoint"],
            evidence["dns_resolved"],
            evidence["dependency_check_succeeded"],
        ])
        return VerificationResult(status="passed" if passed else "failed", passed=passed, evidence=evidence)

    def verify_until_passed(
        self,
        namespace: str,
        *,
        include_logs: bool = True,
        poll_seconds: float = 2.0,
        wait_seconds: float = 10.0,
    ) -> VerificationResult:
        """Wait for Kubernetes readiness and probes to converge after a fix.

        A policy update can be effective before the frontend readiness probe has
        observed it.  Treat a failed snapshot as provisional during this short
        convergence window, while retaining the final independent evidence.
        """
        deadline = time.monotonic() + wait_seconds
        result = self.verify(namespace, include_logs=include_logs)
        while result.passed is False and time.monotonic() < deadline:
            time.sleep(min(poll_seconds, max(0.0, deadline - time.monotonic())))
            result = self.verify(namespace, include_logs=include_logs)
        return result

    def reset_fixture(self, *, poll_seconds: float = 2.0, wait_seconds: float = 45.0) -> VerificationResult:
        try:
            for side in self.spec.sides.values():
                for item in self.spec.fixture.get("resources", []):
                    resource, name = item["resource"].split("/", 1)
                    self._oc([
                        "-n", side.namespace, "patch", resource, name,
                        "--type", item.get("patch_type", "merge"),
                        "-p", json.dumps(item["patch"]),
                    ])
            deadline = time.monotonic() + wait_seconds
            while time.monotonic() < deadline:
                states = [self.verify(side.namespace, include_logs=False) for side in self.spec.sides.values()]
                if all(self._fixture_is_broken(state) for state in states):
                    return VerificationResult(status="passed", passed=True, evidence={"sides": [s.evidence for s in states]})
                time.sleep(poll_seconds)
            return VerificationResult(status="failed", passed=False, error="fixture did not reach the expected broken state")
        except Exception as exc:
            return VerificationResult(status="unavailable", passed=False, error=f"{type(exc).__name__}: {exc}")

    def _active_pod(self, namespace: str, selector: str) -> dict[str, Any]:
        payload = self._oc_json(["-n", namespace, "get", "pods", "-l", selector])
        pods = [pod for pod in payload.get("items", []) if pod.get("metadata", {}).get("deletionTimestamp") is None]
        if not pods:
            raise RuntimeError(f"no active pod matched {selector!r} in {namespace}")
        # Kubernetes does not guarantee list ordering. During a rollout there
        # can be multiple matching pods, and choosing the first one can make
        # verification read stale logs/readiness from an older replica.
        pods.sort(
            key=lambda pod: pod.get("metadata", {}).get("creationTimestamp", ""),
            reverse=True,
        )
        return pods[0]

    def _oc(self, args: list[str]) -> str:
        command = ["oc"]
        if self.kubeconfig:
            command.extend(["--kubeconfig", self.kubeconfig])
        if self.context:
            command.extend(["--context", self.context])
        else:
            host = os.getenv("KUBERNETES_SERVICE_HOST")
            port = os.getenv("KUBERNETES_SERVICE_PORT_HTTPS", "443")
            token_path = self.service_account_dir / "token"
            ca_path = self.service_account_dir / "ca.crt"
            if not host or not token_path.is_file() or not ca_path.is_file():
                raise RuntimeError(
                    f"Set {self.context_env} with a kubeconfig, or provide the in-cluster "
                    "service-account credentials"
                )
            token = token_path.read_text(encoding="utf-8").strip()
            if not token:
                raise RuntimeError(f"In-cluster service-account token is empty: {token_path}")
            command.extend(
                [
                    "--server",
                    f"https://{host}:{port}",
                    "--token",
                    token,
                    "--certificate-authority",
                    str(ca_path),
                ]
            )
        completed = subprocess.run(
            [*command, *args],
            capture_output=True,
            text=True,
            timeout=self.timeout,
            check=False,
        )
        if completed.returncode:
            raise RuntimeError(completed.stderr.strip() or f"oc exited {completed.returncode}")
        return completed.stdout

    def _oc_json(self, args: list[str]) -> dict[str, Any]:
        return json.loads(self._oc([*args, "-o", "json"]))

    @staticmethod
    def _ready(pod: dict[str, Any]) -> bool:
        return any(c.get("type") == "Ready" and c.get("status") == "True" for c in pod.get("status", {}).get("conditions", []))

    @staticmethod
    def _restarts(pod: dict[str, Any]) -> int:
        return sum(int(c.get("restartCount", 0)) for c in pod.get("status", {}).get("containerStatuses", []))

    @staticmethod
    def _selector_matches(selector: dict[str, Any], labels: dict[str, str]) -> bool:
        if not all(labels.get(k) == v for k, v in selector.get("matchLabels", {}).items()):
            return False
        for expression in selector.get("matchExpressions", []):
            key = expression.get("key")
            values = expression.get("values", [])
            operator = expression.get("operator")
            if operator == "In" and labels.get(key) not in values:
                return False
            if operator == "NotIn" and labels.get(key) in values:
                return False
            if operator == "Exists" and key not in labels:
                return False
            if operator == "DoesNotExist" and key in labels:
                return False
        return True

    @classmethod
    def _same_policy_spec(cls, actual: Any, expected: Any) -> bool:
        actual = cls._without_none(actual)
        expected = cls._without_none(expected)
        actual_types = set(actual.get("policyTypes", [])) if isinstance(actual, dict) else set()
        expected_types = set(expected.get("policyTypes", [])) if isinstance(expected, dict) else set()
        if actual_types == expected_types == {"Egress"} and actual.get("ingress") == []:
            actual.pop("ingress")
        if actual_types == expected_types == {"Ingress"} and actual.get("egress") == []:
            actual.pop("egress")
        return cls._canonical(actual) == cls._canonical(expected)

    @classmethod
    def _without_none(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return {key: cls._without_none(item) for key, item in value.items() if item is not None}
        if isinstance(value, list):
            return [cls._without_none(item) for item in value]
        return value

    @classmethod
    def _canonical(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return {key: cls._canonical(item) for key, item in sorted(value.items())}
        if isinstance(value, list):
            items = [cls._canonical(item) for item in value]
            return sorted(items, key=lambda item: json.dumps(item, sort_keys=True))
        return value

    @classmethod
    def _same(cls, actual: Any, expected: Any) -> bool:
        if isinstance(actual, dict) and isinstance(expected, dict):
            return actual.keys() == expected.keys() and all(cls._same(actual[k], expected[k]) for k in actual)
        if isinstance(actual, list) and isinstance(expected, list):
            return sorted((json.dumps(v, sort_keys=True) for v in actual)) == sorted(json.dumps(v, sort_keys=True) for v in expected)
        return actual == expected

    def _fixture_is_broken(self, result: VerificationResult) -> bool:
        evidence = result.evidence
        return (
            evidence.get("service_has_dependency_endpoint") is True
            and evidence.get("frontend_ready") is False
            and evidence.get("dependency_ready") is True
            and evidence.get("dependency_check_succeeded") is False
        )
