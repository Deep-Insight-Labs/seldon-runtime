"""Data-only compiler artifacts, independent of hosted bundle authority.

An export is one bounded ``manifest.json`` with inline plan/spec data. It cannot
name other files, endpoints or credentials. Its hashes detect corruption, not a
trusted publisher: the caller must trust the compiler/export source separately.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .contracts import FunctionSpec, Plan, digest
from .executor import Execution, execute
from .native_adapter import native_request, validate_native_config, validate_native_model
from .native_schema import NATIVE_CONTRACT_ERRORS
from .output_budget import resolve
from .program_validation import validate_program
from .provider_error import ProviderError

MAX_ARTIFACT_BYTES = 2 * 1024 * 1024
RUNTIME_VERSION = "0.1.1.dev7"
_SHA256 = r"^[0-9a-f]{64}$"
Capability = Literal["chat", "structured_output", "tools", "choice", "extract"]
OptimizerContract = Literal[
    "optimizer-correctness-v1",
    "optimizer-correctness-v2",
    "optimizer-correctness-v3",
    "optimizer-correctness-v4",
    "optimizer-correctness-v5",
    "optimizer-correctness-v6",
    "optimizer-correctness-v7",
    "optimizer-correctness-v8",
]


class ArtifactError(ValueError):
    """A bounded code only; never includes input data, credentials or file paths."""


class _Data(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class ModelRequirements(_Data):
    """Execution capabilities, not endpoint discovery or proof of model quality."""

    protocol: Literal["openai-chat-completions", "fastino_gliner", "system_one"]
    capabilities: tuple[Capability, ...] = Field(min_length=1, max_length=3)
    context_length: int = Field(strict=True, ge=1, le=100_000_000)
    max_output_tokens: int = Field(strict=True, ge=1, le=10_000_000)
    revision: str | None = Field(max_length=256)
    upstream_model: str | None = Field(default=None, min_length=1, max_length=256)
    native_modes: tuple[Literal["legacy", "pairs", "spans", "records"], ...] = ()
    native_answers: tuple[Literal["choice", "boolean", "noul", "score"], ...] = ()
    native_max_levels: int = Field(default=10, strict=True, ge=2, le=10)
    native_profile: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def valid_native_contract(self):
        validate_native_model(self)
        return self

    @property
    def upstream_model_name(self):
        return self.upstream_model


class Evidence(_Data):
    candidate_id: str = Field(min_length=1, max_length=256)
    evaluation_semantics: Literal[
        "evaluation-semantics-v1", "evaluation-semantics-v2", "evaluation-semantics-v3"
    ]
    samples: int = Field(strict=True, ge=0)


class ArtifactManifest(_Data):
    version: Literal["compiler-artifact-v1"]
    compiler_version: str = Field(min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9.+_-]+$")
    # Explicit reviewed reader compatibility, never a version-prefix/range guess.
    # dev3 adds explicit native bindings; older artifacts retain their restrictions.
    runtime_version: Literal[
        "0.1.1.dev1",
        "0.1.1.dev2",
        "0.1.1.dev3",
        "0.1.1.dev4",
        "0.1.1.dev5",
        "0.1.1.dev6",
        "0.1.1.dev7",
    ]
    optimizer_contract_version: OptimizerContract
    instruction_envelope: Literal["instruction-envelope-v1"] | None
    conditional: bool = Field(strict=True)
    spec: FunctionSpec
    plan: Plan
    models: dict[str, ModelRequirements] = Field(max_length=19)
    evidence: Evidence
    spec_digest: str = Field(pattern=_SHA256)
    plan_digest: str = Field(pattern=_SHA256)
    manifest_digest: str = Field(pattern=_SHA256)


class Provider(Protocol):
    async def __call__(self, payload: dict[str, Any]) -> Any:
        """Await and return decoded output; raise ProviderError for known failures.

        Transport owns TLS, endpoint/credential origin binding and response limits.
        Unknown exceptions stop execution without automatic fallback or retry.
        """


@dataclass(frozen=True)
class RuntimeBinding:
    """Caller-owned transport and its independently configured model identity."""

    requirements: ModelRequirements
    invoke: Provider


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ArtifactError("artifact_invalid")
        result[key] = value
    return result


def _required_capabilities(plan: Plan, spec: FunctionSpec) -> dict[str, set[str]]:
    required: dict[str, set[str]] = {}
    calls = {call.id: call for call in spec.calls}

    def add(model, call, *, output_schema=None):
        caps = required.setdefault(model, {"chat"})
        if output_schema or call.response_format:
            caps.add("structured_output")
        if call.tools and not output_schema:
            caps.add("tools")

    for step in plan.steps:
        if step.op == "llm":
            add(step.model, calls[step.call], output_schema=step.output_schema)
        elif step.op in {"choice", "extract"}:
            required.setdefault(step.model, set()).add(step.op)
    if plan.fallback:
        for call in spec.calls:
            add(call.model, call)
    return required


def requires_dev6_reader(plan: Plan) -> bool:
    """Native-model kernels or described System One questions (runtime dev6)."""
    from .contracts import described
    from .semantic import NATIVE_KERNEL_OPERATORS

    for step in plan.steps:
        if step.op in NATIVE_KERNEL_OPERATORS:
            return True
        questions = step.config.get("questions") if step.op == "choice" else None
        if isinstance(questions, dict) and any(described(q) for q in questions.values()):
            return True
    return False


def _parse(data: bytes) -> ArtifactManifest:
    if len(data) > MAX_ARTIFACT_BYTES:
        raise ArtifactError("artifact_too_large")
    try:
        raw = json.loads(data, object_pairs_hook=_unique_object)
        if not isinstance(raw, dict):
            raise ValueError
        # Refuse code extensions before Pydantic can reach their validation hooks.
        if raw.get("spec", {}).get("reference_binding") is not None:
            raise ValueError
        if any(
            step.get("op") == "generated_kernel" for step in raw.get("plan", {}).get("steps", [])
        ):
            raise ValueError
        manifest = ArtifactManifest.model_validate(raw)
        native = [step for step in manifest.plan.steps if step.op in {"choice", "extract"}]
        if native and manifest.runtime_version not in {
            "0.1.1.dev3",
            "0.1.1.dev4",
            "0.1.1.dev5",
            "0.1.1.dev6",
            "0.1.1.dev7",
        }:
            raise ValueError
        if manifest.spec.reference_program is not None and manifest.runtime_version not in {
            "0.1.1.dev4",
            "0.1.1.dev5",
            "0.1.1.dev6",
            "0.1.1.dev7",
        }:
            raise ValueError
        if manifest.spec.input_checks is not None and manifest.runtime_version not in {
            "0.1.1.dev5",
            "0.1.1.dev6",
            "0.1.1.dev7",
        }:
            raise ValueError
        if manifest.runtime_version not in {"0.1.1.dev6", "0.1.1.dev7"} and requires_dev6_reader(
            manifest.plan
        ):
            raise ValueError
        if (
            digest({k: v for k, v in raw.items() if k != "manifest_digest"})
            != manifest.manifest_digest
        ):
            raise ValueError
        if (
            manifest.spec.digest != manifest.spec_digest
            or manifest.plan.digest != manifest.plan_digest
        ):
            raise ValueError
        plan = manifest.plan
        contract = manifest.optimizer_contract_version
        checked_plans = [plan]
        if manifest.spec.reference_program is not None:
            checked_plans.append(manifest.spec.reference_program)
        from .semantic import SPAN_REVIEW_OPERATORS

        if manifest.runtime_version not in {
            "0.1.1.dev4",
            "0.1.1.dev5",
            "0.1.1.dev6",
            "0.1.1.dev7",
        } and any(
            step.op in SPAN_REVIEW_OPERATORS for checked in checked_plans for step in checked.steps
        ):
            raise ValueError
        for checked in checked_plans:
            if checked.version == "function-plan-v4" and contract in {
                "optimizer-correctness-v1",
                "optimizer-correctness-v2",
            }:
                raise ValueError
            if checked.version == "function-plan-v5" and (
                not manifest.conditional
                or contract in {f"optimizer-correctness-v{i}" for i in range(1, 5)}
            ):
                raise ValueError
        validate_program(plan, manifest.spec)
        required = _required_capabilities(plan, manifest.spec)
        if set(manifest.models) != set(required):
            raise ValueError
        for name, caps in required.items():
            model = manifest.models[name]
            if not caps <= set(model.capabilities):
                raise ValueError
            if len(set(model.capabilities)) != len(model.capabilities):
                raise ValueError
        for step in native:
            validate_native_config(manifest.models[step.model], step.op, step.config)
        return manifest
    except ArtifactError:
        raise
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError, ValidationError):
        raise ArtifactError("artifact_invalid") from None


def _bindings(manifest, bindings):
    if set(bindings) != set(manifest.models):
        raise ArtifactError("model_binding_mismatch")
    for name, required in manifest.models.items():
        binding = bindings[name]
        if not isinstance(binding, RuntimeBinding) or not callable(binding.invoke):
            raise ArtifactError("model_binding_mismatch")
        actual = binding.requirements
        if not isinstance(actual, ModelRequirements) or (
            actual.protocol != required.protocol
            or actual.revision != required.revision
            or actual.upstream_model != required.upstream_model
            or actual.native_profile != required.native_profile
            or actual.native_max_levels != required.native_max_levels
            or not set(required.native_modes) <= set(actual.native_modes)
            or not set(required.native_answers) <= set(actual.native_answers)
            or actual.context_length < required.context_length
            # Omitted max_tokens preserves endpoint-default behavior, so an
            # enlarged endpoint output ceiling cannot silently enlarge the bound.
            or actual.max_output_tokens != required.max_output_tokens
            or not set(required.capabilities) <= set(actual.capabilities)
        ):
            raise ArtifactError("model_binding_mismatch")


@dataclass(frozen=True)
class Artifact:
    _data: bytes

    def __post_init__(self):
        _parse(self._data)

    @property
    def manifest(self) -> ArtifactManifest:
        """Return a fresh parsed view; mutating it cannot change the loaded artifact."""
        return _parse(self._data)

    async def run(
        self, inputs: dict[str, Any], *, bindings: dict[str, RuntimeBinding], timeout: float = 55
    ) -> Execution:
        """Execute using explicitly bound transports; no network setup or retry here."""
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not (math.isfinite(timeout) and 0 < timeout <= 300)
        ):
            raise ArtifactError("timeout_invalid")
        manifest = self.manifest
        bindings = dict(bindings)
        _bindings(manifest, bindings)

        async def provider(model, payload):
            required = manifest.models[model]
            primitive = payload.get("primitive")
            needed = {primitive["kind"]} if isinstance(primitive, dict) else {"chat"}
            if not primitive and payload.get("tools"):
                needed.add("tools")
            if not primitive and payload.get("response_format"):
                needed.add("structured_output")
            if not needed <= set(required.capabilities):
                raise ArtifactError("model_capability_mismatch")
            if primitive:
                native_request(required, payload)
            bounded, _, _ = resolve(
                payload,
                required,
                manifest.spec.output_token_policy,
                body=lambda value, _: native_request(required, value)[1] if primitive else value,
                estimator_for=lambda _: None,
            )
            try:
                return await bindings[model].invoke(bounded)
            except ProviderError as exc:
                # Preserve only the typed facts needed by existing fallback rules;
                # even an accidentally unsafe provider message never escapes.
                known = {
                    "upstream_context_refused",
                    "upstream_unavailable",
                    "rate_limited",
                    "content_filter",
                    "provider_refusal",
                    "content_policy_violation",
                }
                code = exc.code if exc.code in known else "provider_error"
                if exc.upstream_code in {
                    "content_filter",
                    "provider_refusal",
                    "content_policy_violation",
                }:
                    code = exc.upstream_code
                raise ProviderError(
                    503,
                    code,
                    "Provider request failed",
                    category="unavailable" if exc.category == "unavailable" else None,
                    upstream_status=429 if exc.upstream_status == 429 else None,
                    provider_dispatched=exc.provider_dispatched,
                ) from None
            except ValueError as exc:
                if str(exc) in NATIVE_CONTRACT_ERRORS | {"invalid_provider_output"}:
                    raise ValueError(str(exc)) from None
                raise ArtifactError("execution_failed") from None
            except Exception:
                raise ArtifactError("execution_failed") from None

        try:
            return await execute(
                manifest.plan,
                manifest.spec,
                inputs,
                provider,
                timeout=timeout,
                contract=manifest.optimizer_contract_version,
                conditional=manifest.conditional,
                serving=True,
                instruction_envelope=manifest.instruction_envelope,
            )
        except ArtifactError:
            raise
        except TimeoutError:
            raise ArtifactError("execution_timeout") from None
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            safe = NATIVE_CONTRACT_ERRORS | {
                "token_limit",
                "context_unverified",
                "output_schema",
                "invalid_provider_output",
            }
            code = (
                str(exc) if isinstance(exc, ValueError) and str(exc) in safe else "execution_failed"
            )
            raise ArtifactError(code) from None


def load_artifact(directory: str | Path) -> Artifact:
    """Load one regular, bounded manifest beneath a non-symlink export directory.

    The caller chooses the directory. The manifest has no relative/absolute file
    references, so it cannot cause traversal, fetches or additional file reads.
    """
    directory_fd = file_fd = None
    try:
        directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        file_fd = os.open(
            "manifest.json", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory_fd
        )
        info = os.fstat(file_fd)
        if not stat.S_ISREG(info.st_mode):
            raise ArtifactError("artifact_invalid")
        if info.st_size > MAX_ARTIFACT_BYTES:
            raise ArtifactError("artifact_too_large")
        with os.fdopen(file_fd, "rb") as handle:
            file_fd = None
            data = handle.read(MAX_ARTIFACT_BYTES + 1)
        return Artifact(data)
    except ArtifactError:
        raise
    except (OSError, TypeError, ValueError):
        raise ArtifactError("artifact_unavailable") from None
    finally:
        if file_fd is not None:
            os.close(file_fd)
        if directory_fd is not None:
            os.close(directory_fd)
