"""Standalone exports are data, never hosted bundles or executable extensions."""

import asyncio
import json

import pytest
from pydantic import ValidationError

from seldon_runtime import __version__
from seldon_runtime.artifact import (
    MAX_ARTIFACT_BYTES,
    RUNTIME_VERSION,
    ArtifactError,
    ModelRequirements,
    RuntimeBinding,
    load_artifact,
)
from seldon_runtime.contracts import FunctionSpec, Plan, digest


def manifest():
    spec = FunctionSpec.model_validate(
        {
            "calls": [
                {
                    "id": "classify",
                    "model": "reference",
                    "max_tokens": 64,
                    "messages": [{"role": "user", "content": "Classify {{text}}"}],
                }
            ],
            "inputs": {"text": "positive"},
            "bindings": [
                {
                    "call": "classify",
                    "message": 0,
                    "placeholder": "{{text}}",
                    "source": "input#/text",
                }
            ],
            "output_schema": {
                "type": "object",
                "properties": {"label": {"type": "string"}},
                "required": ["label"],
                "additionalProperties": False,
            },
        }
    )
    plan = Plan.model_validate(
        {
            "version": "function-plan-v3",
            "steps": [{"id": "answer", "op": "llm", "call": "classify", "model": "custom"}],
        }
    )
    value = {
        "version": "compiler-artifact-v1",
        "compiler_version": "0.1.0.dev0",
        "runtime_version": __version__,
        "optimizer_contract_version": "optimizer-correctness-v7",
        "instruction_envelope": None,
        "conditional": False,
        "spec": spec.model_dump(mode="json"),
        "plan": plan.model_dump(mode="json"),
        "models": {
            "custom": {
                "protocol": "openai-chat-completions",
                "capabilities": ["chat"],
                "context_length": 8192,
                "max_output_tokens": 256,
                "revision": "deployment-1",
            }
        },
        "evidence": {
            "candidate_id": "chosen-candidate",
            "evaluation_semantics": "evaluation-semantics-v2",
            "samples": 12,
        },
        "spec_digest": spec.digest,
        "plan_digest": plan.digest,
    }
    return seal(value)


def seal(value):
    value["manifest_digest"] = digest({k: v for k, v in value.items() if k != "manifest_digest"})
    return value


def write(root, value):
    root.mkdir(exist_ok=True)
    (root / "manifest.json").write_text(json.dumps(value))
    return root


def binding(value, calls):
    async def invoke(payload):
        calls.append(payload)
        text = payload["messages"][0]["content"]
        return {"label": "positive" if "positive" in text else "negative"}

    return RuntimeBinding(ModelRequirements.model_validate(value["models"]["custom"]), invoke)


def test_loaded_artifact_runs_nonconstant_inputs_without_platform(tmp_path):
    value = manifest()
    calls = []
    artifact = load_artifact(write(tmp_path, value))
    bindings = {"custom": binding(value, calls)}
    for text in ("positive", "negative"):
        result = asyncio.run(artifact.run({"text": text}, bindings=bindings))
        assert result.output == {"label": text}
        assert result.calls == 1 and not result.fallback_used
    assert len(calls) == 2
    assert all(payload["max_tokens"] == 64 for payload in calls)


@pytest.mark.parametrize("contract", [f"optimizer-correctness-v{i}" for i in range(1, 9)])
def test_explicit_supported_optimizer_versions_remain_readable(tmp_path, contract):
    value = manifest()
    value["optimizer_contract_version"] = contract
    calls = []
    result = asyncio.run(
        load_artifact(write(tmp_path, seal(value))).run(
            {"text": "negative"}, bindings={"custom": binding(value, calls)}
        )
    )
    assert result.output == {"label": "negative"}


@pytest.mark.parametrize(
    "change",
    [
        lambda v: v.update(version="future"),
        lambda v: v.update(runtime_version="0.1.1.dev0"),
        lambda v: v.update(optimizer_contract_version="future"),
        lambda v: v.update(instruction_envelope="future"),
        lambda v: v.update(api_key="SECRET"),
        lambda v: v.update(plan_path="../private.json"),
        lambda v: v["models"]["custom"].update(endpoint="https://untrusted.example"),
        lambda v: v["models"]["custom"].update(api_key="SECRET"),
        lambda v: v["models"]["custom"].update(protocol="pickle"),
        lambda v: v["models"]["custom"].update(context_length=0),
        lambda v: v["models"]["custom"].update(capabilities=[]),
        lambda v: v["plan"]["steps"][0].update(op="generated_kernel"),
        lambda v: v["plan"]["steps"][0].update(op="extract"),
        lambda v: v["spec"].update(reference_binding={"kind": "hosted"}),
        lambda v: v["evidence"].update(evaluation_semantics="future"),
        lambda v: v["evidence"].update(raw_examples=[{"secret": "SECRET"}]),
    ],
)
def test_invalid_artifact_fails_before_provider_access(tmp_path, change):
    value = manifest()
    change(value)
    with pytest.raises(ArtifactError) as exc:
        load_artifact(write(tmp_path, seal(value)))
    assert "SECRET" not in str(exc.value)
    assert str(tmp_path) not in str(exc.value)


def test_hashes_and_model_closure_are_checked(tmp_path):
    value = manifest()
    value["spec"]["inputs"]["text"] = "tampered"
    with pytest.raises(ArtifactError):
        load_artifact(write(tmp_path, value))
    with pytest.raises(ArtifactError):
        load_artifact(write(tmp_path, seal(value)))
    value = manifest()
    value["plan"]["fallback"] = True
    value["plan_digest"] = Plan.model_validate(value["plan"]).digest
    with pytest.raises(ArtifactError):
        load_artifact(write(tmp_path, seal(value)))


@pytest.mark.parametrize(
    "change",
    [
        lambda v: v.update(revision="deployment-2"),
        lambda v: v.update(capabilities=["structured_output"]),
        lambda v: v.update(context_length=1024),
        lambda v: v.update(max_output_tokens=512),
    ],
)
def test_incompatible_caller_bindings_fail_before_dispatch(tmp_path, change):
    value = manifest()
    artifact = load_artifact(write(tmp_path, value))
    change(value["models"]["custom"])
    calls = []
    with pytest.raises((ArtifactError, ValidationError)):
        asyncio.run(artifact.run({"text": "positive"}, bindings={"custom": binding(value, calls)}))
    assert calls == []


def test_context_and_output_limits_are_enforced_before_dispatch(tmp_path):
    value = manifest()
    value["models"]["custom"]["context_length"] = 512
    calls = []
    artifact = load_artifact(write(tmp_path, seal(value)))
    with pytest.raises(ArtifactError, match="token_limit"):
        asyncio.run(artifact.run({"text": "x" * 2000}, bindings={"custom": binding(value, calls)}))
    assert calls == []
    value = manifest()
    value["spec"]["calls"][0]["max_tokens"] = 512
    value["spec_digest"] = FunctionSpec.model_validate(value["spec"]).digest
    artifact = load_artifact(write(tmp_path, seal(value)))
    with pytest.raises(ArtifactError, match="token_limit"):
        asyncio.run(artifact.run({"text": "positive"}, bindings={"custom": binding(value, calls)}))
    assert calls == []


def test_provider_errors_are_opaque(tmp_path):
    value = manifest()

    async def fail(_payload):
        raise RuntimeError("SECRET provider token /private/path")

    configured = RuntimeBinding(ModelRequirements.model_validate(value["models"]["custom"]), fail)
    with pytest.raises(ArtifactError, match="^execution_failed$"):
        asyncio.run(
            load_artifact(write(tmp_path, value)).run(
                {"text": "x"}, bindings={"custom": configured}
            )
        )


def test_loader_rejects_symlinks_oversize_duplicate_keys_and_invalid_json(tmp_path):
    directory = write(tmp_path / "real", manifest())
    link = tmp_path / "linked"
    link.symlink_to(directory, target_is_directory=True)
    with pytest.raises(ArtifactError):
        load_artifact(link)
    source = directory / "manifest.json"
    source.rename(directory / "other.json")
    source.symlink_to(directory / "other.json")
    with pytest.raises(ArtifactError):
        load_artifact(directory)
    source.unlink()
    for content in ("x" * (MAX_ARTIFACT_BYTES + 1), '{"version":1,"version":2}', "not-json"):
        source.write_text(content)
        with pytest.raises(ArtifactError):
            load_artifact(directory)


def test_instruction_envelope_and_tool_capabilities_are_frozen(tmp_path):
    value = manifest()
    value["instruction_envelope"] = "instruction-envelope-v1"
    value["plan"]["steps"][0].update(
        instruction_mode="append_instruction", prompt="Answer honestly"
    )
    value["plan_digest"] = Plan.model_validate(value["plan"]).digest
    calls = []
    asyncio.run(
        load_artifact(write(tmp_path, seal(value))).run(
            {"text": "positive"}, bindings={"custom": binding(value, calls)}
        )
    )
    assert any(
        m["role"] == "developer" and "Answer honestly" in m["content"] for m in calls[0]["messages"]
    )


def test_required_structured_output_capability_cannot_be_omitted(tmp_path):
    value = manifest()
    value["plan"]["steps"][0]["output_schema"] = value["spec"]["output_schema"]
    value["plan_digest"] = Plan.model_validate(value["plan"]).digest
    with pytest.raises(ArtifactError):
        load_artifact(write(tmp_path, seal(value)))
    value["models"]["custom"]["capabilities"].append("structured_output")
    calls = []
    asyncio.run(
        load_artifact(write(tmp_path, seal(value))).run(
            {"text": "positive"}, bindings={"custom": binding(value, calls)}
        )
    )
    assert calls[0]["response_format"]["type"] == "json_schema"


def test_fallback_uses_only_explicit_reference_binding(tmp_path):
    value = manifest()
    value["plan"]["fallback"] = True
    value["plan_digest"] = Plan.model_validate(value["plan"]).digest
    value["models"]["reference"] = dict(value["models"]["custom"])
    calls = []

    async def invalid_output(_payload):
        calls.append("custom")
        return {"wrong_shape": True}

    async def original(_payload):
        calls.append("reference")
        return {"label": "original"}

    requirements = ModelRequirements.model_validate(value["models"]["custom"])
    artifact = load_artifact(write(tmp_path, seal(value)))
    result = asyncio.run(
        artifact.run(
            {"text": "positive"},
            bindings={
                "custom": RuntimeBinding(requirements, invalid_output),
                "reference": RuntimeBinding(requirements, original),
            },
        )
    )
    assert result.output == {"label": "original"}
    assert result.fallback_used and calls == ["custom", "reference"]


def test_uncertain_provider_failure_never_dispatches_fallback(tmp_path):
    value = manifest()
    value["plan"]["fallback"] = True
    value["plan_digest"] = Plan.model_validate(value["plan"]).digest
    value["models"]["reference"] = dict(value["models"]["custom"])
    calls = []

    async def ambiguous(_payload):
        calls.append("custom")
        raise OSError("SECRET transport disconnected after send")

    async def original(_payload):
        calls.append("reference")
        return {"label": "original"}

    requirements = ModelRequirements.model_validate(value["models"]["custom"])
    artifact = load_artifact(write(tmp_path, seal(value)))
    with pytest.raises(ArtifactError, match="^execution_failed$"):
        asyncio.run(
            artifact.run(
                {"text": "positive"},
                bindings={
                    "custom": RuntimeBinding(requirements, ambiguous),
                    "reference": RuntimeBinding(requirements, original),
                },
            )
        )
    assert calls == ["custom"]


def test_manifest_view_cannot_mutate_loaded_execution(tmp_path):
    value = manifest()
    artifact = load_artifact(write(tmp_path, value))
    artifact.manifest.models.clear()
    calls = []
    result = asyncio.run(
        artifact.run({"text": "positive"}, bindings={"custom": binding(value, calls)})
    )
    assert result.output == {"label": "positive"}


def test_plan_contract_compatibility_is_checked_at_load(tmp_path):
    value = manifest()
    value["plan"]["version"] = "function-plan-v4"
    value["plan_digest"] = Plan.model_validate(value["plan"]).digest
    value["optimizer_contract_version"] = "optimizer-correctness-v2"
    with pytest.raises(ArtifactError):
        load_artifact(write(tmp_path, seal(value)))
    value["optimizer_contract_version"] = "optimizer-correctness-v3"
    calls = []
    result = asyncio.run(
        load_artifact(write(tmp_path, seal(value))).run(
            {"text": "positive"}, bindings={"custom": binding(value, calls)}
        )
    )
    assert result.output == {"label": "positive"}


def test_timeout_cancellation_and_missing_binding_do_not_dispatch(tmp_path):
    value = manifest()
    artifact = load_artifact(write(tmp_path, value))
    calls = []
    for timeout in (0, -1, float("inf"), True, 301):
        with pytest.raises(ArtifactError, match="^timeout_invalid$"):
            asyncio.run(
                artifact.run(
                    {"text": "positive"},
                    bindings={"custom": binding(value, calls)},
                    timeout=timeout,
                )
            )
    with pytest.raises(ArtifactError, match="^model_binding_mismatch$"):
        asyncio.run(artifact.run({"text": "positive"}, bindings={}))
    assert calls == []

    async def wait(_payload):
        await asyncio.sleep(60)

    configured = RuntimeBinding(ModelRequirements.model_validate(value["models"]["custom"]), wait)
    with pytest.raises(ArtifactError, match="^execution_timeout$"):
        asyncio.run(
            artifact.run({"text": "positive"}, bindings={"custom": configured}, timeout=0.001)
        )

    async def cancel(_payload):
        raise asyncio.CancelledError

    configured = RuntimeBinding(ModelRequirements.model_validate(value["models"]["custom"]), cancel)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(artifact.run({"text": "positive"}, bindings={"custom": configured}))


def test_runtime_contract_version_and_public_schema_accept_fixture():
    from pathlib import Path

    from jsonschema import Draft202012Validator

    assert RUNTIME_VERSION == __version__
    schema = Path(__file__).resolve().parents[1] / "schemas/compiler-artifact-v1.json"
    published = json.loads(schema.read_text())
    Draft202012Validator.check_schema(published)
    Draft202012Validator(published).validate(manifest())


def test_original_dev1_artifact_remains_executable():
    from pathlib import Path

    fixture = Path(__file__).parent / "fixtures/compiler-artifact-dev1"
    value = json.loads((fixture / "manifest.json").read_text())
    assert value["runtime_version"] == "0.1.1.dev1"
    artifact = load_artifact(fixture)
    assert artifact.manifest.runtime_version == "0.1.1.dev1"
    calls = []
    result = asyncio.run(
        artifact.run({"text": "positive"}, bindings={"custom": binding(value, calls)})
    )
    assert result.output == {"label": "positive"}
    assert len(calls) == 1


@pytest.mark.parametrize("version", ["0.1.1.dev0", "0.1.1.dev8", "0.1.1", "0.1.2.dev0"])
def test_unreviewed_runtime_versions_remain_rejected(tmp_path, version):
    value = manifest()
    value["runtime_version"] = version
    with pytest.raises(ArtifactError, match="artifact_invalid"):
        load_artifact(write(tmp_path, seal(value)))


@pytest.mark.parametrize("reader", ["0.1.1.dev4", "0.1.1.dev5", "0.1.1.dev6", "0.1.1.dev7"])
def test_span_review_operator_requires_its_reader_even_without_reference_program(tmp_path, reader):
    value = manifest()
    value["runtime_version"] = reader
    value["plan"]["steps"].append({"id": "encoded", "op": "encode_json", "inputs": ["answer#"]})
    value["plan"]["steps"].append(
        {"id": "assembled", "op": "object", "inputs": ["encoded#"], "config": {"fields": ["label"]}}
    )
    spec = FunctionSpec.model_validate(value["spec"])
    plan = Plan.model_validate(value["plan"])
    value.update(spec_digest=spec.digest, plan_digest=plan.digest)
    load_artifact(write(tmp_path, seal(value)))
    value["runtime_version"] = "0.1.1.dev3"
    with pytest.raises(ArtifactError, match="artifact_invalid"):
        load_artifact(write(tmp_path, seal(value)))
