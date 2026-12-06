"""Declared bounded reference workflows preserve stage outputs and original requests."""

import asyncio

import pytest
from pydantic import ValidationError

from seldon_runtime.contracts import FunctionSpec, Plan, reference_plan
from seldon_runtime.executor import execute
from seldon_runtime.program_validation import validate_program


def source():
    return {
        "calls": [
            {
                "id": "validate",
                "model": "original",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "validate {{text}}"}],
            },
            {
                "id": "augment",
                "model": "original",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "augment {{prior}}"}],
            },
        ],
        "inputs": {"text": "Ada", "a/b": {"~c": "original"}},
        "bindings": [
            {"call": "validate", "message": 0, "placeholder": "{{text}}", "source": "input#/text"},
            {
                "call": "augment",
                "message": 0,
                "placeholder": "{{prior}}",
                "source": "validate#/value",
            },
        ],
        "output_schema": {
            "type": "object",
            "properties": {
                "validation": {"type": "string"},
                "augmentation": {"type": "string"},
                "source": {"type": "string"},
            },
            "required": ["validation", "augmentation", "source"],
            "additionalProperties": False,
        },
        "reference_program": {
            "version": "function-plan-v2",
            "steps": [
                {"id": "validate", "op": "llm", "call": "validate", "model": "original"},
                {"id": "augment", "op": "llm", "call": "augment", "model": "original"},
                {
                    "id": "assembled",
                    "op": "object",
                    "inputs": ["validate#/value", "augment#/value", "input#/a~1b/~0c"],
                    "config": {"fields": ["validation", "augmentation", "source"]},
                },
            ],
        },
    }


def test_two_call_reference_preserves_dependencies_and_assembles_without_extra_call():
    spec = FunctionSpec.model_validate(source())
    seen = []

    async def provider(model, request):
        seen.append((model, request["messages"][0]["content"]))
        return {"value": "approved" if len(seen) == 1 else "found"}

    result = asyncio.run(execute(reference_plan(spec), spec, spec.inputs, provider))
    assert seen == [("original", "validate Ada"), ("original", "augment approved")]
    assert result.output == {
        "validation": "approved",
        "augmentation": "found",
        "source": "original",
    }
    assert result.calls == 2
    replacement = reference_plan(spec, model_overrides={"validate": "small"})
    validate_program(replacement, spec)
    assert replacement.steps[0].model == "small"
    assert replacement.steps[1].model == "original"
    assert spec.reference_program.steps[0].model == "original"


def test_fallback_uses_declared_reference_postprocessing():
    spec = FunctionSpec.model_validate(source())
    candidate = Plan.model_validate(
        {
            "steps": [{"id": "candidate", "op": "llm", "call": "validate", "model": "small"}],
            "fallback": True,
        }
    )
    seen = []

    async def provider(model, request):
        seen.append(model)
        if model == "small":
            return {"wrong": True}
        return {"value": "first" if len(seen) == 2 else "second"}

    result = asyncio.run(execute(candidate, spec, spec.inputs, provider))
    assert result.fallback_used and seen == ["small", "original", "original"]
    assert result.output == {"validation": "first", "augmentation": "second", "source": "original"}


@pytest.mark.parametrize(
    "change,code",
    [
        ("model", "reference_call_mismatch"),
        ("prompt", "reference_call_modified"),
        ("missing", "reference_calls_incomplete"),
        ("unknown", "reference_call_mismatch"),
        ("fallback", "reference_program_has_fallback"),
        ("reference", "forward_reference"),
    ],
)
def test_invalid_reference_program_is_rejected(change, code):
    raw = source()
    program = raw["reference_program"]
    if change == "model":
        program["steps"][0]["model"] = "different"
    if change == "prompt":
        program["steps"][0].update(prompt="change", instruction_mode="append_instruction")
    if change == "missing":
        program["steps"] = program["steps"][:1]
    if change == "unknown":
        program["steps"][0]["call"] = "missing"
    if change == "fallback":
        program["fallback"] = True
    if change == "reference":
        program["steps"][-1]["inputs"][0] = "missing#/value"
    with pytest.raises(ValidationError, match=code):
        FunctionSpec.model_validate(raw)


def test_omitted_or_null_reference_program_preserves_legacy_serialization():
    raw = source()
    raw.pop("reference_program")
    legacy = FunctionSpec.model_validate(raw)
    assert "reference_program" not in legacy.model_dump()
    assert legacy.digest == FunctionSpec.model_validate({**raw, "reference_program": None}).digest
    assert len(reference_plan(legacy).steps) == 2


def test_wrong_final_type_fails_without_reinterpreting_source():
    spec = FunctionSpec.model_validate(source())

    async def provider(*_):
        return {"value": 4}

    with pytest.raises(ValueError, match="output_schema"):
        asyncio.run(execute(reference_plan(spec), spec, spec.inputs, provider))


def conditional_source():
    raw = source()
    raw["reference_program"] = {
        "version": "function-plan-v5",
        "steps": [
            {
                "id": "validate",
                "op": "llm",
                "call": "validate",
                "model": "original",
                "next": "gate",
            },
            {
                "id": "gate",
                "op": "branch",
                "predicate": {"operator": "eq", "source": "input#/repair", "value": True},
                "true_next": "augment",
                "false_next": "keep",
            },
            {
                "id": "augment",
                "op": "llm",
                "call": "augment",
                "model": "original",
                "next": "joined",
            },
            {"id": "keep", "op": "copy", "inputs": ["validate#"], "next": "joined"},
            {
                "id": "joined",
                "op": "merge",
                "incoming": {"augment": "augment#", "keep": "keep#"},
                "output_schema": {"type": "object"},
                "next": "returned",
            },
            {"id": "returned", "op": "return", "inputs": ["joined#"]},
        ],
    }
    raw["output_schema"] = {
        "type": "object",
        "properties": {"value": {"type": "string"}},
        "required": ["value"],
    }
    return raw


@pytest.mark.parametrize("repair,expected_calls", [(False, 1), (True, 2)])
def test_reference_control_flow_skips_optional_paid_call(repair, expected_calls):
    spec = FunctionSpec.model_validate(conditional_source())
    seen = []

    async def provider(model, request):
        seen.append(request)
        return {"value": "result"}

    result = asyncio.run(
        execute(
            reference_plan(spec),
            spec,
            {**spec.inputs, "repair": repair},
            provider,
            contract="optimizer-correctness-v8",
            conditional=True,
        )
    )
    assert result.calls == expected_calls == len(seen)


def test_selected_simple_plan_cannot_bypass_reference_conditional_permission():
    spec = FunctionSpec.model_validate(conditional_source())
    called = []

    async def provider(*args):
        called.append(args)
        return {"value": "result"}

    candidate = Plan.model_validate(
        {"steps": [{"id": "validate", "op": "llm", "call": "validate", "model": "original"}]}
    )
    with pytest.raises(ValueError, match="plan_version_unsupported"):
        asyncio.run(
            execute(
                candidate,
                spec,
                spec.inputs,
                provider,
                contract="optimizer-correctness-v8",
                conditional=False,
            )
        )
    assert not called


def test_reference_input_schema_rejects_known_missing_path():
    raw = source()
    raw["inputs"] = {"text": "Ada"}
    raw["input_schema"] = {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "additionalProperties": False,
    }
    with pytest.raises(ValidationError, match="missing_binding"):
        FunctionSpec.model_validate(raw)


@pytest.mark.parametrize("reader", ["0.1.1.dev4", "0.1.1.dev5"])
def test_artifact_reference_reader_pin_and_complete_execution(tmp_path, reader):
    from test_artifact import manifest, seal, write

    from seldon_runtime.artifact import (
        ArtifactError,
        ModelRequirements,
        RuntimeBinding,
        load_artifact,
    )

    spec = FunctionSpec.model_validate(source())
    plan = reference_plan(spec)
    value = manifest()
    value["runtime_version"] = reader
    value.update(
        spec=spec.model_dump(mode="json"),
        spec_digest=spec.digest,
        plan=plan.model_dump(mode="json"),
        plan_digest=plan.digest,
    )
    value["models"] = {"original": value["models"]["custom"]}

    async def invoke(_):
        return {"value": "verified"}

    binding = RuntimeBinding(ModelRequirements.model_validate(value["models"]["original"]), invoke)
    result = asyncio.run(
        load_artifact(write(tmp_path, seal(value))).run(spec.inputs, bindings={"original": binding})
    )
    assert result.output == {
        "validation": "verified",
        "augmentation": "verified",
        "source": "original",
    }
    assert result.calls == 2
    value["runtime_version"] = "0.1.1.dev3"
    with pytest.raises(ArtifactError, match="artifact_invalid"):
        load_artifact(write(tmp_path, seal(value)))


def test_saved_call_binds_dominating_deterministic_output():
    raw = source()
    raw["reference_program"]["steps"].insert(
        1,
        {
            "id": "repair_json",
            "op": "object",
            "inputs": ["validate#/value"],
            "config": {"fields": ["value"]},
        },
    )
    raw["bindings"][1]["source"] = "repair_json#/value"
    spec = FunctionSpec.model_validate(raw)
    requests = []

    async def provider(_, request):
        requests.append(request["messages"][0]["content"])
        return {"value": "approved"}

    result = asyncio.run(execute(reference_plan(spec), spec, spec.inputs, provider))
    assert requests == ["validate Ada", "augment approved"]
    assert result.calls == 2


def test_optional_nondominating_deterministic_binding_is_rejected():
    raw = conditional_source()
    raw["bindings"][1]["source"] = "keep#/value"
    with pytest.raises(ValidationError, match="missing_intermediate_call"):
        FunctionSpec.model_validate(raw)


def test_conditional_call_binds_deterministic_output_on_selected_path():
    raw = conditional_source()
    raw["reference_program"]["steps"][1]["true_next"] = "repair_json"
    raw["reference_program"]["steps"].insert(
        2,
        {
            "id": "repair_json",
            "op": "copy",
            "inputs": ["validate#"],
            "next": "augment",
        },
    )
    raw["bindings"][1]["source"] = "repair_json#/value"
    spec = FunctionSpec.model_validate(raw)
    seen = []

    async def provider(_, request):
        seen.append(request["messages"][0]["content"])
        return {"value": "approved"}

    result = asyncio.run(
        execute(
            reference_plan(spec),
            spec,
            {**spec.inputs, "repair": True},
            provider,
            contract="optimizer-correctness-v8",
            conditional=True,
        )
    )
    assert result.calls == 2 and seen == ["validate Ada", "augment approved"]


@pytest.mark.parametrize("later_producer", ["deterministic", "call"])
def test_saved_binding_uses_latest_step_or_call_producer(later_producer):
    spec = FunctionSpec.model_validate(source())
    original = reference_plan(spec).model_dump(mode="json")
    learned = {"id": "x", "op": "llm", "call": "validate", "model": "original"}
    deterministic = {
        "id": "validate",
        "op": "object",
        "inputs": ["input#/text"],
        "config": {"fields": ["value"]},
    }
    first = (
        [learned, deterministic] if later_producer == "deterministic" else [deterministic, learned]
    )
    original["steps"] = first + original["steps"][1:]
    plan = Plan.model_validate(original)
    validate_program(plan, spec)
    seen = []

    async def provider(_, request):
        seen.append(request["messages"][0]["content"])
        return {"value": "provider"}

    asyncio.run(execute(plan, spec, spec.inputs, provider))
    expected = "Ada" if later_producer == "deterministic" else "provider"
    assert seen == ["validate Ada", f"augment {expected}"]


@pytest.mark.parametrize("repair", [False, True])
def test_conditional_binding_uses_latest_dominating_step_producer(repair):
    spec = FunctionSpec.model_validate(conditional_source())
    program = reference_plan(spec).model_dump(mode="json")
    program["steps"][0].update(id="x", next="validate")
    program["steps"].insert(
        1,
        {
            "id": "validate",
            "op": "object",
            "inputs": ["input#/text"],
            "config": {"fields": ["value"]},
            "next": "gate",
        },
    )
    plan = Plan.model_validate(program)
    validate_program(plan, spec)
    seen = []

    async def provider(_, request):
        seen.append(request["messages"][0]["content"])
        return {"value": "provider"}

    result = asyncio.run(
        execute(
            plan,
            spec,
            {**spec.inputs, "repair": repair},
            provider,
            contract="optimizer-correctness-v8",
            conditional=True,
        )
    )
    assert seen == ["validate Ada", "augment Ada"] if repair else seen == ["validate Ada"]
    assert result.output == {"value": "provider" if repair else "Ada"}
