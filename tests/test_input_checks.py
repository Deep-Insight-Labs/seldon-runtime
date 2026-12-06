"""Declarative input consistency is checked before any paid path or fallback."""

import asyncio
import copy
import json

import pytest
from input_check_cases import invoice_source, plan, source, span_source
from pydantic import ValidationError
from test_artifact import binding, manifest, seal, write

from seldon_runtime.artifact import ArtifactError, load_artifact
from seldon_runtime.contracts import FunctionSpec, Plan, digest
from seldon_runtime.executor import execute, validate_inputs
from seldon_runtime.input_checks import InputCheckError, InputChecks, check_inputs, inspect_inputs


@pytest.mark.parametrize("factory", [span_source, invoice_source])
def test_realistic_cross_domain_checks_accept_without_mutating_inputs(factory):
    spec = factory()
    original = copy.deepcopy(spec.inputs)
    assert inspect_inputs(spec, spec.inputs) == []
    check_inputs(spec, spec.inputs)
    assert spec.inputs == original


@pytest.mark.parametrize(
    "change,check_id,reason",
    [
        ({"length": 64}, "length", "length_mismatch"),
        (
            {"spans": [{"id": "c1", "text": "Ada", "start": True, "end": 3}]},
            "grounded",
            "invalid_span_review_coordinates",
        ),
        (
            {"spans": [{"id": "c1", "text": "Adx", "start": 0, "end": 3}]},
            "grounded",
            "invalid_span_review_coordinates",
        ),
        (
            {"spans": [{"id": "c1", "text": "Ada", "start": 0, "end": 99}]},
            "grounded",
            "invalid_span_review_coordinates",
        ),
        ({"reviews": [{"candidate": "unknown"}]}, "links", "foreign_key_missing"),
    ],
)
def test_span_grounding_length_and_links_are_exact(change, check_id, reason):
    spec = span_source()
    value = {**spec.inputs, **change}
    failures = inspect_inputs(spec, value)
    assert any(f["check_id"] == check_id and f["reason"] == reason for f in failures)
    assert all("input#" in p for f in failures for p in f["paths"])


def test_sixty_five_codepoints_does_not_match_declared_sixty_four():
    spec = source(
        [
            {
                "id": "declared",
                "kind": "length",
                "source": "input#/text",
                "unit": "codepoints",
                "expected": "input#/count",
            }
        ],
        {"text": "a" * 64, "count": 64},
    )
    assert inspect_inputs(spec, {"text": "a" * 65, "count": 64}) == [
        {
            "check_id": "declared",
            "reason": "length_mismatch",
            "paths": ["input#/text", "input#/count"],
        }
    ]


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"total": "0.302"}, "decimal_total_mismatch"),
        ({"lines": [{"amount": "NaN"}]}, "decimal_invalid"),
        ({"lines": [{"amount": True}]}, "decimal_invalid"),
        ({"lines": [{"amount": "1e999999999"}]}, "decimal_invalid"),
        ({"due": "2025-12-31"}, "comparison_failed"),
        ({"count": 3}, "length_mismatch"),
    ],
)
def test_invoice_arithmetic_and_order_are_rejected_without_repair(change, reason):
    spec = invoice_source()
    value = {**spec.inputs, **change}
    original = copy.deepcopy(value)
    assert any(f["reason"] == reason for f in inspect_inputs(spec, value))
    assert value == original


def test_unique_keys_are_typed_and_escaped_pointer_paths_work():
    spec = source(
        [{"id": "keys", "kind": "unique", "items": "input#/a~1b", "key": "/~0id"}],
        {"a/b": [{"~id": True}, {"~id": 1}]},
    )
    assert inspect_inputs(spec, spec.inputs) == []
    assert inspect_inputs(spec, {"a/b": [{"~id": 1}, {"~id": 1.0}]})[0]["reason"] == "duplicate_key"


@pytest.mark.parametrize("conditional", [False, True])
def test_invalid_input_prevents_paid_primary_and_fallback(conditional):
    spec = span_source()
    calls = []

    async def provider(*args):
        calls.append(args)
        return {}

    selected = plan(conditional).model_copy(update={"fallback": True})
    with pytest.raises(InputCheckError, match="^invalid_function_inputs$") as captured:
        asyncio.run(
            execute(
                selected,
                spec,
                {**spec.inputs, "length": 65},
                provider,
                contract="optimizer-correctness-v8",
            )
        )
    assert calls == []
    assert captured.value.failures[0]["check_id"] == "length"
    assert "Ada" not in repr(captured.value) and "65" not in repr(captured.value)


def test_guarded_missing_optional_fields_are_not_global_requirements():
    spec = source(
        [
            {
                "id": "optional",
                "kind": "length",
                "source": "input#/optional",
                "max_length": 4,
                "when": {"operator": "eq", "source": "input#/enabled", "value": True},
            }
        ],
        {"enabled": False},
    )
    validate_inputs(spec, {"enabled": False}, plan(True))
    failures = inspect_inputs(spec, {"enabled": True})
    assert failures[0]["reason"] == "missing_binding"
    assert "optional" in json.dumps(failures)


@pytest.mark.parametrize(
    "invalid",
    [
        {"id": "x", "kind": "length", "source": "call#/value"},
        {"id": "x", "kind": "length", "source": "input#/x", "expected": "call#/length"},
        {"id": "x", "kind": "unique", "items": "input#/rows", "key": "not-a-pointer"},
        {
            "id": "x",
            "kind": "length",
            "source": "input#/x",
            "when": {"operator": "eq", "source": "call#/value", "value": True},
        },
        {
            "id": "x",
            "kind": "spans",
            "source": "input#/x",
            "items": "input#/rows",
            "max_items": 1001,
        },
        {
            "id": "x",
            "kind": "decimal_total",
            "items": "input#/x",
            "total": "input#/total",
            "tolerance": "-1",
        },
    ],
)
def test_invalid_declarations_are_rejected_before_execution(invalid):
    with pytest.raises(ValidationError):
        InputChecks.model_validate({"version": "input-checks-v1", "checks": [invalid]})


def test_check_count_ids_version_and_errors_are_bounded_and_content_free():
    check = {"id": "x", "kind": "length", "source": "input#/secret"}
    for changes in (
        {"version": "future", "checks": [check]},
        {"checks": [check, check]},
        {"checks": [{**check, "id": f"x{i}"} for i in range(33)]},
    ):
        with pytest.raises(ValidationError):
            InputChecks.model_validate(changes)
    with pytest.raises(ValidationError) as error:
        InputChecks.model_validate({"checks": [{**check, "kind": "DO_NOT_EXPOSE_INPUT_VALUE"}]})
    assert "input_value=" not in str(error.value)


def test_schema_diagnostics_do_not_include_secret_values():
    spec = span_source().model_copy(
        update={
            "input_schema": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            }
        }
    )
    failures = inspect_inputs(spec, {"text": {"sensitive": "DO_NOT_EXPOSE"}})
    assert failures == [{"check_id": "$schema", "reason": "input_schema", "paths": ["input#"]}]
    with pytest.raises(InputCheckError) as error:
        check_inputs(spec, {"text": {"sensitive": "DO_NOT_EXPOSE"}})
    assert "DO_NOT_EXPOSE" not in repr(error.value)


def test_absent_checks_preserve_legacy_bytes_and_behavior():
    artifact_value = manifest()
    value = artifact_value["spec"]
    assert "input_checks" not in value
    spec = FunctionSpec.model_validate(value)
    assert spec.input_checks is None and spec.model_dump(mode="json") == value
    assert digest(value) == spec.digest
    calls = []

    async def provider(*args):
        calls.append(args)
        return {"label": "positive"}

    asyncio.run(
        execute(
            Plan.model_validate(artifact_value["plan"]),
            spec,
            {"text": "anything"},
            provider,
            contract="optimizer-correctness-v8",
        )
    )
    assert len(calls) == 1


def test_artifact_requires_reviewed_reader_and_blocks_before_provider(tmp_path):
    value = manifest()
    value["spec"]["input_checks"] = {
        "version": "input-checks-v1",
        "checks": [
            {
                "id": "length",
                "kind": "length",
                "source": "input#/text",
                "unit": "codepoints",
                "max_length": 8,
            }
        ],
    }
    value["spec_digest"] = FunctionSpec.model_validate(value["spec"]).digest
    for version in ("0.1.1.dev3", "0.1.1.dev4"):
        with pytest.raises(ArtifactError):
            load_artifact(write(tmp_path, seal({**value, "runtime_version": version})))
    artifact = load_artifact(write(tmp_path, seal({**value, "runtime_version": "0.1.1.dev5"})))
    calls = []
    with pytest.raises(ArtifactError, match="execution_failed"):
        asyncio.run(
            artifact.run({"text": "not short enough"}, bindings={"custom": binding(value, calls)})
        )
    assert calls == []


def test_actual_conditional_path_skips_guarded_optional_input_and_invalid_true_calls_zero():
    spec = source(
        [
            {
                "id": "optional",
                "kind": "length",
                "source": "input#/optional",
                "max_length": 4,
                "when": {"operator": "eq", "source": "input#/enabled", "value": True},
            }
        ],
        {"enabled": False, "empty": {}},
    )
    selected = Plan.model_validate(
        {
            "version": "function-plan-v5",
            "fallback": True,
            "steps": [
                {
                    "id": "gate",
                    "op": "branch",
                    "predicate": {"operator": "eq", "source": "input#/enabled", "value": True},
                    "true_next": "review",
                    "false_next": "skip",
                },
                {"id": "review", "op": "llm", "call": "review", "model": "test", "next": "join"},
                {"id": "skip", "op": "copy", "inputs": ["input#/empty"], "next": "join"},
                {
                    "id": "join",
                    "op": "merge",
                    "incoming": {"review": "review#", "skip": "skip#"},
                    "output_schema": {"type": "object"},
                    "next": "done",
                },
                {"id": "done", "op": "return", "inputs": ["join#"]},
            ],
        }
    )
    calls = []

    async def provider(*args):
        calls.append(args)
        return {}

    result = asyncio.run(
        execute(
            selected,
            spec,
            spec.inputs,
            provider,
            contract="optimizer-correctness-v8",
            conditional=True,
        )
    )
    assert result.output == {} and calls == []
    with pytest.raises(InputCheckError):
        asyncio.run(
            execute(
                selected,
                spec,
                {"enabled": True, "empty": {}},
                provider,
                contract="optimizer-correctness-v8",
                conditional=True,
            )
        )
    assert calls == []


def test_empty_spans_still_require_valid_text_and_bounds_remain_bounded():
    spec = span_source()
    assert (
        inspect_inputs(spec, {**spec.inputs, "text": None, "spans": []})[0]["reason"]
        == "invalid_span_review_text"
    )
    check = {"id": "bounded", "kind": "unique", "items": "input#/items", "max_items": 1}
    bounded = source([check], {"items": [1]})
    assert inspect_inputs(bounded, {"items": [1, 2]})[0]["reason"] == "collection_invalid"


def test_utf8_lengths_are_distinct_and_decimal_accumulation_is_exact():
    spec = source(
        [
            {
                "id": "bytes",
                "kind": "length",
                "source": "input#/text",
                "unit": "utf8_bytes",
                "expected": "input#/n",
            }
        ],
        {"text": "💡", "n": 4},
    )
    assert inspect_inputs(spec, {"text": "💡", "n": 1})[0]["reason"] == "length_mismatch"
    invoice = invoice_source()
    assert (
        inspect_inputs(
            invoice,
            {
                **invoice.inputs,
                "lines": [{"amount": "0.00000000000000000001"}] * 1000,
                "total": "0.00000000000000001",
                "count": 1000,
            },
        )[0]["reason"]
        == "length_bounds"
    )
    only = source(
        [
            {
                "id": "sum",
                "kind": "decimal_total",
                "items": "input#/amounts",
                "total": "input#/total",
            }
        ],
        {"amounts": ["0.00000000000000000001"] * 1000, "total": "0.00000000000000001"},
    )
    assert inspect_inputs(only, only.inputs) == []
