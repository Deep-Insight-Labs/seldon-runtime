"""Native artifact execution uses real plan/normalization boundaries, no model calls."""

import asyncio
import json

import pytest
from pydantic import ValidationError
from test_artifact import manifest, seal, write

from seldon_runtime.artifact import ArtifactError, ModelRequirements, RuntimeBinding, load_artifact
from seldon_runtime.contracts import FunctionSpec, Plan
from seldon_runtime.native_adapter import native_request, normalize_native


def native_manifest(kind="choice", mode="legacy"):
    value = manifest()
    schema = value["spec"]["output_schema"]
    schema["properties"]["label"]["enum"] = ["positive", "negative"]
    step = value["plan"]["steps"][0]
    step.update(op=kind)
    step["config"] = (
        {"questions": {"label": {"type": "choice", "options": ["positive", "negative"]}}}
        if kind == "choice"
        else {"schema": schema}
    )
    if mode == "spans":
        schema = {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "label": {"type": "string"},
                    "start": {"type": "integer"},
                    "end": {"type": "integer"},
                    "id": {"type": "string"},
                    "document_id": {"type": "string"},
                },
                "required": ["text", "label", "start", "end"],
                "additionalProperties": False,
            },
        }
        value["spec"]["output_schema"] = schema
        step.update(inputs=["input#/text"], config={"mode": "spans", "labels": {"person": "name"}})
        # Native stage output schemas do not require chat structured-output support.
        step["output_schema"] = schema
    model = value["models"]["custom"]
    model.update(
        protocol="system_one" if kind == "choice" else "fastino_gliner",
        capabilities=[kind],
        upstream_model="typesafe/jev" if kind == "choice" else "fastino/gliner2.5-multi-v1",
        native_modes=[mode],
        native_answers=["choice", "boolean"] if kind == "choice" else [],
    )
    value["plan_digest"] = Plan.model_validate(value["plan"]).digest
    value["spec_digest"] = FunctionSpec.model_validate(value["spec"]).digest
    return seal(value)


@pytest.mark.parametrize("kind", ["choice", "extract"])
def test_native_classification_executes_nonconstant_values(tmp_path, kind):
    value = native_manifest(kind)
    model = ModelRequirements.model_validate(value["models"]["custom"])
    artifact = load_artifact(write(tmp_path, value))
    calls = []

    async def invoke(payload):
        route, wire = native_request(model, payload)
        calls.append((route, wire))
        label = "positive" if "positive" in payload["messages"][0]["content"] else "negative"
        raw = (
            {"answers": {"label": {"choice": label}}}
            if kind == "choice"
            else {"choices": [{"message": {"content": json.dumps({"label": {"label": label}})}}]}
        )
        return normalize_native(model, payload, raw)

    for text in ("positive", "negative"):
        result = asyncio.run(
            artifact.run({"text": text}, bindings={"custom": RuntimeBinding(model, invoke)})
        )
        assert result.output == {"label": text}
        assert result.calls == 1 and not result.fallback_used
    assert len(calls) == 2


def test_native_spans_preserve_source_coordinates(tmp_path):
    value = native_manifest("extract", "spans")
    model = ModelRequirements.model_validate(value["models"]["custom"])

    async def invoke(payload):
        assert native_request(model, payload)[1]["messages"] == [{"role": "user", "content": "Ada"}]
        return normalize_native(
            model, payload, {"entities": {"person": [{"text": "Ada", "start": 0, "end": 3}]}}
        )

    result = asyncio.run(
        load_artifact(write(tmp_path, value)).run(
            {"text": "Ada"}, bindings={"custom": RuntimeBinding(model, invoke)}
        )
    )
    assert [{k: row[k] for k in ("text", "label", "start", "end")} for row in result.output] == [
        {"text": "Ada", "label": "person", "start": 0, "end": 3}
    ]


@pytest.mark.parametrize("version", ["0.1.1.dev1", "0.1.1.dev2"])
def test_native_cannot_claim_older_runtime_compatibility(tmp_path, version):
    value = native_manifest()
    value["runtime_version"] = version
    with pytest.raises(ArtifactError, match="artifact_invalid"):
        load_artifact(write(tmp_path, seal(value)))


def test_native_mismatched_mode_rejected_before_execution(tmp_path):
    value = native_manifest()
    value["models"]["custom"]["native_modes"] = ["pairs"]
    with pytest.raises(ArtifactError, match="artifact_invalid"):
        load_artifact(write(tmp_path, seal(value)))


@pytest.mark.parametrize(
    "field,value",
    [
        ("upstream_model", "different/model"),
        ("native_profile", {"host": {"state_form": "text"}}),
        ("native_modes", ["pairs"]),
        ("native_answers", ["boolean"]),
    ],
)
def test_native_binding_identity_cannot_change(tmp_path, field, value):
    raw = native_manifest()
    required = dict(raw["models"]["custom"])
    required[field] = value
    called = []

    async def invoke(payload):
        called.append(payload)

    with pytest.raises(ArtifactError, match="model_binding_mismatch"):
        asyncio.run(
            load_artifact(write(tmp_path, raw)).run(
                {"text": "positive"},
                bindings={"custom": RuntimeBinding(ModelRequirements(**required), invoke)},
            )
        )
    assert not called


@pytest.mark.parametrize(
    "profile",
    [
        {"host": {"route": "https://evil.example"}},
        {"host": {"state_form": "unknown"}},
        {"credential": "secret"},
    ],
)
def test_native_profile_is_bounded_data(profile):
    raw = native_manifest()["models"]["custom"]
    with pytest.raises(ValidationError):
        ModelRequirements(**{**raw, "native_profile": profile})


def test_malformed_native_question_fails_before_transport():
    raw = native_manifest()["models"]["custom"]
    model = ModelRequirements(**raw)
    for question in (None, {"type": "choice", "options": []}, {"type": "noul", "threshold": True}):
        with pytest.raises(ValueError):
            native_request(
                model,
                {
                    "messages": [],
                    "primitive": {"kind": "choice", "config": {"questions": {"x": question}}},
                },
            )


def test_native_context_refusal_prevents_dispatch(tmp_path):
    value = native_manifest("extract", "spans")
    value["models"]["custom"]["context_length"] = 512
    model = ModelRequirements(**value["models"]["custom"])
    called = []

    async def invoke(payload):
        called.append(payload)

    with pytest.raises(ArtifactError, match="token_limit"):
        asyncio.run(
            load_artifact(write(tmp_path, seal(value))).run(
                {"text": "x" * 2000}, bindings={"custom": RuntimeBinding(model, invoke)}
            )
        )
    assert not called


def test_invalid_native_span_reports_typed_failure(tmp_path):
    value = native_manifest("extract", "spans")
    model = ModelRequirements(**value["models"]["custom"])

    async def invoke(payload):
        return normalize_native(
            model, payload, {"entities": {"person": [{"text": "Bob", "start": 0, "end": 3}]}}
        )

    with pytest.raises(ArtifactError, match="invalid_grounded_span"):
        asyncio.run(
            load_artifact(write(tmp_path, value)).run(
                {"text": "Ada"}, bindings={"custom": RuntimeBinding(model, invoke)}
            )
        )


def test_system_one_answer_types_and_envelope():
    config = native_manifest()["models"]["custom"]
    config.update(
        native_answers=["choice", "boolean", "noul", "score"],
        native_profile={"host": {"state_form": "text", "envelope": "workers_ai"}},
    )
    model = ModelRequirements(**config)
    payload = {
        "messages": [{"role": "user", "content": "Classify"}],
        "primitive": {
            "kind": "choice",
            "config": {
                "questions": {
                    "accept": {"type": "noul", "threshold": 0.5},
                    "level": {
                        "type": "score",
                        "levels": ["low", "high"],
                        "reduce": "nearest_level",
                    },
                }
            },
        },
    }
    assert native_request(model, payload)[1]["state"] == {"text": "user: Classify"}
    assert normalize_native(
        model,
        payload,
        {
            "success": True,
            "result": {
                "answers": {
                    "accept": {"noul": 0.9},
                    "level": {"score": 0.8, "legend": ["low", "high"]},
                }
            },
        },
    ) == {"accept": True, "level": "high"}


def test_previous_dev3_native_artifact_remains_readable(tmp_path):
    value = native_manifest()
    value["runtime_version"] = "0.1.1.dev3"
    loaded = load_artifact(write(tmp_path, seal(value)))
    assert loaded.manifest.runtime_version == "0.1.1.dev3"
