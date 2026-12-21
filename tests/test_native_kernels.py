"""dev6 native kernels: span propagation and described System One questions."""

import asyncio
from types import SimpleNamespace

import pytest
from test_artifact import manifest, seal, write
from test_native_artifact import native_manifest

from seldon_runtime.artifact import ArtifactError, ModelRequirements, RuntimeBinding, load_artifact
from seldon_runtime.contracts import FunctionSpec, Plan, check_question
from seldon_runtime.native_adapter import native_request, normalize_native
from seldon_runtime.semantic import NATIVE_KERNEL_OPERATORS, OPERATORS, kernel, propagate_spans
from seldon_runtime.system_one import question, request


def span(text, value, label, nth=0):
    start = -1
    for _ in range(nth + 1):
        start = text.index(value, start + 1)
    return {"text": value, "label": label, "start": start, "end": start + len(value)}


# ---------- propagate_spans ----------


def test_propagates_full_values_and_name_parts_under_their_label():
    text = "Kalani Reyes applied. Kalani starts at Acme Labs. Reyesville. KALANI"
    out = propagate_spans(
        text, [span(text, "Kalani Reyes", "PERSON"), span(text, "Acme Labs", "ORG")], parts=True
    )
    found = {(s["start"], s["text"], s["label"]) for s in out}
    assert (22, "Kalani", "PERSON") in found
    assert not any(s["text"] == "Reyes" and s["start"] != 7 for s in out)  # whole token only
    assert not any(s["start"] == text.index("KALANI") for s in out)  # case-sensitive
    assert all(text[s["start"] : s["end"]] == s["text"] for s in out)
    assert all({"id", "document_id"} <= set(s) for s in out)


def test_without_parts_only_repeats_full_values():
    text = "Mina Park. Mina. Mina Park again."
    out = propagate_spans(text, [span(text, "Mina Park", "PERSON")])
    assert [(s["start"], s["text"]) for s in out] == [(0, "Mina Park"), (17, "Mina Park")]


def test_labels_restrict_propagation_and_occurrences_inside_spans_are_skipped():
    text = "Al Wu met Wu at Acme. Acme again."
    spans = [span(text, "Al Wu", "PERSON"), span(text, "Acme", "ORG")]
    out = propagate_spans(text, spans, labels=["ORG"], parts=True)
    assert [s["text"] for s in out if s["label"] == "PERSON"] == ["Al Wu"]
    assert [s["start"] for s in out if s["label"] == "ORG"] == [16, 22]


def test_propagation_is_deterministic_and_keeps_confidence():
    text = "Ann Lee, Ann Lee"
    first = {**span(text, "Ann Lee", "PERSON"), "confidence": 0.9}
    second = span(text, "Ann Lee", "PERSON", nth=1)
    assert propagate_spans(text, [first, second], parts=True) == propagate_spans(
        text, [second, first], parts=True
    )
    assert propagate_spans(text, [first])[0]["confidence"] == 0.9


@pytest.mark.parametrize(
    "spans,code",
    [
        ([{"text": "xyz", "label": "P", "start": 0, "end": 3}], "invalid_span"),
        ([{"text": "a", "label": "P", "start": 0, "end": 1}] * 33, "span_limit"),
    ],
)
def test_propagation_rejects_invalid_or_oversized_inputs(spans, code):
    with pytest.raises(ValueError, match=code):
        propagate_spans("abc a", spans)


def test_propagation_output_respects_the_span_cap():
    text = " ".join(["Bo"] * 40)
    with pytest.raises(ValueError, match="span_limit"):
        propagate_spans(text, [span(text, "Bo", "PERSON")])


def test_operator_contract_and_config_validation():
    assert OPERATORS["propagate_spans"] == (2, {"labels", "parts"})
    assert NATIVE_KERNEL_OPERATORS == {"propagate_spans"}
    text = "Ann and Ann"
    assert len(kernel("propagate_spans", [text, [span(text, "Ann", "P")]], {"parts": False})) == 2
    for config in ({"parts": "yes"}, {"labels": []}, {"unknown": 1}):
        with pytest.raises(ValueError, match="invalid_kernel_configuration"):
            kernel("propagate_spans", [text, []], config)


def test_plan_requires_semantic_version_and_executes(tmp_path):
    steps = [
        {"id": "spans", "op": "copy", "inputs": ["input#/spans"]},
        {"id": "grown", "op": "propagate_spans", "inputs": ["input#/text", "spans#"]},
    ]
    with pytest.raises(ValueError, match="operator_requires_v3"):
        Plan.model_validate({"version": "function-plan-v2", "steps": steps})
    Plan.model_validate({"version": "function-plan-v3", "steps": steps})


# ---------- described System One questions ----------


def test_legacy_questions_are_byte_identical():
    assert question("label", {"type": "choice", "options": ["a", "b"]}) == {
        "type": "choice",
        "criteria": {"a": "a", "b": "b"},
        "instructions": (
            "Apply the complete ordered request in state. Return the value for output field label."
        ),
    }
    assert question("flag", {"type": "boolean"})["criteria"] == {"false": "false", "true": "true"}


def test_described_questions_use_instructions_and_descriptions():
    choice = {
        "type": "choice",
        "options": ["retain", "review"],
        "instructions": "Decide release.",
        "descriptions": {"retain": "No exclusion applies.", "review": "Unclear."},
    }
    assert question("decision", choice) == {
        "type": "choice",
        "criteria": {"retain": "No exclusion applies.", "review": "Unclear."},
        "instructions": "Decide release.",
    }
    noul = {
        "type": "noul",
        "threshold": 0.5,
        "descriptions": {"true": "Is PII.", "false": "Not PII."},
    }
    assert question("pii", noul)["criteria"] == {"true": "Is PII.", "false": "Not PII."}
    boolean = {"type": "boolean", "descriptions": {"true": "yes", "false": "no"}}
    assert question("flag", boolean)["criteria"] == {"false": "no", "true": "yes"}
    score = {
        "type": "score",
        "levels": ["low", "high"],
        "reduce": "nearest_level",
        "instructions": "Rate.",
    }
    assert question("sev", score)["instructions"] == "Rate."


@pytest.mark.parametrize(
    "q",
    [
        {"type": "choice", "options": ["a", "b"], "descriptions": {"a": "x"}},
        {"type": "choice", "options": ["a"], "descriptions": {"a": ""}},
        {"type": "choice", "options": ["a"], "instructions": ""},
        {"type": "choice", "options": ["a"], "instructions": "x" * 4001},
        {"type": "boolean", "descriptions": {"yes": "y", "no": "n"}},
        {
            "type": "score",
            "levels": ["a", "b"],
            "reduce": "nearest_level",
            "descriptions": {"a": "x", "b": "y"},
        },
        {"type": "choice", "options": ["a"], "extra": 1},
    ],
)
def test_invalid_descriptions_are_rejected(q):
    with pytest.raises(ValueError, match="invalid_primitive_configuration"):
        check_question(q)


def test_described_question_reaches_the_wire():
    payload = {
        "messages": [{"role": "user", "content": "thread"}],
        "primitive": {
            "kind": "choice",
            "config": {
                "questions": {
                    "decision": {
                        "type": "choice",
                        "options": ["retain", "review"],
                        "descriptions": {"retain": "ok", "review": "unclear"},
                    }
                }
            },
        },
    }
    _, body = request(SimpleNamespace(upstream_model_name="jev"), payload)
    assert body["questions"]["decision"]["criteria"] == {"retain": "ok", "review": "unclear"}


# ---------- artifact reader gates ----------


def _with_propagation(value):
    value = dict(value)
    value["plan"] = {
        **value["plan"],
        "steps": [
            *value["plan"]["steps"],
            {"id": "grown", "op": "propagate_spans", "inputs": ["input#/text", "answer#"]},
        ],
    }
    value["plan_digest"] = Plan.model_validate(value["plan"]).digest
    return value


def test_propagation_artifact_executes_and_requires_dev6(tmp_path):
    value = native_manifest("extract", "spans")
    value = _with_propagation(value)
    model = ModelRequirements.model_validate(value["models"]["custom"])

    async def invoke(payload):
        native_request(model, payload)
        return normalize_native(
            model, payload, {"entities": {"person": [{"text": "Ada Lin", "start": 0, "end": 7}]}}
        )

    text = "Ada Lin met Ada."
    result = asyncio.run(
        load_artifact(write(tmp_path, seal(value))).run(
            {"text": text}, bindings={"custom": RuntimeBinding(model, invoke)}
        )
    )
    # parts off: "Ada" alone is not propagated
    assert [r["text"] for r in result.output] == ["Ada Lin"]
    value["runtime_version"] = "0.1.1.dev5"
    with pytest.raises(ArtifactError, match="artifact_invalid"):
        load_artifact(write(tmp_path, seal(value)))


def test_described_question_artifact_requires_dev6(tmp_path):
    value = native_manifest()
    q = value["plan"]["steps"][0]["config"]["questions"]["label"]
    q["descriptions"] = {"positive": "good", "negative": "bad"}
    value["plan_digest"] = Plan.model_validate(value["plan"]).digest
    load_artifact(write(tmp_path, seal(value)))
    value["runtime_version"] = "0.1.1.dev5"
    with pytest.raises(ArtifactError, match="artifact_invalid"):
        load_artifact(write(tmp_path, seal(value)))


def test_dev5_artifacts_remain_readable(tmp_path):
    value = manifest()
    value["runtime_version"] = "0.1.1.dev5"
    load_artifact(write(tmp_path, seal(value)))
    spec = FunctionSpec.model_validate(value["spec"])
    assert spec.digest == value["spec_digest"]


@pytest.mark.parametrize("source", ["", "   "])
def test_empty_gliner_source_is_refused_before_dispatch(source):
    """Fastino answers HTTP 400 to empty or spaces-only text; sending it leaves an attempt."""
    model = ModelRequirements.model_validate(
        native_manifest("extract", "spans")["models"]["custom"]
    )
    payload = {
        "messages": [],
        "primitive": {
            "kind": "extract",
            "config": {"mode": "spans", "labels": {"person": "name"}},
            "source": source,
        },
    }
    with pytest.raises(ValueError, match="invalid_primitive_source"):
        native_request(model, payload)
