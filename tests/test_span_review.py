"""Source-bound review decisions, exact grounding and overlap selection."""

from copy import deepcopy

import pytest

from seldon_runtime.span_review import (
    apply_span_decisions,
    ground_span_quotes,
    reconcile_span_candidates,
)


def candidate(**changes):
    return {"id": "c1", "text": "Alice", "label": "person", "start": 0, "end": 5, **changes}


@pytest.mark.parametrize(
    "decisions,accepted,label",
    [
        ([], False, "person"),
        ([{"id": "c1", "decision": None}], False, "person"),
        ([{"id": "c1", "decision": "keep"}], True, "person"),
        ([{"id": "c1", "decision": "reclass", "proposed_label": " "}], False, "person"),
        ([{"id": "c1", "decision": "reclass", "proposed_label": None}], False, "person"),
        ([{"id": "c1", "decision": "reclass", "proposed_label": " COMPANY "}], True, "company"),
    ],
)
def test_decision_admission_retains_source_and_fallback_authority(decisions, accepted, label):
    original = candidate(
        source_priority=2, source_instance="detector", score=0.8, score_group="one"
    )
    saved = deepcopy(original)
    [span] = apply_span_decisions("Alice", [original], decisions)
    assert (span["label"], span["accepted"], span["text"]) == (label, accepted, "Alice")
    assert ("score" in span) == accepted
    assert original == saved


def test_drop_scope_and_direct_route():
    drop = [{"id": "c1", "decision": "drop"}]
    assert apply_span_decisions("Alice", [candidate()], drop) == []
    assert apply_span_decisions("Alice", [candidate()], [], allowed_labels=["company"]) == []
    assert apply_span_decisions("Alice", [candidate()], [], excluded_labels=["PERSON"]) == []
    assert apply_span_decisions("Alice", [candidate(needs_review=False)], drop)[0]["accepted"]


def test_only_assigned_decisions_must_be_unique():
    unknown = [{"id": "unknown", "decision": "drop"}] * 2
    assert apply_span_decisions("Alice", [candidate()], unknown)[0]["accepted"] is False
    with pytest.raises(ValueError, match="duplicate_span_review_decision"):
        apply_span_decisions("Alice", [candidate()], [{"id": "c1", "decision": "keep"}] * 2)


@pytest.mark.parametrize(
    "changes",
    [
        {"start": True},
        {"end": 6},
        {"text": "Bob"},
        {"needs_review": 1},
        {"score": float("nan")},
        {"source_priority": -1},
    ],
)
def test_invalid_authoritative_candidates_fail_before_admission(changes):
    with pytest.raises(ValueError):
        apply_span_decisions("Alice", [candidate(**changes)], [])


@pytest.mark.parametrize(
    "quote,reason",
    [
        ({"text": "Bob", "label": "person", "prefix": ""}, "non_verbatim_value"),
        ({"text": "Alice", "label": "person"}, "missing_context"),
        ({"text": "Alice", "label": "person", "prefix": "wrong"}, "non_verbatim_context"),
        (
            {"text": "Alice", "label": "person", "prefix": "A ", "suffix": " C"},
            "zero_contextual_matches",
        ),
    ],
)
def test_failed_quotes_are_repairable_without_invented_spans(quote, reason):
    result = ground_span_quotes("A Alice B Alice C", [quote])
    assert result["spans"] == []
    assert result["failed_quotes"] == [{"index": 0, "quote": quote, "reason": reason}]


def test_all_contextual_occurrences_and_boundary_whitespace_are_grounded():
    quote = {"value": " Alice ", "label": " PERSON ", "context_before": "X", "context_after": "Y"}
    result = ground_span_quotes(
        "X Alice Y X Alice Y",
        [quote],
        quote_field="value",
        before_field="context_before",
        after_field="context_after",
    )
    assert [(s["text"], s["label"], s["start"], s["end"]) for s in result["spans"]] == [
        ("Alice", "person", 2, 7),
        ("Alice", "person", 12, 17),
    ]
    assert not result["failed_quotes"]


def test_whole_source_needs_no_context_and_scope_filter_does_not_request_repair():
    quote = {"text": "Alice", "label": "person"}
    assert ground_span_quotes("Alice", [quote])["spans"][0]["start"] == 0
    assert ground_span_quotes("Alice", [quote], allowed_labels=["company"]) == {
        "spans": [],
        "failed_quotes": [],
        "failed_count": 0,
        "repair_quotes": [],
        "normalized_quotes": [quote],
    }


def test_overlapping_literal_matches_are_supported_and_bounded():
    result = ground_span_quotes("aaaa", [{"text": "aa", "label": "x", "prefix": "a"}])
    assert [s["start"] for s in result["spans"]] == [1, 2]
    with pytest.raises(ValueError, match="match_limit"):
        ground_span_quotes("a" * 1002, [{"text": "a", "label": "x", "prefix": "a"}])


@pytest.mark.parametrize(
    "operation,args",
    [
        (apply_span_decisions, ["x" * 262145, [], []]),
        (ground_span_quotes, ["x", [{}] * 1001]),
        (reconcile_span_candidates, ["x", [{}] * 1001]),
    ],
)
def test_resource_limits_are_fail_closed(operation, args):
    with pytest.raises(ValueError):
        operation(*args)


def test_reconciliation_defers_overlap_until_all_stages_and_coalesces_exact_claims():
    text = "Alice Smith"
    short = {**candidate(), "accepted": True, "source_priority": 2}
    long = {
        **candidate(text=text, label="person", end=len(text)),
        "accepted": True,
        "source_priority": 3,
    }
    assert (
        len(
            apply_span_decisions(
                text, [candidate(), candidate(id="c2", text=text, end=len(text))], []
            )
        )
        == 2
    )
    assert reconcile_span_candidates(text, [short, short, long])[0]["text"] == text


def test_identical_bounds_prefer_explicit_then_priority_then_comparable_score():
    base = candidate()

    def winner(spans):
        return reconcile_span_candidates("Alice", spans)[0]["label"]

    assert winner([{**base, "accepted": False}, {**base, "label": "z", "accepted": True}]) == "z"
    assert (
        winner([{**base, "source_priority": 2}, {**base, "label": "z", "source_priority": 1}])
        == "z"
    )
    assert (
        winner(
            [
                {**base, "score_group": "one", "score": 0.1},
                {**base, "label": "z", "score_group": "one", "score": 0.9},
            ]
        )
        == "z"
    )
    assert (
        winner(
            [
                {**base, "score_group": "one", "score": 0.1},
                {**base, "label": "z", "score_group": "two", "score": 0.9},
            ]
        )
        == "person"
    )


def test_adjacent_spans_remain_and_label_normalization_coalesces():
    spans = [
        candidate(text="A", end=1),
        candidate(id="c2", text="B", start=1, end=2),
        candidate(label=" PERSON ", text="A", end=1),
    ]
    result = reconcile_span_candidates("AB", spans)
    assert [(s["start"], s["end"]) for s in result] == [(0, 1), (1, 2)]


def test_optional_reference_process_parity():
    """Set SPAN_REVIEW_REFERENCE_PYTHON to the pinned reference environment."""
    import json
    import os
    import subprocess

    reference_python = os.environ.get("SPAN_REVIEW_REFERENCE_PYTHON")
    if not reference_python:
        pytest.skip("optional isolated reference implementation")
    choices = [None, {"decision": None}, {"decision": "keep"}, {"decision": "drop"}]
    choices += [
        {"decision": "reclass", "proposed_label": label} for label in (None, " ", " COMPANY ")
    ]
    quote_cases = [
        ("X Alice Y X Alice Y", " Alice ", "X", "Y"),
        ("A Alice B Alice C", "Alice", "A ", " C"),
        ("A Alice B Alice C", "Alice", "wrong", ""),
        ("A Alice", "Alice", "", ""),
        ("Alice", "Alice", "", ""),
        ("Alice", "Bob", "", ""),
        ("aaaa", "aa", "a", ""),
    ]
    span_cases = [
        [candidate(accepted=False), candidate(label="z", source_priority=3)],
        [candidate(source_priority=2), candidate(label="z", source_priority=1)],
        [
            candidate(score_group="initial_detector:a", score=0.1),
            candidate(label="z", score_group="initial_detector:a", score=0.9),
        ],
        [
            candidate(score_group="initial_detector:a", score=0.1),
            candidate(label="z", score_group="initial_detector:b", score=0.9),
        ],
        [
            candidate(score_group="initial_detector:a", score=0.1),
            candidate(score_group="initial_detector:b", score=0.9),
            candidate(label="z", score_group="initial_detector:a", score=0.8),
        ],
        [candidate(), candidate(text="Alice Smith", end=11)],
    ]
    oracle = r"""
import json, sys
from importlib.metadata import version
assert version("nemo-anonymizer") == "0.6.0"
from anonymizer.engine.detection.admission import _admit_llm_observation, _apply_label_eligibility
from anonymizer.engine.detection.augmentation import _ground_augmentation_items
from anonymizer.engine.detection.candidates import coalesce_exact_candidates, reconcile_candidates
from anonymizer.engine.schemas import (
    Observation, SourceTextRef, SourceView, AdmissionRoute, RawValidationDecisionSchema,
    EffectiveLabelPolicy, AugmentedEntitiesSchema, AdmittedCandidate, ObservationRef,
    AcceptedOrigin, NativeScore,
)
choices, quotes, cases = json.load(sys.stdin)
ref = SourceTextRef(record_id="r", field_id="f")
obs = Observation(detection_result_id="d", observation_id="o", source_text_ref=ref,
    value="Alice", label="person", start_position=0, end_position=5,
    source_kind="initial_detector", source_instance="a",
    admission_route=AdmissionRoute.llm_validation)
admissions = []
for choice in choices:
    decision = RawValidationDecisionSchema(**choice) if choice is not None else None
    result = _apply_label_eligibility(_admit_llm_observation(observation=obs, decision=decision),
        EffectiveLabelPolicy())
    admissions.append(None if result.status.value == "rejected" else
        [result.status.value == "accepted", result.effective_label])
grounded = []
for text, value, before, after in quotes:
    result = _ground_augmentation_items(canonical_text=text,
        source_view=SourceView(source_text_ref=ref, start_position=0, end_position=len(text)),
        output=AugmentedEntitiesSchema(entities=[dict(value=value,label="person",
            context_before=before,context_after=after)]))
    grounded.append([[list((s.start_position,s.end_position)) for s in result.occurrences],
        [f.category.value for f in result.failures]])
reconciled = []
priorities = {0:"regex_user",1:"regex_builtin",2:"initial_detector",3:"augmenter"}
for case in cases:
    spans = []
    for i, s in enumerate(case):
        identity = ObservationRef(detection_result_id="d", observation_id=str(i))
        domain = s.get("score_group", "initial_detector:a").split(":", 1)
        kind = priorities.get(s.get("source_priority", 2), domain[0])
        instance = domain[-1]
        accepted = s.get("accepted", True)
        spans.append(AdmittedCandidate(source_text_ref=ref, value=s["text"], label=s["label"],
            start_position=s["start"], end_position=s["end"], lineage=(identity,),
            accepted_origins=(AcceptedOrigin(observation_ref=identity, source_kind=kind,
                source_instance=instance,route=AdmissionRoute.llm_validation),) if accepted else (),
            native_scores=(NativeScore(observation_ref=identity,source_kind=kind,
                source_instance=instance,score=s["score"]),) if accepted and "score" in s else (),
            has_fallback_protection=not accepted))
    result = reconcile_candidates(coalesce_exact_candidates(spans))
    reconciled.append([[s.start_position,s.end_position,s.label] for s in result])
print(json.dumps([admissions,grounded,reconciled]))
"""
    response = subprocess.run(
        [reference_python, "-c", oracle],
        input=json.dumps([choices, quote_cases, span_cases]),
        text=True,
        capture_output=True,
        check=True,
        timeout=30,
    )
    admissions, grounded, reconciled = json.loads(response.stdout)
    for choice, expected in zip(choices, admissions, strict=True):
        result = apply_span_decisions(
            "Alice", [candidate()], [] if choice is None else [{"id": "c1", **choice}]
        )
        actual = [result[0]["accepted"], result[0]["label"]] if result else None
        assert actual == expected
    for (text, value, before, after), expected in zip(quote_cases, grounded, strict=True):
        result = ground_span_quotes(
            text, [{"text": value, "label": "person", "prefix": before, "suffix": after}]
        )
        assert [[s["start"], s["end"]] for s in result["spans"]] == expected[0]
        assert [failure["reason"] for failure in result["failed_quotes"]] == expected[1]
    for case, expected in zip(span_cases, reconciled, strict=True):
        result = reconcile_span_candidates("Alice Smith", case)
        assert [[s["start"], s["end"], s["label"]] for s in result] == expected


def test_registered_operators_dispatch_and_validate_component_outputs():
    from jsonschema import Draft202012Validator

    from seldon_runtime.components import semantic_contract
    from seldon_runtime.executor import kernel
    from seldon_runtime.semantic import SPAN_REVIEW_OPERATORS

    cases = {
        "apply_span_decisions": ["Alice", [candidate()], [{"id": "c1", "decision": "keep"}], {}],
        "ground_span_quotes": ["Alice", [{"text": "Alice", "label": "person"}], {}],
        "reconcile_span_candidates": ["Alice", {"detector": [candidate()], "augmentation": []}],
        "encode_json": [{"value": "Alice", "labels": ["person"]}],
    }
    assert set(cases) == SPAN_REVIEW_OPERATORS
    for op, args in cases.items():
        contract = semantic_contract(op)
        Draft202012Validator(contract["input_schema"]).validate(args)
        Draft202012Validator(contract["config_schema"]).validate({})
        result = kernel(op, args, {}, 32)
        Draft202012Validator(contract["output_schema"]).validate(result)


def test_registered_quote_mapping_priority_and_exact_repair_json():
    from seldon_runtime.semantic import kernel

    quote = {
        "value": "Élodie ",
        "context_before": "To ",
        "context_after": ",",
        "label": "person",
        "reason": "private explanation",
        "unrelated": 42,
    }
    config = {
        "quote_field": "value",
        "before_field": "context_before",
        "after_field": "context_after",
        "source_priority": 3,
    }
    result = kernel("ground_span_quotes", ["To Alice,", [quote], {}], config)
    assert result["failed_count"] == 1
    assert result["repair_quotes"] == [
        {
            "value": "Élodie ",
            "context_before": "To ",
            "context_after": ",",
            "label": "person",
            "failure_categories": ["non_verbatim_value"],
        }
    ]
    encoded = kernel(
        "encode_json",
        [result["repair_quotes"]],
        {
            "field_order": [
                "value",
                "context_before",
                "context_after",
                "label",
                "failure_categories",
            ]
        },
    )
    assert encoded == (
        '[{"value": "Élodie ", "context_before": "To ", "context_after": ",", '
        '"label": "person", "failure_categories": ["non_verbatim_value"]}]'
    )
    result = kernel("ground_span_quotes", ["To Alice,", [{**quote, "value": "Alice"}], {}], config)
    assert result["spans"][0]["source_priority"] == 3


def test_encode_json_explicit_recursive_order_keeps_unspecified_key_order():
    from seldon_runtime.semantic import kernel

    result = kernel(
        "encode_json",
        [{"tail": 1, "first": {"tail": 2, "first": "É"}, "last": 3}],
        {"field_order": ["first"]},
    )
    assert result == '{"first": {"first": "É", "tail": 2}, "tail": 1, "last": 3}'


@pytest.mark.parametrize(
    "op,args,config",
    [
        ("apply_span_decisions", ["Alice", [candidate()], []], {}),
        ("apply_span_decisions", ["Alice", [candidate()], [], {"unknown": True}], {}),
        ("apply_span_decisions", ["Alice", [candidate()], [], {}], {"allowed_labels": []}),
        ("apply_span_decisions", ["Alice", [candidate()], [{"decision": "invent"}], {}], {}),
        ("ground_span_quotes", ["Alice", [], {}], {"source_priority": True}),
        ("ground_span_quotes", ["Alice", [], {}], {"quote_field": "prefix"}),
        ("ground_span_quotes", ["Alice", [], {}], {"quote_field": "../text"}),
        ("reconcile_span_candidates", ["Alice", [candidate()]], {}),
        ("reconcile_span_candidates", ["Alice", {"one": None}], {}),
        ("encode_json", [float("nan")], {}),
        ("encode_json", [{1: "invalid JSON key"}], {}),
        ("encode_json", [{}], {"field_order": ["one", "one"]}),
        ("encode_json", [{}], {"field_order": ["x"] * 65}),
        ("encode_json", ["x" * 262144], {}),
    ],
)
def test_registered_operators_fail_invalid_shape_configuration_or_bytes(op, args, config):
    from seldon_runtime.semantic import kernel

    with pytest.raises(ValueError):
        kernel(op, args, config)


def test_combined_span_collections_are_bounded_before_final_reconciliation():
    from seldon_runtime.semantic import kernel

    with pytest.raises(ValueError, match="span_review_item_limit"):
        kernel(
            "reconcile_span_candidates",
            ["Alice", {"one": [candidate()] * 501, "two": [candidate()] * 500}],
            {},
        )
    value = []
    for _ in range(65):
        value = [value]
    with pytest.raises(ValueError, match="input_limit"):
        kernel("encode_json", [value], {})
    with pytest.raises(ValueError, match="input_limit"):
        kernel("encode_json", [[[None] * 10] * 1000], {})


def test_response_envelopes_default_only_missing_lists_and_expose_quotes():
    from seldon_runtime.semantic import kernel

    spans = kernel(
        "apply_span_decisions", ["Alice", [candidate()], {}, {}], {"decisions_field": "decisions"}
    )
    assert spans[0]["accepted"] is False
    assert kernel("ground_span_quotes", ["Alice", {}, {}], {"quotes_field": "entities"}) == {
        "spans": [],
        "failed_quotes": [],
        "failed_count": 0,
        "repair_quotes": [],
        "normalized_quotes": [],
    }
    quotes = [{"text": "Alice", "label": "person"}]
    result = kernel(
        "ground_span_quotes", ["Alice", {"entities": quotes}, {}], {"quotes_field": "entities"}
    )
    assert result["normalized_quotes"] == quotes
    for value in (None, {}, "", 0, [{"text": "Alice", "label": ""}]):
        with pytest.raises(ValueError, match="invalid_input_shape"):
            kernel(
                "ground_span_quotes",
                ["Alice", {"entities": value}, {}],
                {"quotes_field": "entities"},
            )
    with pytest.raises(ValueError, match="invalid_input_shape"):
        kernel(
            "apply_span_decisions",
            ["Alice", [candidate()], {"decisions": None}, {}],
            {"decisions_field": "decisions"},
        )
    with pytest.raises(ValueError, match="invalid_input_shape"):
        kernel("ground_span_quotes", ["Alice", {}, {}], {})


def test_provider_quote_metadata_cannot_grant_admission_provenance():
    from seldon_runtime.semantic import kernel

    malicious = {
        "text": "Alice",
        "label": "person",
        "source_priority": 0,
        "source_instance": "trusted-seed",
        "score": 1,
        "score_group": "trusted",
        "evidence_source": True,
        "accepted": True,
    }
    result = kernel(
        "ground_span_quotes",
        ["Alice", {"entities": [malicious]}, {}],
        {"quotes_field": "entities", "source_priority": 3},
    )
    assert result["spans"] == [
        {
            "text": "Alice",
            "label": "person",
            "start": 0,
            "end": 5,
            "accepted": True,
            "source_priority": 3,
        }
    ]
    assert result["normalized_quotes"] == [{"text": "Alice", "label": "person"}]
