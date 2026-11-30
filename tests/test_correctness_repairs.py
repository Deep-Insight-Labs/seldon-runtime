"""Versioned admission and Unicode repairs retain historical execution identities."""

import asyncio
from types import SimpleNamespace

import pytest

from seldon_runtime.contracts import FunctionSpec, Plan
from seldon_runtime.executor import execute
from seldon_runtime.gliner_normalize import request
from seldon_runtime.output_budget import resolve
from seldon_runtime.semantic import _token_chunk_spans, _token_pieces, kernel
from seldon_runtime.tokenizer import o200k_base

BOUNDARY = "utf8-v2"
POLICY = "context_measured_v3"
GLINER = "fastino/gliner2.5-multi-v1"


def target(model=GLINER, context=4096):
    return SimpleNamespace(
        upstream_model_name=model, max_output_tokens=4096, context_length=context
    )


def payload(limit=4096, text="Ada works at Acme.", kind="extract"):
    return {
        "messages": [{"role": "user", "content": text}],
        "max_tokens": limit,
        "primitive": {
            "kind": kind,
            "source": text,
            "config": {"mode": "spans", "labels": {"person": "A person"}},
        },
    }


def resolved(value, endpoint, policy=POLICY):
    return resolve(
        value,
        endpoint,
        policy,
        body=lambda p, t: request(t, p)[1] if p["primitive"]["kind"] == "extract" else p,
        estimator_for=lambda _: None,
    )


@pytest.mark.parametrize(
    "text", ["👩🏽‍💻" * 1000, "café ☕" * 1000, "𠮷" * 1000], ids=["emoji", "coffee", "cjk"]
)
def test_utf8_chunks_obey_token_budget_with_complete_source_coverage(text):
    config = {"size": 1024, "overlap": 128, "unit": "tokens", "token_boundary": BOUNDARY}
    chunks = kernel("chunk_text", [text], config)
    encoding = o200k_base()
    assert 1 < len(chunks) <= 16
    assert chunks[0]["start"] == 0 and chunks[-1]["end"] == len(text)
    assert all(chunk["text"] == text[chunk["start"] : chunk["end"]] for chunk in chunks)
    assert all(0 < len(encoding.encode(chunk["text"])) <= 1024 for chunk in chunks)
    assert all(a["start"] < b["start"] <= a["end"] for a, b in zip(chunks, chunks[1:]))
    pieces = _token_pieces(text, token_boundary=BOUNDARY)
    assert len(pieces) == len(encoding.encode(text))
    assert _token_chunk_spans(text, 1024, 128, pieces, token_boundary=BOUNDARY) == [
        (chunk["start"], chunk["end"]) for chunk in chunks
    ]


def test_utf8_chunk_cap_and_unsupported_configuration_fail_closed():
    config = {"size": 256, "overlap": 32, "unit": "tokens", "token_boundary": BOUNDARY}
    with pytest.raises(ValueError, match="^chunk_limit$"):
        kernel("chunk_text", ["👩🏽‍💻" * 2000], config)
    for overrides in ({"token_boundary": "future"}, {"unit": "chars"}):
        with pytest.raises(ValueError, match="^invalid_kernel_configuration$"):
            kernel("chunk_text", ["hello"], {**config, **overrides})


def test_unmarked_historical_unicode_chunks_are_unchanged():
    text = "👩🏽‍💻" * 1000
    chunks = kernel("chunk_text", [text], {"size": 1024, "overlap": 128, "unit": "tokens"})
    assert len(chunks) == 1 and chunks[0]["text"] == text


def test_gliner_context_is_input_only_while_financial_output_reservation_is_retained():
    source = payload()
    modern, bound, output = resolved(source, target())
    historical, historical_bound, historical_output = resolved(
        source, target(context=100_000), "context_measured_v2"
    )
    assert (bound, output) == (historical_bound, historical_output)
    assert output == modern["max_tokens"] == 4096
    assert request(target(), modern) == request(target(), historical)
    assert "max_tokens" not in request(target(), modern)[1]
    assert source["max_tokens"] == 4096
    with pytest.raises(ValueError, match="^token_limit$"):
        resolved(source, target(), "context_measured_v2")
    with pytest.raises(ValueError, match="^token_limit$"):
        resolved(payload(text="👩🏽‍💻" * 1000), target())


@pytest.mark.parametrize("model", ["typesafe/jev-1.13.0", "other/encoder"])
def test_other_native_protocols_keep_their_context_and_output_reservation(model):
    kind = "choice" if "jev" in model else "extract"
    with pytest.raises(ValueError, match="^token_limit$"):
        resolved(payload(kind=kind), target(model))


def test_v3_keeps_v2_resolution_for_llm_and_other_native_requests():
    for value in (
        {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 128},
        payload(limit=128, kind="choice"),
    ):

        def dispatch_body(value, _):
            return value

        options = {"body": dispatch_body, "estimator_for": lambda _: None}
        assert resolve(value, target("other/model"), POLICY, **options) == resolve(
            value, target("other/model"), "context_measured_v2", **options
        )


def test_v8_spec_and_chunked_interpreter_read_the_new_frozen_contract():
    spec = FunctionSpec.model_validate(
        {
            "output_token_policy": POLICY,
            "calls": [
                {
                    "id": "original",
                    "model": "reference",
                    "messages": [{"role": "user", "content": "hello"}],
                }
            ],
            "inputs": {"text": "👩🏽‍💻" * 500},
            "output_schema": {"type": "array"},
        }
    )
    plan = Plan.model_validate(
        {
            "version": "function-plan-v4",
            "steps": [
                {
                    "id": "chunks",
                    "op": "chunk_text",
                    "inputs": ["input#/text"],
                    "config": {
                        "size": 1024,
                        "overlap": 128,
                        "unit": "tokens",
                        "token_boundary": BOUNDARY,
                    },
                }
            ],
        }
    )

    async def provider(*args):
        raise AssertionError("chunking must not call a provider")

    result = asyncio.run(
        execute(plan, spec, spec.inputs, provider, contract="optimizer-correctness-v8")
    )
    assert len(result.output) > 1 and not result.fallback_used
