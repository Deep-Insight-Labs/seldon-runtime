"""Shared cross-domain input contracts with hand-checkable invariants."""

from seldon_runtime.contracts import FunctionSpec, Plan


def source(checks, inputs):
    return FunctionSpec.model_validate(
        {
            "calls": [
                {
                    "id": "review",
                    "model": "test",
                    "messages": [{"role": "user", "content": "Review"}],
                    "max_tokens": 64,
                }
            ],
            "inputs": inputs,
            "output_schema": {"type": "object"},
            "input_checks": {"version": "input-checks-v1", "checks": checks},
        }
    )


def plan(conditional=False):
    return Plan.model_validate(
        {
            "version": "function-plan-v5" if conditional else "function-plan-v3",
            "fallback": False,
            "steps": [
                {
                    "id": "call",
                    "op": "llm",
                    "model": "test",
                    "call": "review",
                    **({"next": "done"} if conditional else {}),
                },
                *([{"id": "done", "op": "return", "inputs": ["call#"]}] if conditional else []),
            ],
        }
    )


def span_source():
    return source(
        [
            {"id": "grounded", "kind": "spans", "source": "input#/text", "items": "input#/spans"},
            {"id": "ids", "kind": "unique", "items": "input#/spans", "key": "/id"},
            {
                "id": "links",
                "kind": "foreign_key",
                "items": "input#/reviews",
                "key": "/candidate",
                "target": "input#/spans",
                "target_key": "/id",
            },
            {
                "id": "length",
                "kind": "length",
                "source": "input#/text",
                "unit": "codepoints",
                "expected": "input#/length",
            },
        ],
        {
            "text": "Ada 💡",
            "length": 5,
            "spans": [{"id": "c1", "text": "Ada", "start": 0, "end": 3}],
            "reviews": [{"candidate": "c1"}],
        },
    )


def invoice_source():
    return source(
        [
            {
                "id": "total",
                "kind": "decimal_total",
                "items": "input#/lines",
                "amount": "/amount",
                "total": "input#/total",
                "tolerance": "0.001",
            },
            {
                "id": "ordered",
                "kind": "compare",
                "left": "input#/due",
                "right": "input#/issued",
                "operator": "ge",
            },
            {
                "id": "count",
                "kind": "length",
                "source": "input#/lines",
                "min_length": 1,
                "max_length": 20,
                "expected": "input#/count",
            },
        ],
        {
            "lines": [{"amount": "0.1"}, {"amount": "0.2"}],
            "total": "0.3",
            "count": 2,
            "issued": "2026-01-01",
            "due": "2026-01-31",
        },
    )
