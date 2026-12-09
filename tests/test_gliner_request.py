"""GLiNER request building refuses sources Fastino rejects, before dispatch."""

from types import SimpleNamespace

import pytest

from seldon_runtime.gliner_normalize import request


@pytest.mark.parametrize("mode", ["spans", "records"])
@pytest.mark.parametrize("source", ["", " ", "     "])
def test_source_fastino_rejects_is_refused_before_dispatch(mode, source):
    """Fastino answers HTTP 400 to empty or spaces-only text (recorded 2026-12-08).

    A dispatched 400 leaves an attempt a local compiler cannot settle, so the
    request is refused before it is sent and the step can fall back.
    """
    config = (
        {"mode": "spans", "labels": {"person": "person"}}
        if mode == "spans"
        else {
            "mode": "records",
            "schema": {
                "type": "object",
                "properties": {
                    "people": {
                        "type": "array",
                        "items": {"type": "object", "properties": {"name": {"type": "string"}}},
                    }
                },
            },
        }
    )
    payload = {"primitive": {"kind": "extract", "config": config, "source": source}}
    with pytest.raises(ValueError, match="invalid_primitive_source"):
        request(SimpleNamespace(upstream_model_name="fastino/gliner2.5-multi-v1"), payload)


@pytest.mark.parametrize("source", ["\n\t ", "Ada", " Ada "])
def test_other_text_is_still_sent(source):
    """Fastino accepts text with newlines or tabs (HTTP 200), so it stays dispatchable."""
    payload = {
        "primitive": {
            "kind": "extract",
            "config": {"mode": "spans", "labels": {"person": "person"}},
            "source": source,
        }
    }
    _, body = request(SimpleNamespace(upstream_model_name="fastino/gliner2.5-multi-v1"), payload)
    assert body["messages"] == [{"role": "user", "content": source}]
