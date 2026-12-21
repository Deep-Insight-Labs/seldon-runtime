"""``system_one`` wire protocol: System One decisions (Jev and further hosts).

The host profile (``route``, ``state_form``, ``legend_format``) comes from the frozen
card. Without a profile (legacy runs and revisions) requests are exactly the
pre-registry bytes: route ``systemone`` and ``state.messages``.
"""

from __future__ import annotations

import math

PROFILE_VERSION = "system_one-v1"
STATE_FORMS = frozenset({"messages", "json", "text"})
LEGEND_FORMATS = frozenset({"object", "array"})
# ``none``: the System One body is the response (Jev, SubQ, Drex).
# ``workers_ai``: Cloudflare wraps it as ``{"result": …, "success": true, "errors":
# [], "messages": []}`` (recorded Clef fixtures, 2026-11-01).
ENVELOPES = frozenset({"none", "workers_ai"})
HOST_VALUES = {
    "state_form": STATE_FORMS,
    "legend_format": LEGEND_FORMATS,
    "envelope": ENVELOPES,
}


def route(profile=None):
    return ((profile or {}).get("host") or {}).get("route", "systemone")


def unwrap(raw, profile=None):
    """The System One body inside the host's response envelope, or ``None``.

    ``None`` (an envelope that reports failure or holds no object) becomes an
    invalid provider response, the same as a non-object body.
    """
    envelope = ((profile or {}).get("host") or {}).get("envelope", "none")
    if envelope not in ENVELOPES:
        raise ValueError("wire_profile_unsupported")
    if envelope == "none":
        return raw
    if not isinstance(raw, dict) or raw.get("success") is not True:
        return None
    result = raw.get("result")
    return result if isinstance(result, dict) else None


def state(payload, profile=None):
    """Request ``state`` in the card's ``state_form`` (capability-registry AC-D2).

    ``messages`` (Jev today) sends the ordered messages; ``json`` sends the bound
    input object (the JSON body of the last user message when it is one, else the
    messages wrapped in an object); ``text`` sends ``"{role}: {content}"`` lines
    joined by a blank line and never ``state.messages``.
    """
    import json

    form = ((profile or {}).get("host") or {}).get("state_form", "messages")
    messages = payload["messages"]
    if form not in STATE_FORMS:
        raise ValueError("wire_profile_unsupported")
    if form == "messages":
        return {"messages": messages}
    if form == "text":
        return {"text": "\n\n".join(f"{m['role']}: {m.get('content') or ''}" for m in messages)}
    last = next((m for m in reversed(messages) if m.get("role") == "user"), None)
    try:
        value = json.loads(last["content"]) if last else None
    except (TypeError, ValueError):
        value = None
    return value if isinstance(value, dict) else {"messages": messages}


# Deterministic contract failure (``primitives.SCHEMA_MISMATCH``): the host answered,
# but not in the shape the question requires. Not a retry signal.
SCHEMA_MISMATCH = "native_output_schema_mismatch"


def _instructions(name):
    return f"Apply the complete ordered request in state. Return the value for output field {name}."


def question(name, config):
    """Wire question for one plan question (capability-registry 2.5, AC-C2).

    ``boolean`` and ``choice`` keep the pre-registry two-option and labelled
    ``choice`` encodings, so legacy requests are byte-identical. ``noul`` asks for a
    probability of ``true``; ``score`` sends the ordered levels as ``criteria``.
    """
    kind = config["type"]
    # runtime dev6: described questions; absent keys keep the legacy bytes.
    instructions = config.get("instructions") or _instructions(name)
    descriptions = config.get("descriptions") or {}
    if kind == "noul":
        return {
            "type": "noul",
            "instructions": instructions,
            "criteria": {v: descriptions.get(v, v) for v in ("true", "false")},
        }
    if kind == "score":
        return {"type": "score", "instructions": instructions, "criteria": config["levels"]}
    options = ["false", "true"] if kind == "boolean" else config["options"]
    if not options or len(options) > 128 or any(not isinstance(v, str) for v in options):
        raise ValueError("invalid_primitive_configuration")
    return {
        "type": "choice",
        "criteria": {v: descriptions.get(v, v) for v in options},
        "instructions": instructions,
    }


def request(target, payload, profile=None):
    """``(route, body)`` for a choice step."""
    if ((profile or {}).get("host") or {}).get("envelope", "none") not in ENVELOPES:
        raise ValueError("wire_profile_unsupported")
    primitive = payload["primitive"]
    questions = {}
    for name, config in primitive["config"]["questions"].items():
        questions[name] = question(name, config)
        if primitive["config"].get("mode") == "pairs":
            pair = next(p for p in primitive["config"]["pairs"] if p["id"] == name)
            questions[name]["instructions"] = (
                "Apply the original matching instructions and context in state. "
                f"Decide whether mention {pair['mention_id']} refers to candidate "
                f"{pair['candidate_id']}. Return true only when the identity match "
                "is supported; otherwise false. Stage inputs identify the records."
            )
    return route(profile), {
        "model": target.upstream_model_name,
        "state": state(payload, profile),
        "questions": questions,
    }


def _number(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and value == value


def _legend_matches(legend, levels):
    """The host's ``legend`` (array, or object keyed by level index) names ``levels``."""
    if legend is None:
        return True
    if isinstance(legend, list):
        return legend == levels
    if isinstance(legend, dict):
        return legend == {str(i): level for i, level in enumerate(levels)}
    return False


def answer(config, raw_answer):
    """Normalized value for one question, or a typed ``ValueError``."""
    kind = config["type"]
    if kind == "noul":
        probability = raw_answer.get("noul")
        if not _number(probability) or not 0 <= probability <= 1:
            raise ValueError(SCHEMA_MISMATCH)
        return probability > config["threshold"]
    if kind == "score":
        levels = config["levels"]
        score = raw_answer.get("score")
        if (
            not _number(score)
            or not 0 <= score <= len(levels) - 1
            or not _legend_matches(raw_answer.get("legend"), levels)
        ):
            raise ValueError(SCHEMA_MISMATCH)
        return levels[min(int(math.floor(score + 0.5)), len(levels) - 1)]
    choice = raw_answer.get("choice")
    options = ["false", "true"] if kind == "boolean" else config["options"]
    if choice not in options:
        raise ValueError("invalid_provider_output")
    return choice == "true" if kind == "boolean" else choice


def normalize(payload, raw):
    primitive = payload["primitive"]
    answers = raw.get("answers", {})
    if not isinstance(answers, dict):
        raise ValueError("invalid_provider_output")
    result = {}
    for field, config in primitive["config"]["questions"].items():
        raw_answer = answers.get(field)
        result[field] = answer(config, raw_answer if isinstance(raw_answer, dict) else {})
    return result
