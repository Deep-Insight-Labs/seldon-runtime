"""Portable native model contracts shared by compiler transport and artifact execution.

Capabilities are explicit operator declarations, not proof of model quality. No
endpoint, credential lookup, network call or model download belongs here.
"""

from types import SimpleNamespace

from .contracts import check_question
from .gliner_normalize import normalize as gliner_normalize
from .gliner_normalize import request as gliner_request
from .system_one import HOST_VALUES, unwrap
from .system_one import normalize as system_normalize
from .system_one import request as system_request

NATIVE_PROTOCOLS = frozenset({"fastino_gliner", "system_one"})


def validate_native_model(model):
    caps = set(model.capabilities)
    modes = set(model.native_modes)
    answers = set(model.native_answers)
    if len(caps) != len(model.capabilities) or len(modes) != len(model.native_modes):
        raise ValueError("model_capabilities_invalid")
    if model.protocol == "openai-chat-completions":
        if (
            "chat" not in caps
            or not caps <= {"chat", "structured_output", "tools"}
            or modes
            or answers
            or model.native_profile
            or model.native_max_levels != 10
        ):
            raise ValueError("model_capabilities_invalid")
        return
    if model.protocol not in NATIVE_PROTOCOLS or not model.upstream_model or not model.revision:
        raise ValueError("model_capabilities_invalid")
    expected = "extract" if model.protocol == "fastino_gliner" else "choice"
    allowed = {"legacy", "spans", "records"} if expected == "extract" else {"legacy", "pairs"}
    if caps != {expected} or not modes or not modes <= allowed:
        raise ValueError("model_capabilities_invalid")
    if len(answers) != len(model.native_answers) or not answers <= {
        "choice",
        "boolean",
        "noul",
        "score",
    }:
        raise ValueError("model_capabilities_invalid")
    if expected == "extract" and answers:
        raise ValueError("model_capabilities_invalid")
    if expected == "choice" and (not answers or not answers & {"choice", "boolean"}):
        raise ValueError("model_capabilities_invalid")
    profile = model.native_profile
    if not isinstance(profile, dict) or set(profile) - {"host"}:
        raise ValueError("wire_profile_unsupported")
    host = profile.get("host", {})
    allowed_host = {"route"} if expected == "extract" else {"route", *HOST_VALUES}
    if not isinstance(host, dict) or set(host) - allowed_host:
        raise ValueError("wire_profile_unsupported")
    route = host.get("route")
    if route is not None and (
        not isinstance(route, str)
        or not route
        or len(route) > 256
        or any(
            char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-/"
            for char in route
        )
        or route.startswith("/")
        or "//" in route
    ):
        raise ValueError("wire_profile_unsupported")
    for key, allowed_values in HOST_VALUES.items():
        if key in host and (not isinstance(host[key], str) or host[key] not in allowed_values):
            raise ValueError("wire_profile_unsupported")


def validate_native_payload(model, payload):
    validate_native_model(model)
    primitive = payload.get("primitive")
    if not isinstance(primitive, dict) or set(primitive) - {"kind", "config", "source"}:
        raise ValueError("model_capability_unsupported")
    kind = primitive.get("kind")
    config = primitive.get("config")
    if kind not in model.capabilities or not isinstance(config, dict):
        raise ValueError("model_capability_unsupported")
    mode = config.get("mode") or "legacy"
    if mode not in model.native_modes:
        raise ValueError("primitive_mode_unqualified")
    if kind == "choice":
        questions = config.get("questions", {})
        if not isinstance(questions, dict) or not 1 <= len(questions) <= (
            160 if mode == "pairs" else 128
        ):
            raise ValueError("model_capability_unsupported")
        for question in questions.values():
            check_question(question)
            answer = question.get("type")
            if answer == "choice":
                options = question.get("options")
                if (
                    not isinstance(options, list)
                    or not 1 <= len(options) <= 128
                    or any(not isinstance(option, str) or not option for option in options)
                    or len(set(options)) != len(options)
                ):
                    raise ValueError("invalid_primitive_configuration")
            if answer == "boolean" and set(model.native_answers) & {"boolean", "choice"}:
                continue
            if answer not in model.native_answers:
                raise ValueError("model_capability_unsupported")
            if answer == "score" and len(question.get("levels", [])) > model.native_max_levels:
                raise ValueError("model_capability_unsupported")
        if mode == "pairs":
            pairs = config.get("pairs")
            if (
                not isinstance(pairs, list)
                or not 1 <= len(pairs) <= 160
                or any(not isinstance(pair, dict) for pair in pairs)
                or {pair.get("id") for pair in pairs} != set(questions)
            ):
                raise ValueError("model_capability_unsupported")
    elif mode == "spans":
        labels = config.get("labels")
        if (
            not isinstance(labels, dict)
            or not 1 <= len(labels) <= 32
            or any(not isinstance(k, str) or not isinstance(v, str) for k, v in labels.items())
        ):
            raise ValueError("model_capability_unsupported")
    else:
        schema = config.get("schema")
        if not isinstance(schema, dict) or not isinstance(schema.get("properties"), dict):
            raise ValueError("model_capability_unsupported")
        if not 1 <= len(schema["properties"]) <= 128:
            raise ValueError("model_capability_unsupported")


def native_request(model, payload):
    """Validate native capabilities, then produce the existing hosted wire shape."""
    validate_native_payload(model, payload)
    target = SimpleNamespace(upstream_model_name=model.upstream_model)
    request = gliner_request if model.protocol == "fastino_gliner" else system_request
    return request(target, payload, model.native_profile)


def validate_native_config(model, kind, config):
    """Check a candidate before search without requiring materialized input text."""
    validate_native_payload(model, {"primitive": {"kind": kind, "config": config}})


def normalize_native(model, payload, raw):
    """Decode the native envelope and preserve grounded/schema failure semantics."""
    validate_native_payload(model, payload)
    if model.protocol == "system_one":
        raw = unwrap(raw, model.native_profile)
    if not isinstance(raw, dict):
        raise ValueError("invalid_provider_output")
    normalize = gliner_normalize if model.protocol == "fastino_gliner" else system_normalize
    return normalize(payload, raw)
