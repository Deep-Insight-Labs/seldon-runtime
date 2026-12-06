"""Bounded input-only invariants shared by preparation and execution.

Failures contain declared check identities and paths, never input values. Checks
reject inconsistent records; they do not repair, coerce or normalize customer data.
"""

from __future__ import annotations

import math
from decimal import Decimal, InvalidOperation, localcontext
from typing import Annotated, Literal, Union

from jsonschema import Draft202012Validator
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .conditional import Predicate, evaluate_predicate, predicate_refs


class _Data(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, allow_inf_nan=False, hide_input_in_errors=True
    )


def _input_ref(value):
    from .contracts import reference

    if value is not None and (len(value) > 320 or reference(value)[0] != "input"):
        raise ValueError("input_check_reference_invalid")


def _item_path(value):
    from .contracts import reference

    if len(value) > 256:
        raise ValueError("input_check_reference_invalid")
    reference("item#" + value)


class _Check(_Data):
    id: str = Field(pattern=r"^[a-zA-Z][a-zA-Z0-9_]{0,63}$")
    when: Predicate | None = None

    @model_validator(mode="after")
    def input_only(self):
        for name in ("source", "items", "target", "left", "right", "total", "expected"):
            if hasattr(self, name):
                _input_ref(getattr(self, name))
        for name in ("key", "target_key", "amount"):
            if hasattr(self, name):
                _item_path(getattr(self, name))
        if self.when:
            for ref in predicate_refs(self.when):
                _input_ref(ref)
        return self


class SpanCheck(_Check):
    kind: Literal["spans"]
    source: str
    items: str
    text_field: str = Field(default="text", min_length=1, max_length=128)
    start_field: str = Field(default="start", min_length=1, max_length=128)
    end_field: str = Field(default="end", min_length=1, max_length=128)
    max_items: int = Field(default=1000, strict=True, ge=1, le=1000)

    @model_validator(mode="after")
    def distinct_fields(self):
        if len({self.text_field, self.start_field, self.end_field}) != 3:
            raise ValueError("input_check_fields_invalid")
        return self


class UniqueCheck(_Check):
    kind: Literal["unique"]
    items: str
    key: str = ""
    max_items: int = Field(default=1000, strict=True, ge=1, le=1000)


class ForeignKeyCheck(_Check):
    kind: Literal["foreign_key"]
    items: str
    key: str = ""
    target: str
    target_key: str = ""
    max_items: int = Field(default=1000, strict=True, ge=1, le=1000)


class CompareCheck(_Check):
    kind: Literal["compare"]
    left: str
    right: str
    operator: Literal["eq", "ne", "lt", "le", "gt", "ge"] = "eq"


class LengthCheck(_Check):
    kind: Literal["length"]
    source: str
    unit: Literal["items", "codepoints", "utf8_bytes"] = "items"
    min_length: int = Field(default=0, strict=True, ge=0, le=262144)
    max_length: int = Field(default=262144, strict=True, ge=0, le=262144)
    expected: str | None = None

    @model_validator(mode="after")
    def ordered_bounds(self):
        if self.min_length > self.max_length:
            raise ValueError("input_check_length_invalid")
        return self


def _decimal(value):
    if type(value) not in {str, int, float} or len(str(value)) > 256:
        raise ValueError("decimal_invalid")
    try:
        number = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("decimal_invalid") from exc
    if (
        not number.is_finite()
        or len(number.as_tuple().digits) > 128
        or abs(number.as_tuple().exponent) > 128
    ):
        raise ValueError("decimal_invalid")
    return number


class DecimalTotalCheck(_Check):
    kind: Literal["decimal_total"]
    items: str
    amount: str = ""
    total: str
    tolerance: str = Field(default="0", min_length=1, max_length=256)
    max_items: int = Field(default=1000, strict=True, ge=1, le=1000)

    @model_validator(mode="after")
    def nonnegative_tolerance(self):
        if _decimal(self.tolerance) < 0:
            raise ValueError("input_check_tolerance_invalid")
        return self


InputCheck = Annotated[
    Union[SpanCheck, UniqueCheck, ForeignKeyCheck, CompareCheck, LengthCheck, DecimalTotalCheck],
    Field(discriminator="kind"),
]


class InputChecks(_Data):
    version: Literal["input-checks-v1"] = "input-checks-v1"
    checks: list[InputCheck] = Field(min_length=1, max_length=32)

    @model_validator(mode="after")
    def bounded(self):
        from .contracts import canonical

        if len({check.id for check in self.checks}) != len(self.checks):
            raise ValueError("input_check_duplicate_id")
        if len(canonical(self.model_dump(mode="json")).encode()) > 32768:
            raise ValueError("input_check_complexity_limit")
        return self


class InputCheckError(ValueError):
    def __init__(self, failures):
        super().__init__("invalid_function_inputs")
        self.failures = failures
        self.check_id = failures[0]["check_id"]
        self.reason = failures[0]["reason"]


def _scalar(value):
    from .contracts import canonical

    if type(value) not in {str, int, float, bool, type(None)} or (
        type(value) is float and not math.isfinite(value)
    ):
        raise ValueError("scalar_invalid")
    kind = "number" if type(value) in {int, float} else type(value).__name__
    return kind, Decimal(str(value)) if kind == "number" else canonical(value)


def _collection(value, maximum):
    if not isinstance(value, list) or len(value) > maximum:
        raise ValueError("collection_invalid")
    return value


def _paths(check):
    result = [
        getattr(check, field)
        for field in ("source", "items", "target", "left", "right", "total", "expected")
        if getattr(check, field, None) is not None
    ]
    if check.when:
        result.extend(predicate_refs(check.when))
    return list(dict.fromkeys(result))


def _evaluate(check, inputs):
    from .executor import pointer, resolve
    from .span_review import validate_source_spans

    values = {"input": inputs}
    if check.when and not evaluate_predicate(check.when, values):
        return
    if check.kind == "spans":
        text = resolve(check.source, values)
        validate_source_spans(
            text,
            resolve(check.items, values),
            max_items=check.max_items,
            text_field=check.text_field,
            start_field=check.start_field,
            end_field=check.end_field,
        )
    elif check.kind in {"unique", "foreign_key"}:
        keys = [
            _scalar(pointer(item, check.key))
            for item in _collection(resolve(check.items, values), check.max_items)
        ]
        if check.kind == "unique":
            if len(keys) != len(set(keys)):
                raise ValueError("duplicate_key")
        else:
            targets = {
                _scalar(pointer(item, check.target_key))
                for item in _collection(resolve(check.target, values), check.max_items)
            }
            if any(key not in targets for key in keys):
                raise ValueError("foreign_key_missing")
    elif check.kind == "compare":
        left, right = resolve(check.left, values), resolve(check.right, values)
        if _scalar(left)[0] != _scalar(right)[0]:
            raise ValueError("comparison_type")
        if check.operator in {"lt", "le", "gt", "ge"} and type(left) not in {str, int, float}:
            raise ValueError("comparison_type")
        matches = {
            "eq": lambda: left == right,
            "ne": lambda: left != right,
            "lt": lambda: left < right,
            "le": lambda: left <= right,
            "gt": lambda: left > right,
            "ge": lambda: left >= right,
        }
        if not matches[check.operator]():
            raise ValueError("comparison_failed")
    elif check.kind == "length":
        value = resolve(check.source, values)
        if check.unit == "items":
            if not isinstance(value, (list, dict)):
                raise ValueError("length_type")
            length = len(value)
        else:
            if not isinstance(value, str):
                raise ValueError("length_type")
            length = len(value) if check.unit == "codepoints" else len(value.encode("utf-8"))
        if not check.min_length <= length <= check.max_length:
            raise ValueError("length_bounds")
        if check.expected is not None:
            expected = resolve(check.expected, values)
            if type(expected) is not int or expected != length:
                raise ValueError("length_mismatch")
    else:
        with localcontext() as context:
            context.prec = 512
            total = sum(
                (
                    _decimal(pointer(item, check.amount))
                    for item in _collection(resolve(check.items, values), check.max_items)
                ),
                Decimal(0),
            )
            if abs(total - _decimal(resolve(check.total, values))) > _decimal(check.tolerance):
                raise ValueError("decimal_total_mismatch")


def inspect_inputs(spec, inputs):
    """Return deterministic bounded diagnostics with declared paths and no values."""
    from .contracts import canonical

    def failure(identity, reason, paths):
        return {"check_id": identity, "reason": reason, "paths": paths}

    if not isinstance(inputs, dict):
        return [failure("$input", "input_type", ["input#"])]
    try:
        size = len(canonical(inputs).encode())
    except (ValueError, TypeError, RecursionError, UnicodeError):
        return [failure("$input", "input_json", ["input#"])]
    if size > 262144:
        return [failure("$input", "input_size", ["input#"])]
    if spec.input_schema and not Draft202012Validator(spec.input_schema).is_valid(inputs):
        return [failure("$schema", "input_schema", ["input#"])]
    failures = []
    if spec.input_checks is not None:
        for check in spec.input_checks.checks:
            try:
                _evaluate(check, inputs)
            except (ValueError, TypeError, KeyError, IndexError, UnicodeError) as exc:
                known = {
                    "duplicate_key",
                    "foreign_key_missing",
                    "comparison_type",
                    "comparison_failed",
                    "length_type",
                    "length_bounds",
                    "length_mismatch",
                    "decimal_invalid",
                    "decimal_total_mismatch",
                    "collection_invalid",
                    "scalar_invalid",
                    "invalid_span_review_coordinates",
                    "invalid_span_review_text",
                    "invalid_span_review_record",
                    "span_review_text_limit",
                    "missing_binding",
                    "predicate_type",
                }
                reason = str(exc) if str(exc) in known else "check_failed"
                failures.append(failure(check.id, reason, _paths(check)))
    return failures


def check_inputs(spec, inputs):
    """Raise a content-free error when schema or declared input invariants fail."""
    failures = inspect_inputs(spec, inputs)
    if failures:
        raise InputCheckError(failures)
