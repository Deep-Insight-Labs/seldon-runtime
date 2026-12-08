"""Bounded source-grounded decisions and quotations for span review.

These functions retain overlapping claims. Reconcile the combined review and
quotation results only after both stages complete; stage-local resolution can
otherwise discard a claim that a later stage changes.
"""

import math
import re

MAX_ITEMS = 1000
MAX_TEXT_BYTES = 262144


def _text(text):
    if not isinstance(text, str):
        raise ValueError("invalid_span_review_text")
    try:
        size = len(text.encode("utf-8"))
    except UnicodeEncodeError as exc:
        raise ValueError("invalid_span_review_text") from exc
    if size > MAX_TEXT_BYTES:
        raise ValueError("span_review_text_limit")


def _items(items, maximum):
    if type(maximum) is not int or not 1 <= maximum <= MAX_ITEMS:
        raise ValueError("invalid_span_review_limit")
    if not isinstance(items, list) or len(items) > maximum:
        raise ValueError("span_review_item_limit")
    if any(not isinstance(item, dict) for item in items):
        raise ValueError("invalid_span_review_record")


def _label(label):
    if not isinstance(label, str):
        raise ValueError("invalid_span_review_label")
    return label.strip().casefold()


def _policy(allowed, excluded):
    if allowed is not None and not isinstance(allowed, (list, tuple, set, frozenset)):
        raise ValueError("invalid_span_review_labels")
    if not isinstance(excluded, (list, tuple, set, frozenset)):
        raise ValueError("invalid_span_review_labels")
    return None if allowed is None else {_label(x) for x in allowed}, {_label(x) for x in excluded}


def _eligible(label, allowed, excluded):
    return bool(label) and label not in excluded and (allowed is None or label in allowed)


def _metadata(candidate, accepted):
    result = {"accepted": accepted}
    priority = candidate.get("source_priority", MAX_ITEMS)
    if type(priority) is not int or priority < 0:
        raise ValueError("invalid_span_review_priority")
    result["source_priority"] = priority
    for field in ("source_instance", "score_group"):
        if field in candidate:
            if not isinstance(candidate[field], str):
                raise ValueError("invalid_span_review_provenance")
            result[field] = candidate[field]
    score = candidate.get("score")
    if score is not None:
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
        ):
            raise ValueError("invalid_span_review_score")
        if accepted:
            result["score"] = score
    return result


def _source_coordinates(text, span, *, text_field="text", start_field="start", end_field="end"):
    start, end = span.get(start_field), span.get(end_field)
    if (
        type(start) is not int
        or type(end) is not int
        or not 0 <= start < end <= len(text)
        or span.get(text_field) != text[start:end]
    ):
        raise ValueError("invalid_span_review_coordinates")


def validate_source_spans(
    text, spans, *, text_field="text", start_field="start", end_field="end", max_items=MAX_ITEMS
):
    """Validate authoritative codepoint spans without normalization or correction."""
    _text(text)
    _items(spans, max_items)
    for span in spans:
        _source_coordinates(
            text, span, text_field=text_field, start_field=start_field, end_field=end_field
        )


def apply_span_decisions(
    text, candidates, decisions, *, allowed_labels=None, excluded_labels=(), max_items=MAX_ITEMS
):
    """Apply request-local keep/drop/reclass decisions to authoritative candidates.

    Candidate fields: id, text, label, start, end and optional needs_review
    (default true). Missing/null decisions and blank reclass labels protect the
    original claim without promoting it to explicit acceptance. Directly accepted
    candidates ignore decisions. Unknown IDs are ignored; repeated assigned IDs
    fail. Provenance is retained for later cross-stage overlap resolution.
    """
    _text(text)
    _items(candidates, max_items)
    _items(decisions, max_items)
    allowed, excluded = _policy(allowed_labels, excluded_labels)
    by_id = {}
    assigned = set()
    for candidate in candidates:
        identity = candidate.get("id")
        needs_review = candidate.get("needs_review", True)
        if not isinstance(identity, str) or not identity or identity in by_id:
            raise ValueError("invalid_span_review_identity")
        if type(needs_review) is not bool:
            raise ValueError("invalid_span_review_route")
        _source_coordinates(text, candidate)
        _label(candidate.get("label"))
        _metadata(candidate, True)
        by_id[identity] = candidate
        if needs_review:
            assigned.add(identity)
    decisions_by_id = {}
    for decision in decisions:
        identity = decision.get("id", "")
        choice = decision.get("decision")
        proposed = decision.get("proposed_label")
        if not isinstance(identity, str) or choice not in (None, "keep", "drop", "reclass"):
            raise ValueError("invalid_span_review_decision")
        if proposed is not None and not isinstance(proposed, str):
            raise ValueError("invalid_span_review_decision")
        if identity not in assigned:
            continue
        if identity in decisions_by_id:
            raise ValueError("duplicate_span_review_decision")
        decisions_by_id[identity] = decision
    spans = []
    for identity, candidate in by_id.items():
        decision = decisions_by_id.get(identity, {})
        choice = decision.get("decision")
        label = _label(candidate["label"])
        accepted = not candidate.get("needs_review", True)
        if not accepted:
            if choice == "drop":
                continue
            proposed = _label(decision.get("proposed_label") or "")
            if choice == "reclass" and proposed:
                label, accepted = proposed, True
            elif choice == "keep":
                accepted = True
        if _eligible(label, allowed, excluded):
            spans.append(
                {
                    "id": identity,
                    "text": candidate["text"],
                    "label": label,
                    "start": candidate["start"],
                    "end": candidate["end"],
                    **_metadata(candidate, accepted),
                }
            )
    return sorted(spans, key=lambda item: (item["start"], item["end"], item["label"], item["id"]))


def ground_span_quotes(
    text,
    quotes,
    *,
    allowed_labels=None,
    excluded_labels=(),
    max_items=MAX_ITEMS,
    quote_field="text",
    before_field="prefix",
    after_field="suffix",
    source_priority=MAX_ITEMS,
):
    """Ground all exact contextual occurrences; report failures for bounded repair.

    Quote fields default to text, label, prefix and suffix; explicit field-name
    mappings preserve an existing response contract. Boundary whitespace in text
    moves into its adjacent context. Empty contexts are
    permitted only for a quotation equal to the entire source. A grounded but
    out-of-policy label is omitted without becoming a repair request. Repair
    data contains only original quotation fields, label and failure categories.
    source_priority supplies the default provenance for grounded quotations.
    """
    _text(text)
    _items(quotes, max_items)
    if any(
        not isinstance(field, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", field)
        for field in (quote_field, before_field, after_field)
    ):
        raise ValueError("invalid_span_review_fields")
    if len({quote_field, before_field, after_field}) != 3:
        raise ValueError("invalid_span_review_fields")
    _metadata({"source_priority": source_priority}, True)
    allowed, excluded = _policy(allowed_labels, excluded_labels)
    spans, failed = [], []
    matches_seen = 0
    for index, quote in enumerate(quotes):
        original = quote.get(quote_field)
        before, after = quote.get(before_field, ""), quote.get(after_field, "")
        if not all(isinstance(value, str) for value in (original, before, after)):
            raise ValueError("invalid_span_review_quote")
        label = _label(quote.get("label"))
        value = original.strip()
        before += original[: len(original) - len(original.lstrip())]
        after = original[len(original.rstrip()) :] + after
        starts, cursor = [], 0
        while value:
            start = text.find(value, cursor)
            if start < 0:
                break
            starts.append(start)
            if len(starts) > MAX_ITEMS:
                raise ValueError("span_review_match_limit")
            cursor = start + 1
        reason = None
        if not value or not starts:
            reason = "non_verbatim_value"
        elif not before and not after and value != text:
            reason = "missing_context"
        elif (before and not any(text.endswith(before, 0, start) for start in starts)) or (
            after and not any(text.startswith(after, start + len(value)) for start in starts)
        ):
            reason = "non_verbatim_context"
        matches = [
            start
            for start in starts
            if text.endswith(before, 0, start) and text.startswith(after, start + len(value))
        ]
        if reason is None and not matches:
            reason = "zero_contextual_matches"
        if reason is not None:
            failed.append({"index": index, "quote": dict(quote), "reason": reason})
            continue
        matches_seen += len(matches)
        if matches_seen > MAX_ITEMS:
            raise ValueError("span_review_match_limit")
        if not _eligible(label, allowed, excluded):
            continue
        for start in matches:
            spans.append(
                {
                    "text": value,
                    "label": label,
                    "start": start,
                    "end": start + len(value),
                    **_metadata({"source_priority": source_priority, **quote}, True),
                }
            )
    return {
        "spans": spans,
        "failed_quotes": failed,
        "failed_count": len(failed),
        "normalized_quotes": [dict(quote) for quote in quotes],
        "repair_quotes": [
            {
                quote_field: failure["quote"][quote_field],
                before_field: failure["quote"].get(before_field, ""),
                after_field: failure["quote"].get(after_field, ""),
                "label": failure["quote"]["label"],
                "failure_categories": [failure["reason"]],
            }
            for failure in failed
        ],
    }


def reconcile_span_candidates(text, spans, *, max_items=MAX_ITEMS):
    """Coalesce identical claims then greedily select nonoverlapping source spans.

    Longer spans precede shorter ones, with earlier starts breaking ties. At
    identical bounds explicit acceptance outranks protected fallback; then source
    priority breaks ties. Scores rank only a tied group sharing one declared
    calibration domain. No score crosses model/calibration boundaries.
    """
    _text(text)
    _items(spans, max_items)
    groups = {}
    for span in spans:
        start, end = span.get("start"), span.get("end")
        _source_coordinates(text, span)
        if type(span.get("accepted", True)) is not bool:
            raise ValueError("invalid_span_review_coordinates")
        label = _label(span.get("label"))
        if not label:
            raise ValueError("invalid_span_review_label")
        _metadata(span, span.get("accepted", True))
        groups.setdefault((start, end, label), []).append(span)
    coalesced = []
    for (start, end, label), equivalents in groups.items():
        explicit = [span for span in equivalents if span.get("accepted", True)]
        priority = min(
            (span.get("source_priority", MAX_ITEMS) for span in explicit), default=MAX_ITEMS
        )
        primary = [span for span in explicit if span.get("source_priority", MAX_ITEMS) == priority]
        domains = {span.get("score_group") for span in primary}
        domain = next(iter(domains)) if len(domains) == 1 and None not in domains else None
        scores = [span["score"] for span in primary if span.get("score") is not None]
        item = {
            "text": text[start:end],
            "label": label,
            "start": start,
            "end": end,
            "accepted": bool(explicit),
            "source_priority": priority,
        }
        if domain:
            item["score_group"] = domain
            if scores:
                item["score"] = max(scores)
        coalesced.append(item)
    geometry = {}
    for item in coalesced:
        geometry.setdefault(
            (item["start"], item["end"], item["accepted"], item["source_priority"]), []
        ).append(item)
    score_ranks = {}
    for tied in geometry.values():
        domains = {item.get("score_group") for item in tied}
        comparable = len(domains) == 1 and None not in domains
        for item in tied:
            score_ranks[id(item)] = -item.get("score", 0) if comparable else 0
    ordered = sorted(
        coalesced,
        key=lambda item: (
            -(item["end"] - item["start"]),
            item["start"],
            item["end"],
            not item["accepted"],
            item["source_priority"],
            score_ranks[id(item)],
            item["label"],
        ),
    )
    retained = []
    for item in ordered:
        if not any(
            item["start"] < other["end"] and other["start"] < item["end"] for other in retained
        ):
            retained.append(item)
    return sorted(retained, key=lambda item: (item["start"], item["end"], item["label"]))
