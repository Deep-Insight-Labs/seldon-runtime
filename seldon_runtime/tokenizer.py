"""Frozen o200k_base encoding loaded only from verified distribution data.

Construct Encoding through tiktoken's documented API instead of its downloading
registry. The vocabulary, regex and special tokens match upstream 0.7.0; their
provenance and notices accompany the asset. No cache, environment or network state
participates in token accounting or Unicode chunk boundaries.
"""

import base64
import hashlib
from functools import lru_cache
from importlib.resources import files

from tiktoken import Encoding

ASSET_SHA256 = "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d"
ASSET_BYTES = 3613922

# Copied unchanged from OpenAI tiktoken 0.7.0 (MIT); see THIRD_PARTY_NOTICES.md.
PATTERN = "|".join(
    [
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
        r"\p{N}{1,3}",
        r" ?[^\s\p{L}\p{N}]+[\r\n/]*",
        r"\s*[\r\n]+",
        r"\s+(?!\S)",
        r"\s+",
    ]
)
SPECIAL_TOKENS = {"<|endoftext|>": 199999, "<|endofprompt|>": 200018}


def _ranks(data: bytes) -> dict[bytes, int]:
    if len(data) != ASSET_BYTES or hashlib.sha256(data).hexdigest() != ASSET_SHA256:
        raise ValueError("tokenizer_asset_invalid")
    # The verified upstream format is base64 token bytes followed by rank.
    return {
        base64.b64decode(token, validate=True): int(rank)
        for token, rank in (line.split() for line in data.splitlines() if line)
    }


@lru_cache(maxsize=1)
def o200k_base() -> Encoding:
    """Return the process-local encoding without any downloads or cache writes."""
    data = None
    try:
        with files("seldon_runtime").joinpath("data/o200k_base.tiktoken").open("rb") as handle:
            data = handle.read(ASSET_BYTES + 1)
    except OSError:
        pass
    if data is None:
        raise ValueError("tokenizer_asset_unavailable")
    return Encoding(
        name="o200k_base",
        pat_str=PATTERN,
        mergeable_ranks=_ranks(data),
        special_tokens=dict(SPECIAL_TOKENS),
    )
