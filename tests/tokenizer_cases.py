"""Synthetic frozen token/chunk vectors captured before changing the loader."""

from hashlib import sha256

TEXTS = {
    "empty": "",
    "ascii": "Hello world! 123456789\n\ncan't we'll they're",
    "multilingual": "Zoë met 李. العربية हिन्दी Ελληνικά 한국어 日本語",
    "combining": "e\u0301 é A\r\nB\tC 👩🏽‍💻",
    "long_emoji": "👩🏽‍💻" * 100,
    "long_words": "one two three four five.\n" * 100,
}


def vectors(encoding):
    from seldon_runtime.contracts import canonical
    from seldon_runtime.output_budget import assumed_token_count
    from seldon_runtime.semantic import _token_pieces, kernel

    values = {}
    for name, text in TEXTS.items():
        value = {"tokens": encoding.encode(text), "assumed": assumed_token_count(text)}
        for boundary in (None, "utf8-v2"):
            pieces = _token_pieces(text, token_boundary=boundary)
            value[str(boundary)] = {
                "pieces": sha256(
                    canonical([p.hex() if isinstance(p, bytes) else p for p in pieces]).encode()
                ).hexdigest(),
                "chunks": sha256(
                    canonical(
                        kernel(
                            "chunk_text",
                            [text],
                            {
                                "size": 256,
                                "overlap": 32,
                                "unit": "tokens",
                                **({"token_boundary": boundary} if boundary else {}),
                            },
                        )
                    ).encode()
                ).hexdigest(),
            }
        values[name] = value
    return values
