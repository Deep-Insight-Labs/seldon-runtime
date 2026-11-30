"""Offline encoding is an installed artifact property, not a warm host cache."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from tokenizer_cases import vectors


def test_frozen_token_and_chunk_vectors():
    from seldon_runtime.tokenizer import o200k_base

    golden = json.loads((Path(__file__).parent / "fixtures/tokenizer_goldens.json").read_text())
    assert vectors(o200k_base()) == golden


def test_special_token_rejection_is_preserved():
    from seldon_runtime.output_budget import assumed_token_count
    from seldon_runtime.tokenizer import o200k_base

    for text in ("<|endoftext|>", "<|endofprompt|>"):
        with pytest.raises(ValueError):
            o200k_base().encode(text)
        with pytest.raises(ValueError):
            assumed_token_count(text)


def test_rank_asset_is_verified_before_parsing():
    from seldon_runtime.tokenizer import _ranks

    with pytest.raises(ValueError, match="^tokenizer_asset_invalid$"):
        _ranks(b"corrupt tokenizer data")


def test_cold_cache_subprocess_tokenizes_and_executes_artifact_without_network(tmp_path):
    artifact = Path(__file__).parent / "fixtures/compiler-artifact"
    program = r"""
import asyncio, sys
from pathlib import Path

def deny_network(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.bind"}:
        raise AssertionError("unexpected_tokenizer_network")

sys.addaudithook(deny_network)
from seldon_runtime.output_budget import assumed_token_count
from seldon_runtime.semantic import kernel
from seldon_runtime.artifact import load_artifact, RuntimeBinding

assert assumed_token_count("hello world") > 0
text = "👩🏽‍💻" * 100
chunks = kernel("chunk_text", [text], {
    "size": 256, "overlap": 32, "unit": "tokens", "token_boundary": "utf8-v2",
})
assert len(chunks) > 1
assert all(chunk["text"] == text[chunk["start"]:chunk["end"]] for chunk in chunks)
artifact = load_artifact(Path(sys.argv[1]))
async def answer(payload):
    return {"label": "positive"}
result = asyncio.run(artifact.run({"text": "positive"}, bindings={
    "custom": RuntimeBinding(artifact.manifest.models["custom"], answer),
}))
assert result.output == {"label": "positive"}
print("offline_tokenizer_and_artifact_ok")
"""
    environment = dict(os.environ)
    environment.update(
        TIKTOKEN_CACHE_DIR=str(tmp_path / "empty-tiktoken"),
        DATA_GYM_CACHE_DIR=str(tmp_path / "empty-data-gym"),
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", program, str(artifact.resolve())],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "offline_tokenizer_and_artifact_ok"
    assert not (tmp_path / "empty-tiktoken").exists()
    assert not (tmp_path / "empty-data-gym").exists()
