"""Server-free probe for an installed ``seldon_runtime`` wheel (stdlib + the wheel only).

Imports every module in ``runtime_modules.txt`` plus the hand-written ``local`` and
``runner`` (which must import without torch/gliner2) and recomputes the plan / spec digests
against stored goldens, so dependency floors that change canonical JSON (e.g. pydantic
float serialization) fail loudly. Run from outside the source tree:

    python wheel_probe.py <runtime_modules.txt> <plan-fixtures-dir> <digest_goldens.json>
"""

import asyncio
import importlib
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace


def main(modules_file: str, plans_dir: str, goldens_file: str) -> int:
    lines = Path(modules_file).read_text().splitlines()
    names = [n for n in (line.split("#")[0].strip() for line in lines) if n]
    mods = {n: importlib.import_module(f"seldon_runtime.{n}") for n in names}
    importlib.import_module("seldon_runtime.local")
    importlib.import_module("seldon_runtime.runner")
    contracts = mods["contracts"]
    plans = sorted(Path(plans_dir).glob("function-plan-v*.json"))
    specs = json.loads(Path(goldens_file).read_text())["specs"]
    if not plans or not specs:
        print(f"no fixtures found: plans={len(plans)} specs={len(specs)}")
        return 1

    bad = []
    for path in plans:
        stored = json.loads(path.read_text())
        if contracts.Plan.model_validate(stored["plan"]).digest != stored["digest"]:
            bad.append(path.name)
    for name, golden in specs.items():
        if contracts.FunctionSpec.model_validate(golden["spec"]).digest != golden["digest"]:
            bad.append(f"spec {name}")
    # Exercise new readers from the installed artifact, not the source checkout.
    chunks = mods["semantic"].kernel(
        "chunk_text",
        ["👩🏽‍💻" * 500],
        {"size": 1024, "overlap": 128, "unit": "tokens", "token_boundary": "utf8-v2"},
    )
    assert len(chunks) > 1
    payload = {
        "messages": [{"role": "user", "content": "Ada works at Acme."}],
        "max_tokens": 4096,
        "primitive": {"kind": "extract"},
    }
    target = SimpleNamespace(
        upstream_model_name="fastino/gliner2.5-multi-v1",
        max_output_tokens=4096,
        context_length=4096,
    )
    _, input_bound, output_bound = mods["output_budget"].resolve(
        payload,
        target,
        "context_measured_v3",
        body=lambda value, _: value,
        estimator_for=lambda _: None,
    )
    assert input_bound > 0 and output_bound == 4096
    # A standalone artifact executes from the installed wheel with only a
    # customer callback; the hosted Runner and compiler are not involved.
    artifact_api = mods["artifact"]
    artifact = artifact_api.load_artifact(Path(goldens_file).parent / "compiler-artifact")
    requirements = artifact.manifest.models["custom"]
    requests = []

    async def customer_provider(value):
        requests.append(value)
        content = value["messages"][0]["content"]
        return {"label": "positive" if "positive" in content else "negative"}

    bindings = {"custom": artifact_api.RuntimeBinding(requirements, customer_provider)}
    for text in ("positive", "negative"):
        result = asyncio.run(artifact.run({"text": text}, bindings=bindings))
        assert result.output == {"label": text} and not result.fallback_used
    assert len(requests) == 2
    reference = artifact_api.load_artifact(
        Path(goldens_file).parent / "compiler-artifact-reference"
    )
    reference_requests = []

    async def reference_provider(value):
        reference_requests.append(value["messages"][0]["content"])
        return {"value": "approved" if len(reference_requests) == 1 else "found"}

    result = asyncio.run(
        reference.run(
            {"text": "Ada", "a/b": {"~c": "original"}},
            bindings={
                "original": artifact_api.RuntimeBinding(
                    reference.manifest.models["original"], reference_provider
                )
            },
        )
    )
    assert result.output == {
        "validation": "approved",
        "augmentation": "found",
        "source": "original",
    }
    assert result.calls == 2 and reference_requests == ["validate Ada", "augment approved"]
    print(f"imported {len(names)} modules; checked {len(plans)} plans, {len(specs)} specs")
    if bad:
        print("DIGEST MISMATCH: " + ", ".join(bad))
    return 1 if bad else 0


if __name__ == "__main__":

    def deny_network(event, args):
        if event in {"socket.connect", "socket.getaddrinfo", "socket.bind"}:
            raise AssertionError("unexpected_runtime_probe_network")

    # This fresh installed-artifact process must not inherit a developer cache.
    with tempfile.TemporaryDirectory() as cache:
        os.environ["TIKTOKEN_CACHE_DIR"] = str(Path(cache) / "tiktoken")
        os.environ["DATA_GYM_CACHE_DIR"] = str(Path(cache) / "data-gym")
        sys.addaudithook(deny_network)
        sys.exit(main(*sys.argv[1:4]))
