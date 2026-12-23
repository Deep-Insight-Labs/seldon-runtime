# Seldon Runtime

`seldon-runtime` runs Seldon plans inside your application. A plan is a data-only
program, without executable code, that replaces or wraps an LLM call. It is made of:

- model calls;
- extraction and classification steps;
- deterministic operators;
- bounded control flow.

Plans come from the open-source [Seldon Compiler](https://github.com/Deep-Insight-Labs/seldon-compiler)
or from the hosted [Seldon](https://seldon-ai.com) service. The runtime checks a plan
before running it and calls your models through clients you supply.

The runtime has three dependencies: Pydantic, jsonschema and tiktoken. It contains
no optimizer, server, billing or dashboard. The package is `seldon-runtime`, and the
import is `seldon_runtime`. The project is unrelated to SeldonIO.

There are two ways to use it:

| | [Run a compiled plan](#run-a-compiled-plan) | [Run a hosted Function locally](#run-a-hosted-function-locally) |
| --- | --- | --- |
| Plan comes from | `seldon-compiler export` | A Seldon workspace |
| Account needed | No | Yes, plus an API key |
| Network calls by the runtime | None; your clients call your models | Bundle download, refresh, optional reporting, fallback |
| Entry point | `seldon_runtime.artifact` | `seldon_runtime.runner.Runner` |

## Install

```sh
python -m pip install seldon-runtime
```

Python 3.11 or later on Linux or macOS. CI tests Python 3.11 and 3.13 on Linux.
Windows is not supported. The optional `gliner` extra is needed only to run GLiNER2
models on your own CPU with the hosted `Runner`; see [Local GLiNER2](#local-gliner2).

## Run a compiled plan

`seldon-compiler export` writes a directory containing `manifest.json`. The manifest
holds the plan and the call specification, and lists each model the plan needs with
the capabilities it requires. Endpoints and keys are never part of it. You supply a
*binding* for each model: your declaration of what your deployment supports, plus an
async function that sends a request to it.

```python
import asyncio, json, os, urllib.request
from seldon_runtime.artifact import ModelRequirements, RuntimeBinding, load_artifact
from seldon_runtime.tool_wire import decode_output

ENDPOINT = "https://api.openai.com/v1/chat/completions"
DEPLOYMENTS = {"reference": "gpt-5.4", "candidate": "gpt-5.4-nano"}  # your model names


def binding(name):
    def post(payload):
        # payload is an OpenAI-style chat request without "model"; add your own.
        body = {"model": DEPLOYMENTS[name], **payload}
        # GPT-5 models take max_completion_tokens instead of max_tokens.
        body["max_completion_tokens"] = body.pop("max_tokens")
        body = json.dumps(body).encode()
        request = urllib.request.Request(
            ENDPOINT,
            data=body,
            headers={
                "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            return decode_output(json.loads(response.read(1_048_576)), payload)

    async def invoke(payload):
        return await asyncio.to_thread(post, payload)

    supported = ModelRequirements(
        protocol="openai-chat-completions",
        capabilities=("chat", "structured_output"),
        context_length=128000,
        max_output_tokens=16384,
        revision=None,
    )
    return RuntimeBinding(supported, invoke)


async def main():
    artifact = load_artifact("./artifact")
    bindings = {name: binding(name) for name in artifact.manifest.models}
    result = await artifact.run(
        {"text": "How do I update my invoice address?"}, bindings=bindings, timeout=55
    )
    print(result.output, result.fallback_used, result.fallback_reason)


asyncio.run(main())
```

- **Bindings must cover every model in `artifact.manifest.models`.** That includes the
  original model when the plan can fall back to the original workflow.
- **`invoke` returns decoded output, not the raw HTTP response.** For chat models,
  `decode_output(raw, payload)` handles both JSON content and forced tool calls. Your
  client owns TLS, credentials, timeouts and response-size limits.
- **`run` returns an `Execution`.** Use `.output`. `.fallback_used` and
  `.fallback_reason` tell you whether the original workflow answered. `.calls` and
  `.elapsed_ms` report the work done.
- **Errors raise `ArtifactError`** with a bounded `code`. For example:
  - `model_binding_mismatch` or `model_capability_mismatch` (a binding doesn't satisfy
    the plan);
  - `execution_timeout`;
  - `output_schema` (the final output doesn't match the schema);
  - `execution_failed` (anything else, including invalid inputs).

  Exceptions never carry inputs, credentials or file paths. To learn why inputs were
  rejected, call `seldon_runtime.input_checks.inspect_inputs(artifact.manifest.spec, inputs)`.

The compiler's [offline demo](https://github.com/Deep-Insight-Labs/seldon-compiler/blob/main/examples/offline_demo.py)
is a complete working example against fake local models.

### How bindings are checked

Your declaration is compared with what the manifest requires before anything runs:

| Field | Rule |
| --- | --- |
| `protocol`, `revision`, `upstream_model` | Must equal the manifest's values. |
| `max_output_tokens` | Must equal the manifest's value. A larger value would loosen the output limit the plan was measured with. |
| `context_length` | Must be at least the manifest's value. |
| `capabilities` | Must include every capability the manifest lists. |

Before each call, the runtime fits the request to your declared context and output
limits. A request that can't fit fails before it is sent. Copying the declaration
from the manifest makes the check pass, but proves nothing about your deployment;
declare what your endpoint really supports.

### Native extraction and classification models

Plans can use two families of specialised models that return structured answers:

- **GLiNER2** (`protocol="fastino_gliner"`, capability `extract`) is an open-weight
  extraction and classification model family from [Fastino](https://fastino.ai). Its
  modes are classification (`legacy`), labelled `spans` and `records`.
- **System One** (`protocol="system_one"`, capability `choice`) is a class of decision
  models from [TypeSafe](https://typesafe.ai); Jev is the first of them. Its modes are
  per-field questions (`legacy`) and pairwise match decisions (`pairs`). Answer
  types are `choice`, `boolean`, `noul` (a probability against a threshold) and
  `score` (a named scale).

For these bindings, also declare:

- `upstream_model` and `revision`;
- `native_modes`;
- for System One, `native_answers` and `native_max_levels`.

`native_adapter.native_request(requirements, payload)` turns a step into a relative
route and request body for the provider's API. `native_adapter.normalize_native(requirements, payload, raw)`
validates the response and returns what `invoke` should return. Spans are checked
against the exact source text; a span that doesn't match fails rather than being
repaired.

### What the manifest guarantees

`load_artifact` accepts a single regular `manifest.json` of at most 2 MiB; symlinks are
refused. It then checks:

- no duplicate JSON keys;
- the plan and specification digests, and a digest over the whole manifest;
- that the listed models exactly match what the plan uses;
- the plan and specification against their contracts.

[`schemas/compiler-artifact-v1.json`](schemas/compiler-artifact-v1.json) is the JSON
Schema of the manifest.

The digests detect corruption and accidental edits. They don't prove who made the
artifact, because someone who replaces both the content and the digests can't be
detected. Run only artifacts from a producer you trust.

Manifests may contain prompts, schemas and, if exported with examples, example data.
Treat them as sensitive. They never contain endpoints, credentials, URLs to fetch or
executable code.

## What a plan can do

A plan has at most 16 steps. Each step reads the inputs or an earlier step's output
through JSON pointers such as `input#/text` or `classify#/category`.

- **Model steps.** `llm` runs a chat call: an original call, optionally with added
  instructions or a different model. `extract` (GLiNER2) and `choice` (System One) run
  native models. Each path through a plan has at most three model steps.
- **Deterministic operators**, listed below.
- **Chunking.** A model step can run once per chunk of a long input, up to 16 chunks,
  four at a time. Merge operators then combine the results.
- **Control flow.** `branch` chooses a route with a small, bounded condition on
  inputs or earlier results. `merge` joins the routes, and `return` ends the plan.
  Branches only move forward.
- **Fallback.** If the plan allows it, certain failures run the original workflow
  instead, within the same deadline. These include an output that fails the schema, a
  request that doesn't fit the context, an unusable provider answer or a native span
  that can't be grounded. Arbitrary transport errors don't trigger fallback.

Each execution has a timeout (55 s by default, at most 300 s) and a cap on paid calls.
Inputs and intermediate values are limited to 256 KiB each.

### Deterministic operators

| Operator | What it does |
| --- | --- |
| `copy`, `parse_json`, `lookup`, `object`, `map`, `filter` | Move, parse, select and assemble JSON values. |
| `compare` | Equality or less-than comparison. |
| `decimal_sum`, `decimal_add`, `decimal_multiply` | Exact decimal arithmetic, returned as strings. |
| `normalize_text` | Casefolds text and keeps a map back to source positions. |
| `chunk_text` | Splits text into at most 32 chunks by characters or tokens, with overlap. |
| `align_spans` | Finds the exact source offsets of quoted text. Unfound quotes fail or are dropped, as configured. |
| `ground_span_quotes` | Grounds every exact occurrence of each model quote in its context and reports quotes that failed, so a later step can repair them. |
| `apply_span_decisions` | Applies keep, drop or relabel decisions to candidate spans. |
| `reconcile_span_candidates` | Merges span claims from several steps and keeps non-overlapping spans, preferring longer and explicitly accepted ones. |
| `propagate_spans` | Marks other whole-word occurrences of an accepted span value with the same label. It never adds new values. |
| `retrieve_candidates`, `exact_links`, `resolve_links` | Link mentions in text to entries in a supplied catalog. |
| `assemble_records`, `project_records` | Build output records from linked mentions or selected fields. Missing fields are never filled in. |
| `merge_spans`, `merge_records`, `merge_labels` | Combine per-chunk results. |
| `encode_json` | Serialise a value to JSON with a fixed key order and size limits. |

Every operator is bounded in input and output size. Plans can't contain
model-generated code; artifacts that try are rejected.

## Input checks

A call specification can declare rules that its inputs must satisfy. The runtime
checks them before any model call, including before fallback, and rejects
inconsistent data. It never rewrites inputs.

```json
{
  "version": "input-checks-v1",
  "checks": [
    {"id": "grounded", "kind": "spans", "source": "input#/text", "items": "input#/spans"},
    {"id": "declared_length", "kind": "length", "source": "input#/text", "unit": "codepoints", "expected": "input#/text_length"},
    {"id": "candidate_ids", "kind": "unique", "items": "input#/spans", "key": "/id"},
    {"id": "review_ids", "kind": "foreign_key", "items": "input#/reviews", "key": "/candidate_id", "target": "input#/spans", "target_key": "/id"}
  ]
}
```

| Kind | Checks that |
| --- | --- |
| `spans` | Each item's `text` equals the source between its `start` and `end` codepoint offsets. Use `text_field`, `start_field` and `end_field` to rename the fields. |
| `unique` | A key is unique across a collection. |
| `foreign_key` | Every key in one collection appears in another. |
| `compare` | Two scalar fields compare as declared (`eq`, `ne`, `lt`, `le`, `gt`, `ge`). |
| `length` | A collection, string (codepoints) or UTF-8 byte length is within bounds, or equals an `expected` input field. |
| `decimal_total` | The `amount` fields of a collection sum to a `total`, within an optional tolerance, using exact decimal arithmetic. |

A check can have a `when` condition on input fields, which skips it when false. Limits
are 32 checks, 32 KiB of declarations and 1,000 items per collection.

`inspect_inputs(spec, inputs)` returns `{check_id, reason, paths}` records without any
input values. `check_inputs(spec, inputs)` raises `InputCheckError` with those records
in `.failures`.

## Reference workflows

Without a declared workflow, the "original" behavior of a Function is its saved calls,
run in order, returning the last result. If your application also does deterministic
work around those calls, declare it as a `reference_program`: a plan that contains
each saved call exactly once, unchanged, plus the operators and branches your
application applies. Examples are assembling two results into one object or skipping
a call conditionally.

The compiler then compares alternatives with what your application actually returns.
Fallback also runs the whole declared workflow. Reference programs can't add model
calls, change prompts or use native models.

## Compatibility

Each manifest names the minimum runtime version that can read it. The compiler picks
the lowest version that supports the features the plan uses. Each runtime release
accepts an explicit list of reviewed versions. Unknown or future versions are
rejected, because an older reader must never run a plan whose behavior it doesn't
know.

There is no range-based compatibility, because these are development releases
without semantic-versioning promises. Each reader is reviewed to keep older artifacts'
behavior byte-for-byte identical. Upgrading the runtime keeps older artifacts
working.

This release reads artifacts that require any of the versions below:

| Plan uses | Minimum runtime |
| --- | --- |
| Chat model steps, deterministic operators, chunking, control flow | 0.1.1.dev1 |
| Native GLiNER2 or System One steps | 0.1.1.dev3 |
| A declared reference workflow; `apply_span_decisions`, `ground_span_quotes`, `reconcile_span_candidates`, `encode_json` | 0.1.1.dev4 |
| Input checks | 0.1.1.dev5 |
| `propagate_spans`; System One questions with instructions or option descriptions | 0.1.1.dev6 |

The `seldon-compiler` package pins the runtime version it was built with.

### Token counting

Token budgets and token-based chunking use the `o200k_base` vocabulary. The vocabulary
is bundled in the package and hash-checked, so counting never downloads anything or
needs a writable cache. It is an assumed tokenizer for budgeting, not a claim about any
model's real tokenizer. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and
[`provenance.json`](seldon_runtime/data/provenance.json) for its source and license.

## Run a hosted Function locally

This path needs a [Seldon](https://seldon-ai.com) workspace and a Function revision
that Seldon has marked eligible for local execution. It downloads the active revision
of a hosted Function and runs it in your process:

```python
import asyncio, os
from seldon_runtime.runner import Runner


async def main():
    runner = await Runner.load(
        "FUNCTION_UUID", os.environ["SELDON_API_KEY"], fallback="raise", telemetry=False
    )
    try:
        result = await runner({"document": "Ada works at Acme"})
        print(result["output"], result["fallback_used"], result["fallback_reason"])
    finally:
        await runner.aclose()


asyncio.run(main())
```

Your API key authorizes downloads for that workspace only; it gives no management
access.

**What runs where.**
- GLiNER2 extraction steps and deterministic operators run on your machine.
- Other model steps are sent to the fallback route:
  - `fallback="seldon"` (the default) sends them to Seldon's hosted gateway and is
    billed as ordinary hosted usage;
  - `{"endpoint": "...", "api_key": "..."}` sends them to your own OpenAI-compatible
    endpoint;
  - `fallback="raise"` never sends anything to a hosted model. Those steps then fail
    with `provider_unavailable`.

**Verification.** Before installing a revision, `Runner.load` replays the conformance
set Seldon publishes for it. It installs the revision only if at least 95% of outputs
match exactly. `await runner.verify()` re-measures and reports agreement, sample count
and p50/p95 latency. Agreement on that set is not proof of correctness on all inputs.
`allow_unverified=True` skips the check.

**Refresh.**
- Bundles are cached under `~/.cache/seldon` without the API key, and revalidated in
  the background every 15 minutes.
- If Seldon reports the Function deleted, disabled or unauthorized, the runner stops
  serving it.
- If Seldon can't be reached, the cached revision serves until the expiry Seldon set
  for it, normally 24 hours after the last successful check. After that, the fallback
  policy applies.

**Status and reporting.**
- `runner.status()` reads local state without network calls.
- Unless `telemetry=False`, the runner reports counts, latency histograms and status
  to Seldon. Reports never include inputs, outputs or hashes of them, and they are not
  used for billing.

**Errors** raise `LocalExecutionError` with a bounded `.reason`. Examples:
`unauthorized`, `function_not_found`, `local_ineligible_*`, `conformance_failed` and
`bundle_expired`.

Always call `aclose()`, so background tasks stop and pending reports are flushed. The
[Seldon Python SDK](https://github.com/Deep-Insight-Labs/seldon-python) wraps this path
with `seldon function pull`, `verify` and `run` commands.

### Local GLiNER2

The `gliner` extra installs the GLiNER2 library so extraction steps run on your CPU.
Install CPU PyTorch first; on Linux this avoids downloading CUDA packages.

```sh
# Linux
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install 'seldon-runtime[gliner]'
# macOS
python -m pip install torch
python -m pip install 'seldon-runtime[gliner]'
```

With uv on Linux, persist the CPU index:
`uv add torch --index pytorch=https://download.pytorch.org/whl/cpu`, then
`uv add 'seldon-runtime[gliner]'`.

The runtime pins `fastino/gliner2.5-multi-v1` to one Hugging Face revision and checks
the hashes of its files. Weights download from Hugging Face on first use; on a
restricted network, populate the Hugging Face cache in advance. Weights are not in the
wheel, and they keep their own license. Local inference has been tested on macOS
ARM64 and Linux ARM64 CPUs.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, tests and pull requests, and
[docs/releasing.md](docs/releasing.md) for the release process. The changes in each
version are listed in [CHANGELOG.md](CHANGELOG.md).

Report security issues privately as described in [SECURITY.md](SECURITY.md).

## License

Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE). Optional GLiNER2 code
and downloaded weights keep their own licenses. This license covers this repository,
not the separately operated Seldon service.
