# Seldon Runtime

`seldon-runtime` is the standalone Python interpreter and local execution client
for eligible Seldon Functions. The package name is **`seldon-runtime`**, and the
Python import is `seldon_runtime`. This project is separate from SeldonIO.

A single generic runtime executes authorized Function bundles on your hardware.
Compile with the public [Seldon Compiler](https://github.com/Deep-Insight-Labs/seldon-compiler)
or use a private Seldon deployment. The runtime contains no
optimizer, billing service, dashboard or server infrastructure. Its first local
model adapter uses pinned GLiNER2 open weights for extraction and classification.

The current preview, [`0.1.1.dev4`](https://pypi.org/project/seldon-runtime/0.1.1.dev4/),
is available on PyPI. Hosted bundle execution requires a Seldon deployment with
bundle delivery enabled for your workspace. The separate standalone artifact reader
uses caller-supplied model bindings without a Seldon service. The public compiler
CLI can compile Functions, produce comparison reports and explicitly export
selected artifacts today; it requires no platform account. This standalone path is separate from hosted Runner bundle
eligibility and fallback.

The source checkout targets **0.1.1.dev5 (unreleased)**, adding shared declarative
input consistency checks. Install this checkout with `python -m pip install .` to
use that capability. Published dev4 supports declared reference workflows and
standalone native bindings; it rejects sources declaring input checks.

## Install

Python 3.11 or later is required. The base interpreter uses Pydantic, jsonschema
and tiktoken. Local GLiNER inference additionally needs PyTorch and the model extra.
The commands below pin the published preview.

On Linux, install CPU PyTorch explicitly to avoid downloading CUDA dependencies:

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install 'seldon-runtime[gliner]==0.1.1.dev4'
```

On macOS:

```sh
python -m pip install torch
python -m pip install 'seldon-runtime[gliner]==0.1.1.dev4'
```

In a uv environment, use `uv pip install` for the same commands. In a Linux uv
project, persist the dedicated torch index:

```sh
uv add torch --index pytorch=https://download.pytorch.org/whl/cpu
uv add 'seldon-runtime[gliner]==0.1.1.dev4'
```

Optional GLiNER model weights and their tokenizer files download on first use.
Cache the pinned snapshot in advance for restricted networks; these model assets
are not bundled in the wheel.

Since `0.1.1.dev2`, the wheel and source distribution include the fixed `o200k_base`
vocabulary used for Seldon token budgets and chunking. The runtime verifies its hash and constructs
the encoding directly; it never downloads or repairs missing/corrupt tokenizer
data. No network or writable cache is required for these operations. Optional
GLiNER weights and their own tokenizer files still require advance preparation.
See [third-party notices](THIRD_PARTY_NOTICES.md) and
[asset provenance](seldon_runtime/data/provenance.json) for sources and license basis.
Older dev1 installations still require a prepared tiktoken BPE cache.

## Run a Function locally

Only activated, locally eligible v3/v4 revisions can be loaded. Hosted-only models,
reference-bound Functions and v5 plans are ineligible. Authorization uses your
workspace API key; it does not grant management access.

```python
import asyncio
import os

from seldon_runtime.runner import Runner


async def main():
    runner = await Runner.load(
        "FUNCTION_UUID",
        os.environ["SELDON_API_KEY"],
        fallback="raise",
        telemetry=False,
    )
    try:
        result = await runner({"document": "Ada works at Acme"})
        print(result["output"])
        print(runner.status())
    finally:
        await runner.aclose()


asyncio.run(main())
```

Use the input names from your Function contract. Each result also reports
`fallback_used` and `fallback_reason`. `LocalExecutionError.reason` is a bounded
machine-readable code; errors do not expose credentials or internal paths.

`fallback="raise"` prevents hosted inference fallback. `fallback="seldon"` sends
failed calls to Seldon and incurs ordinary hosted usage charges. An explicit
`{"endpoint": "...", "api_key": "..."}` uses your own OpenAI-compatible endpoint.
A failed initial verification raises before installing the bundle.

The [Seldon Python SDK](https://github.com/Deep-Insight-Labs/seldon-python) provides
optional typed declarations and `seldon function pull`, `verify` and `run` commands
using this runtime. It is not required for direct `Runner` use.

## Verification and refresh

`Runner.load()` checks at least 95% exact agreement against the revision's held-out
conformance set before installing a new revision/model/runtime combination.
`await runner.verify()` reruns up to 200 local inputs and reports agreement,
sample count and p50/p95 latency. This measures agreement on that set, not business
correctness or coverage of all inputs. `allow_unverified=True` explicitly skips
verification and is not parity evidence.

Bundles are cached without API keys, revalidated at load and every 15 minutes on
a long-lived event loop. A failed refresh keeps the last validated revision for
at most 24 hours from its last successful check; expiry applies your fallback
policy. A disabled, deleted or unauthorized Function stops serving when observed.
Short-lived loops may not finish background refresh, so the 24-hour expiry is the
upper bound. Local execution still needs these control-plane calls.

`runner.status()` reads current local state without network or inference. Optional
reporting sends bounded counts, latency histograms and status outside inference;
it never sends inputs, outputs or payload hashes. `telemetry=False` disables both
usage and status reporting. Reports are best effort and are not billing authority.
Always close the runner to stop background tasks and attempt a bounded flush.

## Declarative input checks (dev5 preview)

Optional `FunctionSpec.input_checks` declares bounded invariants on customer inputs.
The versioned checks reject inconsistent data before any provider call, including
conditional execution and fallback. They never rewrite inputs. Omission preserves
the previous source serialization and digest.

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

Supported kinds are `spans`, `unique`, `foreign_key`, `compare`, `length` and
`decimal_total`. Collection keys/amounts use relative JSON pointers; other paths
are `input#` references. Spans use exact source text and codepoint offsets, with
optional `text_field`, `start_field` and `end_field` aliases. `compare` compares
compatible scalar fields with `eq/ne/lt/le/gt/ge`. `length` supports collection
items, string codepoints or UTF-8 bytes, bounds and an optional integer `expected`
input field. `decimal_total` compares the sum of `amount` fields in `items` with
`total`, using finite bounded Decimal arithmetic and an optional string tolerance.
These declarations come from the task owner; the runtime does not infer every
application precondition.

At most 32 uniquely named checks, 32 KiB of declarations and 1,000 items per
collection check are allowed.
An optional `when` uses the existing bounded `Predicate` restricted to input
references; a false guard does not require its optional fields. Missing/type-invalid
guards fail. `seldon_runtime.input_checks.inspect_inputs(spec, inputs)` returns
content-free `{check_id, reason, paths}` diagnostics. `check_inputs` raises
`InputCheckError("invalid_function_inputs")` with those records in `.failures`.
Schema failures use `$schema`; no input values appear in exception representations.
`executor.validate_inputs` delegates to this same validator. Local artifacts retain
their existing opaque execution-error boundary and make no provider call on invalid
inputs. No arbitrary code, predicates over model outputs or silent correction is
supported.

## Development

### Standalone compiler artifacts (preview)

The separate compiler-artifact reader executes locally compiled user-owned plans.
It does not use `Runner.load`, hosted Function IDs, a Seldon API key, refresh or
telemetry. The public compiler CLI produces these artifacts. The existing
hosted-bundle instructions above remain unchanged.

An export directory contains one `manifest.json`, at most 2 MiB. Plan and spec are
inline; no file paths, URLs, credentials or executable Python are supported. The
generated [JSON schema](schemas/compiler-artifact-v1.json) defines the envelope.
Schema generation uses a separately pinned development dependency because supported
Pydantic versions emit different schema descriptions. Runtime compatibility remains
`pydantic>=2.2`; all supported versions run the semantic reader tests. Regenerate in
a development environment with `python -m pip install '.[schema]'` followed by
`python -m scripts.export_artifact_schema`. CI checks the committed schema using
that generator's `--check` mode, independently of the runtime compatibility matrix.

The manifest freezes the compiler version and an explicit runtime version. New
exports with input checks require runtime `0.1.1.dev5`; sources without checks can
retain the reviewed dev4 minimum. Its reader accepts the reviewed set
`0.1.1.dev1`, `0.1.1.dev2`, `0.1.1.dev3`, `0.1.1.dev4` and `0.1.1.dev5`; original manifests retain
their pin and hashes. Native artifacts require dev3 or later; older runtime contracts
remain chat/deterministic-only. dev0 and future versions are rejected until explicitly
reviewed; there is no version-prefix or range-based compatibility inference.
The manifest also freezes the optimizer contract (v1–v8), evaluation semantics,
instruction envelope, conditional
permission, plan/spec hashes, model requirements and a small evidence summary.
`manifest_digest` is the canonical runtime `digest` of all raw manifest fields
except `manifest_digest`. Plan/spec digests use their validated model `.digest`.
Omitted/default fields therefore follow the existing runtime serialization contract.

Supply endpoint configuration and credentials through your own transport, never
through the artifact. For example, given an independently configured asynchronous
`customer_provider(payload)` that returns decoded JSON output:

```python
from seldon_runtime.artifact import ModelRequirements, RuntimeBinding, load_artifact

artifact = load_artifact("./selected-pipeline")
configured_model = ModelRequirements(
    protocol="openai-chat-completions",
    capabilities=("chat", "structured_output"),
    context_length=8192,
    max_output_tokens=256,
    revision="deployment-1",
)
bindings = {"custom": RuntimeBinding(configured_model, customer_provider)}
result = await artifact.run({"text": "customer input"}, bindings=bindings, timeout=55)
```

The binding keys must exactly cover the models used by the plan and its explicit
reference fallback. Configure capabilities and revision from your actual endpoint;
copying them from an untrusted artifact does not qualify a model. Protocol/revision
and output ceiling must match, capabilities must cover the requirements, and context
must be at least the declared size. The reader applies the frozen output/context
policy before invoking a provider; your transport still owns TLS, credential origin
binding, response-size limits and protocol decoding. Known transport failures use
`ProviderError`; untyped failures stop without automatic fallback or retry.

The source dev4 handoff supports OpenAI-compatible chat, native `choice`/`extract`
and deterministic operators, including versioned chunking/conditional graphs.
Native bindings declare `protocol="system_one"` with `capabilities=("choice",)` or
`protocol="fastino_gliner"` with `capabilities=("extract",)`, a nonempty `upstream_model`
and `revision`, and explicit `native_modes`. Supported modes are `legacy`/`pairs`
for System One and `legacy`/`spans`/`records` for GLiNER. System One also declares
`native_answers` (`choice`, `boolean`, `noul`, `score`) and `native_max_levels` (2–10).
`native_profile` carries only the host's reviewed wire-shape options under `host`;
it cannot carry endpoints or credentials. These identities must match the caller's
binding; unsupported operations and modes fail before provider dispatch.

The runtime supplies `native_adapter.native_request(model, payload)` and
`normalize_native(model, payload, raw)` for transports. The binding still returns
normalized output and owns its HTTP or local-model execution; the artifact never
downloads model weights or contacts an endpoint on its own. Context fitting uses
the native wire body and the frozen output policy, including GLiNER encoder rules.
Research `generated_kernel` steps remain explicitly rejected. A model
revision is an operator-supplied identity, not proof of immutable upstream weights.
Artifacts may contain sensitive prompts/spec text. Digest checks detect corruption,
not malicious replacement of both the content and its digest; trust the producer
separately. Linux/macOS filesystem APIs are used; Windows is not qualified.

The standalone fixture in `tests/fixtures/compiler-artifact` is generated from the
runtime test factory. Installed wheel/sdist probes
exercise its nonconstant execution through the real interpreter with a deterministic
provider callback. They do not qualify a live model, compiler selection quality or
the complete compiler-to-runtime lifecycle.

### Interpreter development

The published `0.1.1.dev1` readers support `optimizer-correctness-v8`.
New `chunk_text` steps may freeze `token_boundary: "utf8-v2"` with `unit: "tokens"`;
this counts tokenizer tokens without splitting UTF-8 characters. Steps without
the marker keep their historical chunk boundaries. The kernel still enforces its
32-chunk cap, and hosted plans may set a lower fan-out cap.

`context_measured_v3` treats native Fastino GLiNER extraction as an encoder input
window. Its inherited LLM output allowance still bounds financial reservations,
response sizing and admission tokens; it no longer consumes encoder input context.
Other native protocols retain `context_measured_v2` context rules. These policies
are frozen identities: existing bundles and requests keep their saved behavior.
See [the changelog](CHANGELOG.md). Upgrade readers before creating these new
contracts; an old runtime must not serve a new marked plan or policy.

```sh
python -m pip install -e '.[dev]'
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
python -m build
python -m twine check dist/*
python scripts/verify_artifacts.py dist/*
```

Default tests replace model weights and HTTP at explicit runtime seams. They
exercise execution, output normalization, authorization refusals, conformance,
refresh, cache handling, fallback and reporting. Synthetic frozen plan/spec
fixtures check serialization and digest stability. No private repository or
server package is required. Run `pytest -m local_model` only after installing the
GLiNER extra; it downloads or reuses the pinned model weights.

`tests/installed_local_probe.py` verifies a real installed GLiNER runtime in a
server-free environment. Base-wheel installation alone does not qualify native
model dependencies or performance. Existing model probes cover macOS ARM64 and
Linux ARM64 CPU; other hardware and Windows are not claimed as qualified.

## Releases

The publishing workflow is `.github/workflows/runtime-publish.yml` in
`Deep-Insight-Labs/seldon-runtime`. Trusted publishers are configured for project
`seldon-runtime` on TestPyPI with environment `testpypi` and PyPI with environment
`pypi`. A `runtime-v<version>` tag must match `pyproject.toml` and `__version__`.
The tagged commit must already be on `main`; the workflow refuses other tags.

Publication is disabled unless `SELDON_RUNTIME_TESTPYPI_PUBLISH_ENABLED` and
`SELDON_RUNTIME_PUBLISH_ENABLED` are enabled separately. The workflow checks the
standalone project, builds wheel and sdist, publishes to TestPyPI, downloads and
installs that exact wheel with normal dependencies from PyPI, then publishes the
original checked artifacts to PyPI. A manual branch dispatch only builds artifacts.
No stored registry token is required. Registry versions are immutable.

## License

Apache-2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE). Optional GLiNER2 code and
downloaded weights retain their own upstream licenses. The release is scoped to
this repository; it does not license the separately operated Seldon service.

## Declared reference workflows

An optional `FunctionSpec.reference_program` supplies the existing workflow as a
bounded `Plan`. Use it when the reference performs deterministic processing or
conditional execution around its saved LLM calls. Without it, reference execution
remains the ordered saved calls and returns the last result. Omitted or null programs
preserve existing source serialization and digests.

Each saved call must appear exactly once statically, with its original call ID,
model and request; branches may skip a call at execution time. The program may use
the existing deterministic operators and forward-only branch/merge/return nodes,
within the existing step limits. Generated kernels, native model steps, added paid
calls, altered prompts/configuration and reference fallback are rejected. Input and
intermediate JSON pointers are validated using the existing program/schema rules.

For example, two saved calls can finish with an `object` step whose `inputs` are
`["validate#", "augment#"]` and whose `config` is
`{"fields": ["validation", "augmentation"]}`. This returns both results without
another model request. A downstream deterministic operator can instead produce the
final domain output. The final value must satisfy the Function's output schema.

The compiler's direct substitutions preserve this exact graph and replace only
LLM models. Explicit failure fallback executes the complete declared reference,
including its original branching and output processing. Both selected and reference
graphs must satisfy frozen conditional/chunking permissions before execution.
Artifacts containing `reference_program` require runtime dev4; older readers fail
closed rather than discard workflow behavior. Existing dev1/dev2 chat and dev3
native artifacts remain readable with their original version pins and hashes.

The v7 component registry additionally exposes bounded `apply_span_decisions`,
`ground_span_quotes`, `reconcile_span_candidates`, and `encode_json` kernels.
Span decisions operate on authoritative source coordinates. Quotation grounding
retains every exact contextual occurrence and exposes failures for conditional
repair; raw model responses cannot supply trusted provenance. Reconcile all
stage claims together before resolving overlaps. Missing configured response
collections default to empty; explicit nulls and invalid types fail.
`encode_json` emits standard JSON spacing, supports explicit field order, and
bounds depth, node count, collection sizes and UTF-8 output bytes. These kernels
require the dev4 artifact reader and are hidden from historical compiler registries.

## Native-model kernels (dev6 preview, experiment branch)

`propagate_spans` re-marks every other whole-token occurrence of accepted span
values under the same label (`parts: true` also propagates capitalised name tokens).
System One questions may carry `instructions` and option `descriptions`; Jev reads
both. Plans using either feature require the dev6 artifact reader. Neither infers
values: propagation only re-marks exact text already accepted under that label.
