# Changelog

## Unreleased — standalone compiler artifact reader, 2026-11-30

- Add a separate `compiler-artifact-v1` reader for a bounded, inline JSON manifest
  and caller-owned asynchronous model bindings. Validate hashes, explicit semantic
  versions, plan/spec compatibility, model capabilities and context/output bounds
  before dispatch; no endpoint or credential is loaded from an artifact.
- Preserve the hosted `Runner`, bundle eligibility, authorization, expiry and
  refresh behavior. Standalone artifacts have no control-plane or telemetry calls.
- Reject research code, native protocols not yet supported by this handoff, external
  file references, symlinks, oversized manifests and secret-bearing configuration
  fields. Hashes establish integrity relative to a manifest, not publisher trust;
  prompts and specs remain potentially sensitive customer data.
- This is a reader implementation awaiting integration with the compiler exporter.
  No package has been published, no live model qualified, and no new serving
  capability has been enabled in hosted Seldon.

## 0.1.1.dev1 — unreleased, 2026-11-27

- Add `optimizer-correctness-v8` execution readers without changing historical
  plan or spec digests.
- Add the explicit `chunk_text.token_boundary: "utf8-v2"` contract. Individual
  tokenizer tokens can contain incomplete UTF-8 characters; decoding those tokens
  independently previously counted the remaining document as one token. New
  marked chunks keep complete source characters, full coverage and the actual
  requested token budget. Unmarked chunks retain historical boundaries.
- Add `context_measured_v3`: native Fastino GLiNER extraction reserves its
  inherited output allowance for accounting and response bounds without subtracting
  it from the encoder input window. The actual provider input is still checked;
  other protocols retain their existing context rules. Older policy values do
  not change. The provider's encoder input contract is documented at
  <https://docs.fastino.ai/inference/chat-completions>.
- This source revision is not a publication or production rollout. It requires
  compatible hosted readers before new marked runs are created.
