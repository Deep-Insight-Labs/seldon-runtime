# Changelog
## Unreleased
- The DCO check exempts bot accounts such as Dependabot, which sign off with a
  different email from their commit email.
## 0.1.1.dev7 — 2026-12-23
Documentation and repository release; plan execution is unchanged.
- The reader accepts `0.1.1.dev7` as a reviewed version alongside dev1–dev6, with the
  same feature permissions as dev6. No new artifact feature requires dev7, so
  compilers keep pinning the lowest version that covers their features. The
  regenerated schema lists the new version.
- `RUNTIME_VERSION` follows the package version. A compiler that adopts this runtime
  and exports span-propagation or described System One plans will pin those to
  dev7, not dev6; the released compiler still pins runtime dev6.
- CI also tests Python 3.12 (#8, from @Eljees).
- Pull requests run a DCO check: every commit needs a `Signed-off-by` trailer
  matching its author (`git commit -s`), as `CONTRIBUTING.md` asks.
- Workflows reference every third-party action by full commit SHA, with the
  version as a trailing comment, instead of a movable tag or branch such as `@v4`
  or `@release/v1`. A moved or compromised tag can no longer change the code that
  runs in CI or publishes to PyPI. `.github/dependabot.yml` opens one grouped
  monthly pull request to update the pins.
- `.gitignore` also excludes `.env` files, `*.pem` and `*.key` files and local
  `.seldon/` state, matching `seldon-compiler`. Package behavior is unchanged.
- Rewrite the README for new users. Running a compiled plan, with no account, now
  comes first. It also covers:
  - how bindings are checked;
  - every deterministic operator;
  - what GLiNER2 and System One are and who makes them;
  - compatibility as one concept with a feature table, instead of per-release notes.
- The hosted `Runner` section now states its defaults. They are `fallback="seldon"`
  (billed hosted fallback) and `telemetry=True`, and non-GLiNER model steps always
  use the fallback route.
- Move release steps to `docs/releasing.md`. Add `CONTRIBUTING.md`, `SECURITY.md`,
  `CODE_OF_CONDUCT.md`, issue templates and a pull request template.
- Correct this changelog: 0.1.1.dev3 was published on 2026-12-04, and the dev6
  entry no longer cites an internal spike name. No package behavior changes.
## 0.1.1.dev6 — 2026-12-21
- Add the `propagate_spans(text, spans)` operator, config `{labels?, parts?}`. It
  adds every other whole-token, case-sensitive occurrence of each accepted span
  value under the same label; with `parts`, also each capitalised name token of
  at least two letters. Output reuses `normalize_spans` (identities, original
  codepoint offsets, 32-span cap). Motivation: a hosted PII extraction Function
  missed bare first names repeated after a full name; hand-built propagation took
  synthetic PII coverage from 88.1% to 99.3% in an internal evaluation.
- Add optional described System One questions: `instructions` on any question
  type and `descriptions` covering exactly the choice options (or `true`/`false`
  for boolean and noul). Questions without them keep their exact wire bytes.
- Artifacts that use either feature require reader dev6; dev1–dev5 artifacts keep
  their pins and permissions, including dev5 input checks. Regenerate the schema.
- Refuse an empty or spaces-only GLiNER spans/records source with
  `invalid_primitive_source` before dispatch. Hosted Fastino answers HTTP 400 to
  it (recorded 2026-12-08; text containing newlines or tabs is accepted and still
  sent). A dispatched 400 left a local compiler with an attempt it could not
  settle, stopping the run; the refusal lets the step fall back instead. No
  artifact, plan or wire contract changes, so no new reader version is needed.
- Release tags must be on `main`: `runtime-publish.yml` refuses a tag whose
  commit `main` does not contain. dev4 and dev5 were published from
  `feature/offline-tokenizer-assets` before that branch merged to `main`.

## 0.1.1.dev5 — 2026-12-06

- Add optional versioned `FunctionSpec.input_checks` for source-grounded spans,
  unique keys, foreign-key membership, field comparisons, declared lengths and
  bounded Decimal totals. Input-only guards preserve conditional optional fields.
- Validate schema and invariants through one shared checker before any provider
  execution or fallback. Content-free diagnostics identify check IDs and declared
  paths; inconsistent inputs are rejected without normalization or correction.
- Preserve absent-field source bytes/digests. Checked artifacts require dev5;
  historical dev1–dev4 artifacts retain their original permissions and pins.
  Existing dev4 reference workflows and span kernels remain readable.
- Reuse strict source-grounding validation and regenerate the artifact schema with
  the pinned generator. This change does not publish, deploy or qualify providers.

## 0.1.1.dev4 — 2026-12-05

- Add optional data-only `FunctionSpec.reference_program` for existing multi-call
  workflows with deterministic final processing and bounded conditional execution.
  A single central reference-plan constructor preserves the complete graph for
  compiler reference/direct candidates and runtime failure fallback; previously
  each path rebuilt bare LLM steps and lost application output assembly.
- Preserve exact saved requests and existing step/call limits. Reject altered
  prompts, extra paid calls, native/generated reference steps and recursive fallback.
  Apply frozen graph permissions to the reference even when the selected plan is simple.
- Require a dev4 artifact reader when the new field is present; retain old source
  digests and dev1/dev2 chat/dev3 native artifact compatibility. Regenerate the schema.
- Add dependency, pointer, conditional skip, fallback and installed-artifact probes.
  This change does not publish a package or qualify a live provider.

- Add source-grounded span decisions, contextual quotation grounding, combined
  overlap reconciliation and bounded ordered JSON serialization for complete
  reference workflows. Raw response quotation metadata cannot grant trusted
  provenance. Historical runtime versions cannot claim support for these kernels.

## 0.1.1.dev3 — published 2026-12-04

- Accept native System One `choice` and Fastino GLiNER `extract` plans in standalone
  compiler artifacts. The old artifact boundary rejected these operations even
  though the interpreter already executed them for hosted bundles.
- Freeze native protocol, upstream model/revision, modes, answer types and host
  wire profile in artifact requirements; validate them against both plan operations
  and caller bindings before dispatch. Reuse GLiNER normalization and the extracted
  System One wire implementation; generated kernels remain unsupported.
- Require dev3 for native manifests while keeping original dev1/dev2 chat artifacts
  readable without mutation. Regenerate the public artifact schema.
- Add nonconstant classification and grounded-span artifact execution tests with
  deterministic provider callbacks, and rejection coverage for mode/identity/profile
  mismatches. This does not qualify live providers, publish a release or change hosted
  bundle eligibility/refresh behavior.

## 0.1.1.dev2 — published 2026-11-30

Published revision `5d30a44` through [Runtime Publish](https://github.com/Deep-Insight-Labs/seldon-runtime/actions/runs/46427361111):
all three Linux compatibility jobs, artifact build, installed-TestPyPI probe and
PyPI publication succeeded. This release does not deploy hosted Seldon or publish
the standalone compiler.

Local qualification passed 213 runtime tests with current dependencies and again
with Python 3.11, Pydantic 2.2.0 and tiktoken 0.7.0. Linux containers with networking
disabled passed 213 runtime tests and 205 staged compiler tests. The compiler
check used a candidate runtime dependency override; it establishes consumer
compatibility, not installation or publication of a compiler release. No new
live-model qualification or production deployment is claimed.

- Bundle the immutable o200k_base rank data and construct its encoding locally.
  Token budgets and both historical/UTF-8 chunk boundaries previously depended on
  tiktoken downloading a rank file on first use; a warm developer cache concealed
  failures in isolated installations. No runtime download, ambient cache, or writable
  tokenizer directory is now needed. The rank hash, regex, special tokens and all
  existing token estimation policies remain unchanged.
- Record upstream code licenses, asset provenance and the lack of a separately
  stated Azure asset license in THIRD_PARTY_NOTICES.md. Corrupt or missing packaged
  tokenizer data fails closed; it never triggers a replacement download.
- Pin newly exported standalone manifests to runtime `0.1.1.dev2`. The reader
  explicitly accepts both `0.1.1.dev1` and `0.1.1.dev2`: dev2 changes tokenizer
  delivery, preserving dev1 token and plan semantics. Original dev1 manifests
  remain immutable and executable without rewriting hashes. dev0 and unreviewed
  future versions remain rejected; compatibility is not inferred from a range.
- Add frozen pre-change token/chunk vectors and cold-cache, network-denied
  subprocess checks. Release wheel/sdist probes now forbid socket/DNS calls and
  supply empty cache directories. Optional model weights remain separately prepared.

## 0.1.1.dev1 — published 2026-11-30

Published through [Runtime Publish](https://github.com/Deep-Insight-Labs/seldon-runtime/actions/runs/46391393622)
after Linux compatibility checks, wheel/sdist verification and an installed-TestPyPI
probe. PyPI artifact hashes match the CI build. This release does not deploy hosted
Seldon or complete the compiler exporter.

### Standalone compiler artifact reader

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
  No live model has been qualified and no new serving capability has been enabled
  in hosted Seldon.

### Correctness contracts — implemented 2026-11-27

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
- Hosted rollout requires compatible readers before new marked runs are created.
