# Contributing to Seldon Runtime

Thanks for helping. Bug reports, documentation fixes and code are all welcome.

## Ways to help

- **Report a bug.** Open an issue with the code you ran, the error code
  (`ArtifactError.code` or `LocalExecutionError.reason`), the runtime version
  (`pip show seldon-runtime`), Python version and OS. Use synthetic data. Never attach
  a real artifact, prompts or keys.
- **Improve the docs.** If the README confused you, a pull request that fixes it is
  welcome.
- **Propose an operator or check kind.** Open an issue first. A new operator changes
  what plans can express, so it needs a new minimum reader version, a
  [compiler](https://github.com/Deep-Insight-Labs/seldon-compiler) change to use it,
  and careful size limits.

Report security issues privately, following [SECURITY.md](SECURITY.md).

## Development setup

You need Python 3.11 or later on Linux or macOS.

```sh
git clone https://github.com/Deep-Insight-Labs/seldon-runtime
cd seldon-runtime
python -m venv .venv && . .venv/bin/activate
python -m pip install -e '.[dev]'
python -m ruff check . && python -m ruff format --check .
python -m pytest -q
```

Default tests replace model weights and HTTP at explicit seams. They make no network
calls, and new tests must not either. Two optional marks need more:

- `pytest -m local_model` runs the pinned GLiNER2 weights. It needs the `gliner`
  extra and a network connection or cached weights.
- `pytest -m slow` builds and installs the distributions in fresh virtual
  environments, which also needs a network connection.

If you change a contract in `contracts.py` or `artifact.py`, regenerate the artifact
schema with its pinned generator. CI checks the result.

```sh
python -m pip install '.[schema]'
python -m scripts.export_artifact_schema
```

## Rules for changes

- **Interpreter imports stay closed.** Modules listed in `runtime_modules.txt` may
  import only the standard library, Pydantic, jsonschema and tiktoken.
  `tests/test_import_closure.py` enforces this.
- **Existing artifacts keep their behavior.** Serialization, digests, token boundaries
  and output policies of existing plans must not change. New behavior gets a new
  identifier, such as a new policy value, operator or plan version, and a new
  minimum reader version. Omitted optional fields must keep their old serialized
  bytes.
- **Everything is bounded.** Operators, inputs and outputs have explicit size limits.
- **Errors are bounded codes.** Exceptions must not carry inputs, outputs, credentials
  or file paths.
- **No executable code in plans.**

## Pull requests

- Keep each pull request to one change, and explain why it is needed. For a bug fix,
  name the root cause.
- Add tests that fail without your change.
- Update the README for user-visible changes, and add an entry under
  `## Unreleased` in [CHANGELOG.md](CHANGELOG.md).
- CI must pass on every supported Python and Pydantic version in the matrix.
- Sign off each commit (`git commit -s`) to certify the
  [Developer Certificate of Origin](https://developercertificate.org/).

## License

By contributing, you agree that your contributions are licensed under the
[Apache License 2.0](LICENSE).

Everyone taking part is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).
