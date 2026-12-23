# Releasing

This guide is for maintainers.

1. Update the version in `pyproject.toml` and `seldon_runtime/__init__.py`
   (`__version__`), and add a `CHANGELOG.md` entry.
2. If the release adds a feature that older readers can't execute, add the new version
   to the artifact reader's accepted list, and to the minimum-version rule for that
   feature. Regenerate the artifact schema:
   `python -m pip install '.[schema]'`, then `python -m scripts.export_artifact_schema`.
3. Merge to `main` through a pull request with passing CI.
4. Tag the merged commit as `runtime-v<version>` and push the tag.

The tag runs `.github/workflows/runtime-publish.yml`. The workflow:

- refuses a tag that doesn't match `pyproject.toml` and `__version__`, or whose
  commit isn't on `main`;
- runs the runtime checks;
- builds the wheel and sdist;
- publishes them to TestPyPI;
- installs that exact wheel with its normal dependencies from PyPI;
- publishes the same files to PyPI.

Two repository variables gate publication separately: TestPyPI upload needs
`SELDON_RUNTIME_TESTPYPI_PUBLISH_ENABLED`, and PyPI upload needs
`SELDON_RUNTIME_PUBLISH_ENABLED`. A manual dispatch from a branch only builds the
artifacts.

Uploads use trusted publishers for project `seldon-runtime`, bound to the `testpypi`
and `pypi` environments. No registry token is stored. Published versions are
immutable, so a mistake needs a new version.

After a runtime release, `seldon-compiler` can move its exact runtime pin to it.
