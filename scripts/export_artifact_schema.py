"""Generate/check the public schema with the pinned generator, not runtime floors.

From the repository root after installing ``.[schema]``:
``python -m scripts.export_artifact_schema [--check]``.
"""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

from seldon_runtime.artifact import ArtifactManifest

GENERATOR_VERSION = "2.14.4"
DESTINATION = Path(__file__).resolve().parents[1] / "schemas/compiler-artifact-v1.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if the committed schema differs")
    args = parser.parse_args()
    if version("pydantic") != GENERATOR_VERSION:
        parser.error(
            f"schema generation requires pydantic=={GENERATOR_VERSION}; install '.[schema]'"
        )
    generated = json.dumps(ArtifactManifest.model_json_schema(), indent=2) + "\n"
    if args.check:
        if not DESTINATION.is_file() or DESTINATION.read_text() != generated:
            parser.exit(
                1, "Artifact schema differs; run python -m scripts.export_artifact_schema\n"
            )
    else:
        DESTINATION.parent.mkdir(exist_ok=True)
        DESTINATION.write_text(generated)


if __name__ == "__main__":
    main()
