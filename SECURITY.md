# Security policy

Report suspected vulnerabilities privately to **security@seldon-ai.com**. Include the
runtime version, the affected boundary (artifact reader, plan execution, native
adapters, hosted `Runner`), and a minimal reproduction using synthetic data. Do not
open a public issue containing credentials, customer data or an unpatched exploit.
Never include live API keys or a real artifact containing customer prompts.

This project is a preview. Security fixes target the latest release; there is no
support window for older previews.

The runtime executes plans with your process's permissions. It treats artifacts,
bundles and model responses as untrusted input: their sizes are bounded, their
structure is validated, and no executable code is accepted. Artifact digests detect
changes; they do not authenticate the producer. Run only artifacts from a producer
you trust. On the standalone artifact path, your transport is responsible for TLS,
credentials and response limits.
