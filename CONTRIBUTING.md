# Contributing

Use Python 3.11 and the pinned CPU requirements for the regression suite.
Install the project, then run pytest. The integration tests perform real
two-stage training, checkpoint restart, CLI evaluation and ASE force checks
on generated Lennard-Jones H2 data. They do not download paper data or models.

Changes to optimizer grouping, loss, selector quotas or seed handling require
the relevant regression tests. Verify five paper selections against the
versioned Hugging Face data when changing the selection package.

Keep scientific values and historical model behavior unchanged unless a
separate scientific change is explicitly intended. Describe differences from
upstream MACE in docs/UPSTREAM.md. Do not commit server paths, credentials,
private logs, generated data, plots, checkpoints or model weights.

GitHub is for source, configuration and documentation. Dataset releases belong
on Hugging Face datasets; accepted trained checkpoints belong in a separate
Hugging Face model repository with a model card, license, metrics and hashes.
