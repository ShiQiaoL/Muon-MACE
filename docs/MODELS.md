# Model storage and availability

Checkpoints belong in a Hugging Face **model** repository, not this GitHub
repository or the companion Hugging Face dataset.

No trained paper checkpoint is uploaded with code release 0.2.0. The local
reference weights inspected for this release are third-party foundation models,
not models trained for the paper. The CPU tutorial generates a software-test
model locally; it is not a paper artifact.

Publishing a paper model requires the accepted final checkpoint, SHA-256,
architecture and configuration, dataset/selection identity, seed, held-out
metrics, license and a model card. The unresolved teacher identity cannot
be recovered by relabelling a reference model.

Obtain third-party MACE-OFF weights from their original provider under their
model license. The code/dataset MIT licenses do not supersede those terms.
