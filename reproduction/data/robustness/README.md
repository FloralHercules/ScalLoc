# Frozen robustness manifest

`manifest_12.json` preserves all 12 sequence selections, telemetry hashes, 18 conditions, perturbation bearings/signs, seed and selection provenance from the completed run. Only the original machine-specific `dataset_root` field was removed. Supply resource paths through `reproduction/runtime/config.example.json`.

The change of serialization and removal of that field changes the file's SHA256. Original and public hashes are recorded in `../../runtime/provenance.json`. New runs and their aggregation use this public manifest consistently. Do not edit historical completion identities to make an old run appear compatible; auditing historical raw outputs requires their original manifest supplied externally.

Each condition covers 12 trajectories and 1,663 frames, and the full grid has 216 runs. These trajectories are a stratified robustness subset, not a tuning set or a geographically independent validation set. The parent 24-sequence selection is provenance, not an instruction to rerun an obsolete experiment.
