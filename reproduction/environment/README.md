# Recorded environment

`remote_packages_20261213.json` is a `pip list --format=json` snapshot of the
existing environment used by the recorded revision/periodic runner. It was
captured during source retrieval on 2026-12-13, after the experiments. It is
evidence of the environment found at packaging time, not a claim that all
packages were unchanged since every original experiment or a portable lockfile.

The snapshot includes Torch 2.8.0+cu128, torchvision 0.23.0+cu128, NumPy 1.26.4,
SciPy 1.13.1, Kornia 0.6.11 and rasterio 1.4.3. Native SLAM implementations may
need different environments and compiled extensions; use the baseline guide.

For CPU tables/plots, use `../requirements-analysis.txt`. Install a compatible
Torch/torchvision pair separately for inference, then the repository's
`requirements.txt`. Preserve the supplied weight hashes. Record the actual
Python, Torch/CUDA, GPU, source commit and full command in any new experiment.

No GPU was exposed by the remote instance during this packaging task. The
release's verification records distinguish CPU checks from previously recorded
GPU outputs. No GPU inference rerun is claimed for this packaging date.
