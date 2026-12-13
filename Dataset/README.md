---
pretty_name: PhysicsNeMo on Apple Silicon — weights and validation artifacts
license: other
license_name: per-artifact-terms
license_link: NOTICES.md
tags:
- physicsnemo
- apple-silicon
- scientific-machine-learning
configs:
- config_name: artifacts
  data_files:
  - split: train
    path: artifacts.jsonl
---

# PhysicsNeMo on Apple Silicon

This dataset distributes converted weights, reference inputs and numerical evidence for the native Apple port of NVIDIA PhysicsNeMo 2.1.1. The Hub viewer exposes the artifact inventory. Its single table split indexes downloadable files; the scientific training and evaluation splits are recorded in the corresponding experiments.

| Path | Contents |
|---|---|
| `weights/fourcastnet/` | Trained FourCastNet v1, Swift safetensors and corrected FP16 Core ML package, with the 26-channel normalization |
| `weights/corrdiff/` | Corrected COSMO-REA6 Core ML denoiser with local attention. See the independent checkpoint comparison in results/CORRDIFF_CHECKPOINT.json. |
| `controls/DenseONNX/` | Four Swift checkpoints after one Adam update with their validated opset-15 inference exports. |
| `weights/modafno/` | NGC 73-channel temporal interpolator converted for Swift, with its normalization |
| `transolver/` | FP16 Surface and Volume models, normalization and two small DrivAerML cases, ready for the Swift manifest loader |
| `controls/` | Numerical training fixtures and regression checkpoints. Each group identifies its generation or upstream source. |
| `results/` | Measured CFD and weather comparisons, with source and experiment metadata |
| `external-weights.json` | Additional immutable references and local conversion recipes |
| `licenses/` | Licence texts and source notices |

Download this repository using `snapshot_download(repo_id=YOUR_DATASET_ID, repo_type="dataset", revision=RELEASE_COMMIT)`. From the snapshot root run `python3 verify.py` to check the indexed files. Each inventory row records the file type, size, SHA-256, source, revision and terms. The SDK source revision is in `release.json`. For example, with the matching Swift CLI installed, run `physicsnemo-run --manifest transolver/manifest.json --case run_197 --domain surface --vtk run_197.vtk`.

Measurements characterize their documented cases and configurations. The corrected FourCastNet graph uses the Fourier window of the original NVIDIA v1 checkpoint. The archive includes the results for the older public preview for comparison. [Per-artifact terms and changes](NOTICES.md)
