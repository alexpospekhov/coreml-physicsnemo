# Legacy v0.1 Preview Metadata

The directories under `aerodynamics/` and `climate/` retain historical Git LFS pointer metadata and upstream NVIDIA license notices from the October 2026 v0.1 Core ML preview (referenced by `Docs/PHYSICSNEMO_APPLE_COVERAGE.json` and `Tools/stage_hf_dataset.py`).

Production weights for v0.2+ are the verified Apple Core AI 1.0 GA `.aimodel` bundles documented in [Docs/Compatibility/coreai-weight-inventory.json](../Docs/Compatibility/coreai-weight-inventory.json), resolving the legacy v0.1 FourCastNet FP16 spectral-window defect and adding full paired PyTorch verification across all 26 checkpoints.
