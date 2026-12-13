# Contributing

Contributions that add Apple Silicon PhysicsNeMo models, improve Metal 4 or MLX throughput, or extend numerical verification suites are welcome.

## Standards for Model Ports and Benchmarks

1. **Upstream license compliance:** Every converted package must preserve its upstream NVIDIA license verbatim (`Apache-2.0`, `OpenMDW-1.1`, `NVIDIA Open Model License`, or `NVIDIA Community Model License`) and record the pinned upstream commit SHA and file SHA-256 in `Docs/Compatibility/coreai-weight-inventory.json`.
2. **Differential verification:** Verify every Swift + MLX architecture against upstream PyTorch for forward outputs, reverse-mode VJP gradients, and safetensors round-trip fidelity, and verify every Core AI `.aimodel` bundle against PyTorch FP32 in IEEE-754 float64.
3. **Honest hardware telemetry:** Report synchronous measurements captured on Apple Silicon (`CoreAIBenchmarkRunner`, Apple Instruments `Core AI` traces, and `macmon` IOReport with GPU-only, SoC-chip, and whole-system rails separated).
4. **Zero pickle distribution:** Distribute converted weights strictly as `.aimodel`, `.aimodelc`, `.safetensors`, or `.mlpackage` bundles with verified SHA-256 manifests.
