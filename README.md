# PhysicsNeMo on Apple Silicon

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-2563EB?style=flat-square" alt="Apache 2.0 License"></a>
  <img src="https://img.shields.io/badge/Swift%206.4%20%2B%20MLX-32%2F32%20models-1A7F37?style=flat-square" alt="32 of 32 Swift MLX models">
  <img src="https://img.shields.io/badge/Core%20AI%20GA-26%20checkpoints-0969DA?style=flat-square" alt="26 Core AI checkpoints">
  <a href="https://huggingface.co/collections/alexpospekhov/nvidia-physicsnemo-on-apple-silicon-6b1e44d835749c569b67a343"><img src="https://img.shields.io/badge/Hugging%20Face-PhysicsNeMo%20Collection-F59E0B?style=flat-square" alt="Hugging Face PhysicsNeMo Collection"></a>
</p>

<p align="center">
  <a href="#core-ai-benchmarks-on-m3-max">Benchmarks</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#physical-fields-and-profiling">Physical fields</a> ·
  <a href="#3232-swift-and-mlx-coverage">32/32 coverage</a> ·
  <a href="#upstream-bugs-found">Upstream bugs</a> ·
  <a href="#what-failed-and-honest-limits">Limits</a> ·
  <a href="https://huggingface.co/datasets/alexpospekhov/PhysicsNeMo-CoreAI-Apple-Silicon">Weights (HF)</a> ·
  <a href="#preprint-and-licenses">Licenses</a>
</p>

---

Native Apple Silicon implementation of all 32 registered model architectures in NVIDIA PhysicsNeMo 2.1.1 using Swift and MLX, paired with Apple Core AI conversions of 26 published NVIDIA scientific checkpoints across 3D automotive aerodynamics (DrivAerML) and atmospheric forecasting (ERA5, COSMO-REA, HRRR, CMIP6). Everything runs locally on a 48 GB MacBook Pro using native Metal kernels and pure Swift+MLX tensors.

Hardware profiling with Apple Instruments Core AI traces and rootless macmon telemetry across all seven flagship Core AI model families proves 100% Metal GPU execution with 0 Neural Engine intervals and 0.0000 W ANE power. Warm single-step latencies range from 8.42 ms for DLWP-CS64 and 8.95 ms for Transolver-Surface to 295.32 ms for full-grid FP32 FourCastNet v1 and 648.21 ms for StormCast v1 UNet.

<p align="center">
  <img src="./assets/showcase/fig5-physical-fields.png" width="100%" alt="Physical field verification comparing Apple Core AI and upstream PyTorch on 753k-triangle DrivAerML aerodynamics and global ERA5 weather">
</p>

*Physical field verification on M3 Max: ModAFNO 0.25-degree global 2 m temperature (Swift + MLX vs PyTorch FP32, 1.34e-05 K MAE) alongside Transolver Core AI surface pressure and wall shear stress on a 753k-triangle DrivAerML vehicle mesh.*

## Core AI benchmarks on M3 Max

Recorded synchronously on one MacBook Pro (Mac15,9, Apple M3 Max, 40-core GPU, 48 GB unified memory, macOS 27.3 beta 1) via CoreAIBenchmarkRunner, Apple Instruments Core AI traces, and rootless IOReport telemetry. Full machine-readable receipts live in [COREAI_INSTRUMENTS_BENCHMARK.json](./Docs/Compatibility/COREAI_INSTRUMENTS_BENCHMARK.json) and [COREAI_ENERGY_BENCHMARK.json](./Docs/Compatibility/COREAI_ENERGY_BENCHMARK.json). All 24 open-license .aimodel bundles (15.36 GB SI / 14.30 GiB, 191 verified files, catalog SHA-256 ca8c32009b3ac30d7ba6e5d49f0ad79d889d5f8650eb95f226d04c45ee4a24ce) were subsequently rebuilt on Core AI 1.0 GA (coreai-torch 0.4.4, coreai-build 3610.5.4) with 24/24 h15c GPU AOT compile PASS in [COREAI_GA_24MODELS_VERIFICATION.json](./Docs/Compatibility/COREAI_GA_24MODELS_VERIFICATION.json).

| Model | Precision | Warm (ms) | Compile (ms) | GPU / SoC (J) |
| --- | --- | ---: | ---: | ---: |
| DLWP-CS64 | FP16 | 8.42 | 352.5 | 0.072 / 0.264 |
| Transolver-Surface | FP16 | 8.95 | 625.6 | 0.285 / 0.554 |
| GeoTransolver-Surface | FP32 | 15.07 | 1,220.0 | 0.311 / 0.639 |
| FIGConvNet-DrivAerML-Surface | FP32 | 63.19 | 2,890.0 | 1.296 / 3.622 |
| DoMINO-Surface | FP32 | 157.10 | 1,260.0 | 1.783 / 5.972 |
| FourCastNet-v1 | FP32 | 295.32 | 882.4 | 8.363 / 16.912 |
| StormCast-v1-UNet | FP32 | 648.21 | 1,730.0 | 22.152 / 38.192 |

Warm latency and compile times come from xctrace medians in COREAI_INSTRUMENTS_BENCHMARK.json, while GPU/SoC energy (J) and power rails (W) come from the separate sustained macmon sweep in COREAI_ENERGY_BENCHMARK.json. All seven models show 0 ANE intervals in Instruments (100% Metal GPU placement). FourCastNet v1 FP32 matches upstream PyTorch at 2.75e-05 K 2 m temperature MAE on ERA5. Both 707.6M CorrDiff-ERA5-HRRR-Distil (5.28e-07 MAE) and 678.4M CorrDiff-ERA5-HRRR (5.21e-07 MAE) run via a custom Metal natten2d_rope kernel inside 256x256 unified-memory tiles.

## Quickstart

Build the unified AppleSiliconPhysics Swift package and run the runtime test suite on macOS:

```zsh
git clone https://github.com/alexpospekhov/coreml-physicsnemo.git
cd coreml-physicsnemo
swift test -j 8
```

Download the 24 Core AI 1.0 GA `.aimodel` bundles (15.36 GB SI) from [alexpospekhov/PhysicsNeMo-CoreAI-Apple-Silicon](https://huggingface.co/datasets/alexpospekhov/PhysicsNeMo-CoreAI-Apple-Silicon) (or the [NVIDIA PhysicsNeMo HF Collection](https://huggingface.co/collections/alexpospekhov/nvidia-physicsnemo-on-apple-silicon-6b1e44d835749c569b67a343)) and verify all 191 indexed SHA-256 digests:

```zsh
hf download alexpospekhov/PhysicsNeMo-CoreAI-Apple-Silicon --repo-type dataset --local-dir ./PhysicsNeMo-CoreAI-Apple-Silicon
(cd ./PhysicsNeMo-CoreAI-Apple-Silicon && python3 verify.py)
```

Load any verified `.aimodel` checkpoint from Swift 6 via `CoreAISession` and `PhysicsModelCatalog`:

```swift
import AppleSiliconPhysics
import Foundation

let catalog = try PhysicsModelCatalog(
    manifest: URL(fileURLWithPath: "./PhysicsNeMo-CoreAI-Apple-Silicon/coreai-catalog.json"),
    expectedSHA256: "ca8c32009b3ac30d7ba6e5d49f0ad79d889d5f8650eb95f226d04c45ee4a24ce"
)
let selector = catalog.selectors.first { $0.model == "Transolver-Surface" }!
let session = try await CoreAISession(catalog: catalog, selector: selector)
let inputs = try session.makeZeroInputs() // or bind DrivAerML surface mesh tensors
let result = try await session.run(inputs: inputs)
print("Warm latency (ms):", result.runMilliseconds)
```

Prerequisites: Apple Silicon Mac tested on M3 Max 48 GB, Xcode 27.3 RC with Swift 6.4.4 (`swift test -j 8` passes 3/3 tests with 0 warnings), macOS 14+ for AppleSiliconPhysics and Swift+MLX training/inference, and macOS 27.3+ for CoreAISession bundles.

## Physical fields and profiling

### Continuous 3D DrivAerML aerodynamics and global ERA5 weather

In the verification panel at the top, ModAFNO 0.25-degree global 2 m temperature (Swift + MLX vs PyTorch FP32, 1.34e-05 K MAE) sits alongside Transolver Core AI surface pressure and wall shear stress on a continuous 753k-triangle DrivAerML vehicle mesh, where port error is 82x to 101x smaller than upstream surrogate-vs-CFD error.

### Warm inference latency, cold AOT compile time, and IOReport energy

Hardware comparison across all seven profiled Core AI families, exposing the cold-compile to warm-inference ratio (2.7x to 81x) and the FIGConvNet (63.19 ms, 19.4 W GPU) vs DoMINO (157.10 ms, 8.8 W GPU) 3D-gather memory-bandwidth bottleneck.

<p align="center">
  <img src="./assets/showcase/fig2-latency-energy-m3max.png" width="100%" alt="Apple M3 Max Core AI warm latency vs cold compile duration and IOReport GPU energy Pareto frontier across 7 physics model families">
</p>

## 32/32 Swift and MLX coverage

Every entry point in NVIDIA PhysicsNeMo 2.1.1 (`pyproject.toml` registry: 32 models, 0 unmapped) has a native Swift + MLX implementation under [Training/](./Training/) and [Sources/](./Sources/) verified against upstream PyTorch for forward outputs, reverse-mode VJP parameter gradients, and safetensors weight round-trips. Full coverage receipts live in [Docs/Compatibility/](./Docs/Compatibility/).

- Weather, spectral, and 3D shifted-window operators, 11 models: `AFNO`, `ModAFNO`, `DistributedAFNO`, `FNO`, `DPOTNet`, `DLWP`, `HEALPixUNet`, `HEALPixRecUNet`, `Pangu`, `Fengwu`, `SwinRNN`.
- Diffusion U-Nets, 7 models: `SongUNet`, `SongUNetPosEmbd`, `SongUNetPosLtEmbd`, `CorrDiffRegressionUNet`, `StormCastUNet`, `DhariwalUNet`, `TopoDiff`.
- Graph and mesh operators, 6 models: `GraphCastNet`, `MeshGraphNet`, `MeshGraphKAN`, `BiStrideMeshGraphNet`, `HybridMeshGraphNet`, `VFGN`.
- 3D CFD, image, and sequence models, 8 models: `Transolver`, `FIGConvUNet`, `Pix2Pix`, `Pix2PixUnet`, `SRResNet`, `One2ManyRNN`, `Seq2SeqRNN`, `FullyConnected`.

Alongside the 32 registered models, the Swift package and Core AI catalog ship native `DoMINO` Surface/Volume and experimental `GeoTransolver` Surface/Volume automotive aerodynamics builds.

## Key porting techniques

1. Real-arithmetic 2D DFT lowering: replacing complex `torch.fft.rfft2` / `irfft2` in AFNO and ModAFNO with precomputed orthonormal cosine and sine basis matrices removes every complex tensor op while matching PyTorch to 2.75e-05 K T2m MAE on ERA5.
2. Fused Metal `natten2d_rope` kernel: compiling a custom 2D noncausal neighborhood attention `TorchMetalKernel` with streaming softmax and 256x256 unified-memory tiling allows 678.4M and 707.6M CorrDiff DiT checkpoints to execute inside 48 GB RAM at 5.21e-07 to 5.28e-07 MAE.
3. Pure-tensor replacement of CUDA Warp and 3D ops: substituting `aten.max_pool3d_with_indices`, 5D `grid_sample`, `aten.var.correction`, and Warp neighbor scatter-gather in DoMINO and FIGConvNet with explicit gather/index-select ops achieves 0.000e+00 to 1.15e-04 wrapper parity against Warp.
4. Strictly-5D strided MaxPool3d lowering: replacing 8D reshape + 3-axis reduce_max in DoMINO with strictly-5D strided slicing and `torch.maximum` fixes a Core AI 3610.5.4 CPU delegate corruption bug above 1M elements, lifting DoMINO-Surface from 21.40 dB to 133.06 dB SNR at 3.49e-8 MAE and DoMINO-Volume from 27.58 dB to 127.47 dB SNR at 5.95e-7 MAE in [COREAI_3610_5_4_CPU_DELEGATE_BUGS.json](./Docs/Compatibility/COREAI_3610_5_4_CPU_DELEGATE_BUGS.json).

## Upstream bugs found

Differential verification between our native Swift+MLX implementation and PyTorch uncovered four defects across three public GitHub issues in upstream `NVIDIA/physicsnemo` (v2.1.1 and v2.2.0):

1. `NVIDIA/physicsnemo#2300`: `DistributedAFNO` raises `UnboundLocalError` on `scatter_shapes` in the final distributed block when `input_is_matmul_parallel=True` and `output_is_matmul_parallel=False`.
2. `NVIDIA/physicsnemo#2301` (two defects): `VFGN` `InteractionNet` passes `aggr="add"` into `node_dim`, disabling receiver nodes (`use_receiver_nodes=False`), and broadcasts `(N, D) + (N, P, D)` into `(N, N, D)`.
3. `NVIDIA/physicsnemo#2302`: custom `GroupNorm` computes biased variance (`ddof=0`) in `.train()` mode and Bessel-corrected variance (`ddof=1`) in `.eval()` mode, creating systematic 0.2% gradient drift on small grids.

## What failed and honest limits

- Zero Neural Engine execution on scientific Core AI graphs: contrary to early v0.1 assumptions, Instruments `Core AI` traces confirm 0 ANE intervals and 0.0000 W ANE draw across all 7 profiled physics families; every operator schedules on the 40-core Metal GPU.
- Core AI 3610.5.4 CPU delegate multi-branch attention bug: running shared-tensor self-attention and cross-attention fan-out on `ComputeUnitKind.cpu()` corrupts outputs (affecting GeoTransolver, CorrDiff-REA DiTs, and ModAFNO modulation on CPU only); Metal GPU MPSGraph execution stays exact at 8.35e-7 MAE on GeoTransolver-Surface and 2.45e-6 MAE on ModAFNO-ERA5-2x2.
- Legacy v0.1 FourCastNet FP16 preview defect: the October v0.1 Core ML `.mlpackage` carried a spectral-window error and v1 weights under a v2 directory label; the rebuilt Core AI FP32 `FourCastNet-v1.aimodel` resolves the defect completely.
- No paired CUDA hardware on this machine: all energy and latency measurements are Apple M3 Max only (GPU-only, SoC-chip, and whole-system rails separated); matched RTX 4090/5090 or H100 runs remain future work.
- Large regional DiT models (678M to 707M CorrDiff ERA5-HRRR) export on 256x256 spatial tiles for 48 GB unified memory safety; full un-tiled CONUS frames exceed unified memory limits.

## Preprint and licenses

The accompanying technical write-up ([physicsnemo-apple-silicon-full-port.md](./Docs/Articles/physicsnemo-apple-silicon-full-port.md)) and automated claim audit ([claim_audit.json](./Docs/Articles/arxiv/claim_audit.json)) live under [Docs/Articles/](./Docs/Articles/).

Code, Swift packages, Metal kernels, and conversion scripts in this repository are licensed under [Apache-2.0](LICENSE). Every converted model weight bundle strictly retains its upstream NVIDIA checkpoint license (`Apache-2.0`, `OpenMDW-1.1`, `NVIDIA Open Model License`, or `NVIDIA Community Model License`).
