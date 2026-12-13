# Porting All 32 NVIDIA PhysicsNeMo 2.1.1 Architectures and 26 Trained Scientific Checkpoints to Native Swift, MLX, and Apple Core AI

We ported all **32 registered neural-network architectures** in NVIDIA PhysicsNeMo 2.1.1 (`7e08f49f`) to native Swift and MLX with CPU and GPU forward/backward (VJP) parity against PyTorch, and converted all **26 inventoried trained scientific checkpoints**—spanning global atmospheric forecasting, kilometer-scale weather diffusion, and automotive computational fluid dynamics (CFD)—into Apple Core AI (`.aimodel`) packages executed natively in Swift on Apple Silicon.

Along the way, elementwise parity testing uncovered **four subtle defects and train/eval divergences in upstream PhysicsNeMo 2.1.1**, revealed how **unified-memory GPU watchdogs fail on monolithic 707M-parameter diffusion transformers**, and proved via **Apple Instruments (`xctrace`)** that Apple's macOS 27.3 `Core AI` scheduler dispatches all seven profiled scientific model families to **M3 Max Metal GPU Compute (`ANE intervals = 0`)**, achieving `8.4–15.1 ms` warm inference on weather cubed-sphere and CFD transformers and `295.3 ms` (`3.4 forecasts/s`) on 75M-parameter global `0.25°` `FourCastNet-v1`.

---

## 1. Two-Tier Native Apple Silicon Architecture

Scientific ML practitioners on Apple Silicon face two distinct workloads: **differentiable research & training** (requiring exact reverse-mode automatic differentiation and safetensors checkpoint round-trips) and **zero-Python production inference** (requiring cryptographically verified, pre-compiled model bundles callable from Swift apps). We built both layers cleanly:

1. **Native Swift + MLX Training & Research Engine (`PhysicsNeMoTraining`):**
   - Covers **32 / 32 (100.0%)** of the architectures registered in PhysicsNeMo 2.1.1 (`upstream.tsv`: `Trainable Swift: 32/32`, `Inference-only: 0/32`, `Remaining unmapped: 0/32`).
   - Every architecture is verified on both **CPU** and **Metal GPU** against FP32 PyTorch 2.10.0 for forward outputs, input gradients (`igrad`), all parameter gradients (`pgrad`), and bit-exact safetensors round-trip.
2. **Native Swift Apple Core AI Runtime (`AppleSiliconPhysics` + `CoreAISession`):**
   - Covers **26 / 26 (100.0%)** inventoried pretrained checkpoints converted to `.aimodel` and executed in Swift on macOS 27.3 (`CoreAI.AIModel` + `InferenceFunction`).
   - `PhysicsModelCatalog.verifiedCoreAIURL(_:)` cryptographically verifies every file inside a `.aimodel` bundle (`main.hash`, `main.mlirb`, `metadata.json`, weights) via SHA-256 before loading it into `CoreAISession`.
   - **24 open-license `.aimodel` bundles (15.36 GB)** plus **2 publisher-hosted fetch recipes** (`MeshGraphNet-Cylinder` NGC, `Pix2Pix-Facades` Berkeley) are staged with full SHA-256 verification (`191 / 191` files verified) for Hugging Face Dataset distribution.

---

## 2. Full 32 / 32 Native Swift + MLX Parity Coverage

Rather than writing isolated inference scripts, we built shared differentiable Swift primitives—real-arithmetic 2D/3D spectral operators, cubed-sphere and HEALPix spherical padding, differentiable `MLXArray.at[index].add(src)` graph scatter-add, shifted-window 3D Swin attention, Physics Attention slice/deslice operators, and differentiable 8-corner trilinear 3D `grid_sample` for factorized implicit grids.

Representative CPU & GPU forward/backward verification residuals against FP32 PyTorch 2.10.0:

| Model Family | Registered Architectures Covered | Max Forward Diff (CPU / GPU) | Max Input VJP Diff | Max Param VJP Diff (CPU / GPU) | Receipt |
|---|---|---:|---:|---:|---|
| Spectral & Weather Transformers | `AFNO`, `ModAFNO`, `DistributedAFNO`, `FNO`, `DPOTNet` (2D & 3D) | `2.84e-13` – `1.19e-7` (`DPOTNet`/`DistAFNO`) | `1.11e-15` – `3.73e-9` | `5.96e-8` – `3.58e-7` | `DPOT_REGRESSION.json`, `BATCH_A_REGRESSION.json` |
| Diffusion & Weather U-Nets | `SongUNet`, `SongUNetPosEmbd`, `SongUNetPosLtEmbd`, `CorrDiffRegressionUNet`, `StormCastUNet`, `DhariwalUNet`, `TopoDiff` | **`0.00e+00`** – `5.96e-8` | **`0.00e+00`** – `6.82e-13` | `2.68e-7` – `5.07e-7` (GPU `<= 4.77e-7`) | `DIFFUSION_UNETS_REGRESSION.json`, `BATCH_A_REGRESSION.json` |
| Global Weather & Spherical | `DLWP`, `Pangu`, `Fengwu`, `HEALPixUNet`, `HEALPixRecUNet`, `SwinRNN` (56 blocks / 840 tensors) | `3.34e-6` CPU / `2.86e-6` GPU (`SwinRNN`) | `1.27e-7` | `3.22e-6` | `DLWP/PANGU/FENGWU/HEALPIX/BATCH_A_REGRESSION.json` |
| Graph & Mesh Simulators | `GraphCastNet`, `MeshGraphNet`, `MeshGraphKAN`, `BiStrideMeshGraphNet`, `HybridMeshGraphNet`, `VFGN` | `2.61e-7` (`VFGN`) | `1.86e-8` | `3.13e-7` CPU / `2.46e-7` GPU | `BATCH_A_REGRESSION.json` |
| Irregular-Mesh & Factorized CFD | `Transolver`, `FIGConvUNet` | `6.33e-8` – `5.22e-7` | `8.38e-9` – `1.37e-6` | `6.20e-6` (`Transolver`) / `1.49e-6` (`FIGConvUNet`) | `TRANSOLVER_REGRESSION.json`, `FIGCONVUNET_REGRESSION.json` |
| Recurrent & Volumetric | `FullyConnected`, `Pix2Pix`, `Pix2PixUnet`, `SRResNet`, `One2ManyRNN`, `Seq2SeqRNN` | `< 1.0e-6` | `< 1.0e-6` | `< 1.0e-6` | `SRRESNET/RNN/PIX2PIX_REGRESSION.json` |

---

## 3. Four Upstream PhysicsNeMo 2.1.1 Defects Uncovered by Bit-Level Porting

Strict elementwise forward and gradient verification (`atol = 1e-6`) exposed four silent bugs and undocumented behavioral divergences in upstream PhysicsNeMo 2.1.1 (`7e08f49f`):

1. **Train vs. Eval Variance Split in `GroupNorm` (`physicsnemo/nn/module/group_norm.py:241-258`):**
   - In `.train()` mode, upstream calls `torch.nn.functional.group_norm` (biased variance, `ddof = 0`).
   - In `.eval()` mode, upstream falls back to manual `x.var(dim=[2, 3, 4])` which defaults to Bessel's unbiased correction (`ddof = 1`).
   - Failing to mirror this undocumented split creates a systematic `~0.2%` gradient drift on small spatial feature maps. Matching `training ? N : (N - 1)` in Swift dropped `SongUNet` and `DhariwalUNet` forward error to `8.19e-12` and **`0.00e+00`**.

2. **`UnboundLocalError` on Final `DistributedBlock` in `DistributedAFNO` (`physicsnemo/models/afno/distributed/afno.py:178-203`):**
   - When `input_is_matmul_parallel=True` and `output_is_matmul_parallel=False` (the final block of every `DistributedAFNO` stack), `scatter_shapes` is only initialized inside `if not self.input_is_matmul_parallel:`, causing an immediate `UnboundLocalError` when `gather_from_parallel_region` executes.

3. **Positional Argument Inversion Dropping Receiver Node Features in `VFGN` (`physicsnemo/models/vfgn/graph_network_modules.py:420-422` vs `229-237`):**
   - `InteractionNet.__init__` passes `(mlp_hidden_size, mlp_num_hidden_layers, latent_size, aggr, node_dim)` positionally to `EdgeBlock.__init__(..., node_dim=0, use_receiver_nodes=True, use_sender_nodes=True)`.
   - Because `EdgeBlock.__init__` has no `aggr` parameter, `aggr = "add"` binds to `self.node_dim` and `node_dim = 0` (`False`) binds directly to `self.use_receiver_nodes`, silently discarding receiver node embeddings (`256`-dim MLP input instead of `384`-dim) across all 10 message-passing steps!

4. **Accidental `(N, N, D)` Target Broadcasting in `VFGNLearnedSimulator.forward` (`physicsnemo/models/vfgn/graph_network_modules.py:1154,1190`):**
   - Upstream asserts `next_positions.ndim == 2` (`(N, D)`) and then adds `most_recent_noises` of shape `(N, predict_length, D)`, unintentionally broadcasting the target tensor from `(N, D)` to `(N, N, D)`.

---

## 4. Converting All 26 Checkpoints to Apple Core AI (`.aimodel`)

Three compiler and hardware-architecture problems dominated the conversion of production checkpoints (`2.7M` to `707.6M` parameters) into `.aimodel`:

1. **Fused Metal 4 Neighborhood Attention (`natten2d_rope`) for 678M–707M-Parameter CorrDiff DiTs:**
   - NVIDIA's `CorrDiff-ERA5-HRRR` (678.4M params, 28 DiT blocks, `31×31` attention window) and `CorrDiff-ERA5-HRRR-Distil` (707.6M params, 2-NFE parallel decoding distillation, 64 heads) rely on CUDA NATTEN kernels unavailable on Apple Silicon.
   - Lowering `natten2d_rope` as a fused custom Metal 4 compute shader inside the Core AI graph with exact NATTEN border-clamping semantics and separated adaptive modulation achieved **`MAE = 5.21e-7`** (`rel L2 = 2.42e-6`) on `CorrDiff-ERA5-HRRR` and **`MAE = 5.28e-7`** (`rel L2 = 4.12e-7`) on `CorrDiff-ERA5-HRRR-Distil`.

2. **Unified-Memory Watchdog Tiling for `1024×1792` Weather Grids:**
   - Executing a monolithic `1024×1792` `CorrDiff-ERA5-HRRR` forward pass (`patch_size = 2`, `512×896 = 458,752` tokens, `hidden = 1152`, `mlp_ratio = 4.0`) materializes an **8.46 GB** FP32 MLP activation tensor and **6.34 GB** QKV tensor inside a single command buffer across 28 consecutive `31×31` kernels, triggering the macOS GPU/WindowServer watchdog (`ResetCounter`) on a 48 GB laptop.
   - Because `natten2d_rope` with dynamic `rope(None)` is crop-size agnostic (matching NVIDIA Earth2Studio's tiled patch evaluation), exporting **`256×256` tiles carrying 100% of all 678M–707M weights** shrinks peak MLP activation `28×` (to `301 MB`) and peak process memory to `~3.5 GB`, executing reliably in Swift in `~15 s` with `5.2e-7` parity.

3. **Real-Arithmetic 2D DFT & FP32 Conditioning Baselines:**
   - Spectral weather models (`FourCastNet-v1`, `ModAFNO-ERA5-2x2`) lower complex `rfft2`/`irfft2` cleanly into exact real-valued separable DFT matrix multiplications with the full checkpoint frequency window (`90×46`), eliminating the 46.2 K temperature error seen in naive truncated exports.
   - `FIGConvNet-DrivAerML-Surface` (factorized implicit grids + 3D trilinear `grid_sample`) executes in Swift Core AI at `fields MAE = 5.20e-6`, `rel L2 = 9.12e-6`, `drag error = 2.38e-7`.

---

## 5. Apple Silicon Instruments (`xctrace`) Hardware Placement & Latency Study

To avoid unverified claims about Neural Engine (ANE) execution, we profiled seven representative `.aimodel` bundles sequentially on **Apple M3 Max (48 GB Unified Memory, macOS 27.3 beta 1, Xcode 27.3 beta 1)** using Apple's native `Core AI` Instruments template (`xcrun xctrace record --template 'Core AI'`), clearing `~/Library/Caches/coreai-cache/` before every run to separate cold specialization (`Compile Asset`) from warm steady-state inference (`CoreAIBenchmarkRunner.swift`, ledger in `Docs/Compatibility/COREAI_INSTRUMENTS_BENCHMARK.json`):

| Model Bundle | Domain / Precision | Bundle Size (SI) | Measured Placement (`xctrace`) | `Compile Asset` | Warm Median (`xctrace`) | Warm Median (Swift) | ANE Intervals | Total GPU Compute |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `DLWP-CS64` | Cubed-Sphere Weather (`FP16`, `6×64×64`) | 5.6 MB | **GPU** (`M3 Max`) | `352.5 ms` | **`8.42 ms`** | `8.38 ms` | `0` | `68.65 ms` |
| `Transolver-Surface` | CFD Physics Attention (`FP16`, `1024` pts) | 19.8 MB | **GPU** (`M3 Max`) | `625.6 ms` | **`8.95 ms`** | `9.07 ms` | `0` | `98.33 ms` |
| `GeoTransolver-Surface` | CFD Geometry Transformer (`FP32`, `29.5M`) | 118.5 MB | **GPU** (`M3 Max`) | `1,220.0 ms` | **`15.07 ms`** | `15.73 ms` | `0` | `147.50 ms` |
| `FIGConvNet-DrivAerML-Surface` | CFD Factorized Implicit Grid (`FP32`) | 164.7 MB | **GPU** (`M3 Max`) | `2,890.0 ms` | **`63.19 ms`** | `65.65 ms` | `0` | `538.59 ms` |
| `DoMINO-Surface` | CFD Point-Cloud + 3D UNet (`FP32`) | 39.6 MB | **GPU** (`M3 Max`) | `1,260.0 ms` | **`157.10 ms`** | `183.26 ms` | `0` | `1,680.00 ms` |
| `FourCastNet-v1` | Global `0.25°` AFNO Weather (`FP32`, `75.3M`) | 301.8 MB | **GPU** (`M3 Max`) | `882.4 ms` | **`295.32 ms`** | `295.41 ms` | `0` | `2,340.00 ms` |
| `StormCast-v1-UNet` | CONUS Weather UNet (`FP32`, `512×640`) | 315.0 MB | **GPU** (`M3 Max`) | `1,730.0 ms` | **`648.21 ms`** | `648.29 ms` | `0` | `5,110.00 ms` |

### Three Empirical Conclusions from Hardware Traces

1. **Zero ANE Dispatch (`ane-hw-intervals = 0`) Across All 7 Scientific Families:** Even for small `FP16` models (`DLWP-CS64`, `Transolver-Surface`), macOS 27.3 Core AI routes all seven scientific ML architectures exclusively to M3 Max Metal GPU Compute (`metal-gpu-intervals`). Profiling traces are therefore mandatory before claiming ANE acceleration in scientific ML papers.
2. **Dense Factorized Grids Outperform Sparse Point-Cloud Gathers by `2.5×`:** `FIGConvNet-DrivAerML-Surface` (`164.7 MB`) executes in `63.19 ms` vs. `157.10 ms` for the `4×` smaller `DoMINO-Surface` (`39.6 MB`). Compressed 2D factorized planes map cleanly onto wide Metal GPU matrix units, while 3D irregular neighborhood gathers stall on unified-memory latency.
3. **Interactive Scientific Computing in Pure Swift:** With zero Python runtime and cryptographically verified `.aimodel` bundles, an M3 Max laptop executes `119` cubed-sphere weather steps/second (`DLWP-CS64`), `112` automotive CFD surface evaluations/second (`Transolver-Surface`), and `3.4` global `0.25°` 6-hour forecasts/second (`FourCastNet-v1`).

---

## 6. Reproducing Inference in Pure Swift

```swift
import AppleSiliconPhysics

let catalog = try PhysicsModelCatalog(
    manifest: URL(fileURLWithPath: "coreai-catalog.json"),
    expectedSHA256: "ca8c32009b3ac30d7ba6e5d49f0ad79d889d5f8650eb95f226d04c45ee4a24ce"
)
let selector = catalog.selectors.first { $0.model == "Transolver-Surface" }!
let session = try await CoreAISession(catalog: catalog, selector: selector)
let result = try await session.run(inputs: [
    "fx": .float16(surfaceFeatures, shape: [1, 1024, 5]),
    "embedding": .float16(coordinates, shape: [1, 1024, 3]),
])
let predictedFields = try result.outputs["surface_fields"]!.toFloat16Array()
```

### Scope and Limitations

- This benchmark measures **Apple M3 Max (macOS 27.3 beta 1)** Core AI execution and **FP32 PyTorch 2.10.0** numerical parity; direct cross-hardware CUDA joule-per-prediction comparisons remain future work requiring co-located NVIDIA hardware under identical power-domain instrumentation.
- The staged Hugging Face dataset distributes all **24 open-license `.aimodel` bundles (15.36 GB)** under their upstream licenses (`Apache-2.0`, `OpenMDW-1.1`, `NVIDIA Open Model License`, `NVIDIA Community Model License`), while two publisher-restricted checkpoints (`MeshGraphNet-Cylinder` NGC, `Pix2Pix-Facades` Berkeley) ship as reproducible local conversion recipes in `external-weights.json`.
