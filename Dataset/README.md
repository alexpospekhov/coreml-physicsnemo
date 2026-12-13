---
pretty_name: NVIDIA PhysicsNeMo 2.1.1 on Apple Silicon Core AI Weights
license: other
license_name: per-artifact-terms
license_link: https://huggingface.co/datasets/alexpospekhov/PhysicsNeMo-CoreAI-Apple-Silicon/blob/main/NOTICES.md
thumbnail: https://huggingface.co/datasets/alexpospekhov/PhysicsNeMo-CoreAI-Apple-Silicon/resolve/main/assets/fig5-physical-fields.png
tags:
  - physicsnemo
  - apple-silicon
  - coreai
  - mlx-swift
  - scientific-machine-learning
  - weather-forecasting
  - cfd
configs:
  - config_name: artifacts
    data_files:
      - split: train
        path: artifacts.jsonl
---

# NVIDIA PhysicsNeMo 2.1.1 on Apple Silicon Core AI Weights

<img class="block dark:hidden" src="./assets/hero-light.svg" alt="PhysicsNeMo on Apple Silicon: 32 Swift+MLX architectures and 26 verified checkpoints in Apple Core AI" />
<img class="hidden dark:block" src="./assets/hero-dark.svg" alt="PhysicsNeMo on Apple Silicon: 32 Swift+MLX architectures and 26 verified checkpoints in Apple Core AI" />

<p align="center">
  <a href="https://github.com/alexpospekhov/coreml-physicsnemo">Code &amp; Swift SDK</a> |
  <a href="https://huggingface.co/collections/alexpospekhov/nvidia-physicsnemo-on-apple-silicon-6b1e44d835749c569b67a343">PhysicsNeMo Collection</a> |
  <a href="./NOTICES.md">Licenses &amp; Notices</a> |
  <a href="./PORTING_ENGINEERING_LOG.md">Engineering Log</a>
</p>

This dataset packages 24 open-license Apple Core AI .aimodel weight bundles rebuilt on Core AI 1.0 GA (coreai-torch 0.4.4, coreai-build 3610.5.4), covering 26 verified NVIDIA checkpoints alongside 2 publisher-hosted fetch recipes in [external-weights.json](external-weights.json). The paired native Swift and MLX implementation of all 32 PhysicsNeMo 2.1.1 architectures lives in [coreml-physicsnemo](https://github.com/alexpospekhov/coreml-physicsnemo).

- Trainable Swift + MLX architectures: 32 of 32 (CPU and GPU forward + VJP verified against PyTorch)
- Staged Core AI bundles: 24 models (15.36 GB SI / 14.30 GiB)
- Verified indexed files: 191 files matching SHA-256 via [verify.py](verify.py)
- Catalog manifest [coreai-catalog.json](coreai-catalog.json) SHA-256: `ca8c32009b3ac30d7ba6e5d49f0ad79d889d5f8650eb95f226d04c45ee4a24ce`
- Core AI 1.0 GA verification receipt (24/24 h15c GPU AOT compile PASS, live CPU FP64 parity, swift test -j 8 3/3 PASS on Swift 6.4.4, exact GA asset digests): [COREAI_GA_24MODELS_VERIFICATION.json](results/COREAI_GA_24MODELS_VERIFICATION.json)
- Isolated Core AI 3610.5.4 CPU delegate bug repros and strictly-5D MaxPool3d fix lifting DoMINO-Surface to 133.06 dB (3.49e-8 MAE) and DoMINO-Volume to 127.47 dB (5.95e-7 MAE): [COREAI_3610_5_4_CPU_DELEGATE_BUGS.json](results/COREAI_3610_5_4_CPU_DELEGATE_BUGS.json)

November beta 1 Instruments and IOReport traces confirm 100% Metal GPU placement across all seven profiled physics families with 0 ANE intervals and 0.0000 W ANE draw.

<img src="./assets/fig5-physical-fields.png" alt="Physical field parity on 753k-triangle DrivAerML aerodynamics and global ERA5 weather" />

<img src="./assets/fig2-latency-energy-m3max.png" alt="Apple M3 Max Core AI warm latency, cold compile duration, and IOReport GPU energy across 7 physics model families" />

## Quickstart and verification

Download the full dataset (or one model with `--include`) using the Hugging Face CLI and verify all 191 indexed SHA-256 digests offline:

```zsh
hf download alexpospekhov/PhysicsNeMo-CoreAI-Apple-Silicon --repo-type dataset --local-dir ./PhysicsNeMo-CoreAI-Apple-Silicon
(cd ./PhysicsNeMo-CoreAI-Apple-Silicon && python3 verify.py)
```

Load and run any staged bundle from Swift 6 on macOS 27.3+ using [AppleSiliconPhysics](https://github.com/alexpospekhov/coreml-physicsnemo):

```swift
import AppleSiliconPhysics
import Foundation

let catalog = try PhysicsModelCatalog(
    manifest: URL(fileURLWithPath: "./PhysicsNeMo-CoreAI-Apple-Silicon/coreai-catalog.json"),
    expectedSHA256: "ca8c32009b3ac30d7ba6e5d49f0ad79d889d5f8650eb95f226d04c45ee4a24ce"
)
let selector = catalog.selectors.first { $0.model == "Transolver-Surface" }!
let session = try await CoreAISession(catalog: catalog, selector: selector)
let inputs = try session.makeZeroInputs()
let result = try await session.run(inputs: inputs)
print("Warm latency (ms):", result.runMilliseconds)
```

## Included model bundles

Per-model links below point to the original November Swift GPU parity receipts; exact Core AI 1.0 GA (3610.5.4) asset SHA-256 digests and 24/24 h15c GPU AOT compilation receipts live in [COREAI_GA_24MODELS_VERIFICATION.json](results/COREAI_GA_24MODELS_VERIFICATION.json).

| Model bundle | License | Size (MB) | Historical GPU receipt |
| --- | --- | ---: | --- |
| CorrDiff-CMIP6-Diffusion.aimodel | nvidia-open-model-license | 335.0 | [receipt](results/COREAI_CMIP6_DIFFUSION.json) |
| CorrDiff-CMIP6-Regression.aimodel | nvidia-open-model-license | 334.6 | [receipt](results/COREAI_CMIP6_REGRESSION.json) |
| CorrDiff-ERA5-HRRR-Distil.aimodel | openmdw-1.1 | 2,781.6 | [receipt](results/COREAI_CORRDIFF_ERA5_HRRR_DISTIL.json) |
| CorrDiff-ERA5-HRRR.aimodel | openmdw-1.1 | 2,722.5 | [receipt](results/COREAI_CORRDIFF_ERA5_HRRR.json) |
| CorrDiff-REA2-Diffusion.aimodel | openmdw-1.1 | 711.3 | [receipt](results/COREAI_CORRDIFF_REA2_DIFFUSION.json) |
| CorrDiff-REA2-Regression.aimodel | openmdw-1.1 | 407.2 | [receipt](results/COREAI_CORRDIFF_REA2_REGRESSION.json) |
| CorrDiff-REA6-Diffusion.aimodel | openmdw-1.1 | 711.9 | [receipt](results/COREAI_CORRDIFF_REA6_DIFFUSION.json) |
| CorrDiff-REA6-Regression.aimodel | openmdw-1.1 | 407.5 | [receipt](results/COREAI_CORRDIFF_REA6_REGRESSION.json) |
| DLWP-CS64.aimodel | apache-2.0 | 5.6 | [receipt](results/COREAI_DLWP_ERA5.json) |
| DoMINO-Surface.aimodel | nvidia-open-model-license | 39.6 | [receipt](results/COREAI_DOMINO_SURFACE.json) |
| DoMINO-Volume.aimodel | nvidia-open-model-license | 48.7 | [receipt](results/COREAI_DOMINO_VOLUME.json) |
| FIGConvNet-DrivAerML-Surface.aimodel | nvidia-open-model-license | 164.7 | [receipt](results/COREAI_FIGCONVNET_SURFACE.json) |
| FourCastNet-v1.aimodel | apache-2.0 | 301.8 | [receipt](results/COREAI_FOURCASTNET_V1.json) |
| GeoTransolver-Surface.aimodel | nvidia-open-model-license | 118.5 | [receipt](results/COREAI_GEOTRANSOLVER_SURFACE.json) |
| GeoTransolver-Volume.aimodel | nvidia-open-model-license | 118.5 | [receipt](results/COREAI_GEOTRANSOLVER_VOLUME.json) |
| ModAFNO-ERA5-2x2.aimodel | nvidia-community-model-license | 1,054.1 | [receipt](results/COREAI_MODAFNO_ERA5.json) |
| StormCast-CONUS-high.aimodel | openmdw-1.1 | 1,063.1 | [receipt](results/COREAI_STORMCAST_HIGH.json) |
| StormCast-CONUS-pz-low.aimodel | openmdw-1.1 | 1,063.1 | [receipt](results/COREAI_STORMCAST_PZ_LOW.json) |
| StormCast-CONUS-tq-low.aimodel | openmdw-1.1 | 1,063.1 | [receipt](results/COREAI_STORMCAST_TQ_LOW.json) |
| StormCast-CONUS-uv-low.aimodel | openmdw-1.1 | 1,063.1 | [receipt](results/COREAI_STORMCAST_UV_LOW.json) |
| StormCast-v1-EDM.aimodel | apache-2.0 | 484.9 | [receipt](results/COREAI_STORMCAST_V1_EDM.json) |
| StormCast-v1-UNet.aimodel | apache-2.0 | 315.0 | [receipt](results/COREAI_STORMCAST_V1_UNET.json) |
| Transolver-Surface.aimodel | nvidia-open-model-license | 19.8 | [receipt](results/COREAI_TRANSOLVER_SURFACE.json) |
| Transolver-Volume.aimodel | nvidia-open-model-license | 19.8 | [receipt](results/COREAI_TRANSOLVER_VOLUME.json) |

## Limitations and scope

- Publisher-restricted checkpoints (MeshGraphNet-Cylinder from NGC and Pix2Pix-Facades from UC Berkeley) are excluded from weight redistribution and indexed with reproducible local conversion recipes in [external-weights.json](external-weights.json).
- Instruments traces confirm 0 ANE intervals and 0.0000 W ANE power across all profiled physics graphs; all bundles execute on Apple Silicon Metal GPU.
- Under Core AI 3610.5.4, `ComputeUnitKind.cpu()` corrupts shared-tensor multi-branch attention graphs (GeoTransolver, CorrDiff-REA DiTs, and ModAFNO modulation); Metal GPU execution remains exact as documented in [COREAI_3610_5_4_CPU_DELEGATE_BUGS.json](results/COREAI_3610_5_4_CPU_DELEGATE_BUGS.json).

Full technical details live in [PORTING_ENGINEERING_LOG.md](PORTING_ENGINEERING_LOG.md) and [NOTICES.md](NOTICES.md).
