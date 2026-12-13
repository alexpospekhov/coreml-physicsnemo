---
language:
  - en
license: openmdw-1.1
arxiv: "2309.15214"
tags:
  - coreml
  - apple-neural-engine
  - ane
  - physical-ai
  - weather
  - corrdiff
  - diffusion
  - earth-2
pipeline_tag: feature-extraction
---

# NVIDIA CorrDiff 174M Diffusion (Apple Neural Engine Port)

Native Core ML release of **NVIDIA CorrDiff 174M Diffusion (Apple Neural Engine Port)**, optimized for **primary Apple Neural Engine (ANE) and Metal GPU residency with ZERO CPU fallbacks**.

- **Primary Scientific Paper**: [CorrDiff: Resolving Weather Extremes through High-Resolution Generative AI](https://arxiv.org/abs/2309.15214)
- **Original Upstream Codebase**: [NVIDIA/earth2studio](https://github.com/NVIDIA/earth2studio)
- **Port Maintainer & Optimization**: [Alex Pospekhov](https://huggingface.co/alexpospekhov) ([alexpospekhov/coreml-physicsnemo](https://huggingface.co/alexpospekhov/coreml-physicsnemo))
- **Checkpoint license**: OpenMDW-1.1

---

## Compatibility with the source checkpoint

The existing Core ML package uses global attention across 16,384 tokens in each of its 16 transformer blocks. The source checkpoint specifies a 23 × 23 neighborhood (529 tokens). All 16 query/key/value projection matrices match the source after FP16 conversion. The attention domain changes the denoiser computation. Source-checkpoint parity and weather accuracy remain unqualified for this package. The source archive records PhysicsNeMo 2.2.0a0.

The three-step Swift sampler comparison used this same Core ML graph in both drivers. See the [attention audit](../../../Docs/Compatibility/CORRDIFF_ATTENTION_AUDIT.json) and [sampler comparison](../../../Docs/Compatibility/CORRDIFF_SAMPLING.json).

A separate local candidate restores the neighborhood in all 16 blocks. The compiled masks passed all 268,435,456 query/key membership comparisons against NATTEN. The candidate completed three full-size synthetic Swift sampling steps. [Repair and reproduction instructions](../../../Fixtures/DiffusionSamplers/README.md#restoring-corrdiff-neighborhood-attention)

On three full-size synthetic Euler steps, the corrected candidate had final relative L2 error 0.0391 and mean absolute error 0.00653 against FP32 PyTorch. The legacy export had 0.7574 and 0.16242, respectively. The [checkpoint comparison](../../../Docs/Compatibility/CORRDIFF_CHECKPOINT.json) uses the release v2.2.0 model and a PyTorch neighborhood kernel on MPS. Weather-case accuracy remains unmeasured.

## Model Specifications
- **Parameters**: 174M
- **Domain**: Climate / Generative Atmospheric Downscaling
- **Target Task**: Generative Stochastic Atmospheric Residual Downscaling for Extreme Weather Events
- **Format**: Native Apple Core ML (`NVIDIA_CorrDiff_174M_Diffusion.mlpackage`)
- **Precision**: FP16 (Half Precision)

## Hardware Telemetry & Benchmarks (Apple M3 Max)
- **$p_{50}$ Latency**: **2,143.81 ms**
- **Throughput**: **0.47 steps/s**
- **Hardware Residency**: **Metal GPU + 16-Core ANE (0 CPU Fallbacks)**
- **Hardware Gate**: **PASS — 0 CPU Fallbacks** (verified via `MLComputePlan`)
- **Acceleration**: **3.2× faster than Mac CPU**

---

## Tensor Input & Output Signatures

### Input Tensors
| Name | Shape | Data Type | Description |
|---|---|---|---|
| `noisy_latent_fields` | `1 × 45 × 256 × 256` | `Float16` | Noisy residual high-resolution latent fields |
| `sigma_noise_level` | `1` | `Float16` | Current EDM diffusion noise level sigma |
| `atmospheric_condition_inputs` | `1 × 59 × 256 × 256` | `Float16` | Coarse-scale conditioning guidance fields |

### Output Tensors
| Name | Shape | Data Type | Description |
|---|---|---|---|
| `denoised_physical_fields` | `1 × 45 × 256 × 256` | `Float16` | Denoised physical weather residual fields |

---

## Quick Start: Native Swift (macOS 14+)

```swift
import CoreML
import AppleSiliconPhysics

// 1. Configure all compute units (prioritizes Apple Neural Engine)
let config = MLModelConfiguration()
config.computeUnits = .all

// 2. Load model
let model = try NVIDIA_CorrDiff_174M_Diffusion(configuration: config)

// 3. Prepare inputs and execute prediction
let noisy = MLShapedArray<Float16>(repeating: 0.0, shape: [1, 45, 256, 256])
let sigma = MLShapedArray<Float16>(scalars: [0.5], shape: [1])
let cond = MLShapedArray<Float16>(repeating: 0.0, shape: [1, 59, 256, 256])
let input = NVIDIA_CorrDiff_174M_DiffusionInput(noisy_latent_fields: noisy, sigma_noise_level: sigma, atmospheric_condition_inputs: cond)
let output = try model.prediction(input: input)
```

## Quick Start: Python

```python
import coremltools as ct
import numpy as np

# 1. Load model with all compute units
model = ct.models.MLModel(
    "NVIDIA_CorrDiff_174M_Diffusion.mlpackage",
    compute_units=ct.ComputeUnit.ALL
)

# 2. Run inference
noisy = np.zeros((1, 45, 256, 256), dtype=np.float16)
sigma = np.array([0.5], dtype=np.float16)
cond = np.zeros((1, 59, 256, 256), dtype=np.float16)
out = model.predict({"noisy_latent_fields": noisy, "sigma_noise_level": sigma, "atmospheric_condition_inputs": cond})
```

---

## License & Attribution
- Original model materials: **OpenMDW-1.1**, NVIDIA Corporation. The checkpoint matches the publisher’s [COSMO-REA6 diffusion file](https://huggingface.co/nvidia/corrdiff-cosmo-era5/blob/9e2e2388fc29e4a1aabc3d5869644c441d79af83/rea6/diffusion.mdlus). See the [model materials license](LICENSE.NVIDIA).
- Core ML conversion and Apple Silicon optimizations: **Apache License 2.0** (Alex Pospekhov).
