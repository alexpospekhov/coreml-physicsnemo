# Attribution, Provenance, and Upstream License Terms

Every converted Apple Core AI `.aimodel` bundle in this dataset preserves the upstream license terms of its original NVIDIA or academic checkpoint. Conversion code, Swift runtime wrappers, verification scripts, and manifests in [alexpospekhov/coreml-physicsnemo](https://github.com/alexpospekhov/coreml-physicsnemo) are licensed under Apache-2.0 ([licenses/Apache-2.0.txt](licenses/Apache-2.0.txt)).

## Staged Apple Core AI 1.0 GA bundles (24 models)

| License | Included `.aimodel` bundles | Terms / Source |
| --- | --- | --- |
| **Apache-2.0** (4 models) | `DLWP-CS64`, `FourCastNet-v1`, `StormCast-v1-EDM`, `StormCast-v1-UNet` | [licenses/Apache-2.0.txt](licenses/Apache-2.0.txt) |
| **OpenMDW-1.1** (10 models) | `CorrDiff-ERA5-HRRR`, `CorrDiff-ERA5-HRRR-Distil`, `CorrDiff-REA2-Diffusion`, `CorrDiff-REA2-Regression`, `CorrDiff-REA6-Diffusion`, `CorrDiff-REA6-Regression`, `StormCast-CONUS-high`, `StormCast-CONUS-pz-low`, `StormCast-CONUS-tq-low`, `StormCast-CONUS-uv-low` | [licenses/OpenMDW-1.1.txt](licenses/OpenMDW-1.1.txt) |
| **NVIDIA Open Model License** (9 models) | `CorrDiff-CMIP6-Diffusion`, `CorrDiff-CMIP6-Regression`, `DoMINO-Surface`, `DoMINO-Volume`, `FIGConvNet-DrivAerML-Surface`, `GeoTransolver-Surface`, `GeoTransolver-Volume`, `Transolver-Surface`, `Transolver-Volume` | [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) |
| **NVIDIA Community Model License** (1 model) | `ModAFNO-ERA5-2x2` | [NVIDIA Community Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-community-model-license/) |

Exact per-bundle upstream repository URLs, pinned commit SHAs, file sizes, and SHA-256 digests are recorded in [artifacts.jsonl](artifacts.jsonl) and [coreai-catalog.json](coreai-catalog.json).

## Publisher-hosted external fetch recipes (2 models)

Two checkpoints carry redistribution restrictions and are not mirrored here; [external-weights.json](external-weights.json) records their exact upstream URLs, checksums, and local conversion recipes:

- **MeshGraphNet-Cylinder:** NVIDIA NGC `modulus_ns_meshgraphnet` (NVIDIA software terms; validation cylinder-flow trajectories derive from DeepMind MeshGraphNets COMSOL data).
- **Pix2Pix-Facades:** UC Berkeley / `pytorch-CycleGAN-and-pix2pix` facades generator (upstream notices in [licenses/Pix2Pix-upstream.txt](licenses/Pix2Pix-upstream.txt)).

## Validation data and reference fixtures

- **DrivAerML** (N. Ashton et al.): automotive CFD validation meshes and reference pressure/wall-shear statistics retain [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) ([neashton/drivaerml](https://huggingface.co/datasets/neashton/drivaerml)).
- **ERA5 / COSMO-REA / HRRR / CMIP6:** atmospheric verification statistics derive from public reanalysis/climate archives (ECMWF ERA5 via NSF NCAR, DWD COSMO-REA, NOAA HRRR, CMIP6); only compact parity metrics are distributed in `results/`.
- **Gray-Scott & The Well:** reaction-diffusion and 3D turbulent radiative mixing verification fixtures retain [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); SRResNet reference notice lives in [licenses/SRResNet-upstream.txt](licenses/SRResNet-upstream.txt).
