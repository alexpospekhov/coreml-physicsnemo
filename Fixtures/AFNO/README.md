# Adaptive Fourier neural operator and FourCastNet v1

The Swift training package exposes AdaptiveFourierOperator. It accepts the original parameter shapes, including the positional embedding, patch projection, complex block-diagonal filters and decoder head. The spectral path uses orthonormal RFFT/IRFFT, separate real and imaginary mixing, independent component shrinkage and the checkpoint's retained mode window. The public call supports MLX parameter replacement and explicit dropout seeds. Omit the seed for inference. The external [AFNOClient](../../Examples/AFNOClient/Sources/AFNOClient/main.swift) reads/writes safetensors and runs on CPU or GPU.

One pinned NVIDIA test checkpoint and two initialized rectangular configurations exercise different block counts, embedding widths, patch geometry, depth and retained bands. The external client is compared with the original torch AFNO for forward outputs, input derivatives and all parameter gradients. The two rectangular controls also exercise seeded training dropout and directional derivatives with the same mask across perturbations. All six CPU/GPU controls passed. [Gradient and checkpoint measurements](../../Docs/Compatibility/AFNO_REGRESSION.json)

## A pretrained global weather case

The original NVIDIA FourCastNet **v1** file contains a legacy Modulus AFNO state with 75,280,128 trained parameters. The preview directory is labeled FourCastNet-v2-AFNO. All 148 weight tensors were identified in its pinned Core ML weight file by full byte comparisons after FP16 casting; 48 spectral weights/biases store the two complex planes separately. Remove the legacy empty device buffer to load the trained state strictly into PhysicsNeMo 2.1.1. [NVIDIA checkpoint and normalization](https://huggingface.co/nvidia/fourcastnet1/tree/c67a63995f6c8e0e557eb3d791f32f437e9b02d5) · [Identity evidence](../../Docs/Compatibility/FOURCASTNET_WEIGHTS.json)

The one forecast starts at 2018-01-01 00 UTC in the model card's evaluation period. The initial and reference states come from public hourly ERA5 analyses via NSF NCAR. The reader selects the exact pressure levels in hPa and single-level variables, verifies timestamps, axis order and units, preserves the 0–359.75° longitude grid and removes the south-pole row to match NVIDIA's 720 × 1440 input grid. All 26 variables use NVIDIA's channel order and matching training means and standard deviations. Each backend makes a +6 h forecast, then uses its own first forecast to predict +12 h. The baseline retains the initial physical field. The scores use cosine-latitude weighting across the complete model grid. [Weather-model input/output contract](https://github.com/NVIDIA/earth2studio/blob/f8af4030cfd43ec79bf4c0cf6c23463a87bfef97/earth2studio/models/px/fcn.py) · [ERA5 objects, version tags, physical units and input/output checksums](../../Docs/Compatibility/FOURCASTNET_ERA5.json)

| Backend | +6 h 2 m temperature MAE vs ERA5 (K) | +12 h MAE (K) |
|---|---:|---:|
| Original PyTorch FP32 | 0.468454 | 0.546332 |
| Swift MLX FP32 | 0.468454 | 0.546332 |
| Pinned public Core ML FP16 preview | 39.443793 | 68.120319 |
| Local Core ML FP16 with restored mode window | 0.469920 | 0.548372 |
| Persistence | 1.312670 | 1.851217 |

The native Swift/PyTorch temperature MAE difference measured directly between their grids is 0.0000118 K at +6 h and 0.0000173 K at +12 h. The repaired Core ML candidate differs from upstream by 0.02733 K and 0.03635 K respectively. The CSV gives physical MAE, signed bias and RMSE for each backend/reference pair and each variable. These are descriptive results for one initialization. [416 channel comparisons](../../Docs/Compatibility/FOURCASTNET_ERA5_ERRORS.csv)

## Core ML preview defect and local correction

The original checkpoint sets hard_thresholding_fraction to 1.0. The preview MIL graph retains 46 × 23 bands of the 90 × 91 one-sided spectrum in each block. The upstream model retains 90 × 46. On the initial weather field, matched FP16 input was used to compare intermediate arrays. The first layer-normalized embedding had relative L2 difference 0.000412; after the first filter it reached 0.863806. Applying a half window in the original first PyTorch filter reduced the latter difference to 0.000520. A local correction restored the full upstream window across all twelve blocks. The trained weight blob and public snapshot were preserved. The comparison above uses the resulting graph on the same initialization and rollout. For forecasting from the preview weights use the corrected local artifact or native MLX path. Further qualification requires other dates, seasons and forecast horizons before a broad skill claim. [Pinned public preview](https://huggingface.co/alexpospekhov/coreml-physicsnemo/tree/5d8b3ad4f2af18e46a4dc46221eeb56ba2516e7b/models/climate/FourCastNet-v2-AFNO)

## Reproduction

Use the pinned PhysicsNeMo 2.1.1 / torch 2.10.0 Python environment, coremltools 9.0, h5py and fsspec's HTTPS support. Build the AFNOClient scheme in Examples/AFNOClient for arm64 macOS. Place the pinned fcn.mdlus and global_means.npy and global_stds.npy from NVIDIA under SOURCE. PREVIEW is a local tree with the three original Hub package files. The validation tools require fresh output paths.

```sh
"$PY" Tools/afno_reference.py reference "$UPSTREAM" /tmp/afno-cases
cmp Fixtures/AFNO/manifest.json /tmp/afno-cases/manifest.json
"$PY" Tools/check_afno_client.py "$CLIENT" /tmp/afno-cases /tmp/afno-report.json
"$PY" Tools/fourcastnet_provenance.py "$SOURCE" "$PREVIEW" /tmp/fourcastnet-weights.json
"$PY" Tools/afno_reference.py fourcastnet "$SOURCE/fcn.mdlus" "$SOURCE/fcn.safetensors"
"$PY" Tools/fourcastnet_era5.py "$SOURCE/era5"
"$PY" Tools/restore_fourcastnet_modes.py "$PREVIEW" "$SOURCE/FourCastNet-v1-fullband.mlpackage" > "$SOURCE/fullband-hashes.json"
"$PY" Tools/check_fourcastnet_weather.py pytorch "$SOURCE"
"$PY" Tools/check_fourcastnet_weather.py swift "$SOURCE" --client "$CLIENT"
"$PY" Tools/check_fourcastnet_weather.py coreml "$SOURCE" --preview "$PREVIEW"
"$PY" Tools/check_fourcastnet_weather.py coreml-restored "$SOURCE"
"$PY" Tools/check_fourcastnet_weather.py score "$SOURCE" --backends pytorch coreml swift coreml-restored --output /tmp/weather.csv
"$PY" Tools/inspect_fourcastnet_preview.py "$SOURCE" "$PREVIEW" /tmp/first-block.json
```
