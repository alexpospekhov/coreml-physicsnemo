# Conditional AFNO (PhysicsNeMo 2.1.1)

ModulatedFourierOperator in PhysicsNeMoTraining accepts a spatial grid, a modulation input per batch element and explicit MLX parameter replacements. It reuses AFNO's patch projection, Fourier mixing and decoder. A time embedding supplies the additive input projection and optional scale/shift of the spectral and MLP branches. The modulated filter uses a frequency window based on the smaller patch-grid axis. Supported modes include real and complex scale/shift, sinusoidal and soft one-hot time encoding, and a direct conditioning vector when both modulated branches are disabled. The serialization retains the embedding's persistent frequencies or indices separately from trainable parameters. Dropout is enabled by an explicit seed.

The PyTorch test generator exercises six configurations, each on two selected MLX devices. It includes the constructor and input pattern of NVIDIA's public forward regression, rectangular grids with different active branches and nonzero directional derivatives with respect to the modulation. The comparison uses a live original model in the pinned torch 2.10.0 environment. NVIDIA's separate stored forward snapshot is version-gated to torch 2.12 or newer by the upstream test helper. The original small *load-only* checkpoint separately loads successfully in PyTorch but its embedding width is four while the projection expects 64; its forward raises a shape error. No numerical parity claim uses this incompatible asset. [Original test](https://github.com/NVIDIA/physicsnemo/blob/v2.1.1/test/models/afno/test_modafno.py) · [Regression, gradient and interchange results](../../Docs/Compatibility/MODAFNO_REGRESSION.json)

Build the ModAFNOClient scheme in Examples/ModAFNOClient for arm64 macOS. Set PY to the pinned Python environment, UPSTREAM to the PhysicsNeMo 2.1.1 checkout and CLIENT to the external native executable. The checks use fresh output paths.

```sh
"$PY" Tools/modafno_reference.py reference "$UPSTREAM" /tmp/modafno-controls
cmp Fixtures/ModAFNO/manifest.json /tmp/modafno-controls/manifest.json
"$PY" Tools/check_modafno_client.py "$CLIENT" /tmp/modafno-controls /tmp/modafno-results.json
```

## Trained weather interpolator

The NGC model afno_dx_fi-v1-era5, version v0.1.0, contains 262,356,032 trained scalar parameters. The legacy Modulus checkpoint is loaded by the pinned NVIDIA ModAFNO with strict state loading, including its upstream scale-shift key migration. All five downloaded source artifacts are checked against the NGC catalogue. [NVIDIA release](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/earth-2/models/afno_dx_fi-v1-era5) · [Pinned example and input contract](https://github.com/NVIDIA/physicsnemo/tree/v2.1.1/examples/weather/temporal_interpolation)

This case uses 00:00 and 06:00 UTC ERA5 analyses on 2018-01-01 as observed endpoints. It estimates the independent 03:00 analysis using modulation 0.5. Both backends receive the same two standardized 73-channel states and nine auxiliary fields on 720 × 1440 grid points. The three solar zenith cosines use UTC at 00, 06 and 03 respectively, with degree-valued latitude and longitude supplied to the PhysicsNeMo solar function as documented. The other fields are the four geographic sinusoids, standardized NGC surface geopotential and the NGC land/sea mask. This evaluates interpolation with observed endpoints. Forecast errors at the endpoints are outside this experiment. Training split membership of this date for this checkpoint is unverified.

Place fcinterp-modafno-2x2.mdlus, global_means.npy, global_stds.npy, orography.nc and land_sea_mask.nc from the tagged public NGC release under DATA. Then run:

```sh
"$PY" Tools/modafno_reference.py convert "$DATA/fcinterp-modafno-2x2.mdlus" "$DATA/model.safetensors"
"$PY" Tools/fourcastnet_era5.py --modafno "$DATA/era5"
"$PY" Tools/modafno_interpolation.py prepare "$DATA"
"$PY" Tools/modafno_interpolation.py pytorch "$DATA"
"$PY" Tools/modafno_interpolation.py swift "$DATA" --client "$CLIENT"
"$PY" Tools/modafno_interpolation.py score "$DATA" --output /tmp/modafno-weather.csv
```

## Measured midpoint interpolation

| Area-weighted MAE vs the 03:00 UTC ERA5 analysis | PyTorch | Swift/MLX | Linear midpoint |
|---|---:|---:|---:|
| 2 m temperature (K) | 0.315308 | 0.315308 | 0.430388 |
| Surface pressure (Pa) | 39.65477 | 39.65483 | 60.61314 |
| 10 m eastward wind (m/s) | 0.235385 | 0.235385 | 0.507493 |
| 500 hPa specific humidity (kg/kg) | 0.0000568140 | 0.0000568141 | 0.000121287 |

The two model outputs differ by 0.0000129 K in 2 m temperature MAE, 0.00565 Pa in surface pressure and 0.00000868 m/s in eastward 10 m wind on this grid. All 292 per-field comparisons were independently recomputed from the saved output and ERA5 arrays. The field hashes, endpoint and verification times, per-object ETags, units, model/input checksums and spatial reductions are archived. [Full physical errors](../../Docs/Compatibility/MODAFNO_ERA5_ERRORS.csv) · [Case manifest](../../Docs/Compatibility/MODAFNO_ERA5.json)
