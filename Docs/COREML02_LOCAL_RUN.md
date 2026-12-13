# Running the 0.2 development checkout

The root Swift package builds `PhysicalAIStudio`, `physicsnemo-run` and the existing `AppleSiliconPhysics` library. The standalone `NativeApp` package also consumes the shared SDK. The release manifest selects immutable packages and sample sets. Each case records its evidence class; the CFD view requires a supplied physical reference. The local commands below take paths to artifacts already on the machine.

## Run Surface from an existing model

The following builds a local engineering snapshot from a Surface v0.1 package and the statistics from NVIDIA's surface checkpoint. The two procedural geometries exercise the real model and are identified as `engineeringFixture`. They have no CFD label. Set `FP16_PACKAGE` and `SURFACE_STATS` to the corresponding local files and use a new work directory.

```sh
python3 Tools/engineering_fixture.py --surface-model "$FP16_PACKAGE" --surface-stats "$SURFACE_STATS" --output work/cases
python3 Tools/stage_release.py --plan work/cases/plan.json --output work/release
swift test -c release -j 4
swift run -c release physicsnemo-run --manifest work/release/manifest.json --case ellipsoid-a --domain surface --vtk work/ellipsoid-a.vtk
swift run -c release PhysicalAIStudio --manifest work/release/manifest.json
```

For the engineering LUT8 comparison, pass `--lut8 /path/to/lut8.mlpackage` to the generator, then select `--variant lut8`. The CLI accepts an optional trusted `--manifest-sha256`, `--compute all|cpu`, `--cache DIR`, and `--warm-runs N`. With a reusable model session it reports first case time and p50/p95 of the additional warm cases. A cached model load and a cold compile have different costs. These measurements do not identify the hardware used per operation.

Studio displays physical values in Pa and m/s, with a shared colour scale and spatial bounds for the selected cases. The volume slider selects an x-slice with its thickness shown. Both domains support VTK export. Offscreen snapshot/frame exports take the same `--manifest`, `--case`, `--domain` and `--variant`; frames vary the camera or slice of the computed steady field.

## Prepare original scientific cases

Use the local `.stl` of the original vehicle and VTP surface cells or VTU volume points from the same geometry and flow conditions. Confirm the rights for redistribution and the original split. `Tools/prepare_drivaer_case.py` uses VTK and NumPy; a ParaView installation provides `pvpython`. The VTK reader materializes the input mesh. Choose a host with enough memory for the raw file.

Provide a JSON reference map keyed by every output channel (Surface: `pressure_Pa`, `wall_shear_{x,y,z}_Pa`; Volume: `velocity_{x,y,z}_m_s`, `pressure_Pa`, `turbulent_viscosity_m2_s`). Each value has `array`, zero-based `component`, `scale` and `offset` for conversion from the original data to physical units. Inspect the source array definitions before setting those factors. Store calibration and held-out geometry IDs separately.

```sh
"$PVPYTHON" Tools/prepare_drivaer_case.py --domain surface --mesh "$VTP" --stl "$STL" --source "$SOURCE_ID" --case case-a --seed 0 --count 1024 --block 1024 --density "$RHO" --speed "$SPEED" --reference-map "$SURFACE_MAP" --output work/prepared/a-surface.json
"$PVPYTHON" Tools/prepare_drivaer_case.py --domain volume --mesh "$VTU" --stl "$STL" --source "$SOURCE_ID" --case case-a --seed 0 --count 1024 --block 1024 --density "$RHO" --speed "$SPEED" --reference-map "$VOLUME_MAP" --output work/prepared/a-volume.json
```

The files record source hashes, point/cell IDs, sampling seed and consecutive attention blocks. The app uses the STL mean of triangle centres and position scale [12, 4.5, 3.25]. Surface packs `embedding = xyz`, `fx = normal_xyz, density, speed`. Volume uses `embedding = xyz, signed distance on the scaled mesh, direction_xyz` and `fx = density, speed`. Verify the VTK volume signed-distance preprocessing against the NVIDIA Warp implementation on the same mesh before physical qualification. For a tail of a different size, supply a matching exact-size package; padded points can change attention. No tail is silently dropped.

## Offline checkpoint reference and conversion

Use the pinned, authorized offline conversion environment with PyTorch, the NVIDIA PhysicsNeMo 2.1.1 reference, NumPy and coremltools. NVIDIA checkpoints are identified by their SHA-256 before deserialization; state loading is strict. Paths in the commands below point at the original `Transolver.0.501.mdlus` in its own domain directory. The Surface and Volume normalization files have the same filename and different contents.

```sh
"$CONVERSION_PYTHON" Tools/transolver_checkpoint.py reference --domain surface --checkpoint "$SURFACE_CHECKPOINT" --case work/prepared/a-surface.json --output work/reference/a-surface.json
"$CONVERSION_PYTHON" Tools/transolver_checkpoint.py reference --domain volume --checkpoint "$VOLUME_CHECKPOINT" --case work/prepared/a-volume.json --output work/reference/a-volume.json
"$CONVERSION_PYTHON" Tools/transolver_checkpoint.py export --domain volume --checkpoint "$VOLUME_CHECKPOINT" --block 1024 --output work/transolver-volume.mlpackage
```

The reference path calls the upstream FP32 model on the recorded blocks. The export path checks a fixed-shape attention implementation against upstream on three deterministic controls before conversion. The exported candidate still requires post-conversion comparison on real cases. The compiled client's decoder uses upstream output statistics and flow scales: pressure/shear scale by ρU², velocity by U, and kinematic turbulent viscosity by U times the largest STL extent.

Create a local staging plan with `version`, `models` and `cases`. Each model has `domain`, `variant`, `blockSize`, a local `package` path, and its `statistics` file. Each case entry has a prepared `file` and an `evidence` of `cfdCalibration` or `cfdHeldOut`. Paired Surface and Volume entries share case and source identifiers. The staging tool checksums all copied artifacts in a temporary directory before publishing the local snapshot. The release requires both domains and real references as specified in [the release specification](SPECS/COREML_PHYSICSNEMO_0_2.md).

## Score held-out cases

For each held-out case save CLI stdout to its own JSON. Reports contain standardized parity and the three physical comparisons: port versus upstream, port versus CFD, upstream versus CFD. Empty references give no score. `Tools/qualify.py` needs the frozen `manifestSHA256`, `domain`, `variant`, `calibrationCases`, `heldOutCases` and `limits`. Give each physical channel three predeclared limits in that channel's units: `portMAE`, `portP95`, `addedCFDMAE`. The last bound applies to the port's CFD MAE minus upstream's CFD MAE; physical parity is checked independently. Record the physical justification before inspecting held-out scores.

```sh
python3 Tools/qualify.py --manifest work/release/manifest.json --budget work/budgets/surface-fp16.json work/reports/surface-heldout-*.json
"$PVPYTHON" Tests/Tools/CheckPreparation.py
python3 Tests/Tools/CheckQualification.py
```

Sources: [NVIDIA weights and normalization](https://huggingface.co/nvidia/transolver_drivaerml/tree/96477aeb86d24c26ccf0797bca1b3851268017d0), [NVIDIA reference preprocessing](https://github.com/NVIDIA/physicsnemo-serve/blob/b067063ce745c9bdb7643964039fb3ec80461b7e/native-inference/workflows/transolver/src/workflow.cpp), [pinned PhysicsNeMo attention](https://github.com/NVIDIA/physicsnemo/blob/7e08f49f0af9af547f5834abbdcb7c486e2a4f32/physicsnemo/nn/module/physics_attention.py).

## Reproduce the preview figures

The procedural car bodies are engineering inputs. To regenerate both the stills and the looping camera orbits, use a new output directory for each step:

```sh
python3 Tools/studio_media_cases.py --surface-model "$FP16_PACKAGE" --surface-stats "$SURFACE_STATS" --output work/car-inputs
python3 Tools/stage_release.py --plan work/car-inputs/plan.json --output work/car-release
bash Tools/render_studio_media.sh .build/release/PhysicalAIStudio work/car-release/manifest.json work/figures
```

The exported figures use one Core ML prediction per model/case combination per invocation. A separate native window screenshot in the gallery was captured after running the Fastback case. Field units and evidence class are shown in the image.

The independent client in `Examples/SwiftClient` consumes the public Swift library as a separate package. Run its `FieldClient` executable with the manifest path, case ID, domain and output VTK path. It writes the same fields as the main CLI for the same inputs.
