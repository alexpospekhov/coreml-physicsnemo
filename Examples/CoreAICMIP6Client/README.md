# CorrDiff CMIP6→ERA5 inference in Swift

The CMIP6→ERA5 checkpoint pair uses a SongUNetPosEmbd network with five resolution levels. Its trained full-field geometry is 768 × 1536, including the publisher's padding. The two archives record PhysicsNeMo 1.1.0a0. The loader migrates them to the PhysicsNeMo 2.1.1 regression and EDM wrappers and explicitly copies the archived position buffer. The newer wrapper marks this buffer nonpersistent. All remaining state is loaded strictly.

The regression Swift client expects 231 normalized weather channels; the regression wrapper supplies a zero latent with 75 channels. Diffusion expects a 75-channel latent, a 306-channel condition (including the high-resolution mean), and a noise level. Both networks append their four positional channels internally. The reader gets the condition shape from the exported function descriptor. The exported artifacts are checkpoint-level functions. The full Earth2Studio pipeline also requires 74 CMIP6 variables across three input times, invariants, time features, normalization, padding, sampling and postprocessing to the ERA5 output grid.

Compile the client and run these commands from the repository root, with fresh output directories. The conversion requires the PhysicsNeMo 2.1.1 task environment plus coreai-torch 0.4.4 and coreai-core 1.0.0.

```sh
xcrun swiftc -O -target arm64-apple-macos27.0 Examples/CoreAICMIP6Client/main.swift -o /tmp/cmip6-client
python Tools/export_coreai_cmip6.py regression.mdlus regression-export regression
python Tools/check_coreai_cmip6.py regression.mdlus regression-export /tmp/cmip6-client regression-result
python Tools/export_coreai_cmip6.py diffusion.mdlus diffusion-export diffusion
python Tools/check_coreai_cmip6.py diffusion.mdlus diffusion-export /tmp/cmip6-client diffusion-result
```

The checker evaluates all output grid points on deterministic normalized synthetic fields and compares against the FP32 PyTorch model on MPS. For diffusion it tests one denoiser call at sigma 0.5. The test does not measure skill against weather observations.

[Publisher weights](https://huggingface.co/nvidia/corrdiff-cmip6-era5/tree/dc7c6611e11d1eb6f56819825de1c2b2bc8629fd) · [Publisher preprocessing](https://github.com/NVIDIA/earth2studio/blob/324b74ed2644d212be69bc1bff94482a0cc5480b/earth2studio/models/dx/corrdiff_cmip6.py) · [Apple function descriptors](https://developer.apple.com/documentation/coreai/inferencefunctiondescriptor)

### Repeated inference against one frozen reference

Run `python Tools/cmip6_repeatability.py INTEROP_ROOT NEW_REFERENCE_DIRECTORY` with the original cases, assets, binaries and saved traced outputs in the task layout. Each model's complete PyTorch CPU FP32 field is saved once. The tool runs two fresh model loads on MPS and two fresh processes of the original Swift client and compares every output with those same reference bytes. It checks the hashes of the original checkpoint, model files, Swift executable and benchmark inputs. The reference and candidate output checksums are in the [replay receipt](../../Docs/Compatibility/CMIP6_FROZEN_REFERENCE.json).

The updated client accepts `CMIP6_COMPUTE_PREFERENCE=default`, `gpu` or `ane`. A preference maps to Core AI specialization options; profiling establishes actual operation placement. After compiling the client, run `python Tools/cmip6_policy_replay.py INTEROP_ROOT NEW_REFERENCE_DIRECTORY CLIENT NEW_POLICY_DIRECTORY` to repeat both preferences twice against the same CPU reference. [Apple specialization options](https://developer.apple.com/documentation/coreai/managing-model-specialization-and-caching)
