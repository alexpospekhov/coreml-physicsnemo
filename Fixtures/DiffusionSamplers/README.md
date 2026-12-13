# Diffusion solver trajectory comparison

The fixture captures five EDM time transitions for three synthetic ensemble members, each with six FP32 values. All four solvers use the same initial state. Both stochastic solvers receive the same explicit noise at each step. The nonlinear derivative is tanh(x)/4 + t/8. The check compares every state and each grid cell's final ensemble mean and population variance on the Apple Silicon CPU. The absolute tolerance is 1e-6.

From the repository root, run the library source and the comparison driver together with the Swift interpreter.

```sh
work=$(mktemp -d)
src=SwiftPackage/Sources/AppleSiliconPhysics
cat "$src/DiffusionSolvers.swift" "$src/DiffusionTimeGrid.swift" "$src/DiffusionSampler.swift" Tools/check_diffusion_solvers.swift > "$work/check.swift"
swift "$work/check.swift" Fixtures/DiffusionSamplers/trajectories.json
```

| Solver | Maximum state error | Maximum mean error | Maximum variance error |
|---|---:|---:|---:|
| Euler | 0 | 0 | 5.96e-8 |
| Heun | 5.96e-8 | 7.45e-9 | 5.96e-8 |
| EDM stochastic Euler | 0 | 0 | 2.98e-8 |
| EDM stochastic Heun | 2.38e-7 | 1.19e-7 | 5.96e-8 |

Qualification covers the supplied EDM times, default coefficient callbacks and the injected-noise CPU path. The Python reference generator records versions and the source-file hashes of the upstream scheduler, sampler and solvers. Trained-model quality and accelerator execution require separate comparisons.

The public Swift sampler also runs each solver with both an explicit timeline and a generated EDM grid. For each timeline the driver requests the final state, an empty selection, an unsorted selection with a duplicate, and every transition. All 32 combinations passed. The largest absolute difference versus the saved upstream states was 2.3841858e-7. The driver checks the order and number of injected noise draws and rejection of out-of-range indices before the first model evaluation.

## CorrDiff residual trajectory

The public `sampleResidual` method on the CorrDiff Core ML consumer accepts a 45-channel initial residual, a fixed 59-channel conditioning field and a diffusion timeline. It converts each preconditioned denoised estimate into the EDM ODE derivative and keeps the conditioning field fixed across steps. Both fields have 256 × 256 spatial sites. Their channel values must already be in model coordinates.

To reproduce the three-step Euler comparison, set `model` to the local compiled CorrDiff diffusion model and `python` to the PhysicsNeMo 2.1.1 / coremltools 9 environment's Python executable. The Swift and Python processes run the same Core ML graph. The Python process uses NVIDIA's x0-to-score conversion and sampler. This isolates the consumer and sampler from any discrepancy between Core ML and an original PyTorch checkpoint. Inputs are synthetic.

```sh
work=$(mktemp -d)
src=SwiftPackage/Sources/AppleSiliconPhysics
cat "$src/DiffusionTimeGrid.swift" "$src/DiffusionSolvers.swift" "$src/DiffusionSampler.swift" \
    "$src/NVIDIA_CorrDiff_174M_Diffusion.swift" "$src/CorrDiffSampling.swift" \
    Tools/check_corrdiff_sampling.swift > "$work/check.swift"
swift -O "$work/check.swift" "$model" "$work"
"$python" Tools/check_corrdiff_sampling.py "$model" "$work" "$work/receipt.json"
```

## Restoring CorrDiff neighborhood attention

The legacy export evaluates unmasked global attention. The repair tool reads the released package and writes a separate candidate, replacing those 16 operations with query bands. Every query retains the checkpoint's shifted 23 × 23 neighborhood, including along image edges. The compiler shares repeated masks across blocks.

With the original package in `source`, a fresh directory in `work`, the task interpreter in `python` and the NATTEN v0.21.5 source checkout in `natten`, run:

```sh
"$python" Tools/restore_corrdiff_attention.py "$source" "$work/CorrDiffLocal.mlpackage"
xcrun coremlcompiler compile "$work/CorrDiffLocal.mlpackage" "$work"
mkdir "$work/local-states"
swift -O "$work/check.swift" "$work/CorrDiffLocal.mlmodelc" "$work/local-states"
"$python" Tools/check_corrdiff_neighborhood.py "$work/CorrDiffLocal.mlmodelc" "$natten" "$work/local-states" "$work/mask-receipt.json"
```

Generate `check.swift` using the preceding CorrDiff consumer command. The verifier reads masks from the compiled weight blob and checks all query/key memberships against the pinned NATTEN coordinate predicate. Its receipt also records all three Swift outputs. Full denoiser parity with the source checkpoint requires an independent forward comparison.

For independent PyTorch validation, run the following after collecting both Swift trajectories. Set `source22` to the PhysicsNeMo v2.2.0 checkout (a0782297), `checkpoint` to the publisher's COSMO-REA6 diffusion.mdlus, and `legacy_states` to the directory with the legacy Swift outputs. The checkpoint metadata identifies 2.2.0a0. The v2.2.0 release loader reconstructs its 174,055,092-parameter model. The comparison keeps NVIDIA's RoPE, projections, modulation and preconditioner; the local attention primitive uses the pinned NATTEN membership function and PyTorch FP32 SDPA on MPS.

```sh
PYTHONPATH="$source22" "$python" Tools/check_corrdiff_checkpoint.py "$source22" "$checkpoint" "$natten" "$work/local-states" "$legacy_states" "$work/checkpoint-receipt.json"
```
