# Fourier neural operator on Apple Silicon

`FourierNeuralOperator` implements FP32 inference and differentiation for PhysicsNeMo 2.1.1 FNO on one- through four-dimensional grids. Inputs/outputs use [batch, channels, spatial dimensions...]. The spectral layers apply a real FFT, mix input/output channels in each retained frequency band with complex weights, accumulate padded bands and apply the inverse FFT with the explicit original lengths. The implementation preserves the upstream ordering of the eight 4D bands and additive overlap of bands. It optionally lifts coordinate features, applies pointwise skip convolutions, removes padding and decodes each point with the learned MLP.

The state uses NVIDIA parameter names and row-major shapes; complex weights have a final axis of size two. Supported activation names are gelu, silu, relu, tanh and identity. Physical padding supports constant, reflect, replicate and circular (within each mode's range). Model construction accepts a seed or loaded state. The public MLX call accepts trainable parameter overrides for composition with differentiable downstream code. Frozen tensors remain available to the forward computation. Original 2D lift biases are frozen.

## Convert, load and run

Use the existing PhysicsNeMo 2.1.1 / PyTorch 2.10.0 environment. The conversion requires an independently obtained original SHA-256. The destination may be JSON for inspection or safetensors for binary interchange. Safetensors metadata records the format version, native architecture options and frozen names. For example, set UPSTREAM to the pinned checkout and run from the Apple repository root:

```sh
"$PY" Tools/fno_reference.py convert "$UPSTREAM/test/models/fno/data/fno_2d_checkpoint.mdlus" \
    33c36ad760083c322cb213fa226c30db81db3a3ea50135c07d06416746b12120 \
    /tmp/fno-2d.safetensors
```

A Swift package can import PhysicsNeMoTraining and MLX, call `try FourierNeuralOperator(contentsOf: url)`, and pass an FP32 MLXArray with the stated axes. The output remains an MLXArray. The pullback accepts a FloatTensor input and an output-shaped cotangent; it returns the forward output, scalar contraction and gradients keyed by upstream names. The standalone [FNOClient](../../Examples/FNOClient/Sources/FNOClient/main.swift) also exercises serialization, seeded construction and replacing a decoder parameter from an external client.

## Evidence

The four small checkpoint files are NVIDIA's official regression-test assets, not task-trained scientific validation cases. Additional seeded 2D configurations exercise two spectral blocks, two decoder hidden layers, overlapping frequency ranges, unequal mode counts and four padding policies. Each tested input is synthetic. The CPU reference checks the input derivative against a central finite difference. Per-element FP32 tolerances were frozen before Apple comparison (atol 3e-6, rtol 4e-5).

Build the FNOClient scheme in Examples/FNOClient for arm64 macOS. Rebuild reference files in a fresh directory and run both independent checks:

```sh
"$PY" Tools/fno_reference.py reference "$UPSTREAM" /tmp/fno-cases
cmp Fixtures/FNO/manifest.json /tmp/fno-cases/manifest.json
python3 Tools/check_fno_client.py "$CLIENT" /tmp/fno-cases /tmp/fno-numerical.json
"$PY" Tools/check_fno_interop.py "$CLIENT" "$UPSTREAM" /tmp/fno-cases /tmp/fno-binary.json
```

The numerical checker runs eight configurations on both requested MLX devices. It compares every element of the output, input gradient and each trainable weight gradient and verifies exact checkpoint round-trip. The binary checker exports each original to safetensors in Python, reloads and writes it in Swift, and compares every resulting weight in Python. It then sends Swift-initialized weights back to the original FNO, checks repeated seeds, and compares forward/backward on two different grid shapes. Timing and hardware placement are separate from these conformance results. Scientific accuracy needs a task checkpoint, its input normalization and independent physical fields. [NVIDIA model and test data](https://github.com/NVIDIA/physicsnemo/tree/v2.1.1/test/models/fno) · [Numerical receipt](../../Docs/Compatibility/FNO_REGRESSION.json) · [Binary interop receipt](../../Docs/Compatibility/FNO_INTEROP.json)
