# PhysicsNeMoTraining on Apple Silicon

Use MLX Swift 0.32.3 for the initial native FP32 dense training implementation. Both CPU and GPU device selections passed five paired forward/gradient controls on the M3 Max. The controls exercise affine multiplication, a real FFT and its gradient, repeated-index accumulation, directed edge-message aggregation with repeated destinations, and first and second derivatives of a cubic. Each process round-tripped its output and gradient through safetensors. Peak process RSS includes startup. Larger grids, fused operators, low precision and distributed execution each require independent tests.

[Device results](../Docs/Compatibility/MLX_BACKEND_PROBE.json) · [Independent PyTorch controls](../Fixtures/Primitives/reference.json)

From the Training directory, build the package with Xcode so its Metal resources accompany the executable.

```sh
xcodebuild -scheme PhysicsNeMoTraining -destination 'platform=macOS,arch=arm64' -configuration Debug -derivedDataPath /tmp/physicsnemo-dd -jobs 4 build
python3 ../Tools/check_backend.py /tmp/physicsnemo-dd/Build/Products/Debug/physics-backend-probe /tmp/physicsnemo-backend-result.json
```

Use a fresh receipt path per run. The runner continues after a failing child process and returns failure if any device/case combination fails. Device requests identify the numerical path exercised. Physical operation placement and performance require separate measurement.

## FullyConnected training and checkpoint interchange

The PhysicsNeMoTraining library exposes FullyConnected, DenseTraining and AdamConfiguration. A caller can initialize standard affine layers with seeded Xavier weights or import named FP32 weights in NVIDIA [out, in] order. DenseTraining.predict evaluates the network. DenseTraining.step differentiates mean squared error with MLX and applies bias-corrected Adam. Training mode permits updates. Evaluation mode preserves inference behavior and rejects updates. An atomic checkpoint stores configuration, parameters, device buffers, both Adam moments, learning rate, betas, epsilon, step, native random key and optional opaque source RNG state. Dense steps are deterministic. The tested configuration uses two hidden layers of width eight, four input and two output features, and SiLU. Factorized and weight-normalized layers and adaptive activations require additional implementations.

The independent Swift package under Examples/TrainingClient exposes the DenseClient scheme. Build it with Xcode for arm64 macOS. Pass the resulting executable and a fresh receipt path to Tools/check_dense_client.py. The harness runs initialization, prediction and optimizer steps in separate processes, compares six named parameter tensors, their gradients and moments with the frozen NVIDIA controls and tests damaged input. DenseClient accepts `init CONFIG CHECKPOINT`, `step CHECKPOINT BATCH NEXT RECEIPT` and `predict CHECKPOINT INPUT OUTPUT`. [Measured errors](../Docs/Compatibility/FULLY_CONNECTED_TRAINING.json) · [External client](../Examples/TrainingClient/Sources/DenseClient/main.swift)

### ONNX inference export

Run `python Tools/export_dense_onnx.py CHECKPOINT OUTPUT.onnx --batch 5` from the repository root to export a trained Swift dense checkpoint. The graph preserves the native activation and skip configuration and has a fixed batch dimension. NVIDIA's PhysicsNeMo 2.1.1 export helper produces the model. The converter validates the serialized graph before writing it. Use the Swift checkpoint to resume Adam training.

Run `python Tools/check_dense_onnx.py PATH_TO_DenseClient FRESH_WORK_DIRECTORY RECEIPT.json` to repeat the end-to-end comparison. Each of four models takes one native Adam update, exports its trained weights and runs inference on two input batches. The check uses the upstream CPU ONNX Runtime inference helper and compares both Swift and ONNX outputs with the strictly restored PyTorch model. Dependency versions, artifact hashes and per-input errors are recorded in the [ONNX receipt](../Docs/Compatibility/DENSE_ONNX.json).
