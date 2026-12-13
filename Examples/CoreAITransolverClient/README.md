# Transolver in Swift using Core AI

Build the client on Apple Silicon with a macOS 27 SDK and run it with a source model or compatible compiled specialization. It loads the named function once, creates typed FP16 NDArrays from the two packed inputs, runs the function asynchronously and writes the physical-field prediction in standardized FP32 coordinates. The evaluation tool applies the release's physical decoding statistics before calculating MAE.

```sh
xcrun swiftc -O -target arm64-apple-macos27.0 Examples/CoreAITransolverClient/main.swift -o /tmp/TransolverClient
/tmp/TransolverClient Transolver-Volume.aimodel volume fx.f16 embedding.f16 standardized.f32
python Tools/check_coreai_transolver.py CHECKPOINT RELEASE /tmp/TransolverClient FRESH_DIRECTORY --domain volume
```

The evaluator requires the task's PhysicsNeMo 2.1.1 and coreai-torch environment. Repeat with the corresponding Surface checkpoint and `--domain surface`. Each export targets one attention context of 1,024 points. Inputs use the release's sample order. The Swift output has four channels for Surface and five for Volume. The reference executes the original PyTorch model from the verified checkpoint for each case. Twelve CPU threads reproduce the archived reference reduction order. Recorded errors characterize these cases; speed and actual ANE placement require separate profiling.

Apple's integration article documents specialization and caching, named function lookup, NDArray types, and output access. [Apple Core AI integration guide](https://developer.apple.com/documentation/coreai/integrating-on-device-ai-models-in-your-app-with-core-ai)
