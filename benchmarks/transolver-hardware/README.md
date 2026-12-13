# M3 Max and CUDA comparison for Transolver Surface

The workload is one 1,024-point attention context from DrivAerML run_197. The Swift worker packs FP16 features once, warms the trained model and times synchronous in-memory prediction. The release package digest and case digest are in the Apple receipt. Loading, compilation, feature preparation and visualization are excluded.

Run `python apple.py COMPILED_MODEL run_197.json NEW_DIRECTORY` on the Mac with macmon installed. It records nine windows in balanced order and retains the measurements for each prediction and raw power samples. Each power figure is an estimate from samples inside the inference window. Gross system power includes display and concurrent host activity. The three policy labels are cpuAndNeuralEngine, cpuAndGPU and all. They describe the permitted hardware. [Apple compute units](https://developer.apple.com/documentation/coreml/mlcomputeunits)

For the CUDA side, run `python cuda.py SURFACE_CHECKPOINT run_197.json result.json` in a CUDA-enabled PhysicsNeMo 2.1.1 environment with the NVIDIA NVML Python bindings. Use a dedicated GPU. The runner uses the export's fixed-shape PyTorch operator graph, FP16 weights and FP16 input rounding, and synchronizes each prediction. It reads the physical device's cumulative energy counter before and after each trial. CUDA timing and board energy are pending a runner. NVML board joules and Mac whole-system joules have different measurement boundaries. A system energy ratio requires comparable host or wall-power measurements on both machines. [NVIDIA NVML device queries](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html)

## First M3 Max result

| Core ML policy | Warm latency, ms | Gross system J/prediction | Range across three windows, J/prediction |
|---|---:|---:|---:|
| CPU + Neural Engine | 37.54 | 2.405 | 1.815–2.406 |
| CPU + GPU | 9.40 | 0.788 | 0.784–0.914 |
| All compute units | 9.37 | 0.814 | 0.760–0.940 |

Each headline value is the median of three trial-level measurements. The timed workload used batch size one, 2,867 predictions in total, and four warmups per process. The system sensor can vary with other work on the Mac. The GPU and all-policy energy ranges overlap. The reference maximum absolute differences were 0.427 and 0.630 standardized output units for the Neural Engine and GPU policies respectively; speed comparisons alone do not establish equivalent field accuracy. Per-window rail readings show approximately 3.3 W of ANE activity in the Neural Engine policy and approximately 32–33 W on the GPU rail in the all policy.

[Structured results](m3-max.json) · [Per-prediction latency](prediction-times.csv) · [Power samples](power-samples.csv)

## Concurrent requests on M3 Max

Independent warm Swift processes evaluate the same pinned case. Each process owns its model instance. A barrier aligns a four-second common measurement window. Counts include completed batch-one predictions in the window. The coordinator samples gross system and processor rail power. Each row is the median of three balanced trials. Work is parallelized across independent requests, so throughput is distinct from single-request latency.

| Sweep | GPU-policy workers | ANE-policy workers | Predictions/s | System J/prediction |
|---|---:|---:|---:|---:|
| 1 | 1 | 0 | 106.25 | 1.041 |
| 1 | 2 | 0 | 142.25 | 0.880 |
| 1 | 1 | 1 | 130.75 | 0.865 |
| 2 | 2 | 0 | 92.50 | 0.932 |
| 2 | 3 | 0 | 93.75 | 0.999 |
| 2 | 2 | 1 | 105.50 | 0.872 |

In sweep 1 the mixed pair added 23% throughput over a single GPU worker. Two GPU workers were faster in that sweep. In mixed windows the sampled ANE rail averaged 3.32–3.33 W while the GPU rail averaged 33.24–35.38 W. The two-GPU baseline fell from 142.25 to 92.50 predictions/s across the sweeps. Background ANE power appeared even in the second sweep's GPU-only trials. This variability limits conclusions about the optimum worker count and small energy differences. Per-operation cross-device placement inside an individual prediction was outside this experiment.

The pressure MAE against source PyTorch was 3.83 Pa for the ANE policy and 1.77 Pa for GPU. Against CFD at those same sites it was 164.97 and 164.15 Pa, respectively. The GPU and all policies produced byte-identical fields in the separate correctness run.

Compile the worker with `xcrun swiftc -O measure.swift -o probe`. Run `python concurrent_workers.py ./probe COMPILED_MODEL run_197.json NEW_DIRECTORY` (supply an absolute worker path), then repeat with a new directory and `--gpu-streams 2`. [All 18 windows](m3-max-concurrent.json) · [Physical-field comparisons](m3-max-fields.json) · [CUDA runner instructions](cuda-runner.md)

## Input preparation in the Swift SDK

The Surface and Volume consumers normalize three coordinates with SIMD, assemble the channel order in contiguous FP32 buffers, then use Accelerate's planar FP32-to-FP16 conversion for compatible Core ML layouts. The FP32 path copies rows and the general fallback uses the strides supplied by Core ML. The old implementation boxed and stored each element with NSNumber. [Apple vImage conversion](https://developer.apple.com/documentation/accelerate/vimageconvert_planarftoplanar16f(_:_:_:)) · [Core ML buffer strides](https://developer.apple.com/documentation/coreml/mlmultiarray/withunsafemutablebytes(_:))

Four case/domain inputs agreed bit-for-bit with SDK revision 47db9d1 (34,816 FP16 values). On this M3 Max the median preparation time dropped from 1.27–1.47 ms to 0.015–0.016 ms across the four controls. In six alternating paired windows for run_197 Surface, preparation plus synchronous GPU-eligible prediction took 11.36 ms before and 11.46 ms after. The other three comparisons ranged from 1.54 ms faster to 0.11 ms slower. This qualifies the reduction in preparation cost. A consistent whole-request speedup or energy reduction remains unproven. These windows exclude model load, case-file parsing, result decoding and rendering.

Run `python check_packing.py RELEASE_DIRECTORY receipt.json` with the local Transolver Surface/Volume release. The harness compiles both implementations into one optimized worker. Each packing window uses 100 calls. Each combined window uses 8 warmups and 32 measured calls. An earlier short-window experiment with four initial warmups and 16 calls per window gave slower combined results for the vector version on all four inputs. [Warmed comparison](packing-m3-max.json) · [Initial short windows](packing-short-windows.json)

The two input arrays produced by the CUDA runner's preparation stage match the actual Swift FP16 buffers byte-for-byte (5,120 feature values and 3,072 embedded coordinates). The source archive and the converted Core ML weight blob have separate digests. A functional smoke run of the runner graph used FP16 PyTorch MPS on the Mac. Hardware comparisons are populated from separate real recordings. The comparison tool checks source and input identity, elapsed inference windows, and the beginning/end NVML counters; board-level joules remain a separate column from gross Mac system joules. [Input parity](input-parity.json)

### Energy integration and meter scope

For a calibrated point-sampling AC power meter, compare.py accepts the two actual whole-host recordings. It interpolates to the first and last prediction timestamps, integrates watts over seconds and reports gross joules per completed prediction. The sampling records must bracket the entire trial; partial windows and excessive gaps raise an error. Without both recordings, the comparison leaves the cross-platform energy ratio empty. See the [meter CSV contract and command](cuda-runner.md#gross-system-energy-with-external-meters).

We replayed the original Mac sensor trace through this integration method. Eight windows had both endpoint samples. In the ninth, the recorder had stopped 0.128 seconds before inference ended, so the exact-window analysis excludes it. The previously reported nine-window values use in-window mean power. A new recording continues sampling after inference. Neither Mac sensor run uses an external wall meter. [Original sensor replay](m3-max-power-integration.json)
