# StormCast CONUS high on Apple Silicon

The publisher's high-noise checkpoint contains an EDM preconditioner, two conditioning inputs and a 16-block DiT. The native-size token grid is 256 × 448. The export restores the original state strictly into PhysicsNeMo 2.1.1 using the torch LayerNorm backend. Tiling bounds the working set of each attention operation. Each query sees the checkpoint's 31 × 31 shifted neighborhood. The graph retains the learned positional embedding for the whole domain.

The client executes one full FP32 denoiser call using a 99-channel state, 129 conditioning channels, sigma 8 for the high checkpoint and a two-element annual phase vector. All spatial channels cover 1024 × 1792 sites. The checker compares a deterministic normalized field to PyTorch on MPS using the original EDM and condition-wrapper classes and the NATTEN predicate. This control evaluates a single high-noise checkpoint; a complete StormCast forecast also needs low-noise variable groups, meteorological preprocessing and sampling.

Run from the repository root in the task's PhysicsNeMo 2.1.1 and coreai-torch environment:

```sh
xcrun swiftc -O -target arm64-apple-macos27.0 Examples/CoreAIStormCastClient/main.swift -o /tmp/StormCastClient
python Tools/coreai_stormcast.py export StormCastCONUS-high.mdlus NATTEN_SOURCE FRESH_OUTPUT
python Tools/coreai_stormcast.py check StormCastCONUS-high.mdlus NATTEN_SOURCE FRESH_OUTPUT --client /tmp/StormCastClient
```

The checker expects NATTEN v0.21.5. The earlier 256 × 256 Core ML preview has different spatial and attention semantics. [Publisher checkpoint](https://huggingface.co/nvidia/stormcast-conus/blob/bc8dd783f96fe0fa75fcff5bb67f66b549a5299f/StormCastCONUS-high.mdlus) · [Preview audit](../../Docs/Compatibility/STORMCAST_PREVIEW_AUDIT.json)

The optional `--metal` export uses a custom Core AI Metal kernel for neighborhood attention on this M3 Max, with 32 lanes and two channels per lane. The independent kernel control uses a small rectangular grid and checks every output against a direct PyTorch calculation. Compile `check_attention.swift` and run `python Tools/check_coreai_local_attention.py CLIENT FRESH_OUTPUT` to reproduce it. This layer check alone does not establish full-model parity.

### First-block comparison

`python Tools/diagnose_stormcast_block.py CHECKPOINT NATTEN_SOURCE CLIENT INPUT_DIRECTORY NEW_OUTPUT` exports a separate diagnostic asset with the complete first transformer block. It reuses the high-noise run's full-resolution state, weather, time and conditioning vector. Five token IDs sample the start and end of rows, an interior token and the last token. The tool returns all 768 features at each selected token, together with the global conditioning embedding and four EDM coefficients. A reference run on MPS uses the publisher's neighborhood predicate. The diagnostic asset has its own specialization; the probe errors do not bound the error in every token of the full graph.

The high/low model names refer to diffusion noise level. Earth2Studio routes sigma values of 3 or larger to the high checkpoint and combines three variable-group models below 3. The conditioning vector is the sine and cosine of the annual phase. The original sigma 0.5 diagnostic of the high model lies outside this routing range. The in-range control uses sigma 8 and phase [0,1]. [Publisher routing configuration](https://huggingface.co/nvidia/stormcast-conus/blob/bc8dd783f96fe0fa75fcff5bb67f66b549a5299f/model.yaml) · [Publisher routing implementation](https://github.com/NVIDIA/earth2studio/blob/324b74ed2644d212be69bc1bff94482a0cc5480b/earth2studio/models/px/stormcastconus.py)
