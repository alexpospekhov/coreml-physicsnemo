# MeshGraphKAN on Apple Silicon

`MeshGraphNetwork` selects the Fourier node encoder when `MeshGraphConfiguration.nodeHarmonics` is set. Its trainable cosine and sine coefficients use NVIDIA's layout `[2, output, input, harmonics]`. Encoded nodes pass through the MeshGraphNet processor and decoder. The checkpoint schema is `PhysicsNeMo.MeshGraphKAN.1`.

## Measured configurations

The five FP32 controls use 1, 3, 5, 7 and 4 harmonics. They cover sum and mean aggregation, split and concatenated edge projections, repeated edges, isolated nodes and an empty edge set. The Swift client imports PyTorch weights, saves and reloads them, and compares predictions, the scalar loss, both input gradients and all parameter gradients on CPU and GPU. It also initializes weights in Swift and loads them strictly in PyTorch. [Numerical results](../../Docs/Compatibility/MESHGRAPHKAN_REGRESSION.json)

For the Muncie example, the NVIDIA dataset loader reads river events H1 and H500 from the publisher's ZIP with its normalization statistics. Both IDs occur in the supplied training list. Each backend advances its own state for three steps on 4,787 nodes and 19,148 directed edges. The weights are initialized with seed 1493. This experiment measures agreement of the normalized depth and volume trajectories. [Case results and input identities](../../Docs/Compatibility/MESHGRAPHKAN_MUNCIE.json) · [Publisher dataset](https://zenodo.org/records/14969507)

## Reproduce

Use PhysicsNeMo 2.1.1, torch 2.10.0, PyG 2.7.0 and the arm64 MeshGraphClient executable built from `Examples/MeshGraphClient`. In the repository root, set `PY` to the Python executable, `CLIENT` to the absolute path of the native client, and `WORK` to a fresh working directory.

```sh
mkdir -p "$WORK"
"$PY" Tools/meshgraph_reference.py reference "$WORK/controls" --kan
"$PY" Tools/check_meshgraph_client.py "$CLIENT" "$WORK/controls" "$WORK/control-results.json"
"$PY" Tools/hydrographkan_data.py "$WORK/muncie"
"$PY" Tools/hydrographkan.py "$WORK" "$CLIENT" "$WORK/muncie-results.json"
```
