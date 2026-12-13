# GraphCast message passing on Apple Silicon

`GraphCastSphere` builds the rotated unit icosahedron and refines its faces in PhysicsNeMo 2.1.1 vertex order. `GraphCastGeometry` constructs the multimesh or finest-level mesh, the grid-to-mesh radius relation, and three mesh-to-grid edges per weather-grid site. A spatial index finds the nearest face centers and mesh vertices. The edge feature vector contains the displacement in the receiver's rotated frame and its length, normalized by the maximum for that relation. The mesh node features follow the pinned PyG implementation, including its degree-valued trigonometric inputs.

Near symmetry axes, two face centroids can be equally close in FP32. New Swift geometries choose the lower face ID for an exact tie. The checkpoint converter records the original nearest-face decision for grid points whose two nearest chord distances differ by at most 0.000004 on the unit sphere. The native constructor checks every supplied override against this tolerance. This preserves the reference decoder topology across nearest-neighbor implementations.

The external MeshGraphClient imports and initializes the FP32 message-passing model, runs the grid encoder, multimesh processor and decoder, and saves safetensors. Its VJP returns the grid gradient and every named parameter gradient. A graph may be loaded from tensors or reconstructed natively from the checkpoint configuration. The rank-four input and output layouts are NCHW with batch size one.

## Reproduction

Set `PY` to a PhysicsNeMo 2.1.1 Python interpreter with torch 2.10.0, torch-geometric 2.7.0, torch-sparse 0.6.18, torch-scatter 2.1.2, scikit-learn 1.7.2 and SciPy 1.16.3. `MESH` refers to the `physics-mesh` executable and `CLIENT` to MeshGraphClient. Start from an empty `WORK` directory.

```sh
mkdir -p "$WORK"
"$PY" Tools/graphcast_geometry.py reference "$WORK/geometry"
"$PY" Tools/graphcast_geometry.py check "$MESH" "$WORK/geometry" "$WORK/geometry.json"
"$PY" Tools/graphcast_reference.py reference "$WORK/controls"
"$PY" Tools/check_graphcast_client.py "$CLIENT" "$WORK/controls" "$WORK/model.json"
```

The graph fixtures include poles, two nonuniform-grid configurations, multimesh and finest-only connectivity, one- and two-hop attention masks, and a 10-degree subsample of ERA5 coordinates. All six matched the original directed pairs. On the ERA5-coordinate grid, preserving the reference tie policy changed the chosen triangle at eight of 648 points. [Geometry evidence](../../Docs/Compatibility/GRAPHCAST_GEOMETRY.json)

The four model configurations exercise split and concatenated edge projections, one and two hidden layers, three to five processor layers, sum/mean aggregation and three activations. Geometry is recomputed in PyTorch/PyG and the backward pass uses eager autograd. All 16 CPU/GPU comparisons passed with native and pinned graphs, including reading the saved NCHW file using NumPy. The largest FP32 prediction difference on those checkpoints was 5.07e-7. [Forward and gradient evidence](../../Docs/Compatibility/GRAPHCAST_REGRESSION.json)

`graphcast_reference.py convert SOURCE.mdlus SHA256 OUTPUT.safetensors` checks the archive digest and loads the PyTorch state strictly. `graphcast-native-predict CHECKPOINT INPUT.npy OUTPUT.npy cpu|gpu` builds its graph from the saved configuration. `graphcast-predict` instead uses `geometry.safetensors` alongside the input. The interface in this fixture covers the single-device message-passing processor. The Transformer Engine graph-transformer path and distributed features require independent implementations and qualification.

`Tools/graphcast_era5.py WEATHER ASSETS CLIENT RECEIPT` replays two normalized, genuine ERA5 fields from 1 January 2018 with seeded architecture weights. It samples the original 720 × 1,440 data on the 19 × 36 model grid. The south pole uses the nearest available source row at −89.75°. The control uses four input channels and three latent model outputs. It measures numerical agreement of the implementations. [Reference implementation](https://github.com/NVIDIA/physicsnemo/tree/7e08f49f0af9af547f5834abbdcb7c486e2a4f32/physicsnemo/models/graphcast)

The eight runs on these two input fields used both devices and both graph construction paths. The maximum output difference after writing and reloading NPY was 1.68e-7. [ERA5 input provenance, checkpoint identity and measurements](../../Docs/Compatibility/GRAPHCAST_ERA5.json)
