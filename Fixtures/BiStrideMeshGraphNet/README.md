# BiStrideMeshGraphNet

The native Swift model adds geometry-dependent messages, pooling and reverse transfer to the MeshGraphNet encoder and processor. Each descending stage retains a residual feature map and node positions. The ascending stage expands retained features onto the preceding node domain, transfers them along reversed edges and adds the saved residual. Multiple passes share the same multiscale parameters as the original model.

`BiStrideConfiguration` specifies the base graph model, spatial dimensions, mesh levels, hidden layers in each multiscale MLP, and the number of passes. Construct a `BiStridePooling` with directed COO edge lists at each level and retained IDs relative to the previous level. A separate `physics-mesh bistride` command can build this hierarchy from coordinates. The prediction API accepts different base message and level-zero edge lists. Its pullback returns node, edge, position and named parameter gradients. Checkpoints use `PhysicsNeMo.BiStrideMeshGraphNet.1` metadata.

## Evidence

Five seeded FP32 configurations cover depths 0/1/2, pass counts 0/1/2, one to three spatial dimensions, sum and mean aggregation, split projections, self-loops, coincident points and repeated base edges. The external client compared the predictions and all gradients on CPU and GPU, reloaded saved tensors exactly, and loaded native-initialized weights in the original NVIDIA model. Shape and value checks apply to the rank-two model inputs in those configurations. [Numerical comparisons](../../Docs/Compatibility/BISTRIDE_REGRESSION.json)

The original PyTorch and native Swift implementations independently constructed the hierarchy of the first DeepMind cylinder-flow test mesh. The native client converted and ran an initialized 15-round, width-128 model on frames 0 and 299. Both CPU and GPU matched the reference over 1,923 nodes. The source record, graph sizes, checkpoint hashes, input hashes and normalization provenance are in the receipt. This comparison uses seeded weights and measures implementation agreement. [Cylinder results](../../Docs/Compatibility/BISTRIDE_CYLINDER.json) · [Hierarchy checks](../../Docs/Compatibility/BISTRIDE_HIERARCHY.json)

## Reproduce

In the checked-out repository, set `PY` to the reference interpreter, `MESH` to the native `physics-mesh` executable, `CLIENT` to the arm64 external MeshGraphClient, and `WORK` to a fresh directory. `CYLINDER` refers to the public test case and reconstructed training normalizers described in the MeshGraphNet fixture. [Cylinder preparation](../MeshGraphNet/README.md)

```sh
mkdir -p "$WORK"
"$PY" Tools/bistride_reference.py reference "$WORK/controls"
"$PY" Tools/bistride_reference.py check "$CLIENT" "$WORK/controls" "$WORK/comparison.json"
"$PY" Tools/bistride_cylinder.py "$CYLINDER" "$WORK/cylinder" "$MESH" "$CLIENT" "$WORK/cylinder.json"
```

`Tools/bistride_reference.py convert SOURCE.mdlus SHA256 DEST.safetensors` verifies the source digest, class and parameter keys. The standalone Swift CLI accepts the saved native checkpoint for prediction or gradient evaluation.
