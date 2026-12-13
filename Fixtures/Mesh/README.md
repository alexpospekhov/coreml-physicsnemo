# PhysicsNeMo mesh conformance inputs

The two compact road-car patches derive from *DrivAerML: High-Fidelity Computational Fluid Dynamics Dataset for Road-Car External Aerodynamics* by N. Ashton and coauthors, revision 5d448b209bf654503c64ce7261c34fa125f46392, distributed under CC BY-SA 4.0. The derived run_1.json and run_197.json are distributed under the same licence. Changes consist of selecting 16 contiguous native polygons per run with PCG64 seed 1491, triangulating with VTK, compacting vertex numbering and duplicating each parent polygon's time-averaged pressure and wall shear onto its constituent triangles. Each file records the case ID, publisher split, original vertex IDs, parent polygon IDs, exact VTP source URL and SHA-256. Coordinates are metres. The case reference density is 1 kg/m³. These patches test geometry and field association. Their limited coverage does not estimate whole-vehicle forces. [Publisher](https://huggingface.co/datasets/neashton/drivaerml/tree/5d448b209bf654503c64ce7261c34fa125f46392) · [Licence](https://creativecommons.org/licenses/by-sa/4.0/) · [Paper](https://arxiv.org/abs/2408.11969)

First generate caller-owned inputs using the pinned v2.0 Python environment. The upstream checkout supplies NVIDIA's published two-triangle golden file; the script creates additional edge, folded surface and tetrahedral cases and the two patches. The .pmsh directories use the original Mesh.save serialization. Expected values come from Mesh.load on those directories, including oriented cell and weighted point normals for codimension one, topology, cell measures, basis gradients, conversion between point/cell data and field integration.

```sh
"$PY" Tools/mesh_reference.py /path/to/physicsnemo-v2.1.1 /tmp/mesh-reference
python3 Tools/check_mesh_client.py /path/to/physics-mesh /tmp/mesh-reference /tmp/native-mesh-results.json
```

To reconstruct the source patches, use the pvpython supplied by ParaView and pass the pinned DrivAerML data root and split manifest:

```sh
"$PVPYTHON" Tools/extract_mesh_patch.py "$DATA_REV" "$SPLITS" 1 /tmp/run_1.json
"$PVPYTHON" Tools/extract_mesh_patch.py "$DATA_REV" "$SPLITS" 197 /tmp/run_197.json
```

The initial native reader targets CPU TensorDict directories with float32, float64, int32 or int64 tensors. Integer field IDs retain their integer type. Geometry uses double-precision arithmetic; normals and derivatives have additional dimension and nondegeneracy constraints in the library. The compact CLI emits complete arrays for conformance checks. The spatial index supports nearest-centroid queries and barycentric containment on nondegenerate simplices. The dataset path includes uniform CPU sampling, stacking and concatenation. General remeshing, tensor-field transforms, rank-deficient barycentric solves, weighted/Poisson sampling and GPU mesh operators still require separate implementations or checks.


## Native pipeline results

On an arm64 M3 Max, the external CLI loaded six caller-supplied PMesh directories from TensorDict memmaps. It reproduced the original field associations, cell topology, measures, normals, basis derivatives, transfers and integrals; it rejected a truncated point tensor. The second check exercised 22 query positions, P0 and P1 interpolation, shared-cell mean and ambiguity handling, nearest-centroid distance/projection, boundary extraction, an affine geometry transform and local P1 gradients. Missing and ambiguous values use the same NaN locations as the upstream policy. The two actual CFD patches contributed 96 total nodes for concatenation, and each contributed seven uniformly sampled, seed-matched original IDs for stacking. The MSE and RMSE checks compare scalar and per-axis reductions. The metrics use controlled perturbations of the selected coordinates, not model accuracy scores.

[Geometry and reader measurements](../../Docs/Compatibility/MESH_GEOMETRY.json) · [Pipeline measurements and selected IDs](../../Docs/Compatibility/MESH_PIPELINE.json)

From the repository root, use the pinned Python environment and a fresh directory for each generated artifact:

```sh
"$PY" Tools/mesh_pipeline_reference.py /tmp/mesh-reference /tmp/mesh-query-controls
python3 Tools/check_mesh_pipeline.py /path/to/physics-mesh /tmp/mesh-reference /tmp/mesh-query-controls /tmp/mesh-pipeline-result.json
```
## Bi-stride pooling

`physics-mesh bistride graph.json` accepts `positions` as a node-by-coordinate array, `edges` as two directed COO rows, `coordinateDtype` as `float32` or `float64`, and an integer `levels`. Its JSON result contains the original edge list, the coarser edge lists in canonical sender/receiver order and the sorted retained node IDs relative to each preceding level.

The eight controls include both coordinate types, ties, directed reachability, disconnected and edgeless graphs, duplicate edges and self-loops. A three-level hierarchy for the first DeepMind cylinder test trajectory has 1,923, 954, 472 and 233 nodes. The verifier compares every retained ID and the complete directed edge sets at each resolution. Its recorded sparse-multiply backend is available in the receipt. Run `Tools/check_bistride_hierarchy.py CLIENT CYLINDER_DIRECTORY NEW_RECEIPT` in the graph reference environment. [Results](../../Docs/Compatibility/BISTRIDE_HIERARCHY.json)
