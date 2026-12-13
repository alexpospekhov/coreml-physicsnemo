# HybridMeshGraphNet

The native Swift library takes named mesh and world edge streams over the same node domain. Each stream has its own encoder and residual edge updates. The node update combines messages in mesh-then-world order. Mean aggregation divides by the total incoming degree across both streams. Parallel edges and self-loops retain their original multiplicity. The external MeshGraphClient accepts caller-supplied connectivity or can construct proximity edges from current positions.

MeshContactFeatures partitions space into radius-sized bins and checks Euclidean distance in the 27 neighboring bins. Equal-radius pairs are included. It excludes self-pairs and existing directed mesh pairs. The graph preserves original node order, and returns world pairs in source/destination order. Mesh edge features concatenate normalized reference and current displacement/distance. World features use normalized current displacement/distance twice, following the pinned example.

## Evidence

Five FP32 configurations cover sum and mean aggregation, isolated vertices, duplicate edges, and either or both edge families empty. The checks compare predictions, node and both edge gradients, and every named parameter gradient on CPU and GPU. The separate Swift client saves and restores weights, creates new weights by seed, and matches original PyTorch with those weights. Independent permutations of both edge streams preserve the predictions and correctly permute edge adjoints. [Numerical comparisons](../../Docs/Compatibility/HYBRID_MESHGRAPH_REGRESSION.json)

The real-geometry case uses the first record of the publisher's deforming_plate test split. Its 1,305 nodes and 4,018 tetrahedra yield 12,934 directed mesh edges. The source generation, SHA-256, CRC checks, raw inputs and reference-output hashes are recorded. At frames 0, 199 and 399, radius 0.03 yields 18,924, 17,358 and 18,952 directed world edges respectively. Connectivity from the native search exactly matched the reference on each frame. With fixed nontrivial normalization values, the maximum absolute difference across edge features was 8.95e-8. The 15-round, width-128 model ran directly from geometry; maximum output deviation from the original was 9.24e-7 across all three frames. Additional controls exercise equality at the cutoff, coincident distinct nodes, negative coordinates and empty contact sets. This comparison uses seeded weights. Physical prediction quality for a trained deformation model remains unmeasured. [Case and native contact receipt](../../Docs/Compatibility/HYBRID_MESHGRAPH_PLATE.json) · [Original helper](https://github.com/NVIDIA/physicsnemo/blob/v2.1.1/examples/structural_mechanics/deforming_plate/helpers.py)

## Reproduction

Use the v2.0 project-local PyG/torch-scatter/tfrecord environment described in the MeshGraphNet recipe. Set TORCH_COMPILE_DISABLE=1 for the eager reference and build MeshGraphClient for arm64 macOS. The public data download uses the first CRC-verified TFRecord only.

```sh
"$PY" Tools/hybrid_meshgraph_reference.py reference /tmp/hybrid-cases
cmp Fixtures/HybridMeshGraphNet/manifest.json /tmp/hybrid-cases/manifest.json
"$PY" Tools/check_hybrid_meshgraph.py "$CLIENT" /tmp/hybrid-cases /tmp/hybrid-parity.json
"$PY" Tools/hybrid_plate.py prepare "$UPSTREAM" /tmp/deforming-plate
"$PY" Tools/hybrid_plate.py compare "$CLIENT" /tmp/deforming-plate /tmp/hybrid-plate-result.json --contacts
```

For a compatible external PhysicsNeMo .mdlus, use the converter's convert subcommand with the original checksum. The local HF Dataset staging recipe includes the seeded model/inputs/outputs and measured receipts as regression artifacts.
