# MeshGraphNet FP32 on Apple Silicon

MeshGraphNetwork reads the upstream node, edge, processor and decoder MLP parameter names. DirectedMeshGraph uses ordered COO endpoints and an explicit node count, including isolated nodes. Both concatenated and split first-edge projections, residual edge and node updates, sum/mean aggregation and autodiff are exercised. Five numerical cases on CPU and GPU compare predictions, cotangent loss, node and edge feature gradients and every parameter gradient. They include a graph with zero edges, self-loops, duplicate messages and reordered edges. The external Swift client supports binary checkpoint round-trip and seeded construction. [Numerical checks](../../Docs/Compatibility/MESHGRAPH_REGRESSION.json)

## Trained cylinder-flow checkpoint

The NGC archive contains model/optimizer state for epoch 24. A 15-round configuration loads strictly in PhysicsNeMo 2.1.1 after parameter renaming and a channel permutation of the first edge weight in each round. The original edge input order is source, destination, edge; v2 uses edge, source, destination. A literal evaluation of the legacy formulas checks this migration before export. [NVIDIA catalogue](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/modulus/models/modulus_ns_meshgraphnet) · [Legacy network](https://github.com/NVIDIA/physicsnemo/blob/v0.1.0/modulus/models/meshgraphnet/meshgraphnet.py)

The archive omits the original normalization files. Tools/vortex_meshgraph.py reconstructs them from the first 400 training trajectories, first 300 frames, giving each trajectory equal weight and using seeded training-only velocity noise (0.02, seed 1493). Exact recovery of the unpublished training noise realization is unverified. Reported model and simulator comparisons are conditional on these statistics. There is no parameter training in this calculation. [Historical recipe](https://github.com/NVIDIA/physicsnemo/blob/b21a64635334704a29bfb23cebebce7a7c834401/examples/cfd/vortex_shedding_mgn/config-defaults.yaml)

The first publisher test trajectory has 1,923 nodes and 11,070 directed edges. From frames 0 and 299, each backend advances its own velocity for 16 steps. Types 0 and 5 receive velocity updates; next-frame pressure is decoded at every node. Reporting covers horizons 1/4/16, all nodes and the update subset. Values use native dataset units, time step 0.01; the publisher metadata supplies no pressure-to-Pa conversion. All original TFRecords are verified by masked CRC32C and identified by split, object generation, offset and SHA-256. [Publisher data recipe](https://github.com/google-deepmind/deepmind-research/blob/master/meshgraphnets/download_dataset.sh) · [Scores](../../Docs/Compatibility/MESHGRAPH_CYLINDER_ERRORS.csv)

## Reproduction

Use the original pinned PyTorch environment with project-local torch-geometric 2.7.0, torch-scatter 2.1.2 (PyG CPU wheel for torch 2.10), tfrecord 1.14.6, crc32c 2.8 and their dependencies. Set TORCH_COMPILE_DISABLE=1 for eager reference execution. Build the MeshGraphClient scheme from Examples/MeshGraphClient. Place the original NGC vortex_shedding_mgn.zip under DATA as ngc.zip, and the DeepMind cylinder_flow/meta.json alongside it.

```sh
"$PY" Tools/meshgraph_reference.py reference /tmp/mgn-cases
"$PY" Tools/check_meshgraph_client.py "$CLIENT" /tmp/mgn-cases /tmp/mgn-parity.json
"$PY" Tools/meshgraph_reference.py convert-ngc "$DATA/ngc.zip" "$DATA/model.safetensors"
"$PY" Tools/cylinder_flow_records.py "$DATA"
"$PY" Tools/vortex_meshgraph.py statistics "$DATA"
"$PY" Tools/vortex_meshgraph.py pytorch "$DATA"
"$PY" Tools/vortex_meshgraph.py swift "$DATA" --client "$CLIENT"
"$PY" Tools/vortex_meshgraph.py score "$DATA" --output /tmp/mgn-errors.csv
```
