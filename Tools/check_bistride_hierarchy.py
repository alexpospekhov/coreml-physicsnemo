"""Compare Swift bi-stride selection and coarse COO graphs with pinned PhysicsNeMo."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
from torch_geometric.data import Data
from physicsnemo.datapipes.gnn import bsms
from vortex_meshgraph import example, graph

REV = "7e08f49f0af9af547f5834abbdcb7c486e2a4f32"


def pairs(edges):
    return sorted(zip(edges[0], edges[1], strict=True))


def check(client, directory, tag, positions, edges, levels):
    positions = np.asarray(positions)
    edges = np.asarray(edges, dtype=np.int64).reshape(2, -1)
    payload = dict(positions=positions.tolist(), edges=edges.tolist(),
                   levels=levels, coordinateDtype=str(positions.dtype))
    request = directory / "graph.json"
    request.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False))
    fixture = Data(pos=torch.from_numpy(positions), edge_index=torch.from_numpy(edges), num_nodes=len(positions))
    _, expected_edges, expected_ids = bsms.BistrideMultiLayerGraph(fixture, levels).get_multi_layer_graphs()
    got = json.loads(subprocess.check_output([client, "bistride", request]))
    if len(got["edges"]) != levels+1 or got["edges"][0] != edges.tolist():
        raise ValueError(f"{tag}: base graph or layer count changed")
    if got["retained"] != [list(map(int, ids)) for ids in expected_ids]:
        raise ValueError(f"{tag}: retained node IDs differ")
    for i, (a, b) in enumerate(zip(got["edges"], expected_edges, strict=True)):
        if pairs(a) != pairs(b):
            raise ValueError(f"{tag}: coarse edge set differs at layer {i}")
        if i and list(zip(*a, strict=True)) != sorted(set(pairs(a))):
            raise ValueError(f"{tag}: noncanonical or duplicate coarse edges")
    return dict(case=tag, dtype=str(positions.dtype), levels=levels, nodes=[len(positions)]+[len(i) for i in expected_ids],
                directedEdges=[len(e[0]) for e in expected_edges], retainedIDsExact=True, edgesExactAsSets=True,
                inputSHA256=hashlib.sha256(request.read_bytes()).hexdigest())


def run(client, cylinder, receipt):
    import importlib.metadata as metadata
    if metadata.version("nvidia-physicsnemo") != "2.1.1":
        raise ValueError("Expected the 2.1.1 oracle")
    # All entries are nonnegative integral path counts. The pooling routine consumes only the nonzero pattern.
    try:
        from sparse_dot_mkl import dot_product_mkl
    except (ImportError, OSError):
        backend = "SciPy CSR multiplication in place of the optional MKL multiply"
        bsms.sparse_dot_mkl = SimpleNamespace(dot_product_mkl=lambda a, b: a @ b)
    else:
        backend = "sparse_dot_mkl"
    rng = np.random.default_rng(1493)
    cases = []
    path = [[0,1,1,2,2,3], [1,0,2,1,3,2]]
    for dtype in (np.float32, np.float64):
        positions = np.asarray([[0,0],[1,0],[2,0],[3,0]], dtype=dtype)
        cases.append(("tie-"+np.dtype(dtype).name,positions,path,3))
    cases.extend([
        ("base-only",rng.normal(size=(4,2)),path,0),
        ("singleton",np.zeros((1,3)),[[],[]],3),
        ("isolates",np.zeros((5,3),dtype="f"),[[],[]],2),
        ("directed-overlap",rng.normal(size=(8,3)),[[0,0,1,3,3,4,4,5,6],[1,1,1,2,4,1,5,3,6]],3),
        ("parallel-and-loops",rng.normal(size=(7,2)),[[0,0,1,0,1,3,4,6],[1,1,0,0,2,4,3,6]],3),
    ])
    meta=json.loads((cylinder/"meta.json").read_text())
    record=json.loads((cylinder/"test/prefix.json").read_text())["records"][0]
    data=example(cylinder,"test",record,meta)
    g=graph(data)
    cases.append(("deepmind-cylinder-test-0",data["mesh_pos"][0],g.edge_index.numpy(),3))
    with tempfile.TemporaryDirectory() as temporary:
        directory=Path(temporary)
        results=[check(client,directory,*case) for case in cases]
        invalid=[
            dict(positions=[[0.]], edges=[[0],[1]], levels=1, coordinateDtype="float32"),
            dict(positions=[[0.],[1.,2.]], edges=[[],[]], levels=1, coordinateDtype="float64"),
            dict(positions=[[0.]], edges=[[],[]], levels=-1, coordinateDtype="float64"),
        ]
        for case in invalid:
            path=directory/"bad.json";path.write_text(json.dumps(case))
            process=subprocess.run([client,"bistride",path],capture_output=True)
            if process.returncode<=0 or process.stdout:raise ValueError("Bad graph was not rejected cleanly")
    report=dict(upstream=REV, sparseProduct=backend, cylinderRecordSHA256=record["sha256"],
                clientSHA256=hashlib.sha256(client.read_bytes()).hexdigest(), invalidRejected=len(invalid),cases=results)
    with receipt.open("x") as dest:
        json.dump(report,dest,indent=2,allow_nan=False);dest.write("\n")
    print(len(results),"hierarchies matched;",results[-1]["nodes"],results[-1]["directedEdges"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("client","cylinder","receipt"):parser.add_argument(key,type=Path)
    args=parser.parse_args()
    run(args.client.resolve(),args.cylinder,args.receipt)
