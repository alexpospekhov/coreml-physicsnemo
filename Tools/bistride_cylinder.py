"""Exercise both native bi-stride entry points on a published cylinder-flow test mesh."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import save_file, load_file
from physicsnemo.models.meshgraphnet import BiStrideMeshGraphNet
from physicsnemo.datapipes.gnn import bsms
from bistride_reference import convert
from check_fno_client import digest
from vortex_meshgraph import setup, Dataset


def run(cylinder, assets, mesh_client, network_client, receipt):
    assets.mkdir(exist_ok=True, parents=True)
    data,g,stats,types,_=setup(cylinder)
    g.pos=torch.from_numpy(data["mesh_pos"][0]).float()
    cfg=dict(input_dim_nodes=6,input_dim_edges=3,output_dim=3,bistride_pos_dim=2,num_mesh_levels=3)
    torch.manual_seed(1493);torch.set_num_threads(1)
    model=BiStrideMeshGraphNet(**cfg).eval()
    original=assets/"seeded-model.mdlus";state=assets/"seeded-model.safetensors"
    if not original.exists():model.save(str(original))
    if not state.exists():convert(original,digest(original),state)
    named=dict(model.named_parameters());stored=load_file(state)
    if stored.keys()!=named.keys() or any(not torch.equal(p,stored[k]) for k,p in named.items()):
        raise ValueError("Unexpected seeded bi-stride weights")
    try:
        from sparse_dot_mkl import dot_product_mkl
    except (ImportError, OSError):
        bsms.sparse_dot_mkl=SimpleNamespace(dot_product_mkl=lambda a,b:a@b)
        backend="scipy-csr"
    else:backend="sparse_dot_mkl"
    _,oracle_edges,oracle_ids=bsms.BistrideMultiLayerGraph(g,cfg["num_mesh_levels"]).get_multi_layer_graphs()
    ref_edges=[torch.as_tensor(e,dtype=torch.long) for e in oracle_edges]
    ref_ids=[torch.as_tensor(i,dtype=torch.long) for i in oracle_ids]
    rows=[]
    with tempfile.TemporaryDirectory(dir=assets) as tmp, torch.inference_mode():
        tmp=Path(tmp);req=tmp/"graph.json"
        req.write_text(json.dumps(dict(positions=g.pos.tolist(),coordinateDtype="float32",
                                       edges=g.edge_index.tolist(),levels=cfg["num_mesh_levels"])))
        hierarchy=json.loads(subprocess.check_output([mesh_client,"bistride",req]))
        if hierarchy["retained"]!=[i.tolist() for i in ref_ids]:raise ValueError("Pool selection differs")
        for swift,py in zip(hierarchy["edges"],ref_edges,strict=True):
            if sorted(zip(*swift,strict=True))!=sorted(map(tuple,py.T.tolist())):raise ValueError("Different pooled graph")
        for frame in (0,299):
            v=torch.from_numpy(data["velocity"][frame])
            n=torch.cat([Dataset.normalize_node(v,stats["velocity_mean"],stats["velocity_std"]),types],1)
            reference=model(n,g.edge_attr,g,ref_edges,ref_ids)
            payload=dict(nodes=n,edges=g.edge_attr,positions=g.pos,edge_index=g.edge_index.int().contiguous())
            payload.update({f"level_{i}":torch.tensor(edge,dtype=torch.int32) for i,edge in enumerate(hierarchy["edges"])})
            payload.update({f"keep_{i}":torch.tensor(ids,dtype=torch.int32) for i,ids in enumerate(hierarchy["retained"])})
            inp=tmp/"features.safetensors";save_file(payload,str(inp))
            for device in ("cpu","gpu"):
                out=tmp/"result.npy"
                subprocess.run([network_client,"bistride-predict",state,inp,out,device],check=True)
                result=torch.from_numpy(np.load(out,allow_pickle=False))
                torch.testing.assert_close(result,reference,atol=4e-5,rtol=2e-4)
                rows.append(dict(frame=frame,device=device,maxAbs=(result-reference).abs().max().item(),inputSHA256=digest(inp)))
    source=json.loads((cylinder/"test/prefix.json").read_text())
    report=dict(source=source,weights="initialized with torch.manual_seed(1493)",configuration=cfg,
                originalSHA256=digest(original),stateSHA256=digest(state),upstreamSparseMultiply=backend,
                nodesPerLevel=[g.num_nodes]+[len(x) for x in ref_ids],edgesPerLevel=[e.shape[1] for e in ref_edges],
                hierarchyExactAsSets=True,strictStateEqual=True,atol=4e-5,rtol=2e-4,
                normalizedFeaturesFrom=digest(cylinder/"reconstructed-stats.json"),torch=torch.__version__,
                meshClientSHA256=digest(mesh_client),networkClientSHA256=digest(network_client),comparisons=rows)
    with receipt.open("x") as f:json.dump(report,f,indent=2,allow_nan=False);f.write("\n")
    print(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("cylinder","assets","mesh_client","network_client","receipt"):p.add_argument(key,type=Path)
    a=p.parse_args()
    run(a.cylinder,a.assets,a.mesh_client.resolve(),a.network_client.resolve(),a.receipt)
