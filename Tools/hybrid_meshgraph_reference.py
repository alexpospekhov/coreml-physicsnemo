"""HybridMeshGraphNet: paired edge streams, original PyG forward, and all VJPs."""
import argparse
import io
import json
import hashlib
from pathlib import Path
import zipfile

import torch
from torch_geometric.data import Data
from safetensors.torch import save_file
from physicsnemo.models.meshgraphnet import HybridMeshGraphNet
from fno_reference import encoded,write
from meshgraph_reference import configuration


def export(cfg,model,path):
    save_file({k:t.detach().contiguous() for k,t in model.named_parameters()},str(path),metadata={
        "schema":"PhysicsNeMo.HybridMeshGraphNet.1","configuration":json.dumps(configuration(cfg),sort_keys=True)})


def generate(out,tag,cfg,mesh,world,seed):
    torch.manual_seed(seed)
    m=HybridMeshGraphNet(**cfg).eval()
    n=torch.randn(9,cfg["input_dim_nodes"],requires_grad=True)
    e,w=[torch.randn(len(src),cfg["input_dim_edges"],requires_grad=True) for src,_ in (mesh,world)]
    def evaluate(n,e,w,m_edges,w_edges):
        ij=torch.tensor([m_edges[0]+w_edges[0],m_edges[1]+w_edges[1]],dtype=torch.long)
        return m(n,e,w,Data(edge_index=ij,num_nodes=len(n)))
    y=evaluate(n,e,w,mesh,world)
    q=torch.randn_like(y)/y.numel()**.5
    loss=(y*q).sum();loss.backward()
    with torch.no_grad():
        # Simultaneous perturbation of nodes and both edge feature banks.
        directions=[torch.randn_like(x) for x in (n,e,w)]
        def perturbed(sign):
            return evaluate(*(x+sign*delta for x,delta in zip((n,e,w),directions,strict=True)),mesh,world)
        eps=.0005
        fd=((perturbed(eps)-perturbed(-eps))*q).sum()/(2*eps)
        ad=sum((x.grad*delta).sum() for x,delta in zip((n,e,w),directions,strict=True))
        if cfg["mlp_activation_fn"]!="relu":torch.testing.assert_close(fd,ad,atol=2e-3,rtol=.01)
    folder=out/tag;folder.mkdir()
    export(cfg,m,folder/"state.safetensors")
    req=dict(nodes=encoded(n),meshEdges=encoded(e),worldEdges=encoded(w),cotangent=encoded(q),
             meshSources=mesh[0],meshDestinations=mesh[1],worldSources=world[0],worldDestinations=world[1])
    ref=dict(prediction=encoded(y),loss=encoded(loss),nodeGradient=encoded(n.grad),meshEdgeGradient=encoded(e.grad),
             worldEdgeGradient=encoded(w.grad),parameterGradients={k:encoded(p.grad) for k,p in m.named_parameters()})
    return dict(name=tag,rawConfig=cfg,config=configuration(cfg),referenceSHA256=write(folder/"reference.json",ref),
                inputSHA256=write(folder/"input.json",req),directionalError=abs(fd.item()-ad.item()))


def main():
    p=argparse.ArgumentParser(description=__doc__);subs=p.add_subparsers(dest="op",required=True)
    g=subs.add_parser("reference");g.add_argument("output",type=Path)
    g=subs.add_parser("convert");g.add_argument("checkpoint",type=Path);g.add_argument("sha256");g.add_argument("output",type=Path)
    a=p.parse_args();torch.set_num_threads(1)
    if a.output.exists():raise ValueError("Choose a new destination")
    if a.op=="convert":
        raw=a.checkpoint.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=a.sha256:raise ValueError("Checkpoint SHA-256 mismatch")
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            args=json.loads(z.read("args.json"))
            if (args["__name__"],args["__module__"])!=("HybridMeshGraphNet","physicsnemo.models.meshgraphnet.hybrid_meshgraphnet"):
                raise ValueError("Unexpected checkpoint identity")
            cfg=args["__args__"];model=HybridMeshGraphNet(**cfg).eval()
            model.load_state_dict(torch.load(io.BytesIO(z.read("model.pt")),map_location="cpu",weights_only=True),strict=True)
        export(cfg,model,a.output)
        return
    a.output.mkdir(parents=True)
    mesh=([0,2,3,2,1,4,4],[1,1,3,1,0,3,4])
    world=([1,2,4,5],[3,1,3,2])
    empty=([],[])
    cases=[]
    for i,(tag,agg,me,we,activation) in enumerate([
        ("dual-sum","sum",mesh,world,"relu"),("dual-mean","mean",mesh,world,"silu"),
        ("mesh-only","mean",mesh,empty,"tanh"),("world-only","sum",empty,world,"gelu"),
        ("edgeless","mean",empty,empty,"silu")]):
        cfg=dict(input_dim_nodes=3,input_dim_edges=4,output_dim=2,hidden_dim_processor=8,processor_size=3,
                 hidden_dim_node_encoder=9,num_layers_node_encoder=2,hidden_dim_edge_encoder=7,
                 num_layers_edge_encoder=1,hidden_dim_node_decoder=6,num_layers_node_decoder=2,
                 num_layers_node_processor=1,num_layers_edge_processor=3,aggregation=agg,mlp_activation_fn=activation)
        cases.append(generate(a.output,tag,cfg,me,we,1493+i))
    write(a.output/"manifest.json",dict(cases=cases,atol=6e-6,rtol=1e-4))
    print(len(cases),"paired-edge controls generated")


if __name__=="__main__":main()
