"""Prepare pinned GraphCast message-passing checkpoints and independent PyTorch VJPs."""
import argparse
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import torch
from safetensors.torch import save_file,load_file
from physicsnemo.models.graphcast.graph_cast_net import GraphCastNet
from check_fno_client import digest
from fno_reference import encoded, write
from graphcast_geometry import decoder_ties

SCHEMA="PhysicsNeMo.GraphCastNet.MessagePassing.1"
ATOL,RTOL=3e-5,3e-4


def config(model,cfg):
    import inspect
    bound=inspect.signature(GraphCastNet.__init__).bind(None,**cfg);bound.apply_defaults();v=bound.arguments
    if v["processor_type"]!="MessagePassing" or v["partition_size"]!=1 or v["norm_type"]!="LayerNorm" or v["graph_backend"]!="pyg":
        raise ValueError("This converter accepts the single-device PyG message-passing implementation with LayerNorm")
    if (v["input_dim_mesh_nodes"],v["input_dim_edges"])!=(3,4):raise ValueError("Unexpected geographic feature widths")
    if v["activation_fn"] not in {"relu","silu","gelu","tanh","identity"} or v["hidden_layers"]<1:
        raise ValueError("Unsupported GraphCast MLP configuration")
    return dict(refinements=v["mesh_level"],multimesh=v["multimesh"],height=v["input_res"][0],width=v["input_res"][1],
                gridInputs=v["input_dim_grid_nodes"],gridOutputs=v["output_dim_grid_nodes"],latent=v["hidden_dim"],
                hiddenLayers=v["hidden_layers"],processorLayers=v["processor_layers"],activation=v["activation_fn"],
                aggregation=v["aggregation"],splitEdgeProjection=v["do_concat_trick"],
                decoderFaceOverrides=decoder_ties(model.graph,model.m2g_graph))


def geometry(model):
    mesh=model.mesh_graph;enc=model.g2m_graph;dec=model.m2g_graph
    result=dict(mesh_node_features=model.mesh_ndata.contiguous())
    for key,g,idx,feat in (("mesh",mesh,mesh.edge_index,model.mesh_edata),("grid_to_mesh",enc,enc[enc.edge_types[0]].edge_index,model.g2m_edata),
                            ("mesh_to_grid",dec,dec[dec.edge_types[0]].edge_index,model.m2g_edata)):
        result[key+"_index"]=idx.to(torch.int32).contiguous(); result[key+"_features"]=feat.contiguous()
    return result


def export(model,cfg,path):
    info={"schema":SCHEMA,"configuration":json.dumps(config(model,cfg),sort_keys=True)}
    save_file({k:v.detach().contiguous() for k,v in model.named_parameters()},str(path),metadata=info)


def convert(archive,sha,path):
    if digest(archive)!=sha:raise ValueError("Checkpoint checksum differs")
    with zipfile.ZipFile(archive) as z:
        args=json.loads(z.read("args.json"))
        if args["__name__"]!="GraphCastNet":raise ValueError("Unexpected checkpoint class")
        cfg=args["__args__"]; model=GraphCastNet(**cfg).eval()
        model.load_state_dict(torch.load(io.BytesIO(z.read("model.pt")),map_location="cpu",weights_only=True),strict=True)
    export(model,cfg,path)


def evaluate(model,x,q):
    model.zero_grad(set_to_none=True)
    x=x.detach().requires_grad_()
    y=model(x);loss=(y*q).sum();loss.backward()
    return dict(prediction=encoded(y),loss=encoded(loss),inputGradient=encoded(x.grad),
                parameterGradients={k:encoded(p.grad) for k,p in model.named_parameters()})


def fixtures(out):
    out.mkdir();rows=[]
    for i,(shape,level,multi,split,agg,act,rounds,depth) in enumerate((
        ((8,16),1,True,False,"sum","silu",3,1),
        ((9,15),1,False,True,"mean","tanh",4,2),
        ((15,15),2,True,True,"sum","silu",3,1),
        ((11,17),0,False,False,"mean","relu",5,1))):
        torch.manual_seed(1493+i)
        cfg=dict(input_res=shape,mesh_level=level,multimesh=multi,input_dim_grid_nodes=2+i%2,
                 output_dim_grid_nodes=3-i%2,processor_layers=rounds,hidden_layers=depth,hidden_dim=8,
                 aggregation=agg,activation_fn=act,do_concat_trick=split)
        model=GraphCastNet(**cfg).eval()
        name=f"level{level}-{'multi' if multi else 'finest'}-{agg}-{i}";folder=out/name;folder.mkdir()
        export(model,cfg,folder/"state.safetensors")
        save_file(geometry(model),str(folder/"geometry.safetensors"))
        x=torch.randn(1,cfg["input_dim_grid_nodes"],*shape)
        q=torch.randn(1,cfg["output_dim_grid_nodes"],*shape)/np.sqrt(shape[0]*shape[1])
        expected=evaluate(model,x,q)
        rows.append(dict(name=name,rawConfig=cfg,config=config(model,cfg),
                         inputSHA256=write(folder/"input.json",dict(grid=encoded(x),cotangent=encoded(q))),
                         referenceSHA256=write(folder/"reference.json",expected),
                         geometryTensors={k:list(t.shape) for k,t in geometry(model).items()},
                         parameters=sum(p.numel() for p in model.parameters())))
    write(out/"manifest.json",dict(upstream="7e08f49f0af9af547f5834abbdcb7c486e2a4f32",torch=torch.__version__,atol=ATOL,rtol=RTOL,cases=rows))
    print(len(rows),"FP32 upstream forward/gradient controls")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="action",required=True)
    a=sub.add_parser("reference");a.add_argument("out",type=Path)
    a=sub.add_parser("convert");a.add_argument("source",type=Path);a.add_argument("sha");a.add_argument("out",type=Path)
    a=p.parse_args();torch.set_num_threads(1)
    if a.action=="reference":fixtures(a.out)
    else:convert(a.source,a.sha,a.out)
