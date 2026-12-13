"""Generate and check BiStrideMeshGraphNet FP32 controls using the pinned NVIDIA model."""
import argparse
import inspect
import io
import json
from pathlib import Path
import tempfile
import zipfile

import torch
from safetensors.torch import load_file, save_file
from torch_geometric.data import Data
from physicsnemo.models.meshgraphnet import BiStrideMeshGraphNet
from check_fno_client import compare, digest
from check_meshgraph_client import call
from fno_reference import encoded, write
from meshgraph_reference import configuration

ATOL, RTOL = 3e-5, 3e-4
SCHEMA = "PhysicsNeMo.BiStrideMeshGraphNet.1"


def native_config(cfg):
    bound=inspect.signature(BiStrideMeshGraphNet.__init__).bind(None,**cfg)
    bound.apply_defaults()
    fields={"meshLevels":"num_mesh_levels", "positionDimensions":"bistride_pos_dim",
            "hiddenLayers":"num_layers_bistride", "passes":"bistride_unet_levels"}
    return {"graph":configuration(cfg,BiStrideMeshGraphNet),
            **{dest:bound.arguments[src] for dest,src in fields.items()}}


def export(cfg, model, path):
    save_file({name:p.detach().contiguous() for name,p in model.named_parameters()},str(path),
              metadata={"schema":SCHEMA,"configuration":json.dumps(native_config(cfg),sort_keys=True)})


def convert(archive, sha256, dest):
    if digest(archive)!=sha256: raise ValueError("Checkpoint checksum differs")
    with zipfile.ZipFile(archive) as z:
        args=json.loads(z.read("args.json"))
        if args["__name__"]!="BiStrideMeshGraphNet":raise ValueError("Unexpected model class")
        cfg=args["__args__"]
        model=BiStrideMeshGraphNet(**cfg).eval()
        model.load_state_dict(torch.load(io.BytesIO(z.read("model.pt")),map_location="cpu",weights_only=True),strict=True)
    export(cfg,model,dest)


def tensor(q):
    return torch.tensor(q["values"],dtype=torch.float32).reshape(q["shape"])


def evaluate(model, request):
    n,e,pos=[tensor(request[k]).requires_grad_() for k in ("nodes","edges","positions")]
    base=Data(edge_index=torch.tensor([request["sources"],request["destinations"]],dtype=torch.long),pos=pos,num_nodes=len(n))
    levels=[torch.tensor(x,dtype=torch.long) for x in request["levelEdges"]]
    keep=[torch.tensor(x,dtype=torch.long) for x in request["retained"]]
    y=model(n,e,base,levels,keep)
    cotangent=tensor(request["cotangent"])
    loss=(cotangent*y).sum(); loss.backward()
    def grad(p):return encoded(torch.zeros_like(p) if p.grad is None else p.grad)
    return dict(prediction=encoded(y),loss=encoded(loss),nodeGradient=grad(n),edgeGradient=grad(e),
                positionGradient=grad(pos),parameterGradients={k:grad(p) for k,p in model.named_parameters()})


def ring(count):
    ids=torch.arange(count)
    return torch.stack((ids.repeat(3),torch.cat(((ids+1)%count,(ids-1)%count,ids)))).tolist()


def fixtures(out):
    out.mkdir()
    rows=[]
    for i,(depth,passes,split,mean,pdim) in enumerate(((0,1,False,False,2),(1,1,False,True,2),
            (2,2,True,False,3),(1,0,True,True,3),(2,1,False,False,1))):
        torch.manual_seed(1493+i)
        cfg=dict(input_dim_nodes=4,input_dim_edges=3,output_dim=2,processor_size=2,
                 hidden_dim_processor=7,hidden_dim_edge_encoder=9,hidden_dim_node_encoder=8,
                 hidden_dim_node_decoder=11,num_layers_bistride=1+i%2,num_mesh_levels=depth,
                 bistride_pos_dim=pdim,bistride_unet_levels=passes,do_concat_trick=split,
                 mlp_activation_fn="tanh",aggregation="mean" if mean else "sum")
        model=BiStrideMeshGraphNet(**cfg).eval()
        levels=[ring(8),ring(4),ring(2)][:depth+1];ids=[[0,2,4,6],[0,2]][:depth]
        # The message graph can differ from the level-zero geometry. Include parallel edges.
        base=[a+[a[1]] for a in levels[0]]
        pos=torch.randn(8,pdim);pos[2]=pos[1]
        req=dict(sources=base[0],destinations=base[1],levelEdges=levels,retained=ids,
                 nodes=encoded(torch.randn(8,4)),edges=encoded(torch.randn(len(base[0]),3)),
                 positions=encoded(pos),cotangent=encoded(torch.randn(8,2)/4))
        tag=f"depth{depth}-passes{passes}-dim{pdim}";folder=out/tag;folder.mkdir()
        export(cfg,model,folder/"state.safetensors")
        row=dict(name=tag,rawConfig=cfg,config=native_config(cfg),inputSHA256=write(folder/"input.json",req),
                 referenceSHA256=write(folder/"reference.json",evaluate(model,req)))
        rows.append(row)
    write(out/"manifest.json",dict(cases=rows,atol=ATOL,rtol=RTOL))


def compare_result(actual, expected):
    if set(actual)!=set(expected) or set(actual["parameterGradients"])!=set(expected["parameterGradients"]):
        raise ValueError("Different result or parameter names")
    def check(a,b,n):return compare(a,b,n,ATOL,RTOL)
    result={k:check(actual[k],v,k) for k,v in expected.items() if k!="parameterGradients"}
    result["parameters"]={k:check(actual["parameterGradients"][k],v,k) for k,v in expected["parameterGradients"].items()}
    return result


def verify(client,cases,receipt):
    manifest=json.loads((cases/"manifest.json").read_text())
    if (manifest['atol'],manifest['rtol'])!=(ATOL,RTOL):raise ValueError("Changed tolerances")
    results=[]
    with tempfile.TemporaryDirectory() as temp:
        work=Path(temp);rt=work/"roundtrip.safetensors"
        for case in manifest["cases"]:
            folder=cases/case["name"];state=folder/"state.safetensors";req=folder/"input.json"
            if digest(req)!=case["inputSHA256"] or digest(folder/"reference.json")!=case["referenceSHA256"]:
                raise ValueError("Changed fixture")
            expected=json.loads((folder/"reference.json").read_text());weights=load_file(state)
            for device in ("cpu","gpu"):
                actual=call(client,"bistride-gradient",state,req,rt,device)
                restored=load_file(rt)
                assert weights.keys()==restored.keys() and all(torch.equal(v,restored[k]) for k,v in weights.items())
                results.append(dict(case=case["name"],device=device,maxAbs=compare_result(actual,expected),
                                    stateSHA256=digest(state),roundtripExact=True))
            config=work/"configuration.json";config.write_text(json.dumps(case["config"]))
            fresh=work/"fresh.safetensors";call(client,"bistride-init",config,"1493",fresh,"gpu")
            model=BiStrideMeshGraphNet(**case["rawConfig"]).eval()
            model.load_state_dict(load_file(fresh),strict=True)
            expected=evaluate(model,json.loads(req.read_text()))
            actual=call(client,"bistride-gradient",fresh,req,rt,"gpu")
            results[-1]["nativeInitMaxAbs"]=compare_result(actual,expected)
    with receipt.open("x") as f:
        json.dump(dict(clientSHA256=digest(client),referenceSHA256=digest(cases/"manifest.json"),
                       torch=torch.__version__,atol=ATOL,rtol=RTOL,results=results),f,indent=2,allow_nan=False);f.write("\n")
    print(len(results),"bi-stride comparisons passed")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="op",required=True)
    q=sub.add_parser("reference");q.add_argument("destination",type=Path)
    q=sub.add_parser("convert");q.add_argument("archive",type=Path);q.add_argument("sha256");q.add_argument("destination",type=Path)
    q=sub.add_parser("check")
    for key in ("client","cases","receipt"):q.add_argument(key,type=Path)
    a=p.parse_args();torch.set_num_threads(1)
    if a.op=="check":verify(a.client.resolve(),a.cases,a.receipt)
    elif a.op=="convert":convert(a.archive,a.sha256,a.destination)
    else:fixtures(a.destination)
