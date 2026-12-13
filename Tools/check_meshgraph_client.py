"""Compare native graph results and all named gradients with the pinned PyG reference."""
import argparse
import json
from pathlib import Path
import platform
import subprocess
import tempfile

import torch
try:
    from torch_geometric.data import Data
except ImportError:
    Data = None
from safetensors.torch import load_file
from physicsnemo.models.meshgraphnet import MeshGraphKAN, MeshGraphNet
from check_fno_client import compare,digest
from fno_reference import encoded


def call(client,*args):
    p=subprocess.run([client,*args],capture_output=True,text=True)
    if p.returncode:raise RuntimeError(f"{args[0]} exited {p.returncode}: {p.stderr[-800:]}")
    return json.loads(p.stdout) if p.stdout.strip() else None


def check(client,cases,tmp):
    manifest=json.loads((cases/"manifest.json").read_text()); rows=[]
    def err(a,b,name):return compare(a,b,name,manifest["atol"],manifest["rtol"])
    for c in manifest["cases"]:
        d=cases/c["name"]
        if digest(d/"input.json")!=c["inputSHA256"] or digest(d/"reference.json")!=c["referenceSHA256"]:
            raise ValueError("Changed conformance fixture")
        req=json.loads((d/"input.json").read_text())
        ref=json.loads((d/"reference.json").read_text())
        state=load_file(d/"state.safetensors")
        for device in ("cpu","gpu"):
            rt=tmp/"roundtrip.safetensors"
            out=call(client,"gradient",d/"state.safetensors",d/"input.json",rt,device)
            restored=load_file(rt)
            assert set(restored)==set(state) and all(torch.equal(v,restored[k]) for k,v in state.items())
            assert set(out)==set(ref) and set(out["parameterGradients"])==set(ref["parameterGradients"])
            errs={k:err(out[k],ref[k],k) for k in ("prediction","loss","nodeGradient","edgeGradient")}
            grads={k:err(out["parameterGradients"][k],v,k) for k,v in ref["parameterGradients"].items()}
            rows.append(dict(case=c["name"],device=device,maxAbs=errs,paramMaxAbs=grads,roundtripExact=True,
                             stateSHA256=digest(d/"state.safetensors")))
        cfg=tmp/"cfg.json";cfg.write_text(json.dumps(c["config"]))
        fresh=tmp/"fresh.safetensors"
        call(client,"init",cfg,"1493",fresh,"gpu")
        model_class=MeshGraphKAN if "nodeHarmonics" in c["config"] else MeshGraphNet
        m=model_class(**c["rawConfig"]).eval();m.load_state_dict(load_file(fresh),strict=True)
        def t(k):
            v=req[k];return torch.tensor(v["values"],dtype=torch.float32).reshape(v["shape"])
        n=t("nodes").requires_grad_();e=t("edges").requires_grad_()
        y=m(n,e,Data(edge_index=torch.tensor([req["sources"],req["destinations"]],dtype=torch.long),num_nodes=len(n)))
        (y*t("cotangent")).sum().backward()
        out=call(client,"gradient",fresh,d/"input.json",tmp/"fresh2.safetensors","gpu")
        rows[-1]["nativeInitMaxAbs"]=dict(prediction=err(out["prediction"],encoded(y),"prediction"),
           nodes=err(out["nodeGradient"],encoded(n.grad),"nodes"), edges=err(out["edgeGradient"],encoded(e.grad),"edges"),
           parameters=max(err(out["parameterGradients"][k],encoded(p.grad),k) for k,p in m.named_parameters()))
        # Reverse the edge list and reorder its features identically; reverse the resulting edge adjoints.
        order=list(reversed(range(len(req["sources"]))))
        updated=dict(req,sources=[req["sources"][i] for i in order],destinations=[req["destinations"][i] for i in order],
                     edges=encoded(e.detach()[order]))
        request=tmp/"permuted.json";request.write_text(json.dumps(updated))
        perm=call(client,"gradient",fresh,request,tmp/"permuted-state.safetensors","gpu")
        rows[-1]["edgePermutationPrediction"]=err(perm["prediction"],out["prediction"],"edge permutation")
        expected=out["edgeGradient"];g=torch.tensor(expected["values"]).reshape(expected["shape"])
        rows[-1]["edgePermutationGradient"]=err(perm["edgeGradient"],encoded(g[order]),"edge permutation gradient")
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("client","cases","receipt"):p.add_argument(key,type=Path)
    a=p.parse_args();torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:r=check(a.client.resolve(),a.cases,Path(tmp))
    with a.receipt.open("x") as f:
        json.dump(dict(clientSHA256=digest(a.client),referenceSHA256=digest(a.cases/"manifest.json"),os=platform.mac_ver()[0],results=r),
                  f,indent=2,allow_nan=False);f.write("\n")
    print(len(r),"graph forward/gradient comparisons passed")


if __name__=="__main__":main()
