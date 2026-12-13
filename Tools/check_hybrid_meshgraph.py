"""Verify HybridMeshGraphNet on identical directed graphs in external Swift and original PyG."""
import argparse
import json
from pathlib import Path
import platform
import subprocess
import tempfile

import torch
from safetensors.torch import load_file
from torch_geometric.data import Data
from physicsnemo.models.meshgraphnet import HybridMeshGraphNet
from check_fno_client import compare,digest
from check_meshgraph_client import call
from fno_reference import encoded


def check(client,folder,tmp):
    manifest=json.loads((folder/"manifest.json").read_text())
    def err(a,b,name):return compare(a,b,name,manifest["atol"],manifest["rtol"])
    results=[]
    for case in manifest["cases"]:
        d=folder/case["name"]
        assert digest(d/"reference.json")==case["referenceSHA256"] and digest(d/"input.json")==case["inputSHA256"]
        r=json.loads((d/"input.json").read_text());ref=json.loads((d/"reference.json").read_text())
        def tensor(k):return torch.tensor(r[k]["values"],dtype=torch.float32).reshape(r[k]["shape"])
        def compare_output(out,original):
            if set(out)!=set(original) or set(out["parameterGradients"])!=set(original["parameterGradients"]):
                raise ValueError("Missing result or gradient name")
            errors={k:err(out[k],v,k) for k,v in original.items() if k!="parameterGradients"}
            return errors,{k:err(out["parameterGradients"][k],v,k) for k,v in original["parameterGradients"].items()}
        state=load_file(d/"state.safetensors")
        for dev in ("cpu","gpu"):
            rt=tmp/"copy.safetensors"
            out=call(client,"hybrid-gradient",d/"state.safetensors",d/"input.json",rt,dev)
            restored=load_file(rt)
            assert set(state)==set(restored) and all(torch.equal(v,restored[k]) for k,v in state.items())
            errors,grads=compare_output(out,ref)
            results.append(dict(case=case["name"],device=dev,stateSHA256=digest(d/"state.safetensors"),errors=errors,parameterGradientMaxAbs=grads,roundtripExact=True))
        cfg=tmp/"config.json";cfg.write_text(json.dumps(case["config"]))
        fresh=tmp/"native.safetensors";call(client,"hybrid-init",cfg,"1493",fresh,"gpu")
        m=HybridMeshGraphNet(**case["rawConfig"]).eval();m.load_state_dict(load_file(fresh),strict=True)
        n,e,w=[tensor(k).requires_grad_() for k in ("nodes","meshEdges","worldEdges")]
        ij=torch.tensor([r["meshSources"]+r["worldSources"],r["meshDestinations"]+r["worldDestinations"]],dtype=torch.long)
        y=m(n,e,w,Data(num_nodes=len(n),edge_index=ij))
        loss=(y*tensor("cotangent")).sum();loss.backward()
        pred=call(client,"hybrid-gradient",fresh,d/"input.json",tmp/"validated.safetensors","gpu")
        expected=dict(prediction=encoded(y),loss=encoded(loss),nodeGradient=encoded(n.grad),
                      meshEdgeGradient=encoded(e.grad),worldEdgeGradient=encoded(w.grad),
                      parameterGradients={k:encoded(p.grad) for k,p in m.named_parameters()})
        errors,grads=compare_output(pred,expected)
        results[-1].update(nativeInit=errors,nativeInitParameterMax=max(grads.values()))
        # Reorder each edge set independently, preserving associations and multiplicity.
        perm=dict(r)
        order={}
        for group in ("mesh","world"):
            order[group]=list(reversed(range(len(r[group+"Sources"]))))
            for suffix in ("Sources","Destinations"):perm[group+suffix]=[r[group+suffix][i] for i in order[group]]
            perm[group+"Edges"]=encoded(tensor(group+"Edges")[order[group]])
        req=tmp/"permuted.json";req.write_text(json.dumps(perm))
        alt=call(client,"hybrid-gradient",fresh,req,tmp/"permuted.safetensors","gpu")
        permuted=dict(pred)
        for group in order:
            k=group+"EdgeGradient";t=pred[k]
            permuted[k]=encoded(torch.tensor(t["values"],dtype=torch.float32).reshape(t["shape"])[order[group]])
        errors,grads=compare_output(alt,permuted)
        results[-1].update(permutation=errors,permutationParameterMax=max(grads.values()))
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("client","cases","receipt"):p.add_argument(key,type=Path)
    a=p.parse_args();torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:rows=check(a.client.resolve(),a.cases,Path(tmp))
    with a.receipt.open("x") as f:
        json.dump(dict(results=rows,clientSHA256=digest(a.client),referenceSHA256=digest(a.cases/"manifest.json"),
                       os=platform.mac_ver()[0]),f,indent=2,allow_nan=False);f.write("\n")
    print(len(rows),"HybridMeshGraphNet comparisons passed")
