"""Verify GraphCast forward, VJP and safe checkpoint interchange on the Apple client."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import torch
from safetensors.torch import load_file
from physicsnemo.models.graphcast.graph_cast_net import GraphCastNet
from check_fno_client import compare,digest
from check_meshgraph_client import call
from graphcast_reference import ATOL,RTOL,evaluate


def compare_all(actual,reference):
    if actual.keys()!=reference.keys() or actual["parameterGradients"].keys()!=reference["parameterGradients"].keys():
        raise ValueError("Output or parameter names differ")
    errors={k:compare(actual[k],reference[k],k,ATOL,RTOL) for k in ("prediction","loss","inputGradient")}
    errors["parameterGradients"]={k:compare(actual["parameterGradients"][k],v,k,ATOL,RTOL)
                                  for k,v in reference["parameterGradients"].items()}
    return errors


def verify(client,cases,receipt):
    manifest=json.loads((cases/"manifest.json").read_text())
    assert (manifest["atol"],manifest["rtol"])==(ATOL,RTOL)
    rows=[]
    with tempfile.TemporaryDirectory() as tmp:
        temp=Path(tmp);rt=temp/"rt.safetensors"
        for case in manifest["cases"]:
            folder=cases/case["name"];req=folder/"input.json";ref=folder/"reference.json"
            state=folder/"state.safetensors";params=load_file(state)
            if digest(req)!=case["inputSHA256"] or digest(ref)!=case["referenceSHA256"]:raise ValueError("Changed fixture")
            expected=json.loads(ref.read_text())
            request=json.loads(req.read_text())
            sample=request["grid"]
            inp=temp/"input.npy";np.save(inp,np.asarray(sample["values"],dtype=np.float32).reshape(sample["shape"]))
            ref_y=expected["prediction"]
            reference_grid=np.asarray(ref_y["values"],dtype=np.float32).reshape(ref_y["shape"])
            binding=temp/"geometry.safetensors"
            binding.unlink(missing_ok=True)
            binding.symlink_to((folder/"geometry.safetensors").resolve())
            for kind in ("pinned","native"):
                op="graphcast-gradient" if kind=="pinned" else "graphcast-native-gradient"
                for device in ("cpu","gpu"):
                    actual=call(client,op,state,req,rt,device)
                    restored=load_file(rt)
                    if restored.keys()!=params.keys() or any(not torch.equal(v,restored[k]) for k,v in params.items()):
                        raise ValueError("Round-trip weights changed")
                    out=temp/"output.npy"
                    call(client,op.replace("gradient","predict"),state,inp,out,device)
                    disk=np.load(out,allow_pickle=False)
                    if disk.dtype!=np.float32 or disk.shape!=reference_grid.shape:raise ValueError("Prediction file shape or dtype differs")
                    np.testing.assert_allclose(disk,reference_grid,atol=ATOL,rtol=RTOL)
                    rows.append(dict(case=case["name"],geometry=kind,device=device,stateSHA256=digest(state),
                                     geometrySHA256=digest(folder/"geometry.safetensors"),roundtripExact=True,
                                     npyMaxAbs=float(abs(disk-reference_grid).max()),maxAbs=compare_all(actual,expected)))
            cfg=temp/"config.json";cfg.write_text(json.dumps(case["config"]));fresh=temp/"fresh.safetensors"
            call(client,"graphcast-init",cfg,"1493",fresh,"gpu")
            model=GraphCastNet(**case["rawConfig"]).eval();model.load_state_dict(load_file(fresh),strict=True)
            def tensor(v):return torch.tensor(v["values"],dtype=torch.float32).reshape(v["shape"])
            expected=evaluate(model,tensor(request["grid"]),tensor(request["cotangent"]))
            actual=call(client,"graphcast-native-gradient",fresh,req,rt,"gpu")
            rows[-1]["nativeInitMaxAbs"]=compare_all(actual,expected)
    with receipt.open("x") as f:
        json.dump(dict(clientSHA256=digest(client),referenceSHA256=digest(cases/"manifest.json"),
                  atol=ATOL,rtol=RTOL,torch=torch.__version__,results=rows),f,indent=2,allow_nan=False)
        f.write("\n")
    print(len(rows),"GraphCast CPU/GPU geometry and gradient comparisons passed")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("client","cases","receipt"):p.add_argument(k,type=Path)
    a=p.parse_args();torch.set_num_threads(1);verify(a.client.resolve(),a.cases,a.receipt)
