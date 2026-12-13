"""Compare inference, gradients and continued BatchNorm state through the separate Swift client."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file
from physicsnemo.models.srrn import SRResNet
from check_fno_client import compare,digest
from check_meshgraph_client import call
from srresnet_reference import ATOL,RTOL,vjp


def tensor(obj):
    return torch.tensor(obj["values"],dtype=torch.float32).reshape(obj["shape"])


def check_vjp(actual,expected,atol=ATOL,rtol=RTOL):
    if set(actual)!=set(expected) or set(actual["parameterGradients"])!=set(expected["parameterGradients"]):
        raise ValueError("Different names in the native pullback")
    errors={k:compare(actual[k],expected[k],k,atol,rtol) for k in ("prediction","loss","inputGradient")}
    errors["parameterGradients"]={k:compare(actual["parameterGradients"][k],v,k,atol,rtol)
                                   for k,v in expected["parameterGradients"].items()}
    return errors


def check_buffers(state,expected):
    data=load_file(state);maximum=0.
    for k,v in expected.items():
        t=data[k]
        if isinstance(v,int):
            if t.dtype!=torch.int64 or t.shape!=() or t.item()!=v:raise ValueError("Incorrect counter: "+k)
        else:
            ref=tensor(v);torch.testing.assert_close(t,ref,atol=2e-6,rtol=2e-5)
            maximum=max(maximum,(t-ref).abs().max().item())
    return maximum


def identical(a,b):
    x,y=load_file(a),load_file(b)
    if set(x)!=set(y) or any(x[k].dtype!=y[k].dtype or not torch.equal(x[k],y[k]) for k in x):
        raise ValueError("Checkpoint payload changed during round-trip")


def check(client,root,receipt):
    manifest=json.loads((root/"manifest.json").read_text())
    if (manifest["atol"],manifest["rtol"])!=(ATOL,RTOL):raise ValueError("Tolerance differs")
    rows=[];shuffles=[]
    with tempfile.TemporaryDirectory() as temp:
        w=Path(temp);rt=w/"rt.safetensors";trained=w/"trained.safetensors";resumed=w/"resumed.safetensors"
        for q in manifest["shuffles"]:
            if digest(root/q["input"])!=q["inputSHA256"] or digest(root/q["output"])!=q["outputSHA256"]:raise ValueError("Shuffle fixture changed")
            for device in ("cpu","gpu"):
                call(client,"shuffle",str(q["scale"]),root/q["input"],w/"out.npy",device)
                np.testing.assert_array_equal(np.load(w/"out.npy"),np.load(root/q["output"]))
                shuffles.append(dict(scale=q["scale"],device=device,exact=True))
        for c in manifest["cases"]:
            folder=root/c["name"];state=folder/"state.safetensors";req=folder/"input.json";ref=folder/"reference.json"
            if digest(req)!=c["inputSHA256"] or digest(ref)!=c["referenceSHA256"]:raise ValueError("Control changed")
            expected=json.loads(ref.read_text());request=json.loads(req.read_text())
            x=tensor(request["input"]);cot=tensor(request["cotangent"]);np.save(w/"input.npy",x.numpy())
            for device in ("cpu","gpu"):
                ev=call(client,"gradient",state,req,rt,device);identical(rt,state)
                train=call(client,"train-gradient",rt,req,trained,device)
                first=check_buffers(trained,expected["afterTraining"])
                call(client,"train-forward",state,w/"input.npy",w/"forward.safetensors",device)
                # The backward pass must not perform a second moving-statistics update.
                identical(w/"forward.safetensors",trained)
                resumed_vjp=call(client,"train-gradient",trained,req,resumed,device)
                second=check_buffers(resumed,expected["afterResume"])
                ev2=call(client,"gradient",resumed,req,rt,device);identical(resumed,rt)
                call(client,"predict",rt,w/"input.npy",w/"out.npy",device)
                disk=torch.from_numpy(np.load(w/"out.npy",allow_pickle=False));truth=tensor(expected["resumedEvaluation"]["prediction"])
                torch.testing.assert_close(disk,truth,atol=ATOL,rtol=RTOL)
                rows.append(dict(case=c["name"],device=device,stateSHA256=digest(state),roundtripExact=True,
                                 evaluation=check_vjp(ev,expected["evaluation"]),training=check_vjp(train,expected["training"]),
                                 resumedTraining=check_vjp(resumed_vjp,expected["resumedTraining"]),
                                 resumedEval=check_vjp(ev2,expected["resumedEvaluation"]),
                                 runningBufferMaxAbs=max(first,second),npyMaxAbs=(disk-truth).abs().max().item()))
            config=w/"config.json";config.write_text(json.dumps(c["config"]));fresh=w/"seeded.safetensors"
            call(client,"init",config,"1493",fresh,"gpu");model=SRResNet(**c["rawConfig"]).eval()
            model.load_state_dict(load_file(fresh),strict=True)
            actual=call(client,"gradient",fresh,req,rt,"gpu")
            rows[-1]["nativeInit"]=check_vjp(actual,vjp(model,x,cot,False))
        first=root/manifest["cases"][0]["name"]; with_alias=load_file(first/"state.safetensors")
        alias="residual_blocks.0.conv_layers.0.activation_fn.weight"
        with_alias[alias]=with_alias[alias]+.5
        with safe_open(first/"state.safetensors",framework="pt") as f:metadata=f.metadata()
        bad=w/"bad.safetensors";save_file(with_alias,str(bad),metadata=metadata)
        proc=subprocess.run([client,"gradient",bad,first/"input.json",rt,"cpu"],capture_output=True)
        if proc.returncode<=0 or b"Inconsistent shared activation" not in proc.stderr:raise ValueError("Conflicting alias accepted")
    with receipt.open("x") as f:
        json.dump(dict(clientSHA256=digest(client),manifestSHA256=digest(root/"manifest.json"),torch=torch.__version__,
                       atol=ATOL,rtol=RTOL,shuffles=shuffles,conflictingAliasRejected=True,results=rows),f,indent=2,allow_nan=False);f.write("\n")
    print(len(rows),"model and",len(shuffles),"shuffle comparisons passed")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("client","root","receipt"):p.add_argument(n,type=Path)
    a=p.parse_args();torch.set_num_threads(1);check(a.client.resolve(),a.root,a.receipt)
