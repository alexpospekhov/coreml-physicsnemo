"""Verify independent SGD restart, failed requests and shared activation aliases for the two generators."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file
from check_fno_client import digest
from check_meshgraph_client import call
from check_srresnet_client import tensor,check_vjp,check_buffers
from fno_reference import encoded
from srresnet_reference import buffer_state
from pix2pix_reference import ATOL,RTOL,build,case_vjp


def run(client,root,receipt):
    manifest=json.loads((root/"manifest.json").read_text());torch.set_num_threads(1);rows=[]
    with tempfile.TemporaryDirectory() as tmp:
        w=Path(tmp);req=w/"req.json";lr=.001
        for name in ("2d-replicate","unet-dropout"):
            c=next(q for q in manifest["cases"] if q["name"]==name)
            first=root/name/"state.safetensors";sample=json.loads((root/name/"input.json").read_text())
            x=tensor(sample["input"]);cot=tensor(sample["cotangent"])
            for device in ("cpu","gpu"):
                model=build(c["config"]);model.load_state_dict(load_file(first),strict=True)
                opt=torch.optim.SGD(model.parameters(),lr=lr);src=first
                for step in (1,2):
                    v=x if step==1 else x.flip((-1,))*.85+.06
                    q=cot if step==1 else cot.flip((-2,))*.75
                    expected,masks=case_vjp(model,v,q,True);opt.step()
                    req.write_text(json.dumps(dict(input=encoded(v),cotangent=encoded(q),learningRate=lr,masks=masks)))
                    dest=w/f"{name}-{device}-{step}.safetensors"
                    answer=call(client,"sgd-step",src,req,dest,device)
                    check_vjp(answer,expected,ATOL,RTOL);buffers=check_buffers(dest,buffer_state(model))
                    weights=load_file(dest)
                    for k,p in model.state_dict().items():torch.testing.assert_close(weights[k],p,atol=ATOL,rtol=RTOL)
                    with torch.inference_mode():ref=model.eval()(v)
                    np.save(w/"input.npy",v.numpy());call(client,"predict",dest,w/"input.npy",w/"output.npy",device)
                    y=torch.from_numpy(np.load(w/"output.npy",allow_pickle=False));torch.testing.assert_close(y,ref,atol=ATOL,rtol=RTOL)
                    rows.append(dict(case=name,device=device,step=step,maxWeightError=max(float((weights[k]-p.detach()).abs().max()) for k,p in model.named_parameters()),
                                     runningBufferMaxAbs=buffers,resumedPredictionMaxAbs=float((y-ref).abs().max())))
                    src=dest
                # Fail before replacing an existing checkpoint on a malformed request.
                before=digest(src);req.write_text(json.dumps(dict(input=encoded(x),cotangent=encoded(torch.ones(1)),learningRate=lr)))
                proc=subprocess.run([client,"sgd-step",src,req,src,device],capture_output=True)
                if proc.returncode<=0 or digest(src)!=before:raise ValueError("Invalid step modified its checkpoint")
        source=root/"2d-replicate/state.safetensors";s=load_file(source)
        with safe_open(source,framework="pt") as f:meta=f.metadata()
        aliases=[k for k in s if k.endswith(".weight") and ".conv_block." in k and s[k].shape==torch.Size([1])]
        if not aliases:raise ValueError("Expected a shared residual activation")
        s[aliases[0]]=s[aliases[0]]+.125
        bad=w/"bad.safetensors";save_file(s,str(bad),metadata=meta)
        proc=subprocess.run([client,"gradient",bad,root/"2d-replicate/input.json",w/"ignored","cpu"],capture_output=True)
        if proc.returncode<=0 or b"Inconsistent shared activation" not in proc.stderr:raise ValueError("Conflicting aliases accepted")
    with receipt.open("x") as f:
        json.dump(dict(clientSHA256=digest(client),atol=ATOL,rtol=RTOL,learningRate=lr,conflictingAliasRejected=True,
                       invalidUpdatePreservesCheckpoint=True,results=rows),f,indent=2,allow_nan=False);f.write("\n")
    print("Two resumed updates for both generators on both devices passed")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("client","cases","receipt"):p.add_argument(k,type=Path)
    a=p.parse_args();run(a.client.resolve(),a.cases,a.receipt)
