"""Check two independent native SGD processes, empty batches, invalid updates and the default model."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch
from safetensors.torch import load_file
from physicsnemo.models.srrn import SRResNet
from srresnet_reference import ATOL,RTOL,buffer_state,export,vjp
from check_srresnet_client import check_buffers,check_vjp,tensor
from check_fno_client import digest
from check_meshgraph_client import call
from fno_reference import encoded


def run(client,cases,receipt):
    torch.set_num_threads(1);torch.manual_seed(1493)
    c=json.loads((cases/"manifest.json").read_text())["cases"][0];folder=cases/c["name"]
    original=folder/"state.safetensors";request=json.loads((folder/"input.json").read_text())
    x=tensor(request["input"]);q=tensor(request["cotangent"]);records=[];empty=[];default=[]
    with tempfile.TemporaryDirectory() as temp:
        w=Path(temp);req=w/"req.json";predict=w/"input.npy";out=w/"output.npy"
        for device in ("cpu","gpu"):
            model=SRResNet(**c["rawConfig"]);model.load_state_dict(load_file(original),strict=True)
            opt=torch.optim.SGD(model.parameters(),lr=.002);src=original
            for step in (1,2):
                features=x if step==1 else x.flip((-1,))*.8+.1
                probe=q if step==1 else q.flip((-2,))*.7
                req.write_text(json.dumps(dict(input=encoded(features),cotangent=encoded(probe),learningRate=.002)))
                ref=vjp(model,features,probe,True);opt.step()
                dest=w/f"{device}-step-{step}.safetensors"
                actual=call(client,"sgd-step",src,req,dest,device)
                error=check_vjp(actual,ref);buffers=check_buffers(dest,buffer_state(model))
                native=load_file(dest)
                for k,t in model.state_dict().items():torch.testing.assert_close(native[k],t,atol=ATOL,rtol=RTOL)
                with torch.no_grad():truth=model.eval()(features)
                np.save(predict,features.numpy());call(client,"predict",dest,predict,out,device)
                y=torch.from_numpy(np.load(out,allow_pickle=False));torch.testing.assert_close(y,truth,atol=ATOL,rtol=RTOL)
                records.append(dict(device=device,step=step,maxWeightError=max(float((native[k]-p.detach()).abs().max()) for k,p in model.named_parameters()),
                                    gradientMaxAbs=max(error["parameterGradients"].values()),runningBufferMaxAbs=buffers,
                                    resumedPredictionMaxAbs=float((y-truth).abs().max())))
                src=dest
            # A rejected cotangent may not modify an existing checkpoint.
            before=digest(src);req.write_text(json.dumps(dict(input=encoded(x),cotangent=encoded(torch.ones(1)),learningRate=.002)))
            failed=subprocess.run([client,"sgd-step",src,req,src,device],capture_output=True)
            if failed.returncode<=0 or digest(src)!=before:raise ValueError("Invalid SGD request did not preserve its checkpoint")
            blank=x[:0].clone();cot=q[:0].clone()
            expected=vjp(model,blank,cot,True)
            req.write_text(json.dumps(dict(input=encoded(blank),cotangent=encoded(cot))))
            target=w/f"empty-{device}.safetensors"
            got=call(client,"train-gradient",src,req,target,device);check_vjp(got,expected)
            check_buffers(target,buffer_state(model));empty.append(device)
        cfg=dict(in_channels=1,out_channels=1);model=SRResNet(**cfg).eval()
        path=w/"default.safetensors";export(cfg,model,path);features=torch.randn(1,1,2,2,2);np.save(predict,features.numpy())
        with torch.no_grad():ref=model(features)
        for device in ("cpu","gpu"):
            call(client,"predict",path,predict,out,device);y=torch.from_numpy(np.load(out,allow_pickle=False))
            torch.testing.assert_close(y,ref,atol=ATOL,rtol=RTOL)
            default.append(dict(device=device,outputShape=list(y.shape),maxAbs=float((y-ref).abs().max())))
    with receipt.open("x") as f:
        json.dump(dict(clientSHA256=digest(client),stateSHA256=digest(original),learningRate=.002,results=records,
                       rejectedUpdatePreservesCheckpoint=True,emptyBatch=empty,defaultConstructor=default),f,indent=2,allow_nan=False);f.write("\n")
    print("Two resumed SGD steps, empty batches and default x8 model passed on both devices")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("client","cases","receipt"):p.add_argument(n,type=Path)
    a=p.parse_args();run(a.client.resolve(),a.cases,a.receipt)
