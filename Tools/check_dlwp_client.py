"""Validate DLWP cube halos, gradients, fresh states, public golden output and SGD resume."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch
from safetensors.torch import load_file
from physicsnemo.models.dlwp import DLWP
from check_fno_client import digest


def call(client, *args):
    p = subprocess.run([client, *args], capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(f"{args[0]} exited {p.returncode}: {p.stderr[-800:]}")
    return json.loads(p.stdout) if p.stdout.strip() else None
from check_srresnet_client import tensor,check_vjp,identical
from srresnet_reference import vjp
from dlwp_reference import ATOL,RTOL,export
from fno_reference import encoded


def check(client,root,upstream,receipt):
    torch.set_num_threads(1);m=json.loads((root/"manifest.json").read_text());rows=[];halos=[];steps=[]
    if (m["atol"],m["rtol"])!=(ATOL,RTOL):raise ValueError("Unexpected tolerances")
    with tempfile.TemporaryDirectory() as tmp:
        w=Path(tmp);rt=w/"rt.safetensors";dest=w/"output.npy"
        for h in m["halos"]:
            f=root/h["file"]
            if digest(f)!=h["sha256"]:raise ValueError("Changed halo")
            call(client,"halo",str(h["side"]),str(h["radius"]),dest,"cpu")
            np.testing.assert_array_equal(np.load(dest),np.load(f))
            halos.append(dict(side=h["side"],radius=h["radius"],elements=np.load(f).size,exact=True))
        for case in m["cases"]:
            folder=root/case["name"];state=folder/"state.safetensors";req=folder/"input.json";ref=folder/"reference.json"
            if digest(req)!=case["inputSHA256"] or digest(ref)!=case["referenceSHA256"]:raise ValueError("Changed control")
            data=json.loads(req.read_text());x=tensor(data["input"]);q=tensor(data["cotangent"]);expected=json.loads(ref.read_text())
            np.save(w/"input.npy",x.numpy())
            for dev in ("cpu","gpu"):
                g=call(client,"gradient",state,req,rt,dev);err=check_vjp(g,expected,ATOL,RTOL);identical(state,rt)
                call(client,"predict",rt,w/"input.npy",dest,dev);disk=torch.from_numpy(np.load(dest))
                truth=tensor(expected["prediction"]);torch.testing.assert_close(disk,truth,atol=ATOL,rtol=RTOL)
                rows.append(dict(case=case["name"],device=dev,stateSHA256=digest(state),maxAbs=err,
                                 npyMaxAbs=float((disk-truth).abs().max()),roundtripExact=True))
                if case["name"]=="depth2-prelu":
                    py=DLWP(**case["rawConfig"]).eval();py.load_state_dict(load_file(state),strict=True)
                    opt=torch.optim.SGD(py.parameters(),lr=.002);src=state
                    for step in (1,2):
                        inp=x if step==1 else x.flip((-1,))*.78+.07
                        cot=q if step==1 else q.flip((-2,))*.94
                        request=w/"update.json";request.write_text(json.dumps(dict(input=encoded(inp),cotangent=encoded(cot),learningRate=.002)))
                        out=w/f"{dev}-{step}.safetensors";gold=vjp(py,inp,cot,False);opt.step()
                        got=call(client,"sgd-step",src,request,out,dev);check_vjp(got,gold,ATOL,RTOL)
                        converted=load_file(out)
                        for key,p in py.state_dict().items():torch.testing.assert_close(converted[key],p,atol=ATOL,rtol=RTOL)
                        np.save(w/"resume.npy",inp.numpy());call(client,"predict",out,w/"resume.npy",dest,dev)
                        pred=torch.from_numpy(np.load(dest));compare_y=py(inp).detach();torch.testing.assert_close(pred,compare_y,atol=ATOL,rtol=RTOL)
                        steps.append(dict(device=dev,step=step,predictionMaxAbs=float((pred-compare_y).abs().max())))
                        src=out
            cfg=w/"cfg.json";cfg.write_text(json.dumps(case["config"]));fresh=w/"fresh.safetensors"
            call(client,"init",cfg,"1493",fresh,"gpu")
            py=DLWP(**case["rawConfig"]).eval();py.load_state_dict(load_file(fresh),strict=True)
            rows[-1]["nativeInit"]=check_vjp(call(client,"gradient",fresh,req,rt,"gpu"),vjp(py,x,q,False),ATOL,RTOL)
        torch.manual_seed(0)
        cfg=dict(nr_input_channels=2,nr_output_channels=2,nr_initial_channels=64,activation_fn="leaky_relu",depth=2,clamp_activation=(None,10.))
        py=DLWP(**cfg).eval();x=torch.randn(4,2,6,64,64)
        ref_file=upstream/"test/models/dlwp/data/dlwp_output.pth"
        golden=torch.load(ref_file,map_location="cpu",weights_only=True)[0]
        with torch.no_grad():reference=py(x)
        torch.testing.assert_close(reference,golden,atol=1e-3,rtol=1e-5)
        f=w/"published.safetensors";export(py,cfg,f);np.save(w/"gold.npy",x.numpy());published={}
        for dev in ("cpu","gpu"):
            call(client,"predict",f,w/"gold.npy",dest,dev);y=torch.from_numpy(np.load(dest))
            torch.testing.assert_close(y,golden,atol=1e-3,rtol=1e-5);published[dev]=float((y-golden).abs().max())
    with receipt.open("x") as f:
        json.dump(dict(clientSHA256=digest(client),manifestSHA256=digest(root/"manifest.json"),torch=torch.__version__,
                  halos=halos,results=rows,sgdResume=steps,publishedSHA256=digest(ref_file),publishedMaxAbs=published,
                  publishedPyTorchMaxAbs=float((reference-golden).abs().max()),atol=ATOL,rtol=RTOL),f,indent=2,allow_nan=False);f.write("\n")
    print(len(halos),"halo controls and",len(rows),"model/device comparisons passed")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("client","cases","upstream","receipt"):p.add_argument(n,type=Path)
    a=p.parse_args();check(a.client.resolve(),a.cases,a.upstream,a.receipt)
