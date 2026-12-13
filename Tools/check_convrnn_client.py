"""Compare Swift recurrent rollouts, VJPs, inactive parameters and process-separated SGD to PyTorch."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch
from safetensors.torch import load_file,save_file
from safetensors import safe_open
from check_fno_client import digest
from check_meshgraph_client import call
from check_srresnet_client import tensor,identical,check_vjp
from convrnn_reference import ATOL,RTOL,TYPES,vjp
from fno_reference import encoded


def scores(actual,ref):
    if actual["unusedParameters"]!=ref["unusedParameters"]:raise ValueError("Disconnected parameter set differs")
    return check_vjp({k:v for k,v in actual.items() if k!="unusedParameters"},
                     {k:v for k,v in ref.items() if k!="unusedParameters"},ATOL,RTOL)


def check_initialized(client,state,model,x,q,source,rt,device,temporary):
    gold=vjp(model,x,q)
    native=call(client,"gradient",state,source,rt,device)
    try:
        return dict(strictFP32=True,maxAbs=scores(native,gold))
    except ValueError as failure:
        first_failure=str(failure)
    # Preserve the original FP32 failure. A second oracle is admissible only after locating
    # an actual sign change at the same coordinate in the unmodified higher-precision model.
    def traced(net,features,probe):
        gate=[]
        hook=net.rnn_layer.activation_fn.register_forward_pre_hook(lambda _mod,args:gate.append(args[0].detach().clone()))
        try:
            net.zero_grad(set_to_none=True);features=features.detach().requires_grad_()
            y=net(features);loss=(y*probe).sum();loss.backward()
            result=dict(prediction=encoded(y.float()),loss=encoded(loss.float()),inputGradient=encoded(features.grad.float()),
                        parameterGradients={k:encoded(p.grad.float()) for k,p in net.named_parameters() if p.grad is not None},
                        unusedParameters=sorted(k for k,p in net.named_parameters() if p.grad is None))
            return gate,result
        finally:hook.remove()
    import copy
    gates32,_=traced(model,x,q);gates64,high=traced(copy.deepcopy(model).double(),x.double(),q.double())
    flipped=[]
    for step,(lo,hi) in enumerate(zip(gates32,gates64,strict=True)):
        for idx in torch.nonzero((lo>0)!=(hi>0)).tolist():
            coord=tuple(idx);a=lo[coord].item();b=hi[coord].item()
            if max(abs(a),abs(b))>2*torch.finfo(torch.float32).eps:raise ValueError("Not an FP32 threshold ambiguity")
            flipped.append((step,idx,a,b))
    if len(flipped)!=1:raise ValueError(f"Unexplained native-initialized FP32 comparison: {first_failure}")
    step,coord,a,b=flipped[0];double_scores=scores(native,high)
    raw={k:float((tensor(native["parameterGradients"][k])-tensor(val)).abs().max()) for k,val in gold["parameterGradients"].items()}
    biased=[]
    with safe_open(state,framework="pt") as source_state:meta=source_state.metadata()
    for drag in (-1e-4,1e-4):
        p=load_file(state);p["rnn_layer.conv_2.conv.bias"][coord[1]]+=drag
        displaced=temporary/f"perturbed-{drag}.safetensors";save_file(p,str(displaced),metadata=meta)
        control=copy.deepcopy(model);control.load_state_dict(p,strict=True)
        captured,want=traced(control,x,q);candidate=call(client,"gradient",displaced,source,rt,device)
        err=scores(candidate,want);pre=captured[step][tuple(coord)].item()
        if pre*drag<=0:raise ValueError("Perturbation did not cross the identified gate")
        biased.append(dict(biasChange=drag,preactivation=pre,strictFP32=True,
                           maxParameterError=max(err["parameterGradients"].values())))
    return dict(strictFP32=False,firstFP32Failure=first_failure,rawFP32MaxParameterError=max(raw.values()),
                step=step,coordinate=coord,torchFP32Preactivation=a,torchFP64Preactivation=b,
                unmodifiedFP64MaxAbs=double_scores,oneSidedControls=biased)


def verify(client,root,receipt):
    torch.set_num_threads(1);manifest=json.loads((root/"manifest.json").read_text())
    assert (manifest["atol"],manifest["rtol"])==(ATOL,RTOL)
    rows=[];updates=[];empty_batches=[]
    with tempfile.TemporaryDirectory() as temp:
        w=Path(temp);rt=w/"rt.safetensors";req=w/"request.json";inp=w/"input.npy";out=w/"out.npy"
        for c in manifest["cases"]:
            case=root/c["name"];state=case/"state.safetensors";source=case/"input.json";target=case/"reference.json"
            if digest(source)!=c["inputSHA256"] or digest(target)!=c["referenceSHA256"]:raise ValueError("Changed recurrent control")
            original=json.loads(source.read_text());ref=json.loads(target.read_text())
            x=tensor(original["input"]);q=tensor(original["cotangent"]);np.save(inp,x.numpy())
            for device in ("cpu","gpu"):
                actual=call(client,"gradient",state,source,rt,device)
                err=scores(actual,ref);identical(rt,state)
                call(client,"predict",rt,inp,out,device)
                y=torch.from_numpy(np.load(out,allow_pickle=False));truth=tensor(ref["prediction"])
                torch.testing.assert_close(y,truth,atol=ATOL,rtol=RTOL)
                rows.append(dict(case=c["name"],device=device,stateSHA256=digest(state),maxAbs=err,
                                 npyMaxAbs=(y-truth).abs().max().item(),roundtripExact=True,unusedParameters=actual["unusedParameters"]))
                if c["name"] in ("deep-seq-3d","deep-one-2d"):
                    model=TYPES[c["config"]["family"]](**c["rawConfig"]).eval()
                    initial=load_file(state);model.load_state_dict(initial,strict=True)
                    opt=torch.optim.SGD(model.parameters(),lr=.002);src=state
                    for step in (1,2):
                        features=x if step==1 else x.flip((2,-1))*.7+.07
                        probe=q if step==1 else q.flip((2,-2))*.8
                        expected=vjp(model,features,probe);opt.step()
                        req.write_text(json.dumps(dict(input=encoded(features),cotangent=encoded(probe),learningRate=.002)))
                        new=w/f"{device}-step-{step}.safetensors";got=call(client,"sgd-step",src,req,new,device)
                        measured=scores(got,expected);p=load_file(new);canonical=dict(model.named_parameters())
                        for k,v in model.state_dict().items():torch.testing.assert_close(p[k],v,atol=ATOL,rtol=RTOL)
                        if any(not torch.equal(p[k],initial[k]) for k in expected["unusedParameters"]):raise ValueError("Disconnected weight was updated")
                        with torch.no_grad():expected_y=model(features)
                        np.save(w/"resume-input.npy",features.numpy())
                        call(client,"predict",new,w/"resume-input.npy",out,device)
                        resumed=torch.from_numpy(np.load(out));torch.testing.assert_close(resumed,expected_y,atol=ATOL,rtol=RTOL)
                        updates.append(dict(case=c["name"],device=device,step=step,unusedUnchanged=True,
                            maxWeightError=max(float((p[k]-v.detach()).abs().max()) for k,v in canonical.items()),
                            maxGradientError=max(measured["parameterGradients"].values()),resumedMaxAbs=float((resumed-expected_y).abs().max())))
                        src=new
            cfg=w/"config.json";cfg.write_text(json.dumps(c["config"]));fresh=w/"fresh.safetensors"
            call(client,"init",cfg,"1493",fresh,"gpu")
            model=TYPES[c["config"]["family"]](**c["rawConfig"]);model.load_state_dict(load_file(fresh),strict=True)
            for device,row in zip(("cpu","gpu"),rows[-2:],strict=True):
                row["nativeInit"]=check_initialized(client,fresh,model,x,q,source,rt,device,w)
            if c["name"] in ("one2many_2d","seq2seq_3d"):
                blank=x[:0].clone();cot=q[:0].clone();expected=vjp(model,blank,cot)
                req.write_text(json.dumps(dict(input=encoded(blank),cotangent=encoded(cot))))
                for device in ("cpu","gpu"):
                    actual=call(client,"gradient",fresh,req,rt,device)
                    scores(actual,expected);identical(fresh,rt)
                    empty_batches.append(dict(case=c["name"],device=device,outputShape=expected["prediction"]["shape"]))
            print(c["name"],"passed",flush=True)
        # Truncated time axes and contradictory copies of shared decoder weights are invalid.
        state=root/"deep-seq-3d/state.safetensors";source=root/"deep-seq-3d/input.json"
        values=load_file(state)
        alias=next(k for k in values if k.startswith("upsampling_layers.") and k.endswith(".weight") and "trans_conv" in k)
        values[alias]=values[alias]+.1
        with safe_open(state,framework="pt") as f:meta=f.metadata()
        bad=w/"bad.safetensors";save_file(values,str(bad),metadata=meta)
        proc=subprocess.run([client,"gradient",bad,source,rt,"cpu"],capture_output=True)
        if proc.returncode<=0 or b"Conflicting ConvRNN alias" not in proc.stderr:raise ValueError("Conflicting aliases accepted")
        x=tensor(json.loads(source.read_text())["input"])[:,:,:1];np.save(inp,x.numpy());before=digest(out)
        proc=subprocess.run([client,"predict",state,inp,out,"cpu"],capture_output=True)
        if proc.returncode<=0 or digest(out)!=before:raise ValueError("Invalid sequence changed the output")
    with receipt.open("x") as f:
        json.dump(dict(clientSHA256=digest(client),manifestSHA256=digest(root/"manifest.json"),atol=ATOL,rtol=RTOL,
                       results=rows,resumedSGD=updates,emptyBatches=empty_batches,invalidInputPreservesOutput=True,conflictingAliasRejected=True),
                  f,indent=2,allow_nan=False);f.write("\n")
    print(len(rows),"configuration/device comparisons and",len(updates),"resumed updates passed")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("client","cases","receipt"):p.add_argument(n,type=Path)
    a=p.parse_args();verify(a.client.resolve(),a.cases,a.receipt)
