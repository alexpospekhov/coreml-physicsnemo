"""Verify both Pix2Pix architectures on CPU and GPU including checkpoints, masks, VJP and NPY output."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import torch
from safetensors.torch import load_file
from check_fno_client import digest
from check_meshgraph_client import call
from check_srresnet_client import check_vjp,check_buffers,identical,tensor
from pix2pix_reference import ATOL,RTOL,build,case_vjp


def check(client,folder,receipt):
    torch.set_num_threads(1)
    manifest=json.loads((folder/"manifest.json").read_text())
    assert (manifest["atol"],manifest["rtol"])==(ATOL,RTOL)
    rows=[]
    with tempfile.TemporaryDirectory() as tmp:
        w=Path(tmp);rt=w/"rt.safetensors";trained=w/"trained.safetensors";resumed=w/"resumed.safetensors"
        for c in manifest["cases"]:
            case=folder/c["name"];state=case/"state.safetensors"
            req=case/"input.json";train_req=case/"training-input.json";ref=case/"reference.json"
            for f,k in ((req,"inputSHA256"),(train_req,"trainingInputSHA256"),(ref,"referenceSHA256")):
                if digest(f)!=c[k]:raise ValueError(f"Changed {f.name}")
            expected=json.loads(ref.read_text());request=json.loads(req.read_text());x=tensor(request["input"]);q=tensor(request["cotangent"])
            np.save(w/"input.npy",x.numpy())
            def score(actual,mode):
                try:return check_vjp(actual,expected[mode],ATOL,RTOL)
                except ValueError as e:raise ValueError(f"{c['name']} / {device} / {mode}: {e}") from e
            for device in ("cpu","gpu"):
                evaluation=score(call(client,"gradient",state,req,rt,device),"evaluation")
                identical(state,rt)
                training=score(call(client,"train-gradient",rt,train_req,trained,device),"training")
                buffer_error=check_buffers(trained,expected["afterTraining"])
                resumed_vjp=score(call(client,"train-gradient",trained,train_req,resumed,device),"resumedTraining")
                buffer_error=max(buffer_error,check_buffers(resumed,expected["afterResume"]))
                resumed_eval=score(call(client,"gradient",resumed,req,rt,device),"resumedEval")
                identical(resumed,rt)
                call(client,"predict",rt,w/"input.npy",w/"output.npy",device)
                y=torch.from_numpy(np.load(w/"output.npy",allow_pickle=False));t=tensor(expected["resumedEval"]["prediction"])
                torch.testing.assert_close(y,t,atol=ATOL,rtol=RTOL)
                row=dict(case=c["name"],device=device,roundtripExact=True,stateSHA256=digest(state),bufferMaxAbs=buffer_error,
                         evaluation=evaluation,training=training,resumedTraining=resumed_vjp,resumedEvaluation=resumed_eval,
                         npyMaxAbs=(y-t).abs().max().item());rows.append(row)
                if c["config"]["dropout"]:
                    unmasked=dict(request,seed=1493);f=w/"dropout.json";f.write_text(json.dumps(unmasked))
                    one=call(client,"train-gradient",state,f,trained,device)
                    two=call(client,"train-gradient",state,f,resumed,device)
                    np.testing.assert_array_equal(tensor(one["prediction"]),tensor(two["prediction"]))
                    different=dict(unmasked,seed=1494);f.write_text(json.dumps(different))
                    three=call(client,"train-gradient",state,f,resumed,device)
                    if one["prediction"]==three["prediction"]:raise ValueError("Dropout seed has no effect")
                    row["seededDropoutReplay"]=True
            cfg=w/"config.json";cfg.write_text(json.dumps(c["config"]));fresh=w/"fresh.safetensors"
            call(client,"init",cfg,"1493",fresh,"gpu")
            model=build(c["config"]);model.load_state_dict(load_file(fresh),strict=True)
            oracle,_=case_vjp(model,x,q,False)
            rows[-1]["nativeInit"]=check_vjp(call(client,"gradient",fresh,req,rt,"gpu"),oracle,ATOL,RTOL)
            print(c["name"],"passed",flush=True)
    with receipt.open("x") as f:
        json.dump(dict(clientSHA256=digest(client),manifestSHA256=digest(folder/"manifest.json"),torch=torch.__version__,
                       atol=ATOL,rtol=RTOL,results=rows),f,indent=2,allow_nan=False);f.write("\n")
    print(len(rows),"configuration/device comparisons passed")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("client","cases","receipt"):p.add_argument(k,type=Path)
    a=p.parse_args();check(a.client.resolve(),a.cases,a.receipt)
