"""Run both recurrent models on matched U/V windows from the pinned public Gray–Scott test split."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch
from safetensors.torch import load_file
from convrnn_reference import ARCHIVES,ATOL,RTOL,TYPES,convert,export,native_config,REV
from convrnn_grayscott_data import stage,digest


def run(dataset,assets,upstream,client,receipt):
    torch.set_num_threads(1);source=stage(dataset);assets.mkdir(exist_ok=True,parents=True);models=[]
    if subprocess.check_output(["git","-C",upstream,"rev-parse","HEAD"],text=True).strip()!=REV:raise ValueError("Wrong source revision")
    for i,(archive_name,sha) in enumerate(ARCHIVES.items()):
        original=upstream/"test/models/rnn/data"/archive_name;state=assets/(archive_name.replace(".mdlus",".safetensors"))
        m,kind,args,legacy=convert(original,sha,None if state.exists() else state)
        models.append((m,kind,args,state,dict(checkpoint="NVIDIA regression fixture",file=archive_name,sha256=sha,legacyEmptyBuffers=legacy)))
    for i,kind in enumerate(TYPES):
        torch.manual_seed(1493+i)
        args=dict(input_channels=2,dimension=3,nr_latent_channels=8,nr_residual_blocks=2,
                  nr_downsamples=2,nr_tsteps=3,activation_fn="relu")
        m=TYPES[kind](**args).eval();state=assets/(kind+"-uv.safetensors")
        if not state.exists():export(m,kind,args,state)
        models.append((m,kind,args,state,dict(checkpoint="initialized architecture control",seed=1493+i)))
    runs=[]
    with tempfile.TemporaryDirectory(dir=assets) as tmp,torch.inference_mode():
        w=Path(tmp)
        for model,kind,args,state,weight_source in models:
            cfg=native_config(kind,args);stored=load_file(state);named=model.state_dict()
            if stored.keys()!=named.keys() or any(not torch.equal(v,named[k]) for k,v in stored.items()):raise ValueError("Weight conversion differs")
            entry=dict(config=cfg,weights=weight_source,stateSHA256=digest(state),stateFile=state.name,strictWeightsExact=True,cases=[])
            for case in source["cases"]:
                with np.load(dataset/case["file"],allow_pickle=False) as z:data=z["fields"][:cfg["inputChannels"]]
                plane=None
                if cfg["dimension"]==2:
                    plane=data.shape[2]//2;data=data[:,:,plane]
                t=cfg["timeSteps"];used=1 if kind=="One2ManyRNN" else t
                x=data[None,:,:used].copy();truth=data[None,:,used:used+t]
                y=model(torch.from_numpy(x)).numpy()
                if y.shape!=truth.shape:raise ValueError("Source frame alignment differs")
                mae=lambda a,b:np.abs(a.astype("d")-b).mean(axis=tuple(range(3,a.ndim)))[0].tolist()
                record=dict(trajectory=case["trajectory"],inputFrameStart=case["start"],targetFrameStart=case["start"]+used,
                            cropSHA256=case["sha256"],firstSpatialAxisPlaneWithinCrop=plane,inputShape=list(x.shape),outputShape=list(y.shape),
                            pytorchVsTargetMAE=mae(y,truth),persistenceVsTargetMAE=mae(x[:,:,-1:],truth),devices={})
                np.save(w/"input.npy",x)
                for dev in ("cpu","gpu"):
                    subprocess.run([client,"predict",state,w/"input.npy",w/"out.npy",dev],check=True)
                    z=np.load(w/"out.npy",allow_pickle=False)
                    if z.dtype!=np.float32 or z.shape!=truth.shape:raise ValueError("Native output file differs in shape or dtype")
                    np.testing.assert_allclose(z,y,atol=ATOL,rtol=RTOL)
                    record["devices"][dev]=dict(maxAbs=float(np.abs(z-y).max()),swiftVsTorchMAE=mae(z,y),swiftVsTargetMAE=mae(z,truth))
                entry["cases"].append(record)
            runs.append(entry)
    doc=dict(upstream=REV,source=source,clientSHA256=digest(client),torch=torch.__version__,atol=ATOL,rtol=RTOL,
             metric="Mean absolute error per channel and forecast step in source field units; equally weighted spatial samples",
             runs=runs)
    with receipt.open('x') as f:json.dump(doc,f,indent=2,allow_nan=False);f.write("\n")
    print(sum(len(c["devices"]) for m in runs for c in m["cases"]),"Gray–Scott device comparisons passed")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("dataset","assets","upstream","client","receipt"):p.add_argument(k,type=Path)
    a=p.parse_args();run(a.dataset,a.assets,a.upstream,a.client.resolve(),a.receipt)
