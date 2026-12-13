"""Cross-check independent native runs against a frozen, hash-pinned full-field reference."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
from cmip6_checkpoint import restore,SHA

SHAPE=(1,75,768,1536)


def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def metrics(path,ref):
    x=np.memmap(path,dtype="<f4",mode="r",shape=SHAPE)
    y=np.memmap(ref,dtype="<f4",mode="r",shape=SHAPE)
    s=0.;m=0.
    for i in range(75):
        delta=np.abs(x[0,i].astype("d")-y[0,i])
        if not np.isfinite(delta).all():raise ValueError("Nonfinite replay")
        s+=delta.sum();m=max(m,delta.max())
    return dict(mae=s/x.size,max_abs=m)


def reference(kind,weights,src,device,dest):
    model,cfg,_=restore(weights,kind)
    def field(name,n):
        data=np.memmap(src/name,dtype="<f4",mode="c",shape=(1,n,768,1536))
        return torch.from_numpy(data).to(device)
    x=field("weather.f32",cfg["img_in_channels"]-4)
    model.to(device)
    with torch.inference_mode():
        if kind=="regression":y=model(torch.zeros_like(x[:,:75]),x)
        else:y=model(field("state.f32",75),x,torch.tensor([.5],device=device))
        y.cpu().numpy().astype("<f4",copy=False).tofile(dest)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.mkdir()
    torch.set_num_threads(4)
    rows=[]
    for kind in ("regression","diffusion"):
        src=a.root/f"cmip6-{kind}-check"
        old=json.loads((src/"receipt.json").read_text())
        assert sha(src/"weather.f32")==old["cases"][0]["normalized_condition_sha256"]
        if kind=="diffusion":assert sha(src/"state.f32")==old["cases"][0]["state_sha256"]
        folder=a.out/kind;folder.mkdir()
        asset=a.root/f"cmip6-{kind}-v3"/f"CorrDiff-CMIP6-{kind.title()}.aimodel"
        for name, expected in old["asset_files"].items():
            if sha(asset/name)!=expected:raise ValueError(f"Changed {kind} graph file: {name}")
        if sha(src/"swift.f32")!=old["cases"][0]["output_sha256"]:raise ValueError("Changed original Swift output")
        ref=folder/"cpu.f32"
        for device,label in [("cpu","cpu"),("mps","mps-a"),("mps","mps-b")]:
            reference(kind,a.root/"cmip6-weights"/(kind+".mdlus"),src,device,folder/(label+".f32"))
            gc.collect();torch.mps.empty_cache()
            print(kind,label,"complete",flush=True)
        exe=a.root/"CoreAICMIP6Client"
        assert sha(exe)==old["client_sha256"]
        for label in ["swift-a","swift-b"]:
            cmd=[exe,asset,src/"weather.f32",folder/(label+".f32")]
            if kind=="diffusion":cmd.append(src/"state.f32")
            subprocess.run(cmd,check=True)
        paths={n:folder/(n+".f32") for n in ["cpu","mps-a","mps-b","swift-a","swift-b"]}
        paths.update(first=src/"swift.f32",traced=a.root/"cmip6-placement"/(kind+"-observed.f32"))
        row=dict(kind=kind,checkpoint_sha256=SHA[kind],inputs=old["cases"][0]["normalized_condition_sha256"],
                 output_sha256={n:sha(path) for n,path in paths.items()},
                 vs_frozen_cpu={n:metrics(path,ref) for n,path in paths.items() if n!="cpu"},
                 repeat_delta={n:metrics(paths[n+"-a"],paths[n+"-b"]) for n in ["mps","swift"]})
        rows.append(row)
        (a.out/"results.json").write_text(json.dumps(dict(torch=str(torch.__version__),cpu_threads=4,synthetic=True,cases=rows),indent=2)+"\n")


if __name__=="__main__":main()
