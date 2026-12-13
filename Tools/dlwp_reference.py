"""Pinned cubed-sphere padding, forward, VJP and trained-state conversion for NVIDIA DLWP."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile
import zipfile

import numpy as np
import torch
from safetensors.torch import save_file
from physicsnemo.models.dlwp import DLWP
from physicsnemo.models.dlwp.dlwp import _pad_periodically_equatorial as equator, _pad_periodically_polar as pole
from check_fno_client import digest
from fno_reference import encoded,write

REV="7e08f49f0af9af547f5834abbdcb7c486e2a4f32"
ATOL,RTOL=4e-5,3e-4
SCHEMA="PhysicsNeMo.DLWP.1"


def configuration(c):
    low,high=c.get("clamp_activation",(None,10.0))
    return dict(inputChannels=c["nr_input_channels"],outputChannels=c["nr_output_channels"],
                width=c.get("nr_initial_channels",64),depth=c.get("depth",2),
                activation=c.get("activation_fn","leaky_relu"),lower=low,upper=high)


def export(m,c,path):
    state={k:v.detach().cpu().contiguous().clone() for k,v in m.state_dict().items()}
    save_file(state,str(path),metadata={"schema":SCHEMA,"configuration":json.dumps(configuration(c),sort_keys=True)})


def convert(path,expected,out):
    if digest(path)!=expected:raise ValueError("Checkpoint digest differs")
    if tarfile.is_tarfile(path):
        with tarfile.open(path) as t:
            meta=json.load(t.extractfile("args.json"));blob=t.extractfile("model.pt").read()
    else:
        with zipfile.ZipFile(path) as z:meta=json.loads(z.read("args.json"));blob=z.read("model.pt")
    if meta["__name__"]!="DLWP":raise ValueError("Unexpected checkpoint class")
    cfg=meta["__args__"];m=DLWP(**cfg).eval()
    state=torch.load(io.BytesIO(blob),weights_only=True,map_location="cpu")
    if all(k.startswith("module.") for k in state):state={k.removeprefix("module."):v for k,v in state.items()}
    for k,v in state.items():
        if k.endswith("device_buffer") and v.numel():raise ValueError("Unexpected device marker")
    m.load_state_dict(state,strict=True)
    if out is not None:export(m,cfg,out)
    return m,cfg


def halo(n,p):
    a=torch.arange(6*n*n,dtype=torch.int32).reshape(6,n,n)
    if p==0:return a.numpy()
    out=[equator(a[i],a[(i-1)%4],a[(i+1)%4],a[5],a[4],nr_rot=i,size=p) for i in range(4)]
    out.append(pole(a[4],a[3],a[1],a[0],a[5],rot_axis_left=(-1,-2),rot_axis_right=(-2,-1),size=p))
    out.append(pole(a[5],a[3],a[1],a[4],a[0],rot_axis_left=(-2,-1),rot_axis_right=(-1,-2),size=p))
    return torch.stack(out).numpy()


def fixtures(out):
    from srresnet_reference import vjp
    torch.set_num_threads(1);out.mkdir();rows=[];halos=[]
    for n,p in [(1,0),(1,1),(4,1),(5,2),(8,3),(4,4)]:
        name=f"halo-{n}-{p}.npy";np.save(out/name,halo(n,p))
        halos.append(dict(side=n,radius=p,file=name,sha256=digest(out/name)))
    for i,(n,depth,width,cin,cout,b,act,clamp) in enumerate((
            (8,1,3,2,3,2,"leaky_relu",(None,10.)),(12,2,4,3,2,1,"prelu",(-.22,.32)),
            (8,3,3,1,2,1,"silu",(None,None)),(4,2,2,2,1,2,"capped_gelu",(None,.45)))):
        torch.manual_seed(1493+i);cfg=dict(nr_input_channels=cin,nr_output_channels=cout,nr_initial_channels=width,
                                           depth=depth,activation_fn=act,clamp_activation=clamp)
        m=DLWP(**cfg).eval();name=f"depth{depth}-{act}";folder=out/name;folder.mkdir()
        x=torch.randn(b,cin,6,n,n);q=torch.randn(b,cout,6,n,n)/(b*cout*6*n*n)**.5
        export(m,cfg,folder/"state.safetensors")
        reference=vjp(m,x,q,False)
        rows.append(dict(name=name,config=configuration(cfg),rawConfig=cfg,inputSHA256=write(folder/"input.json",dict(input=encoded(x),cotangent=encoded(q))),
                         referenceSHA256=write(folder/"reference.json",reference)))
    write(out/"manifest.json",dict(upstream=REV,torch=torch.__version__,atol=ATOL,rtol=RTOL,cases=rows,halos=halos))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest="op",required=True)
    a=s.add_parser("reference");a.add_argument("out",type=Path)
    a=s.add_parser("convert");a.add_argument("source",type=Path);a.add_argument("sha");a.add_argument("out",type=Path)
    a=p.parse_args()
    if a.op=="reference":fixtures(a.out)
    else:convert(a.source,a.sha,a.out)
