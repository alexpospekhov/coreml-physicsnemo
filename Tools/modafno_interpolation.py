"""Evaluate the pretrained NGC interpolator between two observed ERA5 analysis endpoints."""
import argparse
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import h5py
import numpy as np
import torch
from physicsnemo.utils.zenith_angle import cos_zenith_angle
from modafno_reference import load_ngc

LEVELS=[50,100,150,200,250,300,400,500,600,700,850,925,1000]
CHANNELS="u10m v10m u100m v100m t2m sp msl tcwv".split()+[f"{v}{l}" for v in "uvztq" for l in LEVELS]
EXPECTED={
    "global_means.npy":"ed8b60cd9403f34c721e37fc585dc8787219b1ea0d5d26a06d6b3c699a964fbf",
    "global_stds.npy":"98511d068dccc0381dd88b6d776e76d196132fe9f3c592cebc9ed86b54be5f3a",
    "land_sea_mask.nc":"ac5d93fbc2a7afc100cd8599fb6b324cfc2f2d20706f6e8df0b92f5bf61c6e61",
    "orography.nc":"ebc93b1aeb0060fd5289b9b995f584c9b41abd40642afe34575dc619a310d66d",
}


def sha(file):
    with file.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def analyses(folder):
    e=folder/"era5"
    manifest=json.loads((e/"manifest.json").read_text())
    if manifest["channels"]!=CHANNELS or manifest["timesUTC"]!=[f"2018-01-01T{h:02}:00:00Z" for h in (0,3,6)]:
        raise ValueError("Wrong archive order or time")
    units={k["name"]:s["units"] for s in manifest["sources"] for k in s["fields"]}
    for c in CHANNELS:
        unit=("m s**-1" if c[0] in "uv" else "kg m**-2" if c=="tcwv" else "K" if c[0]=="t"
              else "Pa" if c in ("sp","msl") else "m**2 s**-2" if c[0]=="z" else "kg kg**-1")
        if units[c]!=unit:raise ValueError(f"Unexpected units for {c}: {units[c]}")
    states=[]
    for h in (0,3,6):
        file=e/f"2018-01-01T{h:02}Z.npy"
        if sha(file)!=manifest["states"][file.name]:raise ValueError("Changed analysis")
        s=np.load(file,mmap_mode="r",allow_pickle=False)
        if s.shape!=(73,720,1440) or not np.isfinite(s).all():raise ValueError("Invalid ERA5 input")
        states.append(s)
    return states,units


def norm_arrays(folder):
    for name,expected in EXPECTED.items():
        if sha(folder/name)!=expected:raise ValueError("NGC asset differs: "+name)
    mu,sigma=[np.load(folder/name,allow_pickle=False).astype("f")[:,:73] for name in ("global_means.npy","global_stds.npy")]
    if mu.shape!=(1,73,1,1) or sigma.shape!=mu.shape or not np.all(sigma>0):raise ValueError("Invalid stats")
    return mu,sigma


def prepare(folder):
    (start,_,end),_=analyses(folder)
    mean,std=norm_arrays(folder)
    lat,lon=np.meshgrid(np.arange(90,-90,-.25),np.arange(1440)*.25,indexing="ij")
    def fixed(name,var):
        with h5py.File(folder/name) as h:
            np.testing.assert_array_equal(h["latitude"][:720],lat[:,0])
            np.testing.assert_array_equal(h["longitude"][:],lon[0])
            return h[var][0,:720].astype("f")
    geop=torch.from_numpy(fixed("orography.nc","Z"))
    geop=((geop-geop.mean())/geop.std()).numpy()
    mask=fixed("land_sea_mask.nc","LSM")
    out=np.lib.format.open_memmap(folder/"input.npy",mode="w+",dtype="<f4",shape=(1,155,720,1440))
    out[:,:73]=(start-mean)/std
    out[:,73:146]=(end-mean)/std
    for j,hour in enumerate((0,6,3)):
        out[0,146+j]=cos_zenith_angle(datetime(2018,1,1,hour,tzinfo=timezone.utc),lon,lat)
    for i,a in enumerate((np.sin(np.deg2rad(lat)),np.cos(np.deg2rad(lat)),np.sin(np.deg2rad(lon)),
                          np.cos(np.deg2rad(lon)),geop,mask)):out[0,149+i]=a
    if not np.isfinite(out).all():raise ValueError("Nonfinite packed input")
    out.flush();del out
    np.save(folder/"modulation.npy",np.array([[.5]],dtype="f"))
    (folder/"prepared.json").write_text(json.dumps({n:sha(folder/n) for n in ("input.npy","modulation.npy")},indent=2)+"\n")


def evaluate(a):
    d=a.folder;source=json.loads((d/"prepared.json").read_text())
    for n,h in source.items():
        if sha(d/n)!=h:raise ValueError("Input changed")
    out=d/(a.op+"-normalized.npy")
    if out.exists():raise ValueError("Existing prediction")
    with tempfile.TemporaryDirectory(dir=d) as tmp:
        staged=Path(tmp)/out.name
        if a.op=="pytorch":
            _,m=load_ngc(d/"fcinterp-modafno-2x2.mdlus")
            x,t=[torch.from_numpy(np.load(d/n,allow_pickle=False)) for n in ("input.npy","modulation.npy")]
            with torch.inference_mode():y=m(x,t).numpy()
            np.save(staged,y)
        else:
            if not a.client:raise ValueError("Supply --client")
            subprocess.run([a.client.resolve(),"predict",d/"model.safetensors",d,staged,"gpu"],check=True)
        data=np.load(staged,mmap_mode="r",allow_pickle=False)
        if data.shape!=(1,73,720,1440) or not np.isfinite(data).all():raise ValueError("Invalid interpolation output")
        staged.rename(out)
    print(a.op,sha(out),flush=True)


def score(d,output):
    (x0,truth,x1),units=analyses(d)
    mu,std=norm_arrays(d)
    pred={k:np.load(d/(k+"-normalized.npy"),allow_pickle=False,mmap_mode="r")[0] for k in ("swift","pytorch")}
    w=np.cos(np.deg2rad(np.arange(90,-90,-.25)))
    rows=[]
    for i,k in enumerate(CHANNELS):
        y={n:z[i]*std[0,i]+mu[0,i] for n,z in pred.items()}
        linear=.5*(x0[i]+x1[i])
        for n,a,b in (("pytorch-ERA5",y["pytorch"],truth[i]),("swift-ERA5",y["swift"],truth[i]),
                      ("swift-pytorch",y["swift"],y["pytorch"]),("linear-ERA5",linear,truth[i])):
            delta=a.astype("d")-b.astype("d")
            reduce=lambda ar:float(np.average(ar.mean(axis=1),weights=w))
            rows.append([k,units[k],n,reduce(abs(delta)),reduce(delta),np.sqrt(reduce(delta*delta))])
    with output.open("x",newline="") as f:
        writer=csv.writer(f,lineterminator="\n");writer.writerow(["channel","unit","pair","MAE","bias","RMSE"]);writer.writerows(rows)
    print(len(rows),"rows")


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("op",choices=["prepare","pytorch","swift","score"])
    p.add_argument("folder",type=Path);p.add_argument("--client",type=Path);p.add_argument("--output",type=Path)
    a=p.parse_args();torch.set_num_threads(4)
    if a.op=="prepare":prepare(a.folder)
    elif a.op=="score":score(a.folder,a.output)
    else:evaluate(a)


if __name__=="__main__":main()
