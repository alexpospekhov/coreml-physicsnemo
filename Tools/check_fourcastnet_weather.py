"""Evaluate a +6/+12 h autoregressive FourCastNet forecast on pinned ERA5 analysis states."""
import argparse
import csv
import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from fourcastnet_era5 import CHANNELS
from fourcastnet_provenance import ROOT, STATS, trained_state

SHAPE=(26,720,1440)


def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def read_inputs(source):
    folder=source/"era5"
    manifest=json.loads((folder/"manifest.json").read_text())
    if manifest["channels"]!=CHANNELS or tuple(manifest["shape"])!=SHAPE:
        raise ValueError("Incompatible validation data")
    units={}
    for src in manifest["sources"]:
        for part in src["fields"]:units[part["name"]]=src["units"]
    for c in CHANNELS:
        expect="m s**-1" if c.startswith(("v","u")) else ("kg m**-2" if c=="tcwv" else "K" if c.startswith("t")
                 else "Pa" if c in ("sp","msl") else "%" if c.startswith("r") else "m**2 s**-2")
        if units[c]!=expect:raise ValueError(f"{c} unit mismatch: {units[c]!r}, expected {expect!r}")
    states=[]
    for h in (0,6,12):
        p=folder/f"2018-01-01T{h:02}Z.npy"
        if manifest["states"][p.name]!=sha(p):raise ValueError("Unexpected ERA5 artifact")
        state=np.load(p,mmap_mode="r",allow_pickle=False)
        if state.shape!=SHAPE or not np.isfinite(state).all():raise ValueError("Invalid ERA5 state")
        states.append(state)
    for n,s in STATS.items():
        if sha(source/n)!=s:raise ValueError(f"Unexpected normalization {n}")
    center,scale=[np.load(source/n,allow_pickle=False).astype(np.float32)[0] for n in ("global_means.npy","global_stds.npy")]
    if not np.all(scale>0):raise ValueError("Invalid training standard deviation")
    return states,center,scale,units


def predict(a,states,center,scale):
    folder=a.source/("forecast-"+a.action)
    if folder.exists():raise ValueError(f"Existing run {folder}")
    if a.action=="pytorch":
        import torch
        from physicsnemo.models.afno import AFNO
        torch.set_num_threads(4)
        cfg,state=trained_state(a.source/"fcn.mdlus")
        model=AFNO(**cfg).eval()
        model.load_state_dict(state,strict=True)
        del state
        def call(grid):
            with torch.inference_mode():return model(torch.from_numpy(grid[None])).numpy()[0]
    elif a.action=="swift":
        if a.client is None:raise ValueError("--client required")
        def call(grid):
            with tempfile.TemporaryDirectory(dir=a.source) as tmp:
                input_path=Path(tmp)/"input.npy";out=Path(tmp)/"output.npy"
                np.save(input_path,grid[None])
                subprocess.run([a.client.resolve(),"predict",a.source/"fcn.safetensors",input_path,out,"gpu"],check=True)
                return np.load(out,allow_pickle=False)[0]
    else:
        import coremltools as ct
        if a.action=="coreml-restored":
            package=a.source/"FourCastNet-v1-fullband.mlpackage"
            files=json.loads((a.source/"fullband-hashes.json").read_text())["files"]
        else:
            inv=json.loads((ROOT/"Docs/PHYSICSNEMO_APPLE_COVERAGE.json").read_text())
            entry=next(x for x in inv["packages"] if x["name"]=="FourCastNet")
            if a.preview is None:raise ValueError("Supply the local verified preview tree")
            package=a.preview/entry["previewPackage"]
            files={k:v["sha256"] for k,v in entry["files"].items()}
        for member,expected in files.items():
            if sha(package/member)!=expected:raise ValueError("Unexpected Core ML package")
        model=ct.models.MLModel(str(package),compute_units=ct.ComputeUnit.ALL)
        def call(grid):
            out=model.predict({"global_atmospheric_state":grid[None].astype(np.float16)})
            return out["forecast_atmospheric_state"][0].astype(np.float32)
    with tempfile.TemporaryDirectory(dir=a.source) as tmp:
        staged=Path(tmp)/folder.name
        staged.mkdir()
        files=[]
        physical=states[0]
        for h in (6,12):
            normalized=np.ascontiguousarray((physical-center)/scale,dtype=np.float32)
            start=time.monotonic()
            out=call(normalized)
            if out.shape!=SHAPE or not np.isfinite(out).all():raise ValueError("Invalid prediction")
            physical=out*scale+center
            path=staged/f"plus-{h}.npy"
            np.save(path,physical)
            files.append(dict(file=path.name,sha256=sha(path),seconds=time.monotonic()-start))
            print(a.action,h,files[-1],flush=True)
        (staged/"receipt.json").write_text(json.dumps(files,indent=2)+"\n")
        staged.rename(folder)


def score(a,states,units):
    if a.output is None:raise ValueError("--output required")
    forecasts={}
    for backend in a.backends:
        folder=a.source/("forecast-"+backend)
        entries=json.loads((folder/"receipt.json").read_text())
        if [x["file"] for x in entries]!=["plus-6.npy","plus-12.npy"]:raise ValueError("Wrong forecast lead times")
        for h,entry in zip((6,12),entries,strict=True):
            p=folder/entry["file"]
            if sha(p)!=entry["sha256"]:raise ValueError("Changed forecast")
            forecasts[backend,h]=np.load(p,mmap_mode="r",allow_pickle=False)
    # Cosine-latitude scores on the model grid. MAE and bias use the same spatial weights.
    w=np.cos(np.deg2rad(90-.25*np.arange(720)))[:,None]
    denom=w.sum()*1440
    def metric(y,t):
        diff=y.astype(np.float64)-t.astype(np.float64)
        return [float(np.sum(w*x)/denom) for x in [abs(diff),diff]]+[float(np.sqrt(np.sum(w*diff**2)/denom))]
    rows=[]
    for i,h in enumerate((6,12),1):
        pairs=[(f"{b}-ERA5",forecasts[b,h],states[i]) for b in a.backends]
        pairs+=[(f"{b}-pytorch",forecasts[b,h],forecasts["pytorch",h]) for b in a.backends if b!="pytorch"]
        pairs.append(("persistence-ERA5",states[0],states[i]))
        for tag,left,right in pairs:
            for k,ch in enumerate(CHANNELS):rows.append([h,tag,ch,units[ch],*metric(left[k],right[k])])
    with a.output.open("x",newline="") as f:
        writer=csv.writer(f,lineterminator="\n");writer.writerow(["leadHours","difference","channel","unit","MAE","bias","RMSE"]);writer.writerows(rows)
    print(len(rows),"channel comparisons",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["pytorch","coreml","coreml-restored","swift","score"])
    p.add_argument("source",type=Path)
    p.add_argument("--preview",type=Path)
    p.add_argument("--client",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--backends",nargs="+",default=["pytorch","coreml"])
    a=p.parse_args()
    states,center,scale,units=read_inputs(a.source)
    if a.action=="score":score(a,states,units)
    else:predict(a,states,center,scale)


if __name__=="__main__":main()
