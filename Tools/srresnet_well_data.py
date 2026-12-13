"""Stage two bounded 3-D test cubes from the publisher's pinned Athena++ HDF5 file."""
import argparse
import hashlib
import json
from pathlib import Path
import ssl
import tempfile

import certifi
import fsspec
import h5py
import numpy as np
import requests
import yaml

REPO="polymathic-ai/turbulent_radiative_layer_3D"
REV="26fe3aa1ce19d374f1f83f1346650d0efba5046d"
MEMBER="data/test/turbulent_radiative_layer_tcool_1.00.hdf5"
SIZE=8472536544
LFS="21a43594123065859fedc31ef1bd1298712f5964d638e9e2f7c736e994cbfafc"
STATS="ba7100db897192a92c8f8bae12592b5bb4ac7333904a0f4aa926e7953b374b95"
URL=f"https://huggingface.co/datasets/{REPO}/resolve/{REV}"


def digest(file):
    with file.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def stage(out):
    if (out/"source.json").exists():
        record=json.loads((out/"source.json").read_text())
        if (record["revision"],record["lfsObjectSHA256"],record["statisticsSHA256"])!=(REV,LFS,STATS):
            raise ValueError("Unexpected cached source")
        for row in record["cases"]:
            if digest(out/row["file"])!=row["sha256"]:raise ValueError("Cached case checksum differs")
        return record
    out.mkdir(parents=True,exist_ok=True)
    response=requests.get(f"https://huggingface.co/api/datasets/{REPO}/revision/{REV}",params={"blobs":"true"},timeout=20)
    response.raise_for_status();info=response.json()
    entry=next(e for e in info["siblings"] if e["rfilename"]==MEMBER)
    if info["sha"]!=REV or entry["size"]!=SIZE or entry["lfs"]["sha256"]!=LFS:raise ValueError("Publisher object differs")
    response=requests.get(URL+"/stats.yaml",timeout=20);response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest()!=STATS:raise ValueError("Changed field statistics")
    stats=yaml.safe_load(response.content)
    mean,std=[np.array([stats[q]["density"],stats[q]["pressure"],*stats[q]["velocity"]],dtype="f") for q in ("mean","std")]
    fs=fsspec.filesystem("https",ssl=ssl.create_default_context(cafile=certifi.where()))
    cases=[]
    with tempfile.TemporaryDirectory(dir=out) as tmp, fs.open(URL+"/"+MEMBER,mode="rb",size=SIZE,block_size=2**20) as remote, h5py.File(remote) as f:
        work=Path(tmp)
        if f["t0_fields/density"].shape!=(1,101,128,128,256) or f["t1_fields/velocity"].shape!=(1,101,128,128,256,3):
            raise ValueError("Unexpected spatial or trajectory dimensions")
        if float(f["scalars/tcool"][()])!=1.0:raise ValueError("Unexpected cooling parameter")
        slices=(slice(56,72),slice(57,71),slice(120,132))
        coordinates=[f["dimensions/"+axis][s] for axis,s in zip("xyz",slices)]
        if any(not np.all(np.diff(v)>0) for v in coordinates):raise ValueError("Coordinate order differs")
        for step in (20,80):
            # Fetch a contiguous x slab, then select y and z locally. This bounds requests and transferred bytes.
            idx=(0,step,slices[0],slice(None),slice(None))
            channels=[f["t0_fields/"+name][idx][:,slices[1],slices[2]] for name in ("density","pressure")]
            vel=f["t1_fields/velocity"][idx][:,slices[1],slices[2],:]
            raw=np.stack(channels+[vel[...,i] for i in range(3)]).transpose(0,3,2,1).copy()
            if raw.shape!=(5,12,14,16) or not np.isfinite(raw).all():raise ValueError("Invalid extracted volume")
            coarse=raw.reshape(5,6,2,7,2,8,2).mean(axis=(2,4,6))
            x=((coarse-mean[:,None,None,None])/std[:,None,None,None])[None].astype("f")
            name=f"volume-{step}.npz";p=work/name
            np.savez(p,input=x,velocity=raw[2:][None],mean=mean,std=std)
            cases.append(dict(step=step,time=float(f["dimensions/time"][step]),file=name,sha256=digest(p)))
        record=dict(repository=REPO,revision=REV,member=MEMBER,lfsObjectSHA256=LFS,objectBytes=SIZE,
                    statisticsSHA256=STATS,simulation="Athena++ turbulent radiative mixing layer",split="test",trajectory=0,
                    xyzIndices=[[56,72],[57,71],[120,132]],xyzCenterBounds=[[float(v[0]),float(v[-1])] for v in coordinates],
                    channels=["density","pressure","velocity_x","velocity_y","velocity_z"],input="2x2x2 cell means, standardized with publisher statistics",
                    layout="NCDHW with D=z, H=y, W=x",cases=cases)
        for row in cases:(work/row["file"]).replace(out/row["file"])
        manifest=work/"source.json";manifest.write_text(json.dumps(record,indent=2)+"\n");manifest.replace(out/"source.json")
    return record


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path)
    print(json.dumps(stage(p.parse_args().output)["cases"],indent=2))
