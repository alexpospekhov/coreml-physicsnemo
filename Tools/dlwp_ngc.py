"""Verify the published DLWP CS64 checkpoint on its supplied two-frame ERA5 initial condition."""
import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import tempfile
import subprocess
import zipfile

import h5py
import numpy as np
import requests
import torch
from safetensors.torch import load_file
from physicsnemo.utils.zenith_angle import cos_zenith_angle
from check_fno_client import digest
from dlwp_reference import convert,export,REV
from fourcastnet_era5 import fetch_group

URL="https://api.ngc.nvidia.com/v2/models/nvidia/modulus/modulus_dlwp_cubesphere/versions/v0.2/files/dlwp_cubesphere.zip"
ZIP="4aeb81ca8d4ad861a0d480c22815e973d301f91a28ebf4a81598813f32baef88"
MODEL="d5fca730f37fd2b5d439a5cc0a17d728d351b785c6fc865305fb8f945ed8b670"
CHANNELS=["t850","z1000","z700","z500","z300","tcwv","t2m"]
INIT=datetime(2018,1,2,0,tzinfo=timezone.utc)


def assets(root):
    root.mkdir(parents=True,exist_ok=True);archive=root/"dlwp_cubesphere.zip"
    if not archive.exists():
        with tempfile.TemporaryDirectory(dir=root) as scratch:
            tmp=Path(scratch)/"download.zip"
            with requests.get(URL,stream=True,timeout=60) as first:
                first.raise_for_status()
                def copy(response):
                    response.raise_for_status()
                    with tmp.open("wb") as dest:
                        for chunk in response.iter_content(2**20):dest.write(chunk)
                if "Location" in first.headers:
                    with requests.get(first.headers["Location"],stream=True,timeout=60) as delivery:copy(delivery)
                else:copy(first)
            if digest(tmp)!=ZIP:raise ValueError("Changed NGC package")
            tmp.replace(archive)
    if digest(archive)!=ZIP:raise ValueError("Unexpected NGC package")
    members=("dlwp.mdlus","global_means.npy","global_stds.npy","initial_condition_7ch.nc",
             "map_CS64_LL721x1440.nc","map_LL721x1440_CS64.nc","latlon_grid_field_rs_cs.nc","geopotential_rs_cs.nc","land_sea_mask_rs_cs.nc")
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory(dir=root) as scratch:
        for name in members:
            path=root/name
            with z.open("dlwp/"+name) as member:expected=hashlib.file_digest(member,"sha256").hexdigest()
            if path.exists():
                if digest(path)!=expected:raise ValueError("Changed package member "+name)
                continue
            tmp=Path(scratch)/name
            with z.open("dlwp/"+name) as member,tmp.open("wb") as f:
                import shutil
                shutil.copyfileobj(member,f)
            tmp.replace(path)


def matrix(root,name,shape):
    with h5py.File(root/name) as f:
        ij=np.stack([f[k][:].astype("int64")-1 for k in ("row","col")])
        v=torch.from_numpy(f["S"][:].astype("f"))
    if ij.min()<0 or np.any(ij.max(axis=1)>=np.asarray(shape)):raise ValueError("Invalid remap coordinates")
    return torch.sparse_coo_tensor(torch.from_numpy(ij),v,shape)


def inputs(root):
    with h5py.File(root/"initial_condition_7ch.nc") as f:
        assert [k.decode() for k in f["channel"][:]]==CHANNELS and f["time"].attrs["units"]==b"hours since 2018-01-01 18:00:00"
        np.testing.assert_array_equal(f["time"][:],[0,6]);np.testing.assert_array_equal(f["lat"][:],np.linspace(90,-90,721));np.testing.assert_array_equal(f["lon"][:],np.arange(1440)*.25)
        raw=f["fields"][:]
    mu,sd=[np.load(root/("global_"+k+".npy")) for k in ("means","stds")]
    M=matrix(root,"map_LL721x1440_CS64.nc",(6*64*64,721*1440))
    x=torch.from_numpy((raw-mu)/sd).reshape(14,-1)
    cube=torch.sparse.mm(M,x.T).T.reshape(2,7,6,64,64)
    with h5py.File(root/"latlon_grid_field_rs_cs.nc") as f:lat,lon=f["latgrid"][:],f["longrid"][:]
    fields=[]
    # Reproduce the publisher's batch-one wrapper clock, including its time offset based on batch size.
    for i in (0,1):
        solar=np.maximum(cos_zenith_angle(INIT+timedelta(hours=6*i),lon,lat),0)-1/np.pi
        fields.extend([cube[i],torch.from_numpy(solar.astype("f"))[None]])
    with h5py.File(root/"land_sea_mask_rs_cs.nc") as f:fields.append(torch.from_numpy(f["lsm"][:]))
    with h5py.File(root/"geopotential_rs_cs.nc") as f:fields.append(torch.from_numpy((f["z"][:]-3724.)/8349.)[None])
    return torch.cat(fields)[None],raw[1,6,:720],float(mu[0,6,0,0]),float(sd[0,6,0,0])


def scores(pred,truth):
    w=np.cos(np.deg2rad(90.-np.arange(720)*.25));diff=pred.astype('d')-truth
    return dict(mae=float(np.average(abs(diff).mean(1),weights=w)),rmse=float(np.sqrt(np.average((diff**2).mean(1),weights=w))))


def run(root,client,receipt):
    torch.set_num_threads(2);assets(root)
    state=root/"model.safetensors";model,cfg=convert(root/"dlwp.mdlus",MODEL,None)
    if not state.exists():export(model,cfg,state)
    original=model.state_dict();stored=load_file(state)
    if original.keys()!=stored.keys() or any(not torch.equal(v,stored[k]) for k,v in original.items()):raise ValueError("Converted parameters differ")
    x,persistence,mu,sd=inputs(root);np.save(root/"model-input.npy",x.numpy())
    with torch.inference_mode():gold=model(x)
    np.save(root/"pytorch-output.npy",gold.numpy())
    era=root/"era5";era.mkdir(exist_ok=True)
    if not (era/"source.json").exists():
        record=fetch_group("t2m",era,channels=["t2m"],hours=(24,30,36))
        (era/"source.json").write_text(json.dumps(record,indent=2))
    info=json.loads((era/"source.json").read_text())
    if info["units"]!="K":raise ValueError("Unexpected temperature units")
    truth={}
    for row in info["fields"]:
        hour=row["hour"];a=np.load(era/f"{hour:02d}-t2m.npy",allow_pickle=False)
        if hashlib.sha256(a.tobytes()).hexdigest()!=row["sha256"]:raise ValueError("Changed ERA5 field")
        truth[hour]=a
    np.testing.assert_array_equal(truth[24],persistence)
    M=matrix(root,"map_CS64_LL721x1440.nc",(721*1440,6*64*64))
    def temperatures(y):
        cube=y.reshape(2,7,-1)[:,6]
        return (torch.sparse.mm(M,cube.T).T.reshape(2,721,1440).numpy()[:,:720]*sd+mu)
    original_t=temperatures(gold);runs=[]
    remapped_initial=temperatures(torch.cat([x[:,8:15],x[:,8:15]],dim=1))[0]
    channel_std=np.load(root/"global_stds.npy",allow_pickle=False).reshape(7)
    units=["K","m2/s2","m2/s2","m2/s2","m2/s2","kg/m2","K"]
    if client is not None:
        for dev in ("cpu","gpu"):
            output=root/f"swift-{dev}.npy";subprocess.run([client,"predict",state,root/"model-input.npy",output,dev],check=True)
            y=torch.from_numpy(np.load(output,allow_pickle=False))
            torch.testing.assert_close(y,gold,atol=3e-4,rtol=5e-4)
            temp=temperatures(y)
            delta=(y.double()-gold.double()).reshape(2,7,-1).abs().mean(-1).numpy()*channel_std
            runs.append(dict(device=dev,outputSHA256=digest(output),maxAbsNormalized=float((y-gold).abs().max()),
                        perChannelCubeMAE=delta.tolist(),
                        leads=[dict(hours=h,swiftVsERA5=scores(temp[i],truth[24+h]),swiftVsPyTorch=scores(temp[i],original_t[i])) for i,h in enumerate((6,12))]))
    doc=dict(upstream=REV,source=URL,archiveSHA256=ZIP,mdlusSHA256=MODEL,stateSHA256=digest(state),cfg=cfg,
             parameters=sum(t.numel() for t in model.parameters()),weights="trained NVIDIA NGC v0.2",channels=CHANNELS,channelUnits=units,
             strictStateEqual=True,torch=torch.__version__,inputSHA256=digest(root/"model-input.npy"),
             pytorchSHA256=digest(root/"pytorch-output.npy"),utcInitial=INIT.isoformat(),reference=info,temperatureUnits="K",
             solarTimesUTC=[(INIT+timedelta(hours=i)).isoformat() for i in (0,6)],inputAnalysisTimesUTC=["2018-01-01T18:00:00Z",INIT.isoformat()],
             remapVsInitial=scores(remapped_initial,persistence),
             leads=[dict(hours=h,pytorchVsERA5=scores(original_t[i],truth[24+h]),persistenceVsERA5=scores(persistence,truth[24+h]),
                         remappedPersistenceVsERA5=scores(remapped_initial,truth[24+h])) for i,h in enumerate((6,12))],
             clientSHA256=digest(client) if client else None,devices=runs,atol=3e-4,rtol=5e-4)
    with receipt.open("x") as f:json.dump(doc,f,indent=2,allow_nan=False);f.write("\n")
    print(doc["parameters"],doc["leads"],runs,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("receipt",type=Path)
    p.add_argument("--client",type=Path);a=p.parse_args()
    run(a.root,a.client.resolve() if a.client else None,a.receipt)
