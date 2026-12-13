"""Stage 00/06/12 UTC on Jan 1 2018 from the public NSF NCAR archive for FourCastNet v1."""
import argparse
import concurrent.futures
from datetime import datetime, timedelta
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

CHANNELS = "u10m v10m t2m sp msl t850 u1000 v1000 z1000 u850 v850 z850 u500 v500 z500 t500 z50 r500 r850 tcwv u100m v100m u250 v250 z250 t250".split()
SURFACE = dict(u10m="128_165_10u",v10m="128_166_10v",t2m="128_167_2t",sp="128_134_sp",
               msl="128_151_msl",tcwv="128_137_tcwv",u100m="228_246_100u",v100m="228_247_100v")
PRESSURE = dict(u="128_131_u",v="128_132_v",z="128_129_z",t="128_130_t",r="128_157_r")
BASE = "https://nsf-ncar-era5.s3.amazonaws.com"
HOURS = (0,6,12)


def fetch_group(field, directory, channels=CHANNELS, hours=HOURS):
    directory=Path(directory)
    is_surface=field in SURFACE
    domain="sfc" if is_surface else "pl"
    code=SURFACE[field] if is_surface else ("128_133_q" if field=="q" else PRESSURE[field])
    grid="ll025uv" if field in ("u","v") else "ll025sc"
    end="2018013123" if is_surface else "2018010123"
    key=f"e5.oper.an.{domain}/201801/e5.oper.an.{domain}.{code}.{grid}.2018010100_{end}.nc"
    url=BASE+"/"+key
    response=requests.head(url,timeout=30)
    response.raise_for_status()
    etag=response.headers["ETag"]
    ssl_ctx=ssl.create_default_context(cafile=certifi.where())
    with fsspec.open(url,mode="rb",ssl=ssl_ctx,block_size=2**20,headers={"If-Match":etag}) as remote,h5py.File(remote) as f:
        # The archived HDF5 variable names for some single-level fields begin with VAR_.
        matches=[v for v in f.values() if "ecmwf_parameter" in v.attrs and
                 int(np.asarray(v.attrs["ecmwf_parameter"]).item())==int(code.split("_")[1])]
        if len(matches)!=1: raise ValueError(f"Did not resolve unique {code} in {list(f)}")
        var=matches[0]
        lat,lon=f["latitude"][:],f["longitude"][:]
        np.testing.assert_array_equal(lat,np.linspace(90,-90,721))
        np.testing.assert_array_equal(lon,np.arange(1440)*.25)
        if f["time"].attrs["units"].decode()!="hours since 1900-01-01 00:00:00":raise ValueError("Time basis differs")
        tags={"date_i":int((datetime(2018,1,1)-datetime(1900,1,1)).total_seconds()/3600)}
        unit=var.attrs["units"].decode()
        info=dict(url=url,etag=etag,parameter=code,variable=var.name,units=unit,fields=[])
        if not is_surface and f["level"].attrs["units"]!=b"hPa":raise ValueError("Unexpected level unit")
        expected_dims=["time","latitude","longitude"] if is_surface else ["time","level","latitude","longitude"]
        if [v[0].name.split("/")[-1] for v in var.dims]!=expected_dims:raise ValueError(f"{code}: incompatible axes")
        selected=[k for k in channels if k==field] if is_surface else [k for k in channels if k not in SURFACE and k[0]==field]
        for hour in hours:
            valid=datetime(2018,1,1)+timedelta(hours=hour)
            if int(f["time"][hour])!=tags["date_i"]+hour or int(f["utc_date"][hour])!=int(valid.strftime("%Y%m%d%H")):
                raise ValueError("Analysis time mismatch")
            # NCAR stores all pressure levels of one hour in a compressed chunk.
            all_levels=var[hour]
            for name in selected:
                if is_surface:raw=all_levels
                else:
                    hit=np.flatnonzero(f["level"][:]==int(name[1:]))
                    if len(hit)!=1:raise ValueError(f"Missing {name} level")
                    raw=all_levels[int(hit[0])]
                raw=raw[:720,:]
                if raw.shape!=(720,1440) or not np.isfinite(raw).all():raise ValueError(f"Incomplete {name}")
                for attr in ("_FillValue","missing_value"):
                    if attr in var.attrs and np.any(raw==var.attrs[attr]):raise ValueError(f"Missing values in {name}")
                arr=np.ascontiguousarray(raw.astype(np.float32)*float(var.attrs.get("scale_factor",1))+float(var.attrs.get("add_offset",0)),dtype="<f4")
                np.save(directory/f"{hour:02}-{name}.npy",arr)
                info["fields"].append(dict(name=name,hour=hour,sha256=hashlib.sha256(arr.tobytes()).hexdigest()))
    print("staged",field,selected,unit,flush=True)
    return info


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path)
    p.add_argument("--modafno",action="store_true",help="Stage 73 channels for the 00Z/06Z endpoint interpolation and 03Z verification")
    a=p.parse_args()
    if a.modafno:
        levels=[50,100,150,200,250,300,400,500,600,700,850,925,1000]
        channels="u10m v10m u100m v100m t2m sp msl tcwv".split()+[f"{v}{n}" for v in "uvztq" for n in levels]
        hours=(0,3,6)
        fields=[*SURFACE,"u","v","z","t","q"]
        split="evaluation date; membership in the checkpoint training partition unverified"
    else:
        channels=CHANNELS;hours=HOURS;fields=[*SURFACE,*PRESSURE]
        split="2018–2019 evaluation period in NVIDIA model card"
    a.output.mkdir(exist_ok=True,parents=True)
    if (a.output/"manifest.json").exists():raise ValueError("Choose a new destination")
    with tempfile.TemporaryDirectory(dir=a.output) as tmp,concurrent.futures.ProcessPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(fetch_group,k,tmp,channels,hours) for k in fields]
        sources=[future.result() for future in futures]
        states={}
        for hour in hours:
            arr=np.stack([np.load(Path(tmp)/f"{hour:02}-{k}.npy",allow_pickle=False) for k in channels])
            path=a.output/f"2018-01-01T{hour:02}Z.npy"
            np.save(path,arr)
            states[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        result=dict(timesUTC=[f"2018-01-01T{h:02}:00:00Z" for h in hours],channels=channels,
                    shape=[len(channels),720,1440],latitude="90 to -89.75, step -0.25",longitude="0 to 359.75, step 0.25",
                    split=split,sources=sources,states=states)
        (a.output/"manifest.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":main()
