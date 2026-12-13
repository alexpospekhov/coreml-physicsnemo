"""Replay a seeded single-device NVIDIA GraphCastNet on two genuine ERA5 input fields."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from physicsnemo.models.graphcast.graph_cast_net import GraphCastNet
from check_fno_client import digest
from graphcast_reference import convert,geometry

CHANNELS=("u10m","v10m","t2m","msl")
ATOL,RTOL=7e-5,3e-4


def run(weather,assets,client,receipt):
    torch.set_num_threads(1);torch.manual_seed(1493)
    assets.mkdir(exist_ok=True,parents=True)
    manifest=json.loads((weather/"era5/manifest.json").read_text())
    cfg=dict(mesh_level=3,multimesh=True,input_res=(19,36),input_dim_grid_nodes=4,output_dim_grid_nodes=3,
             processor_layers=6,hidden_dim=48,hidden_layers=2,aggregation="sum",activation_fn="silu")
    model=GraphCastNet(**cfg).eval();archive=assets/"seeded-model.mdlus";state=assets/"model.safetensors"
    if not archive.exists():model.save(str(archive))
    if not state.exists():convert(archive,digest(archive),state)
    named=dict(model.named_parameters());stored=load_file(state)
    if stored.keys()!=named.keys() or any(not torch.equal(v,named[k]) for k,v in stored.items()):raise ValueError("Changed seeded state")
    mu,sd=[np.load(weather/name,allow_pickle=False).reshape(-1) for name in ("global_means.npy","global_stds.npy")]
    indices=[manifest["channels"].index(c) for c in CHANNELS]
    lat=model.latitudes.cpu().numpy();lon=model.longitudes.cpu().numpy()
    ilat=np.minimum(719,np.rint((90-lat)/.25).astype(int))
    ilon=np.rint((lon%360)/.25).astype(int)%1440
    rows=[]
    with tempfile.TemporaryDirectory(dir=assets) as tmp, torch.inference_mode():
        folder=Path(tmp);save_file(geometry(model),str(folder/"geometry.safetensors"))
        for hour in (0,6):
            f=weather/"era5"/f"2018-01-01T{hour:02d}Z.npy"
            if digest(f)!=manifest["states"][f.name]:raise ValueError("ERA5 source digest differs")
            raw=np.load(f,mmap_mode="r",allow_pickle=False)
            values=np.stack([(raw[i][np.ix_(ilat,ilon)]-mu[i])/sd[i] for i in indices])[None].astype('f')
            inp=folder/"input.npy";np.save(inp,values)
            output=model(torch.from_numpy(values))
            for op in ("graphcast-predict","graphcast-native-predict"):
                for device in ("cpu","gpu"):
                    out=folder/"output.npy"
                    subprocess.run([client,op,state,inp,out,device],check=True)
                    native=torch.from_numpy(np.load(out,allow_pickle=False))
                    torch.testing.assert_close(native,output,atol=ATOL,rtol=RTOL,
                        msg=lambda details:f"{hour:02d} UTC / {op} / {device}\n{details}")
                    rows.append(dict(utc=f"2018-01-01T{hour:02d}Z",geometry=op,device=device,
                                     maxAbs=float((native-output).abs().max()),inputSHA256=digest(inp),era5SHA256=digest(f)))
    report=dict(upstream="7e08f49f0af9af547f5834abbdcb7c486e2a4f32",candidate=cfg,
                weights="initialized, torch.manual_seed(1493); architecture validation",
                channels=CHANNELS,normalization="channelwise training statistics from NVIDIA FourCastNet v1 for this input control",
                statsSHA256={n:digest(weather/n) for n in ("global_means.npy","global_stds.npy")},
                dataSource="NSF NCAR / ERA5",dataManifestSHA256=digest(weather/"era5/manifest.json"),
                sampling="ascending latitude and wrapped longitude, nearest source grid site; -90 mapped to -89.75 degrees",
                units="normalized inputs and seeded network outputs",clientSHA256=digest(client),mdlusSHA256=digest(archive),
                stateSHA256=digest(state),strictWeightsExact=True,torch=torch.__version__,atol=ATOL,rtol=RTOL,results=rows)
    with receipt.open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write("\n")
    print(len(rows),"ERA5 architecture comparisons passed; max",max(r['maxAbs'] for r in rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("weather","assets","client","receipt"):p.add_argument(k,type=Path)
    a=p.parse_args();run(a.weather,a.assets,a.client.resolve(),a.receipt)
