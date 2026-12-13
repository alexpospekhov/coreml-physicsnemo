"""Compare a seeded residual Pix2Pix on two coarse 3-D velocity/density/pressure input cubes."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch
from safetensors.torch import load_file
from pix2pix_reference import ATOL,RTOL,build,configuration,convert
from srresnet_well_data import stage,digest


def run(cubes,assets,client,receipt):
    source=stage(cubes);assets.mkdir(parents=True,exist_ok=True)
    cfg=configuration(5,3,3,8,1,2,2,"prelu","replicate","batch")
    torch.manual_seed(1493);torch.set_num_threads(1);model=build(cfg).eval()
    archive=assets/"generator.mdlus";state=assets/"seeded-model.safetensors"
    if not archive.exists():model.save(str(archive))
    if not state.exists():convert(archive,digest(archive),state)
    stored=load_file(state);saved=model.state_dict()
    if stored.keys()!=saved.keys() or any(not torch.equal(v,saved[k]) for k,v in stored.items()):
        raise ValueError("Wrong converted state")
    rows=[]
    with torch.inference_mode(),tempfile.TemporaryDirectory(dir=assets) as tmp:
        w=Path(tmp)
        for case in source["cases"]:
            with np.load(cubes/case["file"],allow_pickle=False) as z:
                # Use an even 6-cell y extent. With odd extents the original stride-2 decoder rounds up.
                x=z["input"][:,:,:,:6,:].copy();truth=z["velocity"][:,:,:,:12,:]
                mu=z["mean"][2:].reshape(1,3,1,1,1);sd=z["std"][2:].reshape(1,3,1,1,1)
            pred=model(torch.from_numpy(x)).numpy()
            if pred.shape!=truth.shape:raise ValueError("Unexpected fine-grid dimensions")
            np.save(w/"input.npy",x)
            mae=lambda a,b:np.abs(a.astype('d')-b).mean(axis=(0,2,3,4)).tolist()
            row=dict(step=case["step"],time=case["time"],cubeSHA256=case["sha256"],inputShape=list(x.shape),outputShape=list(pred.shape),
                     pytorchVsTargetMAE=mae(pred*sd+mu,truth),devices={})
            for dev in ("cpu","gpu"):
                subprocess.run([client,"predict",state,w/"input.npy",w/"output.npy",dev],check=True)
                y=np.load(w/"output.npy",allow_pickle=False)
                np.testing.assert_allclose(y,pred,atol=ATOL,rtol=RTOL)
                row["devices"][dev]=dict(maxAbsNormalized=float(np.abs(y-pred).max()),swiftVsPyTorchMAE=mae(y*sd+mu,pred*sd+mu))
            rows.append(row)
    report=dict(upstream="7e08f49f0af9af547f5834abbdcb7c486e2a4f32",weights="initialized, torch.manual_seed(1493)",
                source=source,xyzFineIndices=[[56,72],[57,69],[120,132]],model=cfg,stateSHA256=digest(state),mdlusSHA256=digest(archive),
                strictStateEqual=True,maeUnits="publisher velocity code units (x, y, z)",torch=torch.__version__,clientSHA256=digest(client),
                atol=ATOL,rtol=RTOL,results=rows)
    with receipt.open("x") as f:json.dump(report,f,indent=2,allow_nan=False);f.write("\n")
    print("Four trained-state-format architecture comparisons passed;",max(m["maxAbsNormalized"] for r in rows for m in r["devices"].values()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("cubes","assets","client","receipt"):p.add_argument(n,type=Path)
    a=p.parse_args();run(a.cubes,a.assets,a.client.resolve(),a.receipt)
