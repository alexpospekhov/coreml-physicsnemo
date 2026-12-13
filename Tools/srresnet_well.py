"""Compare native and original 2x SRResNet predictions on published 3-D radiative mixing layers."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch
from safetensors.torch import load_file
from physicsnemo.models.srrn import SRResNet
from srresnet_reference import convert,ATOL,RTOL
from srresnet_well_data import stage,digest


def run(root,client,receipt):
    source=stage(root);torch.set_num_threads(1);torch.manual_seed(1493)
    cfg=dict(in_channels=5,out_channels=3,conv_layer_size=16,n_resid_blocks=4,large_kernel_size=5,small_kernel_size=3,
             scaling_factor=2,activation_fn="prelu")
    model=SRResNet(**cfg).eval();archive=root/"seeded-model.mdlus";state=root/"seeded-model.safetensors"
    if not archive.exists():model.save(str(archive))
    if not state.exists():convert(archive,digest(archive),state)
    stored=load_file(state);expected=model.state_dict()
    if set(stored)!=set(expected) or any(not torch.equal(v,expected[k]) for k,v in stored.items()):
        raise ValueError("Converted checkpoint differs from seeded original")
    results=[]
    with tempfile.TemporaryDirectory(dir=root) as tmp,torch.inference_mode():
        w=Path(tmp)
        for case in source["cases"]:
            with np.load(root/case["file"],allow_pickle=False) as z:
                x=z["input"];mu=z["mean"][2:].reshape(1,3,1,1,1);std=z["std"][2:].reshape(1,3,1,1,1);truth=z["velocity"]
            y=model(torch.from_numpy(x)).numpy()
            if y.shape!=truth.shape:raise ValueError("Model output axes do not match the sampled velocity components")
            baseline=torch.nn.functional.interpolate(torch.from_numpy(x[:,2:]),scale_factor=2,mode="trilinear",align_corners=False).numpy()
            err=lambda a,b:np.abs(a.astype("d")-b).mean(axis=(0,2,3,4)).tolist()
            row=dict(step=case["step"],time=case["time"],cubeSHA256=case["sha256"],inputShape=list(x.shape),outputShape=list(y.shape),
                     pytorchVsTargetMAE=err(y*std+mu,truth),trilinearVsTargetMAE=err(baseline*std+mu,truth),devices={})
            np.save(w/"x.npy",x)
            for device in ("cpu","gpu"):
                subprocess.run([client,"predict",state,w/"x.npy",w/"y.npy",device],check=True)
                native=np.load(w/"y.npy",allow_pickle=False)
                if native.dtype!=np.float32 or native.shape!=truth.shape:raise ValueError("Incorrect native prediction file shape/dtype")
                np.testing.assert_allclose(native,y,atol=ATOL,rtol=RTOL)
                row["devices"][device]=dict(maxAbsNormalized=float(abs(native-y).max()),
                    swiftVsPyTorchMAE=err(native*std+mu,y*std+mu),swiftVsTargetMAE=err(native*std+mu,truth))
            results.append(row)
    report=dict(upstream="7e08f49f0af9af547f5834abbdcb7c486e2a4f32",source=source,candidate=cfg,weights="seeded with torch.manual_seed(1493), untrained",
                torch=torch.__version__,stateSHA256=digest(state),mdlusSHA256=digest(archive),strictStateEqual=True,atol=ATOL,rtol=RTOL,
                clientSHA256=digest(client),maeUnits="publisher velocity code units, ordered x/y/z",results=results)
    with receipt.open("x") as f:json.dump(report,f,indent=2,allow_nan=False);f.write("\n")
    print(len(results),"held-out simulation volumes on both devices; normalized max",
          max(z["maxAbsNormalized"] for r in results for z in r["devices"].values()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("root","client","receipt"):p.add_argument(n,type=Path)
    a=p.parse_args();run(a.root,a.client.resolve(),a.receipt)
