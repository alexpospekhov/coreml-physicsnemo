"""Run the existing high-sigma asset inside the publisher's routing range."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np
import torch
from tensordict import TensorDict
from coreai_stormcast import restore
from check_coreai_corrdiff_regression import sha
from check_corrdiff_checkpoint import attention_kernel
from physicsnemo.nn.module import dit_layers


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("checkpoint","natten","client","inputs","asset","out","config"):p.add_argument(n,type=Path)
    a=p.parse_args();a.out.mkdir();torch.set_num_threads(2)
    config=json.loads(a.config.read_text())
    sigma=8.
    if not config["sigma_threshold"]<=sigma<=config["sampler_args"]["sigma_max"]: raise ValueError("Outside high-noise range")
    # Reuse spatial inputs to isolate the changes in sigma and annual phase.
    state,weather=[a.inputs/f for f in ("state.f32","condition.f32")]
    out=a.out/"swift.f32"
    subprocess.run([a.client.resolve(),a.asset,state,weather,out,"--high-sigma-control"],check=True)
    net,_,record=restore(a.checkpoint)
    if record["file"]!="StormCastCONUS-high.mdlus": raise ValueError("Expected high-sigma checkpoint")
    def load(path,c):
        return torch.from_numpy(np.memmap(path,mode="c",dtype="<f4",shape=(1,c,1024,1792))).to("mps")
    with torch.inference_mode(),patch.object(dit_layers,"_na2d_func",attention_kernel(a.natten,"mps",(256,448),31)):
        cond=TensorDict(dict(cond_concat=load(weather,129),cond_vec=torch.tensor([[0.,1.]],device="mps")),batch_size=[1])
        gold=net.to("mps")(load(state,99),torch.tensor([sigma],device="mps"),condition=cond).cpu().numpy()
    native=np.memmap(out,dtype="<f4",mode="r",shape=gold.shape)
    maes=[];mx=0.;sq=0.;energy=0.
    for c in range(99):
        y=gold[0,c].astype("d")
        delta=native[0,c]-y
        if not np.isfinite(delta).all():raise ValueError("Nonfinite difference")
        maes.append(float(abs(delta).mean()));mx=max(mx,float(abs(delta).max()))
        sq+=(delta*delta).sum();energy+=(y*y).sum()
    result=dict(checkpoint_sha256=record["sha256"],sigma=sigma,threshold=config["sigma_threshold"],annual_phase=[0,1],
        state="synthetic diagnostic",input_sha256=[sha(state),sha(weather)],asset_main_sha256=sha(a.asset/"main.mlirb"),
        output_sha256=sha(out),reference_sha256=hashlib.sha256(np.ascontiguousarray(gold).view(np.uint8)).hexdigest(),
        mae=float(np.mean(maes)),max_abs=mx,relative_l2=float(np.sqrt(sq/energy)),channel_mae=maes)
    (a.out/"result.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":main()
