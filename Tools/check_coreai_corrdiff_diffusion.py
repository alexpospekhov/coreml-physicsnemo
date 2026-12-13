"""Check three independent Swift Core AI Euler updates of the trained REA6 diffusion checkpoint."""
import argparse
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np
import physicsnemo
import torch
from physicsnemo.nn.module import dit_layers
from coreai_torch import TorchConverter, get_decomp_table
from check_coreai_corrdiff_regression import ExportGraph,sha,checkpoint_layout
from check_corrdiff_checkpoint import attention_kernel


class DiffusionGraph(ExportGraph):
    def forward(self,state,sigma,condition):
        return self.model(state,sigma,condition=condition)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("source","checkpoint","natten","client","out"):p.add_argument(name,type=Path)
    a=p.parse_args()
    rev=subprocess.check_output(["git","-C",a.source,"rev-parse","HEAD"],text=True).strip()
    if rev!="a078229716ce39d9d9273b23d54b073d3adb925e" or not Path(physicsnemo.__file__).is_relative_to(a.source.resolve()):
        raise ValueError("Expected PhysicsNeMo v2.2.0 source")
    checkpoint,region,channels,outputs=checkpoint_layout(a.checkpoint,"diffusion")
    a.out.mkdir()
    torch.set_num_threads(2)
    model=physicsnemo.Module.from_checkpoint(str(a.checkpoint)).eval()
    x=(torch.arange(outputs*256*256).reshape(1,outputs,256,256)%257-128).float()/256
    cond=(torch.arange(channels*256*256).reshape(1,channels,256,256)%127-63).float()/128
    x.numpy().tofile(a.out/"initial.f32")
    cond.numpy().tofile(a.out/"weather.f32")
    graph=DiffusionGraph(model,a.natten).eval()
    asset=a.out/f"CorrDiff-{region}-Diffusion.aimodel"
    with torch.no_grad(),patch.object(dit_layers,"_na2d_func",graph.local):
        ep=torch.export.export(graph,(x,torch.ones(1),cond)).run_decompositions(get_decomp_table())
        TorchConverter().add_exported_program(ep,input_names=["state","sigma","condition"],output_names=["denoised"]).to_coreai().save_asset(asset)
    with (a.out/"inspect.json").open("w") as f:
        subprocess.run(["xcrun","coreai-build","inspect",asset,"--ops","--json"],check=True,stdout=f)
    del ep,graph
    subprocess.run([a.client.resolve(),asset,a.out/"weather.f32",a.out/"initial.f32",a.out],check=True)
    rows=[]
    with torch.no_grad(),patch.object(dit_layers,"_na2d_func",attention_kernel(a.natten,"mps")):
        model.to("mps")
        state=x.to("mps")
        weather=cond.to("mps")
        for i,(now,nxt) in enumerate([(1.0,0.5),(0.5,0.25),(0.25,0.0)]):
            denoised=model(state,torch.tensor([now],device="mps"),condition=weather)
            state=state+(nxt-now)*((state-denoised)/now)
            gold=state.cpu().numpy()
            path=a.out/f"step-{i}.f32"
            native=np.fromfile(path,dtype="<f4").reshape(gold.shape)
            delta=native-gold
            if not np.isfinite(delta).all():raise ValueError("Nonfinite prediction")
            rows.append(dict(step=i,sigma=now,next_sigma=nxt,sites=delta.size,mae=float(np.abs(delta).mean()),
                             max_abs=float(np.abs(delta).max()),relative_l2=float(np.linalg.norm(delta)/np.linalg.norm(gold)),
                             output_sha256=sha(path)))
    report=dict(region=region,checkpoint_sha256=checkpoint,source_revision=rev,client_sha256=sha(a.client),parameters=sum(p.numel() for p in model.parameters()),
        initial_sha256=sha(a.out/"initial.f32"),condition_sha256=sha(a.out/"weather.f32"),
        asset_files={str(f.relative_to(asset)):sha(f) for f in sorted(asset.rglob("*")) if f.is_file()},
        cases=rows,input_kind="One synthetic normalized field; no observation-based weather validation")
    (a.out/"receipt.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":main()
