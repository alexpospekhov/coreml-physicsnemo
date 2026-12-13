"""Compare the local PyTorch reference runtime with the published Pangu or Fengwu outputs."""
import argparse
import json
from pathlib import Path
import torch
from physicsnemo.models.pangu import Pangu
from physicsnemo.models.fengwu import Fengwu
from check_fno_client import digest


def check(upstream,report,family="pangu"):
    torch.set_num_threads(2);torch.manual_seed(0)
    source=upstream/f"test/models/{family}/data/{family}_output.pth"
    golden=torch.load(source,map_location="cpu",weights_only=True)
    cfg=dict(img_size=(32,32),embed_dim=192,num_heads=(6,12,12,6),window_size=(2,6,12))
    if family=="fengwu":
        model=Fengwu(**cfg,patch_size=(4,4),pressure_level=37).eval()
        x=model.prepare_input(*[torch.randn(2,n,32,32) for n in [4]+[37]*5])
        names=("surface","z","r","u","v","t")
    else:
        model=Pangu(**cfg,patch_size=(2,4,4)).eval()
        x=model.prepare_input(torch.randn(2,4,32,32),torch.randn(3,32,32),torch.randn(2,5,13,32,32))
        names=("surface","upperAir")
    with torch.inference_mode():outputs=model(x)
    rows=[]
    for i,(name,y) in enumerate(zip(names,outputs,strict=True)):
        target=golden[i]
        if target.shape!=y.shape or target.dtype!=y.dtype:raise ValueError("Incompatible published tensor")
        delta=(target-y).abs()
        rows.append(dict(output=name,shape=list(y.shape),maxAbs=float(delta.max()),outsideTolerance=int((delta>5e-3+1e-3*target.abs()).sum()),elements=y.numel()))
    with report.open("x") as f:
        json.dump(dict(torch=torch.__version__,sourceSHA256=digest(source),atol=.005,rtol=1e-3,results=rows),f,indent=2);f.write("\n")
    print(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("upstream",type=Path);p.add_argument("report",type=Path)
    p.add_argument("--family",choices=("pangu","fengwu"),default="pangu")
    a=p.parse_args();check(a.upstream,a.report,a.family)
