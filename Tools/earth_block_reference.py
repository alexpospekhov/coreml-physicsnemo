"""Original shifted earth-transformer blocks on uneven 2-D and 3-D grids."""
import argparse
import json
import math
from pathlib import Path

import torch
from safetensors.torch import save_file
from physicsnemo.nn.module.transformer_layers import Transformer2DBlock,Transformer3DBlock
from check_fno_client import digest
from fno_reference import encoded,write


def generate(out):
    torch.set_num_threads(1);out.mkdir();rows=[]
    specs=[((5,9),(3,4),(1,2)),((5,9),(3,4),(0,2)),((3,5,7),(2,3,4),(1,1,2)),((2,5,7),(1,3,4),(0,1,2))]
    for i,(res,win,shift) in enumerate(specs):
        torch.manual_seed(1530+i);rank=len(res);dim=8;heads=2
        cls=Transformer2DBlock if rank==2 else Transformer3DBlock
        m=cls(dim,res,heads,window_size=win,shift_size=shift,mlp_ratio=2.5,qkv_bias=i%2==0).eval()
        x=torch.randn(2,math.prod(res),dim,requires_grad=True)
        q=torch.randn_like(x)/math.sqrt(x.numel())
        y=m(x);loss=(q*y).sum();loss.backward()
        folder=out/f"block-{rank}d-{i}";folder.mkdir()
        save_file({k:v.detach().contiguous() for k,v in m.state_dict().items()},str(folder/"state.safetensors"))
        req=dict(input=encoded(x),cotangent=encoded(q))
        ref=dict(prediction=encoded(y),loss=encoded(loss),inputGradient=encoded(x.grad),
                 parameterGradients={k:encoded(v.grad) for k,v in m.named_parameters()})
        rows.append(dict(name=folder.name,resolution=res,window=win,shift=shift,channels=dim,heads=heads,
                         mlpRatio=2.5,qkvBias=i%2==0,rollEnabled=bool(m.roll),stateSHA256=digest(folder/"state.safetensors"),
                         inputSHA256=write(folder/"input.json",req),referenceSHA256=write(folder/"reference.json",ref)))
    write(out/"manifest.json",dict(upstream="7e08f49f0af9af547f5834abbdcb7c486e2a4f32",torch=torch.__version__,atol=4e-5,rtol=3e-4,cases=rows))
    print(len(rows),"shifted and unshifted full-block controls")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path);generate(p.parse_args().out)
