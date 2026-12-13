"""Freeze the earth-attention and periodic window controls shared by Pangu and Fengwu."""
import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from physicsnemo.nn.module.attention_layers import EarthAttention2D, EarthAttention3D
from physicsnemo.nn.module.utils.shift_window_mask import window_partition,window_reverse,get_shift_window_mask
from fno_reference import write,encoded

REV="7e08f49f0af9af547f5834abbdcb7c486e2a4f32"


def fixtures(out):
    out.mkdir();torch.set_num_threads(1);rows=[]
    for i,(resolution,win,shift,heads,dim,batch,bias) in enumerate((
        ((6,12),(3,4),(1,2),2,8,2,True),
        ((4,8),(2,2),(0,0),3,6,1,False),
        ((4,6,12),(2,3,4),(1,1,2),2,8,2,True),
        ((2,4,8),(1,2,4),(0,1,2),1,4,1,False))):
        torch.manual_seed(1493+i);rank=len(win);name=f"earth-{rank}d-{i}";folder=out/name;folder.mkdir()
        cls=EarthAttention2D if rank==2 else EarthAttention3D
        model=cls(dim,resolution,win,heads,qkv_bias=bias).eval()
        x=torch.randn(batch,*resolution,dim).requires_grad_()
        windows=window_partition(x,win,ndim=rank)
        def reverse(v):
            return window_reverse(v,win,Pl=resolution[0] if rank==3 else 1,Lat=resolution[-2],Lon=resolution[-1],ndim=rank)
        torch.testing.assert_close(reverse(windows),x,rtol=0,atol=0)
        mask=get_shift_window_mask(resolution,win,shift,ndim=rank) if any(shift) else None
        domain=windows.reshape(windows.shape[0],windows.shape[1],-1,dim)
        y=reverse(model(domain,mask).reshape(windows.shape))
        q=torch.randn_like(y)/y.numel()**.5;loss=(y*q).sum();loss.backward()
        indices=torch.arange(x.numel()).reshape(x.shape)
        control=dict(partition=window_partition(indices,win,ndim=rank).contiguous(),
                     earth_position_index=model.earth_position_index.contiguous())
        if mask is not None:control["attention_mask"]=mask.contiguous()
        save_file(control,str(folder/"geometry.safetensors"))
        save_file({k:v.detach().contiguous() for k,v in model.named_parameters()},str(folder/"state.safetensors"))
        result=dict(prediction=encoded(y),loss=encoded(loss),inputGradient=encoded(x.grad),
                    parameterGradients={k:encoded(v.grad) for k,v in model.named_parameters()})
        import hashlib
        sha=lambda file:hashlib.sha256(file.read_bytes()).hexdigest()
        rows.append(dict(name=name,resolution=resolution,window=win,shift=shift,heads=heads,channels=dim,batch=batch,qkvBias=bias,
                         geometrySHA256=sha(folder/"geometry.safetensors"),stateSHA256=sha(folder/"state.safetensors"),
                         inputSHA256=write(folder/"input.json",dict(input=encoded(x),cotangent=encoded(q))),
                         referenceSHA256=write(folder/"reference.json",result)))
    write(out/"manifest.json",dict(upstream=REV,torch=torch.__version__,atol=3e-5,rtol=3e-4,cases=rows))
    print(len(rows),"earth-attention VJP and geometry controls")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path)
    fixtures(p.parse_args().out)
