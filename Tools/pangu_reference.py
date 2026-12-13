"""Freeze full-network Pangu surface/pressure outputs, packing, named gradients and intermediates."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from physicsnemo.models.pangu import Pangu

REV="7e08f49f0af9af547f5834abbdcb7c486e2a4f32"


def store(path,values):
    save_file({k:v.detach().cpu().contiguous().clone() for k,v in values.items()},str(path))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixtures(out):
    out.mkdir();torch.set_num_threads(1);rows=[]
    for i,(h,w,b,batched) in enumerate(((16,32,2,False),(17,29,2,True))):
        torch.manual_seed(1493+i)
        cfg=dict(img_size=(h,w),patch_size=(2,4,4),embed_dim=8,num_heads=(2,4,4,2),window_size=(2,4,8))
        model=Pangu(**cfg).eval();folder=out/("padded" if i else "aligned");folder.mkdir()
        surface=torch.randn(b,4,h,w,requires_grad=True)
        mask=torch.randn(*((b,) if batched else ()),3,h,w,requires_grad=True)
        upper=torch.randn(b,5,13,h,w,requires_grad=True)
        x=model.prepare_input(surface,mask,upper);x.retain_grad()
        torch.testing.assert_close(x[:,:4],surface,rtol=0,atol=0)
        torch.testing.assert_close(x[:,4:7],mask.expand(b,3,h,w),rtol=0,atol=0)
        torch.testing.assert_close(x[:,7:],upper.reshape(b,65,h,w),rtol=0,atol=0)
        taps={};hooks=[]
        def capture(key):
            def observe(layer,args,y):taps[key]=y.detach()
            return observe
        for name in ("patchembed2d","patchembed3d","layer1","downsample","layer2","layer3","upsample","layer4","patchrecovery2d","patchrecovery3d"):
            hooks.append(getattr(model,name).register_forward_hook(capture(name)))
        try:ys,yu=model(x)
        finally:
            for hook in hooks:hook.remove()
        assert ys.shape==surface.shape and yu.shape==upper.shape
        qs=torch.randn_like(ys)/ys.numel()**.5;qu=torch.randn_like(yu)/yu.numel()**.5
        loss=(ys*qs).sum()+(yu*qu).sum();loss.backward()
        result={"surface":ys,"upper":yu,"loss":loss,"packedGradient":x.grad,
                "surfaceGradient":surface.grad,"maskGradient":mask.grad,"upperGradient":upper.grad}
        torch.testing.assert_close(mask.grad,x.grad[:,4:7] if batched else x.grad[:,4:7].sum(0),rtol=0,atol=0)
        for k,p in model.named_parameters():
            if p.grad is None:raise ValueError("Disconnected Pangu parameter "+k)
            result["gradient."+k]=p.grad
        if not all(torch.isfinite(v).all() for v in result.values()):raise ValueError("Nonfinite oracle")
        rows.append(dict(name=folder.name,config=cfg,seed=1493+i,batch=b,batchedMask=batched,
            inputSHA256=store(folder/"input.safetensors",dict(surface=surface,mask=mask,upper=upper,packed=x,surfaceProbe=qs,upperProbe=qu)),
            stateSHA256=store(folder/"state.safetensors",model.state_dict()),
            referenceSHA256=store(folder/"reference.safetensors",result),
            intermediateSHA256=store(folder/"intermediates.safetensors",taps),parameterTensors=len(dict(model.named_parameters()))))
    (out/"manifest.json").write_text(json.dumps(dict(upstream=REV,torch=torch.__version__,atol=5e-5,rtol=5e-4,cases=rows),indent=2)+"\n")
    print(len(rows),"whole Pangu forward/gradient controls")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path);fixtures(p.parse_args().output)
