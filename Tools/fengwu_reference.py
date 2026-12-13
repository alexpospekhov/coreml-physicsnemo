"""Freeze the six-stream Fengwu network, packing, skip paths, and full eager PyTorch VJP."""
import argparse
import json
from pathlib import Path

import torch
from physicsnemo.models.fengwu import Fengwu
from pangu_reference import REV,store

FIELDS=("surface","z","r","u","v","t")


def fixtures(out):
    out.mkdir();torch.set_num_threads(1);rows=[]
    for i,(shape,levels,batch) in enumerate((((16,32),3,1),((17,29),5,2))):
        torch.manual_seed(1493+i)
        cfg=dict(img_size=shape,pressure_level=levels,patch_size=(4,4),embed_dim=8,num_heads=(2,4,4,2),window_size=(2,4,8))
        model=Fengwu(**cfg).eval();folder=out/("aligned" if i==0 else "padded");folder.mkdir()
        fields=[torch.randn(batch,4 if n=="surface" else levels,*shape,requires_grad=True) for n in FIELDS]
        packed=model.prepare_input(*fields);packed.retain_grad()
        torch.testing.assert_close(packed,torch.cat(fields,dim=1),atol=0,rtol=0)
        taps={};hooks=[]
        def capture(name):
            def hook(module,args,y):
                if isinstance(y,tuple):
                    taps[name+".encoded"],taps[name+".skip"]=[v.detach() for v in y]
                else:taps[name]=y.detach()
            return hook
        for name in ["encoder_"+n for n in FIELDS]+["fuser"]+["decoder_"+n for n in FIELDS]:
            hooks.append(getattr(model,name).register_forward_hook(capture(name)))
        try:outputs=model(packed)
        finally:
            for hook in hooks:hook.remove()
        probes=[torch.randn_like(y)/y.numel()**.5 for y in outputs]
        loss=sum((y*q).sum() for y,q in zip(outputs,probes,strict=True));loss.backward()
        expected=dict(packedGradient=packed.grad,loss=loss);inputs=dict(packed=packed)
        for name,field,y,q,grad in zip(FIELDS,fields,outputs,probes,packed.grad.split([4]+5*[levels],1),strict=True):
            assert y.shape==field.shape
            torch.testing.assert_close(grad,field.grad,atol=0,rtol=0)
            inputs[name]=field;inputs[name+"Probe"]=q;expected[name]=y;expected[name+"Gradient"]=field.grad
        for name,param in model.named_parameters():
            if param.grad is None:raise ValueError("Disconnected Fengwu parameter "+name)
            expected["gradient."+name]=param.grad
        if not all(t.isfinite().all() for t in expected.values()):raise ValueError("Nonfinite oracle")
        rows.append(dict(name=folder.name,seed=1493+i,batch=batch,config=cfg,
                         parameterTensors=len(dict(model.named_parameters())),
                         stateSHA256=store(folder/"state.safetensors",model.state_dict()),
                         inputSHA256=store(folder/"input.safetensors",inputs),
                         referenceSHA256=store(folder/"reference.safetensors",expected),
                         intermediateSHA256=store(folder/"intermediates.safetensors",taps)))
    (out/"manifest.json").write_text(json.dumps(dict(upstream=REV,torch=torch.__version__,cases=rows,atol=6e-5,rtol=5e-4),indent=2)+"\n")
    print(len(rows),"whole-network six-head Fengwu controls")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path);fixtures(p.parse_args().out)
