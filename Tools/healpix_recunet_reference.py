"""Record complete HEALPixRecUNet rollouts, hidden-state trajectories and parameter/input VJPs."""
import argparse
import json
from pathlib import Path
import torch
from omegaconf import OmegaConf
from physicsnemo.models.dlwp_healpix.HEALPixRecUNet import HEALPixRecUNet
from healpix_unet_reference import architecture
from pangu_reference import REV,store


def generate(root):
    torch.set_num_threads(1);root.mkdir();rows=[]
    for i,(tag,steps,pre,reset,extras,kernel) in enumerate((
        ("reset-every-step",3,0,6,False,1),("warm-history",4,1,12,True,3),
        ("continuous",4,2,48,False,1))):
        torch.manual_seed(1503+i);enc,dec=architecture([4,8])
        dec["recurrent_block"]={"_target_":"physicsnemo.models.dlwp_healpix.layers.ConvGRUBlock","kernel_size":kernel}
        cfg=dict(input_channels=2,output_channels=2,n_constants=1,decoder_input_channels=int(extras),
                 input_time_dim=1,output_time_dim=steps,presteps=pre,delta_time="6h",reset_cycle=f"{reset}h")
        model=HEALPixRecUNet(OmegaConf.create(enc),OmegaConf.create(dec),**cfg).eval()
        inputs={"prognostic":torch.randn(1,12,pre+1,2,8,8,requires_grad=True)}
        if extras:
            inputs["forcing"]=torch.randn(1,12,steps+pre,1,8,8,requires_grad=True)
        inputs["constants"]=torch.randn(12,1,8,8,requires_grad=True)
        vals=list(inputs.values());trace={};counts={};handles=[]
        def capture(name):
            def observe(module,args,y):
                index=counts.get(name,0);counts[name]=index+1
                trace[f"{name}.{index}"]=module.h.detach().clone()
            return observe
        for name,module in model.named_modules():
            if type(module).__name__=="ConvGRUBlock":handles.append(module.register_forward_hook(capture(name)))
        try:y=model(vals)
        finally:
            for handle in handles:handle.remove()
        scheduled=[j for j in range(steps) if (j*6)%reset==0]
        assert counts and all(v==steps+pre*len(scheduled) for v in counts.values())
        q=torch.randn_like(y)/y.numel()**.5;loss=(y*q).sum();loss.backward()
        ref=dict(output=y,loss=loss)
        for k,v in inputs.items():ref["inputGradient."+k]=v.grad
        for k,v in model.named_parameters():
            if v.grad is None:raise ValueError("Disconnected parameter "+k)
            ref["gradient."+k]=v.grad
        assert all(v.isfinite().all() for v in ref.values())
        with torch.no_grad():
            last=model(vals,output_only_last=True);torch.testing.assert_close(last,y[:,:,-1:],atol=0,rtol=0)
            torch.testing.assert_close(model(vals),y,atol=0,rtol=0)
        f=root/tag;f.mkdir()
        rows.append(dict(name=tag,config=cfg,encoder=enc,decoder=dec,seed=1503+i,resetSteps=scheduled,
                         recurrentCalls=counts,parameterTensors=len(dict(model.named_parameters())),
                         stateSHA256=store(f/"state.safetensors",model.state_dict()),inputSHA256=store(f/"input.safetensors",dict(inputs,cotangent=q)),
                         referenceSHA256=store(f/"reference.safetensors",ref),hiddenSHA256=store(f/"hidden.safetensors",trace)))
    (root/"manifest.json").write_text(json.dumps(dict(upstream=REV,torch=torch.__version__,atol=5e-5,rtol=5e-4,cases=rows),indent=2)+"\n")
    print(len(rows),"recurrent reference cases")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path);generate(p.parse_args().out)
