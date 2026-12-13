"""Independent whole-network HEALPixUNet forward and VJP controls with autoregressive feedback."""
import argparse
import json
from pathlib import Path
import torch
from omegaconf import OmegaConf
from physicsnemo.models.dlwp_healpix.HEALPixUNet import HEALPixUNet
from pangu_reference import REV,store


def architecture(widths):
    layer="physicsnemo.models.dlwp_healpix.layers."
    act={"_target_":"physicsnemo.nn.CappedGELU","cap_value":10}
    conv={"_target_":layer+"ConvNeXtBlock","activation":act,"kernel_size":3,"dilation":1,"upscale_factor":2}
    enc=dict(_target_=layer+"UNetEncoder",conv_block=conv,down_sampling_block={"_target_":"physicsnemo.nn.HEALPixAvgPool","pooling":2},
             _recursive_=False,n_channels=widths,n_layers=[1]*len(widths),dilations=[1]*len(widths))
    dec=dict(_target_=layer+"UNetDecoder",conv_block=conv,
             up_sampling_block={"_target_":layer+"TransposedConvUpsample","upsampling":2,"activation":act},
             output_layer={"_target_":layer+"BasicConvBlock","kernel_size":1,"n_layers":1},
             _recursive_=False,n_channels=widths[::-1],n_layers=[1]*len(widths),dilations=[1]*len(widths))
    return enc,dec


def generate(out):
    torch.set_num_threads(1);out.mkdir();rows=[]
    for i,(tag,timesteps,horizon,batch,static,forcing,coupled) in enumerate((("single",1,1,1,0,0,0),("feedback",2,4,2,1,1,0),("diagnostic",2,1,1,1,0,0),("coupled",1,2,1,1,1,2))):
        torch.manual_seed(1493+i);side=8;channels=2;enc,dec=architecture([4,8])
        cfg=dict(input_channels=channels,output_channels=channels,n_constants=static,decoder_input_channels=forcing,
                 input_time_dim=timesteps,output_time_dim=horizon)
        if coupled:cfg["couplings"]=[dict(params=dict(variables=["x","y"],input_times=[0]))]
        model=HEALPixUNet(OmegaConf.create(enc),OmegaConf.create(dec),**cfg).eval()
        initial=torch.randn(batch,12,timesteps,channels,side,side,requires_grad=True)
        inputs={"prognostic":initial}
        if forcing:inputs["forcing"]=torch.randn(batch,12,horizon,forcing,side,side,requires_grad=True)
        if static:inputs["constants"]=torch.randn(12,static,side,side,requires_grad=True)
        if coupled:inputs["coupled"]=torch.randn(model.integration_steps,batch,coupled,12,side,side,requires_grad=True)
        tensors=list(inputs.values());pred=model(tensors)
        assert tuple(pred.shape)==(batch,12,horizon,channels,side,side)
        with torch.no_grad():torch.testing.assert_close(model(tensors,output_only_last=True),pred[:,:,-timesteps:],rtol=0,atol=0)
        probe=torch.randn_like(pred)/pred.numel()**.5;loss=(pred*probe).sum();loss.backward()
        ref=dict(output=pred,loss=loss)
        for name,v in inputs.items():ref["inputGradient."+name]=v.grad
        for name,v in model.named_parameters():
            if v.grad is None:raise ValueError("Disconnected weight "+name)
            ref["gradient."+name]=v.grad
        if not all(v.isfinite().all() for v in ref.values()):raise ValueError("Nonfinite reference")
        folder=out/tag;folder.mkdir()
        rows.append(dict(name=folder.name,config=cfg,encoder=enc,decoder=dec,seed=1493+i,
                         inputSHA256=store(folder/"input.safetensors",dict(inputs,cotangent=probe)),
                         stateSHA256=store(folder/"state.safetensors",model.state_dict()),
                         referenceSHA256=store(folder/"reference.safetensors",ref),parameterTensors=len(dict(model.named_parameters()))))
    (out/"manifest.json").write_text(json.dumps(dict(upstream=REV,torch=torch.__version__,cases=rows,atol=4e-5,rtol=4e-4),indent=2)+"\n")
    print(len(rows),"HEALPixUNet output and gradient controls")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path);generate(p.parse_args().out)
