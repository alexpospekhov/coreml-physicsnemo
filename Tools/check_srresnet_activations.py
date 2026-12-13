"""Probe each upstream default activation, including its derivatives at branch boundaries."""
import argparse
import json
from pathlib import Path
import tempfile

import torch
from physicsnemo.nn.module.activations import ACT2FN
from physicsnemo.models.srrn import SRResNet
from srresnet_reference import export,vjp
from check_srresnet_client import check_vjp
from check_fno_client import digest
from check_meshgraph_client import call
from fno_reference import encoded


def run(client,receipt):
    torch.set_num_threads(1)
    x=torch.tensor([-4.,-1.,-.5,0.,.5,1.,6.,24.]).reshape(1,1,2,4,1)
    results=[]
    with tempfile.TemporaryDirectory() as temp:
        tmp=Path(temp);state=tmp/"state.safetensors";req=tmp/"request.json"
        for i,activation in enumerate(ACT2FN):
            cfg=dict(in_channels=1,out_channels=1,conv_layer_size=1,n_resid_blocks=0,large_kernel_size=1,small_kernel_size=1,
                     scaling_factor=2,activation_fn=activation)
            model=SRResNet(**cfg).eval()
            with torch.no_grad():
                for k,p in model.named_parameters():
                    if k.endswith("bias") or k=="conv_block2.conv_block.0.weight":p.zero_()
                    else:p.fill_(1)
                y=model(x);q=torch.linspace(.01,.11,y.numel()).reshape(y.shape)
            export(cfg,model,state);req.write_text(json.dumps(dict(input=encoded(x),cotangent=encoded(q))))
            ref=vjp(model,x,q,False)
            for device in ("cpu","gpu"):
                actual=call(client,"gradient",state,req,tmp/"rt.safetensors",device)
                try:err=check_vjp(actual,ref)
                except ValueError as e:raise ValueError(f"{activation}/{device}: {e}") from e
                results.append(dict(activation=activation,device=device,predictionMaxAbs=err["prediction"],
                    inputGradientMaxAbs=err["inputGradient"],parameterMaxAbs=max(err["parameterGradients"].values())))
    with receipt.open("x") as f:json.dump(dict(clientSHA256=digest(client),input=x.flatten().tolist(),results=results),f,indent=2);f.write("\n")
    print(len(results),"activation comparisons passed")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("client",type=Path);p.add_argument("receipt",type=Path)
    a=p.parse_args();run(a.client.resolve(),a.receipt)
