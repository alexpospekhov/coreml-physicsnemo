"""Pinned SRResNet 3-D FP32 forward/backward and mutable BatchNorm3d reference fixtures."""
import argparse
import inspect
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import torch
from safetensors.torch import save_file
from physicsnemo.models.srrn import SRResNet
from physicsnemo.models.srrn.super_res_net import PixelShuffle3d
from check_fno_client import digest
from fno_reference import encoded,write

ATOL,RTOL=4e-5,3e-4
SCHEMA="PhysicsNeMo.SRResNet3D.1"
MAP={"in_channels":"inputChannels","out_channels":"outputChannels","large_kernel_size":"largeKernel",
     "small_kernel_size":"smallKernel","conv_layer_size":"width","n_resid_blocks":"residualBlocks",
     "scaling_factor":"scale","activation_fn":"activation"}


def configuration(cfg):
    b=inspect.signature(SRResNet.__init__).bind(None,**cfg);b.apply_defaults()
    result={v:b.arguments[k] for k,v in MAP.items()}
    result["activation"]=result["activation"].lower()
    return result


def export(cfg,model,path):
    # state_dict includes every alias of the single shared residual activation.
    tensors={k:v.detach().cpu().contiguous().clone() for k,v in model.state_dict().items()}
    save_file(tensors,str(path),metadata={"schema":SCHEMA,"configuration":json.dumps(configuration(cfg),sort_keys=True)})


def convert(archive,sha,path):
    if digest(archive)!=sha:raise ValueError("Checkpoint SHA-256 differs")
    with zipfile.ZipFile(archive) as z:
        args=json.loads(z.read("args.json"))
        if args["__name__"]!="SRResNet":raise ValueError("Expected SRResNet")
        cfg=args["__args__"];model=SRResNet(**cfg)
        model.load_state_dict(torch.load(io.BytesIO(z.read("model.pt")),weights_only=True,map_location="cpu"),strict=True)
    export(cfg,model,path)


def vjp(model,x,q,training):
    model.train(training);model.zero_grad(set_to_none=True);x=x.detach().requires_grad_()
    y=model(x);loss=(y*q).sum();loss.backward()
    return dict(prediction=encoded(y),loss=encoded(loss),inputGradient=encoded(x.grad),
                parameterGradients={k:encoded(p.grad) for k,p in model.named_parameters()})


def buffer_state(model):
    persistent=model.state_dict().keys()
    return {k:(v.item() if v.dtype==torch.int64 else encoded(v)) for k,v in model.named_buffers() if k in persistent}


def fixtures(out):
    out.mkdir();rows=[]
    for i,(scale,act,blocks,width,large,small,shape,outputs) in enumerate((
        (2,"prelu",2,4,3,3,(2,2,3,4,5),3),
        (4,"silu",1,3,3,3,(1,3,2,3,4),1),
        (8,"prelu",0,2,1,1,(1,1,2,2,3),2),
        (2,"gelu",1,3,4,3,(1,2,2,3,3),2),
        (2,"capped_gelu",1,3,3,1,(2,1,2,2,2),1),
    )):
        torch.manual_seed(1493+i);cfg=dict(in_channels=shape[1],out_channels=outputs,large_kernel_size=large,small_kernel_size=small,
                                         conv_layer_size=width,n_resid_blocks=blocks,scaling_factor=scale,activation_fn=act)
        tag=f"x{scale}-{act}-{i}";folder=out/tag;folder.mkdir();m=SRResNet(**cfg)
        with torch.no_grad():
            for k,p in m.named_parameters():
                if "prelu.weight" in k or "activation_fn.weight" in k:p.fill_(.19+.03*i)
                if ".conv_block.1.weight" in k:p.copy_(torch.linspace(.7,1.3,len(p)))
            for n in (0,1):m(torch.randn(shape)*(1+n*.4)+n*.3)
        export(cfg,m,folder/"state.safetensors")
        x=torch.randn(shape)
        with torch.no_grad():y=m.eval()(x)
        q=torch.randn_like(y)/(y.numel()**.5)
        req=dict(input=encoded(x),cotangent=encoded(q))
        ref=dict(evaluation=vjp(m,x,q,False),training=vjp(m,x,q,True),afterTraining=buffer_state(m))
        ref["resumedTraining"]=vjp(m,x,q,True);ref["afterResume"]=buffer_state(m)
        ref["resumedEvaluation"]=vjp(m,x,q,False)
        rows.append(dict(name=tag,config=configuration(cfg),rawConfig=cfg,inputSHA256=write(folder/"input.json",req),
                         referenceSHA256=write(folder/"reference.json",ref),outputShape=list(y.shape),
                         trainableTensors=len(dict(m.named_parameters()))))
    # Exact integer ramp with two batches and output channels distinguishes depth, height and width offsets.
    shuffles=[]
    for scale in (1,2,3):
        x=torch.arange(2*2*scale**3*2*3*4,dtype=torch.float32).reshape(2,2*scale**3,2,3,4)
        y=PixelShuffle3d(scale)(x)
        ip=f"shuffle-{scale}-input.npy";op=f"shuffle-{scale}-output.npy"
        np.save(out/ip,x.numpy());np.save(out/op,y.numpy())
        shuffles.append(dict(scale=scale,input=ip,output=op,inputSHA256=digest(out/ip),outputSHA256=digest(out/op)))
    write(out/"manifest.json",dict(upstream="7e08f49f0af9af547f5834abbdcb7c486e2a4f32",torch=torch.__version__,
                                   atol=ATOL,rtol=RTOL,cases=rows,shuffles=shuffles))
    print(len(rows),"model controls and",len(shuffles),"index-order controls")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="op",required=True)
    q=sub.add_parser("reference");q.add_argument("out",type=Path)
    q=sub.add_parser("convert");q.add_argument("source",type=Path);q.add_argument("sha256");q.add_argument("out",type=Path)
    a=p.parse_args();torch.set_num_threads(1)
    if a.op=="reference":fixtures(a.out)
    else:convert(a.source,a.sha256,a.out)
