"""Create FP32 references for PhysicsNeMo's residual Pix2Pix and nested Pix2PixUnet generators."""
import argparse
import functools
import inspect
import io
import json
from pathlib import Path
import zipfile

import torch
from safetensors.torch import save_file
from physicsnemo.models.pix2pix import Pix2Pix,Pix2PixUnet
from check_fno_client import digest
from fno_reference import encoded,write
from srresnet_reference import buffer_state,vjp

SCHEMA="PhysicsNeMo.Pix2Pix.1"
ATOL,RTOL=6e-5,5e-4


def normalization(kind,affine=None,track=None,eps=1e-5,momentum=.1):
    return dict(kind=kind,affine=(kind=="batch" if affine is None else affine),
                trackRunning=(kind=="batch" if track is None else track),epsilon=eps,momentum=momentum)


def build(cfg):
    norm=cfg["normalization"]
    if cfg["family"]=="residual":
        return Pix2Pix(cfg["inputChannels"],cfg["outputChannels"],cfg["dimension"],cfg["width"],
                       cfg["downsampling"],cfg["upsampling"],cfg["residualBlocks"],cfg["activation"],
                       norm["kind"]=="batch",cfg["padding"])
    if cfg["family"]!="unet":raise ValueError("Unknown generator family")
    if norm["kind"]=="none":
        factory=torch.nn.Identity
    else:
        cls={"batch":torch.nn.BatchNorm2d,"instance":torch.nn.InstanceNorm2d}[norm["kind"]]
        factory=functools.partial(cls,eps=norm["epsilon"],momentum=norm["momentum"],affine=norm["affine"],
                                  track_running_stats=norm["trackRunning"])
    return Pix2PixUnet(cfg["inputChannels"],cfg["outputChannels"],cfg["downsampling"],
                       cfg["width"],norm_layer=factory,use_dropout=cfg["dropout"])


def configuration(cin,cout,dim,width,down,up,blocks,act="relu",pad="reflect",norm="none",unet=False,dropout=False):
    return dict(family="unet" if unet else "residual",inputChannels=cin,outputChannels=cout,dimension=dim,
                width=width,downsampling=down,upsampling=up,residualBlocks=blocks,activation=act,padding=pad,
                normalization=normalization(norm) if isinstance(norm,str) else norm,dropout=dropout)


def export(model,cfg,path):
    state={k:v.detach().cpu().contiguous().clone() for k,v in model.state_dict().items()}
    save_file(state,str(path),metadata={"schema":SCHEMA,"configuration":json.dumps(cfg,sort_keys=True)})


def convert(source,expected,dest,legacy_config=None):
    if digest(source)!=expected:raise ValueError("Wrong source digest")
    if legacy_config is None:
        with zipfile.ZipFile(source) as z:
            args=json.loads(z.read("args.json"));a=args["__args__"]
            if args["__name__"]!="Pix2Pix":raise ValueError("Expected PhysicsNeMo residual Pix2Pix archive")
            src=Pix2Pix(**a)
            bound=inspect.signature(Pix2Pix.__init__).bind(None,**a);bound.apply_defaults();v=bound.arguments
            cfg=configuration(v["in_channels"],v["out_channels"],v["dimension"],v["conv_layer_size"],v["n_downsampling"],
                              v["n_upsampling"],v["n_blocks"],v["activation_fn"],v["padding_type"],"batch" if v["batch_norm"] else "none")
            state=torch.load(io.BytesIO(z.read("model.pt")),weights_only=True,map_location="cpu")
            src.load_state_dict(state,strict=True)
    else:
        cfg=legacy_config;src=build(cfg)
        if not isinstance(src,Pix2PixUnet):raise ValueError("Expected U-Net generator configuration")
        state=torch.load(source,weights_only=True,map_location="cpu");target=src.netG.state_dict()
        # Older InstanceNorm weights sometimes contain statistics absent from the current architecture.
        for name in list(state):
            if name not in target and name.endswith((".running_mean",".running_var",".num_batches_tracked")):
                parent=name.rsplit(".",1)[0];layer=src.netG.get_submodule(parent)
                if isinstance(layer,torch.nn.InstanceNorm2d) and not layer.track_running_stats:del state[name]
        src.netG.load_state_dict(state,strict=True)
    export(src,cfg,dest)
    return src


def case_vjp(model,x,cot,training):
    masks={};hooks=[]
    def replacement(name):
        def apply(layer,inputs,output):
            gen=torch.Generator().manual_seed(823+len(masks))
            mask=(torch.rand(inputs[0].shape,generator=gen)>.5).float()
            masks[name]=encoded(mask)
            return inputs[0]*mask*2
        return apply
    if training:
        for k,m in model.named_modules():
            if isinstance(m,torch.nn.Dropout):hooks.append(m.register_forward_hook(replacement(k)))
    try:return vjp(model,x,cot,training),masks
    finally:
        for hook in hooks:hook.remove()


def fixtures(out):
    out.mkdir()
    specs=[
        ("1d-reflect",configuration(2,1,1,4,2,1,2),[2,2,17]),
        ("2d-replicate",configuration(3,2,2,3,1,2,1,"prelu","replicate","batch"),[2,3,9,11]),
        ("3d-zero",configuration(2,3,3,3,0,1,2,"tanh","zero"),[1,2,5,6,7]),
        ("3d-batch",configuration(1,2,3,2,1,1,1,"silu","reflect","batch"),[2,1,5,6,8]),
        ("no-residual",configuration(1,2,2,3,0,0,0,"capped_gelu","zero"),[1,1,7,8]),
        ("unet-batch",configuration(2,3,2,2,4,4,0,norm="batch",unet=True),[2,2,33,32]),
        ("unet-dropout",configuration(3,2,2,2,6,6,0,norm="instance",unet=True,dropout=True),[1,3,64,64]),
        ("unet-tracked-instance",configuration(1,2,2,2,5,5,0,norm=normalization("instance",True,True,momentum=.3),unet=True),[2,1,32,64]),
        ("unet-identity",configuration(2,1,2,2,5,5,0,norm="none",unet=True),[1,2,32,33]),
    ]
    rows=[]
    for i,(name,cfg,shape) in enumerate(specs):
        torch.manual_seed(1493+i);m=build(cfg);folder=out/name;folder.mkdir()
        with torch.no_grad():
            for j in (0,1):m(torch.randn(shape)*(1+j*.2)+j*.3)
            x=torch.randn(shape);y=m.eval()(x);q=torch.randn_like(y)/y.numel()**.5
        export(m,cfg,folder/"state.safetensors")
        req=dict(input=encoded(x),cotangent=encoded(q));baseline,_=case_vjp(m,x,q,False)
        training,masks=case_vjp(m,x,q,True);after=buffer_state(m)
        resumed,resume_masks=case_vjp(m,x,q,True)
        if masks!=resume_masks:raise ValueError("Inconsistent controls for dropout")
        ref=dict(evaluation=baseline,training=training,resumedTraining=resumed,afterTraining=after,afterResume=buffer_state(m),
                 resumedEval=case_vjp(m,x,q,False)[0])
        rows.append(dict(name=name,config=cfg,inputSHA256=write(folder/"input.json",req),
                         trainingInputSHA256=write(folder/"training-input.json",dict(req,masks=masks,seed=1493)),
                         referenceSHA256=write(folder/"reference.json",ref),outputShape=list(y.shape),
                         parameterCount=sum(p.numel() for p in m.parameters())))
    write(out/"manifest.json",dict(upstream="7e08f49f0af9af547f5834abbdcb7c486e2a4f32",atol=ATOL,rtol=RTOL,
                                   torch=torch.__version__,cases=rows))
    print(len(rows),"Pix2Pix and U-Net control configurations")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="op",required=True)
    q=sub.add_parser("reference");q.add_argument("out",type=Path)
    q=sub.add_parser("convert");q.add_argument("source",type=Path);q.add_argument("sha");q.add_argument("dest",type=Path)
    q.add_argument("--netg-config",type=Path,help="Explicit native U-Net configuration for a legacy bare generator state")
    a=p.parse_args();torch.set_num_threads(1)
    if a.op=="reference":fixtures(a.out)
    else:convert(a.source,a.sha,a.dest,json.loads(a.netg_config.read_text()) if a.netg_config else None)
