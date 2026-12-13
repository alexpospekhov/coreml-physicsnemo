"""Generate independent 2-D/3-D recurrent PyTorch controls, including four NVIDIA checkpoints."""
import argparse
import inspect
import io
import json
from pathlib import Path
import subprocess
import zipfile

import torch
from safetensors.torch import save_file
from physicsnemo.models.rnn import One2ManyRNN, Seq2SeqRNN
from check_fno_client import digest
from fno_reference import encoded,write

REV="7e08f49f0af9af547f5834abbdcb7c486e2a4f32"
SCHEMA="PhysicsNeMo.ConvRNN.1"
ATOL,RTOL=4e-5,3e-4
TYPES={"One2ManyRNN":One2ManyRNN,"Seq2SeqRNN":Seq2SeqRNN}
ARCHIVES={
    "conv_rnn_one2many_2d_checkpoint.mdlus":"c0c79ddf73d4f32d16b3e7ca55fee9c4236a2f265f9d9381a0e98111291ab90a",
    "conv_rnn_one2many_3d_checkpoint.mdlus":"f76bb1f6100152896882ddf8ae2409cf26d1366514cbd384e0cd0ef5938ce8a0",
    "conv_rnn_seq2seq_2d_checkpoint.mdlus":"8e9bf282a038e25e0fdfe100b6fd5d153a70d81fb4a25bf8c8b0ba4c5db67983",
    "conv_rnn_seq2seq_3d_checkpoint.mdlus":"27c4744aeed3e48855886f24f9b49903bb063fdcd88f005305ac9912fee83917",
}


def native_config(classname,args):
    b=inspect.signature(TYPES[classname].__init__).bind(None,**args);b.apply_defaults();v=b.arguments
    return dict(family=classname,inputChannels=v["input_channels"],dimension=v["dimension"],latentChannels=v["nr_latent_channels"],
                residualBlocks=v["nr_residual_blocks"],activation=v["activation_fn"],downsamples=v["nr_downsamples"],timeSteps=v["nr_tsteps"])


def export(model,classname,args,path):
    weights={k:t.detach().cpu().contiguous().clone() for k,t in model.state_dict().items()}
    save_file(weights,str(path),metadata={"schema":SCHEMA,"configuration":json.dumps(native_config(classname,args),sort_keys=True)})


def convert(archive,sha,out):
    if digest(archive)!=sha:raise ValueError("Checkpoint SHA-256 differs")
    with zipfile.ZipFile(archive) as z:
        constructor=json.loads(z.read("args.json"));classname=constructor["__name__"];args=constructor["__args__"]
        if classname not in TYPES:raise ValueError("Unexpected recurrent model class")
        state=torch.load(io.BytesIO(z.read("model.pt")),weights_only=True,map_location="cpu")
        legacy=[k for k in state if k.split(".")[-1]=="device_buffer"]
        if any(state[k].numel() for k in legacy):raise ValueError("Unexpected legacy device buffer")
        model=TYPES[classname](**args).eval()
        model.load_state_dict(state,strict=True)
    if out is not None:export(model,classname,args,out)
    return model,classname,args,len(legacy)


def vjp(model,x,q):
    model.zero_grad(set_to_none=True);x=x.detach().requires_grad_()
    y=model(x);loss=(y*q).sum();loss.backward()
    return dict(prediction=encoded(y),loss=encoded(loss),inputGradient=encoded(x.grad),
                parameterGradients={k:encoded(v.grad) for k,v in model.named_parameters() if v.grad is not None},
                unusedParameters=sorted(k for k,v in model.named_parameters() if v.grad is None))


def fixtures(upstream,out):
    if subprocess.check_output(["git","-C",upstream,"rev-parse","HEAD"],text=True).strip()!=REV:raise ValueError("Wrong source revision")
    out.mkdir();rows=[]
    def record(name,model,classname,args,x,source):
        folder=out/name
        with torch.no_grad():y=model(x)
        q=torch.randn_like(y)/y.numel()**.5;ref=vjp(model,x,q)
        rows.append(dict(name=name,config=native_config(classname,args),rawConfig=args,source=source,outputShape=list(y.shape),
                         inputSHA256=write(folder/"input.json",dict(input=encoded(x),cotangent=encoded(q))),
                         referenceSHA256=write(folder/"reference.json",ref),unusedCount=len(ref["unusedParameters"])))
    for i,(file,sha) in enumerate(ARCHIVES.items()):
        name=file.removeprefix("conv_rnn_").removesuffix("_checkpoint.mdlus");folder=out/name;folder.mkdir()
        model,classname,args,legacy=convert(upstream/"test/models/rnn/data"/file,sha,folder/"state.safetensors")
        torch.manual_seed(1493+i);dim=args["dimension"];t=1 if classname=="One2ManyRNN" else args["nr_tsteps"]
        x=torch.randn(2,args["input_channels"],t,*([4,6] if dim==2 else [3,4,5]))
        record(name,model,classname,args,x,dict(file=file,sha256=sha,legacyEmptyBuffers=legacy))
    specs=[
        ("deep-one-2d","One2ManyRNN",2,4,2,2,3,"prelu",(8,12)),
        ("deep-seq-3d","Seq2SeqRNN",3,4,1,2,3,"silu",(8,8,12)),
        ("odd-decoder","One2ManyRNN",3,3,1,3,3,"tanh",(12,8,8)),
        ("single-step-seq","Seq2SeqRNN",2,3,2,2,1,"capped_gelu",(6,10)),
        ("broadcast-pool","Seq2SeqRNN",2,4,1,2,2,"relu",(3,3)),
    ]
    for i,(name,classname,dim,width,blocks,levels,steps,act,spatial) in enumerate(specs):
        torch.manual_seed(1500+i);args=dict(input_channels=2,dimension=dim,nr_latent_channels=width,
              nr_residual_blocks=blocks,nr_downsamples=levels,nr_tsteps=steps,activation_fn=act)
        model=TYPES[classname](**args).eval();folder=out/name;folder.mkdir();export(model,classname,args,folder/"state.safetensors")
        x=torch.randn(2,2,1 if classname=="One2ManyRNN" else steps,*spatial)
        record(name,model,classname,args,x,dict(seed=1500+i))
    write(out/"manifest.json",dict(upstream=REV,torch=torch.__version__,atol=ATOL,rtol=RTOL,cases=rows))
    print(len(rows),"temporal configurations; detached parameters recorded separately")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="op",required=True)
    a=sub.add_parser("reference");a.add_argument("upstream",type=Path);a.add_argument("out",type=Path)
    a=sub.add_parser("convert");a.add_argument("source",type=Path);a.add_argument("sha");a.add_argument("out",type=Path)
    a=p.parse_args();torch.set_num_threads(1)
    if a.op=="reference":fixtures(a.upstream,a.out)
    else:convert(a.source,a.sha,a.out)
