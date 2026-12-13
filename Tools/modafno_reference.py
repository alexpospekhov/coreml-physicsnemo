"""Modulated AFNO upstream conformance and version-pinned NGC checkpoint conversion."""
import argparse
import hashlib
import io
import inspect
import json
from pathlib import Path
import tarfile
import zipfile

import torch
from physicsnemo.models.afno import ModAFNO
from safetensors.torch import save_file
from fno_reference import encoded,write

NGC_SHA="23f676d07c245b0bdf08ab1d3c3bcacd74743f5db5bb76235e1582c8779f2b93"
BASE_KEYS="inp_shape in_channels out_channels patch_size embed_dim depth mlp_ratio drop_rate num_blocks sparsity_threshold hard_thresholding_fraction".split()


def config(cfg):
    bound=inspect.signature(ModAFNO.__init__).bind(None,**cfg);bound.apply_defaults()
    cfg=bound.arguments
    dim=cfg["mod_dim"]
    embed=cfg.get("embed_model") or {}
    active=cfg["modulate_filter"] or cfg["modulate_mlp"]
    if active and embed.get("activation_fn",torch.nn.GELU) is not torch.nn.GELU:
        raise ValueError("Unsupported timestep MLP activation")
    if active and embed.get("dim",64)!=dim:raise ValueError("Condition embedding width differs from projection input")
    return dict(base={k:cfg[k] for k in BASE_KEYS},dimension=dim,embeddingDepth=embed.get("depth",1),
                embedding=embed.get("method","sinusoidal") if active else "identity",maxTime=embed.get("max_time",1.),
                modulateFilter=cfg["modulate_filter"],modulateMLP=cfg["modulate_mlp"],scaleShift=cfg["scale_shift_mode"])


def load_source(path, expected_sha):
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=expected_sha:raise ValueError("Checkpoint hash mismatch")
    if tarfile.is_tarfile(path):
        with tarfile.open(path,"r:*") as arch:
            args=json.load(arch.extractfile("args.json"))
            payload=arch.extractfile("model.pt").read()
    else:
        with zipfile.ZipFile(path) as arch:
            args=json.loads(arch.read("args.json"))
            payload=arch.read("model.pt")
    if args["__name__"]!="ModAFNO" or args["__module__"] not in ("modulus.models.afno.modafno","physicsnemo.models.afno.modafno"):
        raise ValueError("Expected a ModAFNO checkpoint")
    state=torch.load(io.BytesIO(payload),map_location="cpu",weights_only=True)
    del payload
    cfg=args["__args__"]
    # Ignore only empty legacy device-marker buffers. Let upstream migrate the old scale-shift keys.
    for name in list(state):
        if name.split(".")[-1]=="device_buffer" and state[name].numel()==0:del state[name]
    m=ModAFNO(**cfg).eval()
    m.load_state_dict(state,strict=True)
    return cfg,m


def load_ngc(path):
    return load_source(path,NGC_SHA)


def export(cfg,m,path):
    save_file({k:v.detach().contiguous() for k,v in m.state_dict().items()},str(path),
              metadata={"schema":"PhysicsNeMo.ModAFNO.1","configuration":json.dumps(config(cfg),sort_keys=True)})


def record(folder,tag,cfg,m,x,t,generator):
    case=folder/tag;case.mkdir()
    export(cfg,m,case/"model.safetensors")
    x=x.requires_grad_(True);t=t.requires_grad_(True)
    y=m(x,t);q=torch.randn(y.shape,generator=generator)/y.numel()**.5
    loss=(y*q).sum();loss.backward()
    ref=dict(prediction=encoded(y),loss=encoded(loss),inputGradient=encoded(x.grad),modulationGradient=encoded(t.grad),
             parameterGradients={k:encoded(p.grad) for k,p in m.named_parameters()})
    direction=torch.randn(t.shape,generator=generator)
    with torch.no_grad():
        eps=.001
        fd=((m(x,t+eps*direction)-m(x,t-eps*direction))*q).sum()/(2*eps)
        ad=(direction*t.grad).sum()
        torch.testing.assert_close(fd,ad,atol=3e-4,rtol=.01)
    return dict(name=tag,configuration=config(cfg),rawConfig=cfg,
                inputSHA256=write(case/"input.json",dict(input=encoded(x),modulation=encoded(t),cotangent=encoded(q))),
                referenceSHA256=write(case/"ref.json",ref),modulationGradientMax=t.grad.abs().max().item(),
                directionalError=abs(ad.item()-fd.item()))


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="op",required=True)
    for op in ("reference","convert"):
        s=sub.add_parser(op);s.add_argument("source",type=Path);s.add_argument("output",type=Path)
    sub.choices["convert"].add_argument("--sha256",default=NGC_SHA,help="Verified source SHA-256; default is the pinned NGC checkpoint")
    a=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    if a.output.exists():raise ValueError("Choose new output")
    if a.op=="convert":
        cfg,m=load_source(a.source,a.sha256)
        export(cfg,m,a.output)
        print("Checkpoint loaded strictly and converted",sum(v.numel() for v in m.parameters()))
        return
    a.output.mkdir(parents=True)
    pth=a.source/"test/models/afno/data/modafno_checkpoint.mdlus"
    with zipfile.ZipFile(pth) as z:
        args=json.loads(z.read("args.json"))["__args__"]
        model=ModAFNO(**args)
        model.load_state_dict(torch.load(io.BytesIO(z.read("model.pt")),weights_only=True,map_location="cpu"),strict=True)
    try:model(torch.zeros(2,1,8,8),torch.zeros(2,1))
    except RuntimeError as e:
        if "mat1 and mat2 shapes cannot be multiplied" not in str(e):raise
        diagnostic=str(e)
    else:raise ValueError("Revisit upstream load-only fixture")
    gen=torch.Generator().manual_seed(1493)
    rows=[]
    for tag,filter_on,mlp_on,mode,method in [
        ("both",True,True,"complex","sinusoidal"),("real",True,True,"real","onehot"),
        ("filter",True,False,"complex","onehot"),("mlp",False,True,"real","sinusoidal"),
        ("identity",False,False,"real","identity")]:
        torch.manual_seed(1493)
        cfg=dict(inp_shape=[18,12],patch_size=[3,4],in_channels=2,out_channels=3,embed_dim=8,
                 mod_dim=6,modulate_filter=filter_on,modulate_mlp=mlp_on,scale_shift_mode=mode,
                 depth=2,mlp_ratio=1.5,drop_rate=.125,num_blocks=2,sparsity_threshold=.01,
                 hard_thresholding_fraction=.8,embed_model=dict(dim=6,depth=2,method=method,max_time=2.))
        m=ModAFNO(**cfg).eval()
        with torch.no_grad():
            for n,param in m.named_parameters():
                if ".filter." in n and ".scale_shift." not in n:param.mul_(6.)
                if ".scale_shift." in n and n.endswith(".weight"):param.mul_(5.)
        t=torch.rand((2,6),generator=gen) if method=="identity" else torch.tensor([.31,1.67])
        rows.append(record(a.output,tag,cfg,m,torch.randn(2,2,18,12,generator=gen),t,gen))
    # Same constructor, RNG order and inputs as the pinned public forward test.
    torch.manual_seed(0)
    cfg=dict(inp_shape=[32,32],in_channels=2,out_channels=1,patch_size=[8,8],embed_dim=16,depth=2,num_blocks=2,
             mod_dim=64,modulate_filter=True,modulate_mlp=True,scale_shift_mode="complex",
             drop_rate=0.,mlp_ratio=2.,sparsity_threshold=.01,hard_thresholding_fraction=1.,embed_model=None)
    m=ModAFNO(**cfg).eval();x=torch.randn(2,2,32,32);t=torch.full((2,1),.5)
    rows.append(record(a.output,"upstream-forward-config",cfg,m,x,t,gen))
    print([(r["name"],r["modulationGradientMax"]) for r in rows])
    write(a.output/"manifest.json",dict(atol=5e-6,rtol=7e-5,cases=rows,upstreamLoadOnly=dict(
        sha256=hashlib.sha256(pth.read_bytes()).hexdigest(),forwardError=diagnostic)))


if __name__=="__main__":main()
