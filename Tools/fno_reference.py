"""Reproduce 1D–4D FNO references and convert a compatible original checkpoint to Swift JSON."""
import argparse
import hashlib
import importlib.metadata
import io
import json
import math
from pathlib import Path
import subprocess
import zipfile

import torch
from physicsnemo.models.fno import FNO

PIN = "7e08f49f0af9af547f5834abbdcb7c486e2a4f32"
HASHES = [
    "0fec45c0957a2016727e1dfe2bdc1aec792a0eb132a3536b7c524f05028dc7b9",
    "33c36ad760083c322cb213fa226c30db81db3a3ea50135c07d06416746b12120",
    "8072af5d54c41be3b19326e7e3d7d9e2f21bd27de6f1bdf9993161b1c19d7814",
    "9937c4250cef05612e8ae671eeadecdce90fce8a6275cce63fb711053204bddc",
]
# Frozen before the native trial. Compare every scalar and report maxima for each tensor.
ATOL, RTOL = 3e-6, 4e-5


def encoded(t):
    if t.dtype != torch.float32 or not torch.isfinite(t).all():
        raise ValueError("Only finite FP32 tensors are supported by this configuration")
    return dict(shape=list(t.shape), dtype="float32", values=t.detach().flatten().tolist())


def load_checkpoint(path, sha):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError("NVIDIA checkpoint checksum mismatch")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        args = json.loads(z.read("args.json"))
        if (args["__module__"],args["__name__"]) != ("physicsnemo.models.fno.fno","FNO"):
            raise ValueError("Expected a PhysicsNeMo FNO")
        cfg = args["__args__"]
        model = FNO(**cfg)
        model.load_state_dict(torch.load(io.BytesIO(z.read("model.pt")),weights_only=True,map_location="cpu"),strict=True)
    return cfg,model.eval()


def architecture(cfg):
    dim=cfg["dimension"]
    modes=cfg["num_fno_modes"]
    padding=cfg["padding"]
    return dict(dimension=dim,inputChannels=cfg["in_channels"],outputChannels=cfg["out_channels"],
              width=cfg["latent_channels"],layers=cfg["num_fno_layers"],decoderWidth=cfg["decoder_layer_size"],
              decoderLayers=cfg["decoder_layers"],modes=[modes]*dim if isinstance(modes,int) else modes[:dim],
              padding=[padding]*dim if isinstance(padding,int) else (padding+[0]*dim)[:dim],
              paddingMode=cfg["padding_type"],activation=cfg["activation_fn"],
              decoderActivation=cfg["decoder_activation_fn"],coordinates=cfg["coord_features"])


def checkpoint(cfg,model):
    return dict(schemaVersion=1,architecture=architecture(cfg),parameters={n:encoded(w) for n,w in model.named_parameters()},
                frozenParameters=sorted(n for n,w in model.named_parameters() if not w.requires_grad))


def write(path,data):
    blob=(json.dumps(data,separators=(",",":"),sort_keys=True,allow_nan=False)+"\n").encode()
    path.write_bytes(blob)
    return hashlib.sha256(blob).hexdigest()


def make_case(out,name,model,cfg,shape,source,seed):
    gen=torch.Generator().manual_seed(seed)
    x=torch.randn(shape,generator=gen,requires_grad=True)
    y=model(x)
    probe=torch.randn(y.shape,generator=gen)/math.sqrt(y.numel())
    loss=(probe*y).sum()
    loss.backward()
    # Directional derivative control on the incoming grid with the original PyTorch module.
    direction=torch.randn(shape,generator=gen)
    with torch.no_grad():
        eps=0.003
        fd=((model(x+eps*direction)-model(x-eps*direction))*probe).sum()/(2*eps)
        ad=(x.grad*direction).sum()
        torch.testing.assert_close(fd,ad,atol=2e-4,rtol=2e-3)
    state=checkpoint(cfg,model)
    inputs=dict(input=encoded(x), cotangent=encoded(probe))
    reference=dict(prediction=encoded(y),loss=encoded(loss),inputGradient=encoded(x.grad),
                   parameterGradients={k:encoded(p.grad) for k,p in model.named_parameters() if p.requires_grad})
    folder=out/name
    folder.mkdir()
    hashes={k:write(folder/(k+".json"),v) for k,v in dict(state=state,input=inputs,reference=reference).items()}
    return dict(case=name,source=source,shape=shape,parameters=sum(w.numel() for w in model.parameters()),
                hashes=hashes,directionalAbsError=abs(fd.item()-ad.item()))


def export_state(path,cfg,model):
    if path.suffix!=".safetensors":
        return write(path,checkpoint(cfg,model))
    from safetensors.torch import save_file
    tensors={n:p.detach().contiguous() for n,p in model.named_parameters()}
    if not all(t.dtype==torch.float32 and torch.isfinite(t).all() for t in tensors.values()):
        raise ValueError("Expected finite FP32 FNO weights")
    frozen=sorted(n for n,p in model.named_parameters() if not p.requires_grad)
    save_file(tensors,str(path),metadata={
        "schema":"PhysicsNeMo.FNO.1","configuration":json.dumps(architecture(cfg)),
        "frozen":json.dumps(frozen)})
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest="op",required=True)
    ref=subs.add_parser("reference")
    ref.add_argument("upstream",type=Path)
    ref.add_argument("output",type=Path)
    convert=subs.add_parser("convert")
    convert.add_argument("checkpoint",type=Path)
    convert.add_argument("sha256")
    convert.add_argument("output",type=Path)
    args=p.parse_args()
    if importlib.metadata.version("nvidia-physicsnemo")!="2.1.1" or torch.__version__!="2.10.0":
        raise ValueError("Expected PhysicsNeMo 2.1.1 and torch 2.10.0")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.output.exists(): raise ValueError("Choose a new output")
    if args.op=="convert":
        c,m=load_checkpoint(args.checkpoint,args.sha256)
        print(export_state(args.output,c,m))
        return
    if subprocess.check_output(["git","-C",args.upstream,"rev-parse","HEAD"],text=True).strip()!=PIN:
        raise ValueError("Incorrect upstream revision")
    args.output.mkdir(parents=True)
    cases=[]
    for dim,(spatial,sha) in enumerate(zip(([9],[6,7],[5,6,7],[4,5,4,7]),HASHES,strict=True),1):
        file=f"test/models/fno/data/fno_{dim}d_checkpoint.mdlus"
        cfg,m=load_checkpoint(args.upstream/file,sha)
        cases.append(make_case(args.output,f"nvidia-{dim}d",m,cfg,[2,1,*spatial],
                               dict(type="upstream regression checkpoint",file=file,sha256=sha),1493+dim))
    # Unequal modes, overlapping upper/lower frequency bands, nonzero padding and a deeper decoder.
    for mode in ("constant","reflect","replicate","circular"):
        torch.manual_seed(1493)
        cfg=dict(in_channels=2,out_channels=3,decoder_layers=2,decoder_layer_size=5,dimension=2,
                 latent_channels=6,num_fno_layers=2,num_fno_modes=[3,2],padding=[1,2],padding_type=mode,
                 activation_fn="silu",decoder_activation_fn="tanh",coord_features=False)
        model=FNO(**cfg).eval()
        cases.append(make_case(args.output,"padded-"+mode,model,cfg,[2,2,4,6],dict(type="seeded configuration",seed=1493),1500))
    manifest=dict(revision=PIN,torch=torch.__version__,cases=cases,atol=ATOL,rtol=RTOL)
    write(args.output/"manifest.json",manifest)
    print([(c["case"],c["shape"],c["parameters"]) for c in cases])


if __name__=="__main__":main()
