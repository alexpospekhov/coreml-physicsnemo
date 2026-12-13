"""Generate deterministic AFNO tests and convert the pinned pretrained FourCastNet v1."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from physicsnemo.models.afno import AFNO
from safetensors.torch import save_file
import torch
from fno_reference import encoded,write
from fourcastnet_provenance import trained_state

PINNED="d00dc4ca0e46d69117a37579910f3ee25347624ac3d61c869acc19fbf6952ae9"


def export(cfg,state,destination):
    if destination.exists():raise ValueError("Choose a new output")
    save_file({k:t.detach().contiguous() for k,t in state.items()},str(destination),metadata={
        "schema":"PhysicsNeMo.AFNO.1","configuration":json.dumps(cfg,sort_keys=True)})


def case(folder,name,cfg,m,seed):
    folder=folder/name
    folder.mkdir()
    m.eval()
    export(cfg,m.state_dict(),folder/"state.safetensors")
    gen=torch.Generator().manual_seed(seed)
    x=torch.randn([2,cfg["in_channels"],*cfg["inp_shape"]],generator=gen,requires_grad=True)
    y=m(x)
    probe=torch.randn(y.shape,generator=gen)/np.sqrt(y.numel())
    loss=(probe*y).sum()
    loss.backward()
    # Magnitude and sign of the joint input directional derivative against finite differences.
    v=torch.randn(x.shape,generator=gen)
    with torch.no_grad():
        eps=.002
        fd=((m(x+eps*v)-m(x-eps*v))*probe).sum()/(2*eps)
        ad=(x.grad*v).sum()
        torch.testing.assert_close(fd,ad,atol=8e-4,rtol=3e-3)
    request=dict(input=encoded(x),cotangent=encoded(probe))
    ref=dict(prediction=encoded(y),loss=encoded(loss),inputGradient=encoded(x.grad),
             parameterGradients={k:encoded(t.grad) for k,t in m.named_parameters()})
    return dict(name=name,configuration=cfg,inputSHA256=write(folder/"input.json",request),
                referenceSHA256=write(folder/"reference.json",ref),directionalDerivativeError=abs(fd.item()-ad.item()),
                spectralWeightGradientMax=max(t.grad.abs().max().item() for k,t in m.named_parameters() if ".filter.w" in k))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest="action",required=True)
    ref=subs.add_parser("reference")
    ref.add_argument("upstream",type=Path)
    ref.add_argument("output",type=Path)
    exp=subs.add_parser("fourcastnet")
    exp.add_argument("checkpoint",type=Path)
    exp.add_argument("output",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.action=="fourcastnet":
        cfg,state=trained_state(args.checkpoint)
        model=AFNO(**cfg)
        model.load_state_dict(state,strict=True)
        export(cfg,state,args.output)
        print("Converted",sum(t.numel() for t in state.values()),"pretrained scalar weights")
        return
    args.output.mkdir(parents=True,exist_ok=False)
    p=args.upstream/"test/models/afno/data/afno_checkpoint.mdlus"
    if hashlib.sha256(p.read_bytes()).hexdigest()!=PINNED:raise ValueError("Checkpoint hash mismatch")
    with zipfile.ZipFile(p) as z:
        cfg=json.loads(z.read("args.json"))["__args__"]
        m=AFNO(**cfg)
        m.load_state_dict(torch.load(io.BytesIO(z.read("model.pt")),weights_only=True,map_location="cpu"),strict=True)
    rows=[case(args.output,"nvidia",cfg,m,1493)]
    for tag,frac in [("full",1.),("partial",.6)]:
        torch.manual_seed(133)
        cfg=dict(inp_shape=[15,24],patch_size=[3,4],in_channels=3,out_channels=2,embed_dim=12,
                 depth=2,mlp_ratio=2.5,drop_rate=.25,num_blocks=3,sparsity_threshold=.01,hard_thresholding_fraction=frac)
        m=AFNO(**cfg)
        # Activate both shrinkage branches to make a missing spectral gradient observable.
        with torch.no_grad():
            for k,t in m.named_parameters():
                if ".filter." in k:t.mul_(5)
        rows.append(case(args.output,tag,cfg,m,1493))
    write(args.output/"manifest.json",dict(upstreamCheckpointSHA256=PINNED,atol=5e-6,rtol=6e-5,cases=rows))
    print([(x["name"],x["spectralWeightGradientMax"]) for x in rows])


if __name__=="__main__":main()
