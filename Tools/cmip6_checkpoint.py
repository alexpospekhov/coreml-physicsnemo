"""Restore the two publisher CMIP6 checkpoints and preserve their archived positional embeddings."""
import copy
import hashlib
import json
import tarfile

import torch
from physicsnemo.models.diffusion_unets.unet import CorrDiffRegressionUNet
from physicsnemo.diffusion.preconditioners.legacy import EDMPrecondSuperResolution

SHA = {"regression":"eb65a2a0e3030ba54b2f67faf394cf8beb8f092c5d1280355853f707810d6070",
       "diffusion":"07fe6e5029d8c1cac3dfe2b5dedade6e1538369327094b28ddc07844ae4c8e80"}


def restore(path,kind):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream,"sha256").hexdigest()!=SHA[kind]:raise ValueError("Wrong CMIP6 checkpoint")
    with tarfile.open(path) as archive:
        cfg=json.load(archive.extractfile("args.json"))["__args__"]
        state=torch.load(archive.extractfile("model.pt"),weights_only=True,map_location="cpu")
    factory=CorrDiffRegressionUNet if kind=="regression" else EDMPrecondSuperResolution
    model=factory(**copy.deepcopy(cfg)).eval()
    pos=state.pop("model.pos_embd")
    generated=model.model.pos_embd
    if generated.shape!=pos.shape:raise ValueError("Position embedding shape changed")
    delta=float((generated-pos).abs().max())
    model.load_state_dict(state,strict=True)
    with torch.no_grad(): generated.copy_(pos)
    if not torch.equal(generated,pos):raise ValueError("Position embedding was not restored")
    return model,cfg,delta
