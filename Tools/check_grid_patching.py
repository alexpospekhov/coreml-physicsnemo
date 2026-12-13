"""Compare reflected extraction and fusion, including disagreement on overlapping predictions."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import subprocess
import tempfile

import torch
from physicsnemo.diffusion.multi_diffusion import GridPatching2D, RandomPatching2D

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    torch.manual_seed(1494)
    inputs, targets = [], []
    for h,w,ph,pw,overlap,boundary in [(6,8,3,4,0,0),(7,9,4,5,1,0),(9,11,6,5,1,1),(13,15,8,9,2,2),(5,7,5,7,0,0)]:
        grid = GridPatching2D((h,w),(ph,pw),overlap,boundary)
        field = torch.randn(2,3,h,w)
        extra = torch.randn(2,2,3,4)
        raw = grid.apply(field)
        offsets = torch.randn_like(raw)
        field.requires_grad_()
        extra.requires_grad_()
        patches = grid.apply(field,additional_input=extra)
        # Dyadic cotangents keep summation-order noise small at heavily repeated sites.
        extract_grad = torch.randint(-16,17,patches.shape).float()/16
        fuse_grad = torch.randint(-16,17,field.shape).float()/16
        dx, d_extra = torch.autograd.grad(patches,(field,extra),extract_grad)
        independent = (raw+offsets).detach().requires_grad_()
        d_patches, = torch.autograd.grad(grid.fuse(independent,2),independent,fuse_grad)
        random = RandomPatching2D((h,w),(ph,pw),3)
        origins = [[0,0],[h-ph,w-pw],[0,0]]
        random.patch_indices.copy_(torch.tensor(origins))
        sampled = random.apply(field,additional_input=extra)
        random_grad = torch.randint(-16,17,sampled.shape).float()/16
        random_dx, random_extra = torch.autograd.grad(sampled,(field,extra),random_grad)
        inputs.append(dict(origins=origins,randomGrad=random_grad.flatten().tolist(),h=h,w=w,ph=ph,pw=pw,overlap=overlap,boundary=boundary,
                           extractGrad=extract_grad.flatten().tolist(),fuseGrad=fuse_grad.flatten().tolist(),
                           field=field.flatten().tolist(),extra=extra.flatten().tolist(),offsets=offsets.flatten().tolist()))
        targets.append(dict(randomInputGradient=random_dx,randomAdditionalGradient=random_extra,inputGradient=dx,additionalGradient=d_extra,patchGradient=d_patches,indices=grid.global_index(), counts=grid._overlap_count[...,boundary:boundary+h,boundary:boundary+w],
                            patches=grid.apply(field,additional_input=extra),identity=grid.fuse(raw,2),modified=grid.fuse(raw+offsets,2)))
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        fixture = folder/"inputs.json"
        fixture.write_text(json.dumps(inputs))
        script = folder/"run.swift"
        sdk = ROOT/"SwiftPackage/Sources/AppleSiliconPhysics"
        script.write_text((sdk/"RandomPatching2D.swift").read_text()+(sdk/"GridPatching2D.swift").read_text()+
                          (ROOT/"Tools/check_grid_patching.swift").read_text())
        outputs = json.loads(subprocess.check_output(["swift",str(script),str(fixture)]))
    checks = []
    for inp, ref, native in zip(inputs,targets,outputs,strict=True):
        errors = {}
        for name,value in ref.items():
            actual = torch.tensor(native[name],dtype=torch.float32)
            value = value.flatten().float()
            torch.testing.assert_close(actual,value,atol=1e-6,rtol=1e-6)
            errors[name] = (actual-value).abs().max().item()
        checks.append(dict(image=[inp["h"],inp["w"]],patch=[inp["ph"],inp["pw"]],overlap=inp["overlap"],
                           boundary=inp["boundary"],max_abs=errors))
    args.receipt.write_text(json.dumps(dict(seed=1494,torch=str(torch.__version__),
        source_sha256=hashlib.sha256(Path(inspect.getfile(GridPatching2D)).read_bytes()).hexdigest(),
        atol=1e-6,rtol=1e-6,checks=checks),indent=2)+"\n")


if __name__ == "__main__":
    main()
