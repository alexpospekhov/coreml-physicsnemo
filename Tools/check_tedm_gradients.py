"""Compare full and patchwise t-EDM parameter and input gradients against upstream autograd."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
from unittest.mock import patch

import torch
from physicsnemo.experimental.metrics.diffusion import tEDMResidualLoss
from physicsnemo.diffusion.multi_diffusion import RandomPatching2D

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    torch.manual_seed(1494)
    clean, low = torch.randn(2,1,5,7), torch.randn(2,1,5,7)
    clean.requires_grad_()
    low.requires_grad_()
    controls, refs = [], []
    for ph,pw,patched in [(2,3,True),(5,1,True),(5,7,True),(5,7,False)]:
        for include in [False,True]:
            plan = RandomPatching2D((5,7),(ph,pw),3)
            # Include a duplicate and the bottom-right boundary, preserving original order.
            plan.patch_indices[1].copy_(plan.patch_indices[0])
            plan.patch_indices[2] = torch.tensor([5-ph,7-pw])
            params = torch.tensor([0.25,0.25,0.5,0.125],requires_grad=True)
            loss = tEDMResidualLoss(lambda _, coarse, **kw:coarse*params[0], hr_mean_conditioning=include)
            members = 6 if patched else 2
            level = torch.randn(members,1,1,1)
            normal = torch.randn(members,1,ph,pw)
            chi = loss.chi_dist.sample((members,))
            ref = {}
            def predict(noisy, condition, sigma, global_index, **kw):
                ref.update(condition=condition,noisy=noisy)
                if patched:
                    ref["index"] = global_index.float()
                return noisy*params[1] + condition.sum(1,keepdim=True)*params[2] + sigma*params[3]
            with patch.object(torch,"randn",return_value=level), patch.object(torch,"randn_like",return_value=normal), patch.object(loss.chi_dist,"sample",return_value=chi):
                ref["loss"] = loss(predict,clean,low,patching=plan if patched else None)
            cotangent = torch.linspace(-1,1,ref["loss"].numel()).reshape_as(ref["loss"])/ref["loss"].numel()
            ref["cleanGrad"],ref["coarseGrad"],ref["paramGrad"] = torch.autograd.grad(ref["loss"],(clean,low,params),cotangent)
            controls.append(dict(patched=patched,cotangent=cotangent.flatten().tolist(),clean=clean.flatten().tolist(),condition=low.flatten().tolist(),fieldNormal=normal.flatten().tolist(),
                                 levelNormal=level.flatten().tolist(),chiSquare=chi.tolist(),origins=plan.patch_indices.tolist(),
                                 ph=ph,pw=pw,includeMean=include))
            refs.append(ref)
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        inp = tmp/"cases.json"
        inp.write_text(json.dumps(controls))
        script = tmp/"check.swift"
        src = ROOT/"SwiftPackage/Sources/AppleSiliconPhysics"
        script.write_text("".join((src/(n+".swift")).read_text() for n in ["DiffusionSolvers","DiffusionTimeGrid","DiffusionSampler","RandomPatching2D","StudentTResidualLoss"])+(ROOT/"Tools/check_tedm_gradients.swift").read_text())
        rows = json.loads(subprocess.check_output(["swift",str(script),str(inp)]))
    results = []
    for c, ref, native in zip(controls,refs,rows,strict=True):
        err = {}
        for name, expected in ref.items():
            actual = torch.tensor(native[name],dtype=torch.float32)
            torch.testing.assert_close(actual,expected.flatten(),rtol=2e-6,atol=2e-6)
            err[name] = (actual-expected.flatten()).abs().max().item()
        results.append(dict(patched=c["patched"],shape=[c["ph"],c["pw"]],mean_conditioning=c["includeMean"],origins=c["origins"],errors=err))
    args.receipt.write_text(json.dumps(dict(seed=1494,batch=2,shape=[5,7],torch=str(torch.__version__),checks=results),indent=2)+"\n")


if __name__ == "__main__":
    main()
