"""Capture complete DPOT trajectories and qualify the Swift temporal projection in context."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import torch
from physicsnemo.models.dpot.dpot import DPOTNet
from physicsnemo.models.dpot.dpot3d import DPOTNet3D
from pangu_reference import store, REV

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir()
    torch.set_num_threads(1)
    controls, refs, cases = [], [], []
    for dim in (2,3):
        for mode in ("mlp","exp_mlp"):
            seed = 1493 + len(cases)
            torch.manual_seed(seed)
            size = (6,8) if dim == 2 else (6,8,4)
            timesteps = 3
            config = dict(inp_shape=size,patch_size=2,in_channels=2,out_channels=2,in_timesteps=timesteps,
                          out_timesteps=2,num_blocks=2,embed_dim=8,out_layer_dim=4,depth=2,
                          modes=2,mlp_ratio=1.5,normalize=mode=="exp_mlp",time_agg=mode)
            if dim == 3:
                config["temporal_modes"] = 2
            model = (DPOTNet if dim == 2 else DPOTNet3D)(**config)
            x = torch.randn(2,*size,timesteps,2,requires_grad=True)
            taps = {}
            def hook(module, inputs, output):
                taps.update(embedded=inputs[0],aggregated=output)
            handle = model.time_agg_layer.register_forward_hook(hook)
            y = model(x)
            handle.remove()
            probe = torch.randn_like(y)/y.numel()**0.5
            (y*probe).sum().backward()
            folder = args.out/f"{dim}d-{mode}"
            folder.mkdir()
            result = dict(output=y,inputGradient=x.grad)
            for name,param in model.named_parameters():
                if param.grad is None: raise ValueError(f"Disconnected DPOT weight {name}")
                result["gradient."+name] = param.grad
            if not all(v.isfinite().all() for v in result.values()): raise ValueError("Nonfinite reference")
            # Independent temporal cotangent avoids hiding errors behind small decoder weights.
            agg = model.time_agg_layer
            embedded = taps["embedded"].detach().requires_grad_()
            temporal = agg(embedded)
            q = torch.randn_like(temporal)/temporal.numel()**0.5
            gradients = torch.autograd.grad(temporal, [embedded,agg.w]+([agg.gamma] if mode=="exp_mlp" else []),q)
            def flat(t): return t.detach().flatten().tolist()
            control = dict(timesteps=timesteps,channels=8,x=flat(embedded),w=flat(agg.w),probe=flat(q))
            ref = dict(output=temporal,inputGradient=gradients[0],weightGradient=gradients[1])
            if mode=="exp_mlp":
                control["gamma"] = flat(agg.gamma)
                ref["gammaGradient"] = gradients[2]
            controls.append(control)
            refs.append(ref)
            cases.append(dict(name=folder.name,seed=seed,config=config,parameterTensors=len(list(model.parameters())),
                inputSHA256=store(folder/"input.safetensors",dict(x=x,probe=probe,temporalProbe=q)),
                stateSHA256=store(folder/"state.safetensors",model.state_dict()),
                referenceSHA256=store(folder/"reference.safetensors",result),
                intermediateSHA256=store(folder/"intermediates.safetensors",taps)))
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        fixture = folder/"cases.json"
        fixture.write_text(json.dumps(controls))
        run = folder/"run.swift"
        run.write_text((ROOT/"SwiftPackage/Sources/AppleSiliconPhysics/DPOTTimeAggregator.swift").read_text()+
                       (ROOT/"Tools/check_dpot_temporal.swift").read_text())
        native = json.loads(subprocess.check_output(["swift",str(run),str(fixture)]))
    for case,answer,ref in zip(cases,native,refs,strict=True):
        errors = {}
        for key, expected in ref.items():
            actual = torch.tensor(answer[key],dtype=torch.float32).reshape_as(expected)
            torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-5)
            errors[key] = (actual-expected).abs().max().item()
        case["temporalMaxAbsoluteErrors"] = errors
    (args.out/"manifest.json").write_text(json.dumps(dict(upstream=REV,torch=str(torch.__version__),cases=cases,
        atol=2e-6,rtol=2e-5),indent=2)+"\n")


if __name__ == "__main__":
    main()
