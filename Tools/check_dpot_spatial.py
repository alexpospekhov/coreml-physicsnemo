"""Compare complete native spatial mixing with NVIDIA 2D/3D DPOT layers."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import subprocess
import tempfile

import torch
from physicsnemo.models.dpot.dpot import DPOT2DLayer
from physicsnemo.models.dpot.dpot3d import AFNO3DLayer

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipt",type=Path)
    args = p.parse_args()
    inputs, refs = [], []
    activations = ["gelu","tanh","sigmoid","relu","leaky_relu","softplus","elu","silu"]
    for dim, layer in [(2,DPOT2DLayer),(3,AFNO3DLayer)]:
        for i, act in enumerate(activations):
            torch.manual_seed(1493+i+dim)
            shape = [[8,16],[7,5],[3,12],[6,3]][i%4]
            if dim == 3: shape.append([4,3,7,2][i%4])
            modes, depth_modes = [99,2,4,1][i%4], 2
            options = dict(channel_first=False,width=6,num_blocks=2,hidden_size_factor=2,activation=act,modes=modes)
            if dim == 3: options["temporal_modes"] = depth_modes
            net = layer(**options)
            x = torch.randn(2,*shape,6)
            # Signed weights and biases exercise both activation branches.
            with torch.no_grad():
                for v in net.parameters(): v.uniform_(-0.6,0.6)
            x.requires_grad_()
            output = net(x)
            probe = torch.randn_like(output)/output.numel()**0.5
            (output*probe).sum().backward()
            refs.append(dict(output=output.detach().flatten(), input=x.grad.flatten(),
                             **{k:v.grad.flatten() for k,v in net.named_parameters()}))
            inputs.append(dict(shape=shape,x=x.detach().flatten().tolist(),probe=probe.flatten().tolist(),blocks=2,blockSize=3,hidden=6,
                               modes=modes,depthModes=depth_modes,activation=act,
                               **{k:v.detach().flatten().tolist() for k,v in net.named_parameters()}))
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        data = temp/"cases.json"
        data.write_text(json.dumps(inputs))
        run = temp/"run.swift"
        run.write_text((ROOT/"SwiftPackage/Sources/AppleSiliconPhysics/DPOTSpatialMixer.swift").read_text()+
                       (ROOT/"Tools/check_dpot_spatial.swift").read_text())
        results = json.loads(subprocess.check_output(["swift","-O",str(run),str(data)]))
    rows = []
    for c,ref,y in zip(inputs,refs,results,strict=True):
        errors = {}
        for name,expected in ref.items():
            actual = torch.tensor(y[name],dtype=torch.float32)
            torch.testing.assert_close(actual,expected,atol=3e-6,rtol=2e-5)
            errors[name] = (actual-expected).abs().max().item()
        rows.append(dict(shape=c["shape"],activation=c["activation"],modes=c["modes"],depthModes=c["depthModes"],
                         max_abs=errors.pop("output"),gradients=errors))
    args.receipt.write_text(json.dumps(dict(torch=str(torch.__version__),atol=3e-6,rtol=2e-5,
        source_sha256={cls.__name__:hashlib.sha256(Path(inspect.getfile(cls)).read_bytes()).hexdigest()
                       for cls in [DPOT2DLayer,AFNO3DLayer]},checks=rows),indent=2)+"\n")


if __name__ == "__main__":
    main()
