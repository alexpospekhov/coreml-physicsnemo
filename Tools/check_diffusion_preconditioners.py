"""Check native affine wrappers, including their model arguments, against PhysicsNeMo."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import subprocess
import tempfile

import torch
from physicsnemo.diffusion.preconditioners.preconditioners import (
    EDMPreconditioner, VEPreconditioner, VPPreconditioner, IDDPMPreconditioner,
)

ROOT = Path(__file__).resolve().parents[1]


class Probe(torch.nn.Module):
    def forward(self, x, noise, condition):
        self.inputs = x.flatten()
        self.labels = noise.flatten()
        return x * 0.25 + noise.reshape(-1, 1, 1) * 0.001 + condition


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    source = Path(inspect.getfile(EDMPreconditioner))
    pinned = args.upstream / "physicsnemo/diffusion/preconditioners" / source.name
    if source.read_bytes() != pinned.read_bytes():
        raise ValueError("Upstream source differs from the installed implementation")
    probe = Probe()
    cases = [
        (".edm()", EDMPreconditioner(probe)),
        (".edm(sigmaData: [0.25, 0.6, 1.2])", EDMPreconditioner(probe, sigma_data=[0.25, 0.6, 1.2])),
        (".vp()", VPPreconditioner(probe)),
        (".ve", VEPreconditioner(probe)),
        (".iddpm()", IDDPMPreconditioner(probe)),
        (".iddpm(c1: 0.025, c2: 0.1, levels: 16)", IDDPMPreconditioner(probe, C_1=0.025, C_2=0.1, M=16)),
    ]
    swift_dir = ROOT / "SwiftPackage/Sources/AppleSiliconPhysics"
    driver = """
let families: [DiffusionPreconditioner.Family] = [FAMILIES]
let times: [Float] = [0.0125, 0.18, 0.45, 0.96]
let x = (0..<60).map { Float($0 - 31) / 13 }
var results = [[[Float]]]()
for family in families {
    var item = [[Float]]()
    let output = try DiffusionPreconditioner(family).predict(state: x, channels: 3, times: times) { input, labels in
        item = [input, labels]
        return input.indices.map { input[$0] * 0.25 + labels[$0 / 15] * 0.001 + Float($0 % 7) / 11 }
    }
    results.append(item + [output])
}
print(String(decoding: try JSONEncoder().encode(results), as: UTF8.self))
""".replace("FAMILIES", ", ".join(name for name, _ in cases))
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "verify.swift"
        path.write_text((swift_dir / "DiffusionTimeGrid.swift").read_text()
                        + (swift_dir / "DiffusionPreconditioner.swift").read_text() + driver)
        outputs = json.loads(subprocess.check_output(["swift", str(path)]))
    index = torch.arange(60).reshape(4, 3, 5)
    x = (index - 31).float() / 13
    condition = (index % 7).float() / 11
    times = torch.tensor([0.0125, 0.18, 0.45, 0.96])
    checks = []
    for (name, wrapper), tensors in zip(cases, outputs, strict=True):
        y = wrapper(x, times, condition=condition)
        errors = {}
        for key, ref, actual in zip(("input", "labels", "output"), (probe.inputs, probe.labels, y.flatten()), tensors, strict=True):
            candidate = torch.tensor(actual, dtype=torch.float32)
            diff = candidate - ref
            torch.testing.assert_close(candidate, ref.float(), atol=2e-6, rtol=2e-6)
            errors[key] = diff.abs().max().item()
        checks.append(dict(family=name, maximum_absolute_error=errors))
    report = dict(shape=list(x.shape), times=times.tolist(), torch=str(torch.__version__),
                  source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), atol=2e-6, rtol=2e-6, checks=checks)
    args.receipt.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
