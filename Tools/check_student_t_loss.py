"""Replay the draws from the original PhysicsNeMo t-EDM loss in Swift."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import subprocess
import tempfile
from unittest.mock import patch

import torch
from physicsnemo.experimental.metrics.diffusion import tEDMResidualLoss

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    torch.manual_seed(1494)
    clean = torch.randn(2, 2, 2, 3)
    coarse = torch.randn(2, 1, 2, 3)
    def regression(zero, low, **kwargs):
        return torch.cat((low*0.75, low*0.75 + 0.125), dim=1)
    controls, references = [], []
    for nu in [3, 10, 31]:
        for include in [False, True]:
            op = tEDMResidualLoss(regression, nu=nu, hr_mean_conditioning=include)
            level = torch.randn(2, 1, 1, 1)
            normal = torch.randn_like(clean)
            chi = op.chi_dist.sample((2,))
            ref = {}
            def denoise(noisy, condition, sigma, **kwargs):
                ref["condition"] = condition
                return noisy*0.25 + condition[:, :1]*0.5 + sigma*0.125
            with patch.object(torch,"randn",return_value=level), patch.object(torch,"randn_like",return_value=normal), patch.object(op.chi_dist,"sample",return_value=chi):
                ref["noise"], ref["sigma"], ref["weight"] = op.get_noise_params(clean)
                ref["loss"] = op(denoise,clean,coarse)
            controls.append(dict(clean=clean.flatten().tolist(),coarse=coarse.flatten().tolist(),nu=nu,
                includeMean=include,fieldNormal=normal.flatten().tolist(),levelNormal=level.flatten().tolist(),chiSquare=chi.tolist()))
            references.append(ref)
    with tempfile.TemporaryDirectory() as folder:
        temp = Path(folder)
        fixture = temp/"controls.json"
        fixture.write_text(json.dumps(controls))
        script = temp/"test.swift"
        src = ROOT/"SwiftPackage/Sources/AppleSiliconPhysics"
        names = ["DiffusionSolvers","DiffusionTimeGrid","DiffusionSampler","RandomPatching2D","StudentTResidualLoss"]
        script.write_text("".join((src/(n+".swift")).read_text() for n in names)+(ROOT/"Tools/check_student_t_loss.swift").read_text())
        results = json.loads(subprocess.check_output(["swift",str(script),str(fixture)]))
    rows = []
    for c, result, ref in zip(controls,results,references,strict=True):
        errors = {}
        for name,value in ref.items():
            candidate = torch.tensor(result[name])
            expected = value.flatten()
            torch.testing.assert_close(candidate,expected,atol=2e-6,rtol=2e-6)
            errors[name] = (candidate-expected).abs().max().item()
        rows.append(dict(nu=c["nu"],includeMean=c["includeMean"],max_abs=errors))
    args.receipt.write_text(json.dumps(dict(seed=1494,shape=list(clean.shape),torch=str(torch.__version__),
        source_sha256=hashlib.sha256(Path(inspect.getfile(tEDMResidualLoss)).read_bytes()).hexdigest(),
        atol=2e-6,rtol=2e-6,checks=rows),indent=2)+"\n")


if __name__ == "__main__":
    main()
