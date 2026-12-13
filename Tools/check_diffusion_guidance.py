"""Compare native DPS scores and a Heun rollout to PhysicsNeMo autograd."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import subprocess
import tempfile

import torch
from physicsnemo.diffusion.guidance.dps_guidance import (
    DataConsistencyDPSGuidance, DPSScorePredictor, ModelConsistencyDPSGuidance,
)
from physicsnemo.diffusion.noise_schedulers import EDMNoiseScheduler
from physicsnemo.diffusion.samplers import sample

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    source = Path(inspect.getfile(DPSScorePredictor)).read_bytes()
    if source != (args.upstream / "physicsnemo/diffusion/guidance/dps_guidance.py").read_bytes():
        raise ValueError("Guidance source mismatch")
    x = (torch.arange(12).reshape(2, 6) - 5).float() / 8
    t = torch.tensor([0.25, 0.75])
    index = torch.arange(12).reshape(2, 6)
    data = DataConsistencyDPSGuidance(index % 3 != 1, (index % 4 - 2).float()/8,
                                      std_y=0.8, norm=1, retain_graph=True)
    model = ModelConsistencyDPSGuidance(lambda z: z[:, ::2] + 0.5*z[:, 1::2],
        torch.full((2, 3), 0.125), std_y=0.6, gamma=0.4, sigma_fn=lambda t: t, alpha_fn=lambda t: 1/(1+t))
    scheduler = EDMNoiseScheduler()
    def predictor(x, t):
        return x.tanh() + 0.25*t[:, None]
    scores = {}
    for name, terms in [("prior", []), ("mask", [data]), ("operator", [model]), ("combined", [data, model])]:
        score = DPSScorePredictor(predictor, scheduler.x0_to_score, terms)
        scores[name] = score(x, t)
    guided = DPSScorePredictor(predictor, scheduler.x0_to_score, [data, model])
    states = sample(scheduler.get_denoiser(score_predictor=guided), x, scheduler, 3,
                    time_steps=torch.tensor([1, 0.6, 0.2, 0]), time_eval=[0,1,2])
    scores.update({f"step_{i}": y for i, y in enumerate(states)})
    with tempfile.TemporaryDirectory() as directory:
        script = Path(directory) / "compare.swift"
        sources = ROOT / "SwiftPackage/Sources/AppleSiliconPhysics"
        files = [sources / (name+".swift") for name in ["DiffusionTimeGrid", "DiffusionSolvers", "DiffusionSampler", "DiffusionGuidance"]]
        script.write_text("".join(p.read_text() for p in files + [ROOT/"Tools/check_diffusion_guidance.swift"]))
        native = json.loads(subprocess.check_output(["swift", str(script)]))
    errors = {}
    for name, expected in scores.items():
        actual = torch.tensor(native[name])
        expected = expected.detach().flatten()
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)
        errors[name] = (actual-expected).abs().max().item()
    args.receipt.write_text(json.dumps(dict(shape=list(x.shape), times=t.tolist(), torch=str(torch.__version__),
        source_sha256=hashlib.sha256(source).hexdigest(), atol=2e-6, rtol=2e-6,
        maximum_absolute_errors=errors), indent=2)+"\n")


if __name__ == "__main__":
    main()
