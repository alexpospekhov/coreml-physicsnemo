"""Generate CPU reference trajectories from NVIDIA PhysicsNeMo v2.1.1."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
from unittest.mock import patch

import physicsnemo
import torch
from physicsnemo.diffusion.noise_schedulers import EDMNoiseScheduler
from physicsnemo.diffusion.samplers import sample
from physicsnemo.diffusion.samplers.solvers import EulerSolver


def derivative(x, t):
    return torch.tanh(x) * 0.25 + t.reshape(-1, 1, 1) * 0.125


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("upstream", type=Path)
    args = parser.parse_args()
    sources = {}
    for symbol in (EDMNoiseScheduler, sample, EulerSolver):
        path = Path(inspect.getfile(symbol))
        relative = Path("physicsnemo") / path.relative_to(Path(physicsnemo.__file__).parent)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != hashlib.sha256((args.upstream / relative).read_bytes()).hexdigest():
            raise ValueError(f"Upstream source mismatch for {relative}")
        sources[str(relative)] = digest

    seed = 1494
    generator = torch.Generator().manual_seed(seed)
    initial = torch.randn((3, 2, 3), generator=generator)
    steps = 5
    noise = [torch.randn(initial.shape, generator=generator) for _ in range(steps)]
    config = dict(sigma_min=0.1, sigma_max=2.0, rho=3.0)
    scheduler = EDMNoiseScheduler(**config)
    cases = {}
    for name in ("euler", "heun", "edm_stochastic_euler", "edm_stochastic_heun"):
        stochastic = "stochastic" in name
        options = {}
        if stochastic:
            options.update(num_steps=steps, S_churn=2.5, S_min=0.2, S_max=1.5, S_noise=0.85)
        if "heun" in name:
            options["alpha"] = 0.75
        with patch.object(torch, "randn_like", side_effect=noise) as draw:
            states = sample(derivative, initial, scheduler, steps, solver=name,
                            solver_options=options, time_eval=list(range(steps)))
        if draw.call_count != (steps if stochastic else 0):
            raise ValueError(f"Unexpected number of random draws for {name}")
        cases[name] = dict(options=options, states=[x.tolist() for x in states],
                           final_mean=states[-1].mean(0).tolist(),
                           final_population_variance=states[-1].var(0, unbiased=False).tolist())
    result = dict(physicsnemo=str(physicsnemo.__version__), torch=str(torch.__version__),
                  source_sha256=sources, dtype="float32", seed=seed, scheduler=config,
                  times=scheduler.timesteps(steps).tolist(), initial=initial.tolist(),
                  noise=[x.tolist() for x in noise], cases=cases)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
