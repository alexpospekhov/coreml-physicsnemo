"""Compare Swift inference grids with the pinned upstream CPU implementations."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import subprocess
import tempfile

import torch
from physicsnemo.diffusion.noise_schedulers import (
    EDMNoiseScheduler, VENoiseScheduler, VPNoiseScheduler, IDDPMNoiseScheduler,
)

ROOT = Path(__file__).resolve().parents[1]
CASES = [
    (".edm()", EDMNoiseScheduler()),
    (".ve()", VENoiseScheduler()),
    (".vp()", VPNoiseScheduler()),
    (".iddpm()", IDDPMNoiseScheduler()),
    (".edm(minimum: 0.1, maximum: 2, rho: 3)", EDMNoiseScheduler(sigma_min=0.1, sigma_max=2, rho=3)),
    (".ve(minimum: 0.2, maximum: 5)", VENoiseScheduler(sigma_min=0.2, sigma_max=5)),
    (".vp(epsilon: 0.15, maximumTime: 0.8)", VPNoiseScheduler(epsilon_s=0.15, t_max=0.8)),
    (".iddpm(minimum: 0.1, maximum: 2, c1: 0.02, c2: 0.03, levels: 16)",
     IDDPMNoiseScheduler(sigma_min=0.1, sigma_max=2, C_1=0.02, C_2=0.03, M=16)),
]
STEPS = [2, 5, 18, 33]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    source = Path(inspect.getfile(EDMNoiseScheduler))
    original = args.upstream / "physicsnemo/diffusion/noise_schedulers" / source.name
    if original.read_bytes() != source.read_bytes():
        raise ValueError("Installed noise schedulers differ from the supplied source")
    implementation = ROOT / "SwiftPackage/Sources/AppleSiliconPhysics/DiffusionTimeGrid.swift"
    driver = """
let grids: [DiffusionTimeGrid] = [GRIDS]
let results = try grids.map { grid in try STEPS.map { try grid.times(steps: $0) } }
print(String(decoding: try JSONEncoder().encode(results), as: UTF8.self))
""".replace("GRIDS", ", ".join(case for case, _ in CASES)).replace("STEPS", str(STEPS))
    with tempfile.TemporaryDirectory() as directory:
        script = Path(directory) / "compare.swift"
        script.write_text(implementation.read_text() + driver)
        actual = json.loads(subprocess.check_output(["swift", str(script)]))
    results = []
    for (case, scheduler), outputs in zip(CASES, actual, strict=True):
        for steps, values in zip(STEPS, outputs, strict=True):
            reference = scheduler.timesteps(steps, dtype=torch.float32)
            candidate = torch.tensor(values, dtype=torch.float32)
            if candidate.shape != reference.shape or candidate[-1].item() != 0:
                raise ValueError((case, steps, "invalid grid"))
            torch.testing.assert_close(candidate, reference, rtol=2e-6, atol=1e-7)
            results.append(dict(grid=case, steps=steps, max_abs=(candidate-reference).abs().max().item()))
    report = dict(torch=str(torch.__version__), source_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
                  relative_tolerance=2e-6, absolute_tolerance=1e-7, results=results)
    args.receipt.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
