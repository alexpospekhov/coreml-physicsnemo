"""Run the upstream EDM sampler with the same compiled denoiser as the Swift consumer."""
import argparse
import hashlib
import json
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
from physicsnemo.diffusion.noise_schedulers import EDMNoiseScheduler
from physicsnemo.diffusion.samplers import sample


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compiled_model", type=Path)
    parser.add_argument("swift_outputs", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    shape = (1, 45, 256, 256)
    x = (torch.arange(np.prod(shape)).reshape(shape) % 257 - 128).float() / 256
    context = (np.arange(59 * 256 * 256).reshape(1, 59, 256, 256) % 127 - 63).astype(np.float32) / 128
    model = ct.models.CompiledMLModel(str(args.compiled_model.resolve()), compute_units=ct.ComputeUnit.CPU_AND_GPU)

    def predict(state, time):
        result = model.predict(dict(noisy_latent_fields=state.numpy(), sigma_noise_level=time.numpy(),
                                    atmospheric_condition_inputs=context))
        return torch.from_numpy(result["denoised_physical_fields"].astype(np.float32))

    scheduler = EDMNoiseScheduler()
    times = torch.tensor([1, 0.5, 0.25, 0])
    states = sample(scheduler.get_denoiser(x0_predictor=predict), x, scheduler, 3, solver="euler",
                    time_steps=times, time_eval=[0, 1, 2])
    results = []
    for i, reference in enumerate(states):
        path = args.swift_outputs / f"step-{i}.f32"
        native = torch.from_numpy(np.fromfile(path, dtype="<f4").reshape(shape))
        torch.testing.assert_close(native, reference, rtol=1e-5, atol=1e-6, equal_nan=False)
        results.append(dict(step=i, values=native.numel(), max_absolute_error=(native-reference).abs().max().item(),
                            range=[native.min().item(), native.max().item()], native_sha256=digest(path)))
    report = dict(denoiser=args.compiled_model.name, weights_sha256=digest(args.compiled_model / "weights/weight.bin"),
                  mil_sha256=digest(args.compiled_model / "model.mil"), torch=str(torch.__version__),
                  coremltools=str(ct.__version__), backend="CPU_AND_GPU", times=times.tolist(),
                  initial_and_condition="deterministic synthetic fields", comparison="shared Core ML denoiser, independent samplers",
                  absolute_tolerance=1e-6, relative_tolerance=1e-5, results=results)
    args.receipt.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
