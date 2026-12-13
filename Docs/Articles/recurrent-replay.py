"""Replay the disclosed Seq2SeqRNN gate on the CPU with original PhysicsNeMo 2.1.1."""
import json
from pathlib import Path

import numpy as np
import torch
from physicsnemo.models.rnn import Seq2SeqRNN


def run():
    torch.set_num_threads(1)
    with np.load(Path(__file__).with_name("recurrent-replay.npz"), allow_pickle=False) as fixture:
        cfg = json.loads(fixture["config"].item())
        inputs = torch.from_numpy(fixture["input"])
        probe = torch.from_numpy(fixture["cotangent"])
        state = {key[2:]: torch.from_numpy(fixture[key]) for key in fixture.files if key.startswith("p/")}
    gradients = []
    for dtype in (torch.float32, torch.float64):
        model = Seq2SeqRNN(**cfg).eval()
        model.load_state_dict(state, strict=True)
        model.to(dtype=dtype)
        observed = []
        def observe(module, args):
            observed.append(float(args[0][1, 6, 2, 1, 0].detach()))
        hook = model.rnn_layer.activation_fn.register_forward_pre_hook(observe)
        try:
            (model(inputs.to(dtype)) * probe.to(dtype)).sum().backward()
        finally:
            hook.remove()
        gradients.append({k: p.grad.detach().double() for k, p in model.named_parameters() if p.grad is not None})
        print(f"{dtype}, sixth candidate preactivation: {observed[5]:.12g}")
    difference = max(float((gradients[0][k] - gradients[1][k]).abs().max()) for k in gradients[0])
    print(f"Maximum FP32 vs. FP64 PyTorch parameter-gradient difference: {difference:.12g}")


if __name__ == "__main__":
    run()
