"""Create/check the v2.0 reference using the original NVIDIA FullyConnected."""
import argparse
import base64
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
from physicsnemo.models.mlp import FullyConnected

ROOT = Path(__file__).resolve().parents[1]
SEED = 1488
CONFIG = dict(in_features=4, out_features=2, num_layers=2, layer_size=8, activation_fn="silu")
ADAM = dict(lr=0.001, betas=(0.9, 0.999), eps=1e-8, foreach=False, fused=False)
# Absolute floor near zero and relative bound elsewhere. Frozen before Swift execution.
TOLERANCES = {
    "prediction": (1e-6, 1e-5), "loss": (1e-6, 1e-5), "parameter": (1e-6, 1e-5),
    "gradient": (2e-7, 2e-5), "exp_avg": (2e-8, 2e-5), "exp_avg_sq": (2e-10, 4e-5),
}


def encode(value):
    value = value.detach()
    return {"shape": list(value.shape), "dtype": str(value.dtype).removeprefix("torch."),
            "values": value.reshape(-1).tolist()}


def bytes64(tensor):
    return base64.b64encode(tensor.numpy().tobytes()).decode("ascii")


def factory(dtype):
    net = FullyConnected(**CONFIG).to(device="cpu", dtype=dtype)
    return net, torch.optim.Adam(net.parameters(), **ADAM)


def checkpoint(net, opt):
    return {
        "parameters": {n: encode(v) for n, v in net.named_parameters()},
        "buffers": {n: encode(v) for n, v in net.named_buffers()},
        "adam": {n: {k: encode(t) for k, t in opt.state.get(v, {}).items()}
                 for n, v in net.named_parameters()},
        "torch_rng_uint8_base64": bytes64(torch.get_rng_state()),
    }


def step(net, opt, features, target):
    x = features.detach().clone().requires_grad_(True)
    opt.zero_grad(set_to_none=True)
    y = net(x)
    loss = torch.nn.functional.mse_loss(y, target, reduction="mean")
    loss.backward()
    receipt = {"prediction": encode(y), "loss": encode(loss), "input_gradient": encode(x.grad),
               "parameter_gradients": {n: encode(t.grad) for n, t in net.named_parameters()}}
    opt.step()
    receipt["after"] = checkpoint(net, opt)
    return receipt


def resume(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    net, opt = factory(torch.float32)
    net.load_state_dict(saved["net"], strict=True)
    opt.load_state_dict(saved["opt"])
    torch.set_rng_state(saved["rng"])
    return step(net, opt, saved["x"], saved["target"])


def compare_double(fp32, fp64):
    def compare(a, b, kind):
        assert a["shape"] == b["shape"],kind
        a = torch.tensor(a["values"], dtype=torch.float64)
        b = torch.tensor(b["values"], dtype=torch.float64)
        atol, rtol = TOLERANCES[kind]
        torch.testing.assert_close(a, b, atol=atol, rtol=rtol)
    for key, kind in (("prediction","prediction"), ("loss","loss"), ("input_gradient","gradient")):
        compare(fp32[key], fp64[key], kind)
    for name in fp32["parameter_gradients"]:
        compare(fp32["parameter_gradients"][name], fp64["parameter_gradients"][name], "gradient")
        compare(fp32["after"]["parameters"][name], fp64["after"]["parameters"][name], "parameter")
        for moment in ("exp_avg", "exp_avg_sq"):
            compare(fp32["after"]["adam"][name][moment], fp64["after"]["adam"][name][moment], moment)
        assert fp32["after"]["adam"][name]["step"] == fp64["after"]["adam"][name]["step"]


def generate(tmp):
    torch.manual_seed(SEED)
    net, opt = factory(torch.float32)
    x = torch.randn(8, 4)
    target = torch.randn(8, 2)
    initial = checkpoint(net, opt)
    initial_state = {n: v.clone() for n, v in net.state_dict().items()}
    first = step(net, opt, x, target)
    saved = tmp/"after-first.pt"
    torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), rng=torch.get_rng_state(),
                    x=x, target=target), saved)
    continuous = step(net, opt, x, target)
    child_receipt = tmp/"resumed.json"
    subprocess.run([sys.executable, __file__, "--resume", saved, "--output", child_receipt],check=True)
    second = json.loads(child_receipt.read_text())
    if second != continuous:
        raise ValueError("Fresh-process resume differs from uninterrupted execution")
    # Evaluate an independent precision control from the exact same FP32 initialization.
    double, double_opt = factory(torch.float64)
    double.load_state_dict(initial_state)
    for expected in (first, second):
        compare_double(expected, step(double, double_opt, x.double(), target.double()))
    return dict(schemaVersion=1, upstreamCommit="7e08f49f0af9af547f5834abbdcb7c486e2a4f32",
                physicsnemo="2.1.1",torch=torch.__version__,device="cpu",seed=SEED,
                architecture=CONFIG,optimizer={"type":"Adam",**ADAM},loss="MSE over all elements",
                inputs=encode(x),targets=encode(target),initial=initial,first=first,resumedSecond=second,
                tolerances={k:dict(atol=a,rtol=r) for k,(a,r) in TOLERANCES.items()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume",type=Path,help=argparse.SUPPRESS)
    parser.add_argument("--output",type=Path,default=ROOT/"Fixtures/FullyConnected")
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    if importlib.metadata.version("nvidia-physicsnemo") != "2.1.1" or torch.__version__ != "2.10.0":
        raise ValueError("Reference requires PhysicsNeMo 2.1.1 and PyTorch 2.10.0")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.resume:
        args.output.write_text(json.dumps(resume(args.resume),allow_nan=False))
        return
    with tempfile.TemporaryDirectory() as directory:
        data=generate(Path(directory))
    payload=(json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()
    digest=hashlib.sha256(payload).hexdigest()
    manifest=dict(referenceSHA256=digest,generatorSHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  resumedEqualsContinuous=True, fp64ControlWithinTolerances=True)
    files={"reference.json":payload,"manifest.json":(json.dumps(manifest,indent=2)+"\n").encode()}
    for name,blob in files.items():
        if args.check:
            if (args.output/name).read_bytes()!=blob:
                raise ValueError("Fixture mismatch: "+name)
        else:
            args.output.mkdir(parents=True,exist_ok=True)
            (args.output/name).write_bytes(blob)
    print("FullyConnected reference",digest,"fresh-process resume and FP64 control passed")


if __name__=="__main__":
    main()
