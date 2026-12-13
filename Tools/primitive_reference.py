"""Independent deterministic PyTorch controls for v2.0 backend selection."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

DEST = Path(__file__).resolve().parents[1] / "Fixtures" / "Primitives"


def tensor(t):
    return {"shape": list(t.shape), "values": t.detach().reshape(-1).tolist()}


def controls(dtype):
    x = torch.tensor([-.5, .25, 1.25, -.75], dtype=dtype, requires_grad=True)
    w = torch.tensor([[.5, -.25], [1., .75]], dtype=dtype)
    edge_src = torch.tensor([0, 1, 2, 2, 3])
    edge_dst = torch.tensor([1, 1, 3, 1, 0])
    dst = torch.tensor([0, 2, 2, 1])
    dense = x.reshape(2, 2) @ w + torch.tensor([.25, -.5], dtype=dtype)
    spectrum = torch.fft.rfft(x)
    reduced = torch.zeros_like(x).scatter_add(0, dst, x)
    msgs = x[edge_src] - x[edge_dst]
    aggregated = torch.zeros_like(x).scatter_add(0, edge_dst, msgs)
    derivative = torch.autograd.grad(x.pow(3).sum(), x, create_graph=True)[0]
    outputs = dict(dense=dense, rfft=torch.view_as_real(spectrum),
                   repeated_index_sum=reduced, neighbor_aggregation=aggregated,
                   first_derivative=derivative)
    records = {}
    for name,y in outputs.items():
        loss = y.sum() if name == "first_derivative" else y.square().sum()
        dx = torch.autograd.grad(loss, x, retain_graph=True)[0]
        records[name] = {"output": tensor(y), "loss": tensor(loss), "inputGradient":tensor(dx)}
    return {"input":tensor(x), "weights":tensor(w), "destinations":dst.tolist(),
            "edgeSources":edge_src.tolist(), "edgeDestinations":edge_dst.tolist(), "cases":records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if torch.__version__ != "2.10.0":
        raise ValueError("Use the pinned PyTorch 2.10.0 reference")
    data = controls(torch.float32)
    double = controls(torch.float64)
    atol, rtol = 2e-6, 2e-5
    for name,record in data["cases"].items():
        for key,v in record.items():
            torch.testing.assert_close(torch.tensor(v["values"]), torch.tensor(double["cases"][name][key]["values"]), atol=atol, rtol=rtol)
    data.update(dtype="float32", source="torch 2.10.0 cpu", atol=atol, rtol=rtol)
    payload = (json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    DEST.mkdir(exist_ok=True,parents=True)
    target=DEST/"reference.json"
    if args.check:
        if target.read_bytes()!=payload: raise ValueError("Primitive reference mismatch")
    else:
        target.write_bytes(payload)
    print(hashlib.sha256(payload).hexdigest(),len(data["cases"]),"primitive controls")


if __name__=="__main__":
    main()
