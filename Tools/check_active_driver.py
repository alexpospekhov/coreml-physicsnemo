"""Run a bounded binary classifier SGD control with four cross-process checkpoint boundaries."""
import argparse
import hashlib
import json
from pathlib import Path
from queue import Queue
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import torch
from torch.nn.functional import binary_cross_entropy_with_logits

ROOT = Path(__file__).resolve().parents[1]


class Binary(torch.nn.Linear):
    device = "cpu"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.upstream / "examples/active_learning/moons"))
    from moon_data import MoonsDataset
    from moon_strategies import ClassifierUQQuery, DummyLabelStrategy

    torch.manual_seed(1494)
    data = MoonsDataset(total_samples=60, train_indices=torch.tensor([4, 2, 17]))
    model = Binary(2, 1)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[0.75, -0.5]]))
        model.bias.fill_(0.125)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.8)
    query, label = ClassifierUQQuery(7), DummyLabelStrategy()
    for strategy in (query, label):
        strategy.attach(SimpleNamespace(learner=model, train_datapool=data))
    measured = []
    for _ in range(3):
        ids = data.train_indices
        for _ in range(2):
            opt.zero_grad()
            loss = binary_cross_entropy_with_logits(model(data.X_values[ids]).flatten(), data.y_values[ids])
            loss.backward()
            opt.step()
        measured.append(((model(data.X_values[ids]).flatten() >= 0) == data.y_values[ids]).float().mean().item())
        choices, labels = Queue(), Queue()
        query.sample(choices)
        label.label(choices, labels)
        while not labels.empty():
            data.append(int(labels.get()))
    weights = torch.cat([p.detach().flatten() for p in model.parameters()])
    velocity = torch.cat([opt.state[p]["momentum_buffer"].flatten() for p in model.parameters()])
    dataset = hashlib.sha256(data.X_values.numpy().tobytes()+data.y_values.numpy().tobytes()).hexdigest()
    with tempfile.TemporaryDirectory() as directory:
        temp = Path(directory)
        fixture = temp / "fixture.json"
        fixture.write_text(json.dumps(dict(xy=data.X_values.tolist(), labels=data.y_values.tolist(), datasetID=dataset)))
        sources = ROOT / "SwiftPackage/Sources/AppleSiliconPhysics"
        script = temp / "driver.swift"
        script.write_text("".join(p.read_text() for p in [sources/"ActiveLearningPool.swift",
                          sources/"ActiveLearningDriver.swift", ROOT/"Tools/check_active_driver.swift"]))
        def run(mode, count):
            checkpoint = temp / "state.json"
            subprocess.run(["swift", str(script), str(fixture), str(checkpoint), mode, str(count)], check=True)
            return json.loads(checkpoint.read_text())
        full = run("fresh", 100)
        boundaries = []
        for count in [1, 2, 3, 5]:
            stopped = run("fresh", count)
            if run("resume", 100) != full:
                raise ValueError("Restart diverged")
            boundaries.append(dict(phase=stopped["phase"], updates=stopped["payload"]["updates"],
                                   pending=stopped["pool"].get("pending")))
    state = full["payload"]
    if full["pool"]["training"] != data.train_indices.tolist() or full["pool"]["round"] != 3 or state["updates"] != 6:
        raise ValueError("Acquisitions or phase counts differ")
    torch.testing.assert_close(torch.tensor(state["measured"]), torch.tensor(measured), atol=0, rtol=0)
    errors = {}
    for key, expected in [("weights", weights), ("velocity", velocity)]:
        value = torch.tensor(state[key])
        torch.testing.assert_close(value, expected, atol=2e-7, rtol=0)
        errors[key] = (value-expected).abs().max().item()
    args.receipt.write_text(json.dumps(dict(dataset_sha256=dataset, torch=str(torch.__version__), steps=6,
        final=full, restart_boundaries=boundaries, max_absolute_error=errors), indent=2)+"\n")


if __name__ == "__main__":
    main()
