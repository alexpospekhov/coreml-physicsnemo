"""Compare Swift acquisition and a cross-process restart with NVIDIA's Moons example."""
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

ROOT = Path(__file__).resolve().parents[1]


class Learner(torch.nn.Module):
    device = "cpu"

    def forward(self, xy):
        return xy[:, 0] * 0.75 - xy[:, 1] * 0.5 + self.round * 0.125


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    example = args.upstream / "examples/active_learning/moons"
    sys.path.insert(0, str(example))
    from moon_data import MoonsDataset
    from moon_strategies import ClassifierUQQuery, DummyLabelStrategy

    torch.manual_seed(1494)
    initial = [4, 2, 17]
    data = MoonsDataset(total_samples=60, train_indices=torch.tensor(initial))
    model = Learner()
    driver = SimpleNamespace(learner=model, train_datapool=data)
    query, label = ClassifierUQQuery(max_samples=7), DummyLabelStrategy()
    query.attach(driver)
    label.attach(driver)
    dataset_id = hashlib.sha256(data.X_values.numpy().tobytes() + data.y_values.numpy().tobytes()).hexdigest()
    rounds = []
    for model.round in range(3):
        choices, labeled = Queue(), Queue()
        query.sample(choices)
        label.label(choices, labeled)
        ids = []
        while not labeled.empty():
            index = int(labeled.get())
            data.append(index)
            ids.append(index)
        rounds.append(ids)

    with tempfile.TemporaryDirectory() as folder:
        temp = Path(folder)
        fixture = temp / "fixture.json"
        fixture.write_text(json.dumps(dict(coordinates=data.X_values.tolist(), initial=initial, datasetID=dataset_id)))
        script = temp / "check.swift"
        script.write_text((ROOT / "SwiftPackage/Sources/AppleSiliconPhysics/ActiveLearningPool.swift").read_text() +
                          (ROOT / "Tools/check_active_pool.swift").read_text())
        checkpoint = temp / "checkpoint.json"
        def run(mode):
            return json.loads(subprocess.check_output(["swift", str(script), str(fixture), str(checkpoint), mode]))
        full = run("continuous")
        partial = run("interrupt")
        saved = json.loads(checkpoint.read_text())
        restarted = run("resume")
    if full != data.train_indices.tolist() or full != restarted or partial != initial + rounds[0][:2]:
        raise ValueError("Ordered training pool differs")
    if saved["pending"] != rounds[0][2:] or saved["training"] != partial or saved["round"] != 0:
        raise ValueError("Checkpoint did not retain the exact acquisition queue")
    args.receipt.write_text(json.dumps(dict(seed=1494, dataset_sha256=dataset_id, initial=initial,
        selected=rounds, checkpoint=saved, resumed_training_ids=restarted, total_samples=60,
        learner="fixed analytical logits changing with round", torch=str(torch.__version__),
        source_sha256={name: hashlib.sha256((example/name).read_bytes()).hexdigest()
                       for name in ["moon_data.py", "moon_strategies.py"]}), indent=2)+"\n")


if __name__ == "__main__":
    main()
