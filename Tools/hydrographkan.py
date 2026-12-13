"""Compare the native MeshGraphKAN against NVIDIA's initialized Muncie flood example."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from physicsnemo.datapipes.gnn.hydrographnet_dataset import HydroGraphDataset
from physicsnemo.models.meshgraphnet import MeshGraphKAN
from hydrographkan_data import TAIL_SHA, URL


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def next_input(nodes, delta, rollout, step):
    forcing = torch.stack([rollout["inflow"][step], rollout["precipitation"][step]]).reshape(1, 2)
    return torch.cat([nodes[:, :10], forcing.expand(nodes.size(0), 2),
                      nodes[:, 13:14], nodes[:, 13:14] + delta[:, :1],
                      nodes[:, 15:16], nodes[:, 15:16] + delta[:, 1:2]], dim=1)


def run(root, client, receipt):
    torch.manual_seed(1493)
    torch.set_num_threads(1)
    data = root / "muncie"
    dataset = HydroGraphDataset(data_dir=data, n_time_steps=2, hydrograph_ids_file="selected.txt",
                                split="test", rollout_length=3)
    model = MeshGraphKAN(16, 3, 2).eval()
    archive, state = root / "seeded-model.mdlus", root / "seeded-model.safetensors"
    if not archive.exists():
        model.save(str(archive))
    if not state.exists():
        converter = Path(__file__).with_name("meshgraph_reference.py")
        subprocess.run([sys.executable, converter, "convert", archive, digest(archive), state], check=True)
    weights = load_file(state)
    named = dict(model.named_parameters())
    if weights.keys() != named.keys() or any(not torch.equal(v, named[k]) for k, v in weights.items()):
        raise ValueError("Converted state must match every original seeded parameter")
    train = set((data / "train.txt").read_text().split())
    atol, rtol = 2e-5, 2e-4
    rows = []
    with torch.inference_mode(), tempfile.TemporaryDirectory(dir=root) as temp:
        work = Path(temp)
        for index, event in enumerate(dataset.hydrograph_ids):
            graph, rollout = dataset[index]
            a, b = graph.x, graph.x
            steps = []
            for i in range(3):
                py_delta = model(a, graph.edge_attr, graph)
                inp, out = work / "input.safetensors", work / "output.npy"
                save_file(dict(nodes=b.contiguous(), edges=graph.edge_attr.contiguous(),
                               edge_index=graph.edge_index.int().contiguous()), str(inp))
                subprocess.run([client, "predict", state, inp, out, "gpu"], check=True)
                native_delta = torch.from_numpy(np.load(out, allow_pickle=False))
                torch.testing.assert_close(native_delta, py_delta, atol=atol, rtol=rtol)
                a, b = next_input(a, py_delta, rollout, i), next_input(b, native_delta, rollout, i)
                torch.testing.assert_close(b, a, atol=atol, rtol=rtol)
                steps.append(dict(step=i+1, swiftInputSHA256=digest(inp),
                                  deltaMaxAbs=float((native_delta - py_delta).abs().max()),
                                  depthMaxAbs=float((a[:, 13] - b[:, 13]).abs().max()),
                                  volumeMaxAbs=float((a[:, 15] - b[:, 15]).abs().max())))
            rows.append(dict(event=event, publisherTrainMember=event in train,
                             nodes=graph.num_nodes, directedEdges=graph.num_edges, steps=steps))
    report = dict(source=URL, archiveDirectorySHA256=TAIL_SHA, sourceFiles={
        path.name:digest(path) for path in sorted(data.iterdir()) if path.is_file()},
        candidate="MeshGraphKAN(16, 3, 2), default 15 rounds, width 128, 5 harmonics",
        weights="initialized with torch.manual_seed(1493)", torch=torch.__version__,
        upstream="7e08f49f0af9af547f5834abbdcb7c486e2a4f32", mdlusSHA256=digest(archive),
        swiftWeightsSHA256=digest(state), clientSHA256=digest(client), strictStateEqual=True,
        units="normalized depth and volume, comparing the two implementations", atol=atol, rtol=rtol,
        cases=rows)
    with receipt.open("x") as dest:
        json.dump(report, dest, indent=2, allow_nan=False)
        dest.write("\n")
    print([(r["event"], r["nodes"], r["directedEdges"]) for r in rows])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "client", "receipt"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    run(args.root.resolve(), args.client.resolve(), args.receipt)
