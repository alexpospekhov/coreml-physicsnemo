"""Export an inference graph from a native DenseCheckpoint using PhysicsNeMo 2.1.1."""
import argparse
import json
from pathlib import Path

import onnx
import torch
from physicsnemo.deploy.onnx.utils import export_to_onnx_stream
from physicsnemo.models.mlp import FullyConnected


def restore(checkpoint):
    if checkpoint["schemaVersion"] != 1:
        raise ValueError("Expected Swift dense checkpoint schema 1")
    cfg = checkpoint["model"]
    model = FullyConnected(in_features=cfg["inputFeatures"], out_features=cfg["outputFeatures"],
                           layer_size=cfg["width"], num_layers=cfg["hiddenLayers"],
                           activation_fn=cfg["activation"], skip_connections=cfg["skipConnections"]).eval()
    state = {}
    for name, item in checkpoint["parameters"].items():
        if item["dtype"] != "float32":
            raise ValueError(f"Expected FP32 parameter {name}")
        value = torch.tensor(item["values"], dtype=torch.float32).reshape(item["shape"])
        if not value.isfinite().all():
            raise ValueError(f"Nonfinite parameter {name}")
        state[name] = value
    model.load_state_dict(state, strict=True)
    return model


def export(checkpoint, batch):
    if batch < 1:
        raise ValueError("Export batch must be positive")
    model = restore(checkpoint)
    example = torch.zeros(batch, checkpoint["model"]["inputFeatures"])
    graph = export_to_onnx_stream(model, example)
    onnx.checker.check_model(onnx.load_from_string(graph), full_check=True)
    return graph


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch", required=True, type=int)
    args = parser.parse_args()
    graph = export(json.loads(args.checkpoint.read_text()), args.batch)
    with args.output.open("xb") as stream:
        stream.write(graph)
