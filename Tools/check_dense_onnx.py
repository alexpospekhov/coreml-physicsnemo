"""Compare actual Swift-generated checkpoints, NVIDIA ONNX export and CPU execution."""
import argparse
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import subprocess

import onnx
import torch
from physicsnemo.deploy.onnx.utils import run_onnx_inference

from export_dense_onnx import export, restore

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("client", type=Path)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    args.workspace.mkdir(parents=True, exist_ok=False)
    client = args.client.resolve()
    rows = []
    for activation in ["silu", "relu", "tanh", "identity"]:
        work = args.workspace / activation
        work.mkdir()
        cfg = dict(model=dict(inputFeatures=4,outputFeatures=2,width=8,hiddenLayers=3,
                              activation=activation,skipConnections=True),
                   optimizer=dict(learningRate=0.001,beta1=0.9,beta2=0.999,epsilon=1e-8),seed=1496)
        def put(name, obj):
            (work/name).write_text(json.dumps(obj))
        def call(*params):
            subprocess.run([client,*params],cwd=work,check=True)
        put("config",cfg)
        call("init","config","initial")
        x = torch.arange(20).reshape(5,4).float()/12-1
        def tensor(value):
            return dict(dtype="float32",shape=list(value.shape),values=value.flatten().tolist())
        put("batch",dict(input=tensor(x),target=tensor(x[:,0:2]*0.25)))
        call("step","initial","batch","trained","training-receipt")
        checkpoint = json.loads((work/"trained").read_text())
        graph = export(checkpoint,5)
        (work/"model.onnx").write_bytes(graph)
        restored = restore(checkpoint)
        errors = []
        for i, features in enumerate([x, -x+0.125]):
            put("features",tensor(features))
            call("predict","trained","features",f"swift-{i}")
            native = torch.tensor(json.loads((work/f"swift-{i}").read_text())["values"]).reshape(5,2)
            ref = restored(features).detach()
            output, = run_onnx_inference(str(work/"model.onnx"),features,device="cpu")
            for backend, candidate in [("swift",native),("onnxruntime",output)]:
                torch.testing.assert_close(candidate,ref,atol=1e-6,rtol=1e-5)
                errors.append(dict(input=i,backend=backend,max_abs=(candidate-ref).abs().max().item()))
        model = onnx.load_from_string(graph)
        rows.append(dict(activation=activation,step=checkpoint["step"],opset=model.opset_import[0].version,
                         checkpoint_sha256=hashlib.sha256((work/"trained").read_bytes()).hexdigest(),
                         graph_sha256=hashlib.sha256(graph).hexdigest(),errors=errors))
    versions = {name:metadata.version(name) for name in ("torch","onnx","onnxruntime","onnxscript","onnx_ir","flatbuffers")}
    args.receipt.write_text(json.dumps(dict(versions=versions,batch=5,seed=1496,checks=rows),indent=2)+"\n")


if __name__ == "__main__":
    main()
