"""Match CorrDiff QKV matrices and inspect the attention domain in the compiled MIL."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile

from coremltools.libmilstoragepython import _BlobStorageReader
import numpy as np
import torch
from torch.nn.functional import scaled_dot_product_attention


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("compiled", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    with zipfile.ZipFile(args.checkpoint) as archive:
        description = json.loads(archive.read("args.json"))
        wrapped = description["__name__"] == "EDMPreconditioner"
        dit = description["__physicsnemo.Module__.model.model"] if wrapped else description
        if dit["__name__"] != "DiT": raise ValueError("Expected a DiT checkpoint")
        config = dit["__args__"]
        version = json.loads(archive.read("metadata.json"))["physicsnemo_version"]
        with archive.open("model.pt") as stream:
            state = torch.load(stream, map_location="cpu", weights_only=True)
    graph = (args.compiled / "model.mil").read_text()
    binary = args.compiled / "weights/weight.bin"
    reader = _BlobStorageReader(str(binary))
    heads = config["num_heads"]
    height, width = [dim // config["patch_size"] for dim in config["input_size"]]
    tokens = height * width
    dim = config["hidden_size"] // heads
    calls = [line for line in graph.splitlines() if " = scaled_dot_product_attention(" in line]
    expected_shape = f"tensor<fp16, [1, {heads}, {tokens}, {dim}]>"
    if len(calls) != config["depth"] or not all(expected_shape in line and "mask =" not in line for line in calls):
        raise ValueError("Graph changed: inspect attention domains before interpreting this diagnostic")
    matrices = []
    for i in range(config["depth"]):
        key = ("model.model." if wrapped else "") + f"blocks.{i}.attention.qkv.weight"
        name = ("edm_" if wrapped else "") + key.replace(".", "_") + "_to_fp16"
        declaration = next(line for line in graph.splitlines() if f" {name} = const()" in line)
        offset = int(re.search(r"offset = uint64\((\d+)\)", declaration)[1])
        expected = state[key].half().numpy().ravel()
        stored = np.asarray(reader.read_fp16_data(offset)).view(np.float16)
        matrices.append(dict(key=key, values=expected.size, mismatch_count=int(np.count_nonzero(stored != expected))))
    # A corner impulse lies outside the centre query's neighborhood.
    query = torch.zeros(1, 1, 1, dim)
    keys = torch.zeros(1, 1, tokens, dim)
    values = torch.zeros_like(keys)
    values[0, 0, 0, 0] = 1
    full = scaled_dot_product_attention(query, keys, values).flatten()[0]
    k = config["attn_kwargs"]["attn_kernel"]
    row, col = height // 2 - k // 2, width // 2 - k // 2
    ids = torch.arange(tokens).reshape(height, width)[row:row+k, col:col+k].flatten()
    local = scaled_dot_product_attention(query, keys[:, :, ids], values[:, :, ids]).flatten()[0]
    report = dict(checkpoint_sha256=sha(args.checkpoint), checkpoint_physicsnemo=version, compiled_weights_sha256=sha(binary),
                  source_attention=config["attention_backend"], neighborhood_width=k, neighbors=k*k,
                  global_tokens=tokens, unmasked_global_attention_calls=len(calls), qkv_matrices=matrices,
                  center_query_corner_impulse=dict(local=float(local), global_attention=float(full)),
                  scope="Operator-domain counterexample; physical forecast error is unmeasured.")
    args.receipt.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
