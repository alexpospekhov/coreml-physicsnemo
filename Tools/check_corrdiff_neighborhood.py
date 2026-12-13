"""Verify the compiled attention masks against the NATTEN 0.21.5 Flex mask function."""
import argparse
import ast
import functools
import hashlib
import json
from pathlib import Path
import re

from coremltools.libmilstoragepython import _BlobStorageReader
import numpy as np
import torch

from restore_corrdiff_attention import bands


def source_predicate(path):
    source = path.read_bytes()
    sha = hashlib.sha256(source).hexdigest()
    if sha != "e8bd5f7fa3060806841d7070c73f15d01dca7233193027bf618254e61ab776a5":
        raise ValueError("Expected NATTEN v0.21.5 flex.py")
    # Load the two pure Python functions without importing optional CUDA extensions.
    tree = ast.parse(source)
    names = {"idx2crd", "single_dim_tiling_mask"}
    functions = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name in names]
    env = dict(torch=torch, functools=functools, IntTensor=torch.Tensor, BoolTensor=torch.Tensor, na_dim=2)
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), env)
    return env["single_dim_tiling_mask"], sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compiled", type=Path)
    parser.add_argument("natten", type=Path)
    parser.add_argument("states", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    predicate, source_sha = source_predicate(args.natten / "src/natten/backends/flex.py")
    mil = (args.compiled / "model.mil").read_text()
    calls = re.findall(r" = scaled_dot_product_attention\(([^)]+)\)", mil)
    assert len(calls) == 512
    reader = _BlobStorageReader(str(args.compiled / "weights/weight.bin"))
    all_keys = torch.arange(128 * 128)[None, :]
    mask_shapes = [torch.tensor(128)] * 2
    band_count = 0
    for index, (qs, qe, ks, ke, _) in enumerate(bands()):
        names = {re.search(r"attn_mask = (\w+)", op)[1] for op in calls[index::32]}
        assert len(names) == 1
        name = names.pop()
        offset = re.search(rf" {name} = const\(\).*?offset = uint64\((\d+)\)", mil)[1]
        mask = reader.read_fp16_data(int(offset)).view(np.float16).reshape(qe-qs, ke-ks)
        for start in range(qs, qe, 32):
            indices = torch.arange(start, start+32)[:, None]
            expected = predicate(None, None, indices, all_keys, mask_shapes, (23, 23), (1, 1), (1, 1), (False, False))
            actual = mask[start-qs:start-qs+32]
            assert np.array_equal(np.where(expected[:, ks:ke].numpy(), 0, -np.inf), actual)
            assert not expected[:, :ks].any() and not expected[:, ke:].any()
        band_count += 1
    states = []
    for i in range(3):
        path = args.states / f"step-{i}.f32"
        values = np.fromfile(path, dtype="<f4")
        assert len(values) == 45*256*256 and np.isfinite(values).all()
        states.append(dict(step=i, count=values.size, minimum=float(values.min()), maximum=float(values.max()),
                           sha256=hashlib.sha256(values).hexdigest()))
    report = dict(natten_version="0.21.5", reference_source_sha256=source_sha, masked_attention_calls=len(calls),
                  bands_per_block=band_count, query_key_memberships_checked=128**4, mask_mismatches=0,
                  compiled_mil_sha256=hashlib.sha256(mil.encode()).hexdigest(), synthetic_swift_states=states)
    args.receipt.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
