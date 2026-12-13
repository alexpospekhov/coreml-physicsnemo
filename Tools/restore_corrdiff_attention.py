"""Restore the checkpoint's fixed noncausal neighborhood in a separate Core ML package."""
import argparse
import hashlib
from pathlib import Path

import coremltools as ct
from coremltools.converters.mil.frontend.milproto.load import load
from coremltools.converters.mil.mil import Builder as mb
import numpy as np


def bands(height=128, width=128, kernel=23, rows=4):
    """Return contiguous query/key bands and their query-specific additive attention masks."""
    for first in range(0, height, rows):
        last = min(first + rows, height)
        queries = np.arange(first * width, last * width)
        top = np.clip(queries // width - kernel // 2, 0, height - kernel)
        left = np.clip(queries % width - kernel // 2, 0, width - kernel)
        key_start = int(top.min()) * width
        key_end = int(top.max() + kernel) * width
        keys = np.arange(key_start, key_end)
        dy = keys[None, :] // width - top[:, None]
        dx = keys[None, :] % width - left[:, None]
        keep = (dy >= 0) & (dy < kernel) & (dx >= 0) & (dx < kernel)
        if not np.all(keep.sum(axis=1) == kernel**2):
            raise ValueError("Invalid neighborhood")
        mask = np.where(keep, np.float16(0), np.float16(-np.inf))
        yield first * width, last * width, key_start, key_end, mask


def restore(source, target):
    if target.exists():
        raise FileExistsError(target)
    weights = source / "Data/com.apple.CoreML/weights"
    with (weights / "weight.bin").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != "25fe7bda6c3d7907ecce2bba0e819f1f3a1ac784dfe3a41e7537234f3ad8fd2a":
            raise ValueError("Unexpected CorrDiff weights")
    spec = ct.utils.load_spec(str(source))
    program = load(spec, spec.specificationVersion, str(weights))
    block = program.functions["main"]
    attention = [op for op in block.operations if op.op_type == "scaled_dot_product_attention"]
    if len(attention) != 16 or any(op.attn_mask is not None or tuple(op.query.shape) != (1, 12, 16384, 64) for op in attention):
        raise ValueError("Unexpected source graph")
    plan = []
    masks = {}
    with block:
        for qs, qe, ks, ke, values in bands():
            digest = hashlib.sha256(values).digest()
            if digest not in masks:
                masks[digest] = mb.const(val=values, before_op=attention[0])
            plan.append((qs, qe, ks, ke, masks[digest]))
        for op in attention:
            outputs = []
            def slice_tokens(x, start, end):
                return mb.slice_by_index(x=x, begin=[0, 0, start, 0], end=[1, 12, end, 64], before_op=op)
            for qs, qe, ks, ke, mask in plan:
                outputs.append(mb.scaled_dot_product_attention(query=slice_tokens(op.query, qs, qe),
                    key=slice_tokens(op.key, ks, ke), value=slice_tokens(op.value, ks, ke),
                    attn_mask=mask, before_op=op))
            combined = mb.concat(values=outputs, axis=2, before_op=op)
            block.replace_uses_of_var_after_op(op, op.outputs[0], combined)
            block.remove_ops([op])
    result = ct.convert(program, source="milinternal", convert_to="mlprogram",
                        minimum_deployment_target=ct.target.macOS15, pass_pipeline=ct.PassPipeline(["common::dedup_op_and_var_names"]),
                        skip_model_load=True)
    output_spec = result.get_spec()
    output_spec.description.CopyFrom(spec.description)
    output_spec.description.metadata.license = "OpenMDW-1.1 (NVIDIA model materials)"
    output_spec.description.metadata.shortDescription += " (restored 23x23 neighborhood attention)"
    ct.models.MLModel(output_spec, weights_dir=result.weights_dir, skip_model_load=True).save(str(target))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    restore(args.source, args.target)
