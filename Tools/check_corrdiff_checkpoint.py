"""Compare native CorrDiff states against the checkpoint loaded by upstream PhysicsNeMo."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np
import physicsnemo
import torch
import torch.nn.functional as F
from physicsnemo.nn.module import dit_layers

from check_corrdiff_neighborhood import source_predicate


def attention_kernel(natten, device, grid=(128,128), kernel=23):
    # Compute token membership with the publisher's predicate. Tiles reduce peak memory.
    predicate, _ = source_predicate(natten / "src/natten/backends/flex.py")
    height,width = grid
    tile = 8
    tokens = torch.arange(height * width).reshape(height, width)
    dimensions = (torch.tensor(height), torch.tensor(width))
    queries, keys, masks = [], [], []
    for y in range(0, height, tile):
        for x in range(0, width, tile):
            query = tokens[y:y+tile, x:x+tile].flatten()
            span = tile + kernel - 1
            top = min(max(y - kernel//2, 0), height-span)
            left = min(max(x - kernel//2, 0), width-span)
            key = tokens[top:top+span, left:left+span].flatten()
            mask = predicate(None, None, query[:, None], key[None, :], dimensions, (kernel, kernel),
                             (1, 1), (1, 1), (False, False))
            assert torch.all(mask.sum(-1) == kernel**2)
            queries.append(query)
            keys.append(key)
            masks.append(mask)
    queries, keys, masks = (torch.stack(x).to(device) for x in (queries, keys, masks))
    restore = queries.flatten().argsort()

    def na2d(q, k, v, kernel_size):
        assert kernel_size == kernel and tuple(q.shape[:3]) == (1, height, width)
        heads, dim = q.shape[-2:]
        q, k, v = [a.reshape(-1, heads, dim) for a in (q, k, v)]
        outputs = []
        for i in range(0, len(queries), 8):
            qi, ki = queries[i:i+8], keys[i:i+8]
            result = F.scaled_dot_product_attention(q[qi].transpose(1, 2), k[ki].transpose(1, 2),
                v[ki].transpose(1, 2), attn_mask=masks[i:i+8, None])
            outputs.append(result.transpose(1, 2).reshape(-1, heads, dim))
        return torch.cat(outputs)[restore].reshape(1, height, width, heads, dim)
    return na2d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "checkpoint", "natten", "corrected", "legacy", "receipt"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--channel-csv", type=Path, help="Export per-channel error sums for the article")
    args = parser.parse_args()
    revision = subprocess.check_output(["git", "-C", args.source, "rev-parse", "HEAD"], text=True).strip()
    if revision != "a078229716ce39d9d9273b23d54b073d3adb925e" or not Path(physicsnemo.__file__).is_relative_to(args.source.resolve()):
        raise ValueError("Set PYTHONPATH to the PhysicsNeMo v2.2.0 source checkout")
    with args.checkpoint.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if sha != "ee6fcd02b438f99dc7a4caea32e287060b2c3bac1410c15e51621429b0a44e1d":
        raise ValueError("Unexpected source checkpoint")
    torch.set_num_threads(3)
    model = physicsnemo.Module.from_checkpoint(str(args.checkpoint)).eval().to("mps")
    kernel = attention_kernel(args.natten, "mps")
    shape = (1, 45, 256, 256)
    state = ((torch.arange(np.prod(shape)).reshape(shape) % 257 - 128).float() / 256).to("mps")
    cond = ((torch.arange(59*256*256).reshape(1,59,256,256) % 127 - 63).float() / 128).to("mps")
    steps = []
    channels = []
    with torch.inference_mode(), patch.object(dit_layers, "_na2d_func", kernel):
        for i, (now, nxt) in enumerate([(1.0, 0.5), (0.5, 0.25), (0.25, 0.0)]):
            prediction = model(state, torch.tensor([now], device="mps"), condition=cond)
            state = state + (nxt-now) * ((state-prediction)/now)
            reference = state.cpu().numpy()
            metrics = {}
            for name, directory in [("corrected", args.corrected), ("legacy", args.legacy)]:
                candidate = np.fromfile(directory / f"step-{i}.f32", "<f4").reshape(shape)
                delta = candidate - reference
                if not np.isfinite(delta).all():
                    raise ValueError("Nonfinite checkpoint comparison")
                if args.channel_csv:
                    for channel, (diff, target) in enumerate(zip(delta[0], reference[0], strict=True)):
                        diff = diff.astype(np.float64)
                        target = target.astype(np.float64)
                        channels.append((i+1, name, channel, diff.size, np.abs(diff).sum(),
                                         (diff*diff).sum(), (target*target).sum(), np.abs(diff).max()))
                metrics[name] = dict(mae=float(np.abs(delta).mean(dtype=np.float64)), max_abs=float(np.abs(delta).max()),
                                     relative_l2=float(np.linalg.norm(delta)/np.linalg.norm(reference)))
            steps.append(dict(step=i, sigma=now, next_sigma=nxt, elements=reference.size, metrics=metrics))
            print(steps[-1], flush=True)
    if args.channel_csv:
        with args.channel_csv.open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("step", "export", "channel", "sites", "sum_abs_error", "sum_sq_error",
                             "sum_sq_reference", "max_abs_error"))
            writer.writerows(channels)
    args.receipt.write_text(json.dumps(dict(source_revision=revision, checkpoint_sha256=sha,
        parameters=sum(p.numel() for p in model.parameters()), torch=str(torch.__version__), reference="FP32 MPS; original model with NATTEN mask and PyTorch SDPA",
        inputs="synthetic fields in Tools/check_corrdiff_sampling.swift", states=steps), indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
