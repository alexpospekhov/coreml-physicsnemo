"""Export trained StormCast v1 (StormCastUNet & EDMPrecond) checkpoints to Core AI .aimodel and verify via Swift."""
import argparse
import hashlib
import io
import json
import math
import subprocess
import tarfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from physicsnemo.models.diffusion_unets import StormCastUNet
from physicsnemo.diffusion.preconditioners import EDMPrecond
from coreai_torch import TorchConverter, get_decomp_table


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def lower_var_correction(ep):
    for node in list(ep.graph.nodes):
        if node.target != torch.ops.aten.var.correction:
            continue
        correction = node.kwargs.get("correction", 1)
        data, axes = node.args
        with ep.graph.inserting_before(node):
            mean = ep.graph.call_function(torch.ops.aten.mean.dim, (data, axes, True))
            diff = ep.graph.call_function(torch.ops.aten.sub.Tensor, (data, mean))
            square = ep.graph.call_function(torch.ops.aten.mul.Tensor, (diff, diff))
            count = math.prod(data.meta["val"].shape[i] for i in axes)
            if correction >= count:
                raise ValueError("Undefined corrected variance")
            total = ep.graph.call_function(
                torch.ops.aten.sum.dim_IntList, (square, axes, node.kwargs.get("keepdim", False))
            )
            variance = ep.graph.call_function(torch.ops.aten.mul.Tensor, (total, 1.0 / (count - correction)))
            total.meta.update(node.meta)
            for new, val in [
                (mean, data.meta["val"].mean(axes, keepdim=True)),
                (diff, data.meta["val"]),
                (square, data.meta["val"]),
                (variance, node.meta["val"]),
            ]:
                new.meta.update(node.meta)
                new.meta["val"] = val
        node.replace_all_uses_with(variance)
        ep.graph.erase_node(node)
    ep.graph.lint()
    ep.graph_module.recompile()
    return ep


def load_model(kind: str, ckpt: Path):
    with tarfile.open(ckpt, "r:*") as t:
        cfg = json.load(t.extractfile("args.json"))["__args__"]
        sd = torch.load(io.BytesIO(t.extractfile("model.pt").read()), map_location="cpu", weights_only=True)
    if kind == "unet":
        m = StormCastUNet(**cfg).eval()
        m.load_state_dict(sd, strict=True)
    else:
        m = EDMPrecond(**cfg).eval()
        res = m.load_state_dict(sd, strict=False)
        if set(res.missing_keys) - {"sigma_data"} or res.unexpected_keys:
            raise ValueError(f"Unexpected state mismatch: {res}")
    return m, cfg


class UNetWrapper(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x)


class EDMWrapper(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, state, condition, sigma):
        return self.net(state, sigma, condition=condition)


def make_field(shape, offset):
    _, c, h, w = shape
    y, x = np.ogrid[:h, :w]
    arr = np.empty(shape, dtype=np.float32)
    for i in range(c):
        arr[0, i] = ((5 * y + 3 * x + 7 * i + offset) % 257 - 128) / 256.0
    return torch.from_numpy(arr)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["unet", "edm"])
    p.add_argument("mode", choices=["export", "check"])
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--client", type=Path)
    a = p.parse_args()
    torch.set_num_threads(4)

    asset = a.out / ("StormCast-v1-UNet.aimodel" if a.kind == "unet" else "StormCast-v1-EDM.aimodel")
    m, cfg = load_model(a.kind, a.checkpoint)
    h, w = cfg["img_resolution"]
    c_out = cfg["img_out_channels"]

    if a.mode == "export":
        a.out.mkdir(parents=True, exist_ok=True)
        if a.kind == "unet":
            wrapper = UNetWrapper(m).eval()
            inputs = (torch.zeros(1, cfg["img_in_channels"], h, w),)
            in_names, out_names = ["weather"], ["estimate"]
        else:
            c_cond = cfg["img_channels"] - c_out
            wrapper = EDMWrapper(m).eval()
            inputs = (torch.zeros(1, c_out, h, w), torch.zeros(1, c_cond, h, w), torch.tensor([0.5]))
            in_names, out_names = ["state", "condition", "sigma"], ["denoised"]
        with torch.no_grad():
            ep = torch.export.export(wrapper, inputs).run_decompositions(get_decomp_table())
            ep = lower_var_correction(ep)
            TorchConverter().add_exported_program(
                ep, input_names=in_names, output_names=out_names
            ).to_coreai().save_asset(asset)
        with (a.out / "inspect.json").open("w") as f:
            subprocess.run(["xcrun", "coreai-build", "inspect", asset, "--ops", "--json"], stdout=f, check=True)
        print("EXPORTED:", asset, flush=True)
        return

    if a.client is None:
        p.error("check requires --client")

    in_dir = a.out / "swift-in"
    out_dir = a.out / "swift-out"
    in_dir.mkdir(exist_ok=True)
    out_dir.mkdir(exist_ok=True)

    if a.kind == "unet":
        x = make_field((1, cfg["img_in_channels"], h, w), 13)
        tensors = {"weather": x.numpy().astype("<f4")}
        out_key = "estimate"
        with torch.inference_mode():
            gold = m.to("mps")(x.to("mps")).cpu().numpy()
    else:
        c_cond = cfg["img_channels"] - c_out
        st = make_field((1, c_out, h, w), 17)
        cond = make_field((1, c_cond, h, w), 23)
        sg = torch.tensor([0.5], dtype=torch.float32)
        tensors = {
            "state": st.numpy().astype("<f4"),
            "condition": cond.numpy().astype("<f4"),
            "sigma": sg.numpy().astype("<f4"),
        }
        out_key = "denoised"
        with torch.inference_mode():
            gold = m.to("mps")(st.to("mps"), sg.to("mps"), condition=cond.to("mps")).cpu().numpy()

    n_params = sum(p.numel() for p in m.parameters())
    del m

    in_hashes = {}
    for name, arr in tensors.items():
        fpath = in_dir / f"{name}.bin"
        arr.tofile(fpath)
        in_hashes[name] = sha(fpath)

    res_json = json.loads(subprocess.check_output([str(a.client.resolve()), str(asset), str(in_dir), str(out_dir)]))
    pred = np.fromfile(out_dir / f"{out_key}.bin", dtype="<f4").reshape(gold.shape)
    if not np.isfinite(pred).all():
        raise ValueError("Nonfinite StormCast v1 output")

    diff = pred.astype("d") - gold.astype("d")
    case = dict(
        kind=a.kind,
        shape=list(gold.shape),
        sigma=(None if a.kind == "unet" else 0.5),
        synthetic_normalized=True,
        input_sha256=in_hashes,
        output_sha256=sha(out_dir / f"{out_key}.bin"),
        swift_timing_ms=dict(load_ms=res_json["load_ms"], run_ms=res_json["run_ms"]),
        mae=float(np.abs(diff).mean()),
        max_abs=float(np.abs(diff).max()),
        relative_l2=float(np.linalg.norm(diff) / max(np.linalg.norm(gold.astype("d")), 1e-12)),
    )
    safe_cfg = {k: ("Infinity" if v == float("inf") else v) for k, v in cfg.items()}
    report = dict(
        kind=a.kind,
        checkpoint_sha256=sha(a.checkpoint),
        client_sha256=sha(a.client),
        parameters=n_params,
        config=safe_cfg,
        asset_files={str(f.relative_to(asset)): sha(f) for f in sorted(asset.rglob("*")) if f.is_file()},
        signature=json.loads((a.out / "inspect.json").read_text())["summary"]["functions"],
        cases=[case],
    )
    (a.out / "receipt.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(case, indent=2))


if __name__ == "__main__":
    main()
