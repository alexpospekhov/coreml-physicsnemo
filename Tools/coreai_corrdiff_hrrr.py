"""Export and verify NVIDIA CorrDiff ERA5->HRRR DiT checkpoints in Swift Core AI.

Supports both `corrdiff-era5-hrrr.mdlus` and `corrdiff-era5-hrrr-distil.mdlus`
(and any PhysicsNeMo 2.2 DiT checkpoint using `natten2d_rope` with head_dim=64).

Subcommands are strictly separated into `export`, `swift`, and `verify` so
PyTorch and Swift Core AI memory peaks never overlap on 48 GB Apple Silicon Macs.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
import zipfile

import numpy as np
import torch
import torch.nn.functional as F
from physicsnemo.models.dit.dit import DiT
from physicsnemo.nn.module import dit_layers
from coreai_torch import TorchConverter, get_decomp_table

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from check_corrdiff_neighborhood import source_predicate
from coreai_local_attention import make_kernel, call_kernel
from stormcast_modulation import separate_modulation


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_checkpoint(path: Path, tile_size: int | None = None):
    with zipfile.ZipFile(path) as z:
        doc = json.loads(z.read("args.json"))
        cfg = dict(doc["__args__"])
        if cfg.get("layernorm_backend") == "apex":
            cfg["layernorm_backend"] = "torch"
        if isinstance(cfg.get("attn_kwargs"), dict) and cfg["attn_kwargs"].get("norm_layer") == "apex":
            cfg["attn_kwargs"] = dict(cfg["attn_kwargs"], norm_layer="torch")
        native_size = list(cfg["input_size"])
        if tile_size is not None:
            cfg["input_size"] = [tile_size, tile_size]
        net = DiT(**cfg).eval()
        with z.open("model.pt") as f:
            sd = torch.load(f, weights_only=True, map_location="cpu")
        net.load_state_dict(sd, strict=True)
    return net, cfg, doc, native_size


class MetalDiTGraph(torch.nn.Module):
    def __init__(self, model, kernel_op, attn_kernel: int):
        super().__init__()
        self.model = model
        self.kernel_op = kernel_op
        self.attn_kernel = attn_kernel

    def local(self, q, k, v, kernel_size, **kwargs):
        assert kernel_size == self.attn_kernel, f"Expected kernel {self.attn_kernel}, got {kernel_size}"
        return call_kernel(self.kernel_op, q, k, v)

    def forward(self, x, t, condition):
        return self.model(x, t, condition=condition)


def make_inputs(in_dir: Path, cfg: dict):
    in_dir.mkdir(parents=True, exist_ok=True)
    h, w = cfg["input_size"]
    c_in = cfg["in_channels"]
    cond_dim = cfg["condition_dim"]

    x_path = in_dir / "x.bin"
    if not x_path.exists():
        arr = np.memmap(x_path, mode="w+", dtype="<f4", shape=(1, c_in, h, w))
        y, x = np.ogrid[:h, :w]
        for i in range(c_in):
            arr[0, i] = ((5 * y + 3 * x + 7 * i + 17) % 257 - 128) / 256.0
        arr.flush()
        del arr

    t_path = in_dir / "t.bin"
    if not t_path.exists():
        np.array([0.5], dtype="<f4").tofile(t_path)

    c_path = in_dir / "condition.bin"
    if not c_path.exists():
        cond = np.array([[((i % 2) * 1.0) for i in range(cond_dim)]], dtype="<f4")
        cond.tofile(c_path)

    return x_path, t_path, c_path


def streaming_attention_kernel(natten: Path, device: str, grid: tuple[int, int], kernel: int):
    """Memory-lean exact NATTEN 2D reference using publisher predicate, row-strip tiled."""
    predicate, _ = source_predicate(natten / "src/natten/backends/flex.py")
    height, width = grid
    tile = 8
    span = tile + kernel - 1
    tokens = torch.arange(height * width).reshape(height, width)
    dimensions = (torch.tensor(height), torch.tensor(width))

    # Build strip-wise (per y-row of tiles) to keep masks small & fast on MPS
    strips = []
    for y in range(0, height, tile):
        qs, ks, ms = [], [], []
        top = min(max(y - kernel // 2, 0), height - span)
        for x in range(0, width, tile):
            query = tokens[y:y + tile, x:x + tile].flatten()
            left = min(max(x - kernel // 2, 0), width - span)
            key = tokens[top:top + span, left:left + span].flatten()
            mask = predicate(
                None, None, query[:, None], key[None, :], dimensions,
                (kernel, kernel), (1, 1), (1, 1), (False, False),
            )
            assert torch.all(mask.sum(-1) == kernel ** 2)
            qs.append(query)
            ks.append(key)
            ms.append(mask)
        strips.append((y, torch.stack(qs).to(device), torch.stack(ks).to(device), torch.stack(ms).to(device)))

    def na2d(q, k, v, kernel_size, **kwargs):
        assert kernel_size == kernel and tuple(q.shape[:3]) == (1, height, width)
        heads, dim = q.shape[-2:]
        q_flat = q.reshape(-1, heads, dim)
        k_flat = k.reshape(-1, heads, dim)
        v_flat = v.reshape(-1, heads, dim)
        out = torch.empty((1, height, width, heads, dim), dtype=q.dtype, device=q.device)
        batch_tiles = 8
        for y, q_strip, k_strip, m_strip in strips:
            n_x = q_strip.shape[0]
            for i in range(0, n_x, batch_tiles):
                qi = q_strip[i:i + batch_tiles]
                ki = k_strip[i:i + batch_tiles]
                mi = m_strip[i:i + batch_tiles, None]
                res = F.scaled_dot_product_attention(
                    q_flat[qi].transpose(1, 2),
                    k_flat[ki].transpose(1, 2),
                    v_flat[ki].transpose(1, 2),
                    attn_mask=mi,
                )
                # res: (B_tiles, heads, tile*tile, dim) -> (B_tiles, tile, tile, heads, dim)
                res = res.permute(0, 2, 1, 3).reshape(-1, tile, tile, heads, dim)
                for bi in range(res.shape[0]):
                    x0 = (i + bi) * tile
                    out[0, y:y + tile, x0:x0 + tile] = res[bi]
        return out

    return na2d


def asset_name_for(checkpoint: Path) -> str:
    stem = checkpoint.stem
    if "distil" in stem:
        return "CorrDiff-ERA5-HRRR-Distil.aimodel"
    return "CorrDiff-ERA5-HRRR.aimodel"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["export", "swift", "verify"])
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--natten", type=Path)
    p.add_argument("--client", type=Path)
    p.add_argument("--tile-size", type=int, default=256, help="Spatial tile size (multiple of patch_size; default 256 for 48 GB unified memory safety)")
    args = p.parse_args()
    torch.set_num_threads(2)

    asset = args.out / asset_name_for(args.checkpoint)

    if args.mode == "export":
        net, cfg, _, native_size = load_checkpoint(args.checkpoint, tile_size=args.tile_size)
        h, w = cfg["input_size"]
        ps = cfg["patch_size"]
        grid = (h // ps, w // ps)
        attn_kernel = int(cfg["attn_kwargs"]["attn_kernel"])
        separate_modulation(net)

        def fake_ref(q, k, v, ks):
            return torch.empty_like(q)

        op = make_kernel(*grid, cfg["num_heads"], attn_kernel, fake_ref)
        graph = MetalDiTGraph(net, op, attn_kernel).eval()
        conv = TorchConverter()
        conv.register_custom_kernels([op])

        args.out.mkdir(parents=True, exist_ok=True)
        zero = torch.zeros(1, 1, 1, 1)
        x_in = zero.expand(1, cfg["in_channels"], h, w)
        t_in = torch.tensor([0.5], dtype=torch.float32)
        c_in = torch.zeros(1, cfg["condition_dim"], dtype=torch.float32)

        with torch.no_grad(), patch.object(dit_layers, "_na2d_func", graph.local):
            ep = torch.export.export(graph, (x_in, t_in, c_in)).run_decompositions(get_decomp_table())
            conv.add_exported_program(
                ep,
                input_names=["x", "t", "condition"],
                output_names=["y"],
            ).to_coreai().save_asset(asset)

        with (args.out / "inspect.json").open("w") as f:
            subprocess.run(["xcrun", "coreai-build", "inspect", asset, "--ops", "--json"], stdout=f, check=True)
        print(f"EXPORTED: {asset} (tile={h}x{w}, native={native_size})", flush=True)
        return

    if args.mode == "swift":
        if args.client is None:
            p.error("swift requires --client")
        with zipfile.ZipFile(args.checkpoint) as z:
            cfg = dict(json.loads(z.read("args.json"))["__args__"])
        if args.tile_size is not None:
            cfg["input_size"] = [args.tile_size, args.tile_size]
        in_dir = args.out / "swift-in"
        out_dir = args.out / "swift-out"
        out_dir.mkdir(parents=True, exist_ok=True)
        make_inputs(in_dir, cfg)
        res = subprocess.run(
            [str(args.client.resolve()), str(asset), str(in_dir), str(out_dir)],
            capture_output=True, text=True, check=True,
        )
        timing = json.loads(res.stdout.strip().splitlines()[-1])
        (args.out / "swift-timing.json").write_text(json.dumps(timing, indent=2) + "\n")
        print("SWIFT OK:", json.dumps(timing), flush=True)
        return

    if args.mode == "verify":
        if args.natten is None or args.client is None:
            p.error("verify requires --natten and --client")
        net, cfg, _, native_size = load_checkpoint(args.checkpoint, tile_size=args.tile_size)
        params = sum(p.numel() for p in net.parameters())
        h, w = cfg["input_size"]
        ps = cfg["patch_size"]
        grid = (h // ps, w // ps)
        attn_kernel = int(cfg["attn_kwargs"]["attn_kernel"])

        in_dir = args.out / "swift-in"
        out_dir = args.out / "swift-out"
        x_path, t_path, c_path = make_inputs(in_dir, cfg)
        swift_y_path = out_dir / "y.bin"
        timing = json.loads((args.out / "swift-timing.json").read_text())

        x_np = np.memmap(x_path, mode="r", dtype="<f4", shape=(1, cfg["in_channels"], h, w))
        t_np = np.fromfile(t_path, dtype="<f4").reshape(1)
        c_np = np.fromfile(c_path, dtype="<f4").reshape(1, cfg["condition_dim"])

        kernel_fn = streaming_attention_kernel(args.natten, "mps", grid=grid, kernel=attn_kernel)
        net = net.to("mps")
        with torch.inference_mode(), patch.object(dit_layers, "_na2d_func", kernel_fn):
            x_t = torch.from_numpy(np.array(x_np)).to("mps")
            t_t = torch.from_numpy(t_np.copy()).to("mps")
            c_t = torch.from_numpy(c_np.copy()).to("mps")
            gold = net(x_t, t_t, condition=c_t).cpu().numpy()
        del net, x_t, t_t, c_t, kernel_fn
        torch.mps.empty_cache()
        gc.collect()

        ref_path = args.out / "pytorch-reference.npy"
        np.save(ref_path, gold)

        swift_y = np.memmap(swift_y_path, mode="r", dtype="<f4", shape=gold.shape)
        channels = []
        sq = 0.0
        en = 0.0
        for c in range(cfg["out_channels"]):
            ref_c = gold[0, c].astype(np.float64)
            dx = swift_y[0, c].astype(np.float64) - ref_c
            if not np.isfinite(dx).all():
                raise ValueError(f"Nonfinite output in channel {c}")
            channels.append(dict(mae=float(np.abs(dx).mean()), max_abs=float(np.abs(dx).max())))
            sq += float((dx * dx).sum())
            en += float((ref_c * ref_c).sum())

        mae = float(np.mean([r["mae"] for r in channels]))
        max_abs = max(r["max_abs"] for r in channels)
        rel_l2 = float(np.sqrt(sq / max(en, 1e-12)))

        report = dict(
            checkpoint_sha256=sha(args.checkpoint),
            client_sha256=sha(args.client),
            config=cfg,
            native_input_size=native_size,
            exported_tile_size=[h, w],
            parameters=params,
            reference_sha256=sha(ref_path),
            asset_files={str(f.relative_to(asset)): sha(f) for f in sorted(asset.rglob("*")) if f.is_file()},
            cases=[dict(
                shape=list(gold.shape),
                t=float(t_np[0]),
                condition=c_np.tolist(),
                synthetic_normalized=True,
                tiled_inference_control=True,
                native_input_size=native_size,
                input_sha256=dict(x=sha(x_path), t=sha(t_path), condition=sha(c_path)),
                output_sha256=sha(swift_y_path),
                swift_timing_ms=timing,
                mae=mae,
                max_abs=max_abs,
                relative_l2=rel_l2,
                per_channel=channels,
            )],
        )
        (args.out / "receipt.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps(dict(mae=mae, max_abs=max_abs, relative_l2=rel_l2, swift_timing_ms=timing), indent=2), flush=True)


if __name__ == "__main__":
    main()
