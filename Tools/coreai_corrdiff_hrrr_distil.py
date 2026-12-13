"""Export and verify NVIDIA CorrDiff ERA5->HRRR Distilled (Parallel Decoding Distillation) in Swift Core AI.

Implements the exact upstream `_CorrDiffEra5HrrrDistilled` 2-NFE rollout (two 32-interval
blocks over the 64-node shifted time grid) using our fused Metal 4 neighborhood attention
kernel and separated adaptive-modulation projections.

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
import torch.nn as nn
from physicsnemo.models.dit.dit import DiT
from physicsnemo.nn.module import dit_layers
from coreai_torch import TorchConverter, get_decomp_table

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from coreai_corrdiff_hrrr import streaming_attention_kernel
from coreai_local_attention import make_kernel, call_kernel
from stormcast_modulation import separate_modulation


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class CorrDiffEra5HrrrDistilled(nn.Module):
    """Exact upstream Earth2Studio Parallel Decoding Distillation wrapper."""

    def __init__(
        self,
        dit_args: dict,
        n_grid: int = 64,
        shift: float = 32.0,
        t_max: float = 1.0,
        x0v_clip: float = 0.05,
        time_scale: float = 999.0,
    ) -> None:
        super().__init__()
        self.dit = DiT(**dit_args)
        base_head = self.dit.detokenizer.proj_layer.output_projection
        self.heads = nn.ModuleList(
            [nn.Linear(base_head.in_features, base_head.out_features) for _ in range(n_grid)]
        )
        self.n_grid = int(n_grid)
        self.shift = float(shift)
        self.t_max = float(t_max)
        self.x0v_clip = float(x0v_clip)
        self.time_scale = float(time_scale)
        u = torch.linspace(1.0, 0.0, n_grid + 1, dtype=torch.float64)
        t = shift * u / (1.0 + (shift - 1.0) * u)
        t[0] = min(float(t[0]), t_max)
        self.register_buffer("grid", t.float(), persistent=False)

    def features(self, x: torch.Tensor, t: torch.Tensor, cond_concat: torch.Tensor, cond_vec: torch.Tensor) -> torch.Tensor:
        dit = self.dit
        x_in = torch.cat([x, cond_concat], dim=1)
        tt = t.float() * self.time_scale
        h = dit.tokenizer(x_in)
        c = dit.conditioning_embedder(tt, condition=cond_vec)
        block_attn_kwargs = dict(dit.attn_kwargs_forward)
        if dit._is_rope:
            rope_cos, rope_sin = dit.rope(None)
            block_attn_kwargs["rope_cos"] = rope_cos
            block_attn_kwargs["rope_sin"] = rope_sin
        for block in dit.blocks:
            h = block(h, c, p_dropout=None, attn_kwargs=block_attn_kwargs)
        proj = dit.detokenizer.proj_layer
        shift_, scale_ = proj.adaptive_modulation(c).chunk(2, dim=1)
        return proj.modulation(proj.proj_layer_norm(h), scale_, shift_)

    def _unpatchify(self, y: torch.Tensor) -> torch.Tensor:
        d = self.dit.detokenizer
        hp, wp = d.input_size[0] // d.patch_size[0], d.input_size[1] // d.patch_size[1]
        y = y.reshape(y.shape[0], hp, wp, d.patch_size[0], d.patch_size[1], d.out_channels)
        # Equivalent to einsum("nhwpqc->nchpwq", y) using pure permute for Core AI export
        y = y.permute(0, 5, 1, 3, 2, 4).contiguous()
        return y.reshape(y.shape[0], d.out_channels, hp * d.patch_size[0], wp * d.patch_size[1])

    def head(self, feats: torch.Tensor, k: int) -> torch.Tensor:
        return self._unpatchify(self.heads[k](feats))

    def forward(self, noise: torch.Tensor, cond_concat: torch.Tensor, cond_vec: torch.Tensor) -> torch.Tensor:
        # Exact upstream nfe=2 rollout (2 blocks of 32 intervals over the 64-node time grid)
        N = self.n_grid
        L = N // 2
        grid = self.grid
        x = grid[0] * noise
        for n in range(0, N, L):
            t_n = grid[n].expand(x.shape[0])
            feats = self.features(x, t_n, cond_concat, cond_vec)
            for j in range(n, n + L):
                if j + 1 == N:
                    x = self.head(feats, j)
                else:
                    # Skip unused intermediate heads in the final block where j=N-1 overwrites x
                    if n + L == N:
                        continue
                    x0_j = self.head(feats, j)
                    tc = torch.clamp(grid[j], min=self.x0v_clip)
                    x = x + (grid[j + 1] - grid[j]) * (x - x0_j) / tc
        return x


def load_distilled(path: Path, tile_size: int = 256):
    with zipfile.ZipFile(path) as z:
        doc = json.loads(z.read("args.json"))
        args = dict(doc["__args__"])
        dit_args = dict(args["dit_args"])
        if dit_args.get("layernorm_backend") == "apex":
            dit_args["layernorm_backend"] = "torch"
        if isinstance(dit_args.get("attn_kwargs"), dict) and dit_args["attn_kwargs"].get("norm_layer") == "apex":
            dit_args["attn_kwargs"] = dict(dit_args["attn_kwargs"], norm_layer="torch")
        native_size = list(dit_args["input_size"])
        dit_args["input_size"] = [tile_size, tile_size]
        args["dit_args"] = dit_args
        net = CorrDiffEra5HrrrDistilled(**args).eval()
        with z.open("model.pt") as f:
            sd = torch.load(f, weights_only=True, map_location="cpu")
        net.load_state_dict(sd, strict=True)
    return net, args, native_size


class MetalDistilGraph(nn.Module):
    def __init__(self, model: CorrDiffEra5HrrrDistilled, kernel_op, attn_kernel: int):
        super().__init__()
        self.model = model
        self.kernel_op = kernel_op
        self.attn_kernel = attn_kernel

    def local(self, q, k, v, kernel_size, **kwargs):
        assert kernel_size == self.attn_kernel
        return call_kernel(self.kernel_op, q, k, v)

    def forward(self, noise, cond_concat, cond_vec):
        return self.model(noise, cond_concat, cond_vec)


def make_inputs(in_dir: Path, dit_args: dict):
    in_dir.mkdir(parents=True, exist_ok=True)
    h, w = dit_args["input_size"]
    c_out = dit_args["out_channels"]
    c_cond = dit_args["in_channels"] - c_out
    cond_dim = dit_args["condition_dim"]

    noise_path = in_dir / "noise.bin"
    if not noise_path.exists():
        arr = np.memmap(noise_path, mode="w+", dtype="<f4", shape=(1, c_out, h, w))
        y, x = np.ogrid[:h, :w]
        for i in range(c_out):
            arr[0, i] = ((5 * y + 3 * x + 7 * i + 11) % 257 - 128) / 256.0
        arr.flush()
        del arr

    cond_path = in_dir / "cond_concat.bin"
    if not cond_path.exists():
        arr = np.memmap(cond_path, mode="w+", dtype="<f4", shape=(1, c_cond, h, w))
        y, x = np.ogrid[:h, :w]
        for i in range(c_cond):
            arr[0, i] = ((7 * y + 5 * x + 11 * i + 19) % 257 - 128) / 256.0
        arr.flush()
        del arr

    vec_path = in_dir / "cond_vec.bin"
    if not vec_path.exists():
        vec = np.array([[((i % 2) * 1.0) for i in range(cond_dim)]], dtype="<f4")
        vec.tofile(vec_path)

    return noise_path, cond_path, vec_path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["export", "swift", "verify"])
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--natten", type=Path)
    p.add_argument("--client", type=Path)
    p.add_argument("--tile-size", type=int, default=256)
    args = p.parse_args()
    torch.set_num_threads(2)

    asset = args.out / "CorrDiff-ERA5-HRRR-Distil.aimodel"

    if args.mode == "export":
        net, cfg, native_size = load_distilled(args.checkpoint, tile_size=args.tile_size)
        dit_args = cfg["dit_args"]
        h, w = dit_args["input_size"]
        ps = dit_args["patch_size"]
        grid = (h // ps, w // ps)
        attn_kernel = int(dit_args["attn_kwargs"]["attn_kernel"])
        separate_modulation(net.dit)

        def fake_ref(q, k, v, ks):
            return torch.empty_like(q)

        op = make_kernel(*grid, dit_args["num_heads"], attn_kernel, fake_ref)
        graph = MetalDistilGraph(net, op, attn_kernel).eval()
        conv = TorchConverter()
        conv.register_custom_kernels([op])

        args.out.mkdir(parents=True, exist_ok=True)
        c_out = dit_args["out_channels"]
        c_cond = dit_args["in_channels"] - c_out
        zero = torch.zeros(1, 1, 1, 1)
        noise_in = zero.expand(1, c_out, h, w)
        cond_in = zero.expand(1, c_cond, h, w)
        vec_in = torch.zeros(1, dit_args["condition_dim"], dtype=torch.float32)

        with torch.no_grad(), patch.object(dit_layers, "_na2d_func", graph.local):
            ep = torch.export.export(graph, (noise_in, cond_in, vec_in)).run_decompositions(get_decomp_table())
            conv.add_exported_program(
                ep,
                input_names=["noise", "cond_concat", "cond_vec"],
                output_names=["sample"],
            ).to_coreai().save_asset(asset)

        with (args.out / "inspect.json").open("w") as f:
            subprocess.run(["xcrun", "coreai-build", "inspect", asset, "--ops", "--json"], stdout=f, check=True)
        print(f"EXPORTED: {asset} (tile={h}x{w}, native={native_size}, nfe=2)", flush=True)
        return

    if args.mode == "swift":
        if args.client is None:
            p.error("swift requires --client")
        with zipfile.ZipFile(args.checkpoint) as z:
            dit_args = dict(json.loads(z.read("args.json"))["__args__"]["dit_args"])
        dit_args["input_size"] = [args.tile_size, args.tile_size]
        in_dir = args.out / "swift-in"
        out_dir = args.out / "swift-out"
        out_dir.mkdir(parents=True, exist_ok=True)
        make_inputs(in_dir, dit_args)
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
        net, cfg, native_size = load_distilled(args.checkpoint, tile_size=args.tile_size)
        params = sum(p.numel() for p in net.parameters())
        dit_args = cfg["dit_args"]
        h, w = dit_args["input_size"]
        ps = dit_args["patch_size"]
        grid = (h // ps, w // ps)
        attn_kernel = int(dit_args["attn_kwargs"]["attn_kernel"])
        c_out = dit_args["out_channels"]
        c_cond = dit_args["in_channels"] - c_out

        in_dir = args.out / "swift-in"
        out_dir = args.out / "swift-out"
        noise_path, cond_path, vec_path = make_inputs(in_dir, dit_args)
        swift_y_path = out_dir / "sample.bin"
        timing = json.loads((args.out / "swift-timing.json").read_text())

        noise_np = np.memmap(noise_path, mode="r", dtype="<f4", shape=(1, c_out, h, w))
        cond_np = np.memmap(cond_path, mode="r", dtype="<f4", shape=(1, c_cond, h, w))
        vec_np = np.fromfile(vec_path, dtype="<f4").reshape(1, dit_args["condition_dim"])

        kernel_fn = streaming_attention_kernel(args.natten, "mps", grid=grid, kernel=attn_kernel)
        net = net.to("mps")
        with torch.inference_mode(), patch.object(dit_layers, "_na2d_func", kernel_fn):
            n_t = torch.from_numpy(np.array(noise_np)).to("mps")
            c_t = torch.from_numpy(np.array(cond_np)).to("mps")
            v_t = torch.from_numpy(vec_np.copy()).to("mps")
            gold = net(n_t, c_t, v_t).cpu().numpy()
        del net, n_t, c_t, v_t, kernel_fn
        torch.mps.empty_cache()
        gc.collect()

        ref_path = args.out / "pytorch-reference.npy"
        np.save(ref_path, gold)

        swift_y = np.memmap(swift_y_path, mode="r", dtype="<f4", shape=gold.shape)
        channels = []
        sq = 0.0
        en = 0.0
        for c in range(c_out):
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
            nfe=2,
            parameters=params,
            reference_sha256=sha(ref_path),
            asset_files={str(f.relative_to(asset)): sha(f) for f in sorted(asset.rglob("*")) if f.is_file()},
            cases=[dict(
                shape=list(gold.shape),
                nfe=2,
                cond_vec=vec_np.tolist(),
                synthetic_normalized=True,
                tiled_inference_control=True,
                native_input_size=native_size,
                input_sha256=dict(noise=sha(noise_path), cond_concat=sha(cond_path), cond_vec=sha(vec_path)),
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
