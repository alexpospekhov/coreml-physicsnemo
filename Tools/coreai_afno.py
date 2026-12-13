"""Export trained FourCastNet v1 (AFNO) and ModAFNO checkpoints to Core AI .aimodel and verify via Swift."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from physicsnemo.models.afno import AFNO
from physicsnemo.nn.module.afno_layers import AFNO2DLayer, ModAFNO2DLayer
from coreai_torch import TorchConverter, get_decomp_table
from fourcastnet_provenance import trained_state as load_fcn_state, STATS as FCN_STATS
from modafno_reference import load_ngc as load_modafno_ngc


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class RealDFTAFNO2D(nn.Module):
    """Exact real-arithmetic 2D DFT replacement for AFNO2DLayer / ModAFNO2DLayer."""

    def __init__(self, src: nn.Module, h: int, w: int):
        super().__init__()
        self.is_mod = isinstance(src, ModAFNO2DLayer)
        self.num_blocks = src.num_blocks
        self.block_size = src.block_size
        self.hidden_size_factor = src.hidden_size_factor
        self.sparsity_threshold = float(src.sparsity_threshold)
        self.h = h
        self.w = w

        total_modes = (min(h, w) // 2 + 1) if self.is_mod else (h // 2 + 1)
        kept_modes = int(total_modes * src.hard_thresholding_fraction)
        h_lo = total_modes - kept_modes
        h_hi = min(h, total_modes + kept_modes)
        w_hi = min(w // 2 + 1, kept_modes)

        # Precompute orthonormal 2D RFFT / IRFFT real cosine & sine basis matrices
        nw = torch.arange(w, dtype=torch.float64)[:, None]
        kw = torch.arange(w_hi, dtype=torch.float64)[None, :]
        th_w = 2.0 * math.pi * nw * kw / w
        inv_sw = 1.0 / math.sqrt(w)
        cw_fwd = torch.cos(th_w) * inv_sw
        sw_fwd = -torch.sin(th_w) * inv_sw

        mult = torch.full((w_hi,), 2.0, dtype=torch.float64)
        mult[0] = 1.0
        if w % 2 == 0 and w_hi == w // 2 + 1:
            mult[w // 2] = 1.0
        cw_inv = mult[:, None] * cw_fwd.T
        sw_inv = mult[:, None] * (-sw_fwd.T)

        nh = torch.arange(h, dtype=torch.float64)[None, :]
        kh = torch.arange(h_lo, h_hi, dtype=torch.float64)[:, None]
        th_h = 2.0 * math.pi * kh * nh / h
        inv_sh = 1.0 / math.sqrt(h)
        ch_fwd = torch.cos(th_h) * inv_sh
        sh_fwd = -torch.sin(th_h) * inv_sh
        ch_inv = ch_fwd.T
        sh_inv = -sh_fwd.T

        self.register_buffer("cw_fwd", cw_fwd.float())
        self.register_buffer("sw_fwd", sw_fwd.float())
        self.register_buffer("cw_inv", cw_inv.float())
        self.register_buffer("sw_inv", sw_inv.float())
        self.register_buffer("ch_fwd", ch_fwd.float())
        self.register_buffer("sh_fwd", sh_fwd.float())
        self.register_buffer("ch_inv", ch_inv.float())
        self.register_buffer("sh_inv", sh_inv.float())

        self.register_buffer("w1_re", src.w1[0].detach().clone())
        self.register_buffer("w1_im", src.w1[1].detach().clone())
        self.register_buffer("b1_re", src.b1[0].detach().clone())
        self.register_buffer("b1_im", src.b1[1].detach().clone())
        self.register_buffer("w2_re", src.w2[0].detach().clone())
        self.register_buffer("w2_im", src.w2[1].detach().clone())
        self.register_buffer("b2_re", src.b2[0].detach().clone())
        self.register_buffer("b2_im", src.b2[1].detach().clone())

        if self.is_mod:
            self.scale_shift_mode = src.scale_shift_mode
            self.channel_mul = src.channel_mul
            self.scale_shift = src.scale_shift

    def _softshrink(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sign(x) * F.relu(torch.abs(x) - self.sparsity_threshold)

    def forward(self, x: torch.Tensor, mod_embed: torch.Tensor | None = None) -> torch.Tensor:
        bias = x
        B, H, W, C = x.shape
        # 1D RFFT along W: (B, H, W, C) -> (B, H, W_k, C)
        tw_r = torch.einsum("bhwc,wk->bhkc", x, self.cw_fwd)
        tw_i = torch.einsum("bhwc,wk->bhkc", x, self.sw_fwd)
        # 1D FFT along H: (B, H, W_k, C) -> (B, H_k, W_k, C)
        fr = torch.einsum("fh,bhkc->bfkc", self.ch_fwd, tw_r) - torch.einsum("fh,bhkc->bfkc", self.sh_fwd, tw_i)
        fi = torch.einsum("fh,bhkc->bfkc", self.ch_fwd, tw_i) + torch.einsum("fh,bhkc->bfkc", self.sh_fwd, tw_r)

        Hk, Wk = fr.shape[1], fr.shape[2]
        fr = fr.reshape(B, Hk, Wk, self.num_blocks, self.block_size)
        fi = fi.reshape(B, Hk, Wk, self.num_blocks, self.block_size)

        o1_re = (
            torch.einsum("nyxbi,bio->nyxbo", fr, self.w1_re)
            - torch.einsum("nyxbi,bio->nyxbo", fi, self.w1_im)
            + self.b1_re
        )
        o1_im = (
            torch.einsum("nyxbi,bio->nyxbo", fi, self.w1_re)
            + torch.einsum("nyxbi,bio->nyxbo", fr, self.w1_im)
            + self.b1_im
        )

        if self.is_mod:
            scale, shift = self.scale_shift(mod_embed)
            ss_shape = (B, self.channel_mul, 1, self.num_blocks, self.block_size * self.hidden_size_factor)
            scale = scale.view(*ss_shape)
            shift = shift.view(*ss_shape)
            if self.scale_shift_mode == "real":
                o1_re = o1_re * scale + shift
                o1_im = o1_im * scale + shift
            else:
                s_re, s_im = scale[:, :1], scale[:, 1:]
                t_re, t_im = shift[:, :1], shift[:, 1:]
                o1_re, o1_im = (
                    o1_re * s_re - o1_im * s_im + t_re,
                    o1_im * s_re + o1_re * s_im + t_im,
                )

        o1_re = F.relu(o1_re)
        o1_im = F.relu(o1_im)

        o2_re = (
            torch.einsum("nyxbi,bio->nyxbo", o1_re, self.w2_re)
            - torch.einsum("nyxbi,bio->nyxbo", o1_im, self.w2_im)
            + self.b2_re
        )
        o2_im = (
            torch.einsum("nyxbi,bio->nyxbo", o1_im, self.w2_re)
            + torch.einsum("nyxbi,bio->nyxbo", o1_re, self.w2_im)
            + self.b2_im
        )
        o2_re = self._softshrink(o2_re).reshape(B, Hk, Wk, C)
        o2_im = self._softshrink(o2_im).reshape(B, Hk, Wk, C)

        # 1D IFFT along H
        gh_r = torch.einsum("nf,bfkc->bnkc", self.ch_inv, o2_re) - torch.einsum("nf,bfkc->bnkc", self.sh_inv, o2_im)
        gh_i = torch.einsum("nf,bfkc->bnkc", self.ch_inv, o2_im) + torch.einsum("nf,bfkc->bnkc", self.sh_inv, o2_re)
        # 1D IRFFT along W -> real
        out = torch.einsum("bnkc,kw->bnwc", gh_r, self.cw_inv) - torch.einsum("bnkc,kw->bnwc", gh_i, self.sw_inv)
        return out + bias


def replace_afno_layers(model: nn.Module, h: int, w: int):
    for blk in model.blocks:
        if isinstance(blk.filter, (AFNO2DLayer, ModAFNO2DLayer)):
            blk.filter = RealDFTAFNO2D(blk.filter, h, w)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["fourcastnet", "modafno"])
    p.add_argument("mode", choices=["export", "check"])
    p.add_argument("source", type=Path, help="Directory holding checkpoint and staged ERA5 files")
    p.add_argument("out", type=Path)
    p.add_argument("--client", type=Path)
    a = p.parse_args()
    torch.set_num_threads(4)

    asset_name = "FourCastNet-v1.aimodel" if a.kind == "fourcastnet" else "ModAFNO-ERA5-2x2.aimodel"
    asset = a.out / asset_name

    if a.mode == "export":
        a.out.mkdir(parents=True, exist_ok=True)
        if a.kind == "fourcastnet":
            cfg, state = load_fcn_state(a.source / "fcn.mdlus")
            ref_model = AFNO(**cfg).eval()
            ref_model.load_state_dict(state, strict=True)
            exp_model = AFNO(**cfg).eval()
            exp_model.load_state_dict(state, strict=True)
            h = cfg["inp_shape"][0] // cfg["patch_size"][0]
            w = cfg["inp_shape"][1] // cfg["patch_size"][1]
            replace_afno_layers(exp_model, h, w)
            # Verify RealDFT adapter matches native rfft2 on random input before exporting
            probe_x = torch.randn(1, cfg["in_channels"], *cfg["inp_shape"])
            with torch.inference_mode():
                diff = (ref_model(probe_x) - exp_model(probe_x)).abs().max().item()
            print(f"FourCastNet RealDFT adapter max_abs vs rfft2: {diff:.3e}", flush=True)
            if diff > 1e-4:
                raise ValueError(f"RealDFT adapter mismatch: {diff}")
            del ref_model, state
            sample = (torch.zeros(1, cfg["in_channels"], *cfg["inp_shape"]),)
            in_names, out_names = ["state"], ["forecast"]
        else:
            cfg, ref_model = load_modafno_ngc(a.source / "fcinterp-modafno-2x2.mdlus")
            _, exp_model = load_modafno_ngc(a.source / "fcinterp-modafno-2x2.mdlus")
            h = cfg["inp_shape"][0] // cfg["patch_size"][0]
            w = cfg["inp_shape"][1] // cfg["patch_size"][1]
            replace_afno_layers(exp_model, h, w)
            probe_x = torch.randn(1, cfg["in_channels"], *cfg["inp_shape"])
            probe_t = torch.tensor([[0.5]], dtype=torch.float32)
            with torch.inference_mode():
                delta = (ref_model(probe_x, probe_t) - exp_model(probe_x, probe_t)).abs()
                diff, mae = delta.max().item(), delta.mean().item()
            print(f"ModAFNO RealDFT adapter vs rfft2: mae={mae:.3e} max_abs={diff:.3e}", flush=True)
            if diff > 1e-3:
                raise ValueError(f"RealDFT adapter mismatch: {diff}")
            del ref_model
            sample = (torch.zeros(1, cfg["in_channels"], *cfg["inp_shape"]), probe_t)
            in_names, out_names = ["state", "modulation"], ["interpolated"]

        with torch.no_grad():
            ep = torch.export.export(exp_model, sample).run_decompositions(get_decomp_table())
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

    if a.kind == "fourcastnet":
        ckpt = a.source / "fcn.mdlus"
        era0 = np.load(a.source / "era5/2018-01-01T00Z.npy", allow_pickle=False)
        era6 = np.load(a.source / "era5/2018-01-01T06Z.npy", allow_pickle=False)
        era12 = np.load(a.source / "era5/2018-01-01T12Z.npy", allow_pickle=False)
        mean = np.load(a.source / "global_means.npy", allow_pickle=False).astype(np.float32)[0]
        std = np.load(a.source / "global_stds.npy", allow_pickle=False).astype(np.float32)[0]
        gold6 = np.load(a.source / "forecast-pytorch/plus-6.npy", allow_pickle=False)
        gold12 = np.load(a.source / "forecast-pytorch/plus-12.npy", allow_pickle=False)
        lat_w = np.cos(np.deg2rad(np.arange(90, -90, -0.25)))

        def w_mae(a2d, b2d):
            return float(np.average(np.abs(a2d.astype("d") - b2d.astype("d")).mean(axis=1), weights=lat_w))

        # Two autoregressive steps (+6h, +12h) via Swift CoreAIUniversalClient
        phys = era0
        cases = []
        for step_h, truth, gold in [(6, era6, gold6), (12, era12, gold12)]:
            norm_in = np.ascontiguousarray(((phys - mean) / std)[None], dtype="<f4")
            in_file = in_dir / "state.bin"
            norm_in.tofile(in_file)
            step_out = out_dir / f"step-{step_h}"
            res_json = json.loads(subprocess.check_output([str(a.client.resolve()), str(asset), str(in_dir), str(step_out)]))
            pred_norm = np.fromfile(step_out / "forecast.bin", dtype="<f4").reshape(26, 720, 1440)
            if not np.isfinite(pred_norm).all():
                raise ValueError("Nonfinite forecast")
            phys = pred_norm * std + mean
            d_pt = phys.astype("d") - gold.astype("d")
            cases.append(dict(
                lead_hours=step_h,
                input_sha256=sha(in_file),
                output_sha256=sha(step_out / "forecast.bin"),
                swift_timing_ms=dict(load_ms=res_json["load_ms"], run_ms=res_json["run_ms"]),
                t2m_weighted_mae_vs_pytorch_K=w_mae(phys[2], gold[2]),
                t2m_weighted_mae_vs_era5_K=w_mae(phys[2], truth[2]),
                normalized_mae_vs_pytorch=float(np.abs(pred_norm.astype("d") - ((gold - mean) / std).astype("d")).mean()),
                normalized_max_abs_vs_pytorch=float(np.abs(pred_norm.astype("d") - ((gold - mean) / std).astype("d")).max()),
                all_channels_max_abs_vs_pytorch=float(np.abs(d_pt).max()),
            ))
        report = dict(
            checkpoint_sha256=sha(ckpt),
            client_sha256=sha(a.client),
            asset_files={str(f.relative_to(asset)): sha(f) for f in sorted(asset.rglob("*")) if f.is_file()},
            signature=json.loads((a.out / "inspect.json").read_text())["summary"]["functions"],
            real_era5_case="2018-01-01T00:00:00Z -> +6h, +12h",
            cases=cases,
        )
    else:
        ckpt = a.source / "fcinterp-modafno-2x2.mdlus"
        inp = np.load(a.source / "input.npy", allow_pickle=False).astype("<f4")
        mod = np.load(a.source / "modulation.npy", allow_pickle=False).astype("<f4")
        gold_norm = np.load(a.source / "pytorch-normalized.npy", allow_pickle=False)
        era3 = np.load(a.source / "era5/2018-01-01T03Z.npy", allow_pickle=False)
        mean = np.load(a.source / "global_means.npy", allow_pickle=False).astype(np.float32)[0, :73]
        std = np.load(a.source / "global_stds.npy", allow_pickle=False).astype(np.float32)[0, :73]
        lat_w = np.cos(np.deg2rad(np.arange(90, -90, -0.25)))

        inp.tofile(in_dir / "state.bin")
        mod.tofile(in_dir / "modulation.bin")
        res_json = json.loads(subprocess.check_output([str(a.client.resolve()), str(asset), str(in_dir), str(out_dir)]))
        pred_norm = np.fromfile(out_dir / "interpolated.bin", dtype="<f4").reshape(1, 73, 720, 1440)
        if not np.isfinite(pred_norm).all():
            raise ValueError("Nonfinite ModAFNO output")
        diff_norm = pred_norm.astype("d") - gold_norm.astype("d")
        pred_phys = pred_norm[0] * std + mean
        gold_phys = gold_norm[0] * std + mean
        def w_mae(a2d, b2d):
            return float(np.average(np.abs(a2d.astype("d") - b2d.astype("d")).mean(axis=1), weights=lat_w))
        # Channel 4 is t2m in ModAFNO 73-channel order (u10m v10m u100m v100m t2m ...)
        cases = [dict(
            case="2018-01-01 00Z/06Z -> 03Z interpolation (t=0.5)",
            input_sha256=[sha(in_dir / "state.bin"), sha(in_dir / "modulation.bin")],
            output_sha256=sha(out_dir / "interpolated.bin"),
            swift_timing_ms=dict(load_ms=res_json["load_ms"], run_ms=res_json["run_ms"]),
            normalized_mae_vs_pytorch=float(np.abs(diff_norm).mean()),
            normalized_max_abs_vs_pytorch=float(np.abs(diff_norm).max()),
            normalized_relative_l2_vs_pytorch=float(np.linalg.norm(diff_norm) / max(np.linalg.norm(gold_norm.astype("d")), 1e-12)),
            t2m_weighted_mae_vs_pytorch_K=w_mae(pred_phys[4], gold_phys[4]),
            t2m_weighted_mae_vs_era5_K=w_mae(pred_phys[4], era3[4]),
        )]
        report = dict(
            checkpoint_sha256=sha(ckpt),
            client_sha256=sha(a.client),
            asset_files={str(f.relative_to(asset)): sha(f) for f in sorted(asset.rglob("*")) if f.is_file()},
            signature=json.loads((a.out / "inspect.json").read_text())["summary"]["functions"],
            real_era5_case="2018-01-01T00Z/06Z -> 03Z",
            cases=cases,
        )

    (a.out / "receipt.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(cases, indent=2))


if __name__ == "__main__":
    main()
