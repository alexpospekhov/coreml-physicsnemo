"""Quantify FP32 conditioning and numerical precision floor of StormCast CONUS high vs FP64 and 1e-6 input perturbations."""
import argparse
import copy
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from tensordict import TensorDict
from physicsnemo.models.dit.dit import DiT
from physicsnemo.nn.module import dit_layers
from physicsnemo.diffusion.preconditioners.preconditioners import EDMPreconditioner
from physicsnemo.diffusion.utils.model_wrappers import ConcatConditionWrapper
from coreai_stormcast import restore
from check_coreai_corrdiff_regression import sha
from check_corrdiff_checkpoint import attention_kernel


def _metrics_flat(a, b):
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    d = a64 - b64
    return dict(
        mae=float(np.abs(d).mean()),
        max_abs=float(np.abs(d).max()),
        relative_l2=float(np.linalg.norm(d) / max(np.linalg.norm(b64), 1e-12)),
    )


def _metrics_channels(a, b):
    sq = 0.0
    en = 0.0
    maes = []
    mx = 0.0
    for c in range(a.shape[1]):
        y = np.asarray(b[0, c], dtype=np.float64)
        d = np.asarray(a[0, c], dtype=np.float64) - y
        maes.append(float(np.abs(d).mean()))
        mx = max(mx, float(np.abs(d).max()))
        sq += float((d * d).sum())
        en += float((y * y).sum())
    return dict(
        mae=float(np.mean(maes)),
        max_abs=mx,
        relative_l2=float(np.sqrt(sq / max(en, 1e-12))),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("checkpoint", "natten", "inputs", "swift_output", "out"):
        p.add_argument(n, type=Path)
    p.add_argument("--crop-coreai", type=Path, help="Optional 64x64 crop Core AI output .f32 for FP64 comparison")
    a = p.parse_args()
    torch.set_num_threads(2)

    net, cfg, record = restore(a.checkpoint)
    sd = net.state_dict()

    # 1. 64x64 real-weights FP64 vs FP32 CPU vs FP32 MPS conditioning control
    small_cfg = copy.deepcopy(cfg)
    small_cfg["input_size"] = [64, 64]
    small_cfg["attn_kwargs"] = {"attn_kernel": 5}
    net32 = EDMPreconditioner(ConcatConditionWrapper(DiT(**small_cfg)), sigma_data=0.5).eval()
    net32.load_state_dict(
        {k: (v[:, :256, :].clone() if k.endswith("tokenizer.pos_embed") else v.clone()) for k, v in sd.items()},
        strict=True,
    )
    net64 = copy.deepcopy(net32).double().eval()
    ref_cpu = attention_kernel(a.natten, "cpu", grid=(16, 16), kernel=5)
    ref_mps = attention_kernel(a.natten, "mps", grid=(16, 16), kernel=5)

    def make_crop(ch, off):
        yy, xx = np.ogrid[:64, :64]
        arr = np.empty((1, ch, 64, 64), dtype=np.float32)
        for i in range(ch):
            arr[0, i] = ((5 * yy + 3 * xx + 7 * i + off) % 257 - 128) / 256.0
        return torch.from_numpy(arr)

    st_c, we_c = make_crop(99, 11), make_crop(129, 19)
    sg_c, cl_c = torch.tensor([8.0]), torch.tensor([[0.0, 1.0]])

    def run_crop(m, st, sg, we, cl, attn):
        dit = m.model.model
        cin, noise, cout, skip = m.compute_coefficients(sg.reshape(1, 1, 1, 1))
        with torch.inference_mode(), patch.object(dit_layers, "_na2d_func", attn):
            tok = dit.tokenizer(torch.cat((cin * st, we), dim=1))
            c = dit.conditioning_embedder(noise.flatten(), condition=cl)
            for blk in dit.blocks:
                tok = blk(tok, c, attn_kwargs=dit.attn_kwargs_forward)
            y = skip * st + cout * dit.detokenizer(tok, c)
        return y[:, :, :4, :4].flatten().cpu().numpy()

    y64 = run_crop(net64, st_c.double(), sg_c.double(), we_c.double(), cl_c.double(), ref_cpu)
    y32_cpu = run_crop(net32, st_c, sg_c, we_c, cl_c, ref_cpu)
    y32_mps = run_crop(net32.to("mps"), st_c.to("mps"), sg_c.to("mps"), we_c.to("mps"), cl_c.to("mps"), ref_mps)
    crop_report = dict(
        grid=[64, 64],
        attn_kernel=5,
        sigma=8.0,
        pytorch_fp32_cpu_vs_fp64=_metrics_flat(y32_cpu, y64),
        pytorch_fp32_mps_vs_fp64=_metrics_flat(y32_mps, y64),
        pytorch_fp32_mps_vs_cpu=_metrics_flat(y32_mps, y32_cpu),
    )
    if a.crop_coreai and a.crop_coreai.exists():
        y_cai = np.fromfile(a.crop_coreai, "<f4")[-99 * 16 :]
        crop_report["coreai_sep_mod_vs_fp64"] = _metrics_flat(y_cai, y64)
        crop_report["coreai_sep_mod_vs_pytorch_mps"] = _metrics_flat(y_cai, y32_mps)
    del net32, net64, sd

    # 2. Full 1024x1792 PyTorch MPS 1e-6 perturbation baseline vs saved Swift Core AI output
    state_p = a.inputs / "state.f32"
    weather_p = a.inputs / "condition.f32"
    st = torch.from_numpy(np.memmap(state_p, mode="c", dtype="<f4", shape=(1, 99, 1024, 1792))).to("mps")
    we = torch.from_numpy(np.memmap(weather_p, mode="c", dtype="<f4", shape=(1, 129, 1024, 1792))).to("mps")
    sg = torch.tensor([8.0], device="mps")
    cl = torch.tensor([[0.0, 1.0]], device="mps")
    attn_full = attention_kernel(a.natten, "mps", grid=(256, 448), kernel=31)
    net = net.to("mps")

    def run_full(inp_state):
        with torch.inference_mode(), patch.object(dit_layers, "_na2d_func", attn_full):
            cond = TensorDict(dict(cond_concat=we, cond_vec=cl), batch_size=[1])
            return net(inp_state, sg, condition=cond).cpu().numpy()

    gold = run_full(st)
    torch.manual_seed(0)
    gold_eps = run_full(st + torch.randn_like(st) * 1e-6)
    gold_repeat = run_full(st)
    swift = np.memmap(a.swift_output, mode="r", dtype="<f4", shape=gold.shape)

    report = dict(
        checkpoint_sha256=record["sha256"],
        input_sha256=[sha(state_p), sha(weather_p)],
        swift_output_sha256=sha(a.swift_output),
        sigma=8.0,
        annual_phase=[0.0, 1.0],
        crop_real_weights_fp64_control=crop_report,
        full_grid_1024x1792=dict(
            perturbation_std=1e-6,
            perturbation_seed=0,
            pytorch_mps_repeat_vs_mps=_metrics_channels(gold_repeat, gold),
            pytorch_mps_perturbed_1e6_vs_mps=_metrics_channels(gold_eps, gold),
            swift_coreai_sep_mod_vs_mps=_metrics_channels(swift, gold),
        ),
    )
    a.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
