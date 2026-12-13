"""Verify trainable Swift MLX Transolver and FIGConvUNet (CPU + GPU forward & all parameter/input VJPs)."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch
from safetensors.numpy import load_file as np_load_file
from safetensors.torch import save_file as torch_save_file

from physicsnemo.models.transolver import Transolver
from physicsnemo.models.figconvnet.figconvunet import FIGConvUNet
from physicsnemo.models.figconvnet.geometries import GridFeaturesMemoryFormat
from physicsnemo.models.figconvnet import point_feature_conv as pfc
from physicsnemo.models.figconvnet.neighbor_ops import batched_neighbor_radius_search


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pure_row_reduction(src, row_splits, reduction="mean"):
    assert reduction == "mean"
    n_rows = row_splits.shape[0] - 1
    counts = row_splits[1:] - row_splits[:-1]
    out = torch.zeros((n_rows, src.shape[-1]), dtype=src.dtype, device=src.device)
    if src.shape[0] > 0:
        row_ids = torch.repeat_interleave(torch.arange(n_rows, device=src.device), counts)
        out = out.index_add(0, row_ids, src)
        out = out / counts.clamp(min=1).unsqueeze(-1).to(src.dtype)
    return out


def make_padded_table(in_verts, out_verts, conv, scaler=None):
    iv, ov = in_verts, out_verts
    sc = scaler if scaler is not None else conv.neighbor_search_vertices_scaler
    if sc is not None:
        iv = iv * sc.to(iv)
        ov = ov * sc.to(ov)
    nb = batched_neighbor_radius_search(iv, ov, radius=conv.radius_or_k, search_method=conv.radius_search_method)
    idx = nb.neighbors_index.cpu().numpy()
    splits = nb.neighbors_row_splits.cpu().numpy()
    n_out = len(splits) - 1
    k_pad = max(1, int((splits[1:] - splits[:-1]).max())) if n_out else 1
    table = np.full((n_out, k_pad), -1, dtype=np.int32)
    for row in range(n_out):
        s, e = int(splits[row]), int(splits[row + 1])
        if e > s:
            table[row, : e - s] = idx[s:e]
    return torch.from_numpy(table)


def verify_case(client: Path, cmd: str, folder: Path, cfg: dict, state_dict: dict,
                in_dict: dict, trainable_keys: list[str], expected: dict,
                name: str, arch: str, atol: float, rtol: float):
    state_path = folder / "state.safetensors"
    torch_save_file({k: v.detach().float().contiguous() for k, v in state_dict.items()}, str(state_path))
    torch_save_file({k: v.detach().contiguous() for k, v in in_dict.items()}, str(folder / "input.safetensors"))
    (folder / "trainable_keys.json").write_text(json.dumps(trainable_keys))
    cfg_path = folder / "config.json"
    cfg_path.write_text(json.dumps(cfg))

    rows = []
    for dev in ("cpu", "gpu"):
        out_path = folder / f"out-{dev}.safetensors"
        subprocess.run([str(client), cmd, str(cfg_path), str(folder), str(out_path), dev], check=True)
        actual = np_load_file(out_path)
        rt_state = np_load_file(folder / f"out-{dev}.state.safetensors")
        assert set(rt_state.keys()) == set(state_dict.keys())
        for k, v in state_dict.items():
            np.testing.assert_array_equal(rt_state[k], v.detach().float().numpy(), err_msg=f"{name} {dev} state {k}")
        assert set(actual.keys()) == set(expected.keys()), f"{name}: {set(actual) ^ set(expected)}"
        maxima = {}
        for k, ref in expected.items():
            got = actual[k]
            assert got.shape == ref.shape and got.dtype == ref.dtype, f"{name} {k}"
            np.testing.assert_allclose(got, ref, atol=atol, rtol=rtol, err_msg=f"{name} {dev} {k}")
            maxima[k] = float(np.max(np.abs(got - ref)))
        rows.append(dict(
            case=name,
            architecture=arch,
            device=dev,
            stateSHA256=digest(state_path),
            trainableParameters=len(trainable_keys),
            roundtripExact=True,
            maxOutputAbs=maxima["output"],
            maxInputGradAbs=maxima["inputGradient"],
            maxParamGradAbs=max(v for k, v in maxima.items() if k.startswith("gradient.")),
        ))
    print(f"PASS: {name} ({arch}) CPU+GPU out={rows[-1]['maxOutputAbs']:.2e} igrad={rows[-1]['maxInputGradAbs']:.2e} pgrad={rows[-1]['maxParamGradAbs']:.2e}", flush=True)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("client", type=Path)
    p.add_argument("receipt", type=Path)
    p.add_argument("--only", choices=("all", "transolver", "figconvunet"), default="all")
    args = p.parse_args()
    client = args.client.resolve()
    torch.set_num_threads(2)
    atol, rtol = 5e-5, 2e-4
    all_rows = []

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        # 1. Transolver (DrivAerML irregular mesh configuration, time_input=False)
        if args.only in ("all", "transolver"):
            torch.manual_seed(1497)
            tr = Transolver(
                functional_dim=5, out_dim=4, embedding_dim=3,
                n_layers=2, n_hidden=16, n_head=2, mlp_ratio=4,
                slice_num=4, act="gelu", use_te=False, time_input=False,
            ).eval()
            fx = torch.randn(2, 16, 5, requires_grad=True)
            emb = torch.randn(2, 16, 3, requires_grad=True)
            y = tr(fx, embedding=emb)
            probe = torch.randn_like(y) / (y.numel() ** 0.5)
            (y * probe).sum().backward()
            tkeys = [k for k, par in tr.named_parameters() if par.grad is not None]
            exp = {
                "output": y.detach().numpy(),
                "inputGradient": fx.grad.detach().numpy(),
                "embeddingGradient": emb.grad.detach().numpy(),
            }
            for k, par in tr.named_parameters():
                if par.grad is not None:
                    exp["gradient." + k] = par.grad.detach().numpy()
            tr_cfg = dict(
                functionalDim=5, outDim=4, embeddingDim=3,
                nLayers=2, nHidden=16, nHead=2, mlpRatio=4,
                sliceNum=4, act="gelu", timeInput=False,
            )
            f = root / "transolver"; f.mkdir()
            all_rows += verify_case(
                client, "transolver-check", f, tr_cfg, tr.state_dict(),
                dict(fx=fx, embedding=emb, probe=probe),
                tkeys, exp, "transolver-mesh", "Transolver", atol, rtol,
            )

        # 2. FIGConvUNet (trainable MLX forward + vertex VJP + all parameter VJPs)
        if args.only in ("all", "figconvunet"):
            pfc.row_reduction = pure_row_reduction
            torch.manual_seed(1498)
            fig = FIGConvUNet(
                in_channels=8, out_channels=3, kernel_size=3,
                hidden_channels=[8, 8], num_levels=1,
                num_down_blocks=1, num_up_blocks=1, mlp_channels=[8, 8],
                aabb_max=(1., 1., 1.), aabb_min=(-1., -1., -1.),
                resolution_memory_format_pairs=[
                    (GridFeaturesMemoryFormat.b_xc_y_z, (2, 4, 4)),
                    (GridFeaturesMemoryFormat.b_yc_x_z, (4, 2, 4)),
                    (GridFeaturesMemoryFormat.b_zc_x_y, (4, 4, 2)),
                ],
                use_rel_pos=True, use_rel_pos_embed=True, pos_encode_dim=8,
                communication_types=["sum"], to_point_sample_method="graphconv",
                neighbor_search_type="radius", reductions=["mean"],
                use_scalar_output=True, has_input_features=False,
                pooling_type="max", pooling_layers=[0],
            ).eval()
            verts = (torch.rand(1, 24, 3) * 1.6 - 0.8).requires_grad_(True)
            fields, scalar = fig(verts)
            probe_f = torch.randn_like(fields) / (fields.numel() ** 0.5)
            probe_s = torch.randn_like(scalar)
            ((fields * probe_f).sum() + (scalar * probe_s).sum()).backward()

            tkeys = [k for k, par in fig.named_parameters() if par.grad is not None]
            exp = {
                "output": fields.detach().numpy(),
                "scalar": scalar.detach().numpy(),
                "inputGradient": verts.grad.detach().numpy(),
            }
            for k, par in fig.named_parameters():
                if par.grad is not None:
                    exp["gradient." + k] = par.grad.detach().numpy()

            in_dict = dict(vertices=verts.detach(), probe_fields=probe_f, probe_scalar=probe_s)
            for i in range(3):
                p2g = fig.point_feature_to_grids[i][0]
                gpf = p2g.grid_features.point_features
                g2p_conv = fig.to_point.conv_list[i].conv.conv
                in_dict[f"grid_verts_{i}"] = gpf.vertices.detach().float()
                in_dict[f"grid_init_{i}"] = gpf.features.detach().float()
                in_dict[f"p2g_{i}"] = make_padded_table(verts.detach(), gpf.vertices.detach(), p2g.conv)
                in_dict[f"g2p_{i}"] = make_padded_table(gpf.vertices.detach(), verts.detach(), g2p_conv, scaler=p2g.conv.neighbor_search_vertices_scaler)

            fig_sd = {k: v for k, v in fig.state_dict().items() if k != "device_buffer"}
            fig_cfg = dict(
                inChannels=8, outChannels=3, kernelSize=3,
                hiddenChannels=[8, 8], numLevels=1,
                aabbMin=[-1.0, -1.0, -1.0], aabbMax=[1.0, 1.0, 1.0],
                resolutions=[[2, 4, 4], [4, 2, 4], [4, 4, 2]],
                memoryFormats=["b_xc_y_z", "b_yc_x_z", "b_zc_x_y"],
                posEncodeDim=8,
                vertexDataRange=float(fig.vertex_to_point_features.pos_embed.data_range),
                relPosDataRange=float(fig.point_feature_to_grids[0][0].conv.positional_encoding.data_range),
                useScalarOutput=True,
                poolingLayers=[0],
            )
            f = root / "figconvunet"; f.mkdir()
            all_rows += verify_case(
                client, "figconvunet-check", f, fig_cfg, fig_sd,
                in_dict, tkeys, exp, "figconvunet-surface", "FIGConvUNet", atol, rtol,
            )

    args.receipt.write_text(json.dumps(dict(
        clientSHA256=digest(client),
        torch=torch.__version__,
        atol=atol,
        rtol=rtol,
        results=all_rows,
    ), indent=2, allow_nan=False) + "\n")
    print("ALL BATCH-B ARCHITECTURES (Transolver, FIGConvUNet) PASSED!")


if __name__ == "__main__":
    main()
