"""Export trained FIGConvNet DrivAerML Surface checkpoint (model_00999.pth) to Core AI .aimodel and verify via Swift."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from physicsnemo.models.figconvnet.figconvunet import FIGConvUNet
from physicsnemo.models.figconvnet.geometries import GridFeaturesMemoryFormat
from physicsnemo.models.figconvnet import point_feature_conv as pfc
from physicsnemo.models.figconvnet.neighbor_ops import batched_neighbor_radius_search
from coreai_torch import TorchConverter, get_decomp_table


class GlobalMaxPool1d(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.amax(dim=-1, keepdim=True)


class GlobalMaxPool2d(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.amax(dim=(-2, -1), keepdim=True)


def replace_adaptive_max_pool2d(module: nn.Module):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.AdaptiveMaxPool1d):
            assert child.output_size in (1, (1,))
            setattr(module, name, GlobalMaxPool1d())
        elif isinstance(child, nn.AdaptiveMaxPool2d):
            assert child.output_size in (1, (1, 1))
            setattr(module, name, GlobalMaxPool2d())
        else:
            replace_adaptive_max_pool2d(child)


def pure_adaptive_max_pool2d(x: torch.Tensor, output_size):
    if output_size in (1, (1, 1)):
        return x.amax(dim=(-2, -1), keepdim=True)
    raise ValueError(f"Unsupported adaptive_max_pool2d output_size={output_size}")


def pure_grid_sample_3d(inp: torch.Tensor, grid: torch.Tensor, mode="bilinear", padding_mode="zeros", align_corners=None):
    assert inp.ndim == 5 and mode == "bilinear" and padding_mode == "zeros"
    B, C, D, H, W = inp.shape
    assert B == 1
    # PyTorch grid_sample 5D grid last dim is (x -> W, y -> H, z -> D)
    gx, gy, gz = grid[..., 0], grid[..., 1], grid[..., 2]
    if align_corners:
        ix = ((gx + 1.0) * 0.5) * (W - 1)
        iy = ((gy + 1.0) * 0.5) * (H - 1)
        iz = ((gz + 1.0) * 0.5) * (D - 1)
    else:
        ix = ((gx + 1.0) * W - 1.0) * 0.5
        iy = ((gy + 1.0) * H - 1.0) * 0.5
        iz = ((gz + 1.0) * D - 1.0) * 0.5

    ix0 = torch.floor(ix).long()
    iy0 = torch.floor(iy).long()
    iz0 = torch.floor(iz).long()
    ix1, iy1, iz1 = ix0 + 1, iy0 + 1, iz0 + 1

    dx = ix - ix0.to(inp.dtype)
    dy = iy - iy0.to(inp.dtype)
    dz = iz - iz0.to(inp.dtype)
    wx0, wx1 = 1.0 - dx, dx
    wy0, wy1 = 1.0 - dy, dy
    wz0, wz1 = 1.0 - dz, dz

    flat_inp = inp[0].reshape(C, D * H * W)
    out_shape = (1, C, *grid.shape[1:4])
    acc = None
    for z_i, wz in ((iz0, wz0), (iz1, wz1)):
        vz = (z_i >= 0) & (z_i < D)
        zc = z_i.clamp(0, D - 1)
        for y_i, wy in ((iy0, wy0), (iy1, wy1)):
            vy = vz & (y_i >= 0) & (y_i < H)
            yc = y_i.clamp(0, H - 1)
            for x_i, wx in ((ix0, wx0), (ix1, wx1)):
                valid = (vy & (x_i >= 0) & (x_i < W)).to(inp.dtype)
                xc = x_i.clamp(0, W - 1)
                lin = ((zc * H + yc) * W + xc).reshape(-1)
                vals = torch.index_select(flat_inp, 1, lin).reshape(out_shape)
                w = (wz * wy * wx * valid).unsqueeze(1)
                term = vals * w
                acc = term if acc is None else (acc + term)
    return acc


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pure_row_reduction(src, row_splits, reduction="mean"):
    assert reduction == "mean"
    n_rows = row_splits.shape[0] - 1
    counts = row_splits[1:] - row_splits[:-1]
    out = torch.zeros((n_rows, src.shape[-1]), dtype=src.dtype, device=src.device)
    if src.shape[0] > 0:
        row_ids = torch.repeat_interleave(torch.arange(n_rows, device=src.device), counts)
        out.index_add_(0, row_ids, src)
        out = out / counts.clamp(min=1).unsqueeze(-1).to(src.dtype)
    return out


def load_figconvnet(ckpt: Path) -> FIGConvUNet:
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    sd.pop("device_buffer", None)
    m = FIGConvUNet(
        in_channels=16,
        out_channels=4,
        kernel_size=5,
        hidden_channels=[16, 16, 16],
        num_levels=2,
        num_down_blocks=1,
        aabb_max=(2.0, 1.8, 2.6),
        aabb_min=(-2.0, -1.8, -1.5),
        resolution_memory_format_pairs=[
            (GridFeaturesMemoryFormat.b_xc_y_z, (5, 150, 100)),
            (GridFeaturesMemoryFormat.b_yc_x_z, (250, 3, 100)),
            (GridFeaturesMemoryFormat.b_zc_x_y, (250, 150, 2)),
        ],
        use_rel_pos=True,
        use_rel_pos_embed=True,
        pos_encode_dim=32,
        neighbor_search_type="radius",
        reductions=["mean"],
        pooling_type="max",
        pooling_layers=[2],
    ).eval()
    m.load_state_dict(sd, strict=True)
    return m


def make_padded_table(in_verts, out_verts, conv: pfc.PointFeatureConv, scaler, k_pad: int) -> torch.Tensor:
    iv = in_verts
    ov = out_verts
    sc = scaler if scaler is not None else conv.neighbor_search_vertices_scaler
    if sc is not None:
        iv = iv * sc.to(iv)
        ov = ov * sc.to(ov)
    nb = batched_neighbor_radius_search(iv, ov, radius=conv.radius_or_k, search_method=conv.radius_search_method)
    idx = nb.neighbors_index.cpu().numpy()
    splits = nb.neighbors_row_splits.cpu().numpy()
    n_out = len(splits) - 1
    max_deg = int((splits[1:] - splits[:-1]).max()) if n_out else 0
    if max_deg > k_pad:
        raise ValueError(f"max_deg {max_deg} exceeds k_pad {k_pad}")
    table = np.full((n_out, k_pad), -1, dtype=np.int32)
    for row in range(n_out):
        s, e = int(splits[row]), int(splits[row + 1])
        if e > s:
            table[row, : e - s] = idx[s:e]
    return torch.from_numpy(table)


class PaddedPointFeatureConv(nn.Module):
    """Pure Core AI equivalent of PointFeatureConv using padded Int32 neighbor tables."""

    def __init__(self, orig: pfc.PointFeatureConv):
        super().__init__()
        self.orig = orig

    def run_padded(
        self,
        in_verts: torch.Tensor,
        in_feats: torch.Tensor,
        out_verts: torch.Tensor,
        out_feats: torch.Tensor,
        nbr_table: torch.Tensor,
    ) -> torch.Tensor:
        # in_verts: (1, N_in, 3), in_feats: (1, N_in, C_in)
        # out_verts: (1, N_out, 3), out_feats: (1, N_out, C_out), nbr_table: (N_out, K)
        N_out, K = nbr_table.shape
        valid = (nbr_table >= 0).to(in_feats.dtype)  # (N_out, K)
        safe = torch.clamp(nbr_table, min=0).long().reshape(-1)  # (N_out * K,)

        # Process in chunks if N_out is large (75000 grid nodes) to keep peak activation memory low
        chunks = 5 if N_out >= 10000 else 1
        c_rows = N_out // chunks
        out_chunks = []
        for ci in range(chunks):
            r0, r1 = ci * c_rows, (ci + 1) * c_rows
            s_flat = safe[r0 * K : r1 * K]
            v_chunk = valid[r0:r1].unsqueeze(-1)  # (c_rows, K, 1)
            rep_in = torch.index_select(in_feats[0], 0, s_flat).reshape(c_rows, K, -1)
            self_f = out_feats[0, r0:r1].unsqueeze(1).expand(c_rows, K, -1)
            in_v = torch.index_select(in_verts[0], 0, s_flat).reshape(c_rows, K, 3)
            out_v = out_verts[0, r0:r1].unsqueeze(1).expand(c_rows, K, 3)
            rel = (in_v - out_v).reshape(c_rows * K, 3)
            pe = self.orig.positional_encoding(rel).reshape(c_rows, K, -1)
            edge = torch.cat([rep_in, self_f, pe], dim=-1).reshape(c_rows * K, -1)
            ef = self.orig.edge_transform_mlp(edge).reshape(c_rows, K, -1) * v_chunk
            denom = v_chunk.sum(dim=1).clamp(min=1.0)
            reduced = ef.sum(dim=1) / denom
            out_chunks.append(self.orig.out_transform_mlp(reduced))
        return torch.cat(out_chunks, dim=0).unsqueeze(0)


class FIGConvExport(nn.Module):
    def __init__(self, model: FIGConvUNet):
        super().__init__()
        self.model = model
        self.p2g_convs = nn.ModuleList([PaddedPointFeatureConv(tg[0].conv) for tg in model.point_feature_to_grids])
        self.g2p_convs = nn.ModuleList([PaddedPointFeatureConv(c.conv.conv) for c in model.to_point.conv_list])

    def forward(
        self,
        vertices: torch.Tensor,
        p2g_0: torch.Tensor,
        p2g_1: torch.Tensor,
        p2g_2: torch.Tensor,
        g2p_0: torch.Tensor,
        g2p_1: torch.Tensor,
        g2p_2: torch.Tensor,
    ):
        from physicsnemo.models.figconvnet.geometries import GridFeatures, GridFeaturesMemoryFormat, PointFeatures
        from physicsnemo.models.figconvnet.grid_feature_group import GridFeatureGroup

        m = self.model
        pf = m.vertex_to_point_features(vertices)
        p2g_tables = [p2g_0, p2g_1, p2g_2]
        g2p_tables = [g2p_0, g2p_1, g2p_2]

        grids = []
        for i, (to_grid_seq, pconv, tbl) in enumerate(zip(m.point_feature_to_grids, self.p2g_convs, p2g_tables, strict=True)):
            p2g = to_grid_seq[0]
            fmt_conv = to_grid_seq[1]
            out_pf_in = p2g.grid_features.point_features
            feat_out = pconv.run_padded(pf.vertices, pf.features, out_pf_in.vertices, out_pf_in.features, tbl)
            gf = GridFeatures(
                out_pf_in.vertices.reshape(1, *p2g.resolution, 3),
                feat_out.reshape(1, *p2g.resolution, -1),
                memory_format=GridFeaturesMemoryFormat.b_x_y_z_c,
            )
            grids.append(fmt_conv(gf))

        gfg = GridFeatureGroup(grids)
        downs = [gfg]
        for db in m.down_blocks:
            downs.append(db(downs[-1]))

        pooled = [gp(downs[layer]) for gp, layer in zip(m.grid_pools, m.pooling_layers, strict=True)]
        pooled_cat = torch.cat(pooled, dim=-1) if len(pooled) > 1 else pooled[0]
        drag_pred = m.mlp_projection(m.mlp(pooled_cat))

        for level in reversed(range(m.num_levels)):
            up = m.up_blocks[level](downs[level + 1])
            padded = m.pad_to_match(up, downs[level])
            downs[level] = up + padded

        grid_features = m.convert_to_orig(downs[0])

        # GridFeatureGroupToPoint: additive + multiplicative aggregation across the 3 grids
        out_list = []
        for gf, gconv, tbl in zip(grid_features, self.g2p_convs, g2p_tables, strict=True):
            in_pf_g = gf.point_features
            out_list.append(gconv.run_padded(in_pf_g.vertices, in_pf_g.features, pf.vertices, pf.features, tbl))
        out_add = out_list[0] + out_list[1] + out_list[2]
        out_mul = out_list[0] * out_list[1] * out_list[2]
        out_feat = torch.cat([out_add, out_mul], dim=-1)
        fields = m.projection.feature_transform(out_feat)
        return fields, drag_pred


def compute_tables(model: FIGConvUNet, vertices: torch.Tensor, k_p2g: int = 8, k_g2p: int = 24):
    p2g_tables, g2p_tables = [], []
    with torch.no_grad():
        for to_grid_seq, g2p_mod in zip(model.point_feature_to_grids, model.to_point.conv_list, strict=True):
            p2g = to_grid_seq[0]
            gv = p2g.grid_features.point_features.vertices
            p2g_tables.append(make_padded_table(vertices, gv, p2g.conv, None, k_p2g))
            g2p_tables.append(make_padded_table(gv, vertices, g2p_mod.conv.conv, p2g.conv.neighbor_search_vertices_scaler, k_g2p))
    return p2g_tables, g2p_tables


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["export", "check"])
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--client", type=Path)
    p.add_argument("--points", type=int, default=1024)
    a = p.parse_args()
    torch.set_num_threads(4)

    asset = a.out / "FIGConvNet-DrivAerML-Surface.aimodel"
    model = load_figconvnet(a.checkpoint)
    torch.manual_seed(1496)
    verts = torch.rand(1, a.points, 3) * torch.tensor([3.0, 2.6, 3.0]) + torch.tensor([-1.5, -1.3, -1.0])
    p2g_t, g2p_t = compute_tables(model, verts)
    wrapper = FIGConvExport(model).eval()
    in_names = ["vertices", "p2g_0", "p2g_1", "p2g_2", "g2p_0", "g2p_1", "g2p_2"]
    in_tensors = (verts, *p2g_t, *g2p_t)

    def run_ref():
        with torch.inference_mode(), patch.object(pfc, "row_reduction", pure_row_reduction):
            return model(verts)

    if a.mode == "export":
        a.out.mkdir(parents=True, exist_ok=True)
        with torch.inference_mode():
            ref_f, ref_d = run_ref()
            replace_adaptive_max_pool2d(wrapper)
            with patch.object(F, "grid_sample", pure_grid_sample_3d), patch.object(F, "adaptive_max_pool2d", pure_adaptive_max_pool2d):
                w_f, w_d = wrapper(*in_tensors)
            df = (ref_f - w_f).abs().max().item()
            dd = (ref_d - w_d).abs().max().item()
        print(f"FIGConvNet pure wrapper max_abs vs Warp+grid_sample: fields={df:.3e} drag={dd:.3e}", flush=True)
        if max(df, dd) > 5e-4:
            raise ValueError(f"Wrapper mismatch: fields={df} drag={dd}")
        with torch.no_grad(), patch.object(F, "grid_sample", pure_grid_sample_3d), patch.object(F, "adaptive_max_pool2d", pure_adaptive_max_pool2d):
            ep = torch.export.export(wrapper, in_tensors).run_decompositions(get_decomp_table())
            TorchConverter().add_exported_program(
                ep, input_names=in_names, output_names=["fields", "drag"]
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

    ref_f, ref_d = run_ref()
    gold_f, gold_d = ref_f.numpy(), ref_d.numpy()
    n_params = sum(p.numel() for p in model.parameters())
    del model, wrapper

    in_hashes = {}
    for name, t in zip(in_names, in_tensors, strict=True):
        fpath = in_dir / f"{name}.bin"
        dt = "<i4" if t.dtype == torch.int32 else "<f4"
        t.numpy().astype(dt).tofile(fpath)
        in_hashes[name] = sha(fpath)

    res_json = json.loads(subprocess.check_output([str(a.client.resolve()), str(asset), str(in_dir), str(out_dir)]))
    pred_f = np.fromfile(out_dir / "fields.bin", dtype="<f4").reshape(gold_f.shape)
    pred_d = np.fromfile(out_dir / "drag.bin", dtype="<f4").reshape(gold_d.shape)
    if not (np.isfinite(pred_f).all() and np.isfinite(pred_d).all()):
        raise ValueError("Nonfinite FIGConvNet output")

    df = pred_f.astype("d") - gold_f.astype("d")
    dd = pred_d.astype("d") - gold_d.astype("d")
    case = dict(
        points=a.points,
        synthetic_normalized=True,
        input_sha256=in_hashes,
        output_sha256=dict(fields=sha(out_dir / "fields.bin"), drag=sha(out_dir / "drag.bin")),
        swift_timing_ms=dict(load_ms=res_json["load_ms"], run_ms=res_json["run_ms"]),
        fields_mae=float(np.abs(df).mean()),
        fields_max_abs=float(np.abs(df).max()),
        fields_relative_l2=float(np.linalg.norm(df) / max(np.linalg.norm(gold_f.astype("d")), 1e-12)),
        drag_abs_err=float(np.abs(dd).max()),
        per_channel_mae=[float(np.abs(df[0, :, c]).mean()) for c in range(gold_f.shape[-1])],
    )
    report = dict(
        checkpoint_sha256=sha(a.checkpoint),
        client_sha256=sha(a.client),
        parameters=n_params,
        asset_files={str(f.relative_to(asset)): sha(f) for f in sorted(asset.rglob("*")) if f.is_file()},
        signature=json.loads((a.out / "inspect.json").read_text())["summary"]["functions"],
        cases=[case],
    )
    (a.out / "receipt.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(case, indent=2))


if __name__ == "__main__":
    main()
