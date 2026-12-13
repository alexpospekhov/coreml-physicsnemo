"""Export trained DoMINO Surface and Volume checkpoints to Core AI .aimodel and verify via Swift."""
import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from physicsnemo.models.domino.model import DoMINO
from physicsnemo.models.domino.geometry_rep import scale_sdf
from physicsnemo.models.domino import solutions as domino_solutions
from coreai_torch import TorchConverter, get_decomp_table


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class MaxPool3d2x2(nn.Module):
    """Exact MaxPool3d(kernel_size=2, stride=2) staying strictly 5D.

    Avoids both unsupported aten.max_pool3d_with_indices and the CoreAI 3610.5.4 CPU
    delegate silent corruption bug on 8D reshape + 3-axis reduce_max above ~1M elements.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.maximum(x[:, :, 0::2, :, :], x[:, :, 1::2, :, :])
        x = torch.maximum(x[:, :, :, 0::2, :], x[:, :, :, 1::2, :])
        x = torch.maximum(x[:, :, :, :, 0::2], x[:, :, :, :, 1::2])
        return x


def replace_maxpool3d(module: nn.Module):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.MaxPool3d):
            assert child.kernel_size in (2, (2, 2, 2)) and child.stride in (2, (2, 2, 2))
            setattr(module, name, MaxPool3d2x2())
        else:
            replace_maxpool3d(child)


def load_domino(ckpt: Path):
    with zipfile.ZipFile(ckpt) as z:
        doc = json.loads(z.read("args.json"))
        cfg = doc["__args__"]
        model = DoMINO(**cfg).eval()
        with z.open("model.pt") as f:
            sd = torch.load(f, map_location="cpu", weights_only=True)
        model.load_state_dict(sd, strict=True)
    return model, cfg


def fd_gradient_3d(sdf: torch.Tensor):
    """Exact match to torch.gradient(sdf, dim=[2, 3, 4]) using pure slice/cat ops."""
    outs = []
    for dim in (2, 3, 4):
        n = sdf.shape[dim]
        def sl(start, end):
            s = [slice(None)] * 5
            s[dim] = slice(start, end)
            return sdf[tuple(s)]
        first = sl(1, 2) - sl(0, 1)
        mid = 0.5 * (sl(2, n) - sl(0, n - 2))
        last = sl(n - 1, n) - sl(n - 2, n - 1)
        outs.append(torch.cat([first, mid, last], dim=dim))
    return outs[0], outs[1], outs[2]


def gather_geo_neighbors(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather (1, Q, K, 3) from points (1, P, 3) with -1 masked to 0."""
    valid = (idx >= 0).unsqueeze(-1).to(points.dtype)
    safe = torch.clamp(idx, min=0).long()
    B, Q, K = safe.shape
    gathered = torch.index_select(points[0], 0, safe[0].reshape(-1)).reshape(B, Q, K, 3)
    return gathered * valid


def run_geo_rep(geo_rep, geo_centers: torch.Tensor, p_grid: torch.Tensor, sdf: torch.Tensor, bq_indices: torch.Tensor, ks: list[int]):
    nx, ny, nz = geo_rep.geo_conv_out[0].grid_resolution
    n_vox = nx * ny * nz
    chunks = 16
    c_size = n_vox // chunks
    x_encodings = []
    offset = 0
    for j, k in enumerate(ks):
        idx_j = bq_indices[:, :, offset : offset + k]
        offset += k
        conv_out = geo_rep.geo_conv_out[j]
        parts = []
        for ci in range(chunks):
            s0, s1 = ci * c_size, (ci + 1) * c_size
            nbr = gather_geo_neighbors(geo_centers, idx_j[:, s0:s1, :]).reshape(1, c_size, k * 3)
            parts.append(torch.tanh(conv_out.mlp(nbr)))
        x_enc = torch.cat(parts, dim=1).reshape(1, nx, ny, nz, -1).permute(0, 4, 1, 2, 3)
        for _ in range(geo_rep.hops):
            x_enc = x_enc + geo_rep.geo_processors[j](x_enc) / geo_rep.hops
        x_encodings.append(geo_rep.geo_processor_out[j](x_enc))
    x_encoding = torch.cat(x_encodings, dim=1)

    sdf_u = sdf.unsqueeze(1)
    binary_sdf = torch.where(sdf_u >= 0, 0.0, 1.0)
    sdf_x, sdf_y, sdf_z = fd_gradient_3d(sdf_u)
    scaled_sdf = torch.cat([scale_sdf(sdf_u, s) for s in geo_rep.sdf_scaling_factor], dim=1)
    sdf_cat = torch.cat((sdf_u, scaled_sdf, binary_sdf, sdf_x, sdf_y, sdf_z), dim=1)
    sdf_encoding = geo_rep.geo_processor_sdf_out(geo_rep.geo_processor_sdf(sdf_cat))
    return torch.cat((x_encoding, sdf_encoding), dim=1)


def run_multi_local_geo(multi_enc, encoding_g: torch.Tensor, local_bq_indices: torch.Tensor, ks: list[int]):
    # encoding_g: (1, C, nx, ny, nz)
    C = encoding_g.shape[1]
    flat_g = encoding_g.reshape(1, C, -1)  # (1, C, n_vox)
    outs = []
    offset = 0
    for lge, k in zip(multi_enc.local_geo_encodings, ks, strict=True):
        mapping = local_bq_indices[:, :, offset : offset + k].long()
        offset += k
        mask = (mapping != 0).to(encoding_g.dtype)  # exact match to DoMINO encodings.py line 155
        sampled = torch.index_select(flat_g[0], 1, mapping[0].reshape(-1))  # (C, N*k)
        sampled = sampled.reshape(C, 1, mapping.shape[1], k) * mask.unsqueeze(0)
        # Reorder to match cat along dim=2: (1, N, C*k)
        inner = sampled.permute(1, 2, 0, 3).reshape(1, mapping.shape[1], C * k)
        outs.append(lge.local_point_conv(inner))
    return torch.cat(outs, dim=-1)


class DoMINOSurfaceExport(nn.Module):
    def __init__(self, model: DoMINO, geo_ks: list[int], loc_ks: list[int]):
        super().__init__()
        self.model = model
        self.geo_ks = list(geo_ks)
        self.loc_ks = list(loc_ks)

    def forward(
        self,
        geometry_coordinates,
        surf_grid,
        sdf_surf_grid,
        surface_min_max,
        pos_surface_center_of_mass,
        surface_mesh_centers,
        surface_mesh_neighbors,
        surface_normals,
        surface_neighbors_normals,
        surface_areas,
        surface_neighbors_areas,
        global_params_values,
        global_params_reference,
        geo_bq_indices,
        local_bq_indices,
    ):
        surf_max = surface_min_max[:, 1].unsqueeze(1)
        surf_min = surface_min_max[:, 0].unsqueeze(1)
        geo_centers_surf = 2.0 * (geometry_coordinates - surf_min) / (surf_max - surf_min) - 1.0
        enc_g = run_geo_rep(self.model.geo_rep_surface, geo_centers_surf, surf_grid, sdf_surf_grid, geo_bq_indices, self.geo_ks)
        enc_node = self.model.fc_p_surf(pos_surface_center_of_mass)
        enc_g = run_multi_local_geo(self.model.surface_local_geo_encodings, 0.5 * enc_g, local_bq_indices, self.loc_ks)
        return self.model.solution_calculator_surf(
            surface_mesh_centers,
            enc_g,
            enc_node,
            surface_mesh_neighbors,
            surface_normals,
            surface_neighbors_normals,
            surface_areas.unsqueeze(-1),
            surface_neighbors_areas.unsqueeze(-1),
            global_params_values,
            global_params_reference,
        )


class DoMINOVolumeExport(nn.Module):
    def __init__(self, model: DoMINO, geo_ks: list[int], loc_ks: list[int]):
        super().__init__()
        self.model = model
        self.geo_ks = list(geo_ks)
        self.loc_ks = list(loc_ks)

    def forward(
        self,
        geometry_coordinates,
        grid,
        sdf_grid,
        volume_min_max,
        sdf_nodes,
        pos_volume_closest,
        pos_volume_center_of_mass,
        volume_mesh_centers,
        volume_sphere_samples,
        global_params_values,
        global_params_reference,
        geo_bq_indices,
        local_bq_indices,
    ):
        vol_max = volume_min_max[:, 1].unsqueeze(1)
        vol_min = volume_min_max[:, 0].unsqueeze(1)
        geo_centers_vol = 2.0 * (geometry_coordinates - vol_min) / (vol_max - vol_min) - 1.0
        enc_g = run_geo_rep(self.model.geo_rep_volume, geo_centers_vol, grid, sdf_grid, geo_bq_indices, self.geo_ks)
        scaled_sdf = torch.cat([scale_sdf(sdf_nodes, s) for s in self.model.sdf_scaling_factor], dim=-1)
        enc_node = self.model.fc_p_vol(torch.cat((sdf_nodes, scaled_sdf, pos_volume_closest, pos_volume_center_of_mass), dim=-1))
        enc_g = run_multi_local_geo(self.model.volume_local_geo_encodings, 0.5 * enc_g, local_bq_indices, self.loc_ks)

        calc = self.model.solution_calculator_vol
        param_enc = None
        if calc.encode_parameters:
            param_enc = domino_solutions.apply_parameter_encoding(volume_mesh_centers, global_params_values, global_params_reference)
            param_enc = calc.parameter_model(param_enc)
        perturbed = torch.cat([volume_mesh_centers.unsqueeze(2), volume_sphere_samples], dim=2)
        outputs = []
        for f in range(calc.num_variables):
            out_center = None
            out_nbr = None
            dist_sum = None
            for p in range(perturbed.shape[2]):
                vmc = perturbed[:, :, p, :]
                basis_f = calc.nn_basis[f](vmc)
                if param_enc is not None:
                    feat = torch.cat((basis_f, enc_node, enc_g, param_enc), dim=-1)
                else:
                    feat = torch.cat((basis_f, enc_node, enc_g), dim=-1)
                val = calc.aggregation_model[f](feat)
                if p == 0:
                    out_center = val
                else:
                    dist = torch.norm(vmc - volume_mesh_centers, dim=-1, keepdim=True)
                    inv_d = 1.0 / dist
                    if p == 1:
                        out_nbr = val * inv_d
                        dist_sum = inv_d
                    else:
                        out_nbr = out_nbr + val * inv_d
                        dist_sum = dist_sum + inv_d
            outputs.append(0.5 * out_center + 0.5 * out_nbr / dist_sum)
        return torch.cat(outputs, dim=-1)


def build_case(domain: str, model: DoMINO, cfg: dict, n_points: int = 512, n_geo: int = 512):
    gen = torch.Generator().manual_seed(1496 if domain == "surface" else 1497)
    nx, ny, nz = cfg["model_parameters"]["interp_res"]
    geo_coords = torch.randn((1, n_geo, 3), generator=gen) * 0.5
    # Regular grid in [-1, 1]^3
    xs = torch.linspace(-1.0, 1.0, nx)
    ys = torch.linspace(-1.0, 1.0, ny)
    zs = torch.linspace(-1.0, 1.0, nz)
    gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing="ij")
    grid = torch.stack((gx, gy, gz), dim=-1).unsqueeze(0).contiguous()
    sdf_grid = torch.randn((1, nx, ny, nz), generator=gen) * 0.2
    min_max = torch.tensor([[[-1.5, -1.5, -1.5], [1.5, 1.5, 1.5]]], dtype=torch.float32)
    gval = torch.tensor([[[30.0], [1.225]]], dtype=torch.float32)
    gref = torch.tensor([[[30.0], [1.225]]], dtype=torch.float32)

    if domain == "surface":
        k_nbr = cfg["model_parameters"]["num_neighbors_surface"] - 1
        centers = torch.randn((1, n_points, 3), generator=gen) * 0.5
        nbrs = centers.unsqueeze(2) + torch.randn((1, n_points, k_nbr, 3), generator=gen) * 0.05
        normals = F.normalize(torch.randn((1, n_points, 3), generator=gen), dim=-1)
        nbr_normals = F.normalize(torch.randn((1, n_points, k_nbr, 3), generator=gen), dim=-1)
        areas = torch.rand((1, n_points), generator=gen) * 0.01 + 1e-4
        nbr_areas = torch.rand((1, n_points, k_nbr), generator=gen) * 0.01 + 1e-4
        pos_com = centers.clone()
        data_dict = dict(
            geometry_coordinates=geo_coords,
            surf_grid=grid,
            sdf_surf_grid=sdf_grid,
            surface_min_max=min_max,
            pos_surface_center_of_mass=pos_com,
            surface_mesh_centers=centers,
            surface_mesh_neighbors=nbrs,
            surface_normals=normals,
            surface_neighbors_normals=nbr_normals,
            surface_areas=areas,
            surface_neighbors_areas=nbr_areas,
            global_params_values=gval,
            global_params_reference=gref,
        )
        geo_norm = 2.0 * (geo_coords - min_max[:, 0:1]) / (min_max[:, 1:2] - min_max[:, 0:1]) - 1.0
        geo_rep = model.geo_rep_surface
        loc_enc = model.surface_local_geo_encodings
        query_pts = centers
    else:
        centers = torch.randn((1, n_points, 3), generator=gen) * 0.5
        sdf_nodes = torch.randn((1, n_points, 1), generator=gen) * 0.2
        pos_closest = torch.randn((1, n_points, 3), generator=gen) * 0.2
        pos_com = centers.clone()
        n_samp = cfg["model_parameters"]["num_neighbors_volume"]
        dirs = F.normalize(torch.randn((1, n_points, n_samp, 3), generator=gen), dim=-1)
        rads = (1.0 / 50.0) * torch.pow(torch.rand((1, n_points, n_samp, 1), generator=gen) + 1e-6, 1.0 / 3.0)
        sphere_samples = centers.unsqueeze(2) + dirs * rads
        data_dict = dict(
            geometry_coordinates=geo_coords,
            grid=grid,
            surf_grid=grid,
            sdf_grid=sdf_grid,
            sdf_surf_grid=sdf_grid,
            volume_min_max=min_max,
            sdf_nodes=sdf_nodes,
            pos_volume_closest=pos_closest,
            pos_volume_center_of_mass=pos_com,
            volume_mesh_centers=centers,
            global_params_values=gval,
            global_params_reference=gref,
        )
        geo_norm = 2.0 * (geo_coords - min_max[:, 0:1]) / (min_max[:, 1:2] - min_max[:, 0:1]) - 1.0
        geo_rep = model.geo_rep_volume
        loc_enc = model.volume_local_geo_encodings
        query_pts = centers

    # Compute Warp BQ indices once
    geo_idxs = []
    with torch.no_grad():
        for bq in geo_rep.bq_warp:
            m_idx, m_pts = bq(geo_norm, grid)
            m_idx = m_idx.to(torch.int32)
            m_idx = torch.where((m_idx == 0) & (m_pts.abs().sum(dim=-1) == 0), torch.tensor(-1, dtype=torch.int32), m_idx)
            geo_idxs.append(m_idx)
        geo_bq = torch.cat(geo_idxs, dim=-1)

        flat_grid = grid.reshape(1, nx * ny * nz, 3)
        loc_idxs = []
        for lge in loc_enc.local_geo_encodings:
            m_idx, _ = lge.bq_warp(query_pts, flat_grid, reverse_mapping=False)
            loc_idxs.append(m_idx.to(torch.int32))
        loc_bq = torch.cat(loc_idxs, dim=-1)

    geo_ks = [bq.neighbors_in_radius for bq in geo_rep.bq_warp]
    loc_ks = [lge.bq_warp.neighbors_in_radius for lge in loc_enc.local_geo_encodings]

    if domain == "surface":
        ordered = [
            ("geometry_coordinates", geo_coords),
            ("surf_grid", grid),
            ("sdf_surf_grid", sdf_grid),
            ("surface_min_max", min_max),
            ("pos_surface_center_of_mass", pos_com),
            ("surface_mesh_centers", centers),
            ("surface_mesh_neighbors", nbrs),
            ("surface_normals", normals),
            ("surface_neighbors_normals", nbr_normals),
            ("surface_areas", areas),
            ("surface_neighbors_areas", nbr_areas),
            ("global_params_values", gval),
            ("global_params_reference", gref),
            ("geo_bq_indices", geo_bq),
            ("local_bq_indices", loc_bq),
        ]
        return data_dict, ordered, geo_ks, loc_ks, None
    else:
        ordered = [
            ("geometry_coordinates", geo_coords),
            ("grid", grid),
            ("sdf_grid", sdf_grid),
            ("volume_min_max", min_max),
            ("sdf_nodes", sdf_nodes),
            ("pos_volume_closest", pos_closest),
            ("pos_volume_center_of_mass", pos_com),
            ("volume_mesh_centers", centers),
            ("volume_sphere_samples", sphere_samples),
            ("global_params_values", gval),
            ("global_params_reference", gref),
            ("geo_bq_indices", geo_bq),
            ("local_bq_indices", loc_bq),
        ]
        return data_dict, ordered, geo_ks, loc_ks, sphere_samples


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("domain", choices=["surface", "volume"])
    p.add_argument("mode", choices=["export", "check"])
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--client", type=Path)
    a = p.parse_args()
    torch.set_num_threads(4)

    asset = a.out / f"DoMINO-{a.domain.title()}.aimodel"
    model, cfg = load_domino(a.checkpoint)
    data_dict, ordered, geo_ks, loc_ks, sphere_samples = build_case(a.domain, model, cfg)
    wrapper = (DoMINOSurfaceExport if a.domain == "surface" else DoMINOVolumeExport)(model, geo_ks, loc_ks).eval()
    in_names = [n for n, _ in ordered]
    in_tensors = tuple(t for _, t in ordered)

    def run_ref():
        with torch.inference_mode():
            if a.domain == "surface":
                return model(data_dict)[1]
            with patch.object(domino_solutions, "sample_sphere", lambda c, r, k: sphere_samples):
                return model(data_dict)[0]

    if a.mode == "export":
        a.out.mkdir(parents=True, exist_ok=True)
        with torch.inference_mode():
            ref = run_ref()
            replace_maxpool3d(wrapper)
            wrapped = wrapper(*in_tensors)
            diff = (ref - wrapped).abs().max().item()
        print(f"DoMINO-{a.domain} wrapper max_abs vs Warp: {diff:.3e}", flush=True)
        if diff > 1e-5:
            raise ValueError(f"Wrapper mismatch: {diff}")
        with torch.no_grad():
            ep = torch.export.export(wrapper, in_tensors).run_decompositions(get_decomp_table())
            TorchConverter().add_exported_program(
                ep, input_names=in_names, output_names=["fields"]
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

    gold = run_ref().numpy()
    n_params = sum(p.numel() for p in model.parameters())
    del model, wrapper, data_dict

    in_hashes = {}
    for name, t in ordered:
        fpath = in_dir / f"{name}.bin"
        dt = "<i4" if t.dtype == torch.int32 else "<f4"
        t.numpy().astype(dt).tofile(fpath)
        in_hashes[name] = sha(fpath)

    res_json = json.loads(subprocess.check_output([str(a.client.resolve()), str(asset), str(in_dir), str(out_dir)]))
    pred = np.fromfile(out_dir / "fields.bin", dtype="<f4").reshape(gold.shape)
    if not np.isfinite(pred).all():
        raise ValueError("Nonfinite DoMINO output")

    diff = pred.astype("d") - gold.astype("d")
    case = dict(
        domain=a.domain,
        grid_resolution=cfg["model_parameters"]["interp_res"],
        points=int(gold.shape[1]),
        synthetic_normalized=True,
        input_sha256=in_hashes,
        output_sha256=sha(out_dir / "fields.bin"),
        swift_timing_ms=dict(load_ms=res_json["load_ms"], run_ms=res_json["run_ms"]),
        mae=float(np.abs(diff).mean()),
        max_abs=float(np.abs(diff).max()),
        relative_l2=float(np.linalg.norm(diff) / max(np.linalg.norm(gold.astype("d")), 1e-12)),
        per_channel_mae=[float(np.abs(diff[0, :, c]).mean()) for c in range(gold.shape[-1])],
    )
    report = dict(
        domain=a.domain,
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
