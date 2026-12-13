"""Export trained GeoTransolver Surface/Volume checkpoints to Core AI .aimodel and verify via Swift."""
import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from physicsnemo.experimental.models.geotransolver.geotransolver import GeoTransolver
from coreai_torch import TorchConverter, get_decomp_table


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_geotransolver(ckpt: Path):
    with zipfile.ZipFile(ckpt) as z:
        doc = json.loads(z.read("args.json"))
        cfg = doc["__args__"]
        model = GeoTransolver(**cfg).eval()
        with z.open("model.pt") as f:
            sd = torch.load(f, map_location="cpu", weights_only=True)
        model.load_state_dict(sd, strict=True)
    return model, cfg


def gather_neighbors(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather (B, Q, K, 3) neighbor coordinates from points (B, P, 3) with -1 masked to 0."""
    valid = (idx >= 0).unsqueeze(-1).to(points.dtype)
    safe = torch.clamp(idx, min=0).long()
    B, Q, K = safe.shape
    flat = safe.reshape(B, Q * K)
    # Batch size 1 indexing
    gathered = torch.index_select(points[0], 0, flat[0]).reshape(B, Q, K, 3)
    return gathered * valid


class GeoTransolverExport(nn.Module):
    """Exact GeoTransolver graph taking precomputed ball-query index tables (matching Warp BQWarp)."""

    def __init__(self, model: GeoTransolver, ks: list[int]):
        super().__init__()
        self.model = model
        self.ks = list(ks)

    def forward(
        self,
        local_embedding: torch.Tensor,
        local_positions: torch.Tensor,
        geometry: torch.Tensor,
        global_embedding: torch.Tensor,
        ctx_indices: torch.Tensor,
        loc_indices: torch.Tensor,
    ) -> torch.Tensor:
        cb = self.model.context_builder
        extractor = cb.local_extractors[0]

        ctx_parts = []
        loc_parts = []
        offset = 0
        for proc, tok, k in zip(extractor.processors, extractor.tokenizers, self.ks, strict=True):
            # Context pathway: bq_warp(local_positions, geometry) gathers from local_positions
            c_idx = ctx_indices[:, :, offset : offset + k]
            c_nbr = gather_neighbors(local_positions, c_idx).reshape(geometry.shape[0], geometry.shape[1], k * 3)
            ctx_parts.append(tok(torch.tanh(proc.mlp(c_nbr))))
            # Local pathway: bq_warp(geometry, local_positions) gathers from geometry
            l_idx = loc_indices[:, :, offset : offset + k]
            l_nbr = gather_neighbors(geometry, l_idx).reshape(local_positions.shape[0], local_positions.shape[1], k * 3)
            loc_parts.append(torch.tanh(proc.mlp(l_nbr)))
            offset += k

        ctx_parts.append(cb.geometry_tokenizer(geometry))
        ctx_parts.append(cb.global_tokenizer(global_embedding))
        embedding_states = torch.cat(ctx_parts, dim=-1)
        local_bq = torch.cat(loc_parts, dim=-1)

        x = [torch.cat([self.model.preprocess[0](local_embedding), local_bq], dim=-1)]
        for block in self.model.blocks:
            x = block(tuple(x), embedding_states)
        return self.model.ln_mlp_out[0](x[0])


def compute_warp_indices(model: GeoTransolver, local_positions: torch.Tensor, geometry: torch.Tensor):
    extractor = model.context_builder.local_extractors[0]
    ctx_list, loc_list = [], []
    with torch.no_grad():
        for proc in extractor.processors:
            c_idx, c_pts = proc.bq_warp(local_positions, geometry)
            c_idx = c_idx.to(torch.int32)
            c_idx = torch.where((c_idx == 0) & (c_pts.abs().sum(dim=-1) == 0), torch.tensor(-1, dtype=torch.int32), c_idx)
            l_idx, l_pts = proc.bq_warp(geometry, local_positions)
            l_idx = l_idx.to(torch.int32)
            l_idx = torch.where((l_idx == 0) & (l_pts.abs().sum(dim=-1) == 0), torch.tensor(-1, dtype=torch.int32), l_idx)
            ctx_list.append(c_idx)
            loc_list.append(l_idx)
    return torch.cat(ctx_list, dim=-1), torch.cat(loc_list, dim=-1)


def make_inputs(cfg: dict, n_points: int = 1024, seed: int = 1496):
    gen = torch.Generator().manual_seed(seed)
    local_embedding = torch.randn((1, n_points, cfg["functional_dim"]), generator=gen)
    local_positions = torch.randn((1, n_points, 3), generator=gen) * 1.5
    geometry = local_positions.clone()
    global_embedding = torch.tensor([[[1.225, 30.0]]], dtype=torch.float32)
    return local_embedding, local_positions, geometry, global_embedding


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("domain", choices=["surface", "volume"])
    p.add_argument("mode", choices=["export", "check"])
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--client", type=Path)
    p.add_argument("--points", type=int, default=1024)
    a = p.parse_args()
    torch.set_num_threads(4)

    asset = a.out / f"GeoTransolver-{a.domain.title()}.aimodel"
    model, cfg = load_geotransolver(a.checkpoint)
    ks = cfg["neighbors_in_radius"]
    le, lp, geo, glob = make_inputs(cfg, n_points=a.points, seed=1496 if a.domain == "surface" else 1497)
    ctx_idx, loc_idx = compute_warp_indices(model, lp, geo)
    wrapper = GeoTransolverExport(model, ks).eval()

    if a.mode == "export":
        a.out.mkdir(parents=True, exist_ok=True)
        # Verify export wrapper matches original GeoTransolver with Warp BQWarp bit-for-bit
        with torch.inference_mode():
            ref = model(le, local_positions=lp, global_embedding=glob, geometry=geo)
            wrapped = wrapper(le, lp, geo, glob, ctx_idx, loc_idx)
            diff = (ref - wrapped).abs().max().item()
        print(f"GeoTransolver-{a.domain} wrapper max_abs vs Warp: {diff:.3e}", flush=True)
        if diff > 1e-5:
            raise ValueError(f"Wrapper mismatch: {diff}")
        with torch.no_grad():
            ep = torch.export.export(wrapper, (le, lp, geo, glob, ctx_idx, loc_idx)).run_decompositions(get_decomp_table())
            TorchConverter().add_exported_program(
                ep,
                input_names=["local_embedding", "local_positions", "geometry", "global_embedding", "ctx_indices", "loc_indices"],
                output_names=["fields"],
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

    tensors = {
        "local_embedding": le.numpy().astype("<f4"),
        "local_positions": lp.numpy().astype("<f4"),
        "geometry": geo.numpy().astype("<f4"),
        "global_embedding": glob.numpy().astype("<f4"),
        "ctx_indices": ctx_idx.numpy().astype("<i4"),
        "loc_indices": loc_idx.numpy().astype("<i4"),
    }
    in_hashes = {}
    for name, arr in tensors.items():
        fpath = in_dir / f"{name}.bin"
        arr.tofile(fpath)
        in_hashes[name] = sha(fpath)

    # Run PyTorch reference and free model before Swift
    with torch.inference_mode():
        gold = model(le, local_positions=lp, global_embedding=glob, geometry=geo).numpy()
    n_params = sum(p.numel() for p in model.parameters())
    del model, wrapper

    res_json = json.loads(subprocess.check_output([str(a.client.resolve()), str(asset), str(in_dir), str(out_dir)]))
    pred = np.fromfile(out_dir / "fields.bin", dtype="<f4").reshape(gold.shape)
    if not np.isfinite(pred).all():
        raise ValueError("Nonfinite GeoTransolver output")

    diff = pred.astype("d") - gold.astype("d")
    case = dict(
        domain=a.domain,
        points=a.points,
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
        config=cfg,
        asset_files={str(f.relative_to(asset)): sha(f) for f in sorted(asset.rglob("*")) if f.is_file()},
        signature=json.loads((a.out / "inspect.json").read_text())["summary"]["functions"],
        cases=[case],
    )
    (a.out / "receipt.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(case, indent=2))


if __name__ == "__main__":
    main()
