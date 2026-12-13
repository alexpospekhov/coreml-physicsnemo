"""Verify TopoDiff, DistributedAFNO, SwinRNN, and VFGNLearnedSimulator in Swift MLX (CPU + GPU forward & VJP)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.numpy import load_file as np_load_file
from safetensors.torch import save_file as torch_save_file

from physicsnemo.models.topodiff import TopoDiff
from physicsnemo.models.swinvrnn import SwinRNN
from physicsnemo.models.vfgn import graph_network_modules as vfgn_mod


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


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
            assert got.shape == ref.shape and got.dtype == ref.dtype, f"{name} {k}: {got.shape}/{got.dtype} vs {ref.shape}/{ref.dtype}"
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
    args = p.parse_args()
    client = args.client.resolve()
    torch.set_num_threads(2)
    atol, rtol = 5e-5, 2e-4
    all_rows = []

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        # 1. TopoDiff
        torch.manual_seed(1493)
        td = TopoDiff(
            img_resolution=8, in_channels=5, out_channels=2,
            model_channels=64, channel_mult=[1, 2], channel_mult_emb=2,
            num_blocks=1, attn_resolutions=[4], dropout=0.0,
        ).eval()
        x = torch.randn(1, 2, 8, 8, requires_grad=True)
        cons = torch.randn(1, 3, 8, 8, requires_grad=True)
        ts = torch.randn(1)
        y = td(x, cons, ts)
        probe = torch.randn_like(y) / (y.numel() ** 0.5)
        (y * probe).sum().backward()
        tkeys = [k for k, par in td.named_parameters() if par.grad is not None]
        exp = {"output": y.detach().numpy(), "inputGradient": x.grad.detach().numpy(), "imgLRGradient": cons.grad.detach().numpy()}
        for k, par in td.named_parameters():
            if par.grad is not None:
                exp["gradient." + k] = par.grad.detach().numpy()
        td_cfg = dict(
            variant="TopoDiff", imgResolution=[8, 8], inChannels=5, outChannels=2,
            labelDim=0, augmentDim=0, modelChannels=64, channelMult=[1, 2],
            channelMultEmb=2, numBlocks=1, attnResolutions=[4],
            embeddingType="positional", channelMultNoise=1,
            encoderType="standard", decoderType="standard",
            resampleFilter=[1, 1], additivePosEmbed=False,
            bottleneckAttention=True, act="silu",
            posEmbdChannels=0, leadTimeChannels=0, leadTimeSteps=0,
            probChannels=[], channelsPerHead=64,
        )
        f = root / "topodiff"; f.mkdir()
        all_rows += verify_case(
            client, "diffusion-unet-check", f, td_cfg, td.state_dict(),
            dict(x=x, img_lr=cons, noise_labels=ts, probe=probe),
            tkeys, exp, "topodiff", "TopoDiff", atol, rtol,
        )

        # 2. DistributedAFNO (1-rank gloo model_parallel group on macOS CPU)
        os.environ["RANK"] = "0"
        os.environ["WORLD_SIZE"] = "1"
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = "29517"
        os.environ["LOCAL_RANK"] = "0"
        import torch.distributed as dist
        _orig_init_pg = dist.init_process_group
        def _mac_init_pg(*pargs, **pkwargs):
            if pkwargs.get("backend") == "gloo" or (pargs and pargs[0] == "gloo"):
                pkwargs.pop("device_id", None)
            return _orig_init_pg(*pargs, **pkwargs)
        dist.init_process_group = _mac_init_pg
        from physicsnemo.distributed import DistributedManager
        if not DistributedManager.is_initialized():
            DistributedManager.initialize()
            DistributedManager.create_process_subgroup("model_parallel", 1)
        from physicsnemo.models.afno.distributed import DistributedAFNO
        from physicsnemo.models.afno.distributed import afno as dafno_mod

        # Upstream PhysicsNeMo 2.1.1 bug in DistributedBlock.forward: when
        # input_is_matmul_parallel=True and output_is_matmul_parallel=False (the final block),
        # `scatter_shapes` is never assigned before `gather_from_parallel_region`.
        def _fixed_dist_block_fwd(self, x):
            if not self.input_is_matmul_parallel:
                scatter_shapes = dafno_mod.compute_split_shapes(x.shape[1], DistributedManager().group_size("model_parallel"))
                x = dafno_mod.scatter_to_parallel_region(x, dim=1, group="model_parallel")
            else:
                scatter_shapes = dafno_mod.compute_split_shapes(
                    x.shape[1] * DistributedManager().group_size("model_parallel"),
                    DistributedManager().group_size("model_parallel"),
                )
            residual = x
            x = self.norm1(x)
            x = self.filter(x)
            if self.double_skip:
                x = x + residual
                residual = x
            x = self.norm2(x)
            x = self.mlp(x)
            x = self.drop_path(x)
            x = x + residual
            if not self.output_is_matmul_parallel:
                x = dafno_mod.gather_from_parallel_region(x, dim=1, shapes=scatter_shapes, group="model_parallel")
            return x
        dafno_mod.DistributedBlock.forward = _fixed_dist_block_fwd

        torch.manual_seed(1494)
        dafno = DistributedAFNO(
            inp_shape=(16, 16), in_channels=3, out_channels=2,
            patch_size=4, embed_dim=16, depth=2, num_blocks=4,
        ).eval()
        x = torch.randn(2, 3, 16, 16, requires_grad=True)
        y = dafno(x)
        probe = torch.randn_like(y) / (y.numel() ** 0.5)
        (y * probe).sum().backward()
        tkeys = [k for k, par in dafno.named_parameters() if par.grad is not None]
        exp = {"output": y.detach().numpy(), "inputGradient": x.grad.detach().numpy()}
        for k, par in dafno.named_parameters():
            if par.grad is not None:
                exp["gradient." + k] = par.grad.detach().numpy()
        dafno_cfg = dict(
            inpShape=[16, 16], patchSize=[4, 4], inChannels=3, outChannels=2,
            embedDim=16, depth=2, mlpRatio=4.0, numBlocks=4,
            sparsityThreshold=0.01, hardThresholdingFraction=1.0,
        )
        f = root / "distributed-afno"; f.mkdir()
        all_rows += verify_case(
            client, "dist-afno-check", f, dafno_cfg, dafno.state_dict(),
            dict(x=x, probe=probe),
            tkeys, exp, "distributed-afno", "DistributedAFNO", atol, rtol,
        )

        # 3. SwinRNN
        torch.manual_seed(1495)
        swin = SwinRNN(
            img_size=(2, 16, 16), patch_size=(2, 1, 1),
            in_chans=4, out_chans=4, embed_dim=8,
            num_groups=2, num_heads=2, window_size=2,
        ).eval()
        x = torch.randn(1, 4, 2, 16, 16, requires_grad=True)
        y = swin(x)
        probe = torch.randn_like(y) / (y.numel() ** 0.5)
        (y * probe).sum().backward()
        tkeys = [k for k, par in swin.named_parameters() if par.grad is not None]
        exp = {"output": y.detach().numpy(), "inputGradient": x.grad.detach().numpy()}
        for k, par in swin.named_parameters():
            if par.grad is not None:
                exp["gradient." + k] = par.grad.detach().numpy()
        swin_cfg = dict(
            imgSize=[2, 16, 16], patchSize=[2, 1, 1],
            inChans=4, outChans=4, embedDim=8,
            numGroups=2, numHeads=2, windowSize=2,
        )
        f = root / "swinrnn"; f.mkdir()
        all_rows += verify_case(
            client, "swinrnn-check", f, swin_cfg, swin.state_dict(),
            dict(x=x, probe=probe),
            tkeys, exp, "swinrnn", "SwinRNN", atol, rtol,
        )

        # 4. VFGN (pure PyTorch scatter shim for missing torch_scatter binary on macOS)
        def _pure_scatter(src, index, dim=0, out=None, dim_size=None, reduce="sum"):
            assert dim == 0 and reduce in ("add", "sum")
            out_t = torch.zeros((dim_size, src.shape[1]), dtype=src.dtype, device=src.device)
            return out_t.index_add(0, index.long(), src)

        vfgn_mod._torch_scatter = SimpleNamespace(scatter=_pure_scatter)
        # Bypass require_version_spec wrapper on NodeBlock.forward for local macOS verification
        orig_nb_fwd = vfgn_mod.NodeBlock.forward.__wrapped__ if hasattr(vfgn_mod.NodeBlock.forward, "__wrapped__") else vfgn_mod.NodeBlock.forward
        vfgn_mod.NodeBlock.forward = orig_nb_fwd

        torch.manual_seed(1496)
        stats = {
            "velocity": SimpleNamespace(mean=torch.tensor([0.1, -0.2, 0.05]), std=torch.tensor([0.5, 0.4, 0.6])),
            "acceleration": SimpleNamespace(mean=torch.tensor([-0.01, 0.02, 0.0]), std=torch.tensor([0.2, 0.25, 0.3])),
        }
        vfgn = vfgn_mod.VFGNLearnedSimulator(
            num_dimensions=3, num_seq=5, num_particle_types=3,
            particle_type_embedding_size=8, normalization_stats=stats,
            connectivity_param=0.5,
        ).eval()
        # Use smaller latent/steps for quick deterministic CPU+GPU test while preserving exact VFGNLearnedSimulator class
        n_nodes = 12
        senders = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 2, 5, 8], dtype=torch.int32)
        receivers = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 3, 6, 9, 11], dtype=torch.int32)
        pos_seq = torch.randn(n_nodes, 5, 3, dtype=torch.float32, requires_grad=True)
        noise = torch.randn(n_nodes, 5, 3, dtype=torch.float32) * 0.05
        next_pos = torch.randn(n_nodes, 3, dtype=torch.float32)
        p_types = torch.randint(0, 3, (n_nodes,), dtype=torch.int64)
        n_part = torch.tensor([n_nodes], dtype=torch.int32)
        n_edge = torch.tensor([len(senders)], dtype=torch.int32)

        # Warm forward to instantiate dynamic `lin_s` layers before freezing state_dict
        with torch.no_grad():
            _ = vfgn(next_pos, noise, pos_seq.detach(), n_part, n_edge, senders, receivers, 1, particle_types=p_types)
        vfgn.zero_grad()
        pred, target = vfgn(next_pos, noise, pos_seq, n_part, n_edge, senders, receivers, 1, particle_types=p_types)
        probe = torch.randn_like(pred) / (pred.numel() ** 0.5)
        (pred * probe).sum().backward()
        tkeys = [k for k, par in vfgn.named_parameters() if par.grad is not None]
        exp = {
            "output": pred.detach().numpy(),
            "inputGradient": pos_seq.grad.detach().numpy(),
        }
        # Note: upstream VFGNLearnedSimulator.forward validates next_positions.ndim == 2
        # then adds (N, D) + (N, 1, D) which accidentally broadcasts target to (N, N, D);
        # compute the exact per-node target from _inverse_decoder_postprocessor on (N, 1, D).
        adj = (next_pos + noise[:, -1]).unsqueeze(1)
        exp["target"] = vfgn._inverse_decoder_postprocessor(adj, (pos_seq + noise).detach()).detach().numpy()
        for k, par in vfgn.named_parameters():
            if par.grad is not None:
                exp["gradient." + k] = par.grad.detach().numpy()
        vfgn_cfg = dict(
            numDimensions=3, numSeq=5, numParticleTypes=3,
            particleTypeEmbeddingSize=8, connectivityParam=0.5,
            latentSize=128, mlpHiddenSize=128, mlpNumHiddenLayers=2,
            numMessagePassingSteps=10,
            velocityMean=stats["velocity"].mean.tolist(),
            velocityStd=stats["velocity"].std.tolist(),
            accelerationMean=stats["acceleration"].mean.tolist(),
            accelerationStd=stats["acceleration"].std.tolist(),
        )
        f = root / "vfgn"; f.mkdir()
        all_rows += verify_case(
            client, "vfgn-check", f, vfgn_cfg, vfgn.state_dict(),
            dict(
                next_positions=next_pos,
                position_sequence_noise=noise,
                position_sequence=pos_seq,
                senders=senders,
                receivers=receivers,
                particle_types=p_types.to(torch.int32),
                probe=probe,
            ),
            tkeys, exp, "vfgn", "VFGN", atol, rtol,
        )

    args.receipt.write_text(json.dumps(dict(
        clientSHA256=digest(client),
        torch=torch.__version__,
        atol=atol,
        rtol=rtol,
        results=all_rows,
    ), indent=2, allow_nan=False) + "\n")
    print(f"ALL 4 BATCH-A ARCHITECTURES (TopoDiff, DistributedAFNO, SwinRNN, VFGN) PASSED!")


if __name__ == "__main__":
    main()
