"""Generate PyTorch references and verify all six PhysicsNeMo diffusion/regression U-Nets in Swift MLX on CPU and GPU."""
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

from physicsnemo.models.diffusion_unets import (
    CorrDiffRegressionUNet,
    DhariwalUNet,
    SongUNet,
    SongUNetPosEmbd,
    SongUNetPosLtEmbd,
    StormCastUNet,
)


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build_cases():
    cases = []

    # 1. SongUNet (standard + positional + attention + additive_pos_embed + class/augment)
    cases.append((
        "song-standard",
        "SongUNet",
        lambda: SongUNet(
            img_resolution=8, in_channels=4, out_channels=3,
            label_dim=2, augment_dim=2, model_channels=8,
            channel_mult=[1, 2], channel_mult_emb=2, num_blocks=1,
            attn_resolutions=[4], dropout=0.0, embedding_type="positional",
            encoder_type="standard", decoder_type="standard",
            resample_filter=[1, 1], additive_pos_embed=True,
        ),
        dict(
            variant="SongUNet", imgResolution=[8, 8], inChannels=4, outChannels=3,
            labelDim=2, augmentDim=2, modelChannels=8, channelMult=[1, 2],
            channelMultEmb=2, numBlocks=1, attnResolutions=[4],
            embeddingType="positional", channelMultNoise=1,
            encoderType="standard", decoderType="standard",
            resampleFilter=[1, 1], additivePosEmbed=True,
            bottleneckAttention=True, act="silu",
            posEmbdChannels=0, leadTimeChannels=0, leadTimeSteps=0,
            probChannels=[], channelsPerHead=64,
        ),
        dict(x_shape=(2, 4, 8, 8), has_noise=True, label_dim=2, augment_dim=2),
    ))

    # 2. SongUNet (residual encoder + skip decoder + fourier embedding + [1,3,3,1] resample)
    cases.append((
        "song-residual-skip-fourier",
        "SongUNet",
        lambda: SongUNet(
            img_resolution=8, in_channels=4, out_channels=3,
            model_channels=8, channel_mult=[1, 2], channel_mult_emb=2,
            num_blocks=1, attn_resolutions=[4], dropout=0.0,
            embedding_type="fourier", encoder_type="residual",
            decoder_type="skip", resample_filter=[1, 3, 3, 1],
        ),
        dict(
            variant="SongUNet", imgResolution=[8, 8], inChannels=4, outChannels=3,
            labelDim=0, augmentDim=0, modelChannels=8, channelMult=[1, 2],
            channelMultEmb=2, numBlocks=1, attnResolutions=[4],
            embeddingType="fourier", channelMultNoise=1,
            encoderType="residual", decoderType="skip",
            resampleFilter=[1, 3, 3, 1], additivePosEmbed=False,
            bottleneckAttention=True, act="silu",
            posEmbdChannels=0, leadTimeChannels=0, leadTimeSteps=0,
            probChannels=[], channelsPerHead=64,
        ),
        dict(x_shape=(2, 4, 8, 8), has_noise=True),
    ))

    # 3. SongUNetPosEmbd (sinusoidal positional embedding + skip encoder)
    cases.append((
        "song-pos-embd",
        "SongUNetPosEmbd",
        lambda: SongUNetPosEmbd(
            img_resolution=8, in_channels=4 + 4, out_channels=3,
            model_channels=8, channel_mult=[1, 2], channel_mult_emb=2,
            num_blocks=1, attn_resolutions=[4], dropout=0.0,
            embedding_type="positional", encoder_type="skip",
            decoder_type="standard", gridtype="sinusoidal", N_grid_channels=4,
        ),
        dict(
            variant="SongUNetPosEmbd", imgResolution=[8, 8], inChannels=8, outChannels=3,
            labelDim=0, augmentDim=0, modelChannels=8, channelMult=[1, 2],
            channelMultEmb=2, numBlocks=1, attnResolutions=[4],
            embeddingType="positional", channelMultNoise=1,
            encoderType="skip", decoderType="standard",
            resampleFilter=[1, 1], additivePosEmbed=False,
            bottleneckAttention=True, act="silu",
            posEmbdChannels=4, leadTimeChannels=0, leadTimeSteps=0,
            probChannels=[], channelsPerHead=64,
        ),
        dict(x_shape=(2, 4, 8, 8), has_noise=True),
    ))

    # 4. SongUNetPosLtEmbd (learnable pos + lead-time embedding + prob_channels softmax)
    cases.append((
        "song-pos-lt-embd",
        "SongUNetPosLtEmbd",
        lambda: SongUNetPosLtEmbd(
            img_resolution=8, in_channels=4 + 2 + 2, out_channels=4,
            model_channels=8, channel_mult=[1, 2], channel_mult_emb=2,
            num_blocks=1, attn_resolutions=[4], dropout=0.0,
            embedding_type="positional", gridtype="learnable", N_grid_channels=2,
            lead_time_channels=2, lead_time_steps=3, prob_channels=[2, 3],
        ),
        dict(
            variant="SongUNetPosLtEmbd", imgResolution=[8, 8], inChannels=8, outChannels=4,
            labelDim=0, augmentDim=0, modelChannels=8, channelMult=[1, 2],
            channelMultEmb=2, numBlocks=1, attnResolutions=[4],
            embeddingType="positional", channelMultNoise=1,
            encoderType="standard", decoderType="standard",
            resampleFilter=[1, 1], additivePosEmbed=False,
            bottleneckAttention=True, act="silu",
            posEmbdChannels=2, leadTimeChannels=2, leadTimeSteps=3,
            probChannels=[2, 3], channelsPerHead=64,
        ),
        dict(x_shape=(2, 4, 8, 8), has_noise=True, lead_time_steps=3),
    ))

    # 5. CorrDiffRegressionUNet (wraps SongUNetPosEmbd with x + img_lr concat)
    cases.append((
        "corrdiff-regression-unet",
        "CorrDiffRegressionUNet",
        lambda: CorrDiffRegressionUNet(
            img_resolution=8, img_in_channels=2 + 3, img_out_channels=3,
            model_type="SongUNetPosEmbd", model_channels=8, channel_mult=[1, 2],
            channel_mult_emb=2, num_blocks=1, attn_resolutions=[4], dropout=0.0,
            embedding_type="zero", gridtype="linear", N_grid_channels=2,
        ),
        dict(
            variant="CorrDiffRegressionUNet", wrappedVariant="SongUNetPosEmbd",
            imgResolution=[8, 8], inChannels=8, outChannels=3,
            labelDim=0, augmentDim=0, modelChannels=8, channelMult=[1, 2],
            channelMultEmb=2, numBlocks=1, attnResolutions=[4],
            embeddingType="zero", channelMultNoise=1,
            encoderType="standard", decoderType="standard",
            resampleFilter=[1, 1], additivePosEmbed=False,
            bottleneckAttention=True, act="silu",
            posEmbdChannels=2, leadTimeChannels=0, leadTimeSteps=0,
            probChannels=[], channelsPerHead=64,
        ),
        dict(x_shape=(2, 3, 8, 8), lr_shape=(2, 3, 8, 8)),
    ))

    # 6. StormCastUNet (wraps SongUNet with zero noise embedding)
    cases.append((
        "stormcast-unet",
        "StormCastUNet",
        lambda: StormCastUNet(
            img_resolution=8, img_in_channels=4, img_out_channels=3,
            model_type="SongUNet", model_channels=8, channel_mult=[1, 2],
            channel_mult_emb=2, num_blocks=1, attn_resolutions=[4], dropout=0.0,
            embedding_type="zero",
        ),
        dict(
            variant="StormCastUNet", wrappedVariant="SongUNet",
            imgResolution=[8, 8], inChannels=4, outChannels=3,
            labelDim=0, augmentDim=0, modelChannels=8, channelMult=[1, 2],
            channelMultEmb=2, numBlocks=1, attnResolutions=[4],
            embeddingType="zero", channelMultNoise=1,
            encoderType="standard", decoderType="standard",
            resampleFilter=[1, 1], additivePosEmbed=False,
            bottleneckAttention=True, act="silu",
            posEmbdChannels=0, leadTimeChannels=0, leadTimeSteps=0,
            probChannels=[], channelsPerHead=64,
        ),
        dict(x_shape=(2, 4, 8, 8)),
    ))

    # 7. DhariwalUNet (adaptive_scale=True, channels_per_head=64, multi-head attn)
    cases.append((
        "dhariwal-unet",
        "DhariwalUNet",
        lambda: DhariwalUNet(
            img_resolution=8, in_channels=4, out_channels=3,
            label_dim=2, augment_dim=2, model_channels=64,
            channel_mult=[1, 2], channel_mult_emb=2, num_blocks=1,
            attn_resolutions=[4], dropout=0.0,
        ),
        dict(
            variant="DhariwalUNet", imgResolution=[8, 8], inChannels=4, outChannels=3,
            labelDim=2, augmentDim=2, modelChannels=64, channelMult=[1, 2],
            channelMultEmb=2, numBlocks=1, attnResolutions=[4],
            embeddingType="positional", channelMultNoise=1,
            encoderType="standard", decoderType="standard",
            resampleFilter=[1, 1], additivePosEmbed=False,
            bottleneckAttention=True, act="silu",
            posEmbdChannels=0, leadTimeChannels=0, leadTimeSteps=0,
            probChannels=[], channelsPerHead=64,
        ),
        dict(x_shape=(1, 4, 8, 8), has_noise=True, label_dim=2, augment_dim=2),
    ))

    return cases


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("client", type=Path)
    p.add_argument("receipt", type=Path)
    args = p.parse_args()

    torch.set_num_threads(2)
    atol, rtol = 3e-5, 1e-4
    rows = []

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for idx, (name, cls_name, builder, swift_cfg, spec) in enumerate(build_cases()):
            torch.manual_seed(1493 + idx)
            model = builder().eval()
            folder = root / name
            folder.mkdir()

            x = torch.randn(*spec["x_shape"], dtype=torch.float32, requires_grad=True)
            in_dict = dict(x=x.detach())
            kwargs = {}
            if spec.get("has_noise"):
                nl = torch.randn(spec["x_shape"][0], dtype=torch.float32)
                in_dict["noise_labels"] = nl
            else:
                nl = None
            if spec.get("label_dim"):
                cl = torch.randn(spec["x_shape"][0], spec["label_dim"], dtype=torch.float32)
                in_dict["class_labels"] = cl
                kwargs["class_labels"] = cl
            elif cls_name in ("SongUNet", "SongUNetPosEmbd", "SongUNetPosLtEmbd", "DhariwalUNet"):
                kwargs["class_labels"] = None
            if spec.get("augment_dim"):
                al = torch.randn(spec["x_shape"][0], spec["augment_dim"], dtype=torch.float32)
                in_dict["augment_labels"] = al
                kwargs["augment_labels"] = al
            if spec.get("lead_time_steps"):
                lt = torch.tensor([0, 2][:spec["x_shape"][0]], dtype=torch.float32)
                in_dict["lead_time_label"] = lt
                kwargs["lead_time_label"] = lt
            if spec.get("lr_shape"):
                lr = torch.randn(*spec["lr_shape"], dtype=torch.float32, requires_grad=True)
                in_dict["img_lr"] = lr.detach()
            else:
                lr = None

            if cls_name == "CorrDiffRegressionUNet":
                y = model(x, lr)
            elif cls_name == "StormCastUNet":
                y = model(x)
            else:
                y = model(x, nl, **kwargs)

            probe = torch.randn_like(y) / (y.numel() ** 0.5)
            in_dict["probe"] = probe.detach()
            (y * probe).sum().backward()

            trainable_keys = [k for k, param in model.named_parameters() if param.grad is not None]
            expected = {
                "output": y.detach().numpy(),
                "inputGradient": x.grad.detach().numpy(),
            }
            if lr is not None:
                expected["imgLRGradient"] = lr.grad.detach().numpy()
            for k, param in model.named_parameters():
                if param.grad is not None:
                    expected["gradient." + k] = param.grad.detach().numpy()

            state_dict = {k: v.detach().float().contiguous() for k, v in model.state_dict().items()}
            # Include non-persistent buffers such as sinusoidal/linear `pos_embd`
            for bk, bv in model.named_buffers():
                if bk not in state_dict and bv is not None and bv.is_floating_point():
                    state_dict[bk] = bv.detach().float().contiguous()
            state_path = folder / "state.safetensors"
            torch_save_file(state_dict, str(state_path))
            torch_save_file({k: v.detach().float().contiguous() for k, v in in_dict.items()}, str(folder / "input.safetensors"))
            (folder / "trainable_keys.json").write_text(json.dumps(trainable_keys))
            cfg_path = folder / "config.json"
            cfg_path.write_text(json.dumps(swift_cfg))

            for dev in ("cpu", "gpu"):
                out_path = folder / f"out-{dev}.safetensors"
                subprocess.run(
                    [str(args.client.resolve()), "diffusion-unet-check", str(cfg_path), str(folder), str(out_path), dev],
                    check=True,
                )
                actual = np_load_file(out_path)
                rt_state = np_load_file(folder / f"out-{dev}.state.safetensors")
                assert set(rt_state.keys()) == set(state_dict.keys())
                for k, v in state_dict.items():
                    np.testing.assert_array_equal(rt_state[k], v.numpy(), err_msg=f"{name} {dev} state {k}")
                assert set(actual.keys()) == set(expected.keys()), f"{set(actual) ^ set(expected)}"
                maxima = {}
                for k, ref in expected.items():
                    got = actual[k]
                    assert got.shape == ref.shape and got.dtype == ref.dtype, f"{name} {k}"
                    np.testing.assert_allclose(got, ref, atol=atol, rtol=rtol, err_msg=f"{name} {dev} {k}")
                    maxima[k] = float(np.max(np.abs(got - ref)))
                rows.append(dict(
                    case=name,
                    architecture=cls_name,
                    device=dev,
                    stateSHA256=digest(state_path),
                    trainableParameters=len(trainable_keys),
                    roundtripExact=True,
                    maxOutputAbs=maxima["output"],
                    maxInputGradAbs=maxima["inputGradient"],
                    maxParamGradAbs=max(v for k, v in maxima.items() if k.startswith("gradient.")),
                ))
            print(f"PASS: {name} ({cls_name}) CPU+GPU out={rows[-1]['maxOutputAbs']:.2e} pgrad={rows[-1]['maxParamGradAbs']:.2e}", flush=True)

    args.receipt.write_text(json.dumps(dict(
        clientSHA256=digest(args.client),
        torch=torch.__version__,
        atol=atol,
        rtol=rtol,
        results=rows,
    ), indent=2, allow_nan=False) + "\n")
    print(f"ALL 6 DIFFUSION U-NET ARCHITECTURES ({len(rows)} CPU/GPU RUNS) PASSED!")


if __name__ == "__main__":
    main()
