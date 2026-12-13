"""Offline export and independent PyTorch reference for the two pinned DrivAerML models.
The NVIDIA v2.1.1 Transolver implementation is the independent reference.
The native client accepts the original Apple Surface packing (5+3) and Volume (2+7).
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import zipfile

PINNED = {
    "surface": ("eb98f399a050a8f8a24919335c61642e4a835bd4044f7e21abec231aa31fd82c", 6, 4),
    "volume": ("436804a02c1fe4cc3f70072826df933a39b0e98bc88bd4edf231eeb1d10e55d3", 7, 5),
}
REVISION = "96477aeb86d24c26ccf0797bca1b3851268017d0"


def load_reference(path, domain):
    data = path.read_bytes()
    sha, embedding, outputs = PINNED[domain]
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError("Checkpoint SHA-256 differs from the pinned upstream artifact")
    import torch
    from physicsnemo.models.transolver import Transolver

    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        args = json.loads(archive.read("args.json"))["__args__"]
        if (args["functional_dim"], args["embedding_dim"], args["out_dim"]) != (2, embedding, outputs):
            raise ValueError("Wrong domain or checkpoint dimensions")
        state = torch.load(io.BytesIO(archive.read("model.pt")), map_location="cpu", weights_only=True)
    model = Transolver(**args).eval()
    model.load_state_dict(state, strict=True)
    return model


def reference_case(model, case, domain):
    import numpy as np
    import torch

    if case["domain"] != domain:
        raise ValueError("Case and checkpoint domains differ")
    points = np.asarray(case["pointsMetres"], dtype=np.float32).reshape(-1, 3)
    normals = np.asarray(case["normals"], dtype=np.float32).reshape(points.shape)
    centers = np.asarray(case["stlCentreMetres"], dtype=np.float32).reshape(1, 3)
    positions = (points - centers) / np.array([12, 4.5, 3.25], dtype=np.float32)
    parts = [positions]
    if domain == "volume":
        parts.append(np.asarray(case["signedDistanceScaled"], dtype=np.float32).reshape(-1, 1))
    parts.append(normals)
    emb = np.concatenate(parts, axis=1)
    fx = np.tile(np.array([case["airDensity"], case["inletSpeed"]], dtype=np.float32), (len(points), 1))
    blocks = case["blockSizes"]
    if len(points) != len(case["pointIDs"]) or any(type(n) is not int or n <= 0 for n in blocks) or sum(blocks) != len(points):
        raise ValueError("Invalid reference attention contexts")
    outputs, start = [], 0
    with torch.inference_mode():
        for n in blocks:
            x = torch.from_numpy(fx[None, start:start+n])
            e = torch.from_numpy(emb[None, start:start+n])
            result = model(x, embedding=e)
            if result.shape != (1, n, PINNED[domain][2]) or not torch.isfinite(result).all():
                raise ValueError("Invalid reference output")
            outputs.append(result.numpy().reshape(-1))
            start += n
    return np.concatenate(outputs)


def fixed_graph(model, points):
    """Express the upstream non-TE irregular-mesh attention with fixed shape operations."""
    import torch

    class Fixed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.source = model

        def forward(self, fx, embedding):
            value = self.source.preprocess(torch.cat((embedding, fx), dim=-1))
            for block in self.source.blocks:
                attn = block.Attn
                x = block.ln_1(value)
                dims = (1, points, attn.heads, attn.dim_head)
                px = attn.in_project_x(x).reshape(dims)
                values = attn.in_project_fx(x).reshape(dims)
                weights = (attn.in_project_slice(px) / attn.temperature.clamp(0.5, 5.0)).softmax(-1)
                normalized = weights / (weights.sum(1, keepdim=True) + 0.01)
                tokens = normalized.permute(0, 2, 3, 1) @ values.permute(0, 2, 1, 3)
                q, k, v = attn.qkv_project(tokens).chunk(3, dim=-1)
                scores = (q @ k.transpose(-2, -1)) * (attn.dim_head ** -0.5)
                attended = scores.softmax(-1) @ v
                out = (weights.permute(0, 2, 1, 3) @ attended).transpose(1, 2).reshape(1, points, -1)
                value = value + attn.out_linear(out)
                value = value + block.ln_mlp1(value)
                if block.last_layer:
                    value = block.ln_mlp2(value)
            return value

    return Fixed().eval()


def export(model, domain, points, output):
    import coremltools as ct
    import numpy as np
    import torch

    if points < 2 or output.suffix != ".mlpackage":
        raise ValueError("Export requires at least two points and an .mlpackage destination")
    converted = fixed_graph(model, points)
    generator = torch.Generator().manual_seed(1483)
    with torch.inference_mode():
        for _ in range(3):
            width = PINNED[domain][1]
            emb = torch.randn(1, points, width, generator=generator)
            fx = torch.tensor([1.205, 30.0]).reshape(1, 1, 2).repeat(1, points, 1)
            if domain == "surface":
                native_fx = torch.cat((emb[..., 3:], fx), dim=-1)
                native_emb = emb[..., :3].contiguous()
            else:
                native_fx, native_emb = fx, emb
            expected = model(fx, embedding=emb)
            actual = converted(native_fx, native_emb)
            torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
        traced = torch.jit.trace(converted, (native_fx, native_emb))
        torch.testing.assert_close(traced(native_fx, native_emb), expected, atol=1e-4, rtol=1e-4)
    package = ct.convert(traced, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS14,
                         compute_precision=ct.precision.FLOAT16,
                         inputs=[ct.TensorType(name=name, shape=tensor.shape, dtype=np.float16)
                                 for name, tensor in (("fx", native_fx), ("embedding", native_emb))],
                         outputs=[ct.TensorType(name=domain + "_fields", dtype=np.float16)])
    package.user_defined_metadata["upstream_revision"] = REVISION
    package.user_defined_metadata["checkpoint_sha256"] = PINNED[domain][0]
    package.user_defined_metadata["attention_block_size"] = str(points)
    package.license = "NVIDIA Open Model License (upstream trained weights)"
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        candidate = Path(work) / output.name
        package.save(str(candidate))
        os.rename(candidate, output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=["reference", "export"])
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--domain", choices=PINNED, required=True)
    p.add_argument("--case", type=Path, help="Prepared JSON case for the reference operation")
    p.add_argument("--block", type=int, default=1024)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error("Choose a new destination")
    if a.operation == "reference" and not a.case:
        p.error("reference requires --case")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    source = load_reference(a.checkpoint, a.domain)
    if a.operation == "export":
        export(source, a.domain, a.block, a.output)
    else:
        raw = a.case.read_bytes()
        case = json.loads(raw)
        case["referenceStandardized"] = reference_case(source, case, a.domain).tolist()
        case.setdefault("provenance", {}).update(referenceCheckpointSHA256=PINNED[a.domain][0],
                                                referenceInputSHA256=hashlib.sha256(raw).hexdigest())
        with a.output.open("x") as out:
            out.write(json.dumps(case, separators=(",", ":"), allow_nan=False) + "\n")
