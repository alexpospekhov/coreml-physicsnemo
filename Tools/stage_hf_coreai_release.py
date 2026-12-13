"""Stage the complete Hugging Face Dataset release (`v2.0`) for PhysicsNeMo on Apple Silicon.

Hard-links all verified open-license Core AI `.aimodel` bundles (24/26 checkpoints; the 2
external-terms checkpoints remain indexed with exact SHA-256 and local conversion recipes in
`external-weights.json`), generates a `PhysicsModelCatalog`-compatible `coreai-catalog.json`,
HF Hub viewer `artifacts.jsonl`, Dataset Card `README.md`, `NOTICES.md`, `licenses/`,
`results/` receipts, `PORTING_ENGINEERING_LOG.md`, and standalone `verify.py`.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROOF = ROOT / "Docs/Compatibility"

# Canonical verified .aimodel directory for each of the 26 receipts
RECEIPT_TO_ASSET = {
    "COREAI_TRANSOLVER_SURFACE.json": ("surface-swift/Transolver-Surface.aimodel", "Transolver-Surface.aimodel", "nvidia-open-model-license", True),
    "COREAI_TRANSOLVER_VOLUME.json": ("volume-swift/Transolver-Volume.aimodel", "Transolver-Volume.aimodel", "nvidia-open-model-license", True),
    "COREAI_GEOTRANSOLVER_SURFACE.json": ("geotransolver-surface/GeoTransolver-Surface.aimodel", "GeoTransolver-Surface.aimodel", "nvidia-open-model-license", True),
    "COREAI_GEOTRANSOLVER_VOLUME.json": ("geotransolver-volume/GeoTransolver-Volume.aimodel", "GeoTransolver-Volume.aimodel", "nvidia-open-model-license", True),
    "COREAI_DOMINO_SURFACE.json": ("domino-surface/DoMINO-Surface.aimodel", "DoMINO-Surface.aimodel", "nvidia-open-model-license", True),
    "COREAI_DOMINO_VOLUME.json": ("domino-volume/DoMINO-Volume.aimodel", "DoMINO-Volume.aimodel", "nvidia-open-model-license", True),
    "COREAI_FIGCONVNET_SURFACE.json": ("figconvnet-surface/FIGConvNet-DrivAerML-Surface.aimodel", "FIGConvNet-DrivAerML-Surface.aimodel", "nvidia-open-model-license", True),
    "COREAI_FOURCASTNET_V1.json": ("fourcastnet-v1/FourCastNet-v1.aimodel", "FourCastNet-v1.aimodel", "apache-2.0", True),
    "COREAI_MODAFNO_ERA5.json": ("modafno-era5/ModAFNO-ERA5-2x2.aimodel", "ModAFNO-ERA5-2x2.aimodel", "nvidia-community-model-license", True),
    "COREAI_DLWP_ERA5.json": ("dlwp-weather/DLWP-CS64.aimodel", "DLWP-CS64.aimodel", "apache-2.0", True),
    "COREAI_STORMCAST_V1_UNET.json": ("stormcast-v1-unet/StormCast-v1-UNet.aimodel", "StormCast-v1-UNet.aimodel", "apache-2.0", True),
    "COREAI_STORMCAST_V1_EDM.json": ("stormcast-v1-edm/StormCast-v1-EDM.aimodel", "StormCast-v1-EDM.aimodel", "apache-2.0", True),
    "COREAI_STORMCAST_HIGH.json": ("stormcast-metal-separated/StormCast-CONUS-high.aimodel", "StormCast-CONUS-high.aimodel", "openmdw-1.1", True),
    "COREAI_STORMCAST_PZ_LOW.json": ("stormcast-pz-low/StormCast-CONUS-pz-low.aimodel", "StormCast-CONUS-pz-low.aimodel", "openmdw-1.1", True),
    "COREAI_STORMCAST_TQ_LOW.json": ("stormcast-tq-low/StormCast-CONUS-tq-low.aimodel", "StormCast-CONUS-tq-low.aimodel", "openmdw-1.1", True),
    "COREAI_STORMCAST_UV_LOW.json": ("stormcast-uv-low/StormCast-CONUS-uv-low.aimodel", "StormCast-CONUS-uv-low.aimodel", "openmdw-1.1", True),
    "COREAI_CORRDIFF_REA6_REGRESSION.json": ("rea6-regression-01/CorrDiff-REA6-Regression.aimodel", "CorrDiff-REA6-Regression.aimodel", "openmdw-1.1", True),
    "COREAI_CORRDIFF_REA6_DIFFUSION.json": ("rea6-diffusion-01/CorrDiff-REA6-Diffusion.aimodel", "CorrDiff-REA6-Diffusion.aimodel", "openmdw-1.1", True),
    "COREAI_CORRDIFF_REA2_REGRESSION.json": ("rea2-regression/CorrDiff-REA2-Regression.aimodel", "CorrDiff-REA2-Regression.aimodel", "openmdw-1.1", True),
    "COREAI_CORRDIFF_REA2_DIFFUSION.json": ("rea2-diffusion/CorrDiff-REA2-Diffusion.aimodel", "CorrDiff-REA2-Diffusion.aimodel", "openmdw-1.1", True),
    "COREAI_CMIP6_REGRESSION.json": ("cmip6-regression-v3/CorrDiff-CMIP6-Regression.aimodel", "CorrDiff-CMIP6-Regression.aimodel", "nvidia-open-model-license", True),
    "COREAI_CMIP6_DIFFUSION.json": ("cmip6-diffusion-v3/CorrDiff-CMIP6-Diffusion.aimodel", "CorrDiff-CMIP6-Diffusion.aimodel", "nvidia-open-model-license", True),
    "COREAI_CORRDIFF_ERA5_HRRR.json": ("corrdiff-era5-hrrr/CorrDiff-ERA5-HRRR.aimodel", "CorrDiff-ERA5-HRRR.aimodel", "openmdw-1.1", True),
    "COREAI_CORRDIFF_ERA5_HRRR_DISTIL.json": ("corrdiff-era5-hrrr-distil/CorrDiff-ERA5-HRRR-Distil.aimodel", "CorrDiff-ERA5-HRRR-Distil.aimodel", "openmdw-1.1", True),
    "COREAI_MESHGRAPH_CYLINDER.json": ("vortex-cylinder/MeshGraphNet-Cylinder.aimodel", "MeshGraphNet-Cylinder.aimodel", "ngc-fetch-recipe-only", False),
    "COREAI_PIX2PIX_FACADES.json": ("facades-01/Pix2Pix-Facades.aimodel", "Pix2Pix-Facades.aimodel", "berkeley-fetch-recipe-only", False),
}


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def link_or_copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("coreai_interop", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--licenses-from", type=Path, default=None)
    args = p.parse_args()

    out = args.out
    if out.exists():
        raise SystemExit(f"Output directory already exists: {out}")
    out.mkdir(parents=True)

    inv = json.loads((PROOF / "coreai-weight-inventory.json").read_text())
    assert inv["executed_checkpoints"] == 26 and inv["distinct_checkpoints"] == 26

    git_rev = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()

    catalog_entries = []
    artifact_rows = []
    model_summary_rows = []
    total_staged_bytes = 0

    for row in inv["checkpoints"]:
        receipt_name = row["swift_coreai_receipt"]
        src_rel, dst_name, license_id, redistributable = RECEIPT_TO_ASSET[receipt_name]
        receipt_path = PROOF / receipt_name
        receipt_doc = json.loads(receipt_path.read_text())

        # Copy receipt into results/
        dst_receipt = out / "results" / receipt_name
        link_or_copy(receipt_path, dst_receipt)
        artifact_rows.append(dict(
            path=f"results/{receipt_name}",
            kind="verification-receipt",
            model=dst_name.removesuffix(".aimodel"),
            bytes=dst_receipt.stat().st_size,
            sha256=sha256(dst_receipt),
            source=row["source"],
            revision=row["revision"],
            license="apache-2.0",
        ))

        if not redistributable:
            model_summary_rows.append((dst_name, license_id, "Fetch recipe in `external-weights.json`", receipt_name))
            continue

        src_dir = args.coreai_interop / src_rel
        if not src_dir.is_dir():
            raise FileNotFoundError(f"Missing verified .aimodel directory: {src_dir}")

        dst_dir = out / "coreai-models" / dst_name
        asset_files = []
        bundle_bytes = 0
        for f in sorted(src_dir.rglob("*")):
            if not f.is_file():
                continue
            rel_in_bundle = f.relative_to(src_dir)
            rel_in_release = Path("coreai-models") / dst_name / rel_in_bundle
            dst_file = out / rel_in_release
            link_or_copy(f, dst_file)
            digest = sha256(dst_file)
            sz = dst_file.stat().st_size
            bundle_bytes += sz
            total_staged_bytes += sz
            asset_files.append(dict(path=str(rel_in_release), sha256=digest))
            artifact_rows.append(dict(
                path=str(rel_in_release),
                kind="coreai-aimodel-file",
                model=dst_name.removesuffix(".aimodel"),
                bytes=sz,
                sha256=digest,
                source=row["source"],
                revision=row["revision"],
                license=license_id,
            ))

        catalog_entries.append(dict(
            selector=dict(
                model=dst_name.removesuffix(".aimodel"),
                task=Path(row["file"]).stem,
                checkpointSHA256=row["sha256"],
                signature="main",
                backend="coreai",
            ),
            package=f"coreai-models/{dst_name}",
            files=asset_files,
            resources=dict(
                receipt=dict(path=f"results/{receipt_name}", sha256=sha256(dst_receipt)),
            ),
        ))
        model_summary_rows.append((dst_name, license_id, f"{bundle_bytes / 1e6:.1f} MB (`coreai-models/{dst_name}`)", receipt_name))

    # Copy all remaining compatibility receipts & engineering log
    for f in sorted(PROOF.glob("*.json")) + sorted(PROOF.glob("*.tsv")) + [PROOF / "COREAI_CHECKPOINTS.md"]:
        if not f.is_file():
            continue
        dst = out / "results" / f.name
        if not dst.exists():
            link_or_copy(f, dst)
            artifact_rows.append(dict(
                path=f"results/{f.name}",
                kind="compatibility-ledger",
                model="PhysicsNeMo-2.1.1",
                bytes=dst.stat().st_size,
                sha256=sha256(dst),
                source="AppleSiliconPhysics",
                revision=git_rev,
                license="apache-2.0",
            ))

    log_src = ROOT / "Docs/PORTING_ENGINEERING_LOG.md"
    if log_src.is_file():
        dst_log = out / "PORTING_ENGINEERING_LOG.md"
        link_or_copy(log_src, dst_log)

    # Copy licenses folder if provided
    if args.licenses_from and args.licenses_from.is_dir():
        shutil.copytree(args.licenses_from, out / "licenses")

    # Write coreai-catalog.json (directly loadable by AppleSiliconPhysics `PhysicsModelCatalog`)
    catalog_doc = dict(schemaVersion=1, artifacts=catalog_entries)
    catalog_path = out / "coreai-catalog.json"
    catalog_path.write_text(json.dumps(catalog_doc, indent=2) + "\n")
    catalog_sha = sha256(catalog_path)

    # Copy NOTICES.md and external-weights.json
    shutil.copy2(ROOT / "Dataset/NOTICES.md", out / "NOTICES.md")
    ext_weights = dict(
        MeshGraphNet=dict(
            status="publisher-hosted NGC archive; convert locally to .aimodel",
            model="https://catalog.ngc.nvidia.com/orgs/nvidia/teams/modulus/models/modulus_ns_meshgraphnet",
            receipt="results/COREAI_MESHGRAPH_CYLINDER.json",
            recipe="Tools/check_coreai_meshgraph.py",
        ),
        Pix2PixUnet=dict(
            status="publisher-hosted Berkeley weights; convert locally to .aimodel",
            model="https://efrosgans.eecs.berkeley.edu/pix2pix/models-pytorch/facades_label2photo.pth",
            receipt="results/COREAI_PIX2PIX_FACADES.json",
            recipe="Tools/check_coreai_facades.py",
        ),
    )
    (out / "external-weights.json").write_text(json.dumps(ext_weights, indent=2) + "\n")

    # Write release.json
    release_doc = dict(
        schemaVersion=1,
        sdkCommit=git_rev,
        upstreamPhysicsNeMo="v2.1.1 (7e08f49f0af9af547f5834abbdcb7c486e2a4f32)",
        trainableSwiftArchitectures="32/32",
        verifiedCoreAICheckpoints="26/26",
        stagedCoreAIModels=len(catalog_entries),
        stagedCoreAIBytes=total_staged_bytes,
        coreaiCatalogSHA256=catalog_sha,
    )
    (out / "release.json").write_text(json.dumps(release_doc, indent=2) + "\n")

    # Write artifacts.jsonl
    with (out / "artifacts.jsonl").open("w") as f:
        for r in artifact_rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")

    # Write standalone verify.py
    (out / "verify.py").write_text('''"""Verify SHA-256 digests of every staged Core AI .aimodel file and receipt."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
rows = [json.loads(line) for line in (root / "artifacts.jsonl").read_text().splitlines() if line.strip()]
for row in rows:
    p = root / row["path"]
    if not p.is_file():
        raise SystemExit(f"Missing file: {row['path']}")
    with p.open("rb") as fh:
        got = hashlib.file_digest(fh, "sha256").hexdigest()
    if got != row["sha256"]:
        raise SystemExit(f"SHA-256 mismatch for {row['path']}")
rel = json.loads((root / "release.json").read_text())
cat_sha = hashlib.file_digest((root / "coreai-catalog.json").open("rb"), "sha256").hexdigest()
assert cat_sha == rel["coreaiCatalogSHA256"], "coreai-catalog.json checksum mismatch"
print(f"VERIFIED OK: {len(rows)} files ({rel['stagedCoreAIModels']} Core AI .aimodel bundles, {rel['stagedCoreAIBytes']/1e9:.2f} GB) match SHA-256!")
''')

    # Write Hugging Face Dataset Card README.md
    table_lines = "\n".join(
        f"| `{name}` | `{lic}` | {loc} | [{rec}](results/{rec}) |"
        for name, lic, loc, rec in sorted(model_summary_rows)
    )
    (out / "README.md").write_text(f'''---
pretty_name: NVIDIA PhysicsNeMo 2.1.1 on Apple Silicon — Core AI (.aimodel) Weights & Swift Port Evidence
license: other
license_name: per-artifact-terms
license_link: NOTICES.md
tags:
- physicsnemo
- apple-silicon
- coreai
- mlx-swift
- scientific-machine-learning
- weather-forecasting
- cfd
configs:
- config_name: artifacts
  data_files:
  - split: train
    path: artifacts.jsonl
---

# NVIDIA PhysicsNeMo 2.1.1 on Apple Silicon (Swift + MLX + Apple Core AI)

This dataset distributes **24 open-license Apple Core AI (`.aimodel`) weight bundles** (covering **26/26 verified trained checkpoints** together with the 2 publisher-hosted fetch recipes in `external-weights.json`) and the complete cryptographic verification ledger for the **100% native Swift + MLX port of all 32/32 registered PhysicsNeMo 2.1.1 architectures**.

- **SDK Commit:** `{git_rev}`
- **Trainable Native Swift MLX Architectures:** **32 / 32 (100.0%)** — CPU & GPU forward + VJP verified against PyTorch
- **Trained Checkpoints Executed in Swift Core AI:** **26 / 26 (100.0%)**
- **Staged `.aimodel` Bundles:** **{len(catalog_entries)} models ({total_staged_bytes / 1e9:.2f} GB)**
- **`coreai-catalog.json` SHA-256:** `{catalog_sha}`

## Included `.aimodel` Models & Verification Ledger

| Model Bundle | License | Distribution / Size | Verification Receipt |
|---|---|---|---|
{table_lines}

## Quick Verification & Swift Usage

1. Verify every downloaded `.aimodel` file and receipt against SHA-256:
   ```bash
   python3 verify.py
   ```
2. Load and run any staged `.aimodel` natively in Swift (macOS 27+ / Apple Core AI):
   ```swift
   import AppleSiliconPhysics

   let catalog = try PhysicsModelCatalog(
       manifest: URL(fileURLWithPath: "coreai-catalog.json"),
       expectedSHA256: "{catalog_sha}"
   )
   let session = try await CoreAISession(catalog: catalog, selector: selector)
   let result = try await session.run(inputs: tensors)
   ```

See [PORTING_ENGINEERING_LOG.md](PORTING_ENGINEERING_LOG.md) for the complete technical log of Metal 4 neighborhood attention kernels, real-arithmetic 2D DFT lowering, FP32 conditioning baselines, unified-memory tiling, and upstream PhysicsNeMo 2.1.1 bugs uncovered during porting.
''')

    print(f"STAGED HF DATASET AT: {out}")
    print(f"  Models: {len(catalog_entries)} .aimodel bundles ({total_staged_bytes / 1e9:.2f} GB, hard-linked)")
    print(f"  Total indexed files: {len(artifact_rows)}")
    print(f"  coreai-catalog.json SHA-256: {catalog_sha}")


if __name__ == "__main__":
    main()
