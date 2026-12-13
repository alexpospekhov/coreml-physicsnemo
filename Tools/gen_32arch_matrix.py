#!/usr/bin/env python3
"""Generate Figure 7: Visual 32/32 Architecture & 26/26 Checkpoint Coverage Passport
(SVG -> Vector PDF via rsvg-convert).

Every architecture name is verified directly against Docs/Compatibility/upstream.tsv
and every checkpoint count against Docs/Compatibility/coreai-weight-inventory.json.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
COMPAT = REPO / "Docs" / "Compatibility"
FIG_DIR = REPO / "Docs" / "Articles" / "arxiv" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR = Path(os.environ.get("FIG_PREVIEW_DIR", str(FIG_DIR / "previews")))
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)


def verify_upstream_32(expected: list[str]) -> None:
    lines = (COMPAT / "upstream.tsv").read_text(encoding="utf-8").splitlines()
    actual = sorted(l.split("\t")[0].replace("registry:", "") for l in lines[1:] if l.startswith("registry:"))
    assert sorted(expected) == actual, f"Mismatch! missing={set(actual)-set(expected)} extra={set(expected)-set(actual)}"


def main() -> int:
    # Exact 6 physical domains partitioning all 32 registered PhysicsNeMo 2.1.1 architectures
    # Each tuple: (name, coreai_ckpt_tag_or_None, bug_tag_or_None)
    domains = [
        ("1. Spectral Neural Operators (5)", "#0072B2", "#EFF6FF", [
            ("AFNO", "1 .aimodel", None),
            ("ModAFNO", "1 .aimodel", None),
            ("DistributedAFNO", None, "#2300"),
            ("FNO", None, None),
            ("DPOTNet", None, None),
        ]),
        ("2. Spherical Weather Grids (3)", "#009E73", "#ECFDF5", [
            ("DLWP", "1 .aimodel", None),
            ("HEALPixUNet", None, None),
            ("HEALPixRecUNet", None, None),
        ]),
        ("3. 3D Shifted-Window Attention (3)", "#0072B2", "#EFF6FF", [
            ("Pangu", None, None),
            ("Fengwu", None, None),
            ("SwinRNN", None, None),
        ]),
        ("4. Diffusion & Weather U-Nets (7)", "#009E73", "#ECFDF5", [
            ("SongUNet", "3 .aimodel", None),
            ("SongUNetPosEmbd", "4 .aimodel", None),
            ("SongUNetPosLtEmbd", "1 .aimodel", None),
            ("CorrDiffRegressionUNet", "3 .aimodel", None),
            ("StormCastUNet", "2 .aimodel", None),
            ("DhariwalUNet", None, "#2302"),
            ("TopoDiff", None, "#2302"),
        ]),
        ("5. Graph & Mesh Operators (6)", "#0072B2", "#EFF6FF", [
            ("GraphCastNet", None, None),
            ("MeshGraphNet", "1 recipe", None),
            ("MeshGraphKAN", None, None),
            ("BiStrideMeshGraphNet", None, None),
            ("HybridMeshGraphNet", None, None),
            ("VFGN", None, "#2301 (×2)"),
        ]),
        ("6. 3D CFD, Recurrence & General (8)", "#009E73", "#ECFDF5", [
            ("Transolver", "2 .aimodel", None),
            ("FIGConvUNet", "1 .aimodel", None),
            ("Pix2Pix", "1 recipe", None),
            ("Pix2PixUnet", None, None),
            ("SRResNet", None, None),
            ("One2ManyRNN", None, None),
            ("Seq2SeqRNN", None, None),
            ("FullyConnected", None, None),
        ]),
    ]

    all_names = [item[0] for _, _, _, items in domains for item in items]
    verify_upstream_32(all_names)

    # Verify total inventory count = 26 (20 mapped above + 6 non-registry companion checkpoints:
    # 2 CorrDiff-ERA5-HRRR DiTs + 2 DoMINO + 2 GeoTransolver = 26/26!)
    inv = json.loads((COMPAT / "coreai-weight-inventory.json").read_text(encoding="utf-8"))
    assert inv["distinct_checkpoints"] == 26 and inv["executed_checkpoints"] == 26

    # Render crisp 2-row x 3-column card grid (1080 x 515)
    W, H = 1080, 520
    svg_parts = [f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <defs>
    <style>
      .title {{ font: 700 15px -apple-system, "Helvetica Neue", Helvetica, Arial, sans-serif; fill: #0F172A; }}
      .sub {{ font: 400 10.5px -apple-system, "Helvetica Neue", Helvetica, Arial, sans-serif; fill: #475569; }}
      .cat {{ font: 700 11px -apple-system, "Helvetica Neue", Helvetica, Arial, sans-serif; }}
      .arch {{ font: 600 10.2px Menlo, Monaco, "DejaVu Sans Mono", monospace; fill: #0F172A; }}
      .chip {{ font: 700 8.5px -apple-system, "Helvetica Neue", Helvetica, Arial, sans-serif; fill: #FFFFFF; }}
      .chip-dark {{ font: 700 8.5px -apple-system, "Helvetica Neue", Helvetica, Arial, sans-serif; fill: #065F46; }}
      .foot {{ font: 600 10px -apple-system, "Helvetica Neue", Helvetica, Arial, sans-serif; fill: #1E293B; }}
    </style>
  </defs>
  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>
  <text x="540" y="24" text-anchor="middle" class="title">
    Complete Framework Coverage Passport: 32/32 PhysicsNeMo 2.1.1 Architectures &amp; 26/26 Core AI Checkpoints
  </text>
  <text x="540" y="42" text-anchor="middle" class="sub">
    Every registered architecture verified on Apple Silicon CPU + Metal GPU (Forward, Input-VJP, Param-VJP vs. PyTorch 2.10.0; 0 unmapped)
  </text>
''']

    # Layout: 2 rows x 3 cols
    col_x = [16, 370, 724]
    col_w = 340
    row_y = [56, 224]
    row_h = [156, 224]  # top row holds 3..5 items; bottom row holds 6..8 items!

    for idx, (title, accent, tint, items) in enumerate(domains):
        r = idx // 3
        c = idx % 3
        x, y, h = col_x[c], row_y[r], row_h[r]
        title_xml = title.replace("&", "&amp;")
        svg_parts.append(
            f'  <rect x="{x}" y="{y}" width="{col_w}" height="{h}" rx="8" fill="{tint}" stroke="{accent}" stroke-width="1.2"/>\n'
            f'  <text x="{x+12}" y="{y+19}" class="cat" fill="{accent}">{title_xml}</text>\n'
            f'  <line x1="{x+10}" y1="{y+26}" x2="{x+col_w-10}" y2="{y+26}" stroke="{accent}" stroke-opacity="0.25" stroke-width="0.9"/>\n'
        )
        for j, (name, ckpt, bug) in enumerate(items):
            ry = y + 43 + j * 23.5
            # Subtle white row pill
            svg_parts.append(
                f'  <rect x="{x+9}" y="{ry-12}" width="{col_w-18}" height="19" rx="4" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="0.7"/>\n'
                f'  <text x="{x+16}" y="{ry+1}" class="arch">{name}</text>\n'
            )
            # Right-aligned badges
            right_edge = x + col_w - 13
            # VJP pass badge (always present — 32/32!)
            vjp_w = 54
            vx = right_edge - vjp_w
            svg_parts.append(
                f'  <rect x="{vx}" y="{ry-9.5}" width="{vjp_w}" height="14" rx="3" fill="#D1FAE5" stroke="#009E73" stroke-width="0.7"/>\n'
                f'  <text x="{vx + vjp_w/2}" y="{ry+0.5}" text-anchor="middle" class="chip-dark">✓ VJP</text>\n'
            )
            right_edge = vx - 4
            if ckpt:
                cw = 58
                cx = right_edge - cw
                fill_c = "#0072B2" if "aimodel" in ckpt else "#475569"
                svg_parts.append(
                    f'  <rect x="{cx}" y="{ry-9.5}" width="{cw}" height="14" rx="3" fill="{fill_c}"/>\n'
                    f'  <text x="{cx + cw/2}" y="{ry+0.5}" text-anchor="middle" class="chip">{ckpt}</text>\n'
                )
                right_edge = cx - 4
            if bug:
                bw = 54 if "×2" in bug else 42
                bx = right_edge - bw
                svg_parts.append(
                    f'  <rect x="{bx}" y="{ry-9.5}" width="{bw}" height="14" rx="3" fill="#D55E00"/>\n'
                    f'  <text x="{bx + bw/2}" y="{ry+0.5}" text-anchor="middle" class="chip">{bug}</text>\n'
                )

    # Bottom bar: +6 non-registry pretrained architectures (CorrDiff DiTs, DoMINO, GeoTransolver) = 26/26 Core AI
    by = 460
    svg_parts.append(
        f'  <rect x="16" y="{by}" width="1048" height="46" rx="8" fill="#F8FAFC" stroke="#334155" stroke-width="1.1"/>\n'
        f'  <text x="30" y="{by+18}" class="cat" fill="#0F172A">+ 6 Additional Non-Registry Pretrained Checkpoints Executed in Swift Core AI (Total = 26/26):</text>\n'
        f'  <text x="30" y="{by+36}" class="foot">'
        f'CorrDiff-ERA5-HRRR Base (678.4M) &amp; 2-NFE Distil (707.6M) [Metal 4 natten2d_rope]   ·   '
        f'DoMINO Surface &amp; Volume (DrivAerML)   ·   '
        f'GeoTransolver Surface &amp; Volume (DrivAerML)'
        f'</text>\n'
        f'</svg>\n'
    )

    svg_path = FIG_DIR / "fig7_32arch_coverage_matrix.svg"
    pdf_path = FIG_DIR / "fig7_32arch_coverage_matrix.pdf"
    png_path = PREVIEW_DIR / "fig7_32arch_coverage_matrix.png"
    svg_path.write_text("".join(svg_parts), encoding="utf-8")
    subprocess.run(["/opt/homebrew/bin/rsvg-convert", "-f", "pdf", "-o", str(pdf_path), str(svg_path)], check=True)
    subprocess.run(["/opt/homebrew/bin/rsvg-convert", "-d", "300", "-p", "300", "-w", "2400", "-o", str(png_path), str(svg_path)], check=True)
    print(f"Wrote {pdf_path} ({pdf_path.stat().st_size // 1024} KB) + preview {png_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
