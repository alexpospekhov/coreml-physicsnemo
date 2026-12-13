#!/usr/bin/env python3
"""Generate anti-slop, TikZ/Orion/StreamingLLM-grade academic vector schematics
(SVG -> PDF via rsvg-convert) strictly obeying `scientific-diagram-canon/SKILL.md`:

- Serif academic typography (Times New Roman / Georgia) matching LaTeX body text
- Thin 0.75-0.9 px charcoal borders, sharp/small corners (2-3 px), 8-12% muted pastel fills
- ZERO bullet lists, ZERO marketing headlines, ZERO web/SaaS pill badges
- Visual attention-mask pixel grids (StreamingLLM style) & clean layered stack (Orion/ANEForge style).
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ARXIV_DIR = REPO / "Docs" / "Articles" / "arxiv"
FIG_DIR = ARXIV_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR = Path(os.environ.get("FIG_PREVIEW_DIR", str(FIG_DIR / "previews")))
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)


def load_claims() -> dict[str, str]:
    raw = json.loads((ARXIV_DIR / "claim_audit.json").read_text(encoding="utf-8"))
    return {c["macro"].lstrip("\\"): str(c["value"]) for c in raw["claims"]}


def compile_svg(svg_text: str, stem: str) -> None:
    svg_p = FIG_DIR / f"{stem}.svg"
    pdf_p = FIG_DIR / f"{stem}.pdf"
    png_p = PREVIEW_DIR / f"{stem}.png"
    svg_p.write_text(svg_text, encoding="utf-8")
    subprocess.run(["/opt/homebrew/bin/rsvg-convert", "-f", "pdf", "-o", str(pdf_p), str(svg_p)], check=True)
    subprocess.run(["/opt/homebrew/bin/rsvg-convert", "-d", "300", "-p", "300", "-w", "2200", "-o", str(png_p), str(svg_p)], check=True)
    print(f"Wrote {pdf_p} ({pdf_p.stat().st_size // 1024} KB) + {png_p.name}")


def build_fig1_stack(c: dict[str, str]) -> None:
    """Archetype 1 + 6 (Orion / ANEForge / Reactor UMA style):
    Clean serif layered software-hardware stack with right-margin italic annotations
    and Apple M3 Max silicon floorplan. Zero bullets, zero pills, zero headlines."""
    W, H = 900, 355
    svg = f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <defs>
    <style>
      .serif {{ font: 400 12px "Times New Roman", Times, Georgia, serif; fill: #111827; }}
      .serif-b {{ font: 700 12.2px "Times New Roman", Times, Georgia, serif; fill: #111827; }}
      .serif-sm {{ font: 400 10.5px "Times New Roman", Times, Georgia, serif; fill: #1F2937; }}
      .serif-it {{ font: italic 10.5px "Times New Roman", Times, Georgia, serif; fill: #6B7280; }}
      .mono {{ font: 400 10px Menlo, "DejaVu Sans Mono", monospace; fill: #1F2937; }}
      .mono-b {{ font: 700 10px Menlo, "DejaVu Sans Mono", monospace; fill: #111827; }}
    </style>
    <marker id="arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#374151"/>
    </marker>
    <marker id="arr-dash" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#9A3412"/>
    </marker>
  </defs>

  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>

  <!-- LAYER 1: Upstream Source (full-width clean TikZ stratum) -->
  <rect x="20" y="14" width="690" height="44" rx="2" fill="#F8FAFC" stroke="#1F2937" stroke-width="0.9"/>
  <text x="365" y="33" text-anchor="middle" class="serif-b">NVIDIA PhysicsNeMo 2.1.1  (commit <tspan class="mono">7e08f49f</tspan>)</text>
  <text x="365" y="49" text-anchor="middle" class="serif-sm">{c['NumArchTotal']} registered architectures  ·  {c['NumCkptTotal']} pretrained checkpoints  ·  CUDA extensions replaced: <tspan class="mono">cuFFT, Warp, NATTEN, PyG</tspan></text>
  <text x="726" y="34" class="serif-it">Upstream PyTorch</text>
  <text x="726" y="48" class="serif-it">reference (FP32)</text>

  <!-- Split arrows Layer 1 -> Layer 2 -->
  <line x1="190" y1="58" x2="190" y2="84" stroke="#374151" stroke-width="0.95" marker-end="url(#arr)"/>
  <line x1="540" y1="58" x2="540" y2="84" stroke="#374151" stroke-width="0.95" marker-end="url(#arr)"/>

  <!-- LAYER 2 LEFT: Tier 1 Differentiable Swift + MLX -->
  <rect x="20" y="88" width="335" height="122" rx="2" fill="#F1F6FB" stroke="#1F2937" stroke-width="0.9"/>
  <text x="187" y="106" text-anchor="middle" class="serif-b">Tier 1: <tspan class="mono-b">PhysicsNeMoTraining</tspan> (Swift + MLX)</text>
  <text x="187" y="121" text-anchor="middle" class="serif-sm">{c['NumArchVerified']}/{c['NumArchTotal']} architectures  ·  CPU &amp; GPU forward + full VJP</text>

  <rect x="34" y="132" width="146" height="28" rx="1.5" fill="#FFFFFF" stroke="#4B5563" stroke-width="0.7"/>
  <text x="107" y="149" text-anchor="middle" class="serif-sm">Real 2D/3D Spectral DFT</text>

  <rect x="194" y="132" width="146" height="28" rx="1.5" fill="#FFFFFF" stroke="#4B5563" stroke-width="0.7"/>
  <text x="267" y="149" text-anchor="middle" class="serif-sm">Cubed-Sphere &amp; HEALPix</text>

  <rect x="34" y="168" width="146" height="28" rx="1.5" fill="#FFFFFF" stroke="#4B5563" stroke-width="0.7"/>
  <text x="107" y="185" text-anchor="middle" class="serif-sm">3D Window &amp; Diffusion U-Net</text>

  <rect x="194" y="168" width="146" height="28" rx="1.5" fill="#FFFFFF" stroke="#4B5563" stroke-width="0.7"/>
  <text x="267" y="185" text-anchor="middle" class="serif-sm">Graph Scatter &amp; 3D Grid</text>

  <!-- LAYER 2 RIGHT: Tier 2 Zero-Python Apple Core AI -->
  <rect x="375" y="88" width="335" height="122" rx="2" fill="#F0F8F4" stroke="#1F2937" stroke-width="0.9"/>
  <text x="542" y="106" text-anchor="middle" class="serif-b">Tier 2: <tspan class="mono-b">AppleSiliconPhysics</tspan> (Swift Core AI)</text>
  <text x="542" y="121" text-anchor="middle" class="serif-sm">{c['NumCkptExecuted']}/{c['NumCkptTotal']} checkpoints  ·  zero-Python <tspan class="mono">CoreAISession</tspan></text>

  <rect x="389" y="132" width="146" height="28" rx="1.5" fill="#FFFFFF" stroke="#4B5563" stroke-width="0.7"/>
  <text x="462" y="149" text-anchor="middle" class="serif-sm">Metal 4 <tspan class="mono">natten2d_rope</tspan></text>

  <rect x="549" y="132" width="146" height="28" rx="1.5" fill="#FFFFFF" stroke="#4B5563" stroke-width="0.7"/>
  <text x="622" y="149" text-anchor="middle" class="serif-sm">256² Crop-Agnostic Tiles</text>

  <rect x="389" y="168" width="146" height="28" rx="1.5" fill="#FFFFFF" stroke="#4B5563" stroke-width="0.7"/>
  <text x="462" y="185" text-anchor="middle" class="serif-sm">Exact Separable 2D DFT</text>

  <rect x="549" y="168" width="146" height="28" rx="1.5" fill="#FFFFFF" stroke="#4B5563" stroke-width="0.7"/>
  <text x="622" y="185" text-anchor="middle" class="serif-sm">SHA-256 Catalog ({c['HFSizeGB']} GB)</text>

  <!-- Right-margin annotation + differential audit side-note (Orion style) -->
  <text x="726" y="108" class="serif-it">Native Swift 6</text>
  <text x="726" y="122" class="serif-it">lowering &amp; VJP layer</text>

  <rect x="724" y="140" width="158" height="68" rx="2" fill="#FDF5EF" stroke="#9A3412" stroke-width="0.8" stroke-dasharray="3,2"/>
  <text x="803" y="157" text-anchor="middle" class="serif-b" fill="#9A3412">Differential Parity Audit</text>
  <text x="803" y="173" text-anchor="middle" class="serif-sm">Max residual ≤ {c['SwinMaxOut']}</text>
  <text x="803" y="188" text-anchor="middle" class="serif-sm">4 upstream NVIDIA bugs</text>
  <text x="803" y="201" text-anchor="middle" class="mono">(#2300, #2301, #2302)</text>
  <line x1="710" y1="174" x2="722" y2="174" stroke="#9A3412" stroke-width="0.8" stroke-dasharray="2,2" marker-end="url(#arr-dash)"/>

  <!-- Dispatch arrows Layer 2 -> Layer 3 Hardware -->
  <line x1="187" y1="210" x2="187" y2="238" stroke="#374151" stroke-width="0.95" marker-end="url(#arr)"/>
  <text x="194" y="228" class="serif-it">MLX Metal kernels</text>
  <line x1="470" y1="210" x2="470" y2="238" stroke="#374151" stroke-width="0.95" marker-end="url(#arr)"/>
  <text x="477" y="228" class="serif-it">Core AI AOT dispatch</text>

  <!-- LAYER 3: Apple M3 Max Hardware Floorplan -->
  <rect x="20" y="242" width="690" height="100" rx="2" fill="#F9FAFB" stroke="#1F2937" stroke-width="0.95"/>
  <text x="32" y="258" class="serif-b">Apple M3 Max SoC</text>
  <text x="148" y="258" class="serif-it">(macOS 27.3 beta 1 · measured via xctrace + macmon IOReport)</text>

  <rect x="34" y="268" width="135" height="36" rx="1.5" fill="#FFFFFF" stroke="#6B7280" stroke-width="0.75"/>
  <text x="101" y="284" text-anchor="middle" class="serif-b">CPU</text>
  <text x="101" y="297" text-anchor="middle" class="serif-sm">Orchestration / SHA-256</text>

  <rect x="183" y="268" width="340" height="36" rx="1.5" fill="#E6F2FA" stroke="#0072B2" stroke-width="1.15"/>
  <text x="353" y="284" text-anchor="middle" class="serif-b" fill="#004C78">40-Core Metal GPU  —  100% Core AI Compute Placement</text>
  <text x="353" y="298" text-anchor="middle" class="serif-sm">Warm: {c['DLWPWarmMs']}–{c['StormCastUNetWarmMs']} ms  ·  GPU energy: {c['DLWPGPUJ']}–{c['StormCastUNetGPUJ']} J/pred</text>

  <rect x="537" y="268" width="159" height="36" rx="1.5" fill="#F3F4F6" stroke="#9CA3AF" stroke-width="0.8" stroke-dasharray="3,2"/>
  <text x="616" y="284" text-anchor="middle" class="serif-b" fill="#6B7280">16-Core ANE (Idle)</text>
  <text x="616" y="297" text-anchor="middle" class="serif-sm" fill="#6B7280">{c['TotalANEIntervals']} intervals · ≤ {c['MaxANEWatts']} W</text>

  <rect x="34" y="312" width="662" height="20" rx="1.5" fill="#EEF2F6" stroke="#374151" stroke-width="0.75"/>
  <text x="365" y="325.5" text-anchor="middle" class="serif-sm">48 GB Unified Memory (UMA)  —  zero host↔device PCIe copy across CPU, Metal GPU, and Core AI</text>

  <text x="726" y="284" class="serif-it">Measured silicon</text>
  <text x="726" y="298" class="serif-it">execution &amp; energy</text>
  <text x="726" y="325" class="serif-it">Shared memory pool</text>
</svg>
'''
    compile_svg(svg, "fig1_architecture_overview")


def _attention_grid(x0: float, y0: float, cell: float, n: int, q: tuple[int, int], active: set[tuple[int, int]], fill_active: str, stroke_active: str) -> str:
    """Draw a crisp StreamingLLM-style n x n pixel attention mask grid."""
    out = []
    for r in range(n):
        for c in range(n):
            cx = x0 + c * cell
            cy = y0 + r * cell
            if (r, c) == q:
                fc, sc, sw = "#111827", "#111827", 0.7
            elif (r, c) in active:
                fc, sc, sw = fill_active, stroke_active, 0.55
            else:
                fc, sc, sw = "#F9FAFB", "#D1D5DB", 0.45
            out.append(f'<rect x="{cx:.1f}" y="{cy:.1f}" width="{cell:.1f}" height="{cell:.1f}" fill="{fc}" stroke="{sc}" stroke-width="{sw}"/>')
    qx = x0 + (q[1] + 0.5) * cell
    qy = y0 + (q[0] + 0.5) * cell + 3.2
    out.append(f'<text x="{qx:.1f}" y="{qy:.1f}" text-anchor="middle" font-family="Times New Roman, Times, serif" font-style="italic" font-size="9" fill="#FFFFFF">q</text>')
    out.append(f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{n*cell:.1f}" height="{n*cell:.1f}" fill="none" stroke="#1F2937" stroke-width="0.9"/>')
    return "\n  ".join(out)


def build_fig6_natten(c: dict[str, str]) -> None:
    """Archetype 2 + 5 + 3 (Orion Fig. 2 + StreamingLLM Fig. 1 + Symbol of the Surrogate Fig. 2)."""
    W, H = 900, 320
    n, cell = 7, 13.5
    all_cells = {(r, col) for r in range(n) for col in range(n)}
    g1 = _attention_grid(415, 58, cell, n, q=(1, 1), active=all_cells, fill_active="#FDE4D3", stroke_active="#D55E00")
    int_cells = {(r, col) for r in range(2, 5) for col in range(2, 5)}
    g2 = _attention_grid(572, 58, cell, n, q=(3, 3), active=int_cells, fill_active="#D5EFE6", stroke_active="#009E73")
    clamp_cells = {(r, col) for r in range(0, 3) for col in range(0, 3)}
    g3 = _attention_grid(729, 58, cell, n, q=(0, 0), active=clamp_cells, fill_active="#D6EAF8", stroke_active="#0072B2")

    svg = f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <defs>
    <style>
      .panel {{ font: 700 13px "Times New Roman", Times, Georgia, serif; fill: #111827; }}
      .serif {{ font: 400 11px "Times New Roman", Times, Georgia, serif; fill: #111827; }}
      .serif-b {{ font: 700 11.2px "Times New Roman", Times, Georgia, serif; fill: #111827; }}
      .serif-sm {{ font: 400 9.8px "Times New Roman", Times, Georgia, serif; fill: #374151; }}
      .serif-it {{ font: italic 10px "Times New Roman", Times, Georgia, serif; fill: #4B5563; }}
      .mono {{ font: 400 9.5px Menlo, "DejaVu Sans Mono", monospace; fill: #111827; }}
    </style>
    <marker id="arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#374151"/>
    </marker>
  </defs>

  <rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>
  <line x1="382" y1="16" x2="382" y2="304" stroke="#D1D5DB" stroke-width="0.8"/>

  <!-- PANEL (a): ORION-STYLE VERTICAL FLOW COMPARISON -->
  <text x="16" y="24" class="panel">a</text>
  <text x="34" y="24" class="serif-b">Activation Memory Path (678.4M–707.6M CorrDiff DiTs)</text>

  <text x="102" y="47" text-anchor="middle" class="serif-b" fill="#9A3412">Monolithic Full Grid</text>
  <text x="278" y="47" text-anchor="middle" class="serif-b" fill="#065F46">Crop-Agnostic Tiling</text>

  <rect x="34" y="58" width="136" height="30" rx="1.5" fill="#F9FAFB" stroke="#374151" stroke-width="0.8"/>
  <text x="102" y="72" text-anchor="middle" class="serif">HRRR 1024 × 1792</text>
  <text x="102" y="83" text-anchor="middle" class="serif-it">458,752 tokens (d = 1152)</text>
  <line x1="102" y1="88" x2="102" y2="106" stroke="#374151" stroke-width="0.85" marker-end="url(#arr)"/>

  <rect x="34" y="110" width="136" height="32" rx="1.5" fill="#FDF3EC" stroke="#9A3412" stroke-width="0.85"/>
  <text x="102" y="124" text-anchor="middle" class="serif">28× DiT (31×31 NATTEN)</text>
  <text x="102" y="136" text-anchor="middle" class="serif-sm" fill="#9A3412">8.46 GB MLP + 6.34 GB QKV</text>
  <line x1="102" y1="142" x2="102" y2="164" stroke="#9A3412" stroke-width="0.85" marker-end="url(#arr)"/>
  <text x="108" y="156" class="serif-it" fill="#9A3412">exceeds GPU budget</text>

  <rect x="34" y="168" width="136" height="34" rx="1.5" fill="#FDE8E8" stroke="#9A3412" stroke-width="0.9" stroke-dasharray="3,2"/>
  <text x="102" y="183" text-anchor="middle" class="serif-b" fill="#9A3412">WindowServer Kill</text>
  <text x="102" y="196" text-anchor="middle" class="serif-sm" fill="#9A3412">GPU watchdog timeout</text>

  <rect x="210" y="58" width="136" height="30" rx="1.5" fill="#F9FAFB" stroke="#374151" stroke-width="0.8"/>
  <text x="278" y="72" text-anchor="middle" class="serif">256 × 256 Tile</text>
  <text x="278" y="83" text-anchor="middle" class="serif-it">16,384 tokens (28× fewer)</text>
  <line x1="278" y1="88" x2="278" y2="106" stroke="#374151" stroke-width="0.85" marker-end="url(#arr)"/>

  <rect x="210" y="110" width="136" height="32" rx="1.5" fill="#EEF7F2" stroke="#065F46" stroke-width="0.85"/>
  <text x="278" y="124" text-anchor="middle" class="serif">28× DiT (100% weights)</text>
  <text x="278" y="136" text-anchor="middle" class="serif-sm" fill="#065F46">301 MB MLP (~3.5 GB RAM)</text>
  <line x1="278" y1="142" x2="278" y2="164" stroke="#065F46" stroke-width="0.85" marker-end="url(#arr)"/>
  <text x="284" y="156" class="serif-it" fill="#065F46">dynamic dit.rope(None)</text>

  <rect x="210" y="168" width="136" height="34" rx="1.5" fill="#EEF5FA" stroke="#0072B2" stroke-width="0.9"/>
  <text x="278" y="183" text-anchor="middle" class="serif-b" fill="#004C78">Swift Core AI .aimodel</text>
  <text x="278" y="196" text-anchor="middle" class="serif-sm">MAE = {c['HRRRMAE']} / {c['HRRRDistilMAE']}</text>

  <rect x="34" y="224" width="312" height="68" rx="1.5" fill="#F9FAFB" stroke="#9CA3AF" stroke-width="0.7"/>
  <text x="190" y="242" text-anchor="middle" class="serif-b">Peak Activation Footprint (48 GB M3 Max UMA)</text>
  <text x="44" y="261" class="serif-sm">Monolithic:</text>
  <rect x="108" y="253" width="182" height="9" fill="#D55E00"/>
  <text x="295" y="261" class="serif-sm">8.46 GB</text>
  <text x="44" y="279" class="serif-sm">256² Tile:</text>
  <rect x="108" y="271" width="6.5" height="9" fill="#009E73"/>
  <text x="120" y="279" class="serif-sm" fill="#065F46">0.30 GB  (28× reduction)</text>

  <!-- PANEL (b): STREAMINGLLM-STYLE ATTENTION GRIDS + OPERATOR CHAIN -->
  <text x="398" y="24" class="panel">b</text>
  <text x="416" y="24" class="serif-b">Spatial Attention Support &amp; Fused Metal 4 <tspan class="mono">natten2d_rope</tspan> Kernel</text>

  <text x="462" y="48" text-anchor="middle" class="serif-sm" fill="#9A3412">Global Attention (broken)</text>
  <text x="619" y="48" text-anchor="middle" class="serif-sm" fill="#065F46">31×31 Interior Window</text>
  <text x="776" y="48" text-anchor="middle" class="serif-sm" fill="#004C78">31×31 Border-Clamped</text>

  {g1}
  {g2}
  {g3}

  <text x="462" y="168" text-anchor="middle" class="serif-sm" fill="#9A3412">3-step rel. L₂ = <tspan class="serif-b" fill="#9A3412">75.74%</tspan></text>
  <text x="462" y="180" text-anchor="middle" class="serif-it">O(N²) attention matrix</text>

  <text x="619" y="168" text-anchor="middle" class="serif-sm" fill="#065F46">Local k×k neighborhood</text>
  <text x="619" y="180" text-anchor="middle" class="serif-it">O(N·k²) in threadgroup SRAM</text>

  <text x="776" y="168" text-anchor="middle" class="serif-sm" fill="#004C78">3-step rel. L₂ = <tspan class="serif-b" fill="#004C78">3.91%</tspan></text>
  <text x="776" y="180" text-anchor="middle" class="serif-it">Matches CUDA NATTEN borders</text>

  <rect x="404" y="202" width="478" height="90" rx="2" fill="#F8FAFC" stroke="#374151" stroke-width="0.8"/>
  <text x="414" y="218" class="serif-it">Fused Metal 4 Compute Pipeline (per DiT block):</text>

  <text x="415" y="256" class="serif-it">x</text>
  <line x1="424" y1="252" x2="438" y2="252" stroke="#374151" stroke-width="0.85" marker-end="url(#arr)"/>

  <rect x="442" y="234" width="84" height="36" rx="1.5" fill="#FFFFFF" stroke="#1F2937" stroke-width="0.8"/>
  <text x="484" y="249" text-anchor="middle" class="serif-b">adaLN-Zero</text>
  <text x="484" y="262" text-anchor="middle" class="serif-it">(1 + γ) ⊗ LN(x) + β</text>
  <line x1="526" y1="252" x2="542" y2="252" stroke="#374151" stroke-width="0.85" marker-end="url(#arr)"/>

  <rect x="546" y="234" width="90" height="36" rx="1.5" fill="#EEF5FA" stroke="#0072B2" stroke-width="0.8"/>
  <text x="591" y="249" text-anchor="middle" class="serif-b">QKV + 2D RoPE</text>
  <text x="591" y="262" text-anchor="middle" class="serif-it">R(θ<tspan baseline-shift="sub" font-size="7">y,x</tspan>) in-register</text>
  <line x1="636" y1="252" x2="652" y2="252" stroke="#374151" stroke-width="0.85" marker-end="url(#arr)"/>

  <rect x="656" y="234" width="114" height="36" rx="1.5" fill="#EEF7F2" stroke="#065F46" stroke-width="0.85"/>
  <text x="713" y="249" text-anchor="middle" class="serif-b">31×31 NATTEN</text>
  <text x="713" y="262" text-anchor="middle" class="serif-it">clamped online softmax</text>
  <line x1="770" y1="252" x2="786" y2="252" stroke="#374151" stroke-width="0.85" marker-end="url(#arr)"/>

  <rect x="790" y="238" width="36" height="28" rx="1.5" fill="#FFFFFF" stroke="#1F2937" stroke-width="0.8"/>
  <text x="808" y="255" text-anchor="middle" class="serif-it">α · O</text>
  <line x1="826" y1="252" x2="840" y2="252" stroke="#374151" stroke-width="0.85" marker-end="url(#arr)"/>

  <circle cx="850" cy="252" r="9" fill="#FFFFFF" stroke="#1F2937" stroke-width="0.85"/>
  <text x="850" y="255.5" text-anchor="middle" class="serif-b">+</text>
  <line x1="859" y1="252" x2="870" y2="252" stroke="#374151" stroke-width="0.85" marker-end="url(#arr)"/>
  <text x="875" y="256" class="serif-it">y</text>

  <path d="M 429 252 L 429 282 L 850 282 L 850 263" fill="none" stroke="#6B7280" stroke-width="0.75" marker-end="url(#arr)"/>
  <text x="640" y="280" text-anchor="middle" class="serif-it">residual skip connection</text>
</svg>
'''
    compile_svg(svg, "fig6_natten2d_tiling_schematic")


if __name__ == "__main__":
    claims = load_claims()
    build_fig1_stack(claims)
    build_fig6_natten(claims)
