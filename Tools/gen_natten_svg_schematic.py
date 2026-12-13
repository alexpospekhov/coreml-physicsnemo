#!/usr/bin/env python3
"""Generate Figure 6: PCFlow/PU-HNO-grade vector architectural schematic of
Fused Metal 4 `natten2d_rope` + Crop-Agnostic 256x256 Tiling for 678M-707M
CorrDiff-ERA5-HRRR Diffusion Transformers on 48 GB Apple Silicon UMA.

Writes clean SVG and compiles to vector PDF + 300-DPI PNG via `/opt/homebrew/bin/rsvg-convert`.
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


def main() -> int:
    c = load_claims()
    svg_path = FIG_DIR / "fig6_natten2d_tiling_schematic.svg"
    pdf_path = FIG_DIR / "fig6_natten2d_tiling_schematic.pdf"
    png_path = PREVIEW_DIR / "fig6_natten2d_tiling_schematic.png"

    # 1080 x 460 clean vector canvas (Okabe-Ito-on-white harmonized)
    svg = f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="460" viewBox="0 0 1080 460">
  <defs>
    <style>
      .title {{ font: 700 15px -apple-system, "Helvetica Neue", Helvetica, Arial, sans-serif; fill: #0F172A; }}
      .zone-lbl {{ font: 700 10.5px -apple-system, "Helvetica Neue", Helvetica, Arial, sans-serif; letter-spacing: 0.6px; }}
      .h2 {{ font: 700 13px -apple-system, "Helvetica Neue", Helvetica, Arial, sans-serif; fill: #0F172A; }}
      .h3 {{ font: 700 11px -apple-system, "Helvetica Neue", Helvetica, Arial, sans-serif; fill: #0F172A; }}
      .body {{ font: 400 10.5px -apple-system, "Helvetica Neue", Helvetica, Arial, sans-serif; fill: #1E293B; }}
      .small {{ font: 400 9.5px -apple-system, "Helvetica Neue", Helvetica, Arial, sans-serif; fill: #475569; }}
      .mono {{ font: 600 10px Menlo, Monaco, "DejaVu Sans Mono", monospace; fill: #0F172A; }}
      .badge {{ font: 700 10.5px -apple-system, "Helvetica Neue", Helvetica, Arial, sans-serif; fill: #FFFFFF; }}
    </style>

    <marker id="arr-slate" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#334155"/>
    </marker>
    <marker id="arr-teal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#009E73"/>
    </marker>
    <marker id="arr-blue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#0072B2"/>
    </marker>
    <marker id="arr-verm" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#D55E00"/>
    </marker>

    <linearGradient id="g-blue" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#EFF6FF"/>
      <stop offset="100%" stop-color="#DBEAFE"/>
    </linearGradient>
    <linearGradient id="g-teal" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#ECFDF5"/>
      <stop offset="100%" stop-color="#D1FAE5"/>
    </linearGradient>
    <linearGradient id="g-verm" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#FFF7ED"/>
      <stop offset="100%" stop-color="#FFEDD5"/>
    </linearGradient>
    <linearGradient id="g-slate" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#F8FAFC"/>
      <stop offset="100%" stop-color="#F1F5F9"/>
    </linearGradient>
  </defs>

  <!-- Background -->
  <rect x="0" y="0" width="1080" height="460" fill="#FFFFFF"/>

  <!-- Main Header -->
  <text x="540" y="25" text-anchor="middle" class="title">
    Scaling 678M–707M Weather DiTs (CorrDiff-ERA5-HRRR) to 48 GB Apple Silicon via Crop-Agnostic Tiling &amp; Fused Metal 4 natten2d_rope
  </text>

  <!-- ==================== ZONE A: MONOLITHIC BOTTLENECK (LEFT) ==================== -->
  <rect x="16" y="42" width="278" height="352" rx="10" fill="url(#g-verm)" stroke="#D55E00" stroke-width="1.5"/>
  <text x="30" y="62" class="zone-lbl" fill="#C2410C">a   MONOLITHIC FULL-GRID (WATCHDOG KILL)</text>
  <text x="30" y="81" class="h2">Full HRRR Domain (1024 × 1792)</text>

  <!-- Visual 1024x1792 CONUS grid representation -->
  <rect x="34" y="96" width="242" height="104" rx="6" fill="#FFFFFF" stroke="#D55E00" stroke-width="1.2"/>
  <!-- Fine grid lines inside -->
  <g stroke="#FED7AA" stroke-width="0.7">
    <line x1="68" y1="96" x2="68" y2="200"/><line x1="103" y1="96" x2="103" y2="200"/>
    <line x1="138" y1="96" x2="138" y2="200"/><line x1="172" y1="96" x2="172" y2="200"/>
    <line x1="207" y1="96" x2="207" y2="200"/><line x1="241" y1="96" x2="241" y2="200"/>
    <line x1="34" y1="122" x2="276" y2="122"/><line x1="34" y1="148" x2="276" y2="148"/>
    <line x1="34" y1="174" x2="276" y2="174"/>
  </g>
  <!-- Highlighted 1 tile inside the huge grid for scale -->
  <rect x="138" y="122" width="34" height="26" fill="#009E73" fill-opacity="0.28" stroke="#009E73" stroke-width="1.4"/>
  <text x="155" y="114" text-anchor="middle" class="mono" fill="#047857">1 tile (256²)</text>
  <text x="155" y="168" text-anchor="middle" class="h3" fill="#9A3412">512 × 896 = 458,752 tokens</text>
  <text x="155" y="185" text-anchor="middle" class="small">d = 1152 · 28 DiT blocks · 31×31 NATTEN</text>

  <!-- Memory spike bars -->
  <rect x="34" y="216" width="242" height="114" rx="6" fill="#FFFFFF" stroke="#FDBA74" stroke-width="1"/>
  <text x="44" y="234" class="h3" fill="#9A3412">Peak Single-Pass Activation Memory</text>
  <text x="44" y="253" class="small">MLP hidden (4×d, FP32):</text>
  <rect x="44" y="258" width="218" height="13" rx="3" fill="#D55E00"/>
  <text x="256" y="268" text-anchor="end" class="badge">8.46 GB</text>

  <text x="44" y="286" class="small">QKV projection (3×d, FP32):</text>
  <rect x="44" y="291" width="164" height="13" rx="3" fill="#EA580C"/>
  <text x="202" y="301" text-anchor="end" class="badge">6.34 GB</text>

  <text x="44" y="321" class="small" fill="#9A3412">28 sequential 31×31 kernels exceed GPU budget</text>

  <!-- Failure badge -->
  <rect x="34" y="340" width="242" height="40" rx="6" fill="#D55E00"/>
  <text x="155" y="357" text-anchor="middle" class="badge">WindowServer GPU Watchdog Timeout</text>
  <text x="155" y="372" text-anchor="middle" class="badge" fill-opacity="0.92">Monolithic export fails on 48 GB UMA laptop</text>

  <!-- Arrow Zone A -> Zone B -->
  <line x1="298" y1="215" x2="328" y2="215" stroke="#009E73" stroke-width="2.4" marker-end="url(#arr-teal)"/>

  <!-- ==================== ZONE B: CROP-AGNOSTIC 256x256 TILING (CENTER) ==================== -->
  <rect x="334" y="42" width="318" height="352" rx="10" fill="url(#g-teal)" stroke="#009E73" stroke-width="1.5"/>
  <text x="348" y="62" class="zone-lbl" fill="#047857">b   CROP-AGNOSTIC 256×256 TILING (100% WEIGHTS)</text>
  <text x="348" y="81" class="h2">Zero Weight Pruning · Earth2Studio Tiled Eval</text>

  <!-- Tiling pipeline visual -->
  <rect x="350" y="96" width="286" height="104" rx="6" fill="#FFFFFF" stroke="#009E73" stroke-width="1.1"/>
  <!-- 3 stacked tile cards -->
  <rect x="366" y="114" width="66" height="54" rx="4" fill="#D1FAE5" stroke="#009E73" stroke-width="1.1"/>
  <rect x="374" y="122" width="66" height="54" rx="4" fill="#A7F3D0" stroke="#009E73" stroke-width="1.1"/>
  <rect x="382" y="130" width="66" height="54" rx="4" fill="#ECFDF5" stroke="#047857" stroke-width="1.4"/>
  <text x="415" y="154" text-anchor="middle" class="mono" fill="#065F46">256×256</text>
  <text x="415" y="169" text-anchor="middle" class="small">128×128 tok</text>

  <line x1="454" y1="154" x2="480" y2="154" stroke="#0072B2" stroke-width="1.8" marker-end="url(#arr-blue)"/>

  <!-- Frozen 707.6M weights stack (like U-Net/DiT blocks in PCFlow!) -->
  <rect x="486" y="112" width="136" height="76" rx="5" fill="#EFF6FF" stroke="#0072B2" stroke-width="1.2"/>
  <text x="554" y="128" text-anchor="middle" class="h3" fill="#0072B2">28× DiT Blocks (FP32/16)</text>
  <!-- Mini DiT block bars -->
  <g fill="#0072B2">
    <rect x="498" y="136" width="11" height="24" rx="2" opacity="0.55"/>
    <rect x="513" y="134" width="11" height="28" rx="2" opacity="0.70"/>
    <rect x="528" y="132" width="11" height="32" rx="2" opacity="0.85"/>
    <rect x="543" y="132" width="11" height="32" rx="2" opacity="1.00"/>
    <rect x="558" y="132" width="11" height="32" rx="2" opacity="0.85"/>
    <rect x="573" y="134" width="11" height="28" rx="2" opacity="0.70"/>
    <rect x="588" y="136" width="11" height="24" rx="2" opacity="0.55"/>
  </g>
  <text x="554" y="180" text-anchor="middle" class="mono">{c['HRRRParamsM']}M / {c['HRRRDistilParamsM']}M params</text>

  <!-- Memory reduction comparison -->
  <rect x="350" y="216" width="286" height="114" rx="6" fill="#FFFFFF" stroke="#6EE7B7" stroke-width="1"/>
  <text x="362" y="234" class="h3" fill="#065F46">28× Peak Activation Reduction</text>

  <text x="362" y="254" class="small">MLP activation (8.46 GB → 301 MB):</text>
  <rect x="362" y="260" width="256" height="11" rx="3" fill="#E2E8F0"/>
  <rect x="362" y="260" width="16" height="11" rx="3" fill="#009E73"/>
  <text x="385" y="269" class="mono" fill="#047857">301 MB (28× smaller)</text>

  <text x="362" y="287" class="small">Total Swift Core AI process RAM:</text>
  <rect x="362" y="293" width="256" height="11" rx="3" fill="#E2E8F0"/>
  <rect x="362" y="293" width="52" height="11" rx="3" fill="#0072B2"/>
  <text x="421" y="302" class="mono" fill="#0072B2">~3.5 GB / 48 GB UMA</text>

  <text x="362" y="321" class="small">Dynamic RoPE via dit.rope(None) adapts to any crop</text>

  <!-- Verified accuracy badge -->
  <rect x="350" y="340" width="286" height="40" rx="6" fill="#009E73"/>
  <text x="493" y="357" text-anchor="middle" class="badge">Verified Core AI vs. PyTorch Parity</text>
  <text x="493" y="372" text-anchor="middle" class="badge" fill-opacity="0.95">Base MAE = {c['HRRRMAE']}   ·   2-NFE Distil MAE = {c['HRRRDistilMAE']}</text>

  <!-- Dashed zoom-in connectors from Zone B DiT block to Zone C Inset -->
  <line x1="622" y1="120" x2="684" y2="54" stroke="#0072B2" stroke-width="1.2" stroke-dasharray="4,3"/>
  <line x1="622" y1="184" x2="684" y2="380" stroke="#0072B2" stroke-width="1.2" stroke-dasharray="4,3"/>
  <line x1="656" y1="215" x2="682" y2="215" stroke="#0072B2" stroke-width="2.4" marker-end="url(#arr-blue)"/>

  <!-- ==================== ZONE C: ZOOM-IN METAL 4 NATTEN2D_ROPE SHADER (RIGHT) ==================== -->
  <rect x="688" y="42" width="376" height="352" rx="10" fill="url(#g-blue)" stroke="#0072B2" stroke-width="1.5"/>
  <text x="702" y="62" class="zone-lbl" fill="#0072B2">c   ZOOM-IN: FUSED METAL 4 natten2d_rope KERNEL</text>
  <text x="702" y="81" class="h2">Drop-in Replacement for CUDA NATTEN</text>

  <!-- Step 1: Separated Adaptive Modulation -->
  <rect x="704" y="96" width="344" height="54" rx="6" fill="#FFFFFF" stroke="#0072B2" stroke-width="1.1"/>
  <text x="716" y="114" class="h3" fill="#0072B2">1. Separated Adaptive LayerNorm (adaLN-Zero)</text>
  <text x="716" y="131" class="body">Noise level σ + spatial cond → shift β, scale γ, gate α</text>
  <text x="716" y="144" class="small">Decoupled from attention core to preserve FP32 conditioning stability</text>

  <line x1="876" y1="150" x2="876" y2="167" stroke="#334155" stroke-width="1.5" marker-end="url(#arr-slate)"/>

  <!-- Step 2: QKV + 2D Rotary Position Embeddings -->
  <rect x="704" y="171" width="344" height="56" rx="6" fill="#FFFFFF" stroke="#0072B2" stroke-width="1.1"/>
  <text x="716" y="189" class="h3" fill="#0072B2">2. Q / K / V Projection + Dynamic 2D RoPE</text>
  <text x="716" y="206" class="body">Q, K ∈ ℝ<tspan baseline-shift="super" font-size="7.5">H×W×h×d</tspan> rotated in-register by dit.rope(None)</text>
  <text x="716" y="219" class="small">Zero static position-table lock-in; exact 2D frequency pairing</text>

  <line x1="876" y1="227" x2="876" y2="244" stroke="#334155" stroke-width="1.5" marker-end="url(#arr-slate)"/>

  <!-- Step 3: Fused 31x31 Neighborhood Attention with Exact Border Clamping -->
  <rect x="704" y="248" width="344" height="84" rx="6" fill="#FFFFFF" stroke="#047857" stroke-width="1.4"/>
  <!-- Mini 5x5 neighborhood window diagram on the right inside Step 3 -->
  <g transform="translate(966, 260)">
    <rect x="0" y="0" width="66" height="60" rx="4" fill="#F8FAFC" stroke="#94A3B8" stroke-width="0.9"/>
    <rect x="6" y="6" width="36" height="36" rx="2" fill="#CCFBF1" stroke="#009E73" stroke-width="1.2"/>
    <rect x="18" y="18" width="12" height="12" rx="1.5" fill="#0072B2"/>
    <text x="33" y="54" text-anchor="middle" class="mono" style="font-size:8px">k = 31×31</text>
  </g>
  <text x="716" y="266" class="h3" fill="#047857">3. Fused Metal 4 Neighborhood Attention</text>
  <text x="716" y="283" class="body">• Exact NATTEN border-clamping index map</text>
  <text x="716" y="298" class="body">• Streaming online softmax in threadgroup SRAM</text>
  <text x="716" y="313" class="body">• Zero materialized (HW × HW) attention matrix</text>
  <text x="716" y="326" class="small">Eliminates global-attn failure (75.74% → 3.91% rel. L₂)</text>

  <line x1="876" y1="332" x2="876" y2="346" stroke="#334155" stroke-width="1.5" marker-end="url(#arr-slate)"/>

  <!-- Step 4: Output Gate + Residual -->
  <rect x="704" y="350" width="344" height="30" rx="6" fill="#0072B2"/>
  <text x="876" y="369" text-anchor="middle" class="badge">4. Gated Residual (x + α · Proj(O)) → Core AI .aimodel Bundle</text>

  <!-- ==================== BOTTOM SUMMARY BAR ==================== -->
  <rect x="16" y="408" width="1048" height="38" rx="7" fill="url(#g-slate)" stroke="#94A3B8" stroke-width="1"/>
  <text x="540" y="431" text-anchor="middle" class="h3">
    Result: Both 678.4M CorrDiff-ERA5-HRRR and 707.6M 2-NFE Distil execute natively in Swift Core AI on 48 GB M3 Max · Zero CUDA · Zero Python
  </text>
</svg>
'''
    svg_path.write_text(svg, encoding="utf-8")
    subprocess.run(["/opt/homebrew/bin/rsvg-convert", "-f", "pdf", "-o", str(pdf_path), str(svg_path)], check=True)
    subprocess.run(["/opt/homebrew/bin/rsvg-convert", "-d", "300", "-p", "300", "-w", "2400", "-o", str(png_path), str(svg_path)], check=True)
    print(f"Wrote {pdf_path} ({pdf_path.stat().st_size // 1024} KB) + preview {png_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
