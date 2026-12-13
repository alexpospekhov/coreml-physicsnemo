#!/usr/bin/env python3
"""Generate publication-grade Fig. 7 (spatial & channel error distributions)
and Fig. 8 (Tier-1 training & gradient verification) from verified CSV artifacts
using Okabe-Ito-on-white WCAG-safe encodings.
"""

from __future__ import annotations

import csv
import os
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
ARTICLES = REPO / "Docs" / "Articles"
OUT_DIR = ARTICLES / "arxiv" / "figures"
PREV_DIR = Path(os.environ.get("FIG_PREVIEW_DIR", str(OUT_DIR / "previews")))
OUT_DIR.mkdir(parents=True, exist_ok=True)
PREV_DIR.mkdir(parents=True, exist_ok=True)

# Okabe-Ito WCAG-safe palette on white
BLUE = "#0072B2"
VERM = "#D55E00"
TEAL = "#009E73"
PURPLE = "#CC79A7"
SLATE = "#334155"
MUTED = "#64748B"
GRID = "#E2E8F0"

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.2,
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 7.2,
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.75,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def make_fig7() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.45), layout="constrained")

    # --- Panel a: Latitude-resolved 6h 2m temperature MAE (FourCastNet-v1) ---
    ax = axes[0]
    lat_series: dict[str, tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))
    with (ARTICLES / "temperature-by-latitude.csv").open() as f:
        for row in csv.DictReader(f):
            if row["lead_h"].strip() != "6":
                continue
            comp = row["comparison"].strip()
            lat_series[comp][0].append(float(row["latitude_deg"]))
            lat_series[comp][1].append(max(float(row["row_mae_K"]), 1e-8))

    keep_series = [
        ("Preview Core ML vs. PyTorch", VERM, "-", "Truncated Preview vs. PyTorch"),
        ("Original PyTorch vs. ERA5", SLATE, "--", "PyTorch vs. ERA5 Truth"),
        ("Corrected Core ML vs. PyTorch", BLUE, "-", "Exact Real-DFT Core AI vs. PyTorch"),
    ]
    for comp, col, ls, lbl in keep_series:
        if comp not in lat_series:
            continue
        lats, maes = lat_series[comp]
        order = np.argsort(lats)
        x = np.array(lats)[order]
        y = np.array(maes)[order]
        ax.plot(x, y, color=col, linestyle=ls, linewidth=1.35, label=lbl)

    ax.set_yscale("log")
    ax.set_xlim(-90, 90)
    ax.set_xticks([-90, -45, 0, 45, 90])
    ax.set_xticklabels(["90°S", "45°S", "0°", "45°N", "90°N"])
    ax.set_xlabel("Latitude (6 h FourCastNet-v1 Forecast)")
    ax.set_ylabel("Row-wise 2 m Temp MAE (K, log)")
    ax.set_title("a   Latitude-Resolved Thermal Parity", loc="left", color="#0F172A")
    ax.grid(True, which="major", color=GRID, linewidth=0.5)
    ax.legend(frameon=True, facecolor="white", edgecolor=GRID, loc="best")

    # --- Panel b: Pointwise 3D surface pressure scatter (DrivAerML Transolver) ---
    ax = axes[1]
    cm_p, pt_p, cfd_p = [], [], []
    with (ARTICLES / "pressure-sites.csv").open() as f:
        for row in csv.DictReader(f):
            if row["domain"].strip() == "surface":
                cm_p.append(float(row["coreml_Pa"]))
                pt_p.append(float(row["pytorch_Pa"]))
                cfd_p.append(float(row["cfd_Pa"]))
    cm_p = np.array(cm_p)
    pt_p = np.array(pt_p)
    cfd_p = np.array(cfd_p)

    # Subsample deterministically for crisp vector PDF without bloat
    rng = np.random.default_rng(42)
    idx = rng.choice(len(pt_p), size=min(1200, len(pt_p)), replace=False)
    ax.scatter(
        cfd_p[idx],
        pt_p[idx],
        s=7,
        alpha=0.35,
        color=VERM,
        marker="^",
        edgecolors="none",
        label=f"PyTorch vs. OpenFOAM CFD (MAE {np.mean(np.abs(pt_p - cfd_p)):.1f} Pa)",
    )
    ax.scatter(
        pt_p[idx],
        cm_p[idx],
        s=6,
        alpha=0.7,
        color=BLUE,
        marker="o",
        edgecolors="none",
        label=f"Core AI vs. PyTorch (MAE {np.mean(np.abs(cm_p - pt_p)):.2f} Pa)",
    )
    lo = float(min(cfd_p.min(), pt_p.min()))
    hi = float(max(cfd_p.max(), pt_p.max()))
    ax.plot([lo, hi], [lo, hi], color="#0F172A", linestyle="--", linewidth=0.9, label="Exact parity (y = x)")
    ax.set_xlabel("Reference Surface Pressure (Pa)")
    ax.set_ylabel("Predicted Surface Pressure (Pa)")
    ax.set_title("b   3D CFD Pointwise Pressure Parity", loc="left", color="#0F172A")
    ax.grid(True, color=GRID, linewidth=0.5)
    ax.legend(frameon=True, facecolor="white", edgecolor=GRID, loc="upper left", fontsize=6.6)

    # --- Panel c: CorrDiff channel-wise relative L2 error across 3 steps ---
    ax = axes[2]
    step_ch: dict[tuple[str, int], list[float]] = defaultdict(list)
    with (ARTICLES / "corrdiff-channel-errors.csv").open() as f:
        for row in csv.DictReader(f):
            exp = row["export"].strip()
            step = int(row["step"])
            sse = float(row["sum_sq_error"])
            ssr = float(row["sum_sq_reference"])
            rel_l2 = 100.0 * np.sqrt(sse / max(ssr, 1e-12))
            step_ch[(exp, step)].append(rel_l2)

    steps = sorted({s for _, s in step_ch.keys()})
    exps = sorted({e for e, _ in step_ch.keys()})
    x_pos = np.arange(len(steps))
    width = 0.34
    for i, exp in enumerate(exps):
        meds = [float(np.median(step_ch[(exp, st)])) for st in steps]
        p90 = [float(np.percentile(step_ch[(exp, st)], 90)) for st in steps]
        p10 = [float(np.percentile(step_ch[(exp, st)], 10)) for st in steps]
        is_corr = "corr" in exp.lower() or "shift" in exp.lower() or "fixed" in exp.lower()
        col = BLUE if is_corr else VERM
        hatch = "" if is_corr else "///"
        lbl = "Shifted 23×23 NATTEN" if is_corr else "Global Attention (buggy)"
        bars = ax.bar(
            x_pos + (i - 0.5) * width,
            meds,
            width=width,
            color=col,
            edgecolor="#0F172A",
            linewidth=0.6,
            hatch=hatch,
            label=lbl,
            yerr=[np.array(meds) - np.array(p10), np.array(p90) - np.array(meds)],
            error_kw={"ecolor": "#0F172A", "elinewidth": 0.8, "capsize": 2.5},
        )
        for b, val, hi_v in zip(bars, meds, p90):
            ax.text(
                b.get_x() + b.get_width() / 2,
                hi_v + 2.5,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=6.8,
                fontweight="bold",
                color=col,
            )

    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"Step {st}" for st in steps])
    ax.set_ylabel("Per-Channel Rel. L2 Error (%, med & P10–P90)")
    ax.set_title("c   CorrDiff Channel Error vs. Step", loc="left", color="#0F172A")
    ax.set_ylim(0, max(95.0, ax.get_ylim()[1] * 1.15))
    ax.grid(True, axis="y", color=GRID, linewidth=0.5)
    ax.legend(frameon=True, facecolor="white", edgecolor=GRID, loc="upper left")

    pdf_path = OUT_DIR / "fig7_spatial_channel_error_distributions.pdf"
    png_path = PREV_DIR / "fig7_spatial_channel_error_distributions.png"
    fig.savefig(pdf_path, dpi=300)
    fig.savefig(png_path, dpi=200)
    plt.close(fig)
    print(f"Saved {pdf_path} & {png_path}")


def make_fig8() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.35), layout="constrained")

    # --- Panel a: SRResNet-3D Training & Resume Parity (CPU vs Metal GPU) ---
    ax = axes[0]
    rows = list(csv.DictReader((ARTICLES / "srresnet-resume.csv").open()))
    labels = [f"{r['device'].upper()}\nStep {r['step']}" for r in rows]
    w_err = [float(r["maxWeightError"]) for r in rows]
    b_err = [float(r["runningBufferMaxAbs"]) for r in rows]
    p_err = [float(r["resumedPredictionMaxAbs"]) for r in rows]

    x = np.arange(len(labels))
    w = 0.25
    ax.bar(x - w, w_err, width=w, color=BLUE, edgecolor="#0F172A", linewidth=0.5, label="Max Weight Error")
    ax.bar(x, b_err, width=w, color=TEAL, edgecolor="#0F172A", linewidth=0.5, label="BatchNorm Buffer Error")
    ax.bar(x + w, p_err, width=w, color=VERM, edgecolor="#0F172A", linewidth=0.5, hatch="///", label="Resumed Prediction Error")
    ax.axhline(1e-5, color="#0F172A", linestyle="--", linewidth=0.9, label="FP32 Verification Gate (1e-5)")
    ax.set_yscale("log")
    ax.set_ylim(1e-9, 5e-5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Max Abs. Difference vs. PyTorch FP32 (log)")
    ax.set_title("a   SRResNet-3D Training & Safetensors Resume Parity", loc="left", color="#0F172A")
    ax.grid(True, axis="y", color=GRID, linewidth=0.5)
    ax.legend(frameon=True, facecolor="white", edgecolor=GRID, loc="upper right", fontsize=6.8)

    # --- Panel b: Recurrent ReLU Subgradient Kink Sensitivity ---
    ax = axes[1]
    rrows = list(csv.DictReader((ARTICLES / "recurrent-relu.csv").open()))
    x_lbls = [
        f"Δb = {float(r['bias_change']):+.0e}\n(z = {float(r['torch_fp32_preactivation']):.1e})"
        for r in rrows
    ]
    gdiff = [float(r["max_gradient_difference"]) for r in rrows]
    colors = [BLUE if g < 1e-5 else VERM for g in gdiff]
    hatches = ["" if g < 1e-5 else "///" for g in gdiff]
    bars = ax.bar(np.arange(len(x_lbls)), gdiff, width=0.48, color=colors, edgecolor="#0F172A", linewidth=0.6)
    for b, h, v in zip(bars, hatches, gdiff):
        if h:
            b.set_hatch(h)
        ax.text(
            b.get_x() + b.get_width() / 2,
            v * 1.45,
            f"{v:.2e}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color="#0F172A",
        )
    ax.axhline(1e-5, color="#0F172A", linestyle="--", linewidth=0.9, label="FP32 Verification Gate (1e-5)")
    ax.set_yscale("log")
    ax.set_ylim(1e-8, 5e-3)
    ax.set_xticks(np.arange(len(x_lbls)))
    ax.set_xticklabels(x_lbls)
    ax.set_ylabel("Max Parameter-VJP Difference (log)")
    ax.set_title("b   Recurrent ReLU Zero-Crossing Subgradient Control", loc="left", color="#0F172A")
    ax.grid(True, axis="y", color=GRID, linewidth=0.5)
    ax.legend(frameon=True, facecolor="white", edgecolor=GRID, loc="upper right", fontsize=7.0)

    pdf_path = OUT_DIR / "fig8_tier1_training_gradient_verification.pdf"
    png_path = PREV_DIR / "fig8_tier1_training_gradient_verification.png"
    fig.savefig(pdf_path, dpi=300)
    fig.savefig(png_path, dpi=200)
    plt.close(fig)
    print(f"Saved {pdf_path} & {png_path}")


if __name__ == "__main__":
    make_fig7()
    make_fig8()
