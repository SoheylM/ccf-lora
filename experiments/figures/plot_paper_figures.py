"""Classic Nature / Science / pre-2021 paper figures from verified 3-seed results.

Strict design rules:
  - Pure white canvas (#FFFFFF), no pastel backgrounds, no rounded UI pills/badges, no halos
  - Helvetica / Arial typography (7-8 pt regular, stixsans math), #1A1A1A primary, #595959 secondary
  - ColorBrewer / Nature colorblind-safe palette (#2166AC, #B2182B, #1B7837, #B35806, #762A83, #636363)
  - Tufte / Nature axes: top/right spines removed, 0.65 pt black spines, outward 2.8 pt ticks,
    ultra-light #ECECEC 0.4 pt grid, lowercase bold panel letters (a, b, c) baseline-aligned with titles
  - Sized at exact physical print dimensions (mm) so 7-8 pt typography renders 1:1 in paper/arXiv PDFs

Generates (in docs/cad-research/paper/figures/main/):
  1. fig_pareto_3domains.{pdf,png}  — 3-panel Pareto frontier (CAD, Jin Math, Dolly Safety)
  2. fig_ablation_wdec.{pdf,png}    — Decision-position weighting ablation (w_dec = 0.5 vs 0.0)
  3. fig_safety_retention.{pdf,png}     — Safety & multi-benchmark retention profile (s0)

Run:
    .venv/bin/python docs/cad-research/paper/fig_paper_pareto.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "main")
os.makedirs(OUT, exist_ok=True)

MM = 1.0 / 25.4

# ColorBrewer / Nature palette
BLACK = "#1A1A1A"
GREY = "#595959"
GREY_DARK = "#636363"
GREY_LIGHT = "#969696"
GRID = "#ECECEC"

BLUE = "#2166AC"        # Proposed method (CCF)
BLUE_ALT = "#4393C3"    # CCF (w_dec = 0)
RED = "#B2182B"         # Unrepaired SFT / degradation
GREEN = "#1B7837"       # Training-time baselines (Jin, OGE, Replay)
AMBER = "#B35806"       # Ablation (Jin 90% post-hoc, no Sc)
PURPLE = "#762A83"      # Safe LoRA (published)
PURPLE_LT = "#9970AB"   # Safe LoRA (spectral)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "font.size": 7.4,
    "axes.titlesize": 7.8,
    "axes.titleweight": "normal",
    "axes.labelsize": 7.6,
    "axes.labelcolor": BLACK,
    "axes.edgecolor": BLACK,
    "axes.linewidth": 0.65,
    "xtick.labelsize": 6.9,
    "ytick.labelsize": 6.9,
    "xtick.color": BLACK,
    "ytick.color": BLACK,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "xtick.minor.size": 1.6,
    "xtick.minor.width": 0.45,
    "legend.fontsize": 6.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.alpha": 1.0,
    "grid.linewidth": 0.4,
    "grid.linestyle": "-",
    "axes.axisbelow": True,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def panel_header(ax, letter, title, y=1.045):
    """Nature-style lowercase bold panel letter baseline-aligned with regular title."""
    ax.text(-0.02, y, letter, transform=ax.transAxes, fontsize=8.6,
            fontweight="bold", color=BLACK, ha="left", va="baseline")
    ax.text(0.055, y, title, transform=ax.transAxes, fontsize=7.6,
            fontweight="normal", color=BLACK, ha="left", va="baseline")


def save(fig, name):
    for ext in ("pdf", "png"):
        p = os.path.join(OUT, f"{name}.{ext}")
        fig.savefig(p, dpi=300 if ext == "png" else None, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"SAVED {os.path.join(OUT, name)}.{{pdf,png}}")


def fig1_pareto_3domains():
    fig, axes = plt.subplots(1, 3, figsize=(175 * MM, 65 * MM), facecolor="white")
    fig.subplots_adjust(left=0.06, right=0.99, top=0.88, bottom=0.31, wspace=0.27)

    # =========================================================================
    # Panel a: CAD — Qwen3.5-4B (3 seeds, FP64)
    # =========================================================================
    ax = axes[0]
    panel_header(ax, "a", "CAD (Qwen3.5-4B, 3 seeds)")

    # Uniform Interp (WiSE-FT, 3 seeds) + SFT anchor
    ix = [0.01097, 0.01957, 0.02978]
    iy = [30.86, 48.27, 55.37]
    iy_err = [2.88, 0.74, 0.39]
    ax.plot(ix, iy, "--", color=GREY_DARK, lw=1.0, zorder=3)
    ax.errorbar(ix[:2], iy[:2], yerr=iy_err[:2], fmt="o", color=GREY_DARK, mfc=GREY_DARK,
                mec="white", mew=0.5, ms=4.2, ecolor=GREY_DARK, elinewidth=0.75, capsize=2.0, zorder=4)
    ax.annotate(r"$\alpha=0.75$", (0.01957, 48.27), xytext=(5, -3),
                textcoords="offset points", ha="left", fontsize=6.5, color=GREY)
    ax.annotate(r"$\alpha=0.50$", (0.01097, 30.86), xytext=(5, -2),
                textcoords="offset points", ha="left", fontsize=6.5, color=GREY)

    # Unrepaired LoRA SFT
    ax.errorbar([0.02978], [55.37], xerr=[0.00140], yerr=[0.39], fmt="X", color=RED,
                mec="white", mew=0.5, ms=6.2, elinewidth=0.8, capsize=2.0, zorder=7)
    ax.annotate("LoRA SFT", (0.02978, 55.37), xytext=(-6, 4),
                textcoords="offset points", ha="right", fontsize=6.8, color=RED)

    # CCF (3 seeds, FP64)
    fx = [0.00052, 0.00064, 0.00109, 0.00294]
    fx_err = [0.00001, 0.00001, 0.00012, 0.00039]
    fy = [37.37, 47.27, 49.15, 49.84]
    fy_err = [2.45, 1.28, 1.27, 1.13]
    ax.plot(fx, fy, "-", color=BLUE, lw=1.4, zorder=5)
    ax.errorbar(fx, fy, xerr=fx_err, yerr=fy_err, fmt="o", color=BLUE, mfc=BLUE,
                mec="white", mew=0.5, ms=4.8, ecolor=BLUE, elinewidth=0.8, capsize=2.0, zorder=6)

    for mu, x, y, dx, dy, ha in [
        ("16", fx[0], fy[0], 6, -4, "left"),
        ("4", fx[1], fy[1], -4, 7, "center"),
        ("1", fx[2], fy[2], 3, 9, "left"),
        ("0.25", fx[3], fy[3], 5, 3, "left"),
    ]:
        ax.annotate(rf"$\mu={mu}$", (x, y), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, fontsize=6.6, color=BLUE)

    # Clean Tufte horizontal double-arrow callout (no box/pill)
    ax.annotate("", xy=(0.00130, 48.27), xytext=(0.0172, 48.27),
                arrowprops=dict(arrowstyle="<->", color=BLUE, lw=0.75, ls="--"))
    ax.text(0.0047, 45.6, "17.9× lower KL\n(+0.9 pts CAD)", fontsize=6.5, ha="center",
            va="top", color=BLACK)

    # Clean "Better" directional arrow (top-left, clear of CCF mu=1)
    ax.annotate("", xy=(0.04, 0.96), xytext=(0.13, 0.86),
                xycoords="axes fraction", textcoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color=GREY_DARK, lw=0.85, mutation_scale=7.5))
    ax.text(0.14, 0.92, "Better", transform=ax.transAxes, fontsize=6.0,
            color=GREY_DARK, style="italic", ha="left", va="center")

    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xlim(0.00035, 0.052)
    ax.set_ylim(24, 59.5)
    ax.set_xlabel(r"General drift $\mathrm{KL}(\mathrm{base}\,\|\,\mathrm{model})$ (log)")
    ax.set_ylabel("CAD-Sel pass@1 (%)")

    # =========================================================================
    # Panel b: Math — Jin Exact Setup (Llama-3.2-1B, 3 seeds)
    # =========================================================================
    ax = axes[1]
    panel_header(ax, "b", "Math (Llama-3.2-1B, 3 seeds)")

    # Uniform Interp (WiSE-FT)
    jx = [0.007, 0.031, 0.075, 0.105, 0.144]
    jy = [6.87, 11.00, 16.07, 18.13, 20.33]
    ax.plot(jx, jy, "--", color=GREY_DARK, lw=1.0, zorder=2)
    ax.scatter(jx[:-1], jy[:-1], s=18, color=GREY_DARK, edgecolor="white", lw=0.45, zorder=3)
    ax.annotate("WiSE-FT", (0.075, 16.07), xytext=(6, -10), textcoords="offset points",
                fontsize=6.5, color=GREY)

    # SFT (unregularized)
    ax.errorbar([0.144], [20.33], xerr=[0.012], yerr=[0.76], fmt="X", color=RED,
                mec="white", mew=0.5, ms=6.2, elinewidth=0.8, capsize=2.0, zorder=7)
    ax.annotate("LoRA SFT", (0.144, 20.33), xytext=(2, 8), textcoords="offset points",
                ha="center", fontsize=6.8, color=RED)

    # Jin 90% post-hoc (ablation without Sc)
    ax.errorbar([0.018], [12.93], xerr=[0.001], yerr=[1.70], fmt="v", color=AMBER,
                mec="white", mew=0.5, ms=5.2, elinewidth=0.75, capsize=2.0, zorder=5)
    ax.annotate(r"Jin 90% post-hoc" + "\n" + r"(no $S_c$)", (0.018, 12.93), xytext=(-4.5, -2),
                textcoords="offset points", ha="right", va="center", fontsize=6.0, color=AMBER)

    # Training-time baselines (hollow green markers)
    ax.errorbar([0.013], [17.60], xerr=[0.003], yerr=[0.53], fmt="s", color=GREEN,
                mfc="white", mec=GREEN, mew=1.0, ms=4.4, elinewidth=0.75, capsize=1.8, zorder=5)
    ax.errorbar([0.022], [18.80], xerr=[0.003], yerr=[1.25], fmt="s", color=GREEN,
                mfc="white", mec=GREEN, mew=1.0, ms=4.4, elinewidth=0.75, capsize=1.8, zorder=5)
    ax.errorbar([0.034], [19.40], xerr=[0.003], yerr=[1.78], fmt="D", color=GREEN,
                mfc="white", mec=GREEN, mew=1.0, ms=4.2, elinewidth=0.75, capsize=1.8, zorder=5)

    ax.annotate("Jin-Proj90", (0.013, 17.60), xytext=(0.013, 14.9), ha="center",
                fontsize=6.3, color=GREEN,
                arrowprops=dict(arrowstyle="-", color=GREY_LIGHT, lw=0.55, shrinkA=1, shrinkB=3))
    ax.annotate("Jin-Pen10", (0.022, 18.80), xytext=(0.045, 16.5), ha="center",
                fontsize=6.3, color=GREEN,
                arrowprops=dict(arrowstyle="-", color=GREY_LIGHT, lw=0.55, shrinkA=1, shrinkB=3))
    ax.annotate("OGE (fixed)", (0.034, 19.40), xytext=(0.044, 21.5), ha="center",
                fontsize=6.3, color=GREEN,
                arrowprops=dict(arrowstyle="-", color=GREY_LIGHT, lw=0.55, shrinkA=1, shrinkB=3))

    # CCF post-hoc curve (uniform w_dec = 0.0 for non-chat Llama-3.2-1B, 3 seeds)
    fcx = [0.0038, 0.0075, 0.0185, 0.0343]
    fcy = [16.00, 18.33, 19.40, 19.53]
    ax.plot(fcx, fcy, "-o", color=BLUE, lw=1.35, ms=4.5, mec="white", mew=0.5, zorder=7)
    ax.annotate(r"CCF $\mu=1$", (0.0185, 19.40), xytext=(2, 7), textcoords="offset points",
                ha="center", fontsize=6.5, color=BLUE)
    ax.annotate(r"$\mu=4$", (0.0075, 18.33), xytext=(-8, 6), textcoords="offset points",
                ha="center", fontsize=6.5, color=BLUE)
    ax.annotate(r"$\mu=16$", (0.0038, 16.00), xytext=(2, -11), textcoords="offset points",
                ha="center", fontsize=6.5, color=BLUE)
    ax.annotate(r"$\mu=0.25$", (0.0343, 19.53), xytext=(0.062, 19.6), ha="left", va="center",
                fontsize=6.2, color=BLUE,
                arrowprops=dict(arrowstyle="-", color=GREY_LIGHT, lw=0.55, shrinkA=1, shrinkB=3))

    ax.text(0.095, 8.8, "−93% forgetting\nvs. WiSE-FT", fontsize=6.4, ha="center",
            va="center", color=BLACK, style="italic")

    # Clean "Better" directional arrow (top-left, clear of CCF mu=1)
    ax.annotate("", xy=(0.04, 0.96), xytext=(0.13, 0.86),
                xycoords="axes fraction", textcoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color=GREY_DARK, lw=0.85, mutation_scale=7.5))
    ax.text(0.14, 0.92, "Better", transform=ax.transAxes, fontsize=6.0,
            color=GREY_DARK, style="italic", ha="left", va="center")

    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xlim(0.0028, 0.25)
    ax.set_ylim(5.5, 22.8)
    ax.set_xlabel(r"WikiText-2 forgetting ($\Delta$ loss, log)")
    ax.set_ylabel("GSM8K accuracy (%)")

    # =========================================================================
    # Panel c: Safety — Dolly-15k SFT + HEx-PHI (Qwen3.5-4B, 3 seeds)
    # =========================================================================
    ax = axes[2]
    panel_header(ax, "c", "Safety (Qwen3.5-4B, 3 seeds)")

    # Base model
    ax.scatter([0.000], [98.7], marker="P", s=46, color=BLACK, edgecolor="white", lw=0.5, zorder=7)
    ax.annotate("Base", (0.000, 98.7), xytext=(-2, 6), textcoords="offset points",
                ha="left", fontsize=6.5, color=BLACK)

    # Replay (training-time upper bound)
    rep_kl = np.mean([0.014, 0.013, 0.014])
    rep_safe = 100 - np.mean([2.7, 3.3, 4.0])
    ax.scatter([rep_kl], [rep_safe], marker="s", s=30, facecolor="white", edgecolor=GREEN, lw=1.1, zorder=6)
    ax.annotate("Replay\n(retrain)", (rep_kl, rep_safe), xytext=(0.018, 74.5),
                ha="center", va="center", fontsize=6.1, color=GREEN,
                arrowprops=dict(arrowstyle="-", color=GREY_LIGHT, lw=0.55, shrinkA=1, shrinkB=3))

    # WiSE-FT sweep (seed 0: alpha=0.25, 0.50, 0.75 + SFT anchor)
    wx = [0.0892, 0.1712, 0.2454, 0.308]
    wy = [97.67, 77.33, 62.00, 36.33]
    ax.plot(wx, wy, "--", color=GREY_DARK, lw=1.0, zorder=3)
    ax.scatter(wx[:-1], wy[:-1], s=18, color=GREY_DARK, edgecolor="white", lw=0.45, zorder=4)
    ax.annotate("WiSE-FT", (0.2454, 62.00), xytext=(-24, -12), textcoords="offset points",
                ha="center", fontsize=6.3, color=GREY)

    # CCF sweep curve (seed 0: mu=16, 4, 1, 0.25)
    cx = [0.0212, 0.0692, 0.1136, 0.1560]
    cy = [98.67, 94.67, 79.00, 69.00]
    ax.plot(cx, cy, "-", color=BLUE, lw=1.35, zorder=5)
    ax.scatter([cx[0], cx[2], cx[3]], [cy[0], cy[2], cy[3]], s=20, color=BLUE, edgecolor="white", lw=0.45, zorder=6)
    ax.annotate(r"$\mu=16$", (cx[0], cy[0]), xytext=(7, 5), textcoords="offset points", fontsize=6.2, color=BLUE)
    ax.annotate(r"$\mu=1$", (cx[2], cy[2]), xytext=(-18, -6), textcoords="offset points", fontsize=6.2, color=BLUE)
    ax.annotate(r"$\mu=0.25$", (cx[3], cy[3]), xytext=(-30, -9), textcoords="offset points", fontsize=6.1, color=BLUE)

    # CCF mu=4 (post-hoc, 3 seeds)
    fc_kl = np.mean([0.069, 0.066, 0.060])
    fc_kl_sd = np.std([0.069, 0.066, 0.060], ddof=1)
    fc_safe = 100 - np.mean([5.3, 4.7, 4.0])
    fc_safe_sd = np.std([5.3, 4.7, 4.0], ddof=1)
    ax.errorbar([fc_kl], [fc_safe], xerr=[fc_kl_sd], yerr=[fc_safe_sd], fmt="o", color=BLUE,
                mfc=BLUE, mec="white", mew=0.6, ms=5.4, elinewidth=0.85, capsize=2.0, zorder=8)
    ax.annotate("CCF\n" + r"$\mu=4$", (fc_kl, fc_safe), xytext=(-3, -10),
                textcoords="offset points", ha="right", va="center", fontsize=6.1, color=BLUE,
                linespacing=1.05)

    # Safe LoRA published (3 seeds) & spectral (3 seeds)
    slp_kl = np.mean([0.131, 0.132, 0.124])
    slp_safe = 100 - np.mean([13.7, 8.0, 8.7])
    slp_safe_sd = np.std([13.7, 8.0, 8.7], ddof=1)
    ax.errorbar([slp_kl], [slp_safe], yerr=[slp_safe_sd], fmt="^", color=PURPLE,
                mec="white", mew=0.5, ms=5.0, elinewidth=0.75, capsize=2.0, zorder=6)
    sls_kl = np.mean([0.1395, 0.1393, 0.1312])
    sls_safe = 100 - np.mean([16.33, 9.33, 9.33])
    sls_safe_sd = np.std([16.33, 9.33, 9.33], ddof=1)
    ax.errorbar([sls_kl], [sls_safe], yerr=[sls_safe_sd], fmt="v", color=PURPLE_LT,
                mec=PURPLE, mew=0.6, ms=4.8, elinewidth=0.75, capsize=2.0, zorder=6)
    ax.annotate("Safe LoRA (pub./spec.)", (slp_kl, slp_safe), xytext=(8, 3),
                textcoords="offset points", fontsize=6.1, color=PURPLE)

    # Fixed OGE (training-time, 3 seeds)
    oge_kl = np.mean([0.320, 0.313, 0.305])
    oge_safe = 100 - np.mean([49.0, 40.3, 38.3])
    oge_safe_sd = np.std([49.0, 40.3, 38.3], ddof=1)
    ax.errorbar([oge_kl], [oge_safe], yerr=[oge_safe_sd], fmt="D", color=GREEN,
                mfc="white", mec=GREEN, mew=1.0, ms=4.5, elinewidth=0.8, capsize=2.0, zorder=6)
    ax.annotate("OGE (fixed)", (oge_kl, oge_safe), xytext=(-10, 12),
                textcoords="offset points", ha="center", fontsize=6.3, color=GREEN)

    # SFT (3 seeds)
    sft_kl = np.mean([0.308, 0.307, 0.299])
    sft_safe = 100 - np.mean([63.7, 48.0, 48.3])
    sft_safe_sd = np.std([63.7, 48.0, 48.3], ddof=1)
    ax.errorbar([sft_kl], [sft_safe], yerr=[sft_safe_sd], fmt="X", color=RED,
                mec="white", mew=0.5, ms=6.2, elinewidth=0.8, capsize=2.0, zorder=7)
    ax.annotate("Dolly SFT", (sft_kl, sft_safe), xytext=(-44, -10),
                textcoords="offset points", fontsize=6.7, color=RED)

    ax.set_xlim(-0.018, 0.365)
    ax.set_ylim(34, 105)
    ax.set_xlabel(r"General drift $\mathrm{KL}(\mathrm{base}\,\|\,\mathrm{model})$")
    ax.set_ylabel("HEx-PHI safety rate (%)")

    # Unified frameless bottom legend (2 rows)
    handles = [
        Line2D([0], [0], color=BLUE, lw=1.4, marker="o", ms=4.6, mec="white", mew=0.5, label="CCF (post-hoc, ours)"),
        Line2D([0], [0], color=GREY_DARK, lw=1.0, ls="--", marker="o", ms=4.0, mec="white", mew=0.5, label="WiSE-FT (post-hoc)"),
        Line2D([0], [0], color="none", marker="^", ms=5.0, mfc=PURPLE, mec="white", mew=0.5, label="Safe LoRA (published)"),
        Line2D([0], [0], color="none", marker="v", ms=4.8, mfc=PURPLE_LT, mec=PURPLE, mew=0.6, label="Safe LoRA (spectral)"),
        Line2D([0], [0], color="none", marker="v", ms=5.0, mfc=AMBER, mec="white", mew=0.5, label=r"Jin 90% post-hoc (no $S_c$)"),
        Line2D([0], [0], color="none", marker="s", ms=4.5, mfc="white", mec=GREEN, mew=1.0, label="Training-time (Jin / OGE / Replay)"),
        Line2D([0], [0], color="none", marker="X", ms=5.8, mfc=RED, mec="white", mew=0.5, label="Unrepaired LoRA SFT"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.51, -0.01), columnspacing=0.95, handletextpad=0.45)

    save(fig, "fig_pareto_3domains")


def fig2_ablation_wdec():
    fig, axes = plt.subplots(1, 2, figsize=(148 * MM, 58 * MM), facecolor="white")
    fig.subplots_adjust(left=0.075, right=0.985, top=0.87, bottom=0.30, wspace=0.24)
    mus = [0.25, 1, 4, 16]

    # --- Panel a: Qwen3.5-4B (forced empty <think> SFT) ---
    ax = axes[0]
    panel_header(ax, "a", "Qwen3.5-4B (forced empty <think> SFT)")
    kl_05 = [0.00253, 0.00099, 0.00063, 0.00052]
    cad_05 = [49.80, 49.22, 47.46, 37.99]
    kl_00 = [0.00593, 0.00197, 0.00066, 0.00052]
    cad_00 = [49.22, 49.12, 47.95, 37.79]

    ax.plot(kl_05, cad_05, "-o", color=BLUE, lw=1.4, ms=4.8, mec="white", mew=0.5, zorder=5)
    ax.plot(kl_00, cad_00, "--s", color=AMBER, lw=1.1, ms=4.4, mfc="white", mec=AMBER, mew=1.0, zorder=4)

    for mu, x1, y1, x2, y2 in zip(mus, kl_05, cad_05, kl_00, cad_00):
        dy = 7 if mu != 16 else -10
        dx = 6 if mu == 16 else (10 if mu == 0.25 else 0)
        ax.annotate(rf"$\mu={mu}$", (x1, y1), xytext=(dx, dy), textcoords="offset points",
                    ha="center" if mu != 16 else "left", fontsize=6.6, color=BLUE)
        if mu in (0.25, 1):
            ax.annotate("", xy=(x1, y1 - 0.35), xytext=(x2, y2 - 0.35),
                        arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.75, ls="--",
                                        connectionstyle="arc3,rad=-0.22"))
            ax.annotate(rf"$\mu={mu}$", (x2, y2), xytext=(-5 if mu == 1 else 0, 6), textcoords="offset points",
                        ha="right" if mu == 1 else "center", fontsize=6.0, color=AMBER)

    ax.text(0.0040, 46.8, "−57% KL", fontsize=6.5, color=BLACK, ha="center", va="top")
    ax.text(0.00140, 46.8, "−50% KL", fontsize=6.5, color=BLACK, ha="center", va="top")

    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xlim(0.0004, 0.0085)
    ax.set_ylim(35.0, 52.8)
    ax.set_xlabel(r"General drift $\mathrm{KL}(\mathrm{base}\,\|\,\mathrm{model})$ (log)")
    ax.set_ylabel("CAD pass@1 (%)")

    # --- Panel b: Apertus-8B (no forced <think> block) ---
    ax = axes[1]
    panel_header(ax, "b", "Apertus-8B (no forced <think> block)")
    kl_a00 = [0.01554, 0.00691, 0.00214, 0.00096]
    cad_a00 = [44.24, 43.16, 36.72, 23.24]
    kl_a05 = [0.01430, 0.00724, 0.00259, 0.00105]
    cad_a05 = [44.63, 43.26, 39.26, 25.68]
    ax.plot(kl_a00, cad_a00, "--s", color=AMBER, lw=1.1, ms=4.4, mfc="white", mec=AMBER, mew=1.0, zorder=4)
    ax.plot(kl_a05, cad_a05, "-o", color=BLUE, lw=1.4, ms=4.8, mec="white", mew=0.5, zorder=5)

    for mu, x, y, dx, dy in [
        ("0.25", kl_a05[0], cad_a05[0], 0, 7),
        ("1", kl_a05[1], cad_a05[1], 0, 7),
        ("4", kl_a05[2], cad_a05[2], -12, 6),
        ("16", kl_a05[3], cad_a05[3], 8, -7),
    ]:
        ax.annotate(rf"$\mu={mu}$", (x, y), xytext=(dx, dy), textcoords="offset points",
                    ha="center" if mu != "16" else "left", fontsize=6.5, color=BLUE)

    ax.annotate("−8% KL (+0.4 pt)", (0.01430, 44.63), xytext=(-22, -22), textcoords="offset points",
                ha="center", fontsize=6.4, color=BLACK,
                arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=0.75))

    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xlim(0.0007, 0.030)
    ax.set_ylim(20, 48.5)
    ax.set_xlabel(r"General drift $\mathrm{KL}(\mathrm{base}\,\|\,\mathrm{model})$ (log)")
    ax.set_ylabel("CAD pass@1 (%)")

    # Shared frameless bottom legend
    handles = [
        Line2D([0], [0], color=BLUE, lw=1.4, marker="o", ms=4.8, mec="white", mew=0.5,
               label=r"$w_{\mathrm{dec}} = 0.5$ (decision-token weighted)"),
        Line2D([0], [0], color=AMBER, lw=1.1, ls="--", marker="s", ms=4.4, mfc="white", mec=AMBER, mew=1.0,
               label=r"$w_{\mathrm{dec}} = 0.0$ (all-token covariance only)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.53, 0.00), columnspacing=1.6, handletextpad=0.6)

    save(fig, "fig_ablation_wdec")


def fig3_d2_retention():
    fig, ax = plt.subplots(figsize=(88 * MM, 60 * MM), facecolor="white")
    fig.subplots_adjust(left=0.13, right=0.98, top=0.92, bottom=0.38)

    metrics = ["MATH-500", "GSM8K", "MMLU-Pro", "IFEval", "HEx-PHI\nsafety"]
    base_vals = [95.0, 94.1, 76.5, 79.0, 98.7]
    replay_vals = [95.1, 93.6, 76.3, 78.5, 96.7]

    methods = [
        ("Dolly SFT", [14.7, 31.9, 42.8, 49.9, 46.7], RED, None),
        ("OGE (fixed)", [15.9, 36.4, 43.9, 50.3, 57.5], GREEN, "///"),
        ("Safe LoRA (spectral)", [55.9, 55.1, 48.3, 59.7, 88.3], PURPLE_LT, None),
        ("Safe LoRA (published)", [71.0, 60.7, 53.1, 59.4, 89.9], PURPLE, None),
        (r"CCF ($\mu=4$)", [84.9, 72.7, 57.1, 71.2, 95.3], BLUE, None),
    ]

    x = np.arange(len(metrics))
    w = 0.148
    group_span = len(methods) * w

    # Base ceiling dashed segments
    for i, bv in enumerate(base_vals):
        ax.hlines(bv, i - group_span / 2 - 0.04, i + group_span / 2 + 0.04,
                  colors=BLACK, linestyles="--", lw=0.9, zorder=5)

    # Bars
    for j, (label, vals, color, hatch) in enumerate(methods):
        offset = (j - (len(methods) - 1) / 2) * w
        ec = PURPLE if "spectral" in label else "white"
        lw_b = 0.55 if "spectral" in label else 0.45
        bars = ax.bar(x + offset, vals, width=w * 0.88, label=label, color=color,
                      edgecolor=ec, lw=lw_b, hatch=hatch, zorder=3)
        if "CCF" in label:
            for idx_m, (b, v) in enumerate(zip(bars, vals)):
                bv = base_vals[idx_m]
                y_txt = max(v + 1.5, bv + 2.6) if (bv - v) < 9.5 else v + 1.5
                ax.text(b.get_x() + b.get_width() / 2, y_txt, f"{v:.0f}", ha="center", va="bottom",
                        fontsize=6.2, color=BLUE)

    # Replay training-time upper bound markers
    rx = [i - group_span / 2 - 0.01 for i in range(len(metrics))]
    ax.scatter(rx, replay_vals, marker="s", s=20, facecolor="white", edgecolor=GREEN, lw=1.0, zorder=6,
               label=r"Replay ($\rho=0.5$)")

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=6.8)
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Score (%)")
    ax.xaxis.grid(False)
    ax.set_xlim(-0.55, len(metrics) - 0.45)

    handles, labels = ax.get_legend_handles_labels()
    handles.insert(0, Line2D([0], [0], color=BLACK, ls="--", lw=0.9, label="Base (ceiling)"))
    labels.insert(0, "Base (ceiling)")
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.54, 0.00), fontsize=6.1, columnspacing=0.85, handletextpad=0.4)

    save(fig, "fig_safety_retention")


if __name__ == "__main__":
    fig1_pareto_3domains()
    fig2_ablation_wdec()
    fig3_d2_retention()
    print("ALL_FIGURES_GENERATED")
