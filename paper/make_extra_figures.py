"""Figures 1 and 2 from the values of Tables 2 and 3: ensemble AUROC with intervals and calibration before and after
temperature scaling; operating points of each model.

  python paper/make_extra_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "figures"
BLUE, YELLOW, RED, GREEN = "#1f5fbf", "#e3a800", "#d62728", "#5fa65a"
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})
# model: (ensemble AUROC, lo, hi, ECE before, ECE after, colour)
MODELS = {"Small CNN": (0.809, 0.763, 0.852, 0.182, 0.151, RED),
          "DINOv2-S probe": (0.873, 0.833, 0.909, 0.139, 0.129, YELLOW),
          "DINOv2-S fine-tuned": (0.902, 0.865, 0.934, 0.092, 0.085, GREEN),
          "ConvNeXt-Tiny": (0.928, 0.891, 0.957, 0.057, 0.036, BLUE)}
# model: (sensitivity, specificity at validation threshold, sensitivity at 90% specificity, specificity at 90% sens.)
OPS = {"Small CNN": (0.57, 0.85, 0.440, 0.45), "DINOv2-S probe": (0.82, 0.80, 0.642, 0.64),
       "DINOv2-S fine-tuned": (0.72, 0.92, 0.743, 0.66), "ConvNeXt-Tiny": (0.78, 0.93, 0.807, 0.76)}


def models():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), dpi=200, sharey=True)
    for i, (m, (a, lo, hi, e0, e1, c)) in enumerate(MODELS.items()):
        axes[0].errorbar(a, i, xerr=[[a - lo], [hi - a]], fmt="o", color=c, ms=7, capsize=3)
        axes[0].text(hi + 0.005, i, f"{a:.3f}", va="center", fontsize=7.5)
        axes[1].annotate("", xy=(e1, i), xytext=(e0, i), arrowprops=dict(arrowstyle="->", color=c, lw=1.6))
        axes[1].scatter([e0], [i], color="white", edgecolor=c, s=30, zorder=3)
        axes[1].scatter([e1], [i], color=c, s=30, zorder=3)
        axes[1].text(e0 + 0.005, i + 0.22, f"{e0:.3f} to {e1:.3f}", fontsize=7)
    axes[0].set_yticks(range(len(MODELS)), list(MODELS)); axes[0].set_xlabel("seed-ensemble AUROC [95% CI]")
    axes[0].set_xlim(0.74, 0.99)
    axes[1].set_xlabel("ECE before (open) and after (filled)\ntemperature scaling"); axes[1].set_xlim(0, 0.23)
    for ax in axes:
        ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "fig_models.png"); fig.savefig(OUT / "fig_models.pdf")


def operating_points():
    fig, ax = plt.subplots(figsize=(4.6, 3.6), dpi=200)
    for m, (se, sp, se90, sp90) in OPS.items():
        c = MODELS[m][5]
        ax.scatter(1 - sp, se, color=c, s=60, edgecolor="black", lw=0.5, zorder=3, label=m)
        ax.scatter(0.10, se90, color=c, marker="s", s=28, zorder=3)
        ax.scatter(1 - sp90, 0.90, color=c, marker="^", s=32, zorder=3)
    ax.axvline(0.10, color="0.7", ls=":", lw=1); ax.axhline(0.90, color="0.7", ls=":", lw=1)
    ax.plot([0, 1], [0, 1], color="0.85", lw=0.8)
    ax.scatter([], [], marker="o", color="0.4", label="validation threshold")
    ax.scatter([], [], marker="s", color="0.4", label="at 90% specificity")
    ax.scatter([], [], marker="^", color="0.4", label="at 90% sensitivity")
    ax.set_xlabel("1 - specificity"); ax.set_ylabel("sensitivity")
    ax.set_xlim(0, 0.6); ax.set_ylim(0.4, 1.0); ax.grid(alpha=0.3)
    ax.legend(fontsize=6.8, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(OUT / "fig_operating_points.png"); fig.savefig(OUT / "fig_operating_points.pdf")


if __name__ == "__main__":
    models(); operating_points(); print("wrote figures")
