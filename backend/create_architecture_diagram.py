"""Render the six-stage CleftSkel-AI baseline architecture for publication.

Run from the repository root::

    python backend/create_architecture_diagram.py

Writes ``backend/artifacts/architecture.png`` as a 450-DPI, two-column figure.
All reported metrics below match ``backend/artifacts/evaluation_metrics.json``.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUTPUT = Path(__file__).resolve().parent / "artifacts" / "architecture.png"
EXPORT_DPI = 500
FIGSIZE = (7.16, 6.65)  # IEEE double-column width, inches

NAVY = "#18324B"
SLATE = "#516A80"
BLUE = "#DCEAF4"
PALE = "#F3F6F9"
TEAL = "#DDF1EE"
GOLD = "#F6EBD2"
INK = "#243746"
WHITE = "#FFFFFF"


def add_box(ax, center, size, title, detail, *, face=PALE, edge=SLATE,
            title_size=11.2, detail_size=8.6):
    """Draw a consistently spaced rounded card with print-sized typography."""
    x, y = center
    width, height = size
    ax.add_patch(FancyBboxPatch(
        (x - width / 2, y - height / 2), width, height,
        boxstyle="round,pad=0.008,rounding_size=0.018",
        linewidth=1.35, edgecolor=edge, facecolor=face, zorder=2,
    ))
    ax.text(
        x, y + height * 0.20, title, ha="center", va="center",
        fontsize=title_size, fontweight="bold", color=NAVY, zorder=3,
    )
    ax.text(
        x, y - height * 0.16, detail, ha="center", va="center",
        fontsize=detail_size, color=INK, linespacing=1.22, zorder=3,
    )


def add_arrow(ax, start, end, *, color=SLATE, rad=0.0):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=12,
        linewidth=1.35, color=color,
        connectionstyle=f"arc3,rad={rad}", zorder=1,
        shrinkA=3, shrinkB=3,
    ))


def main() -> None:
    fig, ax = plt.subplots(figsize=FIGSIZE, facecolor=WHITE)
    ax.set_facecolor(WHITE)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.subplots_adjust(left=0.045, right=0.955, top=0.94, bottom=0.01)

    ax.text(
        0.5, 0.985, "CleftSkel-AI: Six-Stage Baseline Architecture",
        ha="center", va="top", fontsize=15, fontweight="bold", color=NAVY,
    )
    ax.text(
        0.5, 0.951, "MobileNetV2 multi-task CVM classification and age-proxy regression",
        ha="center", va="top", fontsize=9.5, color=SLATE,
    )

    # Input, preparation, and shared backbone.
    add_box(
        ax, (0.5, 0.86), (0.70, 0.105),
        "Lateral cephalogram X-ray",
        "RGB input; source image resized to 224 x 224",
        face=BLUE,
    )
    add_box(
        ax, (0.5, 0.70), (0.82, 0.135),
        "Preprocessing and augmentation",
        "MobileNetV2 normalization  |  rotation +/-15 deg, shifts 0.10, zoom 0.15, flip",
        face=PALE,
    )
    add_box(
        ax, (0.5, 0.515), (0.82, 0.145),
        "MobileNetV2 shared feature extractor",
        "Fine-tune final 35 layers; freeze batch normalization; Adam 1e-4\n"
        "128-unit ReLU; L2 1e-4; dropout 0.35; random seed 42",
        face=BLUE,
    )
    add_arrow(ax, (0.5, 0.8075), (0.5, 0.7675))
    add_arrow(ax, (0.5, 0.6325), (0.5, 0.5875))

    # Parallel six-stage classifier and mapped-age regression head.
    add_box(
        ax, (0.27, 0.32), (0.42, 0.19),
        "CVM classification head",
        "6-class softmax (CVMI-1 to CVMI-6)\n"
        "Sparse cross-entropy; sqrt class weights\n"
        "Clipped to [0.5, 2.5]; select by val macro-F1",
        face=TEAL, edge="#3E8B83", title_size=10.6, detail_size=8.1,
    )
    add_box(
        ax, (0.73, 0.32), (0.42, 0.19),
        "Skeletal-age regression head",
        "Linear output; MSE loss weight 0.01\n"
        "Proxy targets from stage_age_map.json\n"
        "Age metrics reflect mapped targets",
        face=GOLD, edge="#B88A3B", title_size=10.3, detail_size=8.1,
    )
    add_arrow(ax, (0.43, 0.4425), (0.31, 0.415), rad=0.04)
    add_arrow(ax, (0.57, 0.4425), (0.69, 0.415), rad=-0.04)

    # Explainability and report products.
    add_box(
        ax, (0.27, 0.15), (0.42, 0.10),
        "Grad-CAM",
        "Coarse activation overlay\nfor visual review",
        face=PALE, edge=SLATE, title_size=10.6, detail_size=8.2,
    )
    add_box(
        ax, (0.73, 0.15), (0.42, 0.10),
        "ReportLab PDF dossier",
        "Stage, confidence, age proxy, image\nmetadata, and research disclaimer",
        face=BLUE, edge=NAVY, title_size=10.6, detail_size=8.0,
    )
    add_arrow(ax, (0.27, 0.225), (0.27, 0.20), color="#3E8B83")
    add_arrow(ax, (0.38, 0.225), (0.62, 0.20), rad=-0.06)
    add_arrow(ax, (0.73, 0.225), (0.73, 0.20), color="#B88A3B")
    add_arrow(ax, (0.485, 0.15), (0.515, 0.15), color=NAVY)

    # Compact baseline results footer. Each pair is validation / test.
    ax.text(
        0.5, 0.075,
        "Aariz: 588 train / 127 val / 126 test (N=841)   |   Accuracy: 44.09% / 46.03%",
        ha="center", va="center", fontsize=8.5, fontweight="bold", color=SLATE,
    )
    ax.text(
        0.5, 0.048,
        "CVMI-5 accuracy: 78.95% / 74.58%   |   Macro-F1: 17.71% / 19.75%",
        ha="center", va="center", fontsize=8.1, color=SLATE,
    )
    ax.text(
        0.5, 0.021,
        "Age targets are stage-mapped proxies; results are research-only and require clinician validation.",
        ha="center", va="center", fontsize=7.7, color=SLATE, style="italic",
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=EXPORT_DPI, bbox_inches="tight", facecolor=WHITE)
    plt.close(fig)
    print(f"Saved architecture diagram: {OUTPUT}")
    print(f"Export resolution: {EXPORT_DPI} DPI; figure size: {FIGSIZE[0]} x {FIGSIZE[1]} inches")


if __name__ == "__main__":
    main()
