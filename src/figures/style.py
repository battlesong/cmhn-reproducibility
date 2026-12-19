"""Matplotlib styling utilities for publication figures."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

MM = 1.0 / 25.4


def figsize_mm(width_mm: float, height_mm: float) -> tuple[float, float]:
    return (width_mm * MM, height_mm * MM)


def apply_style() -> None:
    available = {f.name for f in fm.fontManager.ttflist}
    font = next(
        (x for x in ("Helvetica", "Arial", "Liberation Sans", "DejaVu Sans") if x in available),
        "DejaVu Sans",
    )
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [font],
        "mathtext.fontset": "stixsans",
        "mathtext.default": "it",
        "font.size": 9.0,
        "axes.labelsize": 9.5,
        "axes.titlesize": 9.0,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "axes.linewidth": 0.6,
        "axes.edgecolor": "#333333",
        "axes.labelcolor": "#202D3D",
        "text.color": "#202D3D",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelpad": 2.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.pad": 2.0,
        "ytick.major.pad": 2.0,
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "lines.linewidth": 1.1,
        "lines.markersize": 3.6,
        "lines.markeredgewidth": 0.6,
        "legend.frameon": False,
        "legend.handlelength": 1.8,
        "legend.handletextpad": 0.5,
        "legend.borderaxespad": 0.3,
        "legend.labelspacing": 0.35,
        "patch.linewidth": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": 300,
        "figure.constrained_layout.use": False,
    })


def save_figure(fig: plt.Figure, stem, formats: tuple[str, ...] = ("pdf", "png")) -> None:
    for ext in formats:
        fig.savefig(f"{stem}.{ext}", dpi=220 if ext == "png" else None)
    print("[figure] saved " + ", ".join(f"{stem}.{e}" for e in formats))
