"""Generate English publication figures from archived numerical results."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import apply_style, figsize_mm, save_figure

OUT_DIR = Path(sys.argv[1])
OUT_DIR.mkdir(parents=True, exist_ok=True)

BASE_DIR = ROOT / "results/baseline"
NW_DIR = ROOT / "results/nearwall"

CURVES_PATH = OUT_DIR / "curves.npz"
if not CURVES_PATH.exists():
    CURVES_PATH = ROOT / "figure_data/curves.npz"

D = np.load(CURVES_PATH)
B = np.load(NW_DIR / "fig3_curves.npz")
F = np.load(NW_DIR / "fk_curves.npz")
C = np.load(NW_DIR / "fig4_curves.npz")

K = "#202D3D"
U = "#0468A8"
O = "#CE500E"
G = "#00816D"
P = "#914B92"
A = "#697889"
PALE = "#FAEDD8"

FIG_NAMES = {
    "1": "fig1_three_way_survival",
    "2": "fig2_density_and_fichera",
    "3": "fig3_ballistic_partition_error",
    "4": "fig4_3d_stiou_operator",
    "5": "fig5_feynman_kac_estimator",
    "6": "fig6_kramers_slip_2d_3d",
    "S": "figS_nearwall_strata",
}

TIME_LABEL = r"Time  $\tau$"
PROB_LABEL = r"Survival  $\tilde S$"
RATIO_LABEL = r"Ballistic ratio  $r$"


def canvas(height_mm: float = 82.0, width_mm: float = 155.0) -> None:
    global fig, H, W
    W, H = width_mm, height_mm
    fig = plt.figure(figsize=figsize_mm(width_mm, height_mm), layout="none")


def panel(
    idx: int,
    title: str,
    xlab: str,
    ylab: str,
    top: float = 12.0,
    height: float = 44.0,
    left: float | None = None,
    width: float = 58.0,
):
    if left is None:
        left = 15.0 + 77.0 * (idx % 2)
    ax = fig.add_axes([left / W, 1.0 - (top + height) / H, width / W, height / H])
    fig.text((left - 11.0) / W, 1.0 - (top - 7.0) / H, chr(97 + idx), ha="left", va="center", weight="bold", size=12, color=K)
    fig.text((left - 4.0) / W, 1.0 - (top - 7.0) / H, title, va="center", weight="bold", size=9.4, color=K)
    ax.set(xlabel=xlab, ylabel=ylab)
    ax.set_axisbelow(True)
    ax.grid(axis="y", lw=0.45, c="#DBE3E9")
    ax.tick_params(length=2.3, pad=2)
    for sp in ax.spines.values():
        sp.set_color("#657685")
    return ax


def line(ax, x, y, label: str, color: str, ls: str = "-", marker: str = "", step: int = 1, lw: float = 1.48, **kw):
    assert len(x) == len(y) and np.isfinite(y).all()
    return ax.plot(
        x, y, label=label, color=color, ls=ls, lw=lw,
        marker=marker, markevery=step, ms=3.35, mew=0.9, mfc="white", **kw
    )[0]


def add_legend(items, y_mm: float, cols: int, x: float = 0.5, size: float = 8.5) -> None:
    fig.legend(
        handles=items, ncol=cols, loc="center", bbox_to_anchor=(x, 1.0 - y_mm / H),
        fontsize=size, labelcolor=K, handlelength=2.25, columnspacing=1.25,
        handletextpad=0.5, borderaxespad=0, labelspacing=0.55,
    )


def finish(prefix: str) -> None:
    save_figure(fig, OUT_DIR / FIG_NAMES[prefix], formats=("pdf", "png"))
    plt.close(fig)


def ref(ax, val: float, vertical: bool = False, color: str = A, ls: str = "--") -> None:
    (ax.axvline if vertical else ax.axhline)(val, color=color, ls=ls, lw=0.85, zorder=1)


def surv_axes(ax) -> None:
    ax.set_ylim(-0.04, 1.08)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])


def plot_curve_panels() -> None:
    canvas(86)
    ax0 = panel(0, r"First-passage density  $(\tilde\kappa,\tilde\mu)=(0.75,0.35)$", TIME_LABEL, r"Density  $\tilde f(\tau)$")
    ax1 = panel(1, r"Near-wall survival  $\tau=1$", r"Velocity  $u$", PROB_LABEL)
    ref(ax0, 0.0)
    ref(ax1, 0.0, vertical=True)
    for key, label, c, ls in zip(
        ["pde_dens", "c_dens_np", "so_dens_np", "p_dens_np"],
        ["PDE", "CMHN", "CMHN-SurvOnly", "Vanilla-PINN"],
        [K, U, G, O],
        ["-", "--", "-.", ":"],
    ):
        line(ax0, D["tau_std"], D[key], label, c, ls)
    ax0.set(xlim=(0, 4), xticks=range(5), ylim=(-0.073, 0.205))
    for key, label, c, ls in zip(
        ["pde_bdy", "cm_bdy", "cm_zero", "fb_bdy"],
        ["PDE", "CMHN", r"CMHN ($\xi\downarrow 0$)", "FullBC-MHN"],
        [K, U, G, P],
        ["-", "--", ":", "-."],
    ):
        line(ax1, D["u_sl"], D[key], label, c, ls)
    ax1.set(xlim=(-2, 2), xticks=range(-2, 3))
    surv_axes(ax1)
    for ax, xpos in [(ax0, 0.25), (ax1, 0.75)]:
        add_legend(ax.lines[1:], 77, 2, xpos)
    finish("2")

    canvas(162)
    titles = ["Kolmogorov limit", "Initial retreat", "Moderate damping", "Inflow at the wall"]
    notes = [
        r"$\tilde\kappa=0,\ u_0=0$",
        r"$\tilde\kappa=0.5,\ \tilde\mu=0.3,\ u_0=-0.8$",
        r"$\tilde\kappa=1.5,\ \tilde\mu=0.6,\ u_0=0.5$",
        r"$\xi_0=0,\ u_0=-1,\ \tilde\kappa=0$",
    ]
    for i, title in enumerate(titles):
        top = 18 + 75 * (i // 2)
        ax = panel(i, title, TIME_LABEL, PROB_LABEL, top=top, height=42)
        ax.text(0, 1.005, notes[i], transform=ax.transAxes, fontsize=9, color=A)
        if i < 3:
            x = D["tau_std"]
            l0 = line(ax, x, D[f"pde{i}"], "PDE", K)
            l1 = line(ax, x[::5], D[f"mc{i}"][::5], "MC", G, "none", "o")
            l2 = line(ax, x, D[f"cmhn{i}"], "CMHN", U, "--")
            l3 = line(ax, x, D[f"mlp{i}"], "EqualCap-MLP", O, ":")
            surv_axes(ax)
        else:
            df = pd.read_csv(BASE_DIR / "table1b_mckean_exact.csv")
            x = D["tau_mk"]
            line(ax, x, df.mckean_exact, "McKean", K)
            line(ax, x, df.gpu_mc_500k, "MC", G, "none", "o")
            line(ax, x, df.pde_481x321, "PDE", O, ":", "s")
            line(ax, x, D["cmhn_mk"], "CMHN", U, "--", "^")
            ax.set_ylim(0.70, 1.03)
        ax.set_xlim(0, x[-1])
    add_legend([l0, l1, l2, l3], 74, 4)
    add_legend([l0, l1, l2, l3], 153, 2, 0.25)
    add_legend(ax.lines, 153, 2, 0.75)
    finish("1")


def front_axes(ax) -> None:
    ax.set(xlim=(0, 2.15), xticks=[0, 0.5, 1, 1.5, 2])
    surv_axes(ax)
    ref(ax, 1.0, vertical=True, color=K)


def plot_nearwall() -> None:
    canvas(94)
    ax0 = panel(0, r"Near-wall crossing  $u=1,\ \tilde\kappa=0$", RATIO_LABEL, PROB_LABEL, height=46)
    ax1 = panel(1, "Lower-tail quantile", r"Initial clearance  $\xi$", r"Scaled quantile  $q_{0.05}/\xi$", height=46)
    ax0.axvspan(1.0, 1.5, color=PALE, zorder=0)
    front_axes(ax0)
    ref(ax0, 1.5, vertical=True, color=O, ls=":")
    handles = []
    for key, suffix, c1, c2 in [("0p025", "0.025", A, G), ("0p0002", "0.0002", K, U)]:
        x = B[f"r_{key}"]
        handles.append(line(ax0, x, B[f"mc_{key}"], r"MC $\xi=$" + suffix, c1))
        handles.append(line(ax0, x, B[f"cmhn_{key}"], r"CMHN $\xi=$" + suffix, c2, "--", "s" if c2 == G else "", 140))

    df = pd.read_csv(NW_DIR / "geometric_scaling.csv")
    x = df.xi.values
    y = df.q05_norm_cmhn_mean.values
    sd = df.q05_norm_cmhn_sd.values
    ax1.set(xscale="log", xlim=(0.00013, 0.24), ylim=(0, 1.8), yticks=[0, 0.5, 1, 1.5])
    ax1.xaxis.set_minor_locator(NullLocator())
    ref(ax1, 1.0)
    ref(ax1, 1.5, vertical=False, color=O, ls=":")
    ref(ax1, 0.08, vertical=True, color=G, ls="-.")
    ax1.fill_between(x, y - sd, y + sd, color=U, alpha=0.19)
    q_handles = [
        line(ax1, x, df.q05_norm_mc_orderstat, "MC", K, "-", "o"),
        line(ax1, x, y, r"CMHN $\pm$ SD (5 seeds)", U, "--", "s"),
    ]
    add_legend([handles[0], handles[2], handles[1], handles[3]], 78, 2, 0.25, 8.05)
    add_legend(q_handles, 78, 2, 0.75, 8.3)
    add_legend([Patch(facecolor=PALE, label=r"Silent band  $1<r\leq1.5$")], 88, 1, 0.25)
    add_legend([Line2D([], [], color=G, ls="-.", label=r"Training limit  $\xi=0.08$")], 88, 1, 0.75)
    finish("3")

    canvas(100)
    ax0 = panel(0, "Near-wall survival", RATIO_LABEL, PROB_LABEL, height=50, width=55)
    front_axes(ax0)
    s_handles = []
    for key, c1, c2, tag in [("3d_0p09", K, U, "3D"), ("0p025", A, G, "2D")]:
        x = B[f"r_{key}"]
        s_handles.append(line(ax0, x, B[f"mc_{key}"], f"{tag} MC", c1))
        s_handles.append(line(ax0, x, B[f"cmhn_{key}"], f"{tag} CMHN", c2, "--", "^" if tag == "3D" else "s", 160))
    s_handles.append(line(ax0, x, B["pde_0p025"], "2D CMHN-PDE", O, "-.", "o", 160))
    add_legend(s_handles, 87, 2, 0.246, 8.3)

    ax1 = panel(1, "Absolute error by stratum", "Absolute survival error", "", height=50, left=99, width=53)
    ax1.grid(False)
    ax1.grid(axis="x", lw=0.45, c="#DBE3E9")
    keys = ["pre_arrival", "transitional", "post_arrival", "grazing", "inflow_probe", "neg_drift"]
    names = ["Pre", "Transition", "Post", "Grazing", "Inflow", "Neg. drift"]
    ax1.set(yticks=range(6), yticklabels=names, ylim=(5.5, -0.5), xlim=(0, 0.14), xticks=[0, 0.04, 0.08, 0.12])
    for j, (dim, method, color) in enumerate([("2d", "CMHN", U), ("3d", "CMHN-3D", O)]):
        df = pd.read_csv(BASE_DIR / f"table2_stratified_{dim}.csv")
        df = df[df.method == method].set_index("stratum").loc[keys]
        ys = np.arange(6) + 0.15 * (2 * j - 1)
        ax1.hlines(ys, df.mae, df.q99, color=color, lw=1.0)
        for val, marker, stat in [(df.mae, "o", "MAE"), (df.q99, "s", r"$Q_{0.99}$")]:
            ax1.plot(
                val, ys, ls="none", marker=marker, c=color,
                mfc="white" if marker == "s" else color, ms=4, label=f"{dim.upper()} {stat}"
            )
    add_legend(ax1.lines, 87, 2, 0.76, 9.0)
    finish("S")


def plot_operator_fk_kramers() -> None:
    canvas(83)
    for i in range(2):
        cfg = C[f"cfg_{i}"]
        ttl = rf"$\xi_0={cfg[0]:.2f},\ u_0={cfg[1]:.2f},\ \tilde\kappa={cfg[3]:.2f}$"
        ax = panel(i, ttl, TIME_LABEL, PROB_LABEL)
        x = C["tau_3d"]
        for key, label, c, ls in [
            ("mlp", "EqualCap-MLP-3D", O, ":"),
            ("rbf", "PCA-RBF-3D", P, "-."),
            ("cmhn", "CMHN-3D", U, "-"),
        ]:
            line(ax, x, C[f"{key}_{i}"], label, c, ls)
        line(ax, x[::3], C[f"mc_{i}"][::3], r"MC ($2\times10^5$)", K, "none", "o", lw=1.0)
        surv_axes(ax)
        ax.set(xlim=(0, 4), xticks=range(5))
    add_legend(ax.lines[::-1], 76, 4)
    finish("4")

    canvas(94)
    for i, case in enumerate(["0.75, 0.35, 1.0, -0.4", "2.05, 0.60, 0.9, 0.3"]):
        ax = panel(i, f"2D-{i + 1}    ({case})", TIME_LABEL, "Error, bound or residual", height=48)
        x = F["tau_eval"][1:]
        ax.set(yscale="log", ylim=(6e-5, 500), xlim=(0.18, 4.13), xticks=[0.25, 1, 2, 3, 4])
        ax.set_yticks(10.0 ** np.arange(-4, 3))
        ax.yaxis.set_minor_locator(NullLocator())
        for key, label, c, ls, m in [
            ("pde_err", "CMHN-PDE error", U, "-", "o"),
            ("pde_ucl_pt", "CMHN-PDE 95% UCL", U, "--", "s"),
            ("cmhn_err", "CMHN error", P, "-", "^"),
            ("cmhn_ucl_pt", "CMHN 95% UCL", P, "--", "v"),
            ("pde_grid_max", "Max. grid residual", O, ":", "D"),
        ]:
            y = F[f"Case_{i + 1}_{key}"][1:]
            assert min(y) > 0 and max(y) < 500
            line(ax, x, y, label, c, ls, m)
    add_legend(ax.lines, 84, 3)
    finish("5")

    canvas(137)
    for i, name in enumerate(["table4_kramers_scaling_2d", "table4b_kramers_scaling_3d"]):
        df = pd.read_csv(BASE_DIR / f"{name}.csv")
        ax = panel(
            i,
            "2D damping" if i == 0 else "3D symmetric damping",
            r"$\tilde\kappa$" if i == 0 else r"$\tilde\kappa=\tilde\gamma$",
            "Max. survival error",
            height=39,
        )
        ax.set(xscale="log", yscale="log", xlim=(0.21 if i == 0 else 0.42, 8.65), ylim=(0.002, 1.35))
        ticks = [0.25, 0.5, 1, 2, 4, 8][i:]
        ax.set_xticks(ticks, [str(v) for v in ticks])
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_minor_locator(NullLocator())
        lim = 3.0 if i == 1 else 3.6
        band = ax.axvspan(lim, 8.2, color=PALE, label="Extrapolation")
        ref(ax, lim, vertical=True, color=O, ls=":")
        if i == 1:
            ref(ax, 3.5, vertical=True, color=A)
        fig.text(
            0.25 + 0.5 * i,
            1.0 - 64.0 / H,
            r"$\tilde\gamma=3.0$   /   $\tilde\kappa=3.5$" if i == 1 else r"$\tilde\kappa=3.6$",
            ha="center", size=9, color=O,
        )
        x = df.iloc[:, 0]
        for col, label, c, ls, m in zip(
            df.columns[2:5],
            ["Naive SK", "Slip correction", "CMHN" if i == 0 else "CMHN-3D"],
            [A, G, U],
            ["--", "-.", "-"],
            ["v", "s", "o"],
        ):
            assert min(df[col]) > 0.002
            line(ax, x, df[col], label, c, ls, m)

    df = pd.read_csv(BASE_DIR / "table4c_kramers_3d_asymmetric.csv")
    ax = panel(2, "3D asymmetric damping", r"$(\tilde\kappa,\tilde\gamma)$", "Max. survival error", top=81, height=37, width=135)
    for j, (col, c, label) in enumerate(zip(df.columns[3:6], [A, G, U], ["Naive SK", "Slip correction", "CMHN / CMHN-3D"])):
        ax.bar(np.arange(len(df)) + 0.25 * (j - 1), df[col], 0.24, color=c, edgecolor="white", label=label, lw=0.35)
    ax.set_xticks(range(len(df)), [f"({k:g}, {g:g})" for k, g in zip(df.kappa, df.gamma)])
    ax.set(xlim=(-0.55, 5.55), ylim=(0, 0.71))
    add_legend([*ax.containers, band], 133, 4)
    finish("6")


def main() -> None:
    apply_style()
    plot_curve_panels()
    plot_nearwall()
    plot_operator_fk_kramers()


if __name__ == "__main__":
    main()
