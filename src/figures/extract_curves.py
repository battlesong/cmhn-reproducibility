"""Extract model and reference curves used by the figure scripts."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import cmhn


def _load_2d_seed0_models(ckpt_dir: Path, device: torch.device) -> dict[str, torch.nn.Module]:
    builders = {
        "CMHN": lambda: cmhn.CMHN2D(use_bf=True, use_c0=True, symmetric_bc=False),
        "CMHN-SurvOnly": lambda: cmhn.CMHN2D(use_bf=True, use_c0=True, symmetric_bc=False),
        "FullBC-MHN": lambda: cmhn.CMHN2D(use_bf=True, use_c0=True, symmetric_bc=True),
        "EqualCap-MLP": lambda: cmhn.EqualCapacityHalfBCMLP2D(hidden=148),
        "Vanilla-PINN": lambda: cmhn.VanillaPINN2D(hidden=146),
    }
    models = {}
    for name, builder in builders.items():
        model = builder().to(device)
        model.load_state_dict(torch.load(ckpt_dir / f"2d_{name}_seed0.pt", map_location=device, weights_only=True))
        model.eval()
        models[name] = model
    return models


def extract(output: Path, baseline_dir: Path, ckpt_dir: Path) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models_2d = _load_2d_seed0_models(ckpt_dir, device)

    tau_std = np.linspace(0.0, 4.0, 161)
    xi_fine = np.linspace(0.0, 6.0, 481)
    u_fine = np.linspace(-4.8, 4.8, 321)
    dt_fine = 0.0025
    tq = torch.from_numpy(tau_std.astype(np.float32)).to(device)

    _ = cmhn.solve_2d_pde_muscl2(0.5, 0.2, tau_std[:5], np.linspace(0.0, 6.0, 61), np.linspace(-4.8, 4.8, 49), 0.01)

    sol_d_fine = cmhn.solve_2d_pde_muscl2(0.75, 0.35, tau_std, xi_fine, u_fine, dt_fine)
    s_dp = cmhn.interp2d_curve(sol_d_fine, xi_fine, u_fine, 0.8, -0.6)
    pde_dens = np.maximum(-np.gradient(s_dp, tau_std), 0.0)
    with torch.no_grad():
        _, c_dens = models_2d["CMHN"].forward_with_density(
            tq, torch.full_like(tq, 0.8), torch.full_like(tq, -0.6),
            torch.full_like(tq, 0.75), torch.full_like(tq, 0.35),
        )
        _, so_dens = models_2d["CMHN-SurvOnly"].forward_with_density(
            tq, torch.full_like(tq, 0.8), torch.full_like(tq, -0.6),
            torch.full_like(tq, 0.75), torch.full_like(tq, 0.35),
        )
    _, p_dens = models_2d["Vanilla-PINN"].forward_with_density(
        tq, torch.full_like(tq, 0.8), torch.full_like(tq, -0.6),
        torch.full_like(tq, 0.75), torch.full_like(tq, 0.35),
    )
    c_dens_np = c_dens.cpu().numpy()
    so_dens_np = so_dens.cpu().numpy()
    p_dens_np = p_dens.detach().cpu().numpy()

    it_1 = int(np.argmin(np.abs(tau_std - 1.0)))
    ix_b = int(np.argmin(np.abs(xi_fine - 0.025)))
    xi_act = float(xi_fine[ix_b])
    u_msl = np.abs(u_fine) <= 2.0
    u_sl = u_fine[u_msl]
    pde_bdy = sol_d_fine[it_1, ix_b, u_msl]
    u_sl_t = torch.from_numpy(u_sl.astype(np.float32)).to(device)
    with torch.no_grad():
        cm_bdy = models_2d["CMHN"](
            torch.ones_like(u_sl_t), torch.full_like(u_sl_t, xi_act), u_sl_t,
            torch.full_like(u_sl_t, 0.75), torch.full_like(u_sl_t, 0.35),
        ).cpu().numpy()
        cm_zero = models_2d["CMHN"](
            torch.ones_like(u_sl_t), torch.zeros_like(u_sl_t), u_sl_t,
            torch.full_like(u_sl_t, 0.75), torch.full_like(u_sl_t, 0.35),
        ).cpu().numpy()
        fb_bdy = models_2d["FullBC-MHN"](
            torch.ones_like(u_sl_t), torch.full_like(u_sl_t, xi_act), u_sl_t,
            torch.full_like(u_sl_t, 0.75), torch.full_like(u_sl_t, 0.35),
        ).cpu().numpy()

    bench_cases = [
        {"kappa": 0.0, "mu": 0.0, "xi0": 1.0, "u0": 0.0},
        {"kappa": 0.5, "mu": 0.3, "xi0": 0.8, "u0": -0.8},
        {"kappa": 1.5, "mu": 0.6, "xi0": 1.0, "u0": 0.5},
    ]
    reg_curves = []
    for idx, bc in enumerate(bench_cases):
        sol_f = cmhn.solve_2d_pde_muscl2(bc["kappa"], bc["mu"], tau_std, xi_fine, u_fine, dt_fine)
        sp_fine = cmhn.interp2d_curve(sol_f, xi_fine, u_fine, bc["xi0"], bc["u0"])
        s_mc, _ = cmhn.gpu_exact_iou_mc_survival(
            bc["kappa"], bc["mu"], bc["xi0"], bc["u0"], tau_std,
            n_paths=400_000, dt_mc=1e-3, seed=202612 + idx, device=str(device),
        )
        with torch.no_grad():
            cs = models_2d["CMHN"](
                tq, torch.full_like(tq, bc["xi0"]), torch.full_like(tq, bc["u0"]),
                torch.full_like(tq, bc["kappa"]), torch.full_like(tq, bc["mu"]),
            ).cpu().numpy()
            ms = models_2d["EqualCap-MLP"](
                tq, torch.full_like(tq, bc["xi0"]), torch.full_like(tq, bc["u0"]),
                torch.full_like(tq, bc["kappa"]), torch.full_like(tq, bc["mu"]),
            ).cpu().numpy()
        reg_curves.append({"pde": sp_fine, "mc": s_mc, "cmhn": cs, "mlp": ms})

    mk_df = pd.read_csv(baseline_dir / "table1b_mckean_exact.csv")
    tau_mk = mk_df["tau"].to_numpy(dtype=np.float64)
    with torch.no_grad():
        t_mk_t = torch.from_numpy(tau_mk.astype(np.float32)).to(device)
        cmhn_mk = models_2d["CMHN"](
            t_mk_t, torch.zeros_like(t_mk_t), torch.full_like(t_mk_t, -1.0),
            torch.zeros_like(t_mk_t), torch.zeros_like(t_mk_t),
        ).cpu().numpy()

    arrays = {
        "tau_std": tau_std,
        "pde_dens": pde_dens,
        "c_dens_np": c_dens_np,
        "so_dens_np": so_dens_np,
        "p_dens_np": p_dens_np,
        "u_sl": u_sl,
        "pde_bdy": pde_bdy,
        "cm_bdy": cm_bdy,
        "cm_zero": cm_zero,
        "fb_bdy": fb_bdy,
        "tau_mk": tau_mk,
        "cmhn_mk": cmhn_mk,
    }
    for i, row in enumerate(reg_curves):
        for key in ("pde", "mc", "cmhn", "mlp"):
            arrays[f"{key}{i}"] = row[key]

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)


if __name__ == "__main__":
    extract(Path(sys.argv[1]), ROOT / "results/baseline", ROOT / "results/validation/checkpoints")
