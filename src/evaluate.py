"""Validation, paired statistics, timing, and OOD robustness experiments."""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["OMP_NUM_THREADS"] = "12"
os.environ["NUMBA_NUM_THREADS"] = "12"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numba as nb
import numpy as np
import pandas as pd
import scipy.special as sps
import scipy.stats as spstats
import scipy.stats.qmc as qmc
import torch
import torch.nn as nn

nb.set_num_threads(min(12, nb.config.NUMBA_DEFAULT_NUM_THREADS))

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cmhn


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    lo = 0.0 if k <= 0 else float(spstats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k >= n else float(spstats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def clopper_pearson_one_sided_ub(k: int, n: int, alpha: float = 0.05) -> float:
    return 1.0 if k >= n else float(spstats.beta.ppf(1.0 - alpha, k + 1, n - k))


def invert_survival_quantile(tau_grid: np.ndarray, surv_curve: np.ndarray, alpha: float) -> float:
    cdf = 1.0 - surv_curve
    if cdf[-1] < alpha:
        return float("nan")
    idx = int(np.searchsorted(cdf, alpha))
    if idx <= 0:
        return float(tau_grid[0])
    c0, c1 = float(cdf[idx - 1]), float(cdf[idx])
    t0, t1 = float(tau_grid[idx - 1]), float(tau_grid[idx])
    if c1 <= c0 + 1e-15:
        return t1
    return t0 + (t1 - t0) * (alpha - c0) / (c1 - c0)


def mc_quantile_with_ci(
    tau_grid: np.ndarray, surv_mc: np.ndarray, n_paths: int, alpha: float
) -> Tuple[float, float, float]:
    q_pt = invert_survival_quantile(tau_grid, surv_mc, alpha)
    se_a = math.sqrt(alpha * (1.0 - alpha) / n_paths)
    a_lo = max(alpha - 1.95996398454 * se_a, 1e-12)
    a_hi = min(alpha + 1.95996398454 * se_a, 1.0 - 1e-12)
    return q_pt, invert_survival_quantile(tau_grid, surv_mc, a_lo), invert_survival_quantile(tau_grid, surv_mc, a_hi)


def compute_detailed_bin_validity(
    pred_curves: np.ndarray, ref_curves: np.ndarray, tau_grid: np.ndarray
) -> Dict[str, float]:
    edges = np.linspace(0.0, 4.0, 9)
    idx = [int(np.argmin(np.abs(tau_grid - e))) for e in edges]
    p_s = pred_curves[:, idx]
    r_s = ref_curves[:, idx]
    p_bins = np.concatenate([p_s[:, :-1] - p_s[:, 1:], p_s[:, -1:]], axis=1)
    r_bins = np.concatenate([r_s[:, :-1] - r_s[:, 1:], r_s[:, -1:]], axis=1)

    total_mass = np.sum(p_bins, axis=1)
    raw_mass_err = float(np.mean(np.abs(total_mass - 1.0)))
    raw_mass_max_err = float(np.max(np.abs(total_mass - 1.0)))
    illegal_bin_pct = float(np.mean((p_bins < -1e-6) | (p_bins > 1.0 + 1e-6)) * 100.0)
    neg_bin_pct = float(np.mean(p_bins < -1e-6) * 100.0)
    undef_kl_curve = np.any((p_bins <= 0.0) & (r_bins > 0.0), axis=1)
    undef_raw_kl_pct = float(np.mean(undef_kl_curve) * 100.0)
    raw_tv = float(np.mean(0.5 * np.sum(np.abs(p_bins - r_bins), axis=1)))

    eps = 1e-6
    r_pos = np.clip(r_bins, eps, 1.0)
    r_pos = r_pos / np.sum(r_pos, axis=1, keepdims=True)
    p_pos = np.clip(p_bins, eps, 1.0)
    p_pos = p_pos / np.sum(p_pos, axis=1, keepdims=True)
    eps_kl = float(np.mean(np.sum(r_pos * np.log(r_pos / p_pos), axis=1)))
    return {
        "raw_mass_err_mean": raw_mass_err,
        "raw_mass_err_max": raw_mass_max_err,
        "illegal_bin_pct": illegal_bin_pct,
        "neg_bin_pct": neg_bin_pct,
        "undef_raw_kl_curve_pct": undef_raw_kl_pct,
        "raw_bin_tv": raw_tv,
        "eps_bin_kl": eps_kl,
    }


def paired_unit_stats(a: np.ndarray, b: np.ndarray, label: str, unit: str) -> Dict[str, float | str | int]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    m = float(diff.mean())
    sd = float(diff.std(ddof=1))
    se = sd / math.sqrt(n)
    t_crit = float(spstats.t.ppf(0.975, df=n - 1))
    t_stat, p_val = spstats.ttest_rel(a, b) if sd > 1e-15 else (0.0, 1.0)
    return {
        "comparison": label, "unit": unit, "n_units": n,
        "mean_a": float(np.mean(a)), "mean_b": float(np.mean(b)),
        "mean_diff": m, "se_diff": se,
        "ci95_low": m - t_crit * se, "ci95_high": m + t_crit * se,
        "t_stat": float(t_stat), "p_value": float(p_val),
    }


def _build_2d_model(name: str, device: torch.device) -> nn.Module:
    if name in ("CMHN", "CMHN-PDE", "CMHN-SurvOnly"):
        return cmhn.CMHN2D(use_bf=True, use_c0=True, symmetric_bc=False).to(device)
    if name == "MHN-NoBF":
        return cmhn.CMHN2D(use_bf=False, use_c0=True, symmetric_bc=False).to(device)
    if name == "CMHN-c0Zero":
        return cmhn.CMHN2D(use_bf=True, use_c0=False, symmetric_bc=False).to(device)
    if name == "FullBC-MHN":
        return cmhn.CMHN2D(use_bf=True, use_c0=True, symmetric_bc=True).to(device)
    if name == "EqualCap-MLP":
        return cmhn.EqualCapacityHalfBCMLP2D(hidden=148).to(device)
    return cmhn.VanillaPINN2D(hidden=146).to(device)


def _build_3d_model(name: str, device: torch.device) -> nn.Module:
    if name in ("CMHN-3D", "CMHN-3D-PDE"):
        return cmhn.CMHN3D(use_bf=True, symmetric_bc=False).to(device)
    if name == "MHN-3D-NoBF":
        return cmhn.CMHN3D(use_bf=False, symmetric_bc=False).to(device)
    if name == "FullBC-MHN-3D":
        return cmhn.CMHN3D(use_bf=True, symmetric_bc=True).to(device)
    if name == "EqualCap-MLP-3D":
        return cmhn.EqualCapacityHalfBCMLP3D(hidden=190).to(device)
    return cmhn.VanillaPINN3D(hidden=192).to(device)


@torch.no_grad()
def coupled_3d_monitoring_bias(
    configs: np.ndarray,
    tau_eval: np.ndarray,
    dt_fine: float = 5e-4,
    strides: Tuple[int, ...] = (20, 10, 5),
    n_paths: int = 250_000,
    seed: int = 88001,
    device: str = "cuda",
) -> List[Dict]:
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    n_steps = int(round(float(tau_eval[-1]) / dt_fine))
    eval_step_set = {int(round(float(tv) / dt_fine)): idx for idx, tv in enumerate(tau_eval)}
    rows = []
    labels = ["Interior_Moderate", "NearWall_Ballistic", "NearWall_Grazing", "NearWall_Inflow"]

    for ic in range(configs.shape[0]):
        x0, u0, m0, kap, gam, mu_v, sm = [float(v) for v in configs[ic]]
        Phi, b_sh, L_ch = cmhn.exact_3d_stiou_van_loan(kap, gam, mu_v, sm, dt_fine)
        Phi_T = torch.from_numpy(Phi.T.astype(np.float32)).to(dev)
        b_t = torch.from_numpy(b_sh.astype(np.float32)).to(dev)
        L_T = torch.from_numpy(L_ch.T.astype(np.float32)).to(dev)

        gen = torch.Generator(device=dev)
        gen.manual_seed(seed + ic * 31)

        z = torch.tensor([x0, u0, m0], dtype=torch.float32, device=dev).unsqueeze(0).expand(n_paths, 3).clone()
        alive_fine = torch.ones((n_paths,), dtype=torch.bool, device=dev)
        if x0 <= 0.0 and u0 >= 0.0:
            alive_fine.zero_()

        alive_c = {M: alive_fine.clone() for M in strides}
        last_xi = {M: z[:, 0].clone() for M in strides}
        last_u = {M: z[:, 1].clone() for M in strides}

        n_t = len(tau_eval)
        diff_mean = {M: np.zeros(n_t, dtype=np.float64) for M in strides}
        diff_mcse = {M: np.zeros(n_t, dtype=np.float64) for M in strides}

        for step in range(1, n_steps + 1):
            eps = torch.randn((n_paths, 3), generator=gen, dtype=torch.float32, device=dev)
            z_next = z @ Phi_T + b_t + eps @ L_T
            hit_f = cmhn._cubic_hermite_substep_hit(z[:, 0], z_next[:, 0], z[:, 1], z_next[:, 1], alive_fine, dt_fine)
            alive_fine &= ~hit_f
            for M in strides:
                if step % M == 0:
                    hit_m = cmhn._cubic_hermite_substep_hit(
                        last_xi[M], z_next[:, 0], last_u[M], z_next[:, 1], alive_c[M], dt_fine * M
                    )
                    alive_c[M] &= ~hit_m
                    last_xi[M] = z_next[:, 0].clone()
                    last_u[M] = z_next[:, 1].clone()
            z = z_next
            if step in eval_step_set:
                ti = eval_step_set[step]
                af_f = alive_fine.float()
                for M in strides:
                    d_vec = alive_c[M].float() - af_f
                    dm = float(d_vec.mean().item())
                    var_d = float(((d_vec - dm) ** 2).mean().item())
                    diff_mean[M][ti] = dm
                    diff_mcse[M][ti] = math.sqrt(max(var_d, 0.0) / n_paths)

        for M in strides:
            abs_d = np.abs(diff_mean[M])
            i_max = int(np.argmax(abs_d))
            rows.append({
                "case": labels[ic], "dt_mc": dt_fine * M, "dt_fine": dt_fine, "n_paths": n_paths,
                "sup_bias_vs_fine": float(abs_d[i_max]), "signed_sup_bias": float(diff_mean[M][i_max]),
                "sup_paired_mcse": float(diff_mcse[M][i_max]), "mae_bias_vs_fine": float(abs_d.mean()),
                "max_paired_mcse": float(diff_mcse[M].max()),
            })
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return rows


@torch.no_grad()
def coupled_2d_monitoring_bias_single(
    kappa: float, mu: float, xi0: float, u0: float, tau_eval: np.ndarray,
    dt_fine: float = 5e-4, stride: int = 2, n_paths: int = 400_000, seed: int = 202699, device: str = "cuda"
) -> Dict[str, float]:
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    e_k, a_k, c_xx, c_xu, c_uu = cmhn.exact_iou_transition_params(kappa, mu, dt_fine)
    l11 = math.sqrt(max(c_xx, 1e-30))
    l21 = c_xu / l11
    l22 = math.sqrt(max(c_uu - l21 * l21, 1e-30))
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    xi = torch.full((n_paths,), float(xi0), dtype=torch.float32, device=dev)
    u = torch.full((n_paths,), float(u0), dtype=torch.float32, device=dev)
    alive_f = torch.ones((n_paths,), dtype=torch.bool, device=dev)
    alive_c = alive_f.clone()
    xi_c, u_c = xi.clone(), u.clone()

    n_steps = int(round(float(tau_eval[-1]) / dt_fine))
    eval_steps = {int(round(float(tv) / dt_fine)): i for i, tv in enumerate(tau_eval)}
    diff_m = np.zeros(len(tau_eval), dtype=np.float64)
    diff_se = np.zeros(len(tau_eval), dtype=np.float64)

    for step in range(1, n_steps + 1):
        z1 = torch.randn((n_paths,), generator=gen, dtype=torch.float32, device=dev)
        z2 = torch.randn((n_paths,), generator=gen, dtype=torch.float32, device=dev)
        u_next = mu + (u - mu) * e_k + (l21 * z1 + l22 * z2)
        xi_next = xi - mu * dt_fine - (u - mu) * a_k - (l11 * z1)
        hit_f = cmhn._cubic_hermite_substep_hit(xi, xi_next, u, u_next, alive_f, dt_fine)
        alive_f &= ~hit_f
        if step % stride == 0:
            hit_c = cmhn._cubic_hermite_substep_hit(xi_c, xi_next, u_c, u_next, alive_c, dt_fine * stride)
            alive_c &= ~hit_c
            xi_c, u_c = xi_next.clone(), u_next.clone()
        xi, u = xi_next, u_next
        if step in eval_steps:
            ti = eval_steps[step]
            dv = alive_c.float() - alive_f.float()
            dm = float(dv.mean().item())
            diff_m[ti] = dm
            diff_se[ti] = math.sqrt(max(float(((dv - dm) ** 2).mean().item()), 0.0) / n_paths)

    i_max = int(np.argmax(np.abs(diff_m)))
    return {
        "dt_coarse": dt_fine * stride, "dt_fine": dt_fine,
        "sup_coupled_bias": float(abs(diff_m[i_max])), "signed_sup_bias": float(diff_m[i_max]),
        "sup_paired_mcse": float(diff_se[i_max]), "mae_coupled_bias": float(np.mean(np.abs(diff_m))),
    }


def coupled_fk_stephalving_check(
    models: Dict[str, nn.Module],
    case_id: str,
    kappa: float, mu: float, xi0: float, u0: float,
    tau_eval: np.ndarray, device: torch.device,
    n_paths: int = 10_000, dt_fine: float = 0.00125,
    xi_max: float = 9.0, u_max: float = 6.5, seed: int = 810,
) -> List[Dict]:
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    T_max = float(tau_eval[-1])
    n_steps = int(round(T_max / dt_fine))

    e_k, a_k, c_xx, c_xu, c_uu = cmhn.exact_iou_transition_params(kappa, mu, dt_fine)
    l11 = math.sqrt(max(c_xx, 1e-30))
    l21 = c_xu / l11
    l22 = math.sqrt(max(c_uu - l21 * l21, 1e-30))

    xi_p = torch.empty((n_steps + 1, n_paths), dtype=torch.float32, device=device)
    u_p = torch.empty((n_steps + 1, n_paths), dtype=torch.float32, device=device)
    xi_p[0] = xi0
    u_p[0] = u0

    with torch.no_grad():
        for s in range(1, n_steps + 1):
            z1 = torch.randn((n_paths,), generator=gen, dtype=torch.float32, device=device)
            z2 = torch.randn((n_paths,), generator=gen, dtype=torch.float32, device=device)
            xp, up = xi_p[s - 1], u_p[s - 1]
            un = mu + (up - mu) * e_k + (l21 * z1 + l22 * z2)
            xn = xp - mu * dt_fine - (up - mu) * a_k - (l11 * z1)
            xi_p[s] = xn
            u_p[s] = un

    stop_info = {}
    with torch.no_grad():
        for sp_stride in (4, 2, 1):
            dt_e = dt_fine * sp_stride
            n_st_e = n_steps // sp_stride
            hit_s = torch.full((n_paths,), n_st_e + 10, dtype=torch.long, device=device)
            box_s = torch.full((n_paths,), n_st_e + 10, dtype=torch.long, device=device)
            alive = torch.ones((n_paths,), dtype=torch.bool, device=device)
            for se in range(1, n_st_e + 1):
                xp, up = xi_p[(se - 1) * sp_stride], u_p[(se - 1) * sp_stride]
                xn, un = xi_p[se * sp_stride], u_p[se * sp_stride]
                hit_now = cmhn._cubic_hermite_substep_hit(xp, xn, up, un, alive, dt_e)
                newly_hit = hit_now & (hit_s > n_st_e)
                hit_s = torch.where(newly_hit, torch.full_like(hit_s, se), hit_s)
                alive &= ~hit_now
                newly_box = ((xn >= xi_max) | (torch.abs(un) >= u_max)) & (box_s > n_st_e)
                box_s = torch.where(newly_box, torch.full_like(box_s, se), box_s)
            stop_info[sp_stride] = (hit_s, box_s, dt_e, n_st_e)

    s_ref, _ = cmhn.gpu_exact_iou_mc_survival(
        kappa, mu, xi0, u0, np.array([0.0, T_max]), n_paths=400_000, dt_mc=5e-4, seed=91000 + seed, device=str(device)
    )
    s_ref_T = float(s_ref[1])
    mcse_ref_T = math.sqrt(max(s_ref_T * (1.0 - s_ref_T), 0.0) / 400_000.0)

    z_pt = float(sps.ndtri(0.975))
    rows = []
    configs_eval = [
        (4, 4, 1e-3, "dt=0.005_dq=0.020"),
        (2, 4, 1e-3, "dt=0.0025_dq=0.010"),
        (1, 4, 1e-3, "dt=0.00125_dq=0.005"),
        (1, 4, 1e-5, "dt=0.00125_dq=0.005_xfloor1e-5"),
    ]

    for m_lbl, mdl in models.items():
        with torch.no_grad():
            s_pred_T = float(mdl(
                torch.tensor([T_max], device=device), torch.tensor([xi0], device=device),
                torch.tensor([u0], device=device), torch.tensor([kappa], device=device),
                torch.tensor([mu], device=device),
            ).item())
        err_vs_mc_T = abs(s_pred_T - s_ref_T)

        y_by_tag, res_by_tag, out_by_tag = {}, {}, {}
        for sp_stride, q_stride, xi_floor, tag in configs_eval:
            hit_s, box_s, dt_e, _ = stop_info[sp_stride]
            m_st = int(round(T_max / dt_e))
            acc = torch.zeros(n_paths, dtype=torch.float32, device=device)
            stop_s = torch.minimum(torch.minimum(hit_s, box_s), torch.full_like(hit_s, m_st))
            for se in range(0, m_st, q_stride):
                s_mid = min(se + q_stride // 2, m_st)
                act = s_mid < stop_s
                if not act.any():
                    break
                dt_seg = min(q_stride, m_st - se) * dt_e
                rem_t = max(T_max - (se + 0.5 * min(q_stride, m_st - se)) * dt_e, 1e-3)
                idx_fine = s_mid * sp_stride
                xs = torch.clamp(xi_p[idx_fine, act], min=xi_floor, max=xi_max)
                us = torch.clamp(u_p[idx_fine, act], min=-u_max, max=u_max)
                res_s = cmhn.compute_pde_residual_2d(
                    mdl, torch.full_like(xs, float(rem_t)), xs, us,
                    torch.full_like(xs, float(kappa)), torch.full_like(xs, float(mu)),
                ).detach()
                acc[act] += torch.abs(res_s) * dt_seg

            outer_ind = ((box_s <= m_st) & (box_s <= hit_s)).float()
            y_tot = acc + outer_ind
            y_by_tag[tag], res_by_tag[tag], out_by_tag[tag] = y_tot.cpu(), acc.cpu(), outer_ind.cpu()

        base_tag = "dt=0.005_dq=0.020"
        prev_tag = None
        for sp_stride, q_stride, xi_floor, tag in configs_eval:
            y_c = y_by_tag[tag].numpy().astype(np.float64)
            r_c = res_by_tag[tag].numpy().astype(np.float64)
            o_c = out_by_tag[tag].numpy().astype(np.float64)
            n_exits = int(round(o_c.sum()))
            delta_r_mean = float(o_c.mean())
            delta_r_cp_ub = clopper_pearson_one_sided_ub(n_exits, n_paths, alpha=0.05)
            y_mean = float(y_c.mean())
            y_se = float(y_c.std(ddof=1) / math.sqrt(n_paths))
            r_mean = float(r_c.mean())
            r_se = float(r_c.std(ddof=1) / math.sqrt(n_paths))
            ucl_pt = y_mean + z_pt * y_se
            if prev_tag is not None and xi_floor == 1e-3:
                d_prev = y_c - y_by_tag[prev_tag].numpy().astype(np.float64)
                shift_prev, mcse_prev = float(d_prev.mean()), float(d_prev.std(ddof=1) / math.sqrt(n_paths))
            else:
                shift_prev, mcse_prev = float("nan"), float("nan")
            d_base = y_c - y_by_tag[base_tag].numpy().astype(np.float64)
            rows.append({
                "case_id": case_id, "model": m_lbl, "config": tag,
                "dt_est": dt_fine * sp_stride, "dt_q": dt_fine * sp_stride * q_stride, "xi_floor": xi_floor, "tau": T_max,
                "res_int_mean": r_mean, "res_int_se": r_se,
                "outer_exits_count": n_exits, "delta_r_mean": delta_r_mean, "delta_r_cp95_ub": delta_r_cp_ub,
                "fk_total_mean": y_mean, "fk_total_se": y_se, "fk_ucl95_pt": ucl_pt,
                "paired_shift_vs_prev": shift_prev, "paired_mcse_vs_prev": mcse_prev,
                "paired_shift_vs_coarse": float(d_base.mean()), "paired_mcse_vs_coarse": float(d_base.std(ddof=1) / math.sqrt(n_paths)),
                "est_err_vs_mc400k": err_vs_mc_T, "ref_mc400k_mcse": mcse_ref_T,
            })
            if xi_floor == 1e-3:
                prev_tag = tag
    return rows


def build_nearwall_base(models_2d_s0, cmhn_2d_5s, device, output_csv: Path) -> None:
    rows = []
    r_grid = np.linspace(0.0, 2.5, 251)
    r_probes = [0.9, 1.1, 1.3, 1.5, 1.7]
    for index, xv in enumerate([0.16, 0.08, 0.04, 0.02, 0.01, 0.005, 0.0025]):
        tau = r_grid * xv
        dt_sc = xv / 2000.0
        n_paths = 400_000
        s_mc, _ = cmhn.gpu_exact_iou_mc_survival(
            0.0, 0.0, xv, 1.0, tau, n_paths=n_paths, dt_mc=dt_sc,
            seed=51000 + 101 * index, device=str(device),
        )
        q05_mc, q05_lo, q05_hi = mc_quantile_with_ci(r_grid, s_mc, n_paths, 0.05)
        tt = torch.from_numpy(tau.astype(np.float32)).to(device)
        xt, ut, zt = torch.full_like(tt, xv), torch.ones_like(tt), torch.zeros_like(tt)
        with torch.no_grad():
            cmhn_arr = np.asarray([
                model(tt, xt, ut, zt, zt).cpu().numpy().astype(np.float64)
                for model in cmhn_2d_5s
            ])
            pde_0 = models_2d_s0["CMHN-PDE"](tt, xt, ut, zt, zt).cpu().numpy().astype(np.float64)
        q05_cmhn = [invert_survival_quantile(r_grid, curve, 0.05) for curve in cmhn_arr]
        q05_pde = invert_survival_quantile(r_grid, pde_0, 0.05)
        cmhn_mean = cmhn_arr.mean(axis=0)
        cmhn_sd = cmhn_arr.std(axis=0, ddof=1)
        row = {
            "xi": xv, "u": 1.0, "kappa": 0.0, "dt_mc": dt_sc,
            "early_mass_r0p5_mc": 1.0 - float(s_mc[50]),
            "early_mass_r0p5_cmhn": 1.0 - float(cmhn_mean[50]),
            "q05_norm_mc": q05_mc, "q05_norm_mc_lo": q05_lo, "q05_norm_mc_hi": q05_hi,
            "q05_norm_cmhn_mean": float(np.mean(q05_cmhn)),
            "q05_norm_cmhn_sd": float(np.std(q05_cmhn, ddof=1)),
            "q05_norm_pde_mean": float(q05_pde), "q05_norm_pde_sd": 0.0,
        }
        for rv in r_probes:
            ir = int(np.argmin(np.abs(r_grid - rv)))
            tag = str(rv).replace(".", "p")
            sm = float(s_mc[ir])
            row[f"mc_r{tag}"] = sm
            row[f"mcse_r{tag}"] = math.sqrt(max(sm * (1.0 - sm), 0.0) / n_paths)
            row[f"gauss_ub_r{tag}"] = float(sps.ndtr(-math.sqrt(3.0) * (rv - 1.0) / (rv ** 1.5) / math.sqrt(xv))) if rv > 1.0 else 1.0
            row[f"cmhn_r{tag}"] = float(cmhn_mean[ir])
            row[f"cmhn_sd_r{tag}"] = float(cmhn_sd[ir])
            row[f"pde_r{tag}"] = float(pde_0[ir])
        rows.append(row)
    pd.DataFrame(rows).to_csv(output_csv, index=False)


def main() -> None:
    t0_all = time.perf_counter()
    res_base = ROOT / "results" / "baseline"
    out_dir = ROOT / "results" / "validation"
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running validation experiments on {device} (Numba threads={nb.get_num_threads()})", flush=True)

    base_man = json.loads((res_base / "run_manifest.json").read_text(encoding="utf-8"))
    ss = np.random.SeedSequence(20261208)
    seeds_2d = [int(s.generate_state(1)[0]) for s in ss.spawn(5)]
    seeds_3d = [int(s.generate_state(1)[0]) for s in ss.spawn(5)]
    assert seeds_2d == base_man["seeds_2d"] and seeds_3d == base_man["seeds_3d"]

    # 2D checkpoints and 5-seed CMHN evaluation
    tau_std = np.linspace(0.0, 4.0, 161)
    tau_early_2d = np.array([0.0, 0.005, 0.010, 0.015, 0.020, 0.025, 0.035, 0.050, 0.075, 0.100, 0.125, 0.150, 0.200])
    tau_train_2d = np.unique(np.concatenate([tau_early_2d, np.linspace(0.25, 4.0, 151)]))
    xi_prod, u_prod, dt_prod = np.linspace(0.0, 6.0, 301), np.linspace(-4.8, 4.8, 241), 0.0025
    xi_fine, u_fine, dt_fine = np.linspace(0.0, 6.0, 481), np.linspace(-4.8, 4.8, 321), 0.0025

    _ = cmhn.solve_2d_pde_muscl2(0.5, 0.2, tau_std[:5], np.linspace(0.0, 6.0, 61), np.linspace(-4.8, 4.8, 49), 0.01)

    train_kappas = [0.0, 0.35, 0.8, 1.5, 2.5, 3.6]
    train_mus = [-0.3, 0.1, 0.5, 0.9]
    train_params_21 = [(0.0, 0.0)] + [(k, mu) for k in train_kappas[1:] for mu in train_mus]
    test_params_12 = [
        (0.12, 0.25), (0.25, 0.65), (0.45, -0.15), (0.75, 0.35),
        (1.05, 0.80), (1.35, -0.25), (1.75, 0.15), (2.05, 0.60),
        (2.40, -0.10), (2.85, 0.30), (3.15, 0.70), (3.45, -0.20),
    ]
    tr_ks = np.array([p[0] for p in train_params_21], dtype=np.float64)
    tr_ms = np.array([p[1] for p in train_params_21], dtype=np.float64)
    te_ks = np.array([p[0] for p in test_params_12], dtype=np.float64)
    te_ms = np.array([p[1] for p in test_params_12], dtype=np.float64)

    t_p0 = time.perf_counter()
    train_sols_21 = cmhn.solve_2d_pde_batch_parallel(tr_ks, tr_ms, tau_train_2d, xi_prod, u_prod, dt_prod)
    train_dens_21 = np.maximum(-np.gradient(train_sols_21, tau_train_2d, axis=1), 0.0)
    test_sols_fine = cmhn.solve_2d_pde_batch_parallel(te_ks, te_ms, tau_train_2d, xi_fine, u_fine, dt_fine)
    print(f"[2D] 2D PDE train(21) + fine test(12) solved in {time.perf_counter() - t_p0:.1f}s", flush=True)

    xi_m_tr = (xi_prod >= 0.079) & (xi_prod <= 2.55)
    u_m_tr = np.abs(u_prod) <= 2.55
    u_in_m = (u_prod >= -2.55) & (u_prod <= -0.04)
    sol_gpu = torch.from_numpy(train_sols_21[:, :, xi_m_tr, :][:, :, :, u_m_tr].astype(np.float32)).to(device)
    den_gpu = torch.from_numpy(train_dens_21[:, :, xi_m_tr, :][:, :, :, u_m_tr].astype(np.float32)).to(device)
    sol_in_gpu = torch.from_numpy(train_sols_21[:, :, 0, :][:, :, u_in_m].astype(np.float32)).to(device)
    den_in_gpu = torch.from_numpy(train_dens_21[:, :, 0, :][:, :, u_in_m].astype(np.float32)).to(device)
    tau_gpu = torch.from_numpy(tau_train_2d.astype(np.float32)).to(device)
    xi_gpu = torch.from_numpy(xi_prod[xi_m_tr].astype(np.float32)).to(device)
    u_gpu = torch.from_numpy(u_prod[u_m_tr].astype(np.float32)).to(device)
    u_in_gpu = torch.from_numpy(u_prod[u_in_m].astype(np.float32)).to(device)
    ks_gpu = torch.from_numpy(tr_ks.astype(np.float32)).to(device)
    ms_gpu = torch.from_numpy(tr_ms.astype(np.float32)).to(device)

    models_2d_s0: Dict[str, nn.Module] = {}
    for m_name in ("CMHN", "CMHN-PDE", "CMHN-SurvOnly", "MHN-NoBF", "CMHN-c0Zero", "FullBC-MHN", "EqualCap-MLP", "Vanilla-PINN"):
        ck = ckpt_dir / f"2d_{m_name}_seed0.pt"
        if ck.exists():
            mdl = _build_2d_model(m_name, device)
            mdl.load_state_dict(torch.load(ck, map_location=device, weights_only=True))
            mdl.eval()
            models_2d_s0[m_name] = mdl
        else:
            mdl, _ = cmhn.train_2d_model_single_seed(
                m_name, sol_gpu, den_gpu, sol_in_gpu, den_in_gpu,
                tau_gpu, xi_gpu, u_gpu, u_in_gpu, ks_gpu, ms_gpu, device, seed=seeds_2d[0],
            )
            torch.save(mdl.state_dict(), ck)
            models_2d_s0[m_name] = mdl

    cmhn_2d_5s: List[nn.Module] = [models_2d_s0["CMHN"]]
    for s_i in range(1, 5):
        ck = ckpt_dir / f"2d_CMHN_seed{s_i}.pt"
        if ck.exists():
            mdl = _build_2d_model("CMHN", device)
            mdl.load_state_dict(torch.load(ck, map_location=device, weights_only=True))
            mdl.eval()
        else:
            mdl, _ = cmhn.train_2d_model_single_seed(
                "CMHN", sol_gpu, den_gpu, sol_in_gpu, den_in_gpu,
                tau_gpu, xi_gpu, u_gpu, u_in_gpu, ks_gpu, ms_gpu, device, seed=seeds_2d[s_i],
            )
            torch.save(mdl.state_dict(), ck)
        cmhn_2d_5s.append(mdl)
    del sol_gpu, den_gpu, sol_in_gpu, den_in_gpu, tau_gpu, xi_gpu, u_gpu, u_in_gpu, ks_gpu, ms_gpu
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print("  Loaded 8 2D seed-0 checkpoints & completed 5-seed 2D CMHN", flush=True)

    # 2D lattice eval for fidelity check, regime-level paired stats, & bin-mass validity
    tau_ev_mask = (tau_train_2d <= 0.151) | (np.isclose((tau_train_2d * 20.0) % 1.0, 0.0, atol=1e-6) | np.isclose((tau_train_2d * 20.0) % 1.0, 1.0, atol=1e-6))
    tau_ev_idx = np.where(tau_ev_mask)[0]
    tau_ev = tau_train_2d[tau_ev_idx]
    xi_ev_idx = np.where((xi_fine >= 0.049) & (xi_fine <= 2.251))[0][::4]
    u_ev_idx = np.where(np.abs(u_fine) <= 2.041)[0][::3]
    xi_ev, u_ev = xi_fine[xi_ev_idx], u_fine[u_ev_idx]
    gt_ev_fine = test_sols_fine[:, tau_ev_idx, :, :][:, :, xi_ev_idx, :][:, :, :, u_ev_idx]
    n_te2, n_t2, n_x2, n_u2 = gt_ev_fine.shape
    gt_ev_curves = gt_ev_fine.transpose(0, 2, 3, 1).reshape(-1, n_t2)
    pe, te_g, xe_g, ue_g = np.meshgrid(np.arange(n_te2), tau_ev, xi_ev, u_ev, indexing="ij")
    t_fl = torch.from_numpy(te_g.ravel().astype(np.float32)).to(device)
    x_fl = torch.from_numpy(xe_g.ravel().astype(np.float32)).to(device)
    u_fl = torch.from_numpy(ue_g.ravel().astype(np.float32)).to(device)
    k_fl = torch.from_numpy(te_ks[pe.ravel()].astype(np.float32)).to(device)
    m_fl = torch.from_numpy(te_ms[pe.ravel()].astype(np.float32)).to(device)

    def _eval_2d_lattice(mdl: nn.Module) -> np.ndarray:
        out = np.empty(len(t_fl), dtype=np.float64)
        with torch.no_grad():
            for s in range(0, len(t_fl), 65536):
                e = min(s + 65536, len(t_fl))
                out[s:e] = mdl(t_fl[s:e], x_fl[s:e], u_fl[s:e], k_fl[s:e], m_fl[s:e]).cpu().numpy()
        return out.reshape(n_te2, n_t2, n_x2, n_u2)

    base_2d_idx = {r["method"]: r["mae_mean"] for r in base_man["eval_2d_summary"]}
    cmhn2_maes = [float(np.mean(np.abs(_eval_2d_lattice(m) - gt_ev_fine))) for m in cmhn_2d_5s]
    diff_2d = abs(float(np.mean(cmhn2_maes)) - float(base_2d_idx["CMHN"]))
    fidelity_check = {
        "2D_CMHN_5seed": {"rebuilt_mae": float(np.mean(cmhn2_maes)), "baseline_mae": float(base_2d_idx["CMHN"]), "abs_diff": diff_2d},
    }
    print(f"  Fidelity 2D CMHN (5-seed): rebuilt={np.mean(cmhn2_maes):.5f} vs baseline={base_2d_idx['CMHN']:.5f} (diff={diff_2d:.6f})", flush=True)
    assert diff_2d < 5e-3

    regime_mae_2d_s0: Dict[str, np.ndarray] = {}
    bin_rows = []
    p_cmhn2_s0 = None
    for m_name in ("CMHN", "CMHN-PDE", "CMHN-SurvOnly", "MHN-NoBF", "CMHN-c0Zero", "FullBC-MHN", "EqualCap-MLP", "Vanilla-PINN"):
        p4 = _eval_2d_lattice(models_2d_s0[m_name])
        if m_name == "CMHN":
            p_cmhn2_s0 = p4
        ae = np.abs(p4 - gt_ev_fine)
        regime_mae_2d_s0[m_name] = ae.mean(axis=(1, 2, 3))
        p_c = p4.transpose(0, 2, 3, 1).reshape(-1, n_t2)
        bv = compute_detailed_bin_validity(p_c, gt_ev_curves, tau_ev)
        mae_all = float(ae.mean())
        bin_rows.append({"dim": "2D", "method": m_name, "valid_tuple_pct": 100.0, "valid_subset_mae": mae_all, "full_sample_mae": mae_all, "hybrid_fallback_mae": mae_all, **bv})

    p_sk2 = np.empty_like(gt_ev_fine)
    valid_2d_mask = np.zeros((n_te2, n_x2, n_u2), dtype=bool)
    for ip, (kp, mp) in enumerate(test_params_12):
        for ix_e, xv in enumerate(xi_ev):
            for iu_e, uv in enumerate(u_ev):
                p_sk2[ip, :, ix_e, iu_e] = cmhn.sk_ig_survival_2d(tau_ev, float(xv), float(uv), float(kp), float(mp), slip_corrected=True)
                valid_2d_mask[ip, ix_e, iu_e] = (float(xv) - (float(uv) - float(mp)) / max(float(kp), 1e-6)) > 0.0
    p_sk2_c = p_sk2.transpose(0, 2, 3, 1).reshape(-1, n_t2)
    p_cm2_c = p_cmhn2_s0.transpose(0, 2, 3, 1).reshape(-1, n_t2)
    vm2 = valid_2d_mask.ravel()
    p_hyb2_c = np.where(vm2[:, None], p_sk2_c, p_cm2_c)
    bv_sk2 = compute_detailed_bin_validity(p_sk2_c, gt_ev_curves, tau_ev)
    bin_rows.append({
        "dim": "2D", "method": "SK-IG-Slip",
        "valid_tuple_pct": float(vm2.mean() * 100.0),
        "valid_subset_mae": float(np.mean(np.abs(p_sk2_c[vm2] - gt_ev_curves[vm2]))),
        "full_sample_mae": float(np.mean(np.abs(p_sk2_c - gt_ev_curves))),
        "hybrid_fallback_mae": float(np.mean(np.abs(p_hyb2_c - gt_ev_curves))),
        **bv_sk2,
    })
    del t_fl, x_fl, u_fl, k_fl, m_fl

    # Near-wall asymptotic scaling and Fig. 3 curves
    print("[Near-wall] Appending asymptotic xi=0.0002 row & preparing Fig. 3(a) curves...", flush=True)
    nw_csv = out_dir / "eval_nearwall_geometric_scaling.csv"
    if not nw_csv.exists():
        build_nearwall_base(models_2d_s0, cmhn_2d_5s, device, nw_csv)
    df_nw = pd.read_csv(nw_csv)
    r_grid_dense = np.linspace(0.0, 2.5, 251)
    r_probes = [0.9, 1.1, 1.3, 1.5, 1.7]

    if not np.any(np.isclose(df_nw["xi"].to_numpy(), 0.0002)):
        xv = 0.0002
        tau_dense = r_grid_dense * xv
        dt_sc = xv / 2000.0
        s_mc_d, _ = cmhn.gpu_exact_iou_mc_survival(0.0, 0.0, xv, 1.0, tau_dense, n_paths=400_000, dt_mc=dt_sc, seed=51099, device=str(device))
        q05_mc, q05_lo, q05_hi = mc_quantile_with_ci(r_grid_dense, s_mc_d, 400_000, 0.05)
        t_d_t = torch.from_numpy(tau_dense.astype(np.float32)).to(device)
        x_d_t, u_d_t, z_d_t = torch.full_like(t_d_t, xv), torch.ones_like(t_d_t), torch.zeros_like(t_d_t)
        with torch.no_grad():
            cmhn_arr = np.asarray([m(t_d_t, x_d_t, u_d_t, z_d_t, z_d_t).cpu().numpy().astype(np.float64) for m in cmhn_2d_5s])
            pde_0 = models_2d_s0["CMHN-PDE"](t_d_t, x_d_t, u_d_t, z_d_t, z_d_t).cpu().numpy().astype(np.float64)
        q05_cmhn_seeds = [invert_survival_quantile(r_grid_dense, c, 0.05) for c in cmhn_arr]
        q05_pde_0 = invert_survival_quantile(r_grid_dense, pde_0, 0.05)
        cmhn_m, cmhn_sd = cmhn_arr.mean(axis=0), cmhn_arr.std(axis=0, ddof=1)
        idx_05 = int(np.argmin(np.abs(r_grid_dense - 0.5)))
        row = {
            "xi": xv, "u": 1.0, "kappa": 0.0, "dt_mc": dt_sc,
            "early_mass_r0p5_mc": 1.0 - float(s_mc_d[idx_05]),
            "early_mass_r0p5_cmhn": 1.0 - float(cmhn_m[idx_05]),
            "q05_norm_mc": q05_mc, "q05_norm_mc_lo": q05_lo, "q05_norm_mc_hi": q05_hi,
            "q05_norm_cmhn_mean": float(np.mean(q05_cmhn_seeds)),
            "q05_norm_cmhn_sd": float(np.std(q05_cmhn_seeds, ddof=1)),
            "q05_norm_pde_mean": float(q05_pde_0), "q05_norm_pde_sd": 0.0,
        }
        for rv in r_probes:
            ir = int(np.argmin(np.abs(r_grid_dense - rv)))
            r_tag = str(rv).replace(".", "p")
            sm_v = float(s_mc_d[ir])
            g_ub = float(sps.ndtr(-math.sqrt(3.0) * (rv - 1.0) / (rv ** 1.5) / math.sqrt(xv))) if rv > 1.0 else 1.0
            row[f"mc_r{r_tag}"] = sm_v
            row[f"mcse_r{r_tag}"] = math.sqrt(max(sm_v * (1.0 - sm_v), 0.0) / 400_000.0)
            row[f"gauss_ub_r{r_tag}"] = g_ub
            row[f"cmhn_r{r_tag}"] = float(cmhn_m[ir])
            row[f"cmhn_sd_r{r_tag}"] = float(cmhn_sd[ir])
            row[f"pde_r{r_tag}"] = float(pde_0[ir])
        df_nw = pd.concat([df_nw, pd.DataFrame([row])], ignore_index=True)
        df_nw.to_csv(nw_csv, index=False)
        print(f"  Appended xi=0.0002: S(1.5) MC={row['mc_r1p5']:.4f} vs CMHN={row['cmhn_r1p5']:.4f}, S(1.7) CMHN={row['cmhn_r1p7']:.4f}, q0.05/xi MC={q05_mc:.3f} vs CMHN={row['q05_norm_cmhn_mean']:.3f}", flush=True)

    fig3_save = {}
    for xv in (0.08, 0.025, 0.005, 0.0002):
        k_tag = str(xv).replace(".", "p")
        tau_d = r_grid_dense * xv
        mc_d, _ = cmhn.gpu_exact_iou_mc_survival(0.0, 0.0, xv, 1.0, tau_d, n_paths=400_000, dt_mc=xv / 2000.0, seed=52000 + int(xv * 1e5), device=str(device))
        with torch.no_grad():
            tt = torch.from_numpy(tau_d.astype(np.float32)).to(device)
            cm_d = models_2d_s0["CMHN"](tt, torch.full_like(tt, xv), torch.ones_like(tt), torch.zeros_like(tt), torch.zeros_like(tt)).cpu().numpy()
        fig3_save[f"r_{k_tag}"] = r_grid_dense
        fig3_save[f"mc_{k_tag}"] = mc_d
        fig3_save[f"cmhn_{k_tag}"] = cm_d
    fig3_save["time_cap_0p025"] = np.exp(-cmhn.compute_time_gated_bf_numpy(r_grid_dense * 0.025, np.full_like(r_grid_dense, 0.025), np.ones_like(r_grid_dense)))

    # 2D 48-curve paired statistics, early mass, and 20-dataset likelihood
    t_2a = time.perf_counter()
    print("[2D-MC] Running Batched 2D 48-Curve Paired Stats, Early Mass/Quantiles & 20-Dataset Likelihood...", flush=True)
    indep_states = [(1.00, 0.30), (0.15, 0.90), (0.15, 0.00), (0.15, -0.80)]
    indep_cfgs = np.array([[x0, u0, kp, mp] for (kp, mp) in test_params_12 for (x0, u0) in indep_states], dtype=np.float64)
    indep_mc_surv, _ = cmhn.gpu_exact_2d_iou_mc_batch(
        indep_cfgs, tau_std, n_paths_per_cfg=400_000, dt_mc=5e-4, seed=202648, device=str(device), chunk_cfgs=8
    )
    n_ic = len(indep_cfgs)
    t_ic = torch.from_numpy(np.tile(tau_std, n_ic).astype(np.float32)).to(device)
    x_ic = torch.from_numpy(np.repeat(indep_cfgs[:, 0], len(tau_std)).astype(np.float32)).to(device)
    u_ic = torch.from_numpy(np.repeat(indep_cfgs[:, 1], len(tau_std)).astype(np.float32)).to(device)
    k_ic = torch.from_numpy(np.repeat(indep_cfgs[:, 2], len(tau_std)).astype(np.float32)).to(device)
    m_ic = torch.from_numpy(np.repeat(indep_cfgs[:, 3], len(tau_std)).astype(np.float32)).to(device)

    curve_mae_2d_mc: Dict[str, np.ndarray] = {}
    with torch.no_grad():
        for m_name in ("CMHN", "CMHN-PDE", "CMHN-SurvOnly"):
            p_ic = models_2d_s0[m_name](t_ic, x_ic, u_ic, k_ic, m_ic).cpu().numpy().reshape(n_ic, len(tau_std))
            curve_mae_2d_mc[m_name] = np.mean(np.abs(p_ic - indep_mc_surv), axis=1)
    del t_ic, x_ic, u_ic, k_ic, m_ic

    paired_unit_rows = [
        paired_unit_stats(regime_mae_2d_s0["CMHN"], regime_mae_2d_s0["CMHN-PDE"], "2D_Lat_CMHN_vs_PDE_s0", "12_unseen_regimes"),
        paired_unit_stats(regime_mae_2d_s0["CMHN"], regime_mae_2d_s0["CMHN-SurvOnly"], "2D_Lat_CMHN_vs_SurvOnly_s0", "12_unseen_regimes"),
        paired_unit_stats(curve_mae_2d_mc["CMHN"], curve_mae_2d_mc["CMHN-PDE"], "2D_MC48_CMHN_vs_PDE_s0", "48_indep_curves"),
        paired_unit_stats(curve_mae_2d_mc["CMHN"], curve_mae_2d_mc["CMHN-SurvOnly"], "2D_MC48_CMHN_vs_SurvOnly_s0", "48_indep_curves"),
    ]

    # Batched 4 canonical 2D tail curves
    tau_tail = np.unique(np.concatenate([np.linspace(0.0, 0.20, 101), np.linspace(0.20, 4.0, 381)]))
    idx_005 = int(np.argmin(np.abs(tau_tail - 0.05)))
    canon_2d_cfgs = np.array([
        [0.15,  0.90, 0.75, 0.35],
        [1.00,  0.30, 0.75, 0.35],
        [0.15,  0.00, 0.75, 0.35],
        [0.15, -0.80, 0.75, 0.35],
    ], dtype=np.float64)
    canon_2d_names = ["2D_Outflow_Near", "2D_Interior", "2D_Grazing", "2D_Inflow"]
    s2_tail_mc, _ = cmhn.gpu_exact_2d_iou_mc_batch(
        canon_2d_cfgs, tau_tail, n_paths_per_cfg=400_000, dt_mc=2.5e-4, seed=62000, device=str(device), chunk_cfgs=4
    )
    tt_tail = torch.from_numpy(tau_tail.astype(np.float32)).to(device)
    early_tail_rows = []
    for ic_t, cname in enumerate(canon_2d_names):
        x0, u0, kp, mp = [float(v) for v in canon_2d_cfgs[ic_t]]
        s_mc_t = s2_tail_mc[ic_t]
        k_early = int(round((1.0 - float(s_mc_t[idx_005])) * 400_000))
        p_e_mc = k_early / 400_000.0
        p_e_lo, p_e_hi = clopper_pearson_ci(k_early, 400_000)
        q01_mc, q01_lo, q01_hi = mc_quantile_with_ci(tau_tail, s_mc_t, 400_000, 0.01)
        q05_mc, q05_lo, q05_hi = mc_quantile_with_ci(tau_tail, s_mc_t, 400_000, 0.05)

        f0_s, pe_s, q01_s, q05_s = [], [], [], []
        with torch.no_grad():
            for mdl in cmhn_2d_5s:
                sp_, fp_ = mdl.forward_with_density(
                    tt_tail, torch.full_like(tt_tail, x0), torch.full_like(tt_tail, u0),
                    torch.full_like(tt_tail, kp), torch.full_like(tt_tail, mp),
                )
                sc = sp_.cpu().numpy().astype(np.float64)
                f0_s.append(float(fp_[0].item()))
                pe_s.append(1.0 - float(sc[idx_005]))
                q01_s.append(invert_survival_quantile(tau_tail, sc, 0.01))
                q05_s.append(invert_survival_quantile(tau_tail, sc, 0.05))
        early_tail_rows.append({
            "dim": "2D", "state": cname, "params": f"({kp},{mp},{x0},{u0})",
            "f0_cmhn_mean": float(np.mean(f0_s)),
            "p_early005_mc": p_e_mc, "p_early005_mc_lo": p_e_lo, "p_early005_mc_hi": p_e_hi,
            "p_early005_cmhn": float(np.mean(pe_s)), "p_early005_cmhn_sd": float(np.std(pe_s, ddof=1)),
            "q01_mc": q01_mc, "q01_mc_lo": q01_lo, "q01_mc_hi": q01_hi,
            "q01_cmhn": float(np.nanmean(q01_s)) if np.any(~np.isnan(q01_s)) else float("nan"),
            "q01_avail_mc": int(not math.isnan(q01_mc)),
            "q05_mc": q05_mc, "q05_mc_lo": q05_lo, "q05_mc_hi": q05_hi,
            "q05_cmhn": float(np.nanmean(q05_s)) if np.any(~np.isnan(q05_s)) else float("nan"),
            "q05_avail_mc": int(not math.isnan(q05_mc)),
        })

    # Batched 20-dataset independent likelihood sweep (10,000 observations reshaped to 20 x 500)
    ll_true_k, ll_true_mu, ll_xi0, ll_u0 = 1.20, 0.45, 0.80, -0.30
    all_t_obs, all_h_obs = cmhn.gpu_sample_2d_fpt_observations(
        ll_true_k, ll_true_mu, ll_xi0, ll_u0, 4.0, n_obs=10_000, dt_mc=2e-4, seed=2026999, device=str(device)
    )
    obs_t_20 = all_t_obs.reshape(20, 500)
    obs_h_20 = all_h_obs.reshape(20, 500)

    ll_grids = [
        ("coarse_7x7", np.linspace(0.4, 3.2, 7), np.linspace(-0.2, 0.8, 7)),
        ("refined_9x9", np.linspace(0.8, 1.6, 9), np.linspace(0.15, 0.75, 9)),
    ]
    ll20_rows = []
    for gname, kg, mg in ll_grids:
        pairs = [(float(k), float(m)) for k in kg for m in mg]
        ks_g = np.array([p[0] for p in pairs])
        ms_g = np.array([p[1] for p in pairs])
        pde_sols_g = cmhn.solve_2d_pde_batch_parallel(ks_g, ms_g, tau_std, xi_fine, u_fine, dt_fine)
        pde_curves_g = np.array([cmhn.interp2d_curve(pde_sols_g[i], xi_fine, u_fine, ll_xi0, ll_u0) for i in range(len(pairs))])
        pde_dens_g = np.maximum(-np.gradient(pde_curves_g, tau_std, axis=1), 1e-8)
        del pde_sols_g

        # Precompute PDE log-lik for all 20 datasets
        ll_pde_20 = np.empty((20, len(pairs)), dtype=np.float64)
        for r_i in range(20):
            ot, oh = obs_t_20[r_i], obs_h_20[r_i]
            n_c = int(np.sum(~oh))
            for ip_g in range(len(pairs)):
                f_at = np.interp(ot[oh], tau_std, pde_dens_g[ip_g])
                s_T = max(float(pde_curves_g[ip_g, -1]), 1e-8)
                ll_pde_20[r_i, ip_g] = (np.sum(np.log(np.maximum(f_at, 1e-8))) + n_c * math.log(s_T)) / 500.0

        # Batched surrogate density evaluation on all hitting times across all 20 datasets
        hit_flat = all_t_obs[all_h_obs].astype(np.float32)
        ds_ids = np.repeat(np.arange(20), 500)[all_h_obs]
        n_c_20 = np.sum(~obs_h_20, axis=1)
        hit_t_gpu = torch.from_numpy(hit_flat).to(device)
        for m_name in ("CMHN", "CMHN-SurvOnly"):
            mdl0 = models_2d_s0[m_name]
            ll_sur_20 = np.empty((20, len(pairs)), dtype=np.float64)
            with torch.no_grad():
                for ip_g, (kp_g, mp_g) in enumerate(pairs):
                    _, fh = mdl0.forward_with_density(
                        hit_t_gpu, torch.full_like(hit_t_gpu, ll_xi0), torch.full_like(hit_t_gpu, ll_u0),
                        torch.full_like(hit_t_gpu, kp_g), torch.full_like(hit_t_gpu, mp_g),
                    )
                    log_fh = torch.log(torch.clamp(fh, min=1e-8)).cpu().numpy()
                    sT = float(mdl0(
                        torch.tensor([4.0], device=device), torch.tensor([ll_xi0], device=device),
                        torch.tensor([ll_u0], device=device), torch.tensor([kp_g], device=device),
                        torch.tensor([mp_g], device=device),
                    ).item())
                    sums_20 = np.bincount(ds_ids, weights=log_fh, minlength=20)
                    ll_sur_20[:, ip_g] = (sums_20 + n_c_20 * math.log(max(sT, 1e-8))) / 500.0

            surf_maes = np.mean(np.abs(ll_sur_20 - ll_pde_20), axis=1)
            surf_maxs = np.max(np.abs(ll_sur_20 - ll_pde_20), axis=1)
            mle_dists, exact_m = [], []
            for r_i in range(20):
                mp_pt = pairs[int(np.argmax(ll_pde_20[r_i]))]
                ms_pt = pairs[int(np.argmax(ll_sur_20[r_i]))]
                d = math.hypot(ms_pt[0] - mp_pt[0], ms_pt[1] - mp_pt[1])
                mle_dists.append(d)
                exact_m.append(1.0 if d < 1e-9 else 0.0)
            ll20_rows.append({
                "grid": gname, "n_grid_pts": len(pairs), "n_datasets": 20, "method": m_name,
                "ll_mae_mean": float(np.mean(surf_maes)), "ll_mae_sd": float(np.std(surf_maes, ddof=1)),
                "ll_max_mean": float(np.mean(surf_maxs)),
                "argmax_exact_match_pct": float(np.mean(exact_m) * 100.0),
                "mle_dist_mean": float(np.mean(mle_dists)), "mle_dist_max": float(np.max(mle_dists)),
            })
            print(f"  Likelihood20 [{gname} | {m_name:13s}]: LL-MAE={np.mean(surf_maes):.4f}, exact_argmax={np.mean(exact_m)*100:.1f}%, mean_dist={np.mean(mle_dists):.4f}", flush=True)
    pd.DataFrame(ll20_rows).to_csv(out_dir / "eval_likelihood_20datasets.csv", index=False)
    print(f"  [2D-MC] finished in {time.perf_counter() - t_2a:.1f}s", flush=True)

    # Coupled-path Feynman-Kac step-halving check
    t_fk = time.perf_counter()
    print("[FK] Running Coupled-Path FK Step-Halving Check on Case_2 & Case_3...", flush=True)
    tau_est = np.array([0.0, 0.4, 0.8, 1.2, 1.8, 2.4, 3.0, 3.6, 4.0])
    fk_models = {"CMHN-PDE": models_2d_s0["CMHN-PDE"], "CMHN": models_2d_s0["CMHN"]}
    fk_rows = []
    fk_rows.extend(coupled_fk_stephalving_check(fk_models, "Case_2", 2.05, 0.60, 0.9, 0.3, tau_est, device, seed=811))
    fk_rows.extend(coupled_fk_stephalving_check(fk_models, "Case_3", 0.12, 0.25, 1.1, 0.0, tau_est, device, seed=812))
    df_fk = pd.DataFrame(fk_rows)
    df_fk.to_csv(out_dir / "eval_fk_coupled_stephalving.csv", index=False)
    for _, r in df_fk.iterrows():
        print(
            f"  FK {r['case_id']} [{r['model']:8s} | {r['config']:28s}]: ResInt={r['res_int_mean']:.4f}+/-{r['res_int_se']:.4f}, "
            f"dR={r['delta_r_mean']:.4f} (CP95<={r['delta_r_cp95_ub']:.4f}), shift={r['paired_shift_vs_coarse']:+.4f}+/-{r['paired_mcse_vs_coarse']:.4f}",
            flush=True,
        )
    print(f"  [FK] finished in {time.perf_counter() - t_fk:.1f}s", flush=True)

    # Pathwise-coupled 3D and 2D discrete-monitoring bias check
    t_c3 = time.perf_counter()
    print("[Monitoring] Running Pathwise-Coupled 3D & 2D C4 Discrete-Monitoring Bias Check...", flush=True)
    tau_3d_sens = np.array([0.0, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0])
    sens_3d_cfgs = np.array([
        [0.80,  0.20,  0.30, 1.5, 1.2, 0.4, 0.5],
        [0.09,  1.50,  0.00, 1.0, 1.0, 0.0, 0.5],
        [0.08,  0.00,  0.10, 1.2, 1.0, 0.2, 0.5],
        [0.08, -0.60, -0.20, 1.5, 1.5, 0.3, 0.6],
    ], dtype=np.float64)
    coupled_3d_rows = coupled_3d_monitoring_bias(
        sens_3d_cfgs, tau_3d_sens, dt_fine=5e-4, strides=(20, 10, 5), n_paths=250_000, seed=88001, device=str(device)
    )
    pd.DataFrame(coupled_3d_rows).to_csv(out_dir / "eval_coupled_stepsize_3d.csv", index=False)
    for r in coupled_3d_rows:
        if abs(r["dt_mc"] - 0.0025) < 1e-6 or abs(r["dt_mc"] - 0.005) < 1e-6:
            print(f"  Coupled 3D {r['case']:18s} dt={r['dt_mc']:.4f}: sup_bias={r['sup_bias_vs_fine']:.5f} +/- {r['sup_paired_mcse']:.5f}", flush=True)
    case_2d_coupled = coupled_2d_monitoring_bias_single(
        2.0, -0.2, 0.5, 1.2, tau_std, dt_fine=5e-4, stride=2, n_paths=400_000, seed=202699, device=str(device)
    )
    pd.DataFrame([case_2d_coupled]).to_csv(out_dir / "eval_coupled_stepsize_2d.csv", index=False)
    print(f"  Coupled 2D restoring-barrier case (1e-3 vs 5e-4): sup_bias={case_2d_coupled['sup_coupled_bias']:.5f} +/- {case_2d_coupled['sup_paired_mcse']:.5f} ({time.perf_counter()-t_c3:.1f}s)", flush=True)

    # 3D evaluation, timing, and OOD switching checks
    t_3d = time.perf_counter()
    print("[3D] Reconstructing 3D datasets & 5-seed CMHN-3D + seed-0 comparators...", flush=True)
    tau_early_3d = np.array([0.0, 0.005, 0.010, 0.015, 0.020, 0.025, 0.035, 0.050, 0.075, 0.100])
    tau_3d = np.unique(np.concatenate([tau_early_3d, np.linspace(0.15, 4.0, 78)]))
    lb_3d = np.array([0.05, -1.6, -1.0, 0.3, 0.3, -0.3, 0.1], dtype=np.float64)
    ub_3d = np.array([2.20,  1.6,  1.2, 3.5, 3.0,  0.9, 1.0], dtype=np.float64)
    ub_3d_near = np.array([0.30, 1.6, 1.2, 3.5, 3.0, 0.9, 1.0], dtype=np.float64)

    cfg_tr_g = qmc.scale(qmc.Sobol(d=7, scramble=True, seed=20261205).random_base2(m=9)[:384], lb_3d, ub_3d)
    cfg_tr_n = qmc.scale(qmc.Sobol(d=7, scramble=True, seed=20261206).random_base2(m=7), lb_3d, ub_3d_near)
    cfg_3d_tr = np.vstack([cfg_tr_g, cfg_tr_n])
    cfg_3d_te = qmc.scale(qmc.Sobol(d=7, scramble=True, seed=998877).random_base2(m=6), lb_3d, ub_3d)

    surv_3d_tr, _ = cmhn.gpu_exact_3d_stiou_mc_batch(cfg_3d_tr, tau_3d, n_paths_per_cfg=40_000, dt_mc=0.005, seed=30001, device=str(device), chunk_cfgs=32)
    surv_3d_te, _ = cmhn.gpu_exact_3d_stiou_mc_batch(cfg_3d_te, tau_3d, n_paths_per_cfg=200_000, dt_mc=0.0025, seed=40001, device=str(device), chunk_cfgs=16)

    n_tr3, n_t3 = surv_3d_tr.shape
    cfg_tr_gpu = torch.from_numpy(cfg_3d_tr.astype(np.float32)).to(device)
    surv_tr_gpu = torch.from_numpy(surv_3d_tr.astype(np.float32)).to(device)
    tau_3d_gpu = torch.from_numpy(tau_3d.astype(np.float32)).to(device)
    tr3_tau = np.tile(tau_3d, n_tr3).astype(np.float32)
    tr3_cfg = np.repeat(cfg_3d_tr, n_t3, axis=0).astype(np.float32)
    tr3_y = surv_3d_tr.ravel().astype(np.float32)

    cmhn3_5s: List[nn.Module] = []
    for s_i, sd in enumerate(seeds_3d):
        ck = ckpt_dir / f"3d_CMHN-3D_seed{s_i}.pt"
        if ck.exists():
            m3 = _build_3d_model("CMHN-3D", device)
            m3.load_state_dict(torch.load(ck, map_location=device, weights_only=True))
            m3.eval()
        else:
            m3, _ = cmhn.train_3d_model_single_seed("CMHN-3D", cfg_tr_gpu, surv_tr_gpu, tau_3d_gpu, tr3_tau, tr3_cfg, tr3_y, device, seed=sd)
            torch.save(m3.state_dict(), ck)
        cmhn3_5s.append(m3)

    models_3d_s0: Dict[str, nn.Module] = {"CMHN-3D": cmhn3_5s[0]}
    for m3_ex in ("CMHN-3D-PDE", "MHN-3D-NoBF", "FullBC-MHN-3D", "EqualCap-MLP-3D", "Vanilla-PINN-3D"):
        ck = ckpt_dir / f"3d_{m3_ex}_seed0.pt"
        if ck.exists():
            m3 = _build_3d_model(m3_ex, device)
            m3.load_state_dict(torch.load(ck, map_location=device, weights_only=True))
            m3.eval()
        else:
            m3, _ = cmhn.train_3d_model_single_seed(m3_ex, cfg_tr_gpu, surv_tr_gpu, tau_3d_gpu, tr3_tau, tr3_cfg, tr3_y, device, seed=seeds_3d[0])
            torch.save(m3.state_dict(), ck)
        models_3d_s0[m3_ex] = m3

    n_te3 = cfg_3d_te.shape[0]
    te3_tau = torch.from_numpy(np.tile(tau_3d, n_te3).astype(np.float32)).to(device)
    te3_cfg = torch.from_numpy(np.repeat(cfg_3d_te, n_t3, axis=0).astype(np.float32)).to(device)
    te3_cols = [te3_cfg[:, j] for j in range(7)]

    base_3d_idx = {r["method"]: r["mae_mean"] for r in base_man["eval_3d_summary"]}
    cm3_seed_maes = []
    with torch.no_grad():
        for m3 in cmhn3_5s:
            p3 = m3(te3_tau, *te3_cols).cpu().numpy().reshape(n_te3, n_t3)
            cm3_seed_maes.append(float(np.mean(np.abs(p3 - surv_3d_te))))
    diff_3d = abs(float(np.mean(cm3_seed_maes)) - float(base_3d_idx["CMHN-3D"]))
    fidelity_check["3D_CMHN-3D_5seed"] = {"rebuilt_mae": float(np.mean(cm3_seed_maes)), "baseline_mae": float(base_3d_idx["CMHN-3D"]), "abs_diff": diff_3d}
    print(f"  Fidelity 3D CMHN-3D (5-seed): rebuilt={np.mean(cm3_seed_maes):.5f} vs baseline={base_3d_idx['CMHN-3D']:.5f} (diff={diff_3d:.6f}, {time.perf_counter()-t_3d:.1f}s)", flush=True)
    assert diff_3d < 5e-3

    with torch.no_grad():
        p3_s0 = {k: m(te3_tau, *te3_cols).cpu().numpy().reshape(n_te3, n_t3) for k, m in models_3d_s0.items()}
    pred_rbf_te, _, _, _ = cmhn.fit_predict_3d_pca_rbf(cfg_3d_tr, surv_3d_tr, cfg_3d_te, n_components=12)
    p3_s0["PCA-RBF-3D (512)"] = pred_rbf_te

    paired_unit_rows.extend([
        paired_unit_stats(np.mean(np.abs(p3_s0["CMHN-3D"] - surv_3d_te), axis=1), np.mean(np.abs(p3_s0["CMHN-3D-PDE"] - surv_3d_te), axis=1), "3D_64_CMHN_vs_PDE_s0", "64_unseen_3d_curves"),
        paired_unit_stats(np.mean(np.abs(p3_s0["CMHN-3D"] - surv_3d_te), axis=1), np.mean(np.abs(p3_s0["EqualCap-MLP-3D"] - surv_3d_te), axis=1), "3D_64_CMHN_vs_MLP_s0", "64_unseen_3d_curves"),
        paired_unit_stats(np.mean(np.abs(p3_s0["CMHN-3D"] - surv_3d_te), axis=1), np.mean(np.abs(p3_s0["PCA-RBF-3D (512)"] - surv_3d_te), axis=1), "3D_64_CMHN_vs_RBF_s0", "64_unseen_3d_curves"),
    ])
    pd.DataFrame(paired_unit_rows).to_csv(out_dir / "eval_curve_paired_stats.csv", index=False)

    for m_name, p_c in p3_s0.items():
        bv = compute_detailed_bin_validity(p_c, surv_3d_te, tau_3d)
        mae_all = float(np.mean(np.abs(p_c - surv_3d_te)))
        bin_rows.append({"dim": "3D", "method": m_name, "valid_tuple_pct": 100.0, "valid_subset_mae": mae_all, "full_sample_mae": mae_all, "hybrid_fallback_mae": mae_all, **bv})

    xi_eff_3d_te = cfg_3d_te[:, 0] - (cfg_3d_te[:, 1] - cfg_3d_te[:, 5]) / cfg_3d_te[:, 3] - (cfg_3d_te[:, 2] - cfg_3d_te[:, 5]) / cfg_3d_te[:, 4]
    vm3 = xi_eff_3d_te > 0.0
    p3_sk = np.array([cmhn.sk_ig_survival_3d(tau_3d, *cfg_3d_te[i], slip_corrected=True) for i in range(n_te3)])
    p3_hyb = np.where(vm3[:, None], p3_sk, p3_s0["CMHN-3D"])
    bv_sk3 = compute_detailed_bin_validity(p3_sk, surv_3d_te, tau_3d)
    bin_rows.append({
        "dim": "3D", "method": "SK-3D-Slip",
        "valid_tuple_pct": float(vm3.mean() * 100.0),
        "valid_subset_mae": float(np.mean(np.abs(p3_sk[vm3] - surv_3d_te[vm3]))),
        "full_sample_mae": float(np.mean(np.abs(p3_sk - surv_3d_te))),
        "hybrid_fallback_mae": float(np.mean(np.abs(p3_hyb - surv_3d_te))),
        **bv_sk3,
    })
    pd.DataFrame(bin_rows).to_csv(out_dir / "eval_bin_validity_and_denominators.csv", index=False)

    # 3D Early-Window Hitting Mass & Lower-Tail Quantiles on 4 canonical 3D states
    s3_tail_mc, _ = cmhn.gpu_exact_3d_stiou_mc_batch(
        sens_3d_cfgs, tau_tail, n_paths_per_cfg=400_000, dt_mc=5e-4, seed=63000, device=str(device), chunk_cfgs=4
    )
    sens_names_3d = ["3D_Interior", "3D_Ballistic", "3D_Grazing", "3D_Inflow"]
    for ic3, cname3 in enumerate(sens_names_3d):
        s_mc_t = s3_tail_mc[ic3]
        k_e = int(round((1.0 - float(s_mc_t[idx_005])) * 400_000))
        p_e_mc = k_e / 400_000.0
        p_e_lo, p_e_hi = clopper_pearson_ci(k_e, 400_000)
        q01_mc, q01_lo, q01_hi = mc_quantile_with_ci(tau_tail, s_mc_t, 400_000, 0.01)
        q05_mc, q05_lo, q05_hi = mc_quantile_with_ci(tau_tail, s_mc_t, 400_000, 0.05)

        f0_s, pe_s, q01_s, q05_s = [], [], [], []
        c_t = [torch.full_like(tt_tail, float(sens_3d_cfgs[ic3, j])) for j in range(7)]
        with torch.no_grad():
            for m3 in cmhn3_5s:
                sp_, fp_ = m3.forward_with_density(tt_tail, *c_t)
                sc = sp_.cpu().numpy().astype(np.float64)
                f0_s.append(float(fp_[0].item()))
                pe_s.append(1.0 - float(sc[idx_005]))
                q01_s.append(invert_survival_quantile(tau_tail, sc, 0.01))
                q05_s.append(invert_survival_quantile(tau_tail, sc, 0.05))
        early_tail_rows.append({
            "dim": "3D", "state": cname3, "params": str([round(float(v), 2) for v in sens_3d_cfgs[ic3]]),
            "f0_cmhn_mean": float(np.mean(f0_s)),
            "p_early005_mc": p_e_mc, "p_early005_mc_lo": p_e_lo, "p_early005_mc_hi": p_e_hi,
            "p_early005_cmhn": float(np.mean(pe_s)), "p_early005_cmhn_sd": float(np.std(pe_s, ddof=1)),
            "q01_mc": q01_mc, "q01_mc_lo": q01_lo, "q01_mc_hi": q01_hi,
            "q01_cmhn": float(np.nanmean(q01_s)) if np.any(~np.isnan(q01_s)) else float("nan"),
            "q01_avail_mc": int(not math.isnan(q01_mc)),
            "q05_mc": q05_mc, "q05_mc_lo": q05_lo, "q05_mc_hi": q05_hi,
            "q05_cmhn": float(np.nanmean(q05_s)) if np.any(~np.isnan(q05_s)) else float("nan"),
            "q05_avail_mc": int(not math.isnan(q05_mc)),
        })
    pd.DataFrame(early_tail_rows).to_csv(out_dir / "eval_early_mass_and_quantiles.csv", index=False)

    # Aggregate 48-curve 2D & 64-curve 3D early-bin & lower-tail quantile availability + errors
    i005_2d = int(np.argmin(np.abs(tau_std - 0.05)))
    q01_errs_2d, q05_errs_2d, pe_errs_2d, avail01_2d, avail05_2d = [], [], [], 0, 0
    t_s = torch.from_numpy(tau_std.astype(np.float32)).to(device)
    with torch.no_grad():
        for ic_i in range(n_ic):
            x0, u0, kp, mp = indep_cfgs[ic_i]
            sc = models_2d_s0["CMHN"](t_s, torch.full_like(t_s, x0), torch.full_like(t_s, u0), torch.full_like(t_s, kp), torch.full_like(t_s, mp)).cpu().numpy()
            pe_errs_2d.append(abs((1.0 - sc[i005_2d]) - (1.0 - indep_mc_surv[ic_i, i005_2d])))
            qm1, qc1 = invert_survival_quantile(tau_std, indep_mc_surv[ic_i], 0.01), invert_survival_quantile(tau_std, sc, 0.01)
            if not math.isnan(qm1):
                avail01_2d += 1
                if not math.isnan(qc1):
                    q01_errs_2d.append(abs(qc1 - qm1))
            qm5, qc5 = invert_survival_quantile(tau_std, indep_mc_surv[ic_i], 0.05), invert_survival_quantile(tau_std, sc, 0.05)
            if not math.isnan(qm5):
                avail05_2d += 1
                if not math.isnan(qc5):
                    q05_errs_2d.append(abs(qc5 - qm5))

    i005_3d = int(np.argmin(np.abs(tau_3d - 0.05)))
    q01_errs_3d, q05_errs_3d, pe_errs_3d, avail01_3d, avail05_3d = [], [], [], 0, 0
    for i3 in range(n_te3):
        sc = p3_s0["CMHN-3D"][i3]
        pe_errs_3d.append(abs((1.0 - sc[i005_3d]) - (1.0 - surv_3d_te[i3, i005_3d])))
        qm1, qc1 = invert_survival_quantile(tau_3d, surv_3d_te[i3], 0.01), invert_survival_quantile(tau_3d, sc, 0.01)
        if not math.isnan(qm1):
            avail01_3d += 1
            if not math.isnan(qc1):
                q01_errs_3d.append(abs(qc1 - qm1))
        qm5, qc5 = invert_survival_quantile(tau_3d, surv_3d_te[i3], 0.05), invert_survival_quantile(tau_3d, sc, 0.05)
        if not math.isnan(qm5):
            avail05_3d += 1
            if not math.isnan(qc5):
                q05_errs_3d.append(abs(qc5 - qm5))

    tail_agg_summary = {
        "2D_48curves": {
            "early005_mae": float(np.mean(pe_errs_2d)), "early005_max": float(np.max(pe_errs_2d)),
            "q01_avail_rate": avail01_2d / n_ic, "q01_mae_on_avail": float(np.mean(q01_errs_2d)),
            "q05_avail_rate": avail05_2d / n_ic, "q05_mae_on_avail": float(np.mean(q05_errs_2d)),
        },
        "3D_64curves": {
            "early005_mae": float(np.mean(pe_errs_3d)), "early005_max": float(np.max(pe_errs_3d)),
            "q01_avail_rate": avail01_3d / n_te3, "q01_mae_on_avail": float(np.mean(q01_errs_3d)),
            "q05_avail_rate": avail05_3d / n_te3, "q05_mae_on_avail": float(np.mean(q05_errs_3d)),
        },
    }

    # Save 3D stress curve for Fig 3(a)
    t_ce3 = r_grid_dense * (0.09 / 1.5)
    mc_ce3, _ = cmhn.gpu_exact_3d_stiou_mc_batch(
        np.array([[0.09, 1.5, 0.0, 1.0, 1.0, 0.0, 0.5]], dtype=np.float64), t_ce3,
        n_paths_per_cfg=400_000, dt_mc=2.5e-4, seed=992, device=str(device), chunk_cfgs=1
    )
    with torch.no_grad():
        tt3 = torch.from_numpy(t_ce3.astype(np.float32)).to(device)
        c3_ce = [torch.full_like(tt3, val) for val in [0.09, 1.5, 0.0, 1.0, 1.0, 0.0, 0.5]]
        cm_ce3 = cmhn3_5s[0](tt3, *c3_ce).cpu().numpy()
    fig3_save["r_3d_0p09"] = r_grid_dense
    fig3_save["mc_3d_0p09"] = mc_ce3[0]
    fig3_save["cmhn_3d_0p09"] = cm_ce3
    np.savez(out_dir / "eval_fig3_curves.npz", **fig3_save)

    # Single-curve (B=1) synchronous GPU timing
    print("[Timing] Measuring B=1 synchronous single-curve latency...", flush=True)
    mdl3_ref = cmhn3_5s[0]
    tq_b1 = torch.from_numpy(tau_3d.astype(np.float32)).to(device)
    c_b1 = [torch.full_like(tq_b1, float(cfg_3d_te[0, j])) for j in range(7)]
    with torch.no_grad():
        for _ in range(20):
            _ = mdl3_ref(tq_b1, *c_b1)
    if device.type == "cuda":
        torch.cuda.synchronize()
    nn_b1_times = []
    with torch.no_grad():
        for _ in range(200):
            if device.type == "cuda":
                torch.cuda.synchronize()
            ts0 = time.perf_counter()
            _ = mdl3_ref(tq_b1, *c_b1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            nn_b1_times.append((time.perf_counter() - ts0) * 1000.0)
    cmhn_b1_ms = float(np.median(nn_b1_times))
    cmhn_b1_mean_ms = float(np.mean(nn_b1_times))

    one_cfg = cfg_3d_te[:1]
    _, _ = cmhn.gpu_exact_3d_stiou_mc_batch(one_cfg, tau_3d, n_paths_per_cfg=1000, dt_mc=0.005, seed=7001, device=str(device), chunk_cfgs=1)
    mc_b1_times = []
    for rep in range(20):
        _, t_one = cmhn.gpu_exact_3d_stiou_mc_batch(one_cfg, tau_3d, n_paths_per_cfg=1000, dt_mc=0.005, seed=7100 + rep, device=str(device), chunk_cfgs=1)
        mc_b1_times.append(t_one * 1000.0)
    mc_b1_ms = float(np.median(mc_b1_times))
    mc_b1_mean_ms = float(np.mean(mc_b1_times))

    t2c_base = pd.read_csv(res_base / "table2c_3d_cost_breakeven.csv").set_index("mode")
    off_cmhn3 = float(t2c_base.loc["CMHN-3D", "offline_total_s"])
    off_pde3 = float(t2c_base.loc["CMHN-3D-PDE", "offline_total_s"])
    speedup_b1 = mc_b1_ms / max(cmhn_b1_ms, 1e-9)
    be_b1_cmhn = int(math.ceil(off_cmhn3 / max((mc_b1_ms - cmhn_b1_ms) * 1e-3, 1e-9)))
    be_b1_pde = int(math.ceil(off_pde3 / max((mc_b1_ms - cmhn_b1_ms) * 1e-3, 1e-9)))
    b1_row = {
        "batch_size": 1, "mc_n_paths": 1000, "n_tau_pts": int(n_t3),
        "cmhn_ms_median": cmhn_b1_ms, "cmhn_ms_mean": cmhn_b1_mean_ms,
        "mc_ms_median": mc_b1_ms, "mc_ms_mean": mc_b1_mean_ms,
        "online_speedup": speedup_b1, "breakeven_cmhn_3d": be_b1_cmhn, "breakeven_cmhn_3d_pde": be_b1_pde,
    }
    pd.DataFrame([b1_row]).to_csv(out_dir / "eval_batch1_timing.csv", index=False)
    print(f"  Batch B=1 (sync): CMHN-3D={cmhn_b1_ms:.3f} ms, MC(1000)={mc_b1_ms:.2f} ms, speedup={speedup_b1:.1f}x, N*={be_b1_cmhn}", flush=True)

    # 48-query 3D OOD switching check
    print("[OOD] Running Frozen Full-Box 48-Query Blind 3D OOD Switching Check...", flush=True)
    def classify_full_box_3d(cfg_row: np.ndarray) -> str:
        x0, u0, m0, kp, gp, mp, sm = [float(v) for v in cfg_row]
        in_state = (0.05 <= x0 <= 2.20) and (-1.6 <= u0 <= 1.6) and (-1.0 <= m0 <= 1.2) and (-0.3 <= mp <= 0.9) and (0.1 <= sm <= 1.0)
        in_damp = (0.3 <= kp <= 3.5) and (0.3 <= gp <= 3.0)
        if in_state and in_damp:
            return "in_box_cmhn"
        xi_eff = x0 - (u0 - mp) / max(kp, 1e-6) - (m0 - mp) / max(gp, 1e-6)
        if in_state and min(kp, gp) >= 4.5 and xi_eff > 0.0:
            return "ood_slip_fallback"
        return "ood_direct_mc_fallback"

    s_a = qmc.Sobol(d=7, scramble=True, seed=20261215).random_base2(m=6)
    cand_a = qmc.scale(s_a, np.array([0.55, -1.4, -0.9, 4.5, 4.5, -0.25, 0.15]), np.array([2.10, 1.2, 1.0, 10.0, 10.0, 0.85, 0.95]))
    xi_eff_a = cand_a[:, 0] - (cand_a[:, 1] - cand_a[:, 5]) / cand_a[:, 3] - (cand_a[:, 2] - cand_a[:, 5]) / cand_a[:, 4]
    cfgs_a = cand_a[np.where((xi_eff_a >= 0.20) & (np.abs(cand_a[:, 3] - cand_a[:, 4]) >= 0.5))[0][:16]]

    cand_b = qmc.scale(qmc.Sobol(d=7, scramble=True, seed=20261216).random_base2(m=8), np.array([0.08, 0.2, 0.0, 4.5, 4.5, -0.25, 0.15]), np.array([0.55, 1.5, 1.1, 9.0, 9.0, 0.80, 0.95]))
    xi_eff_b = cand_b[:, 0] - (cand_b[:, 1] - cand_b[:, 5]) / cand_b[:, 3] - (cand_b[:, 2] - cand_b[:, 5]) / cand_b[:, 4]
    cfgs_b = np.vstack([cand_b[np.where((xi_eff_b > 0.01) & (xi_eff_b < 0.20))[0][:10]], cand_b[np.where((xi_eff_b > -0.15) & (xi_eff_b <= 0.0))[0][:6]]])

    cand_c1 = qmc.scale(qmc.Sobol(d=7, scramble=True, seed=20261217).random_base2(m=3), np.array([0.4, -1.2, -0.8, 3.6, 0.8, -0.2, 0.15]), np.array([2.0, 1.2, 1.0, 8.0, 4.2, 0.8, 0.95]))
    cand_c2 = qmc.scale(qmc.Sobol(d=7, scramble=True, seed=20261218).random_base2(m=3), np.array([0.005, 0.3, -0.5, 0.5, 0.5, -0.2, 0.15]), np.array([0.045, 1.5, 0.8, 3.4, 2.9, 0.8, 0.95]))
    cfgs_c = np.vstack([cand_c1, cand_c2])

    blind_cfgs = np.vstack([cfgs_a, cfgs_b, cfgs_c])
    blind_strata = (["A_AsymHighDamp_Clear"] * len(cfgs_a) + ["B_HighDamp_NearZeroXiEff"] * len(cfgs_b) + ["C_Transitional_or_UltraNearWall"] * len(cfgs_c))
    gt_blind, _ = cmhn.gpu_exact_3d_stiou_mc_batch(blind_cfgs, tau_3d, n_paths_per_cfg=200_000, dt_mc=0.001, seed=991215, device=str(device), chunk_cfgs=16)

    blind_rows = []
    for ib in range(len(blind_cfgs)):
        row_c = blind_cfgs[ib]
        x0, u0, m0, kp, gp, mp, sm = [float(v) for v in row_c]
        xi_eff = x0 - (u0 - mp) / kp - (m0 - mp) / gp
        route = classify_full_box_3d(row_c)
        s_sl = cmhn.sk_ig_survival_3d(tau_3d, x0, u0, m0, kp, gp, mp, sm, slip_corrected=True)
        with torch.no_grad():
            t_q = torch.from_numpy(tau_3d.astype(np.float32)).to(device)
            c_q = [torch.full_like(t_q, float(row_c[j])) for j in range(7)]
            s_nn = cmhn3_5s[0](t_q, *c_q).cpu().numpy()
        blind_rows.append({
            "query_id": ib + 1, "stratum": blind_strata[ib], "frozen_route": route,
            "xi0": x0, "u0": u0, "m0": m0, "kappa": kp, "gamma": gp, "mu": mp, "sigma_m": sm,
            "xi_eff_3d": xi_eff,
            "sup_err_slip": float(np.max(np.abs(s_sl - gt_blind[ib]))),
            "mae_err_slip": float(np.mean(np.abs(s_sl - gt_blind[ib]))),
            "sup_err_cmhn_unguarded": float(np.max(np.abs(s_nn - gt_blind[ib]))),
            "mae_err_cmhn_unguarded": float(np.mean(np.abs(s_nn - gt_blind[ib]))),
        })
    df_blind = pd.DataFrame(blind_rows)
    df_blind.to_csv(out_dir / "eval_frozen_ood_blind3d.csv", index=False)

    acc_mask = df_blind["frozen_route"] == "ood_slip_fallback"
    acc_clear = acc_mask & (df_blind["xi_eff_3d"] >= 0.20)
    acc_near0 = acc_mask & (df_blind["xi_eff_3d"] < 0.20)
    fb_mask = df_blind["frozen_route"] == "ood_direct_mc_fallback"
    n_fb = int(fb_mask.sum())
    hybrid_ms_b1 = float(acc_mask.sum() * 0.05 + n_fb * mc_b1_ms)
    pure_mc_ms_b1 = float(len(df_blind) * mc_b1_ms)
    blind_summary = {
        "n_blind": int(len(df_blind)),
        "accepted_slip_count": int(acc_mask.sum()), "accepted_slip_rate_pct": float(acc_mask.mean() * 100.0),
        "fallback_mc_count": n_fb, "fallback_mc_rate_pct": float(fb_mask.mean() * 100.0),
        "accepted_all_sup_mean": float(df_blind.loc[acc_mask, "sup_err_slip"].mean()),
        "accepted_all_sup_max": float(df_blind.loc[acc_mask, "sup_err_slip"].max()),
        "accepted_clear_xi_ge_0p20_n": int(acc_clear.sum()),
        "accepted_clear_sup_mean": float(df_blind.loc[acc_clear, "sup_err_slip"].mean()),
        "accepted_clear_sup_max": float(df_blind.loc[acc_clear, "sup_err_slip"].max()),
        "accepted_near0_0_to_0p20_n": int(acc_near0.sum()),
        "accepted_near0_sup_mean": float(df_blind.loc[acc_near0, "sup_err_slip"].mean()),
        "accepted_near0_sup_max": float(df_blind.loc[acc_near0, "sup_err_slip"].max()),
        "unguarded_cmhn_sup_mean_on_blind": float(df_blind["sup_err_cmhn_unguarded"].mean()),
        "unguarded_cmhn_sup_max_on_blind": float(df_blind["sup_err_cmhn_unguarded"].max()),
        "hybrid_total_ms_at_b1": hybrid_ms_b1, "pure_mc_total_ms_at_b1": pure_mc_ms_b1,
        "hybrid_cost_ratio_vs_pure_mc": hybrid_ms_b1 / max(pure_mc_ms_b1, 1e-9),
    }
    print(f"  Blind 48-query OOD: accepted={blind_summary['accepted_slip_count']}/48 ({blind_summary['accepted_slip_rate_pct']:.1f}%), "
          f"clear(xi_eff>=0.20) maxSup={blind_summary['accepted_clear_sup_max']:.4f}, "
          f"near0(0<xi_eff<0.20) maxSup={blind_summary['accepted_near0_sup_max']:.4f}, "
          f"unguarded CMHN maxSup={blind_summary['unguarded_cmhn_sup_max_on_blind']:.4f}", flush=True)

    manifest = {
        "suite": "validation",
        "device": str(device),
        "total_runtime_s": time.perf_counter() - t0_all,
        "fidelity_check": fidelity_check,
        "tail_aggregate_summary": tail_agg_summary,
        "b1_sync_timing": b1_row,
        "blind_ood_summary": blind_summary,
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Validation experiments complete in {manifest['total_runtime_s']:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
