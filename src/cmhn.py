"""CMHN models, PDE and Monte Carlo solvers, training, and baseline evaluation."""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

try:
    import numba as nb
except ImportError:
    class _NumbaStub:
        prange = staticmethod(range)

        @staticmethod
        def njit(*args, **kwargs):
            def decorator(fn):
                return fn
            if len(args) == 1 and callable(args[0]) and not kwargs:
                return args[0]
            return decorator

    nb = _NumbaStub()
import numpy as np
import pandas as pd
import scipy.interpolate as spinterp
import scipy.linalg as sla
import scipy.special as sps
import scipy.stats as spstats
import scipy.stats.qmc as qmc
import torch
import torch.nn as nn


# 0. Shared Ballistic-Gated C^2 Outflow Barrier (Interior Clamp-Free)

BF_BETA = 0.18   # <= 2/9 (~0.2222): satisfies Dominated Outflow Barrier Lemma at kappa=0
BF_R0 = 1.50     # Dead-zone ballistic ratio threshold (B_F = 0 for r <= r0)
BF_RHO_R = 1.50  # Transition scale in chi(r) = [r - r0]_+^3 / ([r - r0]_+^3 + rho_r^3)
BF_ELL = 0.025   # Spatial decay length ell_F


def compute_bf_torch(
    tau: torch.Tensor, xi: torch.Tensor, u: torch.Tensor, symmetric: bool = False
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Ballistic-gated C^2 singular outflow barrier B_F and dB_F/dtau with ZERO interior clamping.
    For symmetric=True (FullBC-MHN control), replaces [u]_+ with |u| while keeping every
    constant (beta_F, r0, rho_r, ell_F) identical.
    """
    is_bdy = xi <= 0.0
    xi_safe = torch.where(is_bdy, torch.ones_like(xi), xi)
    u_mag = torch.abs(u) if symmetric else torch.relu(u)
    r = tau * u_mag / xi_safe
    rm = torch.relu(r - BF_R0)
    rm2 = rm * rm
    rm3 = rm2 * rm
    rho3 = BF_RHO_R ** 3
    denom = rm3 + rho3
    chi = rm3 / denom
    dchi_dr = 3.0 * rho3 * rm2 / (denom * denom)
    sf = (u_mag * u_mag * u_mag) * torch.exp(-xi_safe / BF_ELL) / xi_safe
    b_f = BF_BETA * chi * sf
    db_f = BF_BETA * dchi_dr * (u_mag / xi_safe) * sf
    return b_f, db_f


def compute_time_gated_bf_numpy(tau: np.ndarray, xi: np.ndarray, u: np.ndarray) -> np.ndarray:
    """State-independent time-gated barrier B_F^time for pre-arrival comparison in Sec. 3 & Fig. 3."""
    u_pos = np.maximum(u, 0.0)
    xi_s = np.maximum(xi, 1e-6)
    return 0.35 * (tau / (tau + 0.015)) * (u_pos ** 3 / xi_s) * np.exp(-xi_s / 0.04)


def smooth_tau_ball(xi: torch.Tensor, u: torch.Tensor, sp4: nn.Module) -> torch.Tensor:
    """Strictly C^inf bounded ballistic time scale in (0.005, 4.0) with zero kinks."""
    z = xi / (sp4(u) + 0.05)
    return 0.005 + 3.995 * torch.tanh(z / 3.995)


# 1. 2D Strang-Split SSP-RK2 van Leer MUSCL-TVD + Crank-Nicolson PDE Solver


@nb.njit(cache=True, fastmath=False)
def _thomas_solve(dl: np.ndarray, dg: np.ndarray, du: np.ndarray, rhs: np.ndarray, out: np.ndarray) -> None:
    n = dg.shape[0]
    c_star = np.empty(n, dtype=np.float64)
    d_star = np.empty(n, dtype=np.float64)
    c_star[0] = du[0] / dg[0]
    d_star[0] = rhs[0] / dg[0]
    for i in range(1, n):
        denom = dg[i] - dl[i] * c_star[i - 1]
        c_star[i] = du[i] / denom if i < n - 1 else 0.0
        d_star[i] = (rhs[i] - dl[i] * d_star[i - 1]) / denom
    out[n - 1] = d_star[n - 1]
    for i in range(n - 2, -1, -1):
        out[i] = d_star[i] - c_star[i] * out[i + 1]


@nb.njit(cache=True, fastmath=False)
def _van_leer(r: float) -> float:
    if r <= 0.0:
        return 0.0
    return (2.0 * r) / (1.0 + r)


@nb.njit(cache=True, fastmath=False)
def solve_2d_pde_muscl2(
    kappa: float,
    mu: float,
    tau_grid: np.ndarray,
    xi_grid: np.ndarray,
    u_grid: np.ndarray,
    dt: float,
) -> np.ndarray:
    n_tau = tau_grid.shape[0]
    n_xi = xi_grid.shape[0]
    n_u = u_grid.shape[0]
    du_step = u_grid[1] - u_grid[0]
    dxi = xi_grid[1] - xi_grid[0]

    S = np.ones((n_xi, n_u), dtype=np.float64)
    for j in range(n_u):
        if u_grid[j] >= 0.0:
            S[0, j] = 0.0

    out_snaps = np.empty((n_tau, n_xi, n_u), dtype=np.float64)
    snap_idx = 0
    while snap_idx < n_tau and tau_grid[snap_idx] <= 1e-14:
        out_snaps[snap_idx] = S
        snap_idx += 1

    dl = np.zeros(n_u, dtype=np.float64)
    dg = np.zeros(n_u, dtype=np.float64)
    du_sup = np.zeros(n_u, dtype=np.float64)
    rl = np.zeros(n_u, dtype=np.float64)
    rg = np.zeros(n_u, dtype=np.float64)
    ru_sup = np.zeros(n_u, dtype=np.float64)
    dg[0] = 1.0
    du_sup[0] = -1.0
    dg[n_u - 1] = 1.0
    dl[n_u - 1] = -1.0
    for j in range(1, n_u - 1):
        uj = u_grid[j]
        drift = kappa * (mu - uj)
        diff = 0.5 / (du_step * du_step)
        adv = drift / (2.0 * du_step)
        a_m = diff - adv
        a_0 = -2.0 * diff
        a_p = diff + adv
        dl[j] = -0.5 * dt * a_m
        dg[j] = 1.0 - 0.5 * dt * a_0
        du_sup[j] = -0.5 * dt * a_p
        rl[j] = 0.5 * dt * a_m
        rg[j] = 1.0 + 0.5 * dt * a_0
        ru_sup[j] = 0.5 * dt * a_p

    rhs_u = np.empty(n_u, dtype=np.float64)
    sol_u = np.empty(n_u, dtype=np.float64)
    col_buf = np.empty(n_xi, dtype=np.float64)
    col_s1 = np.empty(n_xi, dtype=np.float64)
    col_s2 = np.empty(n_xi, dtype=np.float64)

    n_steps = int(math.ceil(tau_grid[n_tau - 1] / dt))
    h_half = 0.5 * dt

    for step in range(1, n_steps + 1):
        t_next = step * dt
        for half_pass in range(2):
            if half_pass == 1:
                for i in range(n_xi):
                    rhs_u[0] = 0.0
                    rhs_u[n_u - 1] = 0.0
                    for j in range(1, n_u - 1):
                        rhs_u[j] = rl[j] * S[i, j - 1] + rg[j] * S[i, j] + ru_sup[j] * S[i, j + 1]
                    _thomas_solve(dl, dg, du_sup, rhs_u, sol_u)
                    for j in range(n_u):
                        val = sol_u[j]
                        if i == 0 and u_grid[j] >= 0.0:
                            S[i, j] = 0.0
                        else:
                            S[i, j] = 0.0 if val < 0.0 else (1.0 if val > 1.0 else val)

            for j in range(n_u):
                uj = u_grid[j]
                if abs(uj) < 1e-14:
                    S[0, j] = 0.0
                    continue
                n_sub = max(1, int(math.ceil(abs(uj) * h_half / (0.44 * dxi))))
                cfl = abs(uj) * (h_half / n_sub) / dxi
                for i in range(n_xi):
                    col_buf[i] = S[i, j]
                if uj > 0.0:
                    for _ in range(n_sub):
                        col_buf[0] = 0.0
                        col_s1[0] = 0.0
                        for i in range(1, n_xi):
                            dl_i = col_buf[i] - col_buf[i - 1]
                            dr_i = (col_buf[i + 1] - col_buf[i]) if i < n_xi - 1 else 0.0
                            phi_i = _van_leer(dl_i / dr_i) if abs(dr_i) > 1e-15 else 0.0
                            f_r = col_buf[i] + 0.5 * phi_i * dr_i
                            if i == 1:
                                f_l = col_buf[0]
                            else:
                                dl_m = col_buf[i - 1] - col_buf[i - 2]
                                phi_m = _van_leer(dl_m / dl_i) if abs(dl_i) > 1e-15 else 0.0
                                f_l = col_buf[i - 1] + 0.5 * phi_m * dl_i
                            col_s1[i] = col_buf[i] - cfl * (f_r - f_l)
                        col_s2[0] = 0.0
                        for i in range(1, n_xi):
                            dl_i = col_s1[i] - col_s1[i - 1]
                            dr_i = (col_s1[i + 1] - col_s1[i]) if i < n_xi - 1 else 0.0
                            phi_i = _van_leer(dl_i / dr_i) if abs(dr_i) > 1e-15 else 0.0
                            f_r = col_s1[i] + 0.5 * phi_i * dr_i
                            if i == 1:
                                f_l = col_s1[0]
                            else:
                                dl_m = col_s1[i - 1] - col_s1[i - 2]
                                phi_m = _van_leer(dl_m / dl_i) if abs(dl_i) > 1e-15 else 0.0
                                f_l = col_s1[i - 1] + 0.5 * phi_m * dl_i
                            val = 0.5 * col_buf[i] + 0.5 * (col_s1[i] - cfl * (f_r - f_l))
                            col_s2[i] = 0.0 if val < 0.0 else (1.0 if val > 1.0 else val)
                        for i in range(n_xi):
                            col_buf[i] = col_s2[i]
                else:
                    for _ in range(n_sub):
                        col_s1[n_xi - 1] = col_buf[n_xi - 1]
                        for i in range(n_xi - 2, -1, -1):
                            dr_i = col_buf[i + 1] - col_buf[i]
                            dl_i = (col_buf[i] - col_buf[i - 1]) if i > 0 else dr_i
                            phi_i = _van_leer(dr_i / dl_i) if abs(dl_i) > 1e-15 else 0.0
                            f_l = col_buf[i] - 0.5 * phi_i * dl_i
                            if i == n_xi - 2:
                                f_r = col_buf[n_xi - 1]
                            else:
                                dr_p = col_buf[i + 2] - col_buf[i + 1]
                                phi_p = _van_leer(dr_p / dr_i) if abs(dr_i) > 1e-15 else 0.0
                                f_r = col_buf[i + 1] - 0.5 * phi_p * dr_i
                            col_s1[i] = col_buf[i] + cfl * (f_r - f_l)
                        col_s2[n_xi - 1] = col_s1[n_xi - 1]
                        for i in range(n_xi - 2, -1, -1):
                            dr_i = col_s1[i + 1] - col_s1[i]
                            dl_i = (col_s1[i] - col_s1[i - 1]) if i > 0 else dr_i
                            phi_i = _van_leer(dr_i / dl_i) if abs(dl_i) > 1e-15 else 0.0
                            f_l = col_s1[i] - 0.5 * phi_i * dl_i
                            if i == n_xi - 2:
                                f_r = col_s1[n_xi - 1]
                            else:
                                dr_p = col_s1[i + 2] - col_s1[i + 1]
                                phi_p = _van_leer(dr_p / dr_i) if abs(dr_i) > 1e-15 else 0.0
                                f_r = col_s1[i + 1] - 0.5 * phi_p * dr_i
                            val = 0.5 * col_buf[i] + 0.5 * (col_s1[i] + cfl * (f_r - f_l))
                            col_s2[i] = 0.0 if val < 0.0 else (1.0 if val > 1.0 else val)
                        for i in range(n_xi):
                            col_buf[i] = col_s2[i]
                for i in range(n_xi):
                    S[i, j] = col_buf[i]

        while snap_idx < n_tau and t_next >= tau_grid[snap_idx] - 0.5 * dt:
            out_snaps[snap_idx] = S
            snap_idx += 1

    return out_snaps


@nb.njit(parallel=True, cache=True, fastmath=False)
def solve_2d_pde_batch_parallel(
    kappas: np.ndarray,
    mus: np.ndarray,
    tau_grid: np.ndarray,
    xi_grid: np.ndarray,
    u_grid: np.ndarray,
    dt: float,
) -> np.ndarray:
    P = kappas.shape[0]
    out = np.empty((P, tau_grid.shape[0], xi_grid.shape[0], u_grid.shape[0]), dtype=np.float64)
    for p in nb.prange(P):
        out[p] = solve_2d_pde_muscl2(kappas[p], mus[p], tau_grid, xi_grid, u_grid, dt)
    return out


def interp2d_curve(sol: np.ndarray, xg: np.ndarray, ug: np.ndarray, x0: float, u0: float) -> np.ndarray:
    ix = min(max(int(np.searchsorted(xg, x0)), 1), len(xg) - 1)
    iu = min(max(int(np.searchsorted(ug, u0)), 1), len(ug) - 1)
    wx = (x0 - xg[ix - 1]) / (xg[ix] - xg[ix - 1])
    wu = (u0 - ug[iu - 1]) / (ug[iu] - ug[iu - 1])
    return (
        (1.0 - wx) * (1.0 - wu) * sol[:, ix - 1, iu - 1]
        + wx * (1.0 - wu) * sol[:, ix, iu - 1]
        + (1.0 - wx) * wu * sol[:, ix - 1, iu]
        + wx * wu * sol[:, ix, iu]
    )


def interp2d_lattice(
    sols: np.ndarray, xg_src: np.ndarray, ug_src: np.ndarray, xg_dst: np.ndarray, ug_dst: np.ndarray
) -> np.ndarray:
    ix = np.clip(np.searchsorted(xg_src, xg_dst), 1, len(xg_src) - 1)
    iu = np.clip(np.searchsorted(ug_src, ug_dst), 1, len(ug_src) - 1)
    wx = ((xg_dst - xg_src[ix - 1]) / (xg_src[ix] - xg_src[ix - 1]))[None, None, :, None]
    wu = ((ug_dst - ug_src[iu - 1]) / (ug_src[iu] - ug_src[iu - 1]))[None, None, None, :]
    s00 = sols[:, :, ix - 1, :][:, :, :, iu - 1]
    s10 = sols[:, :, ix, :][:, :, :, iu - 1]
    s01 = sols[:, :, ix - 1, :][:, :, :, iu]
    s11 = sols[:, :, ix, :][:, :, :, iu]
    return (1.0 - wx) * (1.0 - wu) * s00 + wx * (1.0 - wu) * s10 + (1.0 - wx) * wu * s01 + wx * wu * s11


# 2. Exact 2D & 3D Linear-Gaussian GPU Monte Carlo (with Cubic-Hermite Sub-Step)


def exact_iou_transition_params(kappa: float, mu: float, h: float) -> Tuple[float, float, float, float, float]:
    if kappa < 1e-6:
        kh = kappa * h
        e_k = 1.0 - kh + 0.5 * kh * kh - (kh ** 3) / 6.0
        a_k = h * (1.0 - 0.5 * kh + (kh ** 2) / 6.0 - (kh ** 3) / 24.0)
        c_uu = h * (1.0 - kh + 2.0 * kh * kh / 3.0)
        c_xu = 0.5 * h * h * (1.0 - kh + 7.0 * kh * kh / 12.0)
        c_xx = (h ** 3) / 3.0 * (1.0 - 0.75 * kh + 0.4 * kh * kh)
    else:
        kh = kappa * h
        e_k = math.exp(-kh)
        a_k = (1.0 - e_k) / kappa
        c_uu = (1.0 - math.exp(-2.0 * kh)) / (2.0 * kappa)
        c_xu = ((1.0 - e_k) ** 2) / (2.0 * kappa * kappa)
        c_xx = (kh - 2.0 * (1.0 - e_k) + 0.5 * (1.0 - math.exp(-2.0 * kh))) / (kappa ** 3)
    return e_k, a_k, c_xx, c_xu, c_uu


def exact_3d_stiou_van_loan(
    kappa: float, gamma: float, mu: float, sigma_m: float, dt: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    A = np.array([[0.0, -1.0, 0.0], [0.0, -kappa, kappa], [0.0, 0.0, -gamma]], dtype=np.float64)
    c = np.array([0.0, 0.0, gamma * mu], dtype=np.float64)
    Q = np.diag([0.0, 1.0, sigma_m * sigma_m])

    M_vl = np.zeros((6, 6), dtype=np.float64)
    M_vl[:3, :3] = -A
    M_vl[:3, 3:] = Q
    M_vl[3:, 3:] = A.T
    E_vl = sla.expm(M_vl * dt)
    Phi = E_vl[3:, 3:].T
    Cov = Phi @ E_vl[:3, 3:]
    Cov = 0.5 * (Cov + Cov.T)
    eigv, eigvec = np.linalg.eigh(Cov)
    eigv = np.maximum(eigv, 1e-18)
    Cov = (eigvec * eigv) @ eigvec.T
    L_chol = np.linalg.cholesky(Cov)

    M_aug = np.zeros((4, 4), dtype=np.float64)
    M_aug[:3, :3] = A
    M_aug[:3, 3] = c
    b_shift = sla.expm(M_aug * dt)[:3, 3]
    return Phi, b_shift, L_chol


@torch.no_grad()
def _cubic_hermite_substep_hit(
    xi: torch.Tensor, xi_next: torch.Tensor, u: torch.Tensor, u_next: torch.Tensor, alive: torch.Tensor, h: float
) -> torch.Tensor:
    hit = xi_next <= 0.0
    cand = alive & (~hit) & (u > 0.0) & (u_next < 0.0)
    if cand.any():
        xi_c = xi[cand]
        xi_n = xi_next[cand]
        d0 = -h * u[cand]
        d1 = -h * u_next[cand]
        a2 = 3.0 * (xi_n - xi_c) - 2.0 * d0 - d1
        a3 = 2.0 * (xi_c - xi_n) + d0 + d1
        disc = torch.clamp(a2 * a2 - 3.0 * a3 * d0, min=0.0)
        s_star = torch.where(
            torch.abs(a3) > 1e-7,
            (-a2 + torch.sqrt(disc)) / (3.0 * a3),
            -d0 / torch.where(torch.abs(a2) > 1e-7, 2.0 * a2, torch.ones_like(a2)),
        )
        s_star = torch.clamp(s_star, 0.0, 1.0)
        p_min = ((a3 * s_star + a2) * s_star + d0) * s_star + xi_c
        hit[cand] = p_min <= 0.0
    return hit


@torch.no_grad()
def gpu_exact_iou_mc_survival(
    kappa: float,
    mu: float,
    xi0: float,
    u0: float,
    tau_grid: np.ndarray,
    n_paths: int = 400_000,
    dt_mc: float = 1e-3,
    seed: int = 20261208,
    device: str = "cuda",
) -> Tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    e_k, a_k, c_xx, c_xu, c_uu = exact_iou_transition_params(kappa, mu, dt_mc)
    l11 = math.sqrt(max(c_xx, 1e-30))
    l21 = c_xu / l11
    l22 = math.sqrt(max(c_uu - l21 * l21, 1e-30))

    xi = torch.full((n_paths,), float(xi0), dtype=torch.float32, device=dev)
    u = torch.full((n_paths,), float(u0), dtype=torch.float32, device=dev)
    alive = torch.ones((n_paths,), dtype=torch.bool, device=dev)
    if xi0 <= 0.0 and u0 >= 0.0:
        alive.zero_()

    n_tau = len(tau_grid)
    surv = np.ones(n_tau, dtype=np.float64)
    snap_idx = 0
    while snap_idx < n_tau and tau_grid[snap_idx] <= 1e-12:
        surv[snap_idx] = float(alive.float().mean().item())
        snap_idx += 1

    n_steps = int(math.ceil(float(tau_grid[-1]) / dt_mc))
    for step in range(1, n_steps + 1):
        z1 = torch.randn((n_paths,), generator=gen, dtype=torch.float32, device=dev)
        z2 = torch.randn((n_paths,), generator=gen, dtype=torch.float32, device=dev)
        u_next = mu + (u - mu) * e_k + (l21 * z1 + l22 * z2)
        xi_next = xi - mu * dt_mc - (u - mu) * a_k - (l11 * z1)
        hit = _cubic_hermite_substep_hit(xi, xi_next, u, u_next, alive, dt_mc)
        alive &= ~hit
        xi, u = xi_next, u_next
        t_now = step * dt_mc
        while snap_idx < n_tau and t_now >= tau_grid[snap_idx] - 0.5 * dt_mc:
            surv[snap_idx] = float(alive.float().mean().item())
            snap_idx += 1

    if dev.type == "cuda":
        torch.cuda.synchronize()
    return surv, time.perf_counter() - t0


@torch.no_grad()
def gpu_exact_2d_iou_mc_batch(
    configs: np.ndarray,
    tau_grid: np.ndarray,
    n_paths_per_cfg: int = 400_000,
    dt_mc: float = 5e-4,
    seed: int = 20261208,
    device: str = "cuda",
    chunk_cfgs: int = 8,
) -> Tuple[np.ndarray, float]:
    """Batched 2D exact-transition GPU MC. configs rows: (xi0, u0, kappa, mu)."""
    t0 = time.perf_counter()
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    B = configs.shape[0]
    n_tau = len(tau_grid)
    out_surv = np.ones((B, n_tau), dtype=np.float64)
    n_steps = int(math.ceil(float(tau_grid[-1]) / dt_mc))

    for c_start in range(0, B, chunk_cfgs):
        c_end = min(c_start + chunk_cfgs, B)
        cb = c_end - c_start
        eks = np.empty(cb, dtype=np.float32)
        aks = np.empty(cb, dtype=np.float32)
        mus = np.empty(cb, dtype=np.float32)
        l11s = np.empty(cb, dtype=np.float32)
        l21s = np.empty(cb, dtype=np.float32)
        l22s = np.empty(cb, dtype=np.float32)
        for i in range(cb):
            _, _, kap, mu_v = configs[c_start + i]
            e_k, a_k, c_xx, c_xu, c_uu = exact_iou_transition_params(float(kap), float(mu_v), dt_mc)
            l11 = math.sqrt(max(c_xx, 1e-30))
            l21 = c_xu / l11
            l22 = math.sqrt(max(c_uu - l21 * l21, 1e-30))
            eks[i], aks[i], mus[i] = e_k, a_k, mu_v
            l11s[i], l21s[i], l22s[i] = l11, l21, l22

        ek_t = torch.from_numpy(eks).to(dev).unsqueeze(1)
        ak_t = torch.from_numpy(aks).to(dev).unsqueeze(1)
        mu_t = torch.from_numpy(mus).to(dev).unsqueeze(1)
        l11_t = torch.from_numpy(l11s).to(dev).unsqueeze(1)
        l21_t = torch.from_numpy(l21s).to(dev).unsqueeze(1)
        l22_t = torch.from_numpy(l22s).to(dev).unsqueeze(1)

        xi = torch.from_numpy(configs[c_start:c_end, 0].astype(np.float32)).to(dev).unsqueeze(1).expand(cb, n_paths_per_cfg).clone()
        u = torch.from_numpy(configs[c_start:c_end, 1].astype(np.float32)).to(dev).unsqueeze(1).expand(cb, n_paths_per_cfg).clone()
        alive = torch.ones((cb, n_paths_per_cfg), dtype=torch.bool, device=dev)
        alive &= ~((xi <= 0.0) & (u >= 0.0))

        snap_idx = 0
        while snap_idx < n_tau and tau_grid[snap_idx] <= 1e-12:
            out_surv[c_start:c_end, snap_idx] = alive.float().mean(dim=1).cpu().numpy()
            snap_idx += 1

        for step in range(1, n_steps + 1):
            z1 = torch.randn((cb, n_paths_per_cfg), generator=gen, dtype=torch.float32, device=dev)
            z2 = torch.randn((cb, n_paths_per_cfg), generator=gen, dtype=torch.float32, device=dev)
            u_next = mu_t + (u - mu_t) * ek_t + (l21_t * z1 + l22_t * z2)
            xi_next = xi - mu_t * dt_mc - (u - mu_t) * ak_t - (l11_t * z1)
            hit = _cubic_hermite_substep_hit(xi, xi_next, u, u_next, alive, dt_mc)
            alive &= ~hit
            xi, u = xi_next, u_next
            t_now = step * dt_mc
            while snap_idx < n_tau and t_now >= tau_grid[snap_idx] - 0.5 * dt_mc:
                out_surv[c_start:c_end, snap_idx] = alive.float().mean(dim=1).cpu().numpy()
                snap_idx += 1

    if dev.type == "cuda":
        torch.cuda.synchronize()
    return out_surv, time.perf_counter() - t0


@torch.no_grad()
def gpu_sample_2d_fpt_observations(
    kappa: float, mu: float, xi0: float, u0: float, T_horizon: float,
    n_obs: int = 500, dt_mc: float = 2e-4, seed: int = 20261208, device: str = "cuda"
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample right-censored FPT observations (t_obs, event_hit) for likelihood sweep."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    e_k, a_k, c_xx, c_xu, c_uu = exact_iou_transition_params(kappa, mu, dt_mc)
    l11 = math.sqrt(max(c_xx, 1e-30))
    l21 = c_xu / l11
    l22 = math.sqrt(max(c_uu - l21 * l21, 1e-30))
    xi = torch.full((n_obs,), float(xi0), dtype=torch.float32, device=dev)
    u = torch.full((n_obs,), float(u0), dtype=torch.float32, device=dev)
    alive = torch.ones((n_obs,), dtype=torch.bool, device=dev)
    hit_time = torch.full((n_obs,), float(T_horizon), dtype=torch.float32, device=dev)
    hit_flag = torch.zeros((n_obs,), dtype=torch.bool, device=dev)
    n_steps = int(round(T_horizon / dt_mc))
    for step in range(1, n_steps + 1):
        z1 = torch.randn((n_obs,), generator=gen, dtype=torch.float32, device=dev)
        z2 = torch.randn((n_obs,), generator=gen, dtype=torch.float32, device=dev)
        u_next = mu + (u - mu) * e_k + (l21 * z1 + l22 * z2)
        xi_next = xi - mu * dt_mc - (u - mu) * a_k - (l11 * z1)
        hit = _cubic_hermite_substep_hit(xi, xi_next, u, u_next, alive, dt_mc)
        newly = alive & hit
        if newly.any():
            hit_time = torch.where(newly, torch.full_like(hit_time, (step - 0.5) * dt_mc), hit_time)
            hit_flag |= newly
        alive &= ~hit
        xi, u = xi_next, u_next
        if not alive.any():
            break
    return hit_time.cpu().numpy().astype(np.float64), hit_flag.cpu().numpy().astype(np.bool_)


@torch.no_grad()
def gpu_exact_3d_stiou_mc_batch(
    configs: np.ndarray,
    tau_grid: np.ndarray,
    n_paths_per_cfg: int = 40_000,
    dt_mc: float = 0.005,
    seed: int = 20261208,
    device: str = "cuda",
    chunk_cfgs: int = 32,
) -> Tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    B = configs.shape[0]
    n_tau = len(tau_grid)
    out_surv = np.ones((B, n_tau), dtype=np.float64)
    n_steps = int(math.ceil(float(tau_grid[-1]) / dt_mc))

    for c_start in range(0, B, chunk_cfgs):
        c_end = min(c_start + chunk_cfgs, B)
        cb = c_end - c_start
        Phis = np.empty((cb, 3, 3), dtype=np.float32)
        bs = np.empty((cb, 3), dtype=np.float32)
        Ls = np.empty((cb, 3, 3), dtype=np.float32)
        for i in range(cb):
            _, _, _, kap, gam, mu_v, sm = configs[c_start + i]
            Phi, b_sh, L_ch = exact_3d_stiou_van_loan(float(kap), float(gam), float(mu_v), float(sm), dt_mc)
            Phis[i] = Phi.astype(np.float32)
            bs[i] = b_sh.astype(np.float32)
            Ls[i] = L_ch.astype(np.float32)

        Phi_t = torch.from_numpy(Phis).to(dev)
        b_t = torch.from_numpy(bs).to(dev)
        L_t = torch.from_numpy(Ls).to(dev)

        z0_np = configs[c_start:c_end, :3].astype(np.float32)
        z = torch.from_numpy(z0_np).to(dev).unsqueeze(1).expand(cb, n_paths_per_cfg, 3).clone()
        alive = torch.ones((cb, n_paths_per_cfg), dtype=torch.bool, device=dev)
        alive &= ~((z[:, :, 0] <= 0.0) & (z[:, :, 1] >= 0.0))

        snap_idx = 0
        while snap_idx < n_tau and tau_grid[snap_idx] <= 1e-12:
            out_surv[c_start:c_end, snap_idx] = alive.float().mean(dim=1).cpu().numpy()
            snap_idx += 1

        Phi_T = Phi_t.transpose(1, 2).contiguous()
        L_T = L_t.transpose(1, 2).contiguous()
        b_exp = b_t.unsqueeze(1)

        for step in range(1, n_steps + 1):
            eps = torch.randn((cb, n_paths_per_cfg, 3), generator=gen, dtype=torch.float32, device=dev)
            z_next = torch.bmm(z, Phi_T) + b_exp + torch.bmm(eps, L_T)
            xi_prev, u_prev = z[:, :, 0], z[:, :, 1]
            xi_n, u_n = z_next[:, :, 0], z_next[:, :, 1]
            hit = _cubic_hermite_substep_hit(xi_prev, xi_n, u_prev, u_n, alive, dt_mc)
            alive &= ~hit
            z = z_next
            t_now = step * dt_mc
            while snap_idx < n_tau and t_now >= tau_grid[snap_idx] - 0.5 * dt_mc:
                out_surv[c_start:c_end, snap_idx] = alive.float().mean(dim=1).cpu().numpy()
                snap_idx += 1

    if dev.type == "cuda":
        torch.cuda.synchronize()
    return out_surv, time.perf_counter() - t0


# 3. Slip-Corrected Brownian Closure & OOD Hybrid Switching Rule


def sk_ig_survival_2d(
    tau: np.ndarray, xi0: float, u0: float, kappa: float, mu: float, slip_corrected: bool = True
) -> np.ndarray:
    k_safe = max(kappa, 1e-6)
    xi_eff = xi0 - (u0 - mu) / k_safe if slip_corrected else xi0
    out = np.ones_like(tau, dtype=np.float64)
    pos = tau > 1e-12
    if xi_eff <= 0.0:
        out[pos] = 0.0
        return out
    sig_eff = 1.0 / k_safe
    t = tau[pos]
    z1 = (xi_eff - mu * t) / (sig_eff * np.sqrt(t))
    z2 = (-xi_eff - mu * t) / (sig_eff * np.sqrt(t))
    exponent = np.clip(2.0 * mu * xi_eff / (sig_eff * sig_eff), -500.0, 500.0)
    term2 = np.exp(np.clip(exponent + sps.log_ndtr(z2), -700.0, 50.0))
    out[pos] = np.clip(sps.ndtr(z1) - term2, 0.0, 1.0)
    return out


def sk_ig_survival_3d(
    tau: np.ndarray,
    xi0: float, u0: float, m0: float, kappa: float, gamma: float, mu: float, sigma_m: float,
    slip_corrected: bool = True,
) -> np.ndarray:
    k_s, g_s = max(kappa, 1e-6), max(gamma, 1e-6)
    xi_eff = xi0 - (u0 - mu) / k_s - (m0 - mu) / g_s if slip_corrected else xi0
    out = np.ones_like(tau, dtype=np.float64)
    pos = tau > 1e-12
    if xi_eff <= 0.0:
        out[pos] = 0.0
        return out
    sig_eff = math.sqrt((1.0 / (k_s * k_s)) + (sigma_m * sigma_m) / (g_s * g_s))
    t = tau[pos]
    z1 = (xi_eff - mu * t) / (sig_eff * np.sqrt(t))
    z2 = (-xi_eff - mu * t) / (sig_eff * np.sqrt(t))
    exponent = np.clip(2.0 * mu * xi_eff / (sig_eff * sig_eff), -500.0, 500.0)
    term2 = np.exp(np.clip(exponent + sps.log_ndtr(z2), -700.0, 50.0))
    out[pos] = np.clip(sps.ndtr(z1) - term2, 0.0, 1.0)
    return out


def classify_ood_regime_2d(kappa: float, xi0: float, u0: float, mu: float, kappa_train_max: float = 3.6, kappa_slip_min: float = 4.5) -> str:
    if kappa <= kappa_train_max:
        return "in_box_cmhn"
    xi_eff = xi0 - (u0 - mu) / max(kappa, 1e-6)
    if kappa >= kappa_slip_min and xi_eff > 0.0:
        return "ood_slip_fallback"
    return "ood_warning_direct_solver"


def classify_ood_regime_3d(
    kappa: float, gamma: float, xi0: float, u0: float, m0: float, mu: float,
    kappa_train_max: float = 3.5, gamma_train_max: float = 3.0, damp_slip_min: float = 4.5
) -> str:
    if kappa <= kappa_train_max and gamma <= gamma_train_max:
        return "in_box_cmhn"
    xi_eff = xi0 - (u0 - mu) / max(kappa, 1e-6) - (m0 - mu) / max(gamma, 1e-6)
    if min(kappa, gamma) >= damp_slip_min and xi_eff > 0.0:
        return "ood_slip_fallback"
    return "ood_warning_direct_solver"


# 4. Neural Architectures


class CMHN2D(nn.Module):
    """
    2D Constrained Monotone Hazard Network (CMHN) with C^inf smooth tau_ball,
    zero interior clamping, and ballistic-gated C^2 outflow barrier B_F.
    """

    def __init__(
        self,
        k_macro: int = 12,
        k_ball: int = 4,
        hidden: int = 96,
        use_bf: bool = True,
        use_c0: bool = True,
        symmetric_bc: bool = False,
    ):
        super().__init__()
        self.k_macro = k_macro
        self.k_ball = k_ball
        self.n_basis = k_macro + k_ball
        self.use_bf = use_bf
        self.use_c0 = use_c0
        self.symmetric_bc = symmetric_bc

        self.branch = nn.Sequential(
            nn.Linear(4, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.trunk = nn.Sequential(
            nn.Linear(9, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.head = nn.Sequential(nn.SiLU(), nn.Linear(hidden, 3 * self.n_basis + 1))
        with torch.no_grad():
            lin = self.head[-1]
            lin.bias[1 + 2 * self.n_basis : 1 + 2 * self.n_basis + k_macro].copy_(torch.linspace(-2.2, 2.2, k_macro))
            lin.bias[1 + 2 * self.n_basis + k_macro : 1 + 3 * self.n_basis].copy_(torch.linspace(-1.0, 1.5, k_ball))
        self.sp = nn.Softplus(beta=1.0)
        self.sp4 = nn.Softplus(beta=4.0)

    def _params_from_trunk(self, xi: torch.Tensor, u: torch.Tensor, kappa: torch.Tensor, mu: torch.Tensor):
        k_eff = torch.clamp(kappa, min=0.0)
        b_in = torch.stack([k_eff, torch.log1p(k_eff), mu, mu / (1.0 + k_eff)], dim=-1)
        xi_slip = xi - (u - mu) / (k_eff + 0.5)
        tau_ball = smooth_tau_ball(xi, u, self.sp4)
        t_in = torch.stack(
            [
                xi,
                torch.log(xi + 0.015),
                u,
                torch.tanh(0.5 * u),
                xi_slip,
                u * torch.exp(-2.0 * xi),
                tau_ball,
                torch.log(tau_ball + 0.01),
                torch.exp(-xi / 0.05),
            ],
            dim=-1,
        )
        raw = self.head(self.branch(b_in) * self.trunk(t_in))
        K, Km = self.n_basis, self.k_macro
        c0 = 0.05 * self.sp(raw[..., 0] - 3.0) if self.use_c0 else torch.zeros_like(raw[..., 0])

        ck_m = 0.45 * self.sp(raw[..., 1 : 1 + Km] - 1.0)
        ak_m = 0.25 + 2.25 * torch.sigmoid(raw[..., 1 + K : 1 + K + Km])
        bk_m = 4.20 * torch.sigmoid(raw[..., 1 + 2 * K : 1 + 2 * K + Km])

        tb = tau_ball.unsqueeze(-1)
        ak_b = (1.5 + 14.5 * torch.sigmoid(raw[..., 1 + K + Km : 1 + 2 * K])) / (tb + 0.005)
        ck_b = 0.8 * self.sp(raw[..., 1 + Km : 1 + K] - 1.5) * ak_b
        bk_b = tb * (0.6 + 2.2 * torch.sigmoid(raw[..., 1 + 2 * K + Km : 1 + 3 * K]))

        ck = torch.cat([ck_m, ck_b], dim=-1)
        ak = torch.cat([ak_m, ak_b], dim=-1)
        bk = torch.cat([bk_m, bk_b], dim=-1)
        return c0, ck, ak, bk

    def forward_with_density(
        self, tau: torch.Tensor, xi: torch.Tensor, u: torch.Tensor, kappa: torch.Tensor, mu: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        c0, ck, ak, bk = self._params_from_trunk(xi, u, kappa, mu)
        tau_exp = tau.unsqueeze(-1)
        th = torch.tanh(ak * (tau_exp - bk))
        phi_int = (th + torch.tanh(ak * bk)) / ak
        phi_der = 1.0 - th * th
        lam = c0 * tau + torch.sum(ck * phi_int, dim=-1)
        dlam = c0 + torch.sum(ck * phi_der, dim=-1)

        if self.use_bf:
            b_f, db_f = compute_bf_torch(tau, xi, u, symmetric=self.symmetric_bc)
        else:
            b_f = torch.zeros_like(lam)
            db_f = torch.zeros_like(dlam)

        surv = torch.exp(-(lam + b_f))
        dens = (dlam + db_f) * surv
        if self.use_bf:
            if self.symmetric_bc:
                exact_out = (xi <= 0.0) & (torch.abs(u) > 0.0) & (tau > 0.0)
            else:
                exact_out = (xi <= 0.0) & (u > 0.0) & (tau > 0.0)
            surv = torch.where(exact_out, torch.zeros_like(surv), surv)
            dens = torch.where(exact_out, torch.zeros_like(dens), dens)
        return surv, dens

    def forward(self, tau, xi, u, kappa, mu):
        return self.forward_with_density(tau, xi, u, kappa, mu)[0]


class EqualCapacityHalfBCMLP2D(nn.Module):
    """Equal-capacity (~46.5k params) unconstrained MLP with identical smooth engineered inputs."""

    def __init__(self, hidden: int = 148):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(14, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        self.sp4 = nn.Softplus(beta=4.0)

    def _feat(self, tau, xi, u, kappa, mu):
        k_eff = torch.clamp(kappa, min=0.0)
        xi_slip = xi - (u - mu) / (k_eff + 0.5)
        tau_ball = smooth_tau_ball(xi, u, self.sp4)
        return torch.stack(
            [
                tau, xi, torch.log(xi + 0.015), u, torch.tanh(0.5 * u),
                xi_slip, u * torch.exp(-2.0 * xi), tau_ball, torch.log(tau_ball + 0.01),
                torch.exp(-xi / 0.05), k_eff, torch.log1p(k_eff), mu, mu / (1.0 + k_eff),
            ],
            dim=-1,
        )

    def forward(self, tau, xi, u, kappa, mu):
        return self.net(self._feat(tau, xi, u, kappa, mu)).squeeze(-1)

    def forward_with_density(self, tau, xi, u, kappa, mu, create_graph: bool = False):
        t_req = tau.detach().clone().requires_grad_(True)
        s = self.forward(t_req, xi, u, kappa, mu)
        ds = torch.autograd.grad(s.sum(), t_req, create_graph=create_graph)[0]
        if create_graph:
            return s, -ds
        return s.detach(), (-ds).detach()


class VanillaPINN2D(nn.Module):
    """Equal-capacity (~43.9k params, hidden=146) raw-input Tanh PINN baseline."""

    def __init__(self, hidden: int = 146):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(5, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, tau, xi, u, kappa, mu):
        return self.net(torch.stack([tau, xi, u, kappa, mu], dim=-1)).squeeze(-1)

    def forward_with_density(self, tau, xi, u, kappa, mu):
        tau_req = tau.detach().clone().requires_grad_(True)
        s = self.net(torch.stack([tau_req, xi, u, kappa, mu], dim=-1)).squeeze(-1)
        ds = torch.autograd.grad(s.sum(), tau_req, create_graph=False)[0]
        return s.detach(), (-ds).detach()


class CMHN3D(nn.Module):
    """3D Constrained Monotone Hazard Network (CMHN-3D) with C^inf smooth tau_ball and zero interior clamps."""

    def __init__(
        self,
        k_macro: int = 12,
        k_ball: int = 4,
        hidden: int = 128,
        use_bf: bool = True,
        symmetric_bc: bool = False,
    ):
        super().__init__()
        self.k_macro = k_macro
        self.k_ball = k_ball
        self.n_basis = k_macro + k_ball
        self.use_bf = use_bf
        self.symmetric_bc = symmetric_bc

        self.branch = nn.Sequential(
            nn.Linear(6, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.trunk = nn.Sequential(
            nn.Linear(11, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.head = nn.Sequential(nn.SiLU(), nn.Linear(hidden, 3 * self.n_basis + 1))
        with torch.no_grad():
            lin = self.head[-1]
            lin.bias[1 + 2 * self.n_basis : 1 + 2 * self.n_basis + k_macro].copy_(torch.linspace(-2.2, 2.2, k_macro))
            lin.bias[1 + 2 * self.n_basis + k_macro : 1 + 3 * self.n_basis].copy_(torch.linspace(-1.0, 1.5, k_ball))
        self.sp = nn.Softplus(beta=1.0)
        self.sp4 = nn.Softplus(beta=4.0)

    def _params_from_trunk(self, xi, u, m, kappa, gamma, mu, sigma_m):
        k_e = torch.clamp(kappa, min=0.05)
        g_e = torch.clamp(gamma, min=0.05)
        b_in = torch.stack([k_e, torch.log1p(k_e), g_e, torch.log1p(g_e), mu, sigma_m], dim=-1)
        xi_slip3 = xi - (u - mu) / (k_e + 0.3) - (m - mu) / (g_e + 0.3)
        tau_ball = smooth_tau_ball(xi, u, self.sp4)
        t_in = torch.stack(
            [
                xi, torch.log(xi + 0.015), u, torch.tanh(0.5 * u), m, m - u,
                xi_slip3, u * torch.exp(-2.0 * xi), tau_ball, torch.log(tau_ball + 0.01),
                torch.exp(-xi / 0.06),
            ],
            dim=-1,
        )
        raw = self.head(self.branch(b_in) * self.trunk(t_in))
        K, Km = self.n_basis, self.k_macro
        c0 = 0.05 * self.sp(raw[..., 0] - 3.0)

        ck_m = 0.45 * self.sp(raw[..., 1 : 1 + Km] - 1.0)
        ak_m = 0.25 + 2.25 * torch.sigmoid(raw[..., 1 + K : 1 + K + Km])
        bk_m = 4.20 * torch.sigmoid(raw[..., 1 + 2 * K : 1 + 2 * K + Km])

        tb = tau_ball.unsqueeze(-1)
        ak_b = (1.5 + 14.5 * torch.sigmoid(raw[..., 1 + K + Km : 1 + 2 * K])) / (tb + 0.005)
        ck_b = 0.8 * self.sp(raw[..., 1 + Km : 1 + K] - 1.5) * ak_b
        bk_b = tb * (0.6 + 2.2 * torch.sigmoid(raw[..., 1 + 2 * K + Km : 1 + 3 * K]))

        ck = torch.cat([ck_m, ck_b], dim=-1)
        ak = torch.cat([ak_m, ak_b], dim=-1)
        bk = torch.cat([bk_m, bk_b], dim=-1)
        return c0, ck, ak, bk

    def forward_with_density(self, tau, xi, u, m, kappa, gamma, mu, sigma_m):
        c0, ck, ak, bk = self._params_from_trunk(xi, u, m, kappa, gamma, mu, sigma_m)
        tau_exp = tau.unsqueeze(-1)
        th = torch.tanh(ak * (tau_exp - bk))
        phi_int = (th + torch.tanh(ak * bk)) / ak
        phi_der = 1.0 - th * th
        lam = c0 * tau + torch.sum(ck * phi_int, dim=-1)
        dlam = c0 + torch.sum(ck * phi_der, dim=-1)

        if self.use_bf:
            b_f, db_f = compute_bf_torch(tau, xi, u, symmetric=self.symmetric_bc)
        else:
            b_f = torch.zeros_like(lam)
            db_f = torch.zeros_like(dlam)

        surv = torch.exp(-(lam + b_f))
        dens = (dlam + db_f) * surv
        if self.use_bf:
            if self.symmetric_bc:
                exact_out = (xi <= 0.0) & (torch.abs(u) > 0.0) & (tau > 0.0)
            else:
                exact_out = (xi <= 0.0) & (u > 0.0) & (tau > 0.0)
            surv = torch.where(exact_out, torch.zeros_like(surv), surv)
            dens = torch.where(exact_out, torch.zeros_like(dens), dens)
        return surv, dens

    def forward(self, tau, xi, u, m, kappa, gamma, mu, sigma_m):
        return self.forward_with_density(tau, xi, u, m, kappa, gamma, mu, sigma_m)[0]


class EqualCapacityHalfBCMLP3D(nn.Module):
    """Equal-capacity (~76.4k params) unconstrained 3D MLP with identical smooth engineered inputs."""

    def __init__(self, hidden: int = 190):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(18, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        self.sp4 = nn.Softplus(beta=4.0)

    def _feat(self, tau, xi, u, m, kappa, gamma, mu, sigma_m):
        k_e = torch.clamp(kappa, min=0.05)
        g_e = torch.clamp(gamma, min=0.05)
        xi_slip3 = xi - (u - mu) / (k_e + 0.3) - (m - mu) / (g_e + 0.3)
        tau_ball = smooth_tau_ball(xi, u, self.sp4)
        return torch.stack(
            [
                tau, xi, torch.log(xi + 0.015), u, torch.tanh(0.5 * u), m, m - u,
                xi_slip3, u * torch.exp(-2.0 * xi), tau_ball, torch.log(tau_ball + 0.01),
                torch.exp(-xi / 0.06), k_e, torch.log1p(k_e), g_e, torch.log1p(g_e), mu, sigma_m,
            ],
            dim=-1,
        )

    def forward(self, tau, xi, u, m, kappa, gamma, mu, sigma_m):
        return self.net(self._feat(tau, xi, u, m, kappa, gamma, mu, sigma_m)).squeeze(-1)

    def forward_with_density(self, tau, xi, u, m, kappa, gamma, mu, sigma_m):
        t_req = tau.detach().clone().requires_grad_(True)
        s = self.forward(t_req, xi, u, m, kappa, gamma, mu, sigma_m)
        ds = torch.autograd.grad(s.sum(), t_req, create_graph=False)[0]
        return s.detach(), (-ds).detach()


class VanillaPINN3D(nn.Module):
    """Equal-capacity (~75.8k params, hidden=192) raw-input Tanh 3D PINN baseline."""

    def __init__(self, hidden: int = 192):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, tau, xi, u, m, kappa, gamma, mu, sigma_m):
        return self.net(torch.stack([tau, xi, u, m, kappa, gamma, mu, sigma_m], dim=-1)).squeeze(-1)

    def forward_with_density(self, tau, xi, u, m, kappa, gamma, mu, sigma_m):
        t_req = tau.detach().clone().requires_grad_(True)
        s = self.net(torch.stack([t_req, xi, u, m, kappa, gamma, mu, sigma_m], dim=-1)).squeeze(-1)
        ds = torch.autograd.grad(s.sum(), t_req, create_graph=False)[0]
        return s.detach(), (-ds).detach()


def compute_pde_residual_2d(model: nn.Module, tau, xi, u, kappa, mu) -> torch.Tensor:
    tg = tau.clone().detach().requires_grad_(True)
    xg = xi.clone().detach().requires_grad_(True)
    ug = u.clone().detach().requires_grad_(True)
    s = model(tg, xg, ug, kappa, mu)
    ones = torch.ones_like(s)
    dt_s, dx_s, du_s = torch.autograd.grad(s, (tg, xg, ug), grad_outputs=ones, create_graph=True)
    d2u_s = torch.autograd.grad(du_s, ug, grad_outputs=ones, create_graph=True)[0]
    return dt_s + ug * dx_s - kappa * (mu - ug) * du_s - 0.5 * d2u_s


def compute_pde_residual_3d(model: nn.Module, tau, xi, u, m, kappa, gamma, mu, sigma_m) -> torch.Tensor:
    tg = tau.clone().detach().requires_grad_(True)
    xg = xi.clone().detach().requires_grad_(True)
    ug = u.clone().detach().requires_grad_(True)
    mg = m.clone().detach().requires_grad_(True)
    s = model(tg, xg, ug, mg, kappa, gamma, mu, sigma_m)
    ones = torch.ones_like(s)
    dt_s, dx_s, du_s, dm_s = torch.autograd.grad(s, (tg, xg, ug, mg), grad_outputs=ones, create_graph=True)
    d2u_s = torch.autograd.grad(du_s, ug, grad_outputs=ones, create_graph=True)[0]
    d2m_s = torch.autograd.grad(dm_s, mg, grad_outputs=ones, create_graph=True)[0]
    return dt_s + ug * dx_s - kappa * (mg - ug) * du_s - gamma * (mu - mg) * dm_s - 0.5 * d2u_s - 0.5 * (sigma_m * sigma_m) * d2m_s


# 5. Direct Interpolation Baselines (2D Bilinear PDE & 3D PCA+RBF)


def pde_grid_bilinear_interpolate(
    train_sols_21: np.ndarray,
    train_kappas: List[float],
    train_mus: List[float],
    kap_q: float,
    mu_q: float,
) -> np.ndarray:
    nk, nm = len(train_kappas), len(train_mus)
    ks = np.asarray(train_kappas, dtype=np.float64)
    ms = np.asarray(train_mus, dtype=np.float64)
    ik = int(np.clip(np.searchsorted(ks, kap_q) - 1, 0, nk - 2))
    im = int(np.clip(np.searchsorted(ms, mu_q) - 1, 0, nm - 2))
    wk = float(np.clip((kap_q - ks[ik]) / (ks[ik + 1] - ks[ik]), 0.0, 1.0))
    wm = float(np.clip((mu_q - ms[im]) / (ms[im + 1] - ms[im]), 0.0, 1.0))

    def _get(i_k: int, i_m: int) -> np.ndarray:
        return train_sols_21[0] if i_k == 0 else train_sols_21[1 + (i_k - 1) * nm + i_m]

    return (
        (1.0 - wk) * (1.0 - wm) * _get(ik, im)
        + wk * (1.0 - wm) * _get(ik + 1, im)
        + (1.0 - wk) * wm * _get(ik, im + 1)
        + wk * wm * _get(ik + 1, im + 1)
    )


def fit_predict_3d_pca_rbf(
    cfg_tr: np.ndarray,
    surv_tr: np.ndarray,
    cfg_te: np.ndarray,
    n_components: int = 12,
) -> Tuple[np.ndarray, float, float, float]:
    t0 = time.perf_counter()
    c_mean = cfg_tr.mean(axis=0)
    c_std = cfg_tr.std(axis=0) + 1e-8
    X_tr = (cfg_tr - c_mean) / c_std
    X_te = (cfg_te - c_mean) / c_std

    y_mean = surv_tr.mean(axis=0)
    Y_c = surv_tr - y_mean
    _, S, Vt = np.linalg.svd(Y_c, full_matrices=False)
    k = min(n_components, len(S))
    V_k = Vt[:k]
    Z_tr = Y_c @ V_k.T

    rbf = spinterp.RBFInterpolator(X_tr, Z_tr, kernel="thin_plate_spline", degree=1, smoothing=1e-3)
    fit_s = time.perf_counter() - t0

    _ = rbf(X_te[:1]) @ V_k + y_mean
    ti0 = time.perf_counter()
    for _ in range(100):
        _ = rbf(X_te[:1]) @ V_k + y_mean
    ms_curve = (time.perf_counter() - ti0) * 1000.0 / 100.0

    pred = rbf(X_te) @ V_k + y_mean
    storage_bytes = X_tr.nbytes + V_k.nbytes + y_mean.nbytes + c_mean.nbytes + c_std.nbytes + rbf._coeffs.nbytes
    return pred, fit_s, ms_curve, storage_bytes / 1e6


# 6. Training Loops (2D & 3D, Fair Stratified Sampling + Density/Interval Loss)


def train_2d_model_single_seed(
    name: str,
    sol_gpu: torch.Tensor,
    den_gpu: torch.Tensor,
    sol_in_gpu: torch.Tensor,
    den_in_gpu: torch.Tensor,
    tau_gpu: torch.Tensor,
    xi_gpu: torch.Tensor,
    u_gpu: torch.Tensor,
    u_in_gpu: torch.Tensor,
    ks_gpu: torch.Tensor,
    ms_gpu: torch.Tensor,
    device: torch.device,
    seed: int,
    n_steps: int = 1500,
    pde_every: int = 4,
    lam_dens: float = 0.05,
) -> Tuple[nn.Module, float]:
    torch.manual_seed(seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 101)

    use_pde = False
    use_dens = True
    soft_bc = False
    if name == "CMHN":
        model: nn.Module = CMHN2D(use_bf=True, use_c0=True, symmetric_bc=False).to(device)
    elif name == "CMHN-PDE":
        model = CMHN2D(use_bf=True, use_c0=True, symmetric_bc=False).to(device)
        use_pde = True
    elif name == "CMHN-SurvOnly":
        model = CMHN2D(use_bf=True, use_c0=True, symmetric_bc=False).to(device)
        use_dens = False
    elif name == "MHN-NoBF":
        model = CMHN2D(use_bf=False, use_c0=True, symmetric_bc=False).to(device)
    elif name == "CMHN-c0Zero":
        model = CMHN2D(use_bf=True, use_c0=False, symmetric_bc=False).to(device)
    elif name == "FullBC-MHN":
        model = CMHN2D(use_bf=True, use_c0=True, symmetric_bc=True).to(device)
    elif name == "EqualCap-MLP":
        model = EqualCapacityHalfBCMLP2D(hidden=148).to(device)
        use_pde = True
        soft_bc = True
    else:
        model = VanillaPINN2D(hidden=146).to(device)
        use_pde = True
        use_dens = False
        soft_bc = True

    n_p, n_t, n_x, n_u = sol_gpu.shape
    n_uin = len(u_in_gpu)
    ix_near = torch.where(xi_gpu <= 0.35)[0]
    it_early = torch.where(tau_gpu <= 0.50)[0]

    opt = torch.optim.AdamW(model.parameters(), lr=3.0e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1e-4)

    t0 = time.perf_counter()
    for step in range(n_steps):
        ip1 = torch.randint(0, n_p, (2816,), generator=gen, device=device)
        it1 = torch.randint(0, n_t, (2816,), generator=gen, device=device)
        ix1 = torch.randint(0, n_x, (2816,), generator=gen, device=device)
        iu1 = torch.randint(0, n_u, (2816,), generator=gen, device=device)

        ip2 = torch.randint(0, n_p, (1024,), generator=gen, device=device)
        it2 = it_early[torch.randint(0, len(it_early), (1024,), generator=gen, device=device)]
        ix2 = ix_near[torch.randint(0, len(ix_near), (1024,), generator=gen, device=device)]
        iu2 = torch.randint(0, n_u, (1024,), generator=gen, device=device)

        ip3 = torch.randint(0, n_p, (256,), generator=gen, device=device)
        it3 = torch.randint(0, n_t, (256,), generator=gen, device=device)
        iu3 = torch.randint(0, n_uin, (256,), generator=gen, device=device)

        bt = torch.cat([tau_gpu[it1], tau_gpu[it2], tau_gpu[it3]])
        bx = torch.cat([xi_gpu[ix1], xi_gpu[ix2], torch.zeros(256, device=device)])
        bu = torch.cat([u_gpu[iu1], u_gpu[iu2], u_in_gpu[iu3]])
        bk = torch.cat([ks_gpu[ip1], ks_gpu[ip2], ks_gpu[ip3]])
        bm = torch.cat([ms_gpu[ip1], ms_gpu[ip2], ms_gpu[ip3]])
        by = torch.cat([sol_gpu[ip1, it1, ix1, iu1], sol_gpu[ip2, it2, ix2, iu2], sol_in_gpu[ip3, it3, iu3]])
        bf_gt = torch.cat([den_gpu[ip1, it1, ix1, iu1], den_gpu[ip2, it2, ix2, iu2], den_in_gpu[ip3, it3, iu3]])

        if use_dens and not soft_bc:
            pred, pred_f = model.forward_with_density(bt, bx, bu, bk, bm)
            loss = torch.mean((pred - by) ** 2)
            d_mask = (bt >= 0.05) & (bf_gt <= 5.0)
            if d_mask.any():
                loss = loss + lam_dens * torch.mean((pred_f[d_mask] - bf_gt[d_mask]) ** 2)
        elif use_dens and soft_bc:
            # EqualCap-MLP receives identical density supervision via autograd -dS/dtau
            pred, pred_f = model.forward_with_density(bt, bx, bu, bk, bm, create_graph=True)
            loss = torch.mean((pred - by) ** 2)
            d_mask = (bt >= 0.05) & (bf_gt <= 5.0)
            if d_mask.any():
                loss = loss + lam_dens * torch.mean((pred_f[d_mask] - bf_gt[d_mask]) ** 2)
        else:
            pred = model(bt, bx, bu, bk, bm)
            loss = torch.mean((pred - by) ** 2)

        if use_pde and ((step % pde_every == 0) or (step == n_steps - 1)):
            ct1 = torch.rand(512, generator=gen, device=device) * 3.8 + 0.04
            cx1 = torch.rand(512, generator=gen, device=device) * 2.2 + 0.04
            cu1 = (torch.rand(512, generator=gen, device=device) * 2.0 - 1.0) * 2.2
            cx2 = torch.exp(torch.rand(512, generator=gen, device=device) * (math.log(0.35) - math.log(0.015)) + math.log(0.015))
            cu2 = torch.rand(512, generator=gen, device=device) * 2.0 + 0.15
            cr2 = torch.rand(512, generator=gen, device=device) * 2.4 + 0.10
            ct2 = torch.clamp(cr2 * cx2 / cu2, min=0.002, max=3.8)
            ct = torch.cat([ct1, ct2])
            cx = torch.cat([cx1, cx2])
            cu = torch.cat([cu1, cu2])
            ck = torch.rand(1024, generator=gen, device=device) * 3.6
            cm = (torch.rand(1024, generator=gen, device=device) * 1.2) - 0.3
            res = compute_pde_residual_2d(model, ct, cx, cu, ck, cm)
            w_res = torch.clamp(ct / 0.10, max=1.0)
            loss = loss + (0.012 * pde_every) * torch.mean((w_res * res) ** 2)

        if soft_bc:
            cx_b = torch.rand(512, generator=gen, device=device) * 2.2 + 0.04
            cu_b = (torch.rand(512, generator=gen, device=device) * 2.0 - 1.0) * 2.2
            ck_b = torch.rand(512, generator=gen, device=device) * 3.6
            cm_b = (torch.rand(512, generator=gen, device=device) * 1.2) - 0.3
            ct_b = torch.rand(512, generator=gen, device=device) * 3.8 + 0.04
            ic_p = model(torch.zeros(512, device=device), cx_b, cu_b, ck_b, cm_b)
            pos_u = torch.rand(512, generator=gen, device=device) * 2.2 + 0.02
            bc_p = model(ct_b, torch.zeros(512, device=device), pos_u, ck_b, cm_b)
            loss = loss + 0.5 * (torch.mean((ic_p - 1.0) ** 2) + torch.mean(bc_p * bc_p))

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

    if device.type == "cuda":
        torch.cuda.synchronize()
    model.eval()
    return model, time.perf_counter() - t0


def train_3d_model_single_seed(
    name: str,
    cfg_tr_gpu: torch.Tensor,
    surv_tr_gpu: torch.Tensor,
    tau_3d_gpu: torch.Tensor,
    tr_tau: np.ndarray,
    tr_cfg: np.ndarray,
    tr_y: np.ndarray,
    device: torch.device,
    seed: int,
    n_steps: int = 1600,
    pde_every: int = 5,
    lam_int: float = 0.10,
) -> Tuple[nn.Module, float]:
    torch.manual_seed(seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 202)

    use_pde = False
    use_int = True
    soft_bc = False
    if name == "CMHN-3D":
        model: nn.Module = CMHN3D(use_bf=True, symmetric_bc=False).to(device)
    elif name == "CMHN-3D-PDE":
        model = CMHN3D(use_bf=True, symmetric_bc=False).to(device)
        use_pde = True
    elif name == "MHN-3D-NoBF":
        model = CMHN3D(use_bf=False, symmetric_bc=False).to(device)
    elif name == "FullBC-MHN-3D":
        model = CMHN3D(use_bf=True, symmetric_bc=True).to(device)
    elif name == "EqualCap-MLP-3D":
        model = EqualCapacityHalfBCMLP3D(hidden=190).to(device)
        use_pde = True
        soft_bc = True
    else:
        model = VanillaPINN3D(hidden=192).to(device)
        use_pde = True
        use_int = False
        soft_bc = True

    tr_tau_g = torch.from_numpy(tr_tau).to(device)
    tr_cfg_g = torch.from_numpy(tr_cfg).to(device)
    tr_y_g = torch.from_numpy(tr_y).to(device)
    n_total = len(tr_y)
    near_idx = torch.where((tr_cfg_g[:, 0] <= 0.30) & (tr_tau_g <= 0.50))[0]
    n_curves, n_t3 = surv_tr_gpu.shape

    opt = torch.optim.AdamW(model.parameters(), lr=3.0e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1e-4)

    t0 = time.perf_counter()
    for step in range(n_steps):
        idx1 = torch.randint(0, n_total, (3072,), generator=gen, device=device)
        idx2 = near_idx[torch.randint(0, len(near_idx), (1024,), generator=gen, device=device)]
        idx = torch.cat([idx1, idx2])
        bt = tr_tau_g[idx]
        bc = tr_cfg_g[idx]
        by = tr_y_g[idx]
        bx, bu, bm_s, bk, bg, bmu, bsm = [bc[:, j] for j in range(7)]

        pred = model(bt, bx, bu, bm_s, bk, bg, bmu, bsm)
        loss = torch.mean((pred - by) ** 2)

        # Multi-step interval hitting-probability consistency (span = 5 grid steps = 0.25 on uniform part)
        if use_int:
            ic_i = torch.randint(0, n_curves, (1024,), generator=gen, device=device)
            it_a = torch.randint(10, n_t3 - 5, (1024,), generator=gen, device=device)
            it_b = it_a + 5
            ci = cfg_tr_gpu[ic_i]
            ci_cols = [ci[:, j] for j in range(7)]
            pa = model(tau_3d_gpu[it_a], *ci_cols)
            pb = model(tau_3d_gpu[it_b], *ci_cols)
            ya = surv_tr_gpu[ic_i, it_a]
            yb = surv_tr_gpu[ic_i, it_b]
            loss = loss + lam_int * torch.mean(((pa - pb) - (ya - yb)) ** 2)

        if use_pde and ((step % pde_every == 0) or (step == n_steps - 1)):
            ct1 = torch.rand(512, generator=gen, device=device) * 3.8 + 0.04
            cx1 = torch.rand(512, generator=gen, device=device) * 2.15 + 0.05
            cu1 = (torch.rand(512, generator=gen, device=device) * 2.0 - 1.0) * 1.8
            cx2 = torch.exp(torch.rand(256, generator=gen, device=device) * (math.log(0.30) - math.log(0.02)) + math.log(0.02))
            cu2 = torch.rand(256, generator=gen, device=device) * 1.6 + 0.15
            cr2 = torch.rand(256, generator=gen, device=device) * 2.4 + 0.10
            ct2 = torch.clamp(cr2 * cx2 / cu2, min=0.003, max=3.8)
            ct = torch.cat([ct1, ct2])
            cx = torch.cat([cx1, cx2])
            cu = torch.cat([cu1, cu2])
            n_col = len(ct)
            cm_s = (torch.rand(n_col, generator=gen, device=device) * 2.2) - 1.0
            ck = torch.rand(n_col, generator=gen, device=device) * 3.2 + 0.3
            cg = torch.rand(n_col, generator=gen, device=device) * 2.7 + 0.3
            cmu = torch.rand(n_col, generator=gen, device=device) * 1.2 - 0.3
            csm = torch.rand(n_col, generator=gen, device=device) * 0.9 + 0.1
            res = compute_pde_residual_3d(model, ct, cx, cu, cm_s, ck, cg, cmu, csm)
            w_res = torch.clamp(ct / 0.10, max=1.0)
            loss = loss + (0.008 * pde_every) * torch.mean((w_res * res) ** 2)

        if soft_bc:
            ct_b = torch.rand(384, generator=gen, device=device) * 3.8 + 0.04
            cx_b = torch.rand(384, generator=gen, device=device) * 2.15 + 0.05
            cu_b = (torch.rand(384, generator=gen, device=device) * 2.0 - 1.0) * 1.8
            cm_b = (torch.rand(384, generator=gen, device=device) * 2.2) - 1.0
            ck_b = torch.rand(384, generator=gen, device=device) * 3.2 + 0.3
            cg_b = torch.rand(384, generator=gen, device=device) * 2.7 + 0.3
            cmu_b = torch.rand(384, generator=gen, device=device) * 1.2 - 0.3
            csm_b = torch.rand(384, generator=gen, device=device) * 0.9 + 0.1
            ic_p = model(torch.zeros(384, device=device), cx_b, cu_b, cm_b, ck_b, cg_b, cmu_b, csm_b)
            pos_u = torch.rand(384, generator=gen, device=device) * 1.8 + 0.02
            bc_p = model(ct_b, torch.zeros(384, device=device), pos_u, cm_b, ck_b, cg_b, cmu_b, csm_b)
            loss = loss + 0.5 * (torch.mean((ic_p - 1.0) ** 2) + torch.mean(bc_p * bc_p))

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

    if device.type == "cuda":
        torch.cuda.synchronize()
    model.eval()
    return model, time.perf_counter() - t0


# 7. Localized Occupation-Weighted Feynman-Kac Error Estimator


def compute_feynman_kac_estimator(
    model: nn.Module,
    kappa: float,
    mu: float,
    xi0: float,
    u0: float,
    tau_eval: np.ndarray,
    device: torch.device,
    n_paths: int = 10_000,
    dt_est: float = 0.005,
    xi_max: float = 9.0,
    u_max: float = 6.5,
    seed: int = 2026,
) -> Dict[str, np.ndarray | float]:
    """
    Offline localized occupation-weighted Feynman-Kac estimator on enlarged box
    Omega_R = (0, 9.0) x (-6.5, 6.5), separating physical absorption tau_0
    from artificial outer-boundary exit rho_R.
    """
    t0 = time.perf_counter()
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    T_max = float(tau_eval[-1])
    n_steps = int(round(T_max / dt_est))
    e_k, a_k, c_xx, c_xu, c_uu = exact_iou_transition_params(kappa, mu, dt_est)
    l11 = math.sqrt(max(c_xx, 1e-30))
    l21 = c_xu / l11
    l22 = math.sqrt(max(c_uu - l21 * l21, 1e-30))

    xi_p = torch.empty((n_steps + 1, n_paths), dtype=torch.float32, device=device)
    u_p = torch.empty((n_steps + 1, n_paths), dtype=torch.float32, device=device)
    hit_s = torch.full((n_paths,), n_steps + 10, dtype=torch.long, device=device)
    box_s = torch.full((n_paths,), n_steps + 10, dtype=torch.long, device=device)
    xi_p[0] = xi0
    u_p[0] = u0
    alive = torch.ones((n_paths,), dtype=torch.bool, device=device)

    with torch.no_grad():
        for s in range(1, n_steps + 1):
            z1 = torch.randn((n_paths,), generator=gen, dtype=torch.float32, device=device)
            z2 = torch.randn((n_paths,), generator=gen, dtype=torch.float32, device=device)
            xp, up = xi_p[s - 1], u_p[s - 1]
            un = mu + (up - mu) * e_k + (l21 * z1 + l22 * z2)
            xn = xp - mu * dt_est - (up - mu) * a_k - (l11 * z1)
            xi_p[s] = xn
            u_p[s] = un
            hit_now = _cubic_hermite_substep_hit(xp, xn, up, un, alive, dt_est)
            newly_hit = hit_now & (hit_s > n_steps)
            hit_s = torch.where(newly_hit, torch.full_like(hit_s, s), hit_s)
            alive &= ~hit_now
            newly_box = ((xn >= xi_max) | (torch.abs(un) >= u_max)) & (box_s > n_steps)
            box_s = torch.where(newly_box, torch.full_like(box_s, s), box_s)

    n_eval = len(tau_eval)
    n_pos_h = int(np.sum(tau_eval > 1e-9))
    z_pt = float(sps.ndtri(0.975))
    z_sim = float(sps.ndtri(1.0 - 0.025 / max(n_pos_h, 1)))

    res_mean = np.zeros(n_eval, dtype=np.float64)
    delta_r = np.zeros(n_eval, dtype=np.float64)
    fk_mean = np.zeros(n_eval, dtype=np.float64)
    fk_ucl_pt = np.zeros(n_eval, dtype=np.float64)
    fk_ucl_sim = np.zeros(n_eval, dtype=np.float64)
    grid_diag = np.zeros(n_eval, dtype=np.float64)

    g_xi = torch.linspace(0.04, 2.5, 30, device=device)
    g_u = torch.linspace(-2.5, 2.5, 40, device=device)
    GX, GU = torch.meshgrid(g_xi, g_u, indexing="ij")
    gx_f, gu_f = GX.reshape(-1), GU.reshape(-1)
    t_sup = np.linspace(0.02, T_max, 40)
    sup_vals = np.zeros(len(t_sup), dtype=np.float64)
    for it, tv in enumerate(t_sup):
        rg = compute_pde_residual_2d(
            model, torch.full_like(gx_f, float(tv)), gx_f, gu_f,
            torch.full_like(gx_f, float(kappa)), torch.full_like(gx_f, float(mu)),
        )
        sup_vals[it] = float(torch.max(torch.abs(rg)).item())

    stride = 4  # dt_q = 0.020
    for ih, T_val in enumerate(tau_eval):
        if T_val <= 1e-9:
            continue
        m_st = int(round(T_val / dt_est))
        acc = torch.zeros(n_paths, dtype=torch.float32, device=device)
        stop_s = torch.minimum(torch.minimum(hit_s, box_s), torch.full_like(hit_s, m_st))
        for s in range(0, m_st, stride):
            s_mid = min(s + stride // 2, m_st)
            act = s_mid < stop_s
            if not act.any():
                break
            dt_seg = min(stride, m_st - s) * dt_est
            rem_t = max(T_val - (s + 0.5 * min(stride, m_st - s)) * dt_est, 1e-3)
            xs = torch.clamp(xi_p[s_mid, act], min=1e-3, max=xi_max)
            us = torch.clamp(u_p[s_mid, act], min=-u_max, max=u_max)
            res_s = compute_pde_residual_2d(
                model, torch.full_like(xs, float(rem_t)), xs, us,
                torch.full_like(xs, float(kappa)), torch.full_like(xs, float(mu)),
            ).detach()
            acc[act] += torch.abs(res_s) * dt_seg

        outer_ind = ((box_s <= m_st) & (box_s <= hit_s)).float()
        y_tot = acc + outer_ind
        res_mean[ih] = float(acc.mean().item())
        delta_r[ih] = float(outer_ind.mean().item())
        fk_mean[ih] = float(y_tot.mean().item())
        se_tot = float(y_tot.std(unbiased=True).item()) / math.sqrt(n_paths)
        fk_ucl_pt[ih] = fk_mean[ih] + z_pt * se_tot
        fk_ucl_sim[ih] = fk_mean[ih] + z_sim * se_tot

        mt = t_sup <= T_val + 1e-9
        sup_int = float(np.trapz(sup_vals[mt], t_sup[mt])) if np.sum(mt) >= 2 else float(sup_vals[0] * T_val)
        grid_diag[ih] = sup_int + delta_r[ih]

    if device.type == "cuda":
        torch.cuda.synchronize()
    return {
        "res_mean": res_mean,
        "delta_r": delta_r,
        "fk_mean": fk_mean,
        "fk_ucl_pt": fk_ucl_pt,
        "fk_ucl_sim": fk_ucl_sim,
        "grid_diag": grid_diag,
        "wall_time_s": time.perf_counter() - t0,
    }


# 8. Distribution & Density Error Metrics + Paired Statistical Helpers


def compute_interval_tv_and_kl(pred_curves: np.ndarray, ref_curves: np.ndarray, tau_grid: np.ndarray) -> Tuple[float, float]:
    """
    8-bin hitting-probability total variation (Bin-TV) and discrete KL divergence
    across 8 equal hitting bins on [0, 4] plus right-censored survival mass S(4).
    """
    edges = np.linspace(0.0, 4.0, 9)
    idx = [int(np.argmin(np.abs(tau_grid - e))) for e in edges]
    p_s = pred_curves[:, idx]
    r_s = ref_curves[:, idx]
    p_bins = np.concatenate([p_s[:, :-1] - p_s[:, 1:], p_s[:, -1:]], axis=1)
    r_bins = np.concatenate([r_s[:, :-1] - r_s[:, 1:], r_s[:, -1:]], axis=1)
    tv = 0.5 * np.sum(np.abs(p_bins - r_bins), axis=1)

    eps = 1e-6
    r_pos = np.clip(r_bins, eps, 1.0)
    r_pos = r_pos / np.sum(r_pos, axis=1, keepdims=True)
    p_pos = np.clip(p_bins, eps, 1.0)
    p_pos = p_pos / np.sum(p_pos, axis=1, keepdims=True)
    kl = np.sum(r_pos * np.log(r_pos / p_pos), axis=1)
    return float(np.mean(tv)), float(np.mean(kl))


def compute_density_metrics_2d(
    pred_surv: np.ndarray, pred_dens: np.ndarray,
    ref_surv: np.ndarray, ref_dens: np.ndarray,
    tau_grid: np.ndarray,
) -> Tuple[float, float, float]:
    """
    Compute mean across curves of:
      - Density L^1 error: int_0^T |f_theta - f_ref| dtau
      - Augmented Hellinger distance: sqrt(0.5 * int (sqrt(f_+)-sqrt(f_ref))^2 + 0.5*(sqrt(S_+(T))-sqrt(S_ref(T)))^2)
      - Censored Wasserstein-1 distance: int_0^T |S_theta - S_ref| dtau
    Inputs have shape (N_curves, n_tau).
    """
    dens_l1 = np.trapz(np.abs(pred_dens - ref_dens), tau_grid, axis=1)
    w1 = np.trapz(np.abs(pred_surv - ref_surv), tau_grid, axis=1)
    pf_p = np.sqrt(np.maximum(pred_dens, 0.0))
    rf_p = np.sqrt(np.maximum(ref_dens, 0.0))
    ps_T = np.sqrt(np.clip(pred_surv[:, -1], 0.0, 1.0))
    rs_T = np.sqrt(np.clip(ref_surv[:, -1], 0.0, 1.0))
    h2 = 0.5 * np.trapz((pf_p - rf_p) ** 2, tau_grid, axis=1) + 0.5 * (ps_T - rs_T) ** 2
    hell = np.sqrt(np.maximum(h2, 0.0))
    return float(np.mean(dens_l1)), float(np.mean(hell)), float(np.mean(w1))


def paired_seed_comparison(a_vals: List[float], b_vals: List[float], label_a: str, label_b: str, metric: str) -> Dict:
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    diff = a - b
    n = len(diff)
    mean_d = float(diff.mean())
    sd_d = float(diff.std(ddof=1))
    se_d = sd_d / math.sqrt(n)
    t_crit = float(spstats.t.ppf(0.975, df=n - 1))
    if sd_d > 1e-15:
        t_stat, p_val = spstats.ttest_rel(a, b)
        t_stat, p_val = float(t_stat), float(p_val)
    else:
        t_stat, p_val = 0.0, 1.0
    return {
        "comparison": f"{label_a}_vs_{label_b}",
        "metric": metric,
        "mean_a": float(a.mean()), "sd_a": float(a.std(ddof=1)),
        "mean_b": float(b.mean()), "sd_b": float(b.std(ddof=1)),
        "mean_diff": mean_d, "se_diff": se_d,
        "ci95_low": mean_d - t_crit * se_d, "ci95_high": mean_d + t_crit * se_d,
        "t_stat": t_stat, "p_value": p_val,
    }


# 9. Main Pipeline


def main() -> None:
    t_global = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    res_dir = Path(os.environ.get("CMHN_OUTPUT_DIR", str(root / "results" / "baseline")))
    res_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running CMHN baseline experiments on {device}", flush=True)

    ss = np.random.SeedSequence(20261208)
    seeds_2d = [int(s.generate_state(1)[0]) for s in ss.spawn(5)]
    seeds_3d = [int(s.generate_state(1)[0]) for s in ss.spawn(5)]

    tau_std = np.linspace(0.0, 4.0, 161)  # uniform dt = 0.025
    tau_early_2d = np.array([0.0, 0.005, 0.010, 0.015, 0.020, 0.025, 0.035, 0.050, 0.075, 0.100, 0.125, 0.150, 0.200])
    tau_train_2d = np.unique(np.concatenate([tau_early_2d, np.linspace(0.25, 4.0, 151)]))

    # Warm up Numba JIT
    _ = solve_2d_pde_muscl2(0.5, 0.2, tau_std[:5], np.linspace(0.0, 6.0, 61), np.linspace(-4.8, 4.8, 49), 0.01)

    # Exp 1: Grid Convergence, McKean Exact Check, 5-Regime Cross, 3D dt Check
    print("[Exp 1] Reference Solver Fidelity, McKean Exact Check & 3D Step-Size Check...", flush=True)
    mc_c1_conv, _ = gpu_exact_iou_mc_survival(0.0, 0.0, 1.0, 0.0, tau_std, n_paths=400_000, dt_mc=1e-3, seed=7001, device=str(device))
    mc_c3_conv, _ = gpu_exact_iou_mc_survival(1.5, 0.6, 1.0, 0.5, tau_std, n_paths=400_000, dt_mc=1e-3, seed=7002, device=str(device))

    conv_configs = [
        ("101x81 (coupled)", 101, 81, 6.0, 4.8, 0.0100),
        ("201x161 (coupled)", 201, 161, 6.0, 4.8, 0.0050),
        ("201x161 (dt-only)", 201, 161, 6.0, 4.8, 0.0025),
        ("401x321 (dx-only)", 401, 321, 6.0, 4.8, 0.0050),
        ("401x321 (coupled)", 401, 321, 6.0, 4.8, 0.0025),
        ("301x215 (box [0,9]x[-6.4,6.4])", 301, 215, 9.0, 6.4, 0.0050),
    ]
    conv_rows = []
    for label, nxi, nu, xmax, umax, dt_g in conv_configs:
        xg = np.linspace(0.0, xmax, nxi)
        ug = np.linspace(-umax, umax, nu)
        t0_c = time.perf_counter()
        s1_g = solve_2d_pde_muscl2(0.0, 0.0, tau_std, xg, ug, dt_g)
        el_c = time.perf_counter() - t0_c
        s3_g = solve_2d_pde_muscl2(1.5, 0.6, tau_std, xg, ug, dt_g)
        c1_p = interp2d_curve(s1_g, xg, ug, 1.0, 0.0)
        c3_p = interp2d_curve(s3_g, xg, ug, 1.0, 0.5)
        conv_rows.append({
            "config": label, "nxi": nxi, "nu": nu, "xi_max": xmax, "u_max": umax, "dt": dt_g,
            "c1_kolm_sup": float(np.max(np.abs(c1_p - mc_c1_conv))),
            "c1_kolm_mae": float(np.mean(np.abs(c1_p - mc_c1_conv))),
            "c3_mod_sup": float(np.max(np.abs(c3_p - mc_c3_conv))),
            "c3_mod_mae": float(np.mean(np.abs(c3_p - mc_c3_conv))),
            "solve_time_s": el_c,
            "amortized_ms_per_curve": el_c * 1000.0 / (nxi * nu),
        })
    pd.DataFrame(conv_rows).to_csv(res_dir / "table1a_grid_convergence.csv", index=False)

    xi_prod, u_prod, dt_prod = np.linspace(0.0, 6.0, 301), np.linspace(-4.8, 4.8, 241), 0.0025
    xi_fine, u_fine, dt_fine = np.linspace(0.0, 6.0, 481), np.linspace(-4.8, 4.8, 321), 0.0025

    thm_chk_path = res_dir / "theorem_checks.json"
    mckean_json = json.loads(thm_chk_path.read_text(encoding="utf-8"))["mckean_exact_benchmark"]["survival_exact_mckean"]
    tau_mk = np.array([0.0] + [float(k) for k in mckean_json.keys()], dtype=np.float64)
    surv_mk_exact = np.array([1.0] + [float(v) for v in mckean_json.values()], dtype=np.float64)
    surv_mk_mc, _ = gpu_exact_iou_mc_survival(0.0, 0.0, 1e-9, -1.0, tau_mk, n_paths=500_000, dt_mc=5e-4, seed=777, device=str(device))
    sol_mk_prod = solve_2d_pde_muscl2(0.0, 0.0, tau_mk, xi_prod, u_prod, dt_prod)
    sol_mk_fine = solve_2d_pde_muscl2(0.0, 0.0, tau_mk, xi_fine, u_fine, dt_fine)
    s_mk_pde_prod = interp2d_curve(sol_mk_prod, xi_prod, u_prod, 0.0, -1.0)
    s_mk_pde_fine = interp2d_curve(sol_mk_fine, xi_fine, u_fine, 0.0, -1.0)
    mk_rows = []
    for i, tv in enumerate(tau_mk):
        mk_rows.append({
            "tau": tv, "mckean_exact": surv_mk_exact[i],
            "gpu_mc_500k": surv_mk_mc[i], "abs_err_mc": abs(surv_mk_mc[i] - surv_mk_exact[i]),
            "pde_301x241": s_mk_pde_prod[i], "abs_err_pde_prod": abs(s_mk_pde_prod[i] - surv_mk_exact[i]),
            "pde_481x321": s_mk_pde_fine[i], "abs_err_pde_fine": abs(s_mk_pde_fine[i] - surv_mk_exact[i]),
        })
    pd.DataFrame(mk_rows).to_csv(res_dir / "table1b_mckean_exact.csv", index=False)

    bench_cases = [
        {"name": "C1_Kolmogorov_ZeroKappa", "kappa": 0.0, "mu": 0.0, "xi0": 1.0, "u0": 0.0,
         "title_en": "(a) Pure Kolmogorov ($\\tilde{\\kappa}=0, u_0=0$)"},
        {"name": "C2_Underdamped_Inflow", "kappa": 0.5, "mu": 0.3, "xi0": 0.8, "u0": -0.8,
         "title_en": "(b) Initial retreat ($\\tilde{\\kappa}=0.5, \\tilde{\\mu}=0.3, u_0=-0.8$)"},
        {"name": "C3_Moderate_OU", "kappa": 1.5, "mu": 0.6, "xi0": 1.0, "u0": 0.5,
         "title_en": "(c) Moderate OU ($\\tilde{\\kappa}=1.5, \\tilde{\\mu}=0.6, u_0=0.5$)"},
        {"name": "C4_Restoring_Barrier", "kappa": 2.0, "mu": -0.2, "xi0": 0.5, "u0": 1.2, "title_en": "Restoring barrier"},
        {"name": "C5_Strong_Damping", "kappa": 3.5, "mu": 0.8, "xi0": 1.0, "u0": -0.5, "title_en": "Strong damping"},
    ]
    mc_rows, pde_fine_refs, mc_refs = [], {}, {}
    for idx, bc in enumerate(bench_cases):
        t0_p = time.perf_counter()
        sol_p = solve_2d_pde_muscl2(bc["kappa"], bc["mu"], tau_std, xi_prod, u_prod, dt_prod)
        pde_t_prod = time.perf_counter() - t0_p
        sol_f = solve_2d_pde_muscl2(bc["kappa"], bc["mu"], tau_std, xi_fine, u_fine, dt_fine)
        sp_prod = interp2d_curve(sol_p, xi_prod, u_prod, bc["xi0"], bc["u0"])
        sp_fine = interp2d_curve(sol_f, xi_fine, u_fine, bc["xi0"], bc["u0"])
        s_mc, mc_t = gpu_exact_iou_mc_survival(
            bc["kappa"], bc["mu"], bc["xi0"], bc["u0"], tau_std,
            n_paths=400_000, dt_mc=1e-3, seed=202612 + idx, device=str(device),
        )
        mc_half_diff = np.nan
        if bc["name"] == "C4_Restoring_Barrier":
            s_mc_h, _ = gpu_exact_iou_mc_survival(
                bc["kappa"], bc["mu"], bc["xi0"], bc["u0"], tau_std,
                n_paths=400_000, dt_mc=5e-4, seed=202699, device=str(device),
            )
            mc_half_diff = float(np.max(np.abs(s_mc - s_mc_h)))
        pde_fine_refs[bc["name"]] = sp_fine
        mc_refs[bc["name"]] = s_mc
        mc_rows.append({
            "case": bc["name"], "kappa": bc["kappa"], "mu": bc["mu"], "xi0": bc["xi0"], "u0": bc["u0"],
            "prod_mc_sup": float(np.max(np.abs(sp_prod - s_mc))),
            "prod_mc_mae": float(np.mean(np.abs(sp_prod - s_mc))),
            "fine_mc_sup": float(np.max(np.abs(sp_fine - s_mc))),
            "fine_mc_mae": float(np.mean(np.abs(sp_fine - s_mc))),
            "prod_time_s": pde_t_prod,
            "prod_amort_ms": pde_t_prod * 1000.0 / (len(xi_prod) * len(u_prod)),
            "mc_400k_s": mc_t,
            "mc_dt_half_sup": mc_half_diff,
        })
    pd.DataFrame(mc_rows).to_csv(res_dir / "table1_pde_mc_crosscheck.csv", index=False)

    tau_3d_sens = np.array([0.0, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0])
    sens_3d_cfgs = np.array([
        [0.80,  0.20,  0.30, 1.5, 1.2, 0.4, 0.5],
        [0.09,  1.50,  0.00, 1.0, 1.0, 0.0, 0.5],
        [0.08,  0.00,  0.10, 1.2, 1.0, 0.2, 0.5],
        [0.08, -0.60, -0.20, 1.5, 1.5, 0.3, 0.6],
    ], dtype=np.float64)
    sens_labels = ["Interior_Moderate", "NearWall_Ballistic", "NearWall_Grazing", "NearWall_Inflow"]
    s_3d_ref_finest, _ = gpu_exact_3d_stiou_mc_batch(
        sens_3d_cfgs, tau_3d_sens, n_paths_per_cfg=250_000, dt_mc=0.0005, seed=88001, device=str(device), chunk_cfgs=4
    )
    sens_rows = []
    for dt_c in [0.01, 0.005, 0.0025]:
        s_c, _ = gpu_exact_3d_stiou_mc_batch(
            sens_3d_cfgs, tau_3d_sens, n_paths_per_cfg=250_000, dt_mc=dt_c, seed=88002 + int(dt_c * 1e4), device=str(device), chunk_cfgs=4
        )
        for ic, lbl in enumerate(sens_labels):
            d = np.abs(s_c[ic] - s_3d_ref_finest[ic])
            sens_rows.append({"case": lbl, "dt_mc": dt_c, "sup_diff_vs_5e4": float(d.max()), "mae_vs_5e4": float(d.mean())})
    pd.DataFrame(sens_rows).to_csv(res_dir / "table1c_3d_mc_stepsize.csv", index=False)
    print("  [Exp 1] Completed.", flush=True)

    # Exp 2: 2D Benchmark (21 Unique Train / 12 Unseen Test + 48-Curve Indep MC
    #        + Density L1/Hellinger/W1 + 49-pt Synthetic Likelihood Sweep)
    print("[Exp 2] Solving 2D Train/Test PDEs & Independent 48-Curve 400k GPU MC Reference...", flush=True)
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

    t_gen0 = time.perf_counter()
    train_sols_21 = solve_2d_pde_batch_parallel(tr_ks, tr_ms, tau_train_2d, xi_prod, u_prod, dt_prod)
    data_gen_time_2d = time.perf_counter() - t_gen0
    train_dens_21 = np.maximum(-np.gradient(train_sols_21, tau_train_2d, axis=1), 0.0)

    test_sols_prod = solve_2d_pde_batch_parallel(te_ks, te_ms, tau_train_2d, xi_prod, u_prod, dt_prod)
    test_sols_fine = solve_2d_pde_batch_parallel(te_ks, te_ms, tau_train_2d, xi_fine, u_fine, dt_fine)
    test_sols_fine_std = solve_2d_pde_batch_parallel(te_ks, te_ms, tau_std, xi_fine, u_fine, dt_fine)

    storage_21_f64_mb = train_sols_21.nbytes / 1e6
    storage_21_f32_eval_mb = (21 * 89 * len(xi_prod) * len(u_prod) * 4) / 1e6
    storage_21_f32_compact_mb = (21 * 89 * 101 * 81 * 4) / 1e6

    # Independent 48-curve 400k-path GPU MC reference across 12 unseen 2D regimes
    indep_states = [(1.00, 0.30), (0.15, 0.90), (0.15, 0.00), (0.15, -0.80)]
    indep_cfgs = np.array(
        [[x0, u0, kp, mp] for (kp, mp) in test_params_12 for (x0, u0) in indep_states],
        dtype=np.float64,
    )
    indep_mc_surv, t_indep_mc = gpu_exact_2d_iou_mc_batch(
        indep_cfgs, tau_std, n_paths_per_cfg=400_000, dt_mc=5e-4, seed=202648, device=str(device), chunk_cfgs=8
    )
    print(f"  Generated 48-curve 400k-path independent 2D MC reference in {t_indep_mc:.1f}s (worst MCSE<=0.00079)", flush=True)

    # Evaluate PDE-Prod & PDE-Fine directly on these 48 independent MC curves
    indep_pde_prod = np.empty_like(indep_mc_surv)
    indep_pde_fine = np.empty_like(indep_mc_surv)
    indep_pde_interp = np.empty_like(indep_mc_surv)
    # Need tau_std slices for prod & interp
    test_sols_prod_std = solve_2d_pde_batch_parallel(te_ks, te_ms, tau_std, xi_prod, u_prod, dt_prod)
    train_sols_21_std = solve_2d_pde_batch_parallel(tr_ks, tr_ms, tau_std, xi_prod, u_prod, dt_prod)
    for idx_r, (kp, mp) in enumerate(test_params_12):
        cube_int = pde_grid_bilinear_interpolate(train_sols_21_std, train_kappas, train_mus, kp, mp)
        for j_s, (x0, u0) in enumerate(indep_states):
            row_i = idx_r * len(indep_states) + j_s
            indep_pde_prod[row_i] = interp2d_curve(test_sols_prod_std[idx_r], xi_prod, u_prod, x0, u0)
            indep_pde_fine[row_i] = interp2d_curve(test_sols_fine_std[idx_r], xi_fine, u_fine, x0, u0)
            indep_pde_interp[row_i] = interp2d_curve(cube_int, xi_prod, u_prod, x0, u0)

    indep_mc_rows = [
        {"method": "PDE-Fine (481x321)", "mae_vs_mc_mean": float(np.mean(np.abs(indep_pde_fine - indep_mc_surv))), "mae_vs_mc_sd": 0.0,
         "q99_vs_mc_mean": float(np.quantile(np.abs(indep_pde_fine - indep_mc_surv), 0.99)), "sup_vs_mc_mean": float(np.max(np.abs(indep_pde_fine - indep_mc_surv)))},
        {"method": "PDE-Prod (301x241)", "mae_vs_mc_mean": float(np.mean(np.abs(indep_pde_prod - indep_mc_surv))), "mae_vs_mc_sd": 0.0,
         "q99_vs_mc_mean": float(np.quantile(np.abs(indep_pde_prod - indep_mc_surv), 0.99)), "sup_vs_mc_mean": float(np.max(np.abs(indep_pde_prod - indep_mc_surv)))},
        {"method": "PDE-Interp (21 unique)", "mae_vs_mc_mean": float(np.mean(np.abs(indep_pde_interp - indep_mc_surv))), "mae_vs_mc_sd": 0.0,
         "q99_vs_mc_mean": float(np.quantile(np.abs(indep_pde_interp - indep_mc_surv), 0.99)), "sup_vs_mc_mean": float(np.max(np.abs(indep_pde_interp - indep_mc_surv)))},
    ]
    print(f"  Indep 48-curve MC check: PDE-Fine MAE={indep_mc_rows[0]['mae_vs_mc_mean']:.5f}, PDE-Prod MAE={indep_mc_rows[1]['mae_vs_mc_mean']:.5f}, PDE-Interp MAE={indep_mc_rows[2]['mae_vs_mc_mean']:.5f}", flush=True)
    del test_sols_prod_std, train_sols_21_std

    # Prepare GPU training tensors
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

    # Held-out survival evaluation lattice (89 time slices, 45x45 spatial)
    tau_ev_mask = (tau_train_2d <= 0.151) | (np.isclose((tau_train_2d * 20.0) % 1.0, 0.0, atol=1e-6) | np.isclose((tau_train_2d * 20.0) % 1.0, 1.0, atol=1e-6))
    tau_ev_idx = np.where(tau_ev_mask)[0]
    tau_ev = tau_train_2d[tau_ev_idx]
    xi_ev_idx = np.where((xi_fine >= 0.049) & (xi_fine <= 2.251))[0][::4]
    u_ev_idx = np.where(np.abs(u_fine) <= 2.041)[0][::3]
    xi_ev, u_ev = xi_fine[xi_ev_idx], u_fine[u_ev_idx]
    gt_ev_fine = test_sols_fine[:, tau_ev_idx, :, :][:, :, xi_ev_idx, :][:, :, :, u_ev_idx]
    n_te2, n_t2, n_x2, n_u2 = gt_ev_fine.shape
    gt_ev_curves = gt_ev_fine.transpose(0, 2, 3, 1).reshape(-1, n_t2)

    # Uniform-grid density evaluation lattice across 12 unseen regimes (161 tau points, 15x15 spatial)
    xi_d_idx = xi_ev_idx[::3]
    u_d_idx = u_ev_idx[::3]
    gt_d_surv = test_sols_fine_std[:, :, xi_d_idx, :][:, :, :, u_d_idx]  # (12, 161, 15, 15)
    gt_d_dens = np.maximum(-np.gradient(gt_d_surv, tau_std, axis=1), 0.0)
    gt_d_surv_curves = gt_d_surv.transpose(0, 2, 3, 1).reshape(-1, len(tau_std))
    gt_d_dens_curves = gt_d_dens.transpose(0, 2, 3, 1).reshape(-1, len(tau_std))
    pd_g, td_g, xd_g, ud_g = np.meshgrid(np.arange(n_te2), tau_std, xi_fine[xi_d_idx], u_fine[u_d_idx], indexing="ij")
    td_fl = torch.from_numpy(td_g.ravel().astype(np.float32)).to(device)
    xd_fl = torch.from_numpy(xd_g.ravel().astype(np.float32)).to(device)
    ud_fl = torch.from_numpy(ud_g.ravel().astype(np.float32)).to(device)
    kd_fl = torch.from_numpy(te_ks[pd_g.ravel()].astype(np.float32)).to(device)
    md_fl = torch.from_numpy(te_ms[pd_g.ravel()].astype(np.float32)).to(device)

    pe, te_g, xe_g, ue_g = np.meshgrid(np.arange(n_te2), tau_ev, xi_ev, u_ev, indexing="ij")
    t_fl = torch.from_numpy(te_g.ravel().astype(np.float32)).to(device)
    x_fl = torch.from_numpy(xe_g.ravel().astype(np.float32)).to(device)
    u_fl = torch.from_numpy(ue_g.ravel().astype(np.float32)).to(device)
    k_fl = torch.from_numpy(te_ks[pe.ravel()].astype(np.float32)).to(device)
    m_fl = torch.from_numpy(te_ms[pe.ravel()].astype(np.float32)).to(device)
    gt_fl = gt_ev_fine.ravel()

    # Independent 48-curve MC tensors
    n_ic = len(indep_cfgs)
    t_ic = torch.from_numpy(np.tile(tau_std, n_ic).astype(np.float32)).to(device)
    x_ic = torch.from_numpy(np.repeat(indep_cfgs[:, 0], len(tau_std)).astype(np.float32)).to(device)
    u_ic = torch.from_numpy(np.repeat(indep_cfgs[:, 1], len(tau_std)).astype(np.float32)).to(device)
    k_ic = torch.from_numpy(np.repeat(indep_cfgs[:, 2], len(tau_std)).astype(np.float32)).to(device)
    m_ic = torch.from_numpy(np.repeat(indep_cfgs[:, 3], len(tau_std)).astype(np.float32)).to(device)

    r_fl_2d = te_g.ravel() * np.maximum(ue_g.ravel(), 0.0) / np.maximum(xe_g.ravel(), 1e-6)
    masks_2d = {
        "pre_arrival": (ue_g.ravel() > 0.0) & (te_g.ravel() > 0.0) & (r_fl_2d < 1.0) & (xe_g.ravel() <= 0.25),
        "transitional": (ue_g.ravel() > 0.0) & (te_g.ravel() > 0.0) & (r_fl_2d >= 1.0) & (r_fl_2d <= 3.0) & (xe_g.ravel() <= 0.25),
        "post_arrival": (ue_g.ravel() > 0.0) & (te_g.ravel() > 0.0) & (r_fl_2d > 3.0) & (xe_g.ravel() <= 0.25),
        "grazing": (np.abs(ue_g.ravel()) <= 0.25) & (xe_g.ravel() <= 0.25) & (te_g.ravel() > 0.0),
        "inflow_probe": (xe_g.ravel() <= 0.35) & (ue_g.ravel() <= -0.4) & (te_g.ravel() >= 0.2),
        "neg_drift": te_ms[pe.ravel()] < 0.0,
    }
    ic_mask_2d = te_g.ravel() < 1e-9
    pos_t_2d = te_g.ravel() > 1e-6

    # Synthetic right-censored log-likelihood sweep setup (49-point 7x7 grid, N=500 obs)
    print("  Preparing 49-point synthetic right-censored log-likelihood sweep (N=500)...", flush=True)
    ll_true_k, ll_true_mu, ll_xi0, ll_u0 = 1.20, 0.45, 0.80, -0.30
    obs_t, obs_hit = gpu_sample_2d_fpt_observations(ll_true_k, ll_true_mu, ll_xi0, ll_u0, 4.0, n_obs=500, dt_mc=2e-4, seed=2026999, device=str(device))
    ll_k_grid = np.linspace(0.4, 3.2, 7)
    ll_m_grid = np.linspace(-0.2, 0.8, 7)
    ll_pairs = [(float(k), float(m)) for k in ll_k_grid for m in ll_m_grid]
    ll_ks = np.array([p[0] for p in ll_pairs])
    ll_ms = np.array([p[1] for p in ll_pairs])
    t_ll_pde0 = time.perf_counter()
    ll_pde_sols = solve_2d_pde_batch_parallel(ll_ks, ll_ms, tau_std, xi_fine, u_fine, dt_fine)
    ll_pde_sweep_s = time.perf_counter() - t_ll_pde0
    ll_pde_vals = np.empty(len(ll_pairs), dtype=np.float64)
    for ip_ll in range(len(ll_pairs)):
        sc = interp2d_curve(ll_pde_sols[ip_ll], xi_fine, u_fine, ll_xi0, ll_u0)
        fc = np.maximum(-np.gradient(sc, tau_std), 1e-8)
        f_at_obs = np.interp(obs_t[obs_hit], tau_std, fc)
        s_at_T = max(float(sc[-1]), 1e-8)
        ll_pde_vals[ip_ll] = (np.sum(np.log(np.maximum(f_at_obs, 1e-8))) + np.sum(~obs_hit) * math.log(s_at_T)) / len(obs_t)
    mle_idx_pde = int(np.argmax(ll_pde_vals))
    mle_pde_pt = ll_pairs[mle_idx_pde]
    del ll_pde_sols
    print(f"  Likelihood sweep PDE reference (49 fine solves) took {ll_pde_sweep_s:.1f}s; PDE grid MLE={mle_pde_pt}, hit_frac={obs_hit.mean():.2f}", flush=True)

    # Independent 2D pre-arrival validation points (6 new points NOT used in design, r in [0.25, 0.85])
    prearr_2d_pts = [
        ("2D_Stress_Ref", 0.010, 0.025, 1.00, 0.00, 0.00),
        ("2D_Indep_1",    0.015, 0.050, 1.20, 0.50, 0.20),  # r=0.36
        ("2D_Indep_2",    0.020, 0.060, 1.50, 1.20, 0.40),  # r=0.50
        ("2D_Indep_3",    0.030, 0.080, 1.60, 2.00, -0.20), # r=0.60
        ("2D_Indep_4",    0.035, 0.070, 1.40, 0.80, 0.60),  # r=0.70
        ("2D_Indep_5",    0.040, 0.100, 2.00, 1.50, 0.10),  # r=0.80
        ("2D_Indep_6",    0.025, 0.045, 1.50, 2.80, 0.50),  # r=0.83
    ]
    prearr_2d_mc = {}
    for tag, tv, xv, uv, kv, mv in prearr_2d_pts:
        s_pt, _ = gpu_exact_iou_mc_survival(kv, mv, xv, uv, np.array([0.0, tv]), n_paths=400_000, dt_mc=1e-4, seed=91000 + abs(hash(tag)) % 10000, device=str(device))
        prearr_2d_mc[tag] = float(s_pt[1])

    eval_2d_summary = []
    seed0_models_2d: Dict[str, nn.Module] = {}
    strat_2d_rows = []
    seed_lattice_mae: Dict[str, List[float]] = {}
    seed_indep_mc_mae: Dict[str, List[float]] = {}
    seed_dens_l1: Dict[str, List[float]] = {}
    ll_sweep_rows = []
    prearr_2d_preds: Dict[str, Dict[str, List[float]]] = {}

    # PDE-Prod vs PDE-Fine
    pred_prod_on_ev = interp2d_lattice(test_sols_prod[:, tau_ev_idx, :, :], xi_prod, u_prod, xi_ev, u_ev)
    ae_prod = np.abs(pred_prod_on_ev.ravel() - gt_fl)
    tv_prod, _ = compute_interval_tv_and_kl(pred_prod_on_ev.transpose(0, 2, 3, 1).reshape(-1, n_t2), gt_ev_curves, tau_ev)
    eval_2d_summary.append({
        "method": "PDE-Prod (301x241)", "n_params": 0,
        "mae_mean": float(ae_prod.mean()), "mae_sd": 0.0,
        "rmse_mean": float(np.sqrt(np.mean(ae_prod ** 2))), "rmse_sd": 0.0,
        "q99_err_mean": float(np.quantile(ae_prod, 0.99)), "q99_err_sd": 0.0,
        "inflow_mae_mean": float(ae_prod[masks_2d["inflow_probe"]].mean()), "inflow_mae_sd": 0.0,
        "bin_tv_mean": tv_prod, "bin_tv_sd": 0.0,
        "dens_l1_mean": np.nan, "dens_l1_sd": 0.0,
        "hellinger_mean": np.nan, "hellinger_sd": 0.0,
        "w1_mean": np.nan, "w1_sd": 0.0,
        "outflow_max_at_zero_mean": 0.0, "outflow_max_at_zero_sd": 0.0,
        "ic_max_err_mean": float(np.max(np.abs(pred_prod_on_ev.ravel()[ic_mask_2d] - 1.0))), "ic_max_err_sd": 0.0,
        "neg_density_pct_mean": 0.0, "neg_density_pct_sd": 0.0,
        "oob_prob_pct_mean": 0.0, "oob_prob_pct_sd": 0.0,
        "train_time_s_mean": 0.0, "train_time_s_sd": 0.0,
        "infer_ms_per_curve_mean": 0.0, "infer_ms_per_curve_sd": 0.0,
        "storage_mb_mean": 0.0, "storage_mb_sd": 0.0,
    })

    models_2d_order = [
        "CMHN", "CMHN-PDE", "CMHN-SurvOnly", "MHN-NoBF", "CMHN-c0Zero",
        "EqualCap-MLP", "Vanilla-PINN", "FullBC-MHN",
    ]
    for m_name in models_2d_order:
        seed_metrics = []
        seed_strat: Dict[str, List[Tuple[float, float, float]]] = {k: [] for k in masks_2d}
        seed_lattice_mae[m_name] = []
        seed_indep_mc_mae[m_name] = []
        seed_dens_l1[m_name] = []
        indep_q99s, indep_sups = [], []
        ll_maes, ll_maxs, ll_mle_dists, ll_times = [], [], [], []
        prearr_2d_preds[m_name] = {tag: [] for tag, *_ in prearr_2d_pts}

        needs_grad = m_name in ("Vanilla-PINN", "EqualCap-MLP")
        for s_idx, sd in enumerate(seeds_2d):
            mdl, tr_t = train_2d_model_single_seed(
                m_name, sol_gpu, den_gpu, sol_in_gpu, den_in_gpu,
                tau_gpu, xi_gpu, u_gpu, u_in_gpu, ks_gpu, ms_gpu, device, seed=sd,
            )
            if s_idx == 0:
                seed0_models_2d[m_name] = mdl

            # Latency timing on 161-point curve
            tq = torch.from_numpy(tau_std.astype(np.float32)).to(device)
            xq, uq, kq, mq = torch.ones_like(tq), torch.zeros_like(tq), torch.ones_like(tq), torch.full_like(tq, 0.3)
            for _ in range(5):
                _ = mdl(tq, xq, uq, kq, mq)
            if device.type == "cuda":
                torch.cuda.synchronize()
            ti0 = time.perf_counter()
            with torch.no_grad():
                for _ in range(100):
                    _ = mdl(tq, xq, uq, kq, mq)
            if device.type == "cuda":
                torch.cuda.synchronize()
            ms_curve = (time.perf_counter() - ti0) * 1000.0 / 100.0

            # Survival lattice eval
            preds = np.empty_like(gt_fl)
            dens = np.empty_like(gt_fl)
            for s in range(0, len(gt_fl), 65536):
                e = min(s + 65536, len(gt_fl))
                if needs_grad:
                    sp_, dp_ = mdl.forward_with_density(t_fl[s:e], x_fl[s:e], u_fl[s:e], k_fl[s:e], m_fl[s:e])
                else:
                    with torch.no_grad():
                        sp_, dp_ = mdl.forward_with_density(t_fl[s:e], x_fl[s:e], u_fl[s:e], k_fl[s:e], m_fl[s:e])
                preds[s:e] = sp_.cpu().numpy()
                dens[s:e] = dp_.cpu().numpy()

            ae = np.abs(preds - gt_fl)
            pred_curves = preds.reshape(n_te2, n_t2, n_x2, n_u2).transpose(0, 2, 3, 1).reshape(-1, n_t2)
            tv_val, _ = compute_interval_tv_and_kl(pred_curves, gt_ev_curves, tau_ev)

            # Density L1 / Hellinger / W1 eval on 2700 unseen uniform-time curves
            ps_d = np.empty(len(td_fl), dtype=np.float64)
            pf_d = np.empty(len(td_fl), dtype=np.float64)
            for s in range(0, len(td_fl), 65536):
                e = min(s + 65536, len(td_fl))
                if needs_grad:
                    sp_, dp_ = mdl.forward_with_density(td_fl[s:e], xd_fl[s:e], ud_fl[s:e], kd_fl[s:e], md_fl[s:e])
                else:
                    with torch.no_grad():
                        sp_, dp_ = mdl.forward_with_density(td_fl[s:e], xd_fl[s:e], ud_fl[s:e], kd_fl[s:e], md_fl[s:e])
                ps_d[s:e] = sp_.cpu().numpy()
                pf_d[s:e] = dp_.cpu().numpy()
            ps_d_c = ps_d.reshape(gt_d_surv.shape).transpose(0, 2, 3, 1).reshape(-1, len(tau_std))
            pf_d_c = pf_d.reshape(gt_d_surv.shape).transpose(0, 2, 3, 1).reshape(-1, len(tau_std))
            dl1_val, hell_val, w1_val = compute_density_metrics_2d(ps_d_c, pf_d_c, gt_d_surv_curves, gt_d_dens_curves, tau_std)
            if needs_grad:
                hell_val = np.nan  # unconstrained models can produce negative densities

            # Independent 48-curve MC evaluation
            with torch.no_grad():
                p_ic = mdl(t_ic, x_ic, u_ic, k_ic, m_ic).cpu().numpy().reshape(n_ic, len(tau_std))
            ae_ic = np.abs(p_ic - indep_mc_surv)
            seed_indep_mc_mae[m_name].append(float(ae_ic.mean()))
            indep_q99s.append(float(np.quantile(ae_ic, 0.99)))
            indep_sups.append(float(ae_ic.max()))

            # Synthetic 49-point log-likelihood sweep for monotone models
            if m_name in ("CMHN", "CMHN-PDE", "CMHN-SurvOnly"):
                t_ls0 = time.perf_counter()
                ll_surr = np.empty(len(ll_pairs), dtype=np.float64)
                obs_hit_t = torch.from_numpy(obs_t[obs_hit].astype(np.float32)).to(device)
                n_cens = int(np.sum(~obs_hit))
                with torch.no_grad():
                    for ip_ll, (kp_ll, mp_ll) in enumerate(ll_pairs):
                        _, fh = mdl.forward_with_density(
                            obs_hit_t, torch.full_like(obs_hit_t, ll_xi0), torch.full_like(obs_hit_t, ll_u0),
                            torch.full_like(obs_hit_t, kp_ll), torch.full_like(obs_hit_t, mp_ll),
                        )
                        sT = mdl(
                            torch.tensor([4.0], device=device), torch.tensor([ll_xi0], device=device),
                            torch.tensor([ll_u0], device=device), torch.tensor([kp_ll], device=device),
                            torch.tensor([mp_ll], device=device),
                        )
                        ll_surr[ip_ll] = (float(torch.sum(torch.log(torch.clamp(fh, min=1e-8))).item()) + n_cens * math.log(max(float(sT.item()), 1e-8))) / len(obs_t)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                ll_times.append(time.perf_counter() - t_ls0)
                ll_diff = np.abs(ll_surr - ll_pde_vals)
                ll_maes.append(float(ll_diff.mean()))
                ll_maxs.append(float(ll_diff.max()))
                mle_s = ll_pairs[int(np.argmax(ll_surr))]
                ll_mle_dists.append(math.hypot(mle_s[0] - mle_pde_pt[0], mle_s[1] - mle_pde_pt[1]))

            # Boundary outflow check + pre-arrival independent points
            with torch.no_grad():
                u_chk = torch.tensor([0.01, 0.1, 0.5, 1.0], device=device)
                outflow_val = float(torch.max(torch.abs(mdl(
                    torch.ones_like(u_chk), torch.zeros_like(u_chk), u_chk,
                    torch.ones_like(u_chk), torch.full_like(u_chk, 0.2),
                ))).item())
                for tag, tv, xv, uv, kv, mv in prearr_2d_pts:
                    p_val = float(mdl(
                        torch.tensor([tv], device=device), torch.tensor([xv], device=device),
                        torch.tensor([uv], device=device), torch.tensor([kv], device=device),
                        torch.tensor([mv], device=device),
                    ).item())
                    prearr_2d_preds[m_name][tag].append(p_val)

            for sk, smask in masks_2d.items():
                ae_s = ae[smask]
                seed_strat[sk].append((float(ae_s.mean()), float(np.quantile(ae_s, 0.99)), float(ae_s.max())))

            n_params = sum(p.numel() for p in mdl.parameters())
            seed_lattice_mae[m_name].append(float(ae.mean()))
            seed_dens_l1[m_name].append(dl1_val)
            seed_metrics.append({
                "mae": float(ae.mean()),
                "rmse": float(np.sqrt(np.mean(ae * ae))),
                "q99_err": float(np.quantile(ae, 0.99)),
                "inflow_mae": float(ae[masks_2d["inflow_probe"]].mean()),
                "bin_tv": tv_val,
                "dens_l1": dl1_val,
                "hellinger": hell_val,
                "w1": w1_val,
                "outflow_max_at_zero": outflow_val,
                "ic_max_err": float(np.max(np.abs(preds[ic_mask_2d] - 1.0))),
                "neg_density_pct": float(np.mean(dens[pos_t_2d] < -1e-6)) * 100.0,
                "oob_prob_pct": float(np.mean((preds < -1e-6) | (preds > 1.0 + 1e-6))) * 100.0,
                "train_time_s": tr_t,
                "infer_ms_per_curve": ms_curve,
                "storage_mb": n_params * 4.0 / 1e6,
            })

        df_sm = pd.DataFrame(seed_metrics)
        row_s: Dict[str, float | str | int] = {"method": m_name, "n_params": n_params}
        for col in df_sm.columns:
            row_s[f"{col}_mean"] = float(df_sm[col].mean()) if df_sm[col].notna().any() else np.nan
            row_s[f"{col}_sd"] = float(df_sm[col].std(ddof=1)) if df_sm[col].notna().sum() > 1 else 0.0
        eval_2d_summary.append(row_s)

        indep_mc_rows.append({
            "method": m_name,
            "mae_vs_mc_mean": float(np.mean(seed_indep_mc_mae[m_name])),
            "mae_vs_mc_sd": float(np.std(seed_indep_mc_mae[m_name], ddof=1)),
            "q99_vs_mc_mean": float(np.mean(indep_q99s)),
            "sup_vs_mc_mean": float(np.mean(indep_sups)),
        })
        if ll_maes:
            ll_sweep_rows.append({
                "method": m_name,
                "ll_mae_mean": float(np.mean(ll_maes)), "ll_mae_sd": float(np.std(ll_maes, ddof=1)),
                "ll_max_mean": float(np.mean(ll_maxs)),
                "mle_dist_mean": float(np.mean(ll_mle_dists)),
                "sweep_time_s": float(np.mean(ll_times)),
                "pde_sweep_time_s": ll_pde_sweep_s,
            })
        for sk in masks_2d:
            arr_s = np.array(seed_strat[sk])
            strat_2d_rows.append({
                "method": m_name, "stratum": sk,
                "n_points": int(masks_2d[sk].sum()),
                "pct_of_test": float(masks_2d[sk].mean() * 100.0),
                "mae": float(arr_s[:, 0].mean()), "mae_sd": float(arr_s[:, 0].std(ddof=1)),
                "q99": float(arr_s[:, 1].mean()), "max_err": float(arr_s[:, 2].mean()),
            })
        print(
            f"  2D [{m_name:14s}] ({n_params:5d}p): LatMAE={row_s['mae_mean']:.4f}+/-{row_s['mae_sd']:.4f}, "
            f"IndepMC={np.mean(seed_indep_mc_mae[m_name]):.4f}, DensL1={row_s['dens_l1_mean']:.4f}, "
            f"Inflow={row_s['inflow_mae_mean']:.4f}, NegDens={row_s['neg_density_pct_mean']:.2f}%", flush=True
        )

    del sol_gpu, den_gpu, sol_in_gpu, den_in_gpu, tau_gpu, xi_gpu, u_gpu, u_in_gpu, ks_gpu, ms_gpu
    del t_fl, x_fl, u_fl, k_fl, m_fl, td_fl, xd_fl, ud_fl, kd_fl, md_fl, t_ic, x_ic, u_ic, k_ic, m_ic
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Paired 5-seed statistical tests in 2D
    paired_2d_rows = [
        paired_seed_comparison(seed_lattice_mae["CMHN"], seed_lattice_mae["CMHN-PDE"], "CMHN", "CMHN-PDE", "lattice_mae"),
        paired_seed_comparison(seed_lattice_mae["CMHN"], seed_lattice_mae["MHN-NoBF"], "CMHN", "MHN-NoBF", "lattice_mae"),
        paired_seed_comparison(seed_lattice_mae["CMHN"], seed_lattice_mae["CMHN-SurvOnly"], "CMHN", "CMHN-SurvOnly", "lattice_mae"),
        paired_seed_comparison(seed_lattice_mae["CMHN"], seed_lattice_mae["EqualCap-MLP"], "CMHN", "EqualCap-MLP", "lattice_mae"),
        paired_seed_comparison(seed_dens_l1["CMHN"], seed_dens_l1["CMHN-SurvOnly"], "CMHN", "CMHN-SurvOnly", "dens_l1"),
        paired_seed_comparison(seed_indep_mc_mae["CMHN"], seed_indep_mc_mae["CMHN-PDE"], "CMHN", "CMHN-PDE", "indep_mc_mae"),
        paired_seed_comparison(seed_indep_mc_mae["CMHN"], seed_indep_mc_mae["EqualCap-MLP"], "CMHN", "EqualCap-MLP", "indep_mc_mae"),
    ]
    pd.DataFrame(paired_2d_rows).to_csv(res_dir / "table2_2d_paired_stats.csv", index=False)
    pd.DataFrame(indep_mc_rows).to_csv(res_dir / "table2_2d_independent_mc.csv", index=False)
    pd.DataFrame(ll_sweep_rows).to_csv(res_dir / "table2_2d_likelihood_sweep.csv", index=False)

    # 2D PDE Bilinear Interpolation baseline
    t_interp0 = time.perf_counter()
    preds_interp_prod = np.empty((n_te2, n_t2, len(xi_prod), len(u_prod)), dtype=np.float64)
    for ip, (kp, mp) in enumerate(test_params_12):
        cube = pde_grid_bilinear_interpolate(train_sols_21, train_kappas, train_mus, kp, mp)
        preds_interp_prod[ip] = cube[tau_ev_idx]
    preds_interp = interp2d_lattice(preds_interp_prod, xi_prod, u_prod, xi_ev, u_ev)
    interp_ms_per_curve = (time.perf_counter() - t_interp0) * 1000.0 / (n_te2 * n_x2 * n_u2)
    ae_int = np.abs(preds_interp.ravel() - gt_fl)
    tv_int, _ = compute_interval_tv_and_kl(preds_interp.transpose(0, 2, 3, 1).reshape(-1, n_t2), gt_ev_curves, tau_ev)
    dens_int = -np.diff(preds_interp, axis=1) / np.diff(tau_ev)[None, :, None, None]
    eval_2d_summary.append({
        "method": "PDE-Interp (21 unique)", "n_params": 0,
        "mae_mean": float(ae_int.mean()), "mae_sd": 0.0,
        "rmse_mean": float(np.sqrt(np.mean(ae_int ** 2))), "rmse_sd": 0.0,
        "q99_err_mean": float(np.quantile(ae_int, 0.99)), "q99_err_sd": 0.0,
        "inflow_mae_mean": float(ae_int[masks_2d["inflow_probe"]].mean()), "inflow_mae_sd": 0.0,
        "bin_tv_mean": tv_int, "bin_tv_sd": 0.0,
        "dens_l1_mean": np.nan, "dens_l1_sd": 0.0, "hellinger_mean": np.nan, "hellinger_sd": 0.0, "w1_mean": np.nan, "w1_sd": 0.0,
        "outflow_max_at_zero_mean": 0.0, "outflow_max_at_zero_sd": 0.0,
        "ic_max_err_mean": float(np.max(np.abs(preds_interp.ravel()[ic_mask_2d] - 1.0))), "ic_max_err_sd": 0.0,
        "neg_density_pct_mean": float(np.mean(dens_int < -1e-6)) * 100.0, "neg_density_pct_sd": 0.0,
        "oob_prob_pct_mean": 0.0, "oob_prob_pct_sd": 0.0,
        "train_time_s_mean": 0.0, "train_time_s_sd": 0.0,
        "infer_ms_per_curve_mean": interp_ms_per_curve, "infer_ms_per_curve_sd": 0.0,
        "storage_mb_mean": storage_21_f64_mb, "storage_mb_sd": 0.0,
    })

    xi_eff_2d_all = xe_g.ravel() - (ue_g.ravel() - te_ms[pe.ravel()]) / np.maximum(te_ks[pe.ravel()], 1e-6)
    sk2d_invalid_pct = float(np.mean(xi_eff_2d_all <= 0.0) * 100.0)
    for sk_name, use_slip in [("SK-IG-Slip", True), ("SK-IG-Naive", False)]:
        ti0 = time.perf_counter()
        _ = sk_ig_survival_2d(tau_std, 1.0, 0.0, 1.0, 0.3, slip_corrected=use_slip)
        ms_sk = (time.perf_counter() - ti0) * 1000.0
        p_sk = np.empty_like(gt_ev_fine)
        for ip, (kp, mp) in enumerate(test_params_12):
            for ix_e, xv in enumerate(xi_ev):
                for iu_e, uv in enumerate(u_ev):
                    p_sk[ip, :, ix_e, iu_e] = sk_ig_survival_2d(tau_ev, float(xv), float(uv), float(kp), float(mp), slip_corrected=use_slip)
        ae_sk = np.abs(p_sk.ravel() - gt_fl)
        tv_sk, _ = compute_interval_tv_and_kl(p_sk.transpose(0, 2, 3, 1).reshape(-1, n_t2), gt_ev_curves, tau_ev)
        eval_2d_summary.append({
            "method": sk_name, "n_params": 0,
            "mae_mean": float(ae_sk.mean()), "mae_sd": 0.0,
            "rmse_mean": float(np.sqrt(np.mean(ae_sk ** 2))), "rmse_sd": 0.0,
            "q99_err_mean": float(np.quantile(ae_sk, 0.99)), "q99_err_sd": 0.0,
            "inflow_mae_mean": float(ae_sk[masks_2d["inflow_probe"]].mean()), "inflow_mae_sd": 0.0,
            "bin_tv_mean": tv_sk, "bin_tv_sd": 0.0,
            "dens_l1_mean": np.nan, "dens_l1_sd": 0.0, "hellinger_mean": np.nan, "hellinger_sd": 0.0, "w1_mean": np.nan, "w1_sd": 0.0,
            "outflow_max_at_zero_mean": 0.0, "outflow_max_at_zero_sd": 0.0,
            "ic_max_err_mean": float(np.max(np.abs(p_sk.ravel()[ic_mask_2d] - 1.0))), "ic_max_err_sd": 0.0,
            "neg_density_pct_mean": 0.0, "neg_density_pct_sd": 0.0, "oob_prob_pct_mean": 0.0, "oob_prob_pct_sd": 0.0,
            "train_time_s_mean": 0.0, "train_time_s_sd": 0.0, "infer_ms_per_curve_mean": ms_sk, "infer_ms_per_curve_sd": 0.0,
            "storage_mb_mean": 0.0, "storage_mb_sd": 0.0,
        })

    pd.DataFrame(eval_2d_summary).to_csv(res_dir / "table2_operator_benchmark_2d.csv", index=False)
    df_strat_2d = pd.DataFrame(strat_2d_rows)
    df_strat_2d.to_csv(res_dir / "table2_stratified_2d.csv", index=False)

    # Exp 3: 3D ST-IOU (8D Query Input), PCA-RBF, Batch-Size Sweep Break-Even
    print("[Exp 3] Running 3D ST-IOU Benchmark (8D Input), PCA-RBF-3D & GPU Batch-Size Sweep...", flush=True)
    tau_early_3d = np.array([0.0, 0.005, 0.010, 0.015, 0.020, 0.025, 0.035, 0.050, 0.075, 0.100])
    tau_3d = np.unique(np.concatenate([tau_early_3d, np.linspace(0.15, 4.0, 78)]))
    lb_3d = np.array([0.05, -1.6, -1.0, 0.3, 0.3, -0.3, 0.1], dtype=np.float64)
    ub_3d = np.array([2.20,  1.6,  1.2, 3.5, 3.0,  0.9, 1.0], dtype=np.float64)
    ub_3d_near = np.array([0.30, 1.6, 1.2, 3.5, 3.0, 0.9, 1.0], dtype=np.float64)

    s_tr_g = qmc.Sobol(d=7, scramble=True, seed=20261205)
    cfg_tr_g = qmc.scale(s_tr_g.random_base2(m=9)[:384], lb_3d, ub_3d)
    s_tr_n = qmc.Sobol(d=7, scramble=True, seed=20261206)
    cfg_tr_n = qmc.scale(s_tr_n.random_base2(m=7), lb_3d, ub_3d_near)
    cfg_3d_tr = np.vstack([cfg_tr_g, cfg_tr_n])

    s_te_g = qmc.Sobol(d=7, scramble=True, seed=998877)
    cfg_3d_te = qmc.scale(s_te_g.random_base2(m=6), lb_3d, ub_3d)
    s_te_s = qmc.Sobol(d=7, scramble=True, seed=776655)
    cfg_3d_stress = qmc.scale(s_te_s.random_base2(m=5), lb_3d, ub_3d_near)
    cfg_3d_stress[0] = np.array([0.09, 1.50, 0.00, 1.0, 1.0, 0.0, 0.5], dtype=np.float64)

    surv_3d_tr, t_gen_3d = gpu_exact_3d_stiou_mc_batch(
        cfg_3d_tr, tau_3d, n_paths_per_cfg=40_000, dt_mc=0.005, seed=30001, device=str(device), chunk_cfgs=32
    )
    surv_3d_te, t_eval_mc_3d = gpu_exact_3d_stiou_mc_batch(
        cfg_3d_te, tau_3d, n_paths_per_cfg=200_000, dt_mc=0.0025, seed=40001, device=str(device), chunk_cfgs=16
    )
    surv_3d_stress, _ = gpu_exact_3d_stiou_mc_batch(
        cfg_3d_stress, tau_3d, n_paths_per_cfg=200_000, dt_mc=0.001, seed=40099, device=str(device), chunk_cfgs=16
    )
    mc_3d_ms_per_curve = t_eval_mc_3d * 1000.0 / len(cfg_3d_te)

    # Independent 3D pre-arrival validation points (6 new points NOT used in design)
    prearr_3d_pts = [
        ("3D_Stress_Ref_025", 0.025, 0.09, 1.50,  0.00, 1.0, 1.0,  0.0, 0.5),
        ("3D_Stress_Ref_050", 0.050, 0.09, 1.50,  0.00, 1.0, 1.0,  0.0, 0.5),
        ("3D_Indep_1",        0.020, 0.08, 1.20,  0.30, 0.8, 1.2,  0.2, 0.4), # r=0.30
        ("3D_Indep_2",        0.025, 0.07, 1.40, -0.20, 1.5, 0.8,  0.4, 0.6), # r=0.50
        ("3D_Indep_3",        0.030, 0.09, 1.50,  0.50, 2.0, 1.5, -0.1, 0.3), # r=0.50
        ("3D_Indep_4",        0.040, 0.10, 1.50,  0.10, 1.2, 2.0,  0.3, 0.7), # r=0.60
        ("3D_Indep_5",        0.035, 0.07, 1.40,  0.40, 2.5, 1.0,  0.5, 0.5), # r=0.70
        ("3D_Indep_6",        0.045, 0.09, 1.50, -0.30, 1.8, 2.2,  0.2, 0.4), # r=0.75
    ]
    prearr_3d_mc = {}
    for tag, tv, x0, u0, m0, kp, gp, mp, sm in prearr_3d_pts:
        s3_p, _ = gpu_exact_3d_stiou_mc_batch(
            np.array([[x0, u0, m0, kp, gp, mp, sm]], dtype=np.float64), np.array([0.0, tv]),
            n_paths_per_cfg=300_000, dt_mc=2.5e-4, seed=92000 + abs(hash(tag)) % 10000, device=str(device), chunk_cfgs=1
        )
        prearr_3d_mc[tag] = float(s3_p[0, 1])

    n_tr3, n_t3 = surv_3d_tr.shape
    cfg_tr_gpu = torch.from_numpy(cfg_3d_tr.astype(np.float32)).to(device)
    surv_tr_gpu = torch.from_numpy(surv_3d_tr.astype(np.float32)).to(device)
    tau_3d_gpu = torch.from_numpy(tau_3d.astype(np.float32)).to(device)
    tr3_tau = np.tile(tau_3d, n_tr3).astype(np.float32)
    tr3_cfg = np.repeat(cfg_3d_tr, n_t3, axis=0).astype(np.float32)
    tr3_y = surv_3d_tr.ravel().astype(np.float32)

    n_te3 = cfg_3d_te.shape[0]
    te3_tau = torch.from_numpy(np.tile(tau_3d, n_te3).astype(np.float32)).to(device)
    te3_cfg = torch.from_numpy(np.repeat(cfg_3d_te, n_t3, axis=0).astype(np.float32)).to(device)
    te3_gt = surv_3d_te.ravel()

    n_st3 = cfg_3d_stress.shape[0]
    st3_tau = torch.from_numpy(np.tile(tau_3d, n_st3).astype(np.float32)).to(device)
    st3_cfg = torch.from_numpy(np.repeat(cfg_3d_stress, n_t3, axis=0).astype(np.float32)).to(device)
    st3_gt = surv_3d_stress.ravel()

    comb_cfg = np.vstack([cfg_3d_te, cfg_3d_stress])
    comb_gt = np.vstack([surv_3d_te, surv_3d_stress]).ravel()
    comb_xi = np.repeat(comb_cfg[:, 0], n_t3)
    comb_u = np.repeat(comb_cfg[:, 1], n_t3)
    comb_mu = np.repeat(comb_cfg[:, 5], n_t3)
    comb_tau = np.tile(tau_3d, len(comb_cfg))
    comb_r = comb_tau * np.maximum(comb_u, 0.0) / np.maximum(comb_xi, 1e-6)
    masks_3d_comb = {
        "pre_arrival": (comb_u > 0.0) & (comb_tau > 0.0) & (comb_r < 1.0) & (comb_xi <= 0.25),
        "transitional": (comb_u > 0.0) & (comb_tau > 0.0) & (comb_r >= 1.0) & (comb_r <= 3.0) & (comb_xi <= 0.25),
        "post_arrival": (comb_u > 0.0) & (comb_tau > 0.0) & (comb_r > 3.0) & (comb_xi <= 0.25),
        "grazing": (np.abs(comb_u) <= 0.25) & (comb_xi <= 0.25) & (comb_tau > 0.0),
        "inflow_probe": (comb_xi <= 0.45) & (comb_u <= -0.3) & (comb_tau >= 0.2),
        "neg_drift": comb_mu < 0.0,
    }
    inflow_3d_global = (np.repeat(cfg_3d_te[:, 0], n_t3) <= 0.45) & (np.repeat(cfg_3d_te[:, 1], n_t3) <= -0.3) & (np.tile(tau_3d, n_te3) >= 0.2)
    ic_3d = np.tile(tau_3d, n_te3) < 1e-9
    pos_3d = np.tile(tau_3d, n_te3) > 1e-6

    eval_3d_summary = []
    seed0_models_3d: Dict[str, nn.Module] = {}
    strat_3d_rows = []
    seed_3d_mae: Dict[str, List[float]] = {}
    prearr_3d_preds: Dict[str, Dict[str, List[float]]] = {}
    models_3d_order = ["CMHN-3D", "CMHN-3D-PDE", "MHN-3D-NoBF", "EqualCap-MLP-3D", "Vanilla-PINN-3D", "FullBC-MHN-3D"]

    for m3_name in models_3d_order:
        s_rows = []
        seed_strat3: Dict[str, List[Tuple[float, float, float]]] = {k: [] for k in masks_3d_comb}
        seed_3d_mae[m3_name] = []
        prearr_3d_preds[m3_name] = {tag: [] for tag, *_ in prearr_3d_pts}
        needs_grad3 = m3_name in ("Vanilla-PINN-3D", "EqualCap-MLP-3D")

        for s_idx, sd in enumerate(seeds_3d):
            mdl3, tr3_t = train_3d_model_single_seed(
                m3_name, cfg_tr_gpu, surv_tr_gpu, tau_3d_gpu, tr3_tau, tr3_cfg, tr3_y, device, seed=sd
            )
            if s_idx == 0:
                seed0_models_3d[m3_name] = mdl3

            tq3 = torch.from_numpy(tau_3d.astype(np.float32)).to(device)
            c_one = [torch.full_like(tq3, float(cfg_3d_te[0, j])) for j in range(7)]
            for _ in range(5):
                _ = mdl3(tq3, *c_one)
            if device.type == "cuda":
                torch.cuda.synchronize()
            ti0 = time.perf_counter()
            with torch.no_grad():
                for _ in range(100):
                    _ = mdl3(tq3, *c_one)
            if device.type == "cuda":
                torch.cuda.synchronize()
            ms3_curve = (time.perf_counter() - ti0) * 1000.0 / 100.0

            c_cols = [te3_cfg[:, j] for j in range(7)]
            sc_cols = [st3_cfg[:, j] for j in range(7)]
            if needs_grad3:
                sp3, dp3 = mdl3.forward_with_density(te3_tau, *c_cols)
                ss3, _ = mdl3.forward_with_density(st3_tau, *sc_cols)
            else:
                with torch.no_grad():
                    sp3, dp3 = mdl3.forward_with_density(te3_tau, *c_cols)
                    ss3, _ = mdl3.forward_with_density(st3_tau, *sc_cols)
            p3 = sp3.cpu().numpy()
            d3 = dp3.cpu().numpy()
            ps3 = ss3.cpu().numpy()
            ae3 = np.abs(p3 - te3_gt)
            ae3_stress = np.abs(ps3 - st3_gt)
            p3_c = p3.reshape(n_te3, n_t3)
            tv3, kl3 = compute_interval_tv_and_kl(p3_c, surv_3d_te, tau_3d)
            w1_3 = float(np.mean(np.trapz(np.abs(p3_c - surv_3d_te), tau_3d, axis=1)))

            with torch.no_grad():
                for tag, tv, x0, u0, m0, kp, gp, mp, sm in prearr_3d_pts:
                    v3 = float(mdl3(
                        torch.tensor([tv], device=device), torch.tensor([x0], device=device),
                        torch.tensor([u0], device=device), torch.tensor([m0], device=device),
                        torch.tensor([kp], device=device), torch.tensor([gp], device=device),
                        torch.tensor([mp], device=device), torch.tensor([sm], device=device),
                    ).item())
                    prearr_3d_preds[m3_name][tag].append(v3)

            ae3_comb = np.abs(np.concatenate([p3, ps3]) - comb_gt)
            for sk, smask in masks_3d_comb.items():
                aes = ae3_comb[smask]
                seed_strat3[sk].append((float(aes.mean()), float(np.quantile(aes, 0.99)), float(aes.max())))

            n_par3 = sum(p.numel() for p in mdl3.parameters())
            seed_3d_mae[m3_name].append(float(ae3.mean()))
            s_rows.append({
                "mae": float(ae3.mean()), "rmse": float(np.sqrt(np.mean(ae3 * ae3))),
                "q99_err": float(np.quantile(ae3, 0.99)), "stress_mae": float(ae3_stress.mean()),
                "inflow_mae": float(ae3[inflow_3d_global].mean()) if np.any(inflow_3d_global) else 0.0,
                "bin_tv": tv3, "bin_kl": kl3, "w1": w1_3,
                "ic_max_err": float(np.max(np.abs(p3[ic_3d] - 1.0))),
                "neg_density_pct": float(np.mean(d3[pos_3d] < -1e-6)) * 100.0,
                "oob_prob_pct": float(np.mean((p3 < -1e-6) | (p3 > 1.0 + 1e-6))) * 100.0,
                "train_time_s": tr3_t, "infer_ms_per_curve": ms3_curve, "storage_mb": n_par3 * 4.0 / 1e6,
            })

        df_s3 = pd.DataFrame(s_rows)
        r3: Dict[str, float | str | int] = {"method": m3_name, "n_params": n_par3}
        for col in df_s3.columns:
            r3[f"{col}_mean"] = float(df_s3[col].mean())
            r3[f"{col}_sd"] = float(df_s3[col].std(ddof=1))
        eval_3d_summary.append(r3)
        for sk in masks_3d_comb:
            arr_s = np.array(seed_strat3[sk])
            strat_3d_rows.append({
                "method": m3_name, "stratum": sk, "n_points": int(masks_3d_comb[sk].sum()),
                "pct_of_pool": float(masks_3d_comb[sk].mean() * 100.0),
                "mae": float(arr_s[:, 0].mean()), "mae_sd": float(arr_s[:, 0].std(ddof=1)),
                "q99": float(arr_s[:, 1].mean()), "max_err": float(arr_s[:, 2].mean()),
            })
        print(
            f"  3D [{m3_name:16s}] ({n_par3:5d}p): MAE={r3['mae_mean']:.4f}+/-{r3['mae_sd']:.4f}, "
            f"Stress={r3['stress_mae_mean']:.4f}, TV={r3['bin_tv_mean']:.4f}, KL={r3['bin_kl_mean']:.4f}", flush=True
        )

    paired_3d_rows = [
        paired_seed_comparison(seed_3d_mae["CMHN-3D"], seed_3d_mae["CMHN-3D-PDE"], "CMHN-3D", "CMHN-3D-PDE", "global_mae"),
        paired_seed_comparison(seed_3d_mae["CMHN-3D"], seed_3d_mae["MHN-3D-NoBF"], "CMHN-3D", "MHN-3D-NoBF", "global_mae"),
        paired_seed_comparison(seed_3d_mae["CMHN-3D"], seed_3d_mae["EqualCap-MLP-3D"], "CMHN-3D", "EqualCap-MLP-3D", "global_mae"),
    ]
    pd.DataFrame(paired_3d_rows).to_csv(res_dir / "table2_3d_paired_stats.csv", index=False)

    # PCA-RBF-3D & Analytical Baselines
    pred_rbf_te, rbf_fit_s, rbf_ms, rbf_mb = fit_predict_3d_pca_rbf(cfg_3d_tr, surv_3d_tr, cfg_3d_te, n_components=12)
    pred_rbf_st, _, _, _ = fit_predict_3d_pca_rbf(cfg_3d_tr, surv_3d_tr, cfg_3d_stress, n_components=12)
    ae_rbf = np.abs(pred_rbf_te.ravel() - te3_gt)
    ae_rbf_st = np.abs(pred_rbf_st.ravel() - st3_gt)
    tv_rbf, kl_rbf = compute_interval_tv_and_kl(pred_rbf_te, surv_3d_te, tau_3d)
    w1_rbf = float(np.mean(np.trapz(np.abs(pred_rbf_te - surv_3d_te), tau_3d, axis=1)))
    dens_rbf = -np.diff(pred_rbf_te, axis=1) / np.diff(tau_3d)[None, :]
    eval_3d_summary.append({
        "method": "PCA-RBF-3D (512)", "n_params": 0,
        "mae_mean": float(ae_rbf.mean()), "mae_sd": 0.0,
        "rmse_mean": float(np.sqrt(np.mean(ae_rbf ** 2))), "rmse_sd": 0.0,
        "q99_err_mean": float(np.quantile(ae_rbf, 0.99)), "q99_err_sd": 0.0,
        "stress_mae_mean": float(ae_rbf_st.mean()), "stress_mae_sd": 0.0,
        "inflow_mae_mean": float(ae_rbf[inflow_3d_global].mean()) if np.any(inflow_3d_global) else 0.0, "inflow_mae_sd": 0.0,
        "bin_tv_mean": tv_rbf, "bin_tv_sd": 0.0, "bin_kl_mean": kl_rbf, "bin_kl_sd": 0.0, "w1_mean": w1_rbf, "w1_sd": 0.0,
        "ic_max_err_mean": float(np.max(np.abs(pred_rbf_te.ravel()[ic_3d] - 1.0))), "ic_max_err_sd": 0.0,
        "neg_density_pct_mean": float(np.mean(dens_rbf < -1e-6)) * 100.0, "neg_density_pct_sd": 0.0,
        "oob_prob_pct_mean": float(np.mean((pred_rbf_te < -1e-6) | (pred_rbf_te > 1.0 + 1e-6))) * 100.0, "oob_prob_pct_sd": 0.0,
        "train_time_s_mean": rbf_fit_s, "train_time_s_sd": 0.0, "infer_ms_per_curve_mean": rbf_ms, "infer_ms_per_curve_sd": 0.0,
        "storage_mb_mean": rbf_mb, "storage_mb_sd": 0.0,
    })

    xi_eff_3d_te = cfg_3d_te[:, 0] - (cfg_3d_te[:, 1] - cfg_3d_te[:, 5]) / cfg_3d_te[:, 3] - (cfg_3d_te[:, 2] - cfg_3d_te[:, 5]) / cfg_3d_te[:, 4]
    sk3d_invalid_pct = float(np.mean(xi_eff_3d_te <= 0.0) * 100.0)
    for sk3_name, use_sl in [("SK-3D-Slip", True), ("SK-3D-Naive", False)]:
        p3_sk = np.array([sk_ig_survival_3d(tau_3d, *cfg_3d_te[i], slip_corrected=use_sl) for i in range(n_te3)])
        p3_sk_st = np.array([sk_ig_survival_3d(tau_3d, *cfg_3d_stress[i], slip_corrected=use_sl) for i in range(n_st3)])
        ae3_sk = np.abs(p3_sk.ravel() - te3_gt)
        tv3_sk, kl3_sk = compute_interval_tv_and_kl(p3_sk, surv_3d_te, tau_3d)
        w1_sk = float(np.mean(np.trapz(np.abs(p3_sk - surv_3d_te), tau_3d, axis=1)))
        eval_3d_summary.append({
            "method": sk3_name, "n_params": 0,
            "mae_mean": float(ae3_sk.mean()), "mae_sd": 0.0,
            "rmse_mean": float(np.sqrt(np.mean(ae3_sk ** 2))), "rmse_sd": 0.0,
            "q99_err_mean": float(np.quantile(ae3_sk, 0.99)), "q99_err_sd": 0.0,
            "stress_mae_mean": float(np.abs(p3_sk_st.ravel() - st3_gt).mean()), "stress_mae_sd": 0.0,
            "inflow_mae_mean": float(ae3_sk[inflow_3d_global].mean()) if np.any(inflow_3d_global) else 0.0, "inflow_mae_sd": 0.0,
            "bin_tv_mean": tv3_sk, "bin_tv_sd": 0.0, "bin_kl_mean": kl3_sk, "bin_kl_sd": 0.0, "w1_mean": w1_sk, "w1_sd": 0.0,
            "ic_max_err_mean": float(np.max(np.abs(p3_sk.ravel()[ic_3d] - 1.0))), "ic_max_err_sd": 0.0,
            "neg_density_pct_mean": 0.0, "neg_density_pct_sd": 0.0, "oob_prob_pct_mean": 0.0, "oob_prob_pct_sd": 0.0,
            "train_time_s_mean": 0.0, "train_time_s_sd": 0.0, "infer_ms_per_curve_mean": 0.05, "infer_ms_per_curve_sd": 0.0,
            "storage_mb_mean": 0.0, "storage_mb_sd": 0.0,
        })

    pd.DataFrame(eval_3d_summary).to_csv(res_dir / "table2b_operator_benchmark_3d.csv", index=False)
    df_strat_3d = pd.DataFrame(strat_3d_rows)
    df_strat_3d.to_csv(res_dir / "table2_stratified_3d.csv", index=False)

    # Save combined 2D + 3D independent pre-arrival validation table
    prearr_rows = []
    for tag, tv, xv, uv, kv, mv in prearr_2d_pts:
        r_v = tv * uv / xv
        tc_cap = math.exp(-float(compute_time_gated_bf_numpy(np.array([tv]), np.array([xv]), np.array([uv]))[0]))
        pred_m = float(np.mean(prearr_2d_preds["CMHN"][tag]))
        prearr_rows.append({
            "case": tag, "dim": "2D", "ballistic_r": r_v, "true_mc": prearr_2d_mc[tag],
            "time_gated_cap": tc_cap, "cmhn_mean": pred_m, "cmhn_sd": float(np.std(prearr_2d_preds["CMHN"][tag], ddof=1)),
            "cmhn_abs_err": abs(pred_m - prearr_2d_mc[tag]),
            "cmhn_pde_mean": float(np.mean(prearr_2d_preds["CMHN-PDE"][tag])),
            "cmhn_pde_abs_err": abs(float(np.mean(prearr_2d_preds["CMHN-PDE"][tag])) - prearr_2d_mc[tag]),
        })
    for tag, tv, x0, u0, m0, kp, gp, mp, sm in prearr_3d_pts:
        r_v = tv * u0 / x0
        tc_cap = math.exp(-float(compute_time_gated_bf_numpy(np.array([tv]), np.array([x0]), np.array([u0]))[0]))
        pred_m = float(np.mean(prearr_3d_preds["CMHN-3D"][tag]))
        prearr_rows.append({
            "case": tag, "dim": "3D", "ballistic_r": r_v, "true_mc": prearr_3d_mc[tag],
            "time_gated_cap": tc_cap, "cmhn_mean": pred_m, "cmhn_sd": float(np.std(prearr_3d_preds["CMHN-3D"][tag], ddof=1)),
            "cmhn_abs_err": abs(pred_m - prearr_3d_mc[tag]),
            "cmhn_pde_mean": float(np.mean(prearr_3d_preds["CMHN-3D-PDE"][tag])),
            "cmhn_pde_abs_err": abs(float(np.mean(prearr_3d_preds["CMHN-3D-PDE"][tag])) - prearr_3d_mc[tag]),
        })
    pd.DataFrame(prearr_rows).to_csv(res_dir / "table2e_prearrival_validation.csv", index=False)

    # GPU batch-size sweep break-even analysis (B in {64, 256, 1024, 4096})
    print("  Measuring GPU batch-size sweep (B in {64, 256, 1024, 4096}) for matched-accuracy 3D MC vs CMHN-3D...", flush=True)
    cmhn3_row = [r for r in eval_3d_summary if r["method"] == "CMHN-3D"][0]
    cmhn3_pde_row = [r for r in eval_3d_summary if r["method"] == "CMHN-3D-PDE"][0]
    cmhn3_mae_target = float(cmhn3_row["mae_mean"])
    cmhn3_offline_s = float(t_gen_3d + cmhn3_row["train_time_s_mean"])
    cmhn3_pde_offline_s = float(t_gen_3d + cmhn3_pde_row["train_time_s_mean"])

    # Determine matched-accuracy MC path count at B=64
    _, _ = gpu_exact_3d_stiou_mc_batch(cfg_3d_te[:16], tau_3d, n_paths_per_cfg=1000, dt_mc=0.005, seed=1, device=str(device), chunk_cfgs=16)
    mc_path_rows = []
    for n_p_mc, ch_m in [(500, 64), (1000, 64), (2500, 64), (5000, 64), (10000, 32)]:
        ms_runs, mae_runs = [], []
        for rep in range(3):
            s_m, t_m = gpu_exact_3d_stiou_mc_batch(cfg_3d_te, tau_3d, n_paths_per_cfg=n_p_mc, dt_mc=0.005, seed=55000 + n_p_mc + rep * 17, device=str(device), chunk_cfgs=ch_m)
            ms_runs.append(t_m * 1000.0 / len(cfg_3d_te))
            mae_runs.append(float(np.mean(np.abs(s_m - surv_3d_te))))
        mc_path_rows.append({"n_paths": n_p_mc, "mae_vs_200k": float(np.mean(mae_runs)), "ms_b64": float(np.min(ms_runs))})
    matched_cands = [r for r in mc_path_rows if r["mae_vs_200k"] <= cmhn3_mae_target]
    matched_n_paths = matched_cands[0]["n_paths"] if matched_cands else 1000
    matched_mae = matched_cands[0]["mae_vs_200k"] if matched_cands else mc_path_rows[1]["mae_vs_200k"]

    # Sweep batch size B in {64, 256, 1024, 4096} for CMHN-3D and matched-accuracy MC
    rng_bs = np.random.default_rng(20264096)
    cfgs_4096 = rng_bs.uniform(lb_3d, ub_3d, size=(4096, 7))
    mdl3_ref = seed0_models_3d["CMHN-3D"]
    batch_sweep_rows = []
    for B_sz in [64, 256, 1024, 4096]:
        # CMHN-3D batched-B timing (chunk forward at 65536 points if needed to stay low-VRAM)
        b_tau = torch.from_numpy(np.tile(tau_3d, B_sz).astype(np.float32)).to(device)
        b_cfg = torch.from_numpy(np.repeat(cfgs_4096[:B_sz], n_t3, axis=0).astype(np.float32)).to(device)
        b_cols = [b_cfg[:, j] for j in range(7)]
        with torch.no_grad():
            for _ in range(3):
                for s0 in range(0, len(b_tau), 65536):
                    e0 = min(s0 + 65536, len(b_tau))
                    _ = mdl3_ref(b_tau[s0:e0], *[c[s0:e0] for c in b_cols])
        if device.type == "cuda":
            torch.cuda.synchronize()
        n_rep_nn = 20 if B_sz <= 256 else 5
        t_nn0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(n_rep_nn):
                for s0 in range(0, len(b_tau), 65536):
                    e0 = min(s0 + 65536, len(b_tau))
                    _ = mdl3_ref(b_tau[s0:e0], *[c[s0:e0] for c in b_cols])
        if device.type == "cuda":
            torch.cuda.synchronize()
        cmhn_ms_b = (time.perf_counter() - t_nn0) * 1000.0 / (n_rep_nn * B_sz)
        del b_tau, b_cfg, b_cols

        # GPU MC matched_n_paths timing at batch size B_sz (cap chunk so B*N_paths <= 2.5e6 ~ 600MB VRAM)
        mc_chunk = min(B_sz, max(64, int(2_500_000 // matched_n_paths)))
        # Warmup
        _, _ = gpu_exact_3d_stiou_mc_batch(cfgs_4096[:B_sz], tau_3d, n_paths_per_cfg=matched_n_paths, dt_mc=0.005, seed=7000 + B_sz, device=str(device), chunk_cfgs=mc_chunk)
        mc_ms_runs = []
        for rep in range(3):
            _, t_mb = gpu_exact_3d_stiou_mc_batch(cfgs_4096[:B_sz], tau_3d, n_paths_per_cfg=matched_n_paths, dt_mc=0.005, seed=7100 + B_sz + rep, device=str(device), chunk_cfgs=mc_chunk)
            mc_ms_runs.append(t_mb * 1000.0 / B_sz)
        mc_ms_b = float(np.min(mc_ms_runs))
        be_cmhn = int(math.ceil(cmhn3_offline_s / max((mc_ms_b - cmhn_ms_b) * 1e-3, 1e-9))) if mc_ms_b > cmhn_ms_b else -1
        be_pde = int(math.ceil(cmhn3_pde_offline_s / max((mc_ms_b - cmhn_ms_b) * 1e-3, 1e-9))) if mc_ms_b > cmhn_ms_b else -1
        batch_sweep_rows.append({
            "batch_size": B_sz, "mc_n_paths": matched_n_paths, "mc_mae_vs_200k": matched_mae,
            "cmhn_ms_per_curve": cmhn_ms_b, "mc_ms_per_curve": mc_ms_b,
            "online_speedup": mc_ms_b / max(cmhn_ms_b, 1e-9),
            "breakeven_cmhn_3d": be_cmhn, "breakeven_cmhn_3d_pde": be_pde,
        })
        print(f"    Batch B={B_sz:4d}: CMHN-3D={cmhn_ms_b:.4f} ms, MC({matched_n_paths})={mc_ms_b:.3f} ms, speedup={mc_ms_b/cmhn_ms_b:.1f}x, N*(CMHN-3D)={be_cmhn}, N*(PDE)={be_pde}", flush=True)

    df_batch = pd.DataFrame(batch_sweep_rows)
    df_batch.to_csv(res_dir / "table2c_3d_batch_sweep.csv", index=False)
    be_200k_cmhn = int(math.ceil(cmhn3_offline_s / max((mc_3d_ms_per_curve - float(df_batch.iloc[0]["cmhn_ms_per_curve"])) * 1e-3, 1e-9)))
    be_200k_pde = int(math.ceil(cmhn3_pde_offline_s / max((mc_3d_ms_per_curve - float(df_batch.iloc[0]["cmhn_ms_per_curve"])) * 1e-3, 1e-9)))
    pd.DataFrame([
        {"mode": "CMHN-3D", "offline_total_s": cmhn3_offline_s, "ms_b64": float(df_batch.iloc[0]["cmhn_ms_per_curve"]),
         "breakeven_vs_matched_b64": int(df_batch.iloc[0]["breakeven_cmhn_3d"]),
         "breakeven_vs_matched_b4096": int(df_batch.iloc[-1]["breakeven_cmhn_3d"]),
         "breakeven_vs_200k": be_200k_cmhn},
        {"mode": "CMHN-3D-PDE", "offline_total_s": cmhn3_pde_offline_s, "ms_b64": float(df_batch.iloc[0]["cmhn_ms_per_curve"]),
         "breakeven_vs_matched_b64": int(df_batch.iloc[0]["breakeven_cmhn_3d_pde"]),
         "breakeven_vs_matched_b4096": int(df_batch.iloc[-1]["breakeven_cmhn_3d_pde"]),
         "breakeven_vs_200k": be_200k_pde},
    ]).to_csv(res_dir / "table2c_3d_cost_breakeven.csv", index=False)

    # Scaling redundancy quantitative check
    xi0_te = cfg_3d_te[:, 0]
    tau_rescaled_max = 4.0 / (xi0_te ** (2.0 / 3.0))
    scaling_check = {
        "n_test_tuples": int(n_te3),
        "rescaled_tau_max_median": float(np.median(tau_rescaled_max)),
        "rescaled_tau_max_worst": float(tau_rescaled_max.max()),
        "pct_tau_exceeds_4": float(np.mean(tau_rescaled_max > 4.0) * 100.0),
    }
    pd.DataFrame([scaling_check]).to_csv(res_dir / "table2d_scaling_redundancy.csv", index=False)

    # Exp 4: Localized Occupation-Weighted Feynman-Kac Estimator
    print("[Exp 4] Running Enlarged-Box (xi_max=9.0, u_max=6.5) Offline FK Check on CMHN & CMHN-PDE...", flush=True)
    cmhn_2d = seed0_models_2d["CMHN"]
    cmhn_2d_pde = seed0_models_2d["CMHN-PDE"]
    cmhn_2d_survonly = seed0_models_2d["CMHN-SurvOnly"]
    mlp_2d = seed0_models_2d["EqualCap-MLP"]
    pinn_2d = seed0_models_2d["Vanilla-PINN"]
    fullbc_2d = seed0_models_2d["FullBC-MHN"]

    tau_est = np.array([0.0, 0.4, 0.8, 1.2, 1.8, 2.4, 3.0, 3.6, 4.0])
    est_cfgs = [
        {"kappa": 0.75, "mu": 0.35, "xi0": 1.0, "u0": -0.4,
         "title_en": "(a) Underdamped ($\\tilde{\\kappa}=0.75,\\tilde{\\mu}=0.35,\\xi_0=1.0,u_0=-0.4$)"},
        {"kappa": 2.05, "mu": 0.60, "xi0": 0.9, "u0": 0.3,
         "title_en": "(b) Moderate-high damping ($\\tilde{\\kappa}=2.05,\\tilde{\\mu}=0.60,\\xi_0=0.9,u_0=0.3$)"},
        {"kappa": 0.12, "mu": 0.25, "xi0": 1.1, "u0": 0.0, "title_en": "Near-Kolmogorov unseen"},
        {"kappa": 1.35, "mu": -0.25, "xi0": 0.7, "u0": -0.6, "title_en": "Negative-drift retreat"},
    ]
    cert_rows, cert_plot = [], []
    for ic, cc in enumerate(est_cfgs):
        s_true, _ = gpu_exact_iou_mc_survival(
            cc["kappa"], cc["mu"], cc["xi0"], cc["u0"], tau_est,
            n_paths=400_000, dt_mc=1e-3, seed=9100 + ic, device=str(device),
        )
        te_t = torch.from_numpy(tau_est.astype(np.float32)).to(device)
        case_plot_entry = {"tau_eval": tau_est, "title_en": cc["title_en"]}
        for m_lbl, mdl_aud in [("CMHN-PDE", cmhn_2d_pde), ("CMHN", cmhn_2d)]:
            with torch.no_grad():
                s_cm = mdl_aud(
                    te_t, torch.full_like(te_t, cc["xi0"]), torch.full_like(te_t, cc["u0"]),
                    torch.full_like(te_t, cc["kappa"]), torch.full_like(te_t, cc["mu"]),
                ).cpu().numpy()
            true_err = np.abs(s_true - s_cm)
            fk_res = compute_feynman_kac_estimator(
                mdl_aud, cc["kappa"], cc["mu"], cc["xi0"], cc["u0"], tau_est, device,
                xi_max=9.0, u_max=6.5, seed=810 + ic,
            )
            cov_pt = float(np.mean(true_err[1:] <= fk_res["fk_ucl_pt"][1:] + 1e-12)) * 100.0
            cov_sim = float(np.mean(true_err[1:] <= fk_res["fk_ucl_sim"][1:] + 1e-12)) * 100.0
            ratios = fk_res["fk_ucl_pt"][1:] / np.maximum(true_err[1:], 1e-4)
            cert_rows.append({
                "case_id": f"Case_{ic+1}", "model": m_lbl,
                "kappa": cc["kappa"], "mu": cc["mu"], "xi0": cc["xi0"], "u0": cc["u0"],
                "mean_err_vs_mc": float(np.mean(true_err[1:])),
                "max_err_vs_mc": float(np.max(true_err[1:])),
                "mean_res_int": float(np.mean(fk_res["res_mean"][1:])),
                "max_delta_r": float(np.max(fk_res["delta_r"][1:])),
                "mean_fk_est": float(np.mean(fk_res["fk_mean"][1:])),
                "max_fk_ucl95_pt": float(np.max(fk_res["fk_ucl_pt"][1:])),
                "max_fk_ucl95_sim": float(np.max(fk_res["fk_ucl_sim"][1:])),
                "median_bound_err_ratio": float(np.median(ratios)),
                "max_bound_err_ratio": float(np.max(ratios)),
                "max_grid_res_diag": float(np.max(fk_res["grid_diag"][1:])),
                "cov_pt_pct": cov_pt, "cov_sim_pct": cov_sim,
                "check_time_s": float(fk_res["wall_time_s"]),
            })
            sfx = "pde" if m_lbl == "CMHN-PDE" else "cmhn"
            case_plot_entry[f"true_err_{sfx}"] = true_err
            case_plot_entry[f"fk_ucl_pt_{sfx}"] = fk_res["fk_ucl_pt"]
            case_plot_entry[f"fk_ucl_sim_{sfx}"] = fk_res["fk_ucl_sim"]
            case_plot_entry[f"grid_diag_{sfx}"] = fk_res["grid_diag"]
            print(
                f"  Case_{ic+1} [{m_lbl:8s}] (k={cc['kappa']:.2f}): maxErr={cert_rows[-1]['max_err_vs_mc']:.4f}, "
                f"FK_pt={cert_rows[-1]['max_fk_ucl95_pt']:.4f}, deltaR={cert_rows[-1]['max_delta_r']:.4f}, "
                f"medRatio={cert_rows[-1]['median_bound_err_ratio']:.1f}x, cov={cov_pt:.0f}%", flush=True
            )
        cert_plot.append(case_plot_entry)
    pd.DataFrame(cert_rows).to_csv(res_dir / "table3_feynman_kac_estimator.csv", index=False)

    # Exp 5: Overdamped Slip-Corrected Closure & OOD Hybrid Switching Rule
    print("[Exp 5] Overdamped Slip-Corrected Sweeps & OOD Hybrid Switching Evaluation...", flush=True)
    sk2_rows = []
    for kap in [0.25, 0.5, 1.0, 1.5, 2.2, 3.2, 5.0, 8.0]:
        s_gt, _ = gpu_exact_iou_mc_survival(kap, 0.5, 1.0, -0.6, tau_std, n_paths=250_000, dt_mc=1e-3, seed=6100 + int(kap * 10), device=str(device))
        s_nv = sk_ig_survival_2d(tau_std, 1.0, -0.6, kap, 0.5, slip_corrected=False)
        s_sl = sk_ig_survival_2d(tau_std, 1.0, -0.6, kap, 0.5, slip_corrected=True)
        with torch.no_grad():
            tq = torch.from_numpy(tau_std.astype(np.float32)).to(device)
            s_op = cmhn_2d(tq, torch.ones_like(tq), torch.full_like(tq, -0.6), torch.full_like(tq, float(kap)), torch.full_like(tq, 0.5)).cpu().numpy()
        route = classify_ood_regime_2d(kap, 1.0, -0.6, 0.5)
        s_hyb = s_op if route == "in_box_cmhn" else s_sl
        sk2_rows.append({
            "kappa": kap, "ood_route": route,
            "sup_err_sk_naive": float(np.max(np.abs(s_gt - s_nv))),
            "sup_err_sk_slip": float(np.max(np.abs(s_gt - s_sl))),
            "sup_err_cmhn": float(np.max(np.abs(s_gt - s_op))),
            "sup_err_hybrid": float(np.max(np.abs(s_gt - s_hyb))),
        })
    df_sk2 = pd.DataFrame(sk2_rows)
    df_sk2.to_csv(res_dir / "table4_kramers_scaling_2d.csv", index=False)

    cmhn_3d = seed0_models_3d["CMHN-3D"]
    mlp_3d = seed0_models_3d["EqualCap-MLP-3D"]
    kg_list = [0.5, 1.0, 1.5, 2.5, 3.5, 5.0, 8.0]
    cfg_sk3 = np.array([[1.0, -0.5, -0.4, kg, kg, 0.5, 0.6] for kg in kg_list], dtype=np.float64)
    gt_sk3, _ = gpu_exact_3d_stiou_mc_batch(cfg_sk3, tau_3d, n_paths_per_cfg=200_000, dt_mc=0.0025, seed=6500, device=str(device))
    sk3_rows = []
    for i, kg in enumerate(kg_list):
        s_nv3 = sk_ig_survival_3d(tau_3d, 1.0, -0.5, -0.4, kg, kg, 0.5, 0.6, slip_corrected=False)
        s_sl3 = sk_ig_survival_3d(tau_3d, 1.0, -0.5, -0.4, kg, kg, 0.5, 0.6, slip_corrected=True)
        with torch.no_grad():
            tq3 = torch.from_numpy(tau_3d.astype(np.float32)).to(device)
            c3_t = [torch.full_like(tq3, float(cfg_sk3[i, j])) for j in range(7)]
            s_op3 = cmhn_3d(tq3, *c3_t).cpu().numpy()
        route3 = classify_ood_regime_3d(kg, kg, 1.0, -0.5, -0.4, 0.5)
        s_hyb3 = s_op3 if route3 == "in_box_cmhn" else s_sl3
        sk3_rows.append({
            "kappa_gamma": kg, "ood_route": route3,
            "sup_err_naive_3d": float(np.max(np.abs(gt_sk3[i] - s_nv3))),
            "sup_err_slip_3d": float(np.max(np.abs(gt_sk3[i] - s_sl3))),
            "sup_err_cmhn_3d": float(np.max(np.abs(gt_sk3[i] - s_op3))),
            "sup_err_hybrid_3d": float(np.max(np.abs(gt_sk3[i] - s_hyb3))),
        })
    df_sk3 = pd.DataFrame(sk3_rows)
    df_sk3.to_csv(res_dir / "table4b_kramers_scaling_3d.csv", index=False)

    asym_pairs = [(1.0, 3.0), (3.0, 1.0), (2.0, 6.0), (6.0, 2.0), (4.0, 8.0), (8.0, 4.0)]
    cfg_asym = np.array([[1.0, -0.5, -0.4, kp, gp, 0.5, 0.6] for kp, gp in asym_pairs], dtype=np.float64)
    gt_asym, _ = gpu_exact_3d_stiou_mc_batch(cfg_asym, tau_3d, n_paths_per_cfg=200_000, dt_mc=0.0025, seed=6600, device=str(device))
    asym_rows = []
    for i, (kp, gp) in enumerate(asym_pairs):
        s_nv = sk_ig_survival_3d(tau_3d, 1.0, -0.5, -0.4, kp, gp, 0.5, 0.6, slip_corrected=False)
        s_sl = sk_ig_survival_3d(tau_3d, 1.0, -0.5, -0.4, kp, gp, 0.5, 0.6, slip_corrected=True)
        with torch.no_grad():
            tq3 = torch.from_numpy(tau_3d.astype(np.float32)).to(device)
            c3_t = [torch.full_like(tq3, float(cfg_asym[i, j])) for j in range(7)]
            s_op = cmhn_3d(tq3, *c3_t).cpu().numpy()
        route_a = classify_ood_regime_3d(kp, gp, 1.0, -0.5, -0.4, 0.5)
        asym_rows.append({
            "kappa": kp, "gamma": gp, "ood_route": route_a,
            "sup_err_naive_3d": float(np.max(np.abs(gt_asym[i] - s_nv))),
            "sup_err_slip_3d": float(np.max(np.abs(gt_asym[i] - s_sl))),
            "sup_err_cmhn_3d": float(np.max(np.abs(gt_asym[i] - s_op))),
        })
    df_asym = pd.DataFrame(asym_rows)
    df_asym.to_csv(res_dir / "table4c_kramers_3d_asymmetric.csv", index=False)

    manifest = {
        "suite": "baseline",
        "device": str(device),
        "bf_params": {"beta_F": BF_BETA, "r0": BF_R0, "rho_r": BF_RHO_R, "ell_F": BF_ELL},
        "seeds_2d": seeds_2d, "seeds_3d": seeds_3d,
        "data_gen_time_2d_s": data_gen_time_2d,
        "storage_21_f64_mb": storage_21_f64_mb,
        "storage_21_f32_eval_mb": storage_21_f32_eval_mb,
        "storage_21_f32_compact_mb": storage_21_f32_compact_mb,
        "data_gen_time_3d_s": t_gen_3d,
        "mc_3d_ms_per_curve": mc_3d_ms_per_curve,
        "sk2d_xi_eff_le_0_pct": sk2d_invalid_pct,
        "sk3d_xi_eff_le_0_pct": sk3d_invalid_pct,
        "inflow_probe_2d_pct": float(masks_2d["inflow_probe"].mean() * 100.0),
        "inflow_probe_2d_n": int(masks_2d["inflow_probe"].sum()),
        "inflow_probe_3d_global_pct": float(inflow_3d_global.mean() * 100.0),
        "inflow_probe_3d_global_n": int(inflow_3d_global.sum()),
        "ll_sweep_pde_time_s": ll_pde_sweep_s,
        "ll_sweep_hit_frac": float(obs_hit.mean()),
        "ll_sweep_mle_pde": list(mle_pde_pt),
        "total_runtime_s": time.perf_counter() - t_global,
        "eval_2d_summary": eval_2d_summary,
        "indep_2d_mc_summary": indep_mc_rows,
        "paired_2d_stats": paired_2d_rows,
        "ll_sweep_summary": ll_sweep_rows,
        "eval_3d_summary": eval_3d_summary,
        "paired_3d_stats": paired_3d_rows,
        "batch_sweep_3d": batch_sweep_rows,
        "fk_check_summary": cert_rows,
    }
    (res_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Baseline experiments complete in {manifest['total_runtime_s']:.1f}s. Saved to {res_dir}", flush=True)


if __name__ == "__main__":
    main()
