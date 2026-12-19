"""Near-wall scaling, ablation, quantile, and Feynman-Kac analyses."""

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

import mpmath as mp
import numba as nb
import numpy as np
import pandas as pd
import scipy.optimize as spopt
import scipy.special as sps
import scipy.stats as spstats
import scipy.stats.qmc as qmc
import sympy as sp
import torch
import torch.nn as nn

nb.set_num_threads(min(12, nb.config.NUMBA_DEFAULT_NUM_THREADS))

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cmhn


# Helper: Exact Binomial / Clopper-Pearson & Quantile Utilities


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    lo = 0.0 if k <= 0 else float(spstats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k >= n else float(spstats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def clopper_pearson_one_sided_ub(k: int, n: int, alpha: float = 0.05) -> float:
    if k <= 0:
        return float(1.0 - (alpha ** (1.0 / n)))
    if k >= n:
        return 1.0
    return float(spstats.beta.ppf(1.0 - alpha, k + 1, n - k))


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


def order_stat_quantile_ci(sorted_hits: np.ndarray, alpha: float) -> Tuple[float, float, float]:
    n = len(sorted_hits)
    k = int(math.floor(alpha * n))
    k = min(max(k, 0), n - 1)
    k_lo = int(spstats.binom.ppf(0.025, n, alpha))
    k_hi = int(spstats.binom.ppf(0.975, n, alpha))
    k_lo = min(max(k_lo, 0), n - 1)
    k_hi = min(max(k_hi, 0), n - 1)
    q_pt = float(sorted_hits[k])
    q_lo = float(sorted_hits[k_lo])
    q_hi = float(sorted_hits[k_hi])
    return (
        float("nan") if math.isinf(q_pt) else q_pt,
        float("nan") if math.isinf(q_lo) else q_lo,
        float("nan") if math.isinf(q_hi) else q_hi,
    )


def paired_unit_stats(a: np.ndarray, b: np.ndarray, label: str, unit: str) -> Dict[str, float | str | int]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    m = float(diff.mean())
    sd = float(diff.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 0 else 0.0
    t_crit = float(spstats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    t_stat, p_val = spstats.ttest_rel(a, b) if (n > 1 and sd > 1e-15) else (0.0, 1.0)
    return {
        "comparison": label, "unit": unit, "n_units": n,
        "mean_a": float(np.mean(a)), "mean_b": float(np.mean(b)),
        "mean_diff": m, "se_diff": se,
        "ci95_low": m - t_crit * se, "ci95_high": m + t_crit * se,
        "t_stat": float(t_stat), "p_value": float(p_val),
    }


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

    has_neg_curve = np.any(p_bins < -1e-6, axis=1)
    zero_mass_inf_kl_curve = (~has_neg_curve) & np.any((p_bins <= 0.0) & (r_bins > 0.0), axis=1)
    undef_kl_curve = np.any((p_bins <= 0.0) & (r_bins > 0.0), axis=1)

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
        "neg_mass_curve_pct": float(np.mean(has_neg_curve) * 100.0),
        "zero_mass_inf_kl_curve_pct": float(np.mean(zero_mass_inf_kl_curve) * 100.0),
        "undef_raw_kl_curve_pct": float(np.mean(undef_kl_curve) * 100.0),
        "raw_bin_tv": raw_tv,
        "eps_bin_kl": eps_kl,
    }


# 1. Numba Float64 Exact-Transition Continuous Hitting-Time Samplers


@nb.njit(inline="always", fastmath=False)
def _splitmix64(x: np.uint64) -> np.uint64:
    x = np.uint64(x + np.uint64(0x9E3779B97F4A7C15))
    z = x
    z = np.uint64((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9))
    z = np.uint64((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB))
    return np.uint64(z ^ (z >> np.uint64(31)))


@nb.njit(inline="always", fastmath=False)
def _rand_u01(state: np.uint64) -> Tuple[np.uint64, float]:
    state = _splitmix64(state)
    u = (float(state >> np.uint64(11)) + 0.5) * (1.0 / 9007199254740992.0)
    return state, u


@nb.njit(inline="always", fastmath=False)
def _randn_pair(state: np.uint64) -> Tuple[np.uint64, float, float]:
    state, u1 = _rand_u01(state)
    state, u2 = _rand_u01(state)
    r = math.sqrt(-2.0 * math.log(u1))
    ang = 6.2831853071795864769 * u2
    return state, r * math.cos(ang), r * math.sin(ang)


@nb.njit(inline="always", fastmath=False)
def _hermite_first_root(xi0: float, xi1: float, u0: float, u1: float, h: float) -> float:
    """
    Return earliest crossing fraction s in [0, 1] of cubic Hermite interpolant p(s) <= 0
    given xi0 > 0, or -1.0 if no crossing occurs on [0, 1].
    """
    d0 = -h * u0
    d1 = -h * u1
    a2 = 3.0 * (xi1 - xi0) - 2.0 * d0 - d1
    a3 = 2.0 * (xi0 - xi1) + d0 + d1

    has_turn = False
    s_star = 1.0
    if u0 > 0.0:
        disc = a2 * a2 - 3.0 * a3 * d0
        if disc >= 0.0:
            if abs(a3) > 1e-14:
                s_cand = (-a2 + math.sqrt(disc)) / (3.0 * a3)
            elif abs(a2) > 1e-14:
                s_cand = -d0 / (2.0 * a2)
            else:
                s_cand = -1.0
            if 0.0 < s_cand < 1.0:
                p_star = ((a3 * s_cand + a2) * s_cand + d0) * s_cand + xi0
                if p_star <= 0.0:
                    has_turn = True
                    s_star = s_cand

    if not has_turn and xi1 > 0.0:
        return -1.0

    lo = 0.0
    hi = s_star if has_turn else 1.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        val = ((a3 * mid + a2) * mid + d0) * mid + xi0
        if val <= 0.0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


@nb.njit(parallel=True, fastmath=False)
def numba_exact_2d_fpt_samples(
    xi0: float, u0: float, kappa: float, mu: float,
    e_k: float, a_k: float, l11: float, l21: float, l22: float,
    dt: float, n_steps: int, n_paths: int, seed: np.uint64,
) -> np.ndarray:
    hits = np.full(n_paths, np.inf, dtype=np.float64)
    if xi0 <= 0.0 and u0 >= 0.0:
        hits[:] = 0.0
        return hits
    for p in nb.prange(n_paths):
        st = _splitmix64(np.uint64(seed + np.uint64(p) * np.uint64(0xD1B54A32D192ED03)))
        xi = xi0
        u = u0
        for step in range(1, n_steps + 1):
            st, z1, z2 = _randn_pair(st)
            u_next = mu + (u - mu) * e_k + (l21 * z1 + l22 * z2)
            xi_next = xi - mu * dt - (u - mu) * a_k - l11 * z1
            if xi_next <= 0.0 or (u > 0.0 and u_next < 0.0):
                s_root = _hermite_first_root(xi, xi_next, u, u_next, dt)
                if s_root >= 0.0:
                    hits[p] = (float(step - 1) + s_root) * dt
                    break
            xi = xi_next
            u = u_next
    return hits


@nb.njit(parallel=True, fastmath=False)
def numba_exact_3d_fpt_samples(
    xi0: float, u0: float, m0: float,
    Phi: np.ndarray, b_sh: np.ndarray, L_ch: np.ndarray,
    dt: float, n_steps: int, n_paths: int, seed: np.uint64,
) -> np.ndarray:
    hits = np.full(n_paths, np.inf, dtype=np.float64)
    if xi0 <= 0.0 and u0 >= 0.0:
        hits[:] = 0.0
        return hits
    p00, p01, p02 = Phi[0, 0], Phi[0, 1], Phi[0, 2]
    p10, p11, p12 = Phi[1, 0], Phi[1, 1], Phi[1, 2]
    p20, p21, p22 = Phi[2, 0], Phi[2, 1], Phi[2, 2]
    b0, b1, b2 = b_sh[0], b_sh[1], b_sh[2]
    l00 = L_ch[0, 0]
    l10, l11 = L_ch[1, 0], L_ch[1, 1]
    l20, l21, l22 = L_ch[2, 0], L_ch[2, 1], L_ch[2, 2]
    for p in nb.prange(n_paths):
        st = _splitmix64(np.uint64(seed + np.uint64(p) * np.uint64(0x94D049BB133111EB)))
        xi, u, m = xi0, u0, m0
        for step in range(1, n_steps + 1):
            st, z0, z1 = _randn_pair(st)
            st, z2, _ = _randn_pair(st)
            xi_next = p00 * xi + p01 * u + p02 * m + b0 + l00 * z0
            u_next = p10 * xi + p11 * u + p12 * m + b1 + l10 * z0 + l11 * z1
            m_next = p20 * xi + p21 * u + p22 * m + b2 + l20 * z0 + l21 * z1 + l22 * z2
            if xi_next <= 0.0 or (u > 0.0 and u_next < 0.0):
                s_root = _hermite_first_root(xi, xi_next, u, u_next, dt)
                if s_root >= 0.0:
                    hits[p] = (float(step - 1) + s_root) * dt
                    break
            xi, u, m = xi_next, u_next, m_next
    return hits


def run_exact_2d_hits(xi0: float, u0: float, kappa: float, mu: float, T_max: float, dt: float, n_paths: int, seed: int) -> np.ndarray:
    e_k, a_k, c_xx, c_xu, c_uu = cmhn.exact_iou_transition_params(kappa, mu, dt)
    l11 = math.sqrt(max(c_xx, 1e-30))
    l21 = c_xu / l11
    l22 = math.sqrt(max(c_uu - l21 * l21, 1e-30))
    n_steps = int(math.ceil(T_max / dt))
    return numba_exact_2d_fpt_samples(xi0, u0, kappa, mu, e_k, a_k, l11, l21, l22, dt, n_steps, n_paths, np.uint64(seed))


def run_exact_3d_hits(xi0: float, u0: float, m0: float, kappa: float, gamma: float, mu: float, sm: float, T_max: float, dt: float, n_paths: int, seed: int) -> np.ndarray:
    Phi, b_sh, L_ch = cmhn.exact_3d_stiou_van_loan(kappa, gamma, mu, sm, dt)
    n_steps = int(math.ceil(T_max / dt))
    return numba_exact_3d_fpt_samples(xi0, u0, m0, Phi, b_sh, L_ch, dt, n_steps, n_paths, np.uint64(seed))


# 2. Single-Scale Matched Models (CMHN-Macro16 and CMHN-3D-Macro16)


class CMHN2DMacro16(cmhn.CMHN2D):
    """Exact parameter-matched single-scale control: k_macro=16, k_ball=0, identical B_F & features."""

    def __init__(self, hidden: int = 96, use_bf: bool = True, use_c0: bool = True):
        nn.Module.__init__(self)
        self.k_macro = 16
        self.k_ball = 0
        self.n_basis = 16
        self.use_bf = use_bf
        self.use_c0 = use_c0
        self.symmetric_bc = False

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
            lin.bias[1 + 2 * self.n_basis : 1 + 3 * self.n_basis].copy_(torch.linspace(-2.2, 2.2, self.k_macro))
        self.sp = nn.Softplus(beta=1.0)
        self.sp4 = nn.Softplus(beta=4.0)


class CMHN3DMacro16(cmhn.CMHN3D):
    """Exact parameter-matched single-scale 3D control: k_macro=16, k_ball=0, identical B_F & features."""

    def __init__(self, hidden: int = 128, use_bf: bool = True):
        nn.Module.__init__(self)
        self.k_macro = 16
        self.k_ball = 0
        self.n_basis = 16
        self.use_bf = use_bf
        self.symmetric_bc = False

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
            lin.bias[1 + 2 * self.n_basis : 1 + 3 * self.n_basis].copy_(torch.linspace(-2.2, 2.2, self.k_macro))
        self.sp = nn.Softplus(beta=1.0)
        self.sp4 = nn.Softplus(beta=4.0)


def train_2d_custom_single_seed(
    model: nn.Module,
    sol_gpu: torch.Tensor, den_gpu: torch.Tensor,
    sol_in_gpu: torch.Tensor, den_in_gpu: torch.Tensor,
    tau_gpu: torch.Tensor, xi_gpu: torch.Tensor, u_gpu: torch.Tensor, u_in_gpu: torch.Tensor,
    ks_gpu: torch.Tensor, ms_gpu: torch.Tensor,
    device: torch.device, seed: int, use_dens: bool = True, n_steps: int = 1500, lam_dens: float = 0.05,
) -> Tuple[nn.Module, float]:
    torch.manual_seed(seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 101)

    n_p, n_t, n_x, n_u = sol_gpu.shape
    n_uin = len(u_in_gpu)
    ix_near = torch.where(xi_gpu <= 0.35)[0]
    it_early = torch.where(tau_gpu <= 0.50)[0]

    opt = torch.optim.AdamW(model.parameters(), lr=3.0e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1e-4)

    t0 = time.perf_counter()
    for _ in range(n_steps):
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

        if use_dens:
            pred, pred_f = model.forward_with_density(bt, bx, bu, bk, bm)
            loss = torch.mean((pred - by) ** 2)
            d_mask = (bt >= 0.05) & (bf_gt <= 5.0)
            if d_mask.any():
                loss = loss + lam_dens * torch.mean((pred_f[d_mask] - bf_gt[d_mask]) ** 2)
        else:
            pred = model(bt, bx, bu, bk, bm)
            loss = torch.mean((pred - by) ** 2)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

    if device.type == "cuda":
        torch.cuda.synchronize()
    model.eval()
    return model, time.perf_counter() - t0


def train_3d_custom_single_seed(
    model: nn.Module,
    cfg_tr_gpu: torch.Tensor, surv_tr_gpu: torch.Tensor, tau_3d_gpu: torch.Tensor,
    tr_tau: np.ndarray, tr_cfg: np.ndarray, tr_y: np.ndarray,
    device: torch.device, seed: int, use_int: bool = True, n_steps: int = 1600, lam_int: float = 0.10,
) -> Tuple[nn.Module, float]:
    torch.manual_seed(seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 202)

    tr_tau_g = torch.from_numpy(tr_tau).to(device)
    tr_cfg_g = torch.from_numpy(tr_cfg).to(device)
    tr_y_g = torch.from_numpy(tr_y).to(device)
    n_total = len(tr_y)
    near_idx = torch.where((tr_cfg_g[:, 0] <= 0.30) & (tr_tau_g <= 0.50))[0]
    n_curves, n_t3 = surv_tr_gpu.shape

    opt = torch.optim.AdamW(model.parameters(), lr=3.0e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1e-4)

    t0 = time.perf_counter()
    for _ in range(n_steps):
        idx1 = torch.randint(0, n_total, (3072,), generator=gen, device=device)
        idx2 = near_idx[torch.randint(0, len(near_idx), (1024,), generator=gen, device=device)]
        idx = torch.cat([idx1, idx2])
        bt = tr_tau_g[idx]
        bc = tr_cfg_g[idx]
        by = tr_y_g[idx]
        bx, bu, bm_s, bk, bg, bmu, bsm = [bc[:, j] for j in range(7)]

        pred = model(bt, bx, bu, bm_s, bk, bg, bmu, bsm)
        loss = torch.mean((pred - by) ** 2)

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

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

    if device.type == "cuda":
        torch.cuda.synchronize()
    model.eval()
    return model, time.perf_counter() - t0


# 3. Closed-Form Spatial L^1 Bound Verification (SymPy and 50-digit mpmath)


def verify_elementary_l1_and_boundary() -> Dict:
    mp.mp.dps = 50
    beta = mp.mpf("0.18")
    r0 = mp.mpf("1.5")
    rho = mp.mpf("1.5")
    ell = mp.mpf("0.025")
    xistar = 2 * ell
    umax = mp.mpf("6.5")
    tau_max = mp.mpf("4.0")
    ximax = mp.mpf("9.0")
    q0 = beta * mp.exp(-2)

    # 1. Exact SymPy verification of residual split & derivatives of B_F
    t_s, xi_s, u_s, m_s, kap_s, gam_s, mu_s, sm_s = sp.symbols("t xi u m kappa gamma mu sigma_m", positive=True)
    Lam = sp.Function("Lambda")(t_s, xi_s, u_s, m_s)
    B = sp.Function("B")(t_s, xi_s, u_s)
    S = sp.exp(-Lam - B)
    g = sp.exp(-Lam)

    def op_R(f):
        return (
            sp.diff(f, t_s) + u_s * sp.diff(f, xi_s)
            - kap_s * (m_s - u_s) * sp.diff(f, u_s) - gam_s * (mu_s - m_s) * sp.diff(f, m_s)
            - sp.Rational(1, 2) * sp.diff(f, u_s, 2)
            - sp.Rational(1, 2) * (sm_s ** 2) * sp.diff(f, m_s, 2)
        )

    res_diff = sp.simplify(
        op_R(S) - (
            sp.exp(-B) * op_R(g)
            + S * (
                -sp.diff(B, t_s) - u_s * sp.diff(B, xi_s)
                + (kap_s * (m_s - u_s) - sp.diff(Lam, u_s)) * sp.diff(B, u_s)
                + sp.Rational(1, 2) * sp.diff(B, u_s, 2)
                - sp.Rational(1, 2) * (sp.diff(B, u_s) ** 2)
            )
        )
    )
    assert res_diff == 0

    # 2. Symbolic verification of M_{chi,2} := sup_{r>r0} |r^2 chi''(r) + 6 r chi'(r) + 6 chi(r)|
    r = sp.Symbol("r", positive=True)
    # Parameterize r = r0 + rho * y = r0 * (1 + y) for rho = r0 = 3/2, y > 0
    y = sp.Symbol("y", positive=True)
    chi_y = y ** 3 / (y ** 3 + 1)
    # Since r = r0*(1+y), dr/dy = r0 => r chi'(r) = (1+y) chi_y'(y), r^2 chi''(r) = (1+y)^2 chi_y''(y)
    d1_y = sp.simplify(sp.diff(chi_y, y))
    d2_y = sp.simplify(sp.diff(d1_y, y))
    g2_y = sp.together((1 + y) ** 2 * d2_y + 6 * (1 + y) * d1_y + 6 * chi_y)
    # Check exact numerator of (12 - g2_y) to prove g2_y <= 12 algebraically for all y > 0
    diff12_num, diff12_den = sp.fraction(sp.together(12 - g2_y))
    diff12_num_exp = sp.expand(diff12_num)
    g2_num, g2_den = sp.fraction(g2_y)
    g2_num_exp = sp.expand(g2_num)
    print(f"  g2(y) num = {g2_num_exp} / {sp.factor(g2_den)}", flush=True)
    print(f"  12 - g2(y) num = {diff12_num_exp}", flush=True)

    # Numerical check on dense grid y in (0, 1000)
    f_g2 = sp.lambdify(y, g2_y, "numpy")
    ys = np.concatenate([np.linspace(1e-6, 10.0, 200_000), np.geomspace(10.0, 1e4, 50_000)])
    g2_vals = f_g2(ys)
    g2_min, g2_max = float(g2_vals.min()), float(g2_vals.max())
    assert g2_min >= -1e-12 and g2_max < 12.0, f"Unexpected g2 range: [{g2_min}, {g2_max}]"

    # Elementary AM-GM / polynomial positivity bound: check if 12 - g2(y) > 0 for all y > 0 via Sturm/real roots
    poly_12 = sp.Poly(diff12_num_exp, y)
    real_pos_roots = [rt for rt in sp.real_roots(poly_12) if rt > 0]
    assert len(real_pos_roots) == 0, f"Found positive roots for 12 - g2(y): {real_pos_roots}"
    # Also verify non-negativity of g2(y) on y > 0
    poly_g2 = sp.Poly(g2_num_exp, y)
    real_pos_roots_g2 = [rt for rt in sp.real_roots(poly_g2) if rt > 0]
    assert len(real_pos_roots_g2) == 0, f"Found positive roots for g2(y): {real_pos_roots_g2}"

    # 3. Elementary closed-form term-by-term bounds (50-digit mpmath)
    M2_elem = mp.mpf("12")
    M2_exact = mp.mpf(str(g2_max))
    B_adv = (umax ** 2) / 2
    B_dt = (umax ** 2) / (2 * r0)
    B_d2u_elem = (beta * M2_elem / 2) * (
        (umax ** 2 / 2) * mp.log((r0 + rho) / r0)
        + tau_max / (q0 * (r0 + rho))
        + (umax ** 2 / 2) * (ell / xistar) * mp.exp(-xistar / ell)
    )
    B_d2u_exact = B_d2u_elem * (M2_exact / M2_elem)
    B_du2_elem = B_d2u_elem
    B_du2_exact = B_d2u_exact
    C_core_elem = B_dt + B_adv + B_d2u_elem + B_du2_elem
    C_core_exact = B_dt + B_adv + B_d2u_exact + B_du2_exact
    C_bu_two_zone = xistar + beta * (umax ** 3) * (ell / xistar) * mp.exp(-xistar / ell)
    C_bu_trivial = ximax

    # 4. Direct numerical 2D quadrature verification of actual integrals at t in {0.05, 0.5, 1.0, 4.0}
    quad_checks = []
    for tv in (0.05, 0.5, 1.0, 4.0):
        # Integrate in (r, u) over r in [1.5, 2000], u in [0, umax], keeping xi = tv*u/r < ximax
        r_g = np.geomspace(1.500001, 2000.0, 1200)
        u_g = np.linspace(1e-5, float(umax), 400)
        R, U = np.meshgrid(r_g, u_g, indexing="ij")
        XI = tv * U / R
        mask = XI < float(ximax)
        RM = np.maximum(R - 1.5, 0.0)
        denom = RM ** 3 + 1.5 ** 3
        chi_v = (RM ** 3) / denom
        dchi_v = 3.0 * (1.5 ** 3) * (RM ** 2) / (denom ** 2)
        d2chi_v = 6.0 * (1.5 ** 3) * RM * (1.5 ** 3 - 2.0 * RM ** 3) / (denom ** 3)
        expx = np.exp(-XI / 0.025)
        bf = 0.18 * chi_v * (U ** 3 / XI) * expx
        ebf = np.exp(-np.minimum(bf, 700.0))
        jac = tv * U / (R ** 2)

        dt_bf = 0.18 * dchi_v * (U ** 4 / (XI ** 2)) * expx
        adv_bf = 0.18 * (R * dchi_v + (1.0 + XI / 0.025) * chi_v) * (U ** 4 / (XI ** 2)) * expx
        du_bf = 0.18 * (R * dchi_v + 3.0 * chi_v) * (U ** 2 / XI) * expx
        d2u_bf = 0.18 * (R ** 2 * d2chi_v + 6.0 * R * dchi_v + 6.0 * chi_v) * (U / XI) * expx

        i_dt = float(np.trapz(np.trapz(np.where(mask, dt_bf * ebf * jac, 0.0), u_g, axis=1), r_g))
        i_adv = float(np.trapz(np.trapz(np.where(mask, adv_bf * ebf * jac, 0.0), u_g, axis=1), r_g))
        i_du = float(np.trapz(np.trapz(np.where(mask, du_bf * ebf * jac, 0.0), u_g, axis=1), r_g))
        i_d2u = float(np.trapz(np.trapz(np.where(mask, 0.5 * np.abs(d2u_bf) * ebf * jac, 0.0), u_g, axis=1), r_g))
        i_du2 = float(np.trapz(np.trapz(np.where(mask, 0.5 * (du_bf ** 2) * ebf * jac, 0.0), u_g, axis=1), r_g))
        assert i_dt <= float(B_dt) + 5e-3 and i_adv <= float(B_adv) + 5e-3
        assert i_du <= float(C_bu_two_zone) + 5e-3 and i_d2u <= float(B_d2u_elem) + 5e-3 and i_du2 <= float(B_du2_elem) + 5e-3
        assert i_du2 <= i_d2u + 5e-3
        quad_checks.append({
            "t": tv, "int_dt": i_dt, "int_adv": i_adv, "int_du": i_du,
            "int_half_d2u": i_d2u, "int_half_du2": i_du2,
            "core_sum": i_dt + i_adv + i_d2u + i_du2,
        })

    # 5. Symbolic short-time covariance determinant for 2D (d_eff=2) and 3D (d_eff=5/2)
    s_sym, ks, gs, sms = sp.symbols("s kappa gamma sigma_m", positive=True)
    A2 = sp.Matrix([[0, -1], [0, -ks]])
    Q2 = sp.Matrix([[0, 0], [0, 1]])
    C2 = [Q2]
    for _ in range(5):
        C2.append(sp.expand(A2 * C2[-1] + C2[-1] * A2.T))
    Sig2 = sum((C2[k] * s_sym ** (k + 1) / sp.factorial(k + 1) for k in range(len(C2))), sp.zeros(2, 2))
    det2_lead = sp.series(Sig2.det(), s_sym, 0, 6).removeO()

    A3 = sp.Matrix([[0, -1, 0], [0, -ks, ks], [0, 0, -gs]])
    Q3 = sp.Matrix([[0, 0, 0], [0, 1, 0], [0, 0, sms ** 2]])
    C3 = [Q3]
    for _ in range(6):
        C3.append(sp.expand(A3 * C3[-1] + C3[-1] * A3.T))
    Sig3 = sum((C3[k] * s_sym ** (k + 1) / sp.factorial(k + 1) for k in range(len(C3))), sp.zeros(3, 3))
    det3_lead = sp.series(Sig3.det(), s_sym, 0, 7).removeO()

    # 6. Unit test of CMHN2D forward & backward finite gradients at inflow boundary (xi=0, u<0)
    torch.manual_seed(20261216)
    mdl_test = cmhn.CMHN2D(use_bf=True, use_c0=True, symmetric_bc=False).double()
    t_b = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64, requires_grad=True)
    x_b = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64, requires_grad=True)
    u_b = torch.tensor([-0.8, -0.3, -1.5], dtype=torch.float64, requires_grad=True)
    k_b = torch.tensor([0.75, 1.2, 2.0], dtype=torch.float64)
    m_b = torch.tensor([0.35, 0.1, -0.2], dtype=torch.float64)
    s_out, f_out = mdl_test.forward_with_density(t_b, x_b, u_b, k_b, m_b)
    loss_b = (s_out.sum() + f_out.sum())
    loss_b.backward()
    all_param_grads_finite = all(bool(torch.isfinite(p.grad).all().item()) for p in mdl_test.parameters() if p.grad is not None)
    bdy_unit = {
        "surv_finite": bool(torch.isfinite(s_out).all().item()),
        "dens_finite": bool(torch.isfinite(f_out).all().item()),
        "input_grads_finite": bool(torch.isfinite(t_b.grad).all().item() and torch.isfinite(x_b.grad).all().item() and torch.isfinite(u_b.grad).all().item()),
        "param_grads_finite": all_param_grads_finite,
        "surv_values": [float(v) for v in s_out.detach().numpy()],
    }
    assert all([bdy_unit["surv_finite"], bdy_unit["dens_finite"], bdy_unit["input_grads_finite"], bdy_unit["param_grads_finite"]])

    return {
        "residual_identity_verified": True,
        "g2_polynomial_positive_everywhere": True,
        "g2_le_12_proved_by_sturm_no_positive_roots": True,
        "g2_min": g2_min,
        "g2_max_exact": g2_max,
        "M_chi2_elementary": 12,
        "B_adv": float(B_adv),
        "B_dt": float(B_dt),
        "B_d2u_elem_M12": float(B_d2u_elem),
        "B_du2_elem_M12": float(B_du2_elem),
        "C_B_core_elem_M12_exact": float(C_core_elem),
        "C_B_core_elem_M12_ceil": int(math.ceil(float(C_core_elem))),
        "C_B_core_exact_M11p42": float(C_core_exact),
        "C_B_core_exact_ceil": int(math.ceil(float(C_core_exact))),
        "C_B_u_two_zone": float(C_bu_two_zone),
        "C_B_u_ceil": 3.40,
        "C_B_u_no_split_xi_max": float(C_bu_trivial),
        "quadrature_verification": quad_checks,
        "det_Sigma_2d": str(det2_lead),
        "det_Sigma_3d": str(det3_lead),
        "d_eff_2d": 2,
        "d_eff_3d": 2.5,
        "inflow_boundary_xi0_grad_unit_test": bdy_unit,
    }


# 4. Unified 2D & 3D Feynman-Kac Error Estimator (Single Stream per Case + Both Errors)


def unified_fk_2d_case(
    models: Dict[str, nn.Module],
    case_id: str,
    kappa: float, mu: float, xi0: float, u0: float,
    tau_eval: np.ndarray, device: torch.device,
    n_paths: int = 10_000, dt_fine: float = 0.00125,
    xi_max: float = 9.0, u_max: float = 6.5, seed: int = 810,
    run_step_halving: bool = False,
) -> Tuple[List[Dict], List[Dict], Dict[str, np.ndarray]]:
    """
    Evaluate Theorem 2 discrete-path estimator at all horizons in tau_eval using ONE
    shared exact-transition path ensemble per case (eliminating any Case_3 exit mismatch),
    and optionally perform coupled step-halving on the exact same trajectory ensemble.
    """
    t0_case = time.perf_counter()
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
            u_p[s] = mu + (up - mu) * e_k + (l21 * z1 + l22 * z2)
            xi_p[s] = xp - mu * dt_fine - (up - mu) * a_k - (l11 * z1)

    # Stopping indices at strides (4 -> dt=0.005) and optionally (2, 1)
    strides_needed = (4, 2, 1) if run_step_halving else (4,)
    stop_info = {}
    with torch.no_grad():
        for sp_stride in strides_needed:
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

    # High-precision 400k MC reference at tau_eval
    s_ref, _ = cmhn.gpu_exact_iou_mc_survival(
        kappa, mu, xi0, u0, tau_eval, n_paths=400_000, dt_mc=5e-4, seed=91000 + seed, device=str(device)
    )

    z_pt = float(sps.ndtri(0.95))
    n_pos = len(tau_eval) - 1
    z_sim = float(sps.ndtri(1.0 - 0.05 / n_pos))

    # Grid-sampled max residual diagnostic on interior grid for each model
    gx = torch.linspace(0.02, xi_max, 45, device=device)
    gu = torch.linspace(-u_max, u_max, 45, device=device)
    GX, GU = torch.meshgrid(gx, gu, indexing="ij")
    gx_f, gu_f = GX.ravel(), GU.ravel()

    summary_rows = []
    sh_rows = []
    curve_bundle: Dict[str, np.ndarray] = {"tau_eval": tau_eval.copy()}

    hit_s4, box_s4, dt4, _ = stop_info[4]
    for m_lbl, mdl in models.items():
        t_m0 = time.perf_counter()
        with torch.no_grad():
            t_ev = torch.from_numpy(tau_eval.astype(np.float32)).to(device)
            s_pred = mdl(
                t_ev, torch.full_like(t_ev, xi0), torch.full_like(t_ev, u0),
                torch.full_like(t_ev, kappa), torch.full_like(t_ev, mu),
            ).cpu().numpy().astype(np.float64)
        err_vs_mc = np.abs(s_pred - s_ref)

        fk_mean = np.zeros(len(tau_eval), dtype=np.float64)
        fk_ucl_pt = np.zeros(len(tau_eval), dtype=np.float64)
        fk_ucl_sim = np.zeros(len(tau_eval), dtype=np.float64)
        res_int_arr = np.zeros(len(tau_eval), dtype=np.float64)
        delta_r_arr = np.zeros(len(tau_eval), dtype=np.float64)
        outer_cnt_arr = np.zeros(len(tau_eval), dtype=np.int64)
        grid_max_arr = np.zeros(len(tau_eval), dtype=np.float64)

        for ti in range(1, len(tau_eval)):
            T_h = float(tau_eval[ti])
            m_st = int(round(T_h / dt4))
            acc = torch.zeros(n_paths, dtype=torch.float32, device=device)
            stop_s = torch.minimum(torch.minimum(hit_s4, box_s4), torch.full_like(hit_s4, m_st))
            for se in range(0, m_st, 4):
                s_mid = min(se + 2, m_st)
                act = s_mid < stop_s
                if not act.any():
                    break
                dt_seg = min(4, m_st - se) * dt4
                rem_t = max(T_h - (se + 0.5 * min(4, m_st - se)) * dt4, 1e-3)
                idx_f = s_mid * 4
                xs = torch.clamp(xi_p[idx_f, act], min=1e-3, max=xi_max)
                us = torch.clamp(u_p[idx_f, act], min=-u_max, max=u_max)
                res_s = cmhn.compute_pde_residual_2d(
                    mdl, torch.full_like(xs, float(rem_t)), xs, us,
                    torch.full_like(xs, float(kappa)), torch.full_like(xs, float(mu)),
                ).detach()
                acc[act] += torch.abs(res_s) * dt_seg
            outer_ind = ((box_s4 <= m_st) & (box_s4 <= hit_s4)).float()
            y_tot = (acc + outer_ind).cpu().numpy().astype(np.float64)
            r_np = acc.cpu().numpy().astype(np.float64)
            o_np = outer_ind.cpu().numpy().astype(np.float64)
            ym = float(y_tot.mean())
            yse = float(y_tot.std(ddof=1) / math.sqrt(n_paths))
            fk_mean[ti] = ym
            fk_ucl_pt[ti] = ym + z_pt * yse
            fk_ucl_sim[ti] = ym + z_sim * yse
            res_int_arr[ti] = float(r_np.mean())
            delta_r_arr[ti] = float(o_np.mean())
            outer_cnt_arr[ti] = int(round(o_np.sum()))

            res_g = cmhn.compute_pde_residual_2d(
                mdl, torch.full_like(gx_f, float(T_h)), gx_f, gu_f,
                torch.full_like(gx_f, float(kappa)), torch.full_like(gx_f, float(mu)),
            ).detach()
            grid_max_arr[ti] = float(torch.max(torch.abs(res_g)).item()) * T_h

        ratios = fk_ucl_pt[1:] / np.maximum(err_vs_mc[1:], 1e-6)
        cov_pt = float(np.mean(fk_ucl_pt[1:] >= err_vs_mc[1:]) * 100.0)
        cov_sim = float(np.mean(fk_ucl_sim[1:] >= err_vs_mc[1:]) * 100.0)
        max_cnt = int(outer_cnt_arr[1:].max())
        summary_rows.append({
            "dim": "2D", "case_id": case_id, "model": m_lbl,
            "params": f"({kappa:.2f},{mu:.2f},{xi0:.1f},{u0:.1f})",
            "mean_err_vs_mc": float(err_vs_mc[1:].mean()),
            "max_err_vs_mc": float(err_vs_mc[1:].max()),
            "mean_res_int": float(res_int_arr[1:].mean()),
            "max_outer_exits": max_cnt,
            "max_delta_r": float(delta_r_arr[1:].max()),
            "max_delta_r_cp95_ub": clopper_pearson_one_sided_ub(max_cnt, n_paths, 0.05),
            "max_fk_ucl95_pt": float(fk_ucl_pt[1:].max()),
            "max_fk_ucl95_sim": float(fk_ucl_sim[1:].max()),
            "median_bound_err_ratio": float(np.median(ratios)),
            "max_grid_res_diag": float(grid_max_arr[1:].max()),
            "cov_pt_pct": cov_pt,
            "cov_sim_pct": cov_sim,
            "runtime_s": time.perf_counter() - t_m0,
        })
        m_tag = "pde" if "PDE" in m_lbl else "cmhn"
        curve_bundle[f"{case_id}_{m_tag}_err"] = err_vs_mc
        curve_bundle[f"{case_id}_{m_tag}_ucl_pt"] = fk_ucl_pt
        curve_bundle[f"{case_id}_{m_tag}_ucl_sim"] = fk_ucl_sim
        curve_bundle[f"{case_id}_{m_tag}_grid_max"] = grid_max_arr

        if run_step_halving:
            # Coupled step-halving at T_max on the EXACT SAME path ensemble xi_p, u_p
            configs_eval = [
                (4, 4, 1e-3, "dt=0.005_dq=0.020"),
                (2, 4, 1e-3, "dt=0.0025_dq=0.010"),
                (1, 4, 1e-3, "dt=0.00125_dq=0.005"),
                (1, 4, 1e-5, "dt=0.00125_dq=0.005_xfloor1e-5"),
            ]
            y_by_tag, r_by_tag, o_by_tag = {}, {}, {}
            for sp_stride, q_stride, xf, tag in configs_eval:
                hs, bs, dt_e, _ = stop_info[sp_stride]
                m_st = int(round(T_max / dt_e))
                acc = torch.zeros(n_paths, dtype=torch.float32, device=device)
                stop_s = torch.minimum(torch.minimum(hs, bs), torch.full_like(hs, m_st))
                for se in range(0, m_st, q_stride):
                    s_mid = min(se + q_stride // 2, m_st)
                    act = s_mid < stop_s
                    if not act.any():
                        break
                    dt_seg = min(q_stride, m_st - se) * dt_e
                    rem_t = max(T_max - (se + 0.5 * min(q_stride, m_st - se)) * dt_e, 1e-3)
                    idx_f = s_mid * sp_stride
                    xs = torch.clamp(xi_p[idx_f, act], min=xf, max=xi_max)
                    us = torch.clamp(u_p[idx_f, act], min=-u_max, max=u_max)
                    res_s = cmhn.compute_pde_residual_2d(
                        mdl, torch.full_like(xs, float(rem_t)), xs, us,
                        torch.full_like(xs, float(kappa)), torch.full_like(xs, float(mu)),
                    ).detach()
                    acc[act] += torch.abs(res_s) * dt_seg
                outer_ind = ((bs <= m_st) & (bs <= hs)).float()
                y_by_tag[tag] = (acc + outer_ind).cpu().numpy().astype(np.float64)
                r_by_tag[tag] = acc.cpu().numpy().astype(np.float64)
                o_by_tag[tag] = outer_ind.cpu().numpy().astype(np.float64)
            base_tag = "dt=0.005_dq=0.020"
            for sp_stride, q_stride, xf, tag in configs_eval:
                yc, rc, oc = y_by_tag[tag], r_by_tag[tag], o_by_tag[tag]
                db = yc - y_by_tag[base_tag]
                cnt = int(round(oc.sum()))
                sh_rows.append({
                    "case_id": case_id, "model": m_lbl, "config": tag,
                    "res_int_mean": float(rc.mean()), "res_int_se": float(rc.std(ddof=1) / math.sqrt(n_paths)),
                    "outer_exits_count": cnt, "delta_r_mean": float(oc.mean()),
                    "delta_r_cp95_ub": clopper_pearson_one_sided_ub(cnt, n_paths, 0.05),
                    "paired_shift_vs_coarse": float(db.mean()),
                    "paired_mcse_vs_coarse": float(db.std(ddof=1) / math.sqrt(n_paths)),
                })

    print(f"  [FK-2D] {case_id} done in {time.perf_counter() - t0_case:.1f}s (max exits={max_cnt})", flush=True)
    return summary_rows, sh_rows, curve_bundle


def unified_fk_3d_case(
    models: Dict[str, nn.Module],
    case_id: str,
    cfg: Tuple[float, float, float, float, float, float, float],
    tau_eval: np.ndarray, device: torch.device,
    n_paths: int = 10_000, dt_est: float = 0.005, q_stride: int = 4,
    xi_max: float = 9.0, u_max: float = 6.5, m_max: float = 5.5, seed: int = 920,
) -> List[Dict]:
    """Evaluate Theorem 2 discrete-path FK estimator on 3D ST-IOU using compute_pde_residual_3d."""
    t0_case = time.perf_counter()
    xi0, u0, m0, kap, gam, mu_v, sm = cfg
    T_max = float(tau_eval[-1])
    n_steps = int(round(T_max / dt_est))

    Phi, b_sh, L_ch = cmhn.exact_3d_stiou_van_loan(kap, gam, mu_v, sm, dt_est)
    Phi_T = torch.from_numpy(Phi.T.astype(np.float32)).to(device)
    b_t = torch.from_numpy(b_sh.astype(np.float32)).to(device)
    L_T = torch.from_numpy(L_ch.T.astype(np.float32)).to(device)

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    z_p = torch.empty((n_steps + 1, n_paths, 3), dtype=torch.float32, device=device)
    z_p[0, :, 0] = xi0
    z_p[0, :, 1] = u0
    z_p[0, :, 2] = m0

    hit_s = torch.full((n_paths,), n_steps + 10, dtype=torch.long, device=device)
    box_s = torch.full((n_paths,), n_steps + 10, dtype=torch.long, device=device)
    alive = torch.ones((n_paths,), dtype=torch.bool, device=device)
    with torch.no_grad():
        for s in range(1, n_steps + 1):
            eps = torch.randn((n_paths, 3), generator=gen, dtype=torch.float32, device=device)
            zn = z_p[s - 1] @ Phi_T + b_t + eps @ L_T
            z_p[s] = zn
            hit_now = cmhn._cubic_hermite_substep_hit(z_p[s - 1, :, 0], zn[:, 0], z_p[s - 1, :, 1], zn[:, 1], alive, dt_est)
            newly_hit = hit_now & (hit_s > n_steps)
            hit_s = torch.where(newly_hit, torch.full_like(hit_s, s), hit_s)
            alive &= ~hit_now
            out_now = (zn[:, 0] >= xi_max) | (torch.abs(zn[:, 1]) >= u_max) | (torch.abs(zn[:, 2]) >= m_max)
            newly_box = out_now & (box_s > n_steps)
            box_s = torch.where(newly_box, torch.full_like(box_s, s), box_s)

    s_ref_2d, _ = cmhn.gpu_exact_3d_stiou_mc_batch(
        np.array([list(cfg)], dtype=np.float64), tau_eval, n_paths_per_cfg=200_000, dt_mc=0.0025,
        seed=95000 + seed, device=str(device), chunk_cfgs=1
    )
    s_ref = s_ref_2d[0]

    z_pt = float(sps.ndtri(0.95))
    n_pos = len(tau_eval) - 1
    z_sim = float(sps.ndtri(1.0 - 0.05 / n_pos))

    # 3D interior grid max residual sample (16x16x9 = 2304 points)
    gx = torch.linspace(0.02, xi_max, 16, device=device)
    gu = torch.linspace(-u_max, u_max, 16, device=device)
    gm = torch.linspace(-m_max, m_max, 9, device=device)
    GX, GU, GM = torch.meshgrid(gx, gu, gm, indexing="ij")
    gx_f, gu_f, gm_f = GX.ravel(), GU.ravel(), GM.ravel()

    rows = []
    for m_lbl, mdl in models.items():
        t_m0 = time.perf_counter()
        with torch.no_grad():
            t_ev = torch.from_numpy(tau_eval.astype(np.float32)).to(device)
            c_ev = [torch.full_like(t_ev, float(v)) for v in cfg]
            s_pred = mdl(t_ev, *c_ev).cpu().numpy().astype(np.float64)
        err_vs_mc = np.abs(s_pred - s_ref)

        fk_ucl_pt = np.zeros(len(tau_eval), dtype=np.float64)
        fk_ucl_sim = np.zeros(len(tau_eval), dtype=np.float64)
        res_int_arr = np.zeros(len(tau_eval), dtype=np.float64)
        delta_r_arr = np.zeros(len(tau_eval), dtype=np.float64)
        outer_cnt_arr = np.zeros(len(tau_eval), dtype=np.int64)
        grid_max_arr = np.zeros(len(tau_eval), dtype=np.float64)

        for ti in range(1, len(tau_eval)):
            T_h = float(tau_eval[ti])
            m_st = int(round(T_h / dt_est))
            acc = torch.zeros(n_paths, dtype=torch.float32, device=device)
            stop_s = torch.minimum(torch.minimum(hit_s, box_s), torch.full_like(hit_s, m_st))
            for se in range(0, m_st, q_stride):
                s_mid = min(se + q_stride // 2, m_st)
                act = s_mid < stop_s
                if not act.any():
                    break
                dt_seg = min(q_stride, m_st - se) * dt_est
                rem_t = max(T_h - (se + 0.5 * min(q_stride, m_st - se)) * dt_est, 1e-3)
                xs = torch.clamp(z_p[s_mid, act, 0], min=1e-3, max=xi_max)
                us = torch.clamp(z_p[s_mid, act, 1], min=-u_max, max=u_max)
                ms = torch.clamp(z_p[s_mid, act, 2], min=-m_max, max=m_max)
                res_s = cmhn.compute_pde_residual_3d(
                    mdl, torch.full_like(xs, float(rem_t)), xs, us, ms,
                    torch.full_like(xs, float(kap)), torch.full_like(xs, float(gam)),
                    torch.full_like(xs, float(mu_v)), torch.full_like(xs, float(sm)),
                ).detach()
                acc[act] += torch.abs(res_s) * dt_seg
            outer_ind = ((box_s <= m_st) & (box_s <= hit_s)).float()
            y_tot = (acc + outer_ind).cpu().numpy().astype(np.float64)
            r_np = acc.cpu().numpy().astype(np.float64)
            o_np = outer_ind.cpu().numpy().astype(np.float64)
            ym = float(y_tot.mean())
            yse = float(y_tot.std(ddof=1) / math.sqrt(n_paths))
            fk_ucl_pt[ti] = ym + z_pt * yse
            fk_ucl_sim[ti] = ym + z_sim * yse
            res_int_arr[ti] = float(r_np.mean())
            delta_r_arr[ti] = float(o_np.mean())
            outer_cnt_arr[ti] = int(round(o_np.sum()))

            res_g = cmhn.compute_pde_residual_3d(
                mdl, torch.full_like(gx_f, float(T_h)), gx_f, gu_f, gm_f,
                torch.full_like(gx_f, float(kap)), torch.full_like(gx_f, float(gam)),
                torch.full_like(gx_f, float(mu_v)), torch.full_like(gx_f, float(sm)),
            ).detach()
            grid_max_arr[ti] = float(torch.max(torch.abs(res_g)).item()) * T_h

        ratios = fk_ucl_pt[1:] / np.maximum(err_vs_mc[1:], 1e-6)
        max_cnt = int(outer_cnt_arr[1:].max())
        rows.append({
            "dim": "3D", "case_id": case_id, "model": m_lbl,
            "params": f"({kap:.1f},{gam:.1f},{mu_v:.1f},{sm:.1f};{xi0:.2f},{u0:.1f},{m0:.1f})",
            "mean_err_vs_mc": float(err_vs_mc[1:].mean()),
            "max_err_vs_mc": float(err_vs_mc[1:].max()),
            "mean_res_int": float(res_int_arr[1:].mean()),
            "max_outer_exits": max_cnt,
            "max_delta_r": float(delta_r_arr[1:].max()),
            "max_delta_r_cp95_ub": clopper_pearson_one_sided_ub(max_cnt, n_paths, 0.05),
            "max_fk_ucl95_pt": float(fk_ucl_pt[1:].max()),
            "max_fk_ucl95_sim": float(fk_ucl_sim[1:].max()),
            "median_bound_err_ratio": float(np.median(ratios)),
            "max_grid_res_diag": float(grid_max_arr[1:].max()),
            "cov_pt_pct": float(np.mean(fk_ucl_pt[1:] >= err_vs_mc[1:]) * 100.0),
            "cov_sim_pct": float(np.mean(fk_ucl_sim[1:] >= err_vs_mc[1:]) * 100.0),
            "runtime_s": time.perf_counter() - t_m0,
        })
    print(f"  [FK-3D] {case_id} done in {time.perf_counter() - t0_case:.1f}s (max exits={max_cnt})", flush=True)
    return rows


# 5. Main Pipeline


def main() -> None:
    t0_all = time.perf_counter()
    res_base = ROOT / "results" / "baseline"
    res_val = ROOT / "results" / "validation"
    val_ckpt = res_val / "checkpoints"
    out_dir = ROOT / "results" / "nearwall"
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running near-wall and ablation analyses on {device} (Numba threads={nb.get_num_threads()})", flush=True)

    base_man = json.loads((res_base / "run_manifest.json").read_text(encoding="utf-8"))
    seeds_2d = list(base_man["seeds_2d"])
    seeds_3d = list(base_man["seeds_3d"])

    # Symbolic spatial L^1 bound and boundary gradient checks
    print("\n[1/6] Verifying closed-form L^1 bound (SymPy and 50-digit mpmath)...", flush=True)
    l1_checks = verify_elementary_l1_and_boundary()
    (out_dir / "theorem_checks.json").write_text(json.dumps(l1_checks, indent=2), encoding="utf-8")
    print(
        f"  C_B_core(M=12) = {l1_checks['C_B_core_elem_M12_exact']:.3f} < {l1_checks['C_B_core_elem_M12_ceil']}, "
        f"C_B_u = {l1_checks['C_B_u_two_zone']:.3f} < {l1_checks['C_B_u_ceil']}, "
        f"d_eff_3d = {l1_checks['d_eff_3d']}, boundary grad test = PASS",
        flush=True,
    )

    # Load 5-seed CMHN (2D and 3D) and seed-0 comparator checkpoints
    cmhn_2d_5s: List[nn.Module] = []
    for si in range(5):
        m = cmhn.CMHN2D(use_bf=True, use_c0=True, symmetric_bc=False).to(device)
        m.load_state_dict(torch.load(val_ckpt / f"2d_CMHN_seed{si}.pt", map_location=device, weights_only=True))
        m.eval()
        cmhn_2d_5s.append(m)

    cmhn_2d_pde_s0 = cmhn.CMHN2D(use_bf=True, use_c0=True, symmetric_bc=False).to(device)
    cmhn_2d_pde_s0.load_state_dict(torch.load(val_ckpt / "2d_CMHN-PDE_seed0.pt", map_location=device, weights_only=True))
    cmhn_2d_pde_s0.eval()

    cmhn_2d_so_s0 = cmhn.CMHN2D(use_bf=True, use_c0=True, symmetric_bc=False).to(device)
    cmhn_2d_so_s0.load_state_dict(torch.load(val_ckpt / "2d_CMHN-SurvOnly_seed0.pt", map_location=device, weights_only=True))
    cmhn_2d_so_s0.eval()

    cmhn_3d_5s: List[nn.Module] = []
    for si in range(5):
        m3 = cmhn.CMHN3D(use_bf=True, symmetric_bc=False).to(device)
        m3.load_state_dict(torch.load(val_ckpt / f"3d_CMHN-3D_seed{si}.pt", map_location=device, weights_only=True))
        m3.eval()
        cmhn_3d_5s.append(m3)

    cmhn_3d_pde_s0 = cmhn.CMHN3D(use_bf=True, symmetric_bc=False).to(device)
    cmhn_3d_pde_s0.load_state_dict(torch.load(val_ckpt / "3d_CMHN-3D-PDE_seed0.pt", map_location=device, weights_only=True))
    cmhn_3d_pde_s0.eval()

    mlp_3d_s0 = cmhn.EqualCapacityHalfBCMLP3D(hidden=190).to(device)
    mlp_3d_s0.load_state_dict(torch.load(val_ckpt / "3d_EqualCap-MLP-3D_seed0.pt", map_location=device, weights_only=True))
    mlp_3d_s0.eval()

    # Exact float64 pathwise continuous hitting-time quantiles
    print("\n[2/6] Running float64 exact-transition pathwise hitting times...", flush=True)
    # Warm up Numba JIT
    _ = run_exact_2d_hits(0.1, 1.0, 0.0, 0.0, 0.25, 0.001, 1000, 1)
    _ = run_exact_3d_hits(0.5, 0.2, 0.1, 1.0, 1.0, 0.2, 0.5, 0.5, 0.005, 1000, 1)

    xi_list = [0.16, 0.08, 0.04, 0.02, 0.01, 0.005, 0.0025, 0.0002]
    r_grid_fine = np.linspace(0.0, 2.5, 2501)  # dr = 0.001
    r_grid_coarse = np.linspace(0.0, 2.5, 251)  # coarse dr = 0.01 reference grid
    r_probes = [0.9, 1.1, 1.3, 1.5, 1.7]

    panel_a_rows = []
    anchor_detail = {}
    fig3_curves: Dict[str, np.ndarray] = {}

    for idx_xi, xv in enumerate(xi_list):
        t_x0 = time.perf_counter()
        dt_sc = xv / 2000.0
        T_sc = 2.5 * xv
        n_paths = 400_000
        hits_raw = run_exact_2d_hits(xv, 1.0, 0.0, 0.0, T_sc, dt_sc, n_paths, seed=61000 + idx_xi * 97)
        hits_r = np.sort(hits_raw / xv)

        # Raw order statistics vs fine-grid inversion vs coarse-grid inversion
        q05_os, q05_os_lo, q05_os_hi = order_stat_quantile_ci(hits_r, 0.05)
        surv_fine = 1.0 - np.searchsorted(hits_r, r_grid_fine, side="right") / float(n_paths)
        surv_coarse = 1.0 - np.searchsorted(hits_r, r_grid_coarse, side="right") / float(n_paths)
        q05_fine_inv = invert_survival_quantile(r_grid_fine, surv_fine, 0.05)
        q05_coarse_inv = invert_survival_quantile(r_grid_coarse, surv_coarse, 0.05)

        # Analytical Gaussian-reflection sandwich for u=1, kappa=0:
        # Phi((r-1)/sqrt(r^3*xi/3)) <= F(r*xi) <= Phi((r-1)/sqrt(r^3*xi/3)) + 2*Phi(-1/sqrt(r*xi))
        f_lb = lambda rv: float(sps.ndtr((rv - 1.0) / math.sqrt(rv ** 3 * xv / 3.0)) - 0.05)
        f_ub = lambda rv: float(sps.ndtr((rv - 1.0) / math.sqrt(rv ** 3 * xv / 3.0)) + 2.0 * sps.ndtr(-1.0 / math.sqrt(rv * xv)) - 0.05)
        r_sand_hi = float(spopt.brentq(f_lb, 1e-4, 0.9999999))
        r_sand_lo = float(spopt.brentq(f_ub, 1e-4, 0.9999999)) if f_ub(1e-4) < 0.0 else 0.0

        # Evaluate 5-seed CMHN & seed-0 CMHN-PDE on dense r_grid_fine
        tau_fine = r_grid_fine * xv
        tt = torch.from_numpy(tau_fine.astype(np.float32)).to(device)
        xt, ut, zt = torch.full_like(tt, xv), torch.ones_like(tt), torch.zeros_like(tt)
        with torch.no_grad():
            cmhn_arr = np.asarray([m(tt, xt, ut, zt, zt).cpu().numpy().astype(np.float64) for m in cmhn_2d_5s])
            pde_0 = cmhn_2d_pde_s0(tt, xt, ut, zt, zt).cpu().numpy().astype(np.float64)
        q05_cm_seeds = [invert_survival_quantile(r_grid_fine, c, 0.05) for c in cmhn_arr]
        q05_pde_0 = invert_survival_quantile(r_grid_fine, pde_0, 0.05)
        cmhn_m = cmhn_arr.mean(axis=0)
        cmhn_sd = cmhn_arr.std(axis=0, ddof=1)
        idx_05 = int(np.argmin(np.abs(r_grid_fine - 0.5)))

        row = {
            "xi": xv, "u": 1.0, "kappa": 0.0, "dt_mc": dt_sc, "n_paths": n_paths,
            "early_mass_r0p5_mc": float(1.0 - surv_fine[idx_05]),
            "early_mass_r0p5_cmhn": float(1.0 - cmhn_m[idx_05]),
            "q05_norm_mc_orderstat": q05_os,
            "q05_norm_mc_os_lo": q05_os_lo,
            "q05_norm_mc_os_hi": q05_os_hi,
            "q05_norm_mc_fine_inv": q05_fine_inv,
            "q05_norm_mc_coarse_inv": q05_coarse_inv,
            "q05_norm_analyt_lo": r_sand_lo,
            "q05_norm_analyt_hi": r_sand_hi,
            "q05_norm_cmhn_mean": float(np.mean(q05_cm_seeds)),
            "q05_norm_cmhn_sd": float(np.std(q05_cm_seeds, ddof=1)),
            "q05_norm_pde_s0": float(q05_pde_0),
        }
        for rv in r_probes:
            ir = int(np.argmin(np.abs(r_grid_fine - rv)))
            r_tag = str(rv).replace(".", "p")
            sm_v = float(surv_fine[ir])
            g_ub = float(sps.ndtr(-math.sqrt(3.0) * (rv - 1.0) / (rv ** 1.5) / math.sqrt(xv))) if rv > 1.0 else 1.0
            row[f"mc_r{r_tag}"] = sm_v
            row[f"mcse_r{r_tag}"] = math.sqrt(max(sm_v * (1.0 - sm_v), 0.0) / n_paths)
            row[f"gauss_ub_r{r_tag}"] = g_ub
            row[f"cmhn_r{r_tag}"] = float(cmhn_m[ir])
            row[f"cmhn_sd_r{r_tag}"] = float(cmhn_sd[ir])
            row[f"pde_r{r_tag}"] = float(pde_0[ir])
        panel_a_rows.append(row)

        if abs(xv - 0.0002) < 1e-10:
            checks_r = {}
            for r_chk in (0.984, 0.9845, 0.98683):
                k_hits = int(np.searchsorted(hits_r, r_chk, side="right"))
                f_lo_a = float(sps.ndtr((r_chk - 1.0) / math.sqrt(r_chk ** 3 * xv / 3.0)))
                f_hi_a = f_lo_a + 2.0 * float(sps.ndtr(-1.0 / math.sqrt(r_chk * xv)))
                checks_r[str(r_chk)] = {
                    "hits_out_of_400k": k_hits,
                    "empirical_cdf": k_hits / float(n_paths),
                    "mcse": math.sqrt((k_hits / n_paths) * (1.0 - k_hits / n_paths) / n_paths),
                    "analytical_lb": f_lo_a,
                    "analytical_ub": f_hi_a,
                }
            anchor_detail = {
                "xi": xv, "n_paths": n_paths, "dt_mc": dt_sc,
                "q05_orderstat": q05_os, "q05_os_ci95": [q05_os_lo, q05_os_hi],
                "q05_fine_grid_inv_dr0p001": q05_fine_inv,
                "q05_coarse_grid_inv_dr0p01": q05_coarse_inv,
                "analytical_sandwich": [r_sand_lo, r_sand_hi],
                "sandwich_pass": bool(r_sand_lo - 5e-4 <= q05_os <= r_sand_hi + 5e-4),
                "hit_counts_by_r": checks_r,
            }
            assert anchor_detail["sandwich_pass"], f"Analytical sandwich check failed: {anchor_detail}"

        if xv in (0.08, 0.005, 0.0002):
            kt = str(xv).replace(".", "p")
            fig3_curves[f"r_{kt}"] = r_grid_fine
            fig3_curves[f"mc_{kt}"] = surv_fine
            fig3_curves[f"cmhn_{kt}"] = cmhn_arr[0]
            fig3_curves[f"pde_{kt}"] = pde_0

        print(
            f"  xi={xv:.4f} ({time.perf_counter()-t_x0:.1f}s): "
            f"q05/xi OS={q05_os:.5f} [{q05_os_lo:.5f},{q05_os_hi:.5f}] | "
            f"analyt=[{r_sand_lo:.5f},{r_sand_hi:.5f}] | coarse_inv={q05_coarse_inv:.4f} | CMHN={row['q05_norm_cmhn_mean']:.3f}",
            flush=True,
        )

    hits_025 = np.sort(run_exact_2d_hits(0.025, 1.0, 0.0, 0.0, 2.5 * 0.025, 0.025 / 2000.0, 400_000, seed=61999) / 0.025)
    surv_025 = 1.0 - np.searchsorted(hits_025, r_grid_fine, side="right") / 400_000.0
    tt025 = torch.from_numpy((r_grid_fine * 0.025).astype(np.float32)).to(device)
    with torch.no_grad():
        cm_025 = cmhn_2d_5s[0](tt025, torch.full_like(tt025, 0.025), torch.ones_like(tt025), torch.zeros_like(tt025), torch.zeros_like(tt025)).cpu().numpy()
        pd_025 = cmhn_2d_pde_s0(tt025, torch.full_like(tt025, 0.025), torch.ones_like(tt025), torch.zeros_like(tt025), torch.zeros_like(tt025)).cpu().numpy()
    fig3_curves["r_0p025"] = r_grid_fine
    fig3_curves["mc_0p025"] = surv_025
    fig3_curves["cmhn_0p025"] = cm_025
    fig3_curves["pde_0p025"] = pd_025
    # And 3D in-domain curve (xi=0.09, u=1.5)
    t_ce3 = r_grid_fine * (0.09 / 1.5)
    hits_3d09 = np.sort(run_exact_3d_hits(0.09, 1.5, 0.0, 1.0, 1.0, 0.0, 0.5, float(t_ce3[-1]), 2.5e-4, 400_000, seed=61998))
    fig3_curves["r_3d_0p09"] = r_grid_fine
    fig3_curves["mc_3d_0p09"] = 1.0 - np.searchsorted(hits_3d09, t_ce3, side="right") / 400_000.0
    with torch.no_grad():
        tt3 = torch.from_numpy(t_ce3.astype(np.float32)).to(device)
        c3_ce = [torch.full_like(tt3, val) for val in [0.09, 1.5, 0.0, 1.0, 1.0, 0.0, 0.5]]
        fig3_curves["cmhn_3d_0p09"] = cmhn_3d_5s[0](tt3, *c3_ce).cpu().numpy()
    np.savez(out_dir / "fig3_curves.npz", **fig3_curves)

    pd.DataFrame(panel_a_rows).to_csv(out_dir / "geometric_scaling.csv", index=False)
    (out_dir / "anchor_verification.json").write_text(json.dumps(anchor_detail, indent=2), encoding="utf-8")

    # Canonical unseen 2D and 3D states: exact order statistics and hazard decomposition
    print("\n[3/6] Running order statistics and hazard decomposition on 8 states...", flush=True)
    tau_fine_b = np.linspace(0.0, 4.0, 8001)  # dt = 5e-4 for surrogate quantile inversion
    idx_b_005 = int(np.argmin(np.abs(tau_fine_b - 0.05)))
    tt_fb = torch.from_numpy(tau_fine_b.astype(np.float32)).to(device)

    canon_2d = [
        ("2D_Outflow_Near", (0.15,  0.90, 0.75, 0.35)),
        ("2D_Interior",     (1.00,  0.30, 0.75, 0.35)),
        ("2D_Grazing",      (0.15,  0.00, 0.75, 0.35)),
        ("2D_Inflow",       (0.15, -0.80, 0.75, 0.35)),
    ]
    canon_3d = [
        ("3D_Interior",  (0.80,  0.20,  0.30, 1.5, 1.2, 0.4, 0.5)),
        ("3D_Ballistic", (0.09,  1.50,  0.00, 1.0, 1.0, 0.0, 0.5)),
        ("3D_Grazing",   (0.08,  0.00,  0.10, 1.2, 1.0, 0.2, 0.5)),
        ("3D_Inflow",    (0.08, -0.60, -0.20, 1.5, 1.5, 0.3, 0.6)),
    ]

    def decompose_hazard_2d(mdl: cmhn.CMHN2D, tau_val: float, x0: float, u0: float, kp: float, mp_v: float) -> Dict[str, float]:
        with torch.no_grad():
            t_t = torch.tensor([tau_val], dtype=torch.float32, device=device)
            x_t = torch.tensor([x0], dtype=torch.float32, device=device)
            u_t = torch.tensor([u0], dtype=torch.float32, device=device)
            k_t = torch.tensor([kp], dtype=torch.float32, device=device)
            m_t = torch.tensor([mp_v], dtype=torch.float32, device=device)
            c0, ck, ak, bk = mdl._params_from_trunk(x_t, u_t, k_t, m_t)
            phi = (torch.tanh(ak * (t_t.unsqueeze(-1) - bk)) + torch.tanh(ak * bk)) / ak
            lam_c0 = float((c0 * t_t).item())
            lam_mac = float(torch.sum(ck[:, :mdl.k_macro] * phi[:, :mdl.k_macro]).item())
            lam_bal = float(torch.sum(ck[:, mdl.k_macro:] * phi[:, mdl.k_macro:]).item()) if mdl.k_ball > 0 else 0.0
            bf, _ = cmhn.compute_bf_torch(t_t, x_t, u_t, symmetric=False)
            lam_bf = float(bf.item())
        return {"lam_c0": lam_c0, "lam_mac": lam_mac, "lam_ball": lam_bal, "lam_bf": lam_bf, "lam_tot": lam_c0 + lam_mac + lam_bal + lam_bf}

    def decompose_hazard_3d(mdl: cmhn.CMHN3D, tau_val: float, cfg_t: Tuple[float, ...]) -> Dict[str, float]:
        with torch.no_grad():
            t_t = torch.tensor([tau_val], dtype=torch.float32, device=device)
            ts = [torch.tensor([v], dtype=torch.float32, device=device) for v in cfg_t]
            c0, ck, ak, bk = mdl._params_from_trunk(*ts)
            phi = (torch.tanh(ak * (t_t.unsqueeze(-1) - bk)) + torch.tanh(ak * bk)) / ak
            lam_c0 = float((c0 * t_t).item())
            lam_mac = float(torch.sum(ck[:, :mdl.k_macro] * phi[:, :mdl.k_macro]).item())
            lam_bal = float(torch.sum(ck[:, mdl.k_macro:] * phi[:, mdl.k_macro:]).item()) if mdl.k_ball > 0 else 0.0
            bf, _ = cmhn.compute_bf_torch(t_t, ts[0], ts[1], symmetric=False)
            lam_bf = float(bf.item())
        return {"lam_c0": lam_c0, "lam_mac": lam_mac, "lam_ball": lam_bal, "lam_bf": lam_bf, "lam_tot": lam_c0 + lam_mac + lam_bal + lam_bf}

    panel_b_rows = []
    decomp_rows = []

    for ic, (cname, (x0, u0, kp, mp_v)) in enumerate(canon_2d):
        hits = np.sort(run_exact_2d_hits(x0, u0, kp, mp_v, 4.0, 2.5e-4, 400_000, seed=62000 + ic * 53))
        k_e = int(np.searchsorted(hits, 0.05, side="right"))
        p_e_lo, p_e_hi = clopper_pearson_ci(k_e, 400_000)
        q01_mc, q01_lo, q01_hi = order_stat_quantile_ci(hits, 0.01)
        q05_mc, q05_lo, q05_hi = order_stat_quantile_ci(hits, 0.05)

        f0_s, pe_s, q01_s, q05_s = [], [], [], []
        dec_005, dec_q01 = [], []
        with torch.no_grad():
            for mdl in cmhn_2d_5s:
                sp_, fp_ = mdl.forward_with_density(
                    tt_fb, torch.full_like(tt_fb, x0), torch.full_like(tt_fb, u0),
                    torch.full_like(tt_fb, kp), torch.full_like(tt_fb, mp_v),
                )
                sc = sp_.cpu().numpy().astype(np.float64)
                f0_s.append(float(fp_[0].item()))
                pe_s.append(1.0 - float(sc[idx_b_005]))
                q01_s.append(invert_survival_quantile(tau_fine_b, sc, 0.01))
                q05_s.append(invert_survival_quantile(tau_fine_b, sc, 0.05))
                dec_005.append(decompose_hazard_2d(mdl, 0.05, x0, u0, kp, mp_v))
                dec_q01.append(decompose_hazard_2d(mdl, q01_mc, x0, u0, kp, mp_v))

        p_e_cm = float(np.mean(pe_s))
        f0_cm = float(np.mean(f0_s))
        panel_b_rows.append({
            "dim": "2D", "state": cname, "params": f"({kp},{mp_v},{x0},{u0})",
            "f0_cmhn_mean": f0_cm,
            "p_early005_mc": k_e / 400_000.0, "p_early005_mc_lo": p_e_lo, "p_early005_mc_hi": p_e_hi,
            "p_early005_cmhn": p_e_cm, "p_early005_cmhn_sd": float(np.std(pe_s, ddof=1)),
            "linear_intercept_share_at_005_pct": float(100.0 * (f0_cm * 0.05) / max(p_e_cm, 1e-12)),
            "q01_mc": q01_mc, "q01_mc_lo": q01_lo, "q01_mc_hi": q01_hi, "q01_cmhn": float(np.nanmean(q01_s)),
            "q05_mc": q05_mc, "q05_mc_lo": q05_lo, "q05_mc_hi": q05_hi, "q05_cmhn": float(np.nanmean(q05_s)),
        })
        for tag_t, tv_used, dec_list in [("tau=0.05", 0.05, dec_005), ("tau=q01_mc", q01_mc, dec_q01)]:
            decomp_rows.append({
                "dim": "2D", "state": cname, "eval_at": tag_t, "tau_val": tv_used,
                "f0_times_tau": f0_cm * tv_used,
                "lam_c0": float(np.mean([d["lam_c0"] for d in dec_list])),
                "lam_mac": float(np.mean([d["lam_mac"] for d in dec_list])),
                "lam_ball": float(np.mean([d["lam_ball"] for d in dec_list])),
                "lam_bf": float(np.mean([d["lam_bf"] for d in dec_list])),
                "lam_tot": float(np.mean([d["lam_tot"] for d in dec_list])),
            })

    for ic3, (cname3, cfg3) in enumerate(canon_3d):
        hits = np.sort(run_exact_3d_hits(*cfg3, 4.0, 5e-4, 400_000, seed=63000 + ic3 * 59))
        k_e = int(np.searchsorted(hits, 0.05, side="right"))
        p_e_lo, p_e_hi = clopper_pearson_ci(k_e, 400_000)
        q01_mc, q01_lo, q01_hi = order_stat_quantile_ci(hits, 0.01)
        q05_mc, q05_lo, q05_hi = order_stat_quantile_ci(hits, 0.05)

        f0_s, pe_s, q01_s, q05_s = [], [], [], []
        dec_005, dec_q01 = [], []
        c_t = [torch.full_like(tt_fb, float(v)) for v in cfg3]
        with torch.no_grad():
            for m3 in cmhn_3d_5s:
                sp_, fp_ = m3.forward_with_density(tt_fb, *c_t)
                sc = sp_.cpu().numpy().astype(np.float64)
                f0_s.append(float(fp_[0].item()))
                pe_s.append(1.0 - float(sc[idx_b_005]))
                q01_s.append(invert_survival_quantile(tau_fine_b, sc, 0.01))
                q05_s.append(invert_survival_quantile(tau_fine_b, sc, 0.05))
                dec_005.append(decompose_hazard_3d(m3, 0.05, cfg3))
                dec_q01.append(decompose_hazard_3d(m3, q01_mc, cfg3))

        p_e_cm = float(np.mean(pe_s))
        f0_cm = float(np.mean(f0_s))
        panel_b_rows.append({
            "dim": "3D", "state": cname3, "params": str([round(v, 2) for v in cfg3]),
            "f0_cmhn_mean": f0_cm,
            "p_early005_mc": k_e / 400_000.0, "p_early005_mc_lo": p_e_lo, "p_early005_mc_hi": p_e_hi,
            "p_early005_cmhn": p_e_cm, "p_early005_cmhn_sd": float(np.std(pe_s, ddof=1)),
            "linear_intercept_share_at_005_pct": float(100.0 * (f0_cm * 0.05) / max(p_e_cm, 1e-12)),
            "q01_mc": q01_mc, "q01_mc_lo": q01_lo, "q01_mc_hi": q01_hi, "q01_cmhn": float(np.nanmean(q01_s)),
            "q05_mc": q05_mc, "q05_mc_lo": q05_lo, "q05_mc_hi": q05_hi, "q05_cmhn": float(np.nanmean(q05_s)),
        })
        for tag_t, tv_used, dec_list in [("tau=0.05", 0.05, dec_005), ("tau=q01_mc", q01_mc, dec_q01)]:
            decomp_rows.append({
                "dim": "3D", "state": cname3, "eval_at": tag_t, "tau_val": tv_used,
                "f0_times_tau": f0_cm * tv_used,
                "lam_c0": float(np.mean([d["lam_c0"] for d in dec_list])),
                "lam_mac": float(np.mean([d["lam_mac"] for d in dec_list])),
                "lam_ball": float(np.mean([d["lam_ball"] for d in dec_list])),
                "lam_bf": float(np.mean([d["lam_bf"] for d in dec_list])),
                "lam_tot": float(np.mean([d["lam_tot"] for d in dec_list])),
            })

    pd.DataFrame(panel_b_rows).to_csv(out_dir / "early_mass_and_quantiles.csv", index=False)
    pd.DataFrame(decomp_rows).to_csv(out_dir / "hazard_decomposition.csv", index=False)
    for r in decomp_rows:
        if r["state"] == "3D_Ballistic" and r["eval_at"] == "tau=0.05":
            print(
                f"  3D_Ballistic at tau=0.05: f0*tau={r['f0_times_tau']:.5f}, "
                f"lam_c0={r['lam_c0']:.5f}, lam_mac={r['lam_mac']:.5f}, lam_ball={r['lam_ball']:.5f}, lam_bf={r['lam_bf']:.5f}",
                flush=True,
            )

    # 2D ablations, censored log-score, and regime-clustered inference
    print("\n[4/6] Running 2D ablations and regime-clustered inference...", flush=True)
    tau_std = np.linspace(0.0, 4.0, 161)
    tau_early_2d = np.array([0.0, 0.005, 0.010, 0.015, 0.020, 0.025, 0.035, 0.050, 0.075, 0.100, 0.125, 0.150, 0.200])
    tau_train_2d = np.unique(np.concatenate([tau_early_2d, np.linspace(0.25, 4.0, 151)]))
    xi_prod, u_prod, dt_prod = np.linspace(0.0, 6.0, 301), np.linspace(-4.8, 4.8, 241), 0.0025
    xi_fine, u_fine, dt_fine = np.linspace(0.0, 6.0, 481), np.linspace(-4.8, 4.8, 321), 0.0025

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

    _ = cmhn.solve_2d_pde_muscl2(0.5, 0.2, tau_std[:5], np.linspace(0.0, 6.0, 61), np.linspace(-4.8, 4.8, 49), 0.01)
    train_sols_21 = cmhn.solve_2d_pde_batch_parallel(tr_ks, tr_ms, tau_train_2d, xi_prod, u_prod, dt_prod)
    train_dens_21 = np.maximum(-np.gradient(train_sols_21, tau_train_2d, axis=1), 0.0)
    test_sols_fine = cmhn.solve_2d_pde_batch_parallel(te_ks, te_ms, tau_train_2d, xi_fine, u_fine, dt_fine)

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

    # Train 5 seeds of 2D CMHN-Macro16 (identical parameter count 43,441)
    n_params_cmhn2 = sum(p.numel() for p in cmhn_2d_5s[0].parameters())
    macro16_2d_5s: List[nn.Module] = []
    macro16_2d_times: List[float] = []
    for si, sd in enumerate(seeds_2d):
        ck = ckpt_dir / f"2d_CMHN-Macro16_seed{si}.pt"
        mdl = CMHN2DMacro16(hidden=96, use_bf=True, use_c0=True).to(device)
        assert sum(p.numel() for p in mdl.parameters()) == n_params_cmhn2
        if ck.exists():
            mdl.load_state_dict(torch.load(ck, map_location=device, weights_only=True))
            mdl.eval()
            macro16_2d_times.append(0.0)
        else:
            mdl, t_tr = train_2d_custom_single_seed(
                mdl, sol_gpu, den_gpu, sol_in_gpu, den_in_gpu,
                tau_gpu, xi_gpu, u_gpu, u_in_gpu, ks_gpu, ms_gpu, device, seed=sd, use_dens=True,
            )
            torch.save(mdl.state_dict(), ck)
            macro16_2d_times.append(t_tr)
        macro16_2d_5s.append(mdl)

    # Also ensure 5-seed CMHN-SurvOnly in 2D for per-seed regime-clustered comparison
    survonly_2d_5s: List[nn.Module] = [cmhn_2d_so_s0]
    for si in range(1, 5):
        ck = ckpt_dir / f"2d_CMHN-SurvOnly_seed{si}.pt"
        mdl = cmhn.CMHN2D(use_bf=True, use_c0=True, symmetric_bc=False).to(device)
        if ck.exists():
            mdl.load_state_dict(torch.load(ck, map_location=device, weights_only=True))
            mdl.eval()
        else:
            mdl, _ = train_2d_custom_single_seed(
                mdl, sol_gpu, den_gpu, sol_in_gpu, den_in_gpu,
                tau_gpu, xi_gpu, u_gpu, u_in_gpu, ks_gpu, ms_gpu, device, seed=seeds_2d[si], use_dens=False,
            )
            torch.save(mdl.state_dict(), ck)
        survonly_2d_5s.append(mdl)

    del sol_gpu, den_gpu, sol_in_gpu, den_in_gpu, tau_gpu, xi_gpu, u_gpu, u_in_gpu, ks_gpu, ms_gpu
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Evaluate 2D Lattice, Density (full / in-mask / out-mask), Hellinger, Bin-TV, & 48-curve Indep MC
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

    # Uniform density grid (2,700 curves: 12 regimes x 15 xi x 15 u, tau_std)
    test_sols_std = cmhn.solve_2d_pde_batch_parallel(te_ks, te_ms, tau_std, xi_fine, u_fine, dt_fine)
    xi_d_idx = np.linspace(int(np.argmin(np.abs(xi_fine - 0.10))), int(np.argmin(np.abs(xi_fine - 2.20))), 15).astype(int)
    u_d_idx = np.linspace(int(np.argmin(np.abs(u_fine + 1.80))), int(np.argmin(np.abs(u_fine - 1.80))), 15).astype(int)
    gt_dens_surv = test_sols_std[:, :, xi_d_idx, :][:, :, :, u_d_idx]
    gt_dens_pdf = np.maximum(-np.gradient(gt_dens_surv, tau_std, axis=1), 0.0)
    dp_g, dt_g, dx_g, du_g = np.meshgrid(np.arange(n_te2), tau_std, xi_fine[xi_d_idx], u_fine[u_d_idx], indexing="ij")
    dt_fl = torch.from_numpy(dt_g.ravel().astype(np.float32)).to(device)
    dx_fl = torch.from_numpy(dx_g.ravel().astype(np.float32)).to(device)
    du_fl = torch.from_numpy(du_g.ravel().astype(np.float32)).to(device)
    dk_fl = torch.from_numpy(te_ks[dp_g.ravel()].astype(np.float32)).to(device)
    dm_fl = torch.from_numpy(te_ms[dp_g.ravel()].astype(np.float32)).to(device)

    # 48-curve independent MC reference + independent MC hitting times (20k paths/curve for proper censored log-score & front window)
    indep_states = [(1.00, 0.30), (0.15, 0.90), (0.15, 0.00), (0.15, -0.80)]
    indep_cfgs = np.array([[x0, u0, kp, mp_v] for (kp, mp_v) in test_params_12 for (x0, u0) in indep_states], dtype=np.float64)
    indep_mc_surv, _ = cmhn.gpu_exact_2d_iou_mc_batch(
        indep_cfgs, tau_std, n_paths_per_cfg=400_000, dt_mc=5e-4, seed=202648, device=str(device), chunk_cfgs=8
    )
    # Sample 20,000 exact continuous hitting times per curve for right-censored proper log-score & front-window hitting mass
    indep_hits_20k = [
        run_exact_2d_hits(float(r[0]), float(r[1]), float(r[2]), float(r[3]), 4.0, 5e-4, 20_000, seed=77000 + i * 37)
        for i, r in enumerate(indep_cfgs)
    ]

    def eval_2d_model_suite(mdl: nn.Module) -> Dict:
        out_lat = np.empty(len(t_fl), dtype=np.float64)
        with torch.no_grad():
            for s in range(0, len(t_fl), 65536):
                e = min(s + 65536, len(t_fl))
                out_lat[s:e] = mdl(t_fl[s:e], x_fl[s:e], u_fl[s:e], k_fl[s:e], m_fl[s:e]).cpu().numpy()
        p_lat = out_lat.reshape(n_te2, n_t2, n_x2, n_u2)
        ae_lat = np.abs(p_lat - gt_ev_fine)
        inflow_m = u_ev <= -0.4
        bv = compute_detailed_bin_validity(p_lat.transpose(0, 2, 3, 1).reshape(-1, n_t2), gt_ev_curves, tau_ev)

        # Density L1 (total, in-mask {tau>=0.05 & f_ref<=5}, out-mask) + Hellinger
        out_ds = np.empty(len(dt_fl), dtype=np.float64)
        out_df = np.empty(len(dt_fl), dtype=np.float64)
        with torch.no_grad():
            for s in range(0, len(dt_fl), 65536):
                e = min(s + 65536, len(dt_fl))
                ps, pf = mdl.forward_with_density(dt_fl[s:e], dx_fl[s:e], du_fl[s:e], dk_fl[s:e], dm_fl[s:e])
                out_ds[s:e] = ps.cpu().numpy()
                out_df[s:e] = pf.cpu().numpy()
        p_ds = out_ds.reshape(gt_dens_surv.shape)
        p_df = out_df.reshape(gt_dens_pdf.shape)
        diff_f = np.abs(p_df - gt_dens_pdf)
        dens_l1_all = float(np.mean(np.trapz(diff_f, tau_std, axis=1)))
        t_mask = (tau_std >= 0.05)[None, :, None, None] & (gt_dens_pdf <= 5.0)
        dens_l1_in = float(np.mean(np.trapz(np.where(t_mask, diff_f, 0.0), tau_std, axis=1)))
        dens_l1_out = float(np.mean(np.trapz(np.where(~t_mask, diff_f, 0.0), tau_std, axis=1)))
        hell_int = np.trapz(np.sqrt(np.maximum(p_df, 0.0) * gt_dens_pdf), tau_std, axis=1) + np.sqrt(np.maximum(p_ds[:, -1], 0.0) * np.maximum(gt_dens_surv[:, -1], 0.0))
        hell_dist = float(np.mean(np.sqrt(np.maximum(1.0 - np.minimum(hell_int, 1.0), 0.0))))

        # Independent 48-curve MC survival MAE, ballistic front-window hitting-mass MAE, & right-censored NLL
        n_ic = len(indep_cfgs)
        t_ic = torch.from_numpy(np.tile(tau_std, n_ic).astype(np.float32)).to(device)
        x_ic = torch.from_numpy(np.repeat(indep_cfgs[:, 0], len(tau_std)).astype(np.float32)).to(device)
        u_ic = torch.from_numpy(np.repeat(indep_cfgs[:, 1], len(tau_std)).astype(np.float32)).to(device)
        k_ic = torch.from_numpy(np.repeat(indep_cfgs[:, 2], len(tau_std)).astype(np.float32)).to(device)
        m_ic = torch.from_numpy(np.repeat(indep_cfgs[:, 3], len(tau_std)).astype(np.float32)).to(device)
        with torch.no_grad():
            p_ic = mdl(t_ic, x_ic, u_ic, k_ic, m_ic).cpu().numpy().reshape(n_ic, len(tau_std))
        curve_maes = np.mean(np.abs(p_ic - indep_mc_surv), axis=1)
        # Front-window hitting mass on the 12 near-wall outflow curves (xi=0.15, u=0.90 -> r=1 at tau=0.1667; window [0.10, 0.35])
        i_a = int(np.argmin(np.abs(tau_std - 0.10)))
        i_b = int(np.argmin(np.abs(tau_std - 0.35)))
        outflow_idx = np.arange(1, n_ic, 4)
        front_win_mc = indep_mc_surv[outflow_idx, i_a] - indep_mc_surv[outflow_idx, i_b]
        front_win_pr = p_ic[outflow_idx, i_a] - p_ic[outflow_idx, i_b]
        front_win_mae = float(np.mean(np.abs(front_win_pr - front_win_mc)))

        # Proper right-censored negative log-likelihood on independent exact MC hitting times (all 48 curves & 12 outflow curves)
        nlls_all = []
        with torch.no_grad():
            for ci, h_arr in enumerate(indep_hits_20k):
                hit_mask = np.isfinite(h_arr) & (h_arr <= 4.0)
                t_hits = torch.from_numpy(h_arr[hit_mask].astype(np.float32)).to(device)
                x0, u0, kp, mp_v = [float(v) for v in indep_cfgs[ci]]
                if len(t_hits) > 0:
                    _, fh = mdl.forward_with_density(
                        t_hits, torch.full_like(t_hits, x0), torch.full_like(t_hits, u0),
                        torch.full_like(t_hits, kp), torch.full_like(t_hits, mp_v),
                    )
                    ll_hit = float(torch.sum(torch.log(torch.clamp(fh, min=1e-12))).item())
                else:
                    ll_hit = 0.0
                n_cens = int(np.sum(~hit_mask))
                sT = float(mdl(
                    torch.tensor([4.0], dtype=torch.float32, device=device),
                    torch.tensor([x0], dtype=torch.float32, device=device),
                    torch.tensor([u0], dtype=torch.float32, device=device),
                    torch.tensor([kp], dtype=torch.float32, device=device),
                    torch.tensor([mp_v], dtype=torch.float32, device=device),
                ).item())
                nlls_all.append(-(ll_hit + n_cens * math.log(max(sT, 1e-12))) / float(len(h_arr)))
        nlls_arr = np.asarray(nlls_all, dtype=np.float64)

        return {
            "lat_mae": float(ae_lat.mean()),
            "inflow_mae": float(ae_lat[:, :, :, inflow_m].mean()),
            "dens_l1_all": dens_l1_all, "dens_l1_in_mask": dens_l1_in, "dens_l1_out_mask": dens_l1_out,
            "hellinger": hell_dist, "bin_tv": bv["raw_bin_tv"],
            "indep_mc_mae": float(curve_maes.mean()),
            "front_win_mae": front_win_mae,
            "censored_nll_all48": float(nlls_arr.mean()),
            "censored_nll_outflow12": float(nlls_arr[outflow_idx].mean()),
            "regime_lat_maes": ae_lat.mean(axis=(1, 2, 3)),
            "regime_mc_maes": curve_maes.reshape(12, 4).mean(axis=1),
            "state_mc_maes": curve_maes.reshape(12, 4).mean(axis=0),
            "curve_mc_maes": curve_maes,
            "regime_nlls": nlls_arr.reshape(12, 4).mean(axis=1),
            "p_ic": p_ic,
        }

    eval_2d_groups = {
        "CMHN": [eval_2d_model_suite(m) for m in cmhn_2d_5s],
        "CMHN-Macro16": [eval_2d_model_suite(m) for m in macro16_2d_5s],
        "CMHN-SurvOnly": [eval_2d_model_suite(m) for m in survonly_2d_5s],
    }

    ablation_rows = []
    for m_name, res_list in eval_2d_groups.items():
        ablation_rows.append({
            "dim": "2D", "method": m_name, "n_seeds": len(res_list),
            "lat_mae_mean": float(np.mean([r["lat_mae"] for r in res_list])),
            "lat_mae_sd": float(np.std([r["lat_mae"] for r in res_list], ddof=1)),
            "indep_mc_mae_mean": float(np.mean([r["indep_mc_mae"] for r in res_list])),
            "indep_mc_mae_sd": float(np.std([r["indep_mc_mae"] for r in res_list], ddof=1)),
            "inflow_mae_mean": float(np.mean([r["inflow_mae"] for r in res_list])),
            "dens_l1_all_mean": float(np.mean([r["dens_l1_all"] for r in res_list])),
            "dens_l1_all_sd": float(np.std([r["dens_l1_all"] for r in res_list], ddof=1)),
            "dens_l1_in_mask_mean": float(np.mean([r["dens_l1_in_mask"] for r in res_list])),
            "dens_l1_out_mask_mean": float(np.mean([r["dens_l1_out_mask"] for r in res_list])),
            "hellinger_mean": float(np.mean([r["hellinger"] for r in res_list])),
            "bin_tv_mean": float(np.mean([r["bin_tv"] for r in res_list])),
            "front_win_mae_mean": float(np.mean([r["front_win_mae"] for r in res_list])),
            "front_win_mae_sd": float(np.std([r["front_win_mae"] for r in res_list], ddof=1)),
            "censored_nll_all48_mean": float(np.mean([r["censored_nll_all48"] for r in res_list])),
            "censored_nll_outflow12_mean": float(np.mean([r["censored_nll_outflow12"] for r in res_list])),
        })
        print(
            f"  [2D] {m_name:14s}: LatMAE={ablation_rows[-1]['lat_mae_mean']:.4f}+/-{ablation_rows[-1]['lat_mae_sd']:.4f}, "
            f"MC-MAE={ablation_rows[-1]['indep_mc_mae_mean']:.4f}, DensL1={ablation_rows[-1]['dens_l1_all_mean']:.4f} "
            f"(in={ablation_rows[-1]['dens_l1_in_mask_mean']:.4f}, out={ablation_rows[-1]['dens_l1_out_mask_mean']:.4f}), "
            f"FrontWin={ablation_rows[-1]['front_win_mae_mean']:.4f}, NLL48={ablation_rows[-1]['censored_nll_all48_mean']:.4f}",
            flush=True,
        )

    # 2D quantile identifiability breakdown on 48 curves
    p_ic_cmhn_5m = np.mean([r["p_ic"] for r in eval_2d_groups["CMHN"]], axis=0)
    q_id_2d = {}
    for alpha, atag in [(0.01, "q01"), (0.05, "q05")]:
        ref_id, sur_id, both_id, errs = 0, 0, 0, []
        for ci in range(len(indep_cfgs)):
            qm = invert_survival_quantile(tau_std, indep_mc_surv[ci], alpha)
            qc = invert_survival_quantile(tau_std, p_ic_cmhn_5m[ci], alpha)
            r_ok = not math.isnan(qm)
            s_ok = not math.isnan(qc)
            ref_id += int(r_ok)
            sur_id += int(s_ok)
            if r_ok and s_ok:
                both_id += 1
                errs.append(abs(qc - qm))
        q_id_2d[atag] = {
            "n_total": len(indep_cfgs), "ref_identifiable": ref_id,
            "surrogate_identifiable": sur_id, "joint_identifiable": both_id,
            "joint_rate_pct": 100.0 * both_id / len(indep_cfgs),
            "mae_on_joint": float(np.mean(errs)),
        }

    # 2D 12-regime clustered paired inference
    cm_reg_mc_5 = np.mean([r["regime_mc_maes"] for r in eval_2d_groups["CMHN"]], axis=0)
    so_reg_mc_5 = np.mean([r["regime_mc_maes"] for r in eval_2d_groups["CMHN-SurvOnly"]], axis=0)
    m16_reg_mc_5 = np.mean([r["regime_mc_maes"] for r in eval_2d_groups["CMHN-Macro16"]], axis=0)
    cm_reg_nll_5 = np.mean([r["regime_nlls"] for r in eval_2d_groups["CMHN"]], axis=0)
    so_reg_nll_5 = np.mean([r["regime_nlls"] for r in eval_2d_groups["CMHN-SurvOnly"]], axis=0)

    regime_clustered_stats = [
        paired_unit_stats(cm_reg_mc_5, so_reg_mc_5, "2D_MC_CMHN_vs_SurvOnly_5seedMean", "12_unseen_regimes_clustered"),
        paired_unit_stats(cm_reg_mc_5, m16_reg_mc_5, "2D_MC_CMHN_vs_Macro16_5seedMean", "12_unseen_regimes_clustered"),
        paired_unit_stats(cm_reg_nll_5, so_reg_nll_5, "2D_NLL_CMHN_vs_SurvOnly_5seedMean", "12_unseen_regimes_clustered"),
    ]
    per_seed_diffs_2d = {
        "CMHN_minus_SurvOnly_mc_mae_by_seed": [float(eval_2d_groups["CMHN"][i]["indep_mc_mae"] - eval_2d_groups["CMHN-SurvOnly"][i]["indep_mc_mae"]) for i in range(5)],
        "CMHN_minus_Macro16_mc_mae_by_seed": [float(eval_2d_groups["CMHN"][i]["indep_mc_mae"] - eval_2d_groups["CMHN-Macro16"][i]["indep_mc_mae"]) for i in range(5)],
        "CMHN_minus_SurvOnly_densL1_by_seed": [float(eval_2d_groups["CMHN"][i]["dens_l1_all"] - eval_2d_groups["CMHN-SurvOnly"][i]["dens_l1_all"]) for i in range(5)],
        "CMHN_minus_Macro16_frontWin_by_seed": [float(eval_2d_groups["CMHN"][i]["front_win_mae"] - eval_2d_groups["CMHN-Macro16"][i]["front_win_mae"]) for i in range(5)],
        "CMHN_state_stratum_mc_mae_5seed": [float(v) for v in np.mean([r["state_mc_maes"] for r in eval_2d_groups["CMHN"]], axis=0)],
        "SurvOnly_state_stratum_mc_mae_5seed": [float(v) for v in np.mean([r["state_mc_maes"] for r in eval_2d_groups["CMHN-SurvOnly"]], axis=0)],
        "Macro16_state_stratum_mc_mae_5seed": [float(v) for v in np.mean([r["state_mc_maes"] for r in eval_2d_groups["CMHN-Macro16"]], axis=0)],
    }

    # 2D kappa=0 mu-invariance check on 5-seed CMHN
    rng_inv = np.random.default_rng(20261216)
    xi_inv = rng_inv.uniform(0.10, 2.0, 100)
    u_inv = rng_inv.uniform(-1.5, 1.5, 100)
    mu_vals = [-0.3, 0.0, 0.3, 0.6, 0.9]
    tau_inv = np.linspace(0.05, 4.0, 40)
    spreads = []
    with torch.no_grad():
        for mdl in cmhn_2d_5s:
            preds_mu = []
            for mv in mu_vals:
                ti_t = torch.from_numpy(np.tile(tau_inv, 100).astype(np.float32)).to(device)
                xi_t = torch.from_numpy(np.repeat(xi_inv, len(tau_inv)).astype(np.float32)).to(device)
                ui_t = torch.from_numpy(np.repeat(u_inv, len(tau_inv)).astype(np.float32)).to(device)
                ki_t = torch.zeros_like(ti_t)
                mi_t = torch.full_like(ti_t, mv)
                preds_mu.append(mdl(ti_t, xi_t, ui_t, ki_t, mi_t).cpu().numpy())
            arr_mu = np.stack(preds_mu, axis=0)
            spreads.append(np.max(arr_mu, axis=0) - np.min(arr_mu, axis=0))
    spreads_all = np.stack(spreads, axis=0)
    mu_invariance_test = {
        "n_states": 100, "n_horizons": 40, "mu_grid": mu_vals,
        "mean_spread_across_mu": float(spreads_all.mean()),
        "median_spread_across_mu": float(np.median(spreads_all)),
        "max_spread_across_mu": float(spreads_all.max()),
    }
    print(
        f"  2D kappa=0 mu-invariance check: mean_spread={mu_invariance_test['mean_spread_across_mu']:.4f}, "
        f"max_spread={mu_invariance_test['max_spread_across_mu']:.4f}",
        flush=True,
    )

    del t_fl, x_fl, u_fl, k_fl, m_fl, dt_fl, dx_fl, du_fl, dk_fl, dm_fl
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 3D ablations, quantile identifiability, and path discrepancy counts
    print("\n[5/6] Running 3D ablations and survival diagnostics...", flush=True)
    tau_early_3d = np.array([0.0, 0.005, 0.010, 0.015, 0.020, 0.025, 0.035, 0.050, 0.075, 0.100])
    tau_3d = np.unique(np.concatenate([tau_early_3d, np.linspace(0.15, 4.0, 78)]))
    lb_3d = np.array([0.05, -1.6, -1.0, 0.3, 0.3, -0.3, 0.1], dtype=np.float64)
    ub_3d = np.array([2.20,  1.6,  1.2, 3.5, 3.0,  0.9, 1.0], dtype=np.float64)
    ub_3d_near = np.array([0.30, 1.6, 1.2, 3.5, 3.0, 0.9, 1.0], dtype=np.float64)

    cfg_tr_g = qmc.scale(qmc.Sobol(d=7, scramble=True, seed=20261205).random_base2(m=9)[:384], lb_3d, ub_3d)
    cfg_tr_n = qmc.scale(qmc.Sobol(d=7, scramble=True, seed=20261206).random_base2(m=7), lb_3d, ub_3d_near)
    cfg_3d_tr = np.vstack([cfg_tr_g, cfg_tr_n])
    cfg_3d_te = qmc.scale(qmc.Sobol(d=7, scramble=True, seed=998877).random_base2(m=6), lb_3d, ub_3d)
    cfg_3d_st = qmc.scale(qmc.Sobol(d=7, scramble=True, seed=998878).random_base2(m=5), lb_3d, ub_3d_near)

    surv_3d_tr, _ = cmhn.gpu_exact_3d_stiou_mc_batch(cfg_3d_tr, tau_3d, n_paths_per_cfg=40_000, dt_mc=0.005, seed=30001, device=str(device), chunk_cfgs=32)
    surv_3d_te, _ = cmhn.gpu_exact_3d_stiou_mc_batch(cfg_3d_te, tau_3d, n_paths_per_cfg=200_000, dt_mc=0.0025, seed=40001, device=str(device), chunk_cfgs=16)
    surv_3d_st, _ = cmhn.gpu_exact_3d_stiou_mc_batch(cfg_3d_st, tau_3d, n_paths_per_cfg=200_000, dt_mc=0.0025, seed=40002, device=str(device), chunk_cfgs=16)

    n_tr3, n_t3 = surv_3d_tr.shape
    cfg_tr_gpu = torch.from_numpy(cfg_3d_tr.astype(np.float32)).to(device)
    surv_tr_gpu = torch.from_numpy(surv_3d_tr.astype(np.float32)).to(device)
    tau_3d_gpu = torch.from_numpy(tau_3d.astype(np.float32)).to(device)
    tr3_tau = np.tile(tau_3d, n_tr3).astype(np.float32)
    tr3_cfg = np.repeat(cfg_3d_tr, n_t3, axis=0).astype(np.float32)
    tr3_y = surv_3d_tr.ravel().astype(np.float32)

    n_params_cmhn3 = sum(p.numel() for p in cmhn_3d_5s[0].parameters())
    macro16_3d_5s: List[nn.Module] = []
    survonly_3d_5s: List[nn.Module] = []
    for si, sd in enumerate(seeds_3d):
        ck_m = ckpt_dir / f"3d_CMHN-3D-Macro16_seed{si}.pt"
        m_m16 = CMHN3DMacro16(hidden=128, use_bf=True).to(device)
        assert sum(p.numel() for p in m_m16.parameters()) == n_params_cmhn3
        if ck_m.exists():
            m_m16.load_state_dict(torch.load(ck_m, map_location=device, weights_only=True))
            m_m16.eval()
        else:
            m_m16, _ = train_3d_custom_single_seed(
                m_m16, cfg_tr_gpu, surv_tr_gpu, tau_3d_gpu, tr3_tau, tr3_cfg, tr3_y, device, seed=sd, use_int=True
            )
            torch.save(m_m16.state_dict(), ck_m)
        macro16_3d_5s.append(m_m16)

        ck_s = ckpt_dir / f"3d_CMHN-3D-SurvOnly_seed{si}.pt"
        m_so = cmhn.CMHN3D(use_bf=True, symmetric_bc=False).to(device)
        if ck_s.exists():
            m_so.load_state_dict(torch.load(ck_s, map_location=device, weights_only=True))
            m_so.eval()
        else:
            m_so, _ = train_3d_custom_single_seed(
                m_so, cfg_tr_gpu, surv_tr_gpu, tau_3d_gpu, tr3_tau, tr3_cfg, tr3_y, device, seed=sd, use_int=False
            )
            torch.save(m_so.state_dict(), ck_s)
        survonly_3d_5s.append(m_so)

    n_te3, n_st3 = cfg_3d_te.shape[0], cfg_3d_st.shape[0]
    te3_tau = torch.from_numpy(np.tile(tau_3d, n_te3).astype(np.float32)).to(device)
    te3_cfg = torch.from_numpy(np.repeat(cfg_3d_te, n_t3, axis=0).astype(np.float32)).to(device)
    te3_cols = [te3_cfg[:, j] for j in range(7)]

    st3_tau = torch.from_numpy(np.tile(tau_3d, n_st3).astype(np.float32)).to(device)
    st3_cfg = torch.from_numpy(np.repeat(cfg_3d_st, n_t3, axis=0).astype(np.float32)).to(device)
    st3_cols = [st3_cfg[:, j] for j in range(7)]
    inflow_3d_mask = (cfg_3d_te[:, 1] <= -0.3)

    def eval_3d_model(mdl: nn.Module) -> Dict:
        with torch.no_grad():
            p_te = mdl(te3_tau, *te3_cols).cpu().numpy().reshape(n_te3, n_t3)
            p_st = mdl(st3_tau, *st3_cols).cpu().numpy().reshape(n_st3, n_t3)
            t0_l = time.perf_counter()
            for _ in range(5):
                _ = mdl(te3_tau[:n_t3], *[c[:n_t3] for c in te3_cols])
            if device.type == "cuda":
                torch.cuda.synchronize()
            lat_ms = (time.perf_counter() - t0_l) * 1000.0 / 5.0
        ae_te = np.abs(p_te - surv_3d_te)
        ae_st = np.abs(p_st - surv_3d_st)
        bv = compute_detailed_bin_validity(p_te, surv_3d_te, tau_3d)
        return {
            "global_mae": float(ae_te.mean()),
            "stress_mae": float(ae_st.mean()),
            "q99_err": float(np.quantile(ae_te, 0.99)),
            "inflow_mae": float(ae_te[inflow_3d_mask].mean()),
            "bin_tv": bv["raw_bin_tv"],
            "bin_kl": bv["eps_bin_kl"],
            "illegal_bin_pct": bv["illegal_bin_pct"],
            "lat_ms": lat_ms,
            "curve_maes": ae_te.mean(axis=1),
            "p_te": p_te,
        }

    eval_3d_groups = {
        "CMHN-3D": [eval_3d_model(m) for m in cmhn_3d_5s],
        "CMHN-3D-Macro16": [eval_3d_model(m) for m in macro16_3d_5s],
        "CMHN-3D-SurvOnly": [eval_3d_model(m) for m in survonly_3d_5s],
    }
    for m_name, res_list in eval_3d_groups.items():
        row3 = {
            "dim": "3D", "method": m_name, "n_seeds": len(res_list),
            "lat_mae_mean": float(np.mean([r["global_mae"] for r in res_list])),
            "lat_mae_sd": float(np.std([r["global_mae"] for r in res_list], ddof=1)),
            "stress_mae_mean": float(np.mean([r["stress_mae"] for r in res_list])),
            "q99_err_mean": float(np.mean([r["q99_err"] for r in res_list])),
            "inflow_mae_mean": float(np.mean([r["inflow_mae"] for r in res_list])),
            "bin_tv_mean": float(np.mean([r["bin_tv"] for r in res_list])),
            "bin_kl_mean": float(np.mean([r["bin_kl"] for r in res_list])),
            "illegal_bin_pct": float(np.mean([r["illegal_bin_pct"] for r in res_list])),
            "lat_ms_mean": float(np.mean([r["lat_ms"] for r in res_list])),
        }
        ablation_rows.append(row3)
        print(
            f"  [3D] {m_name:16s}: GlobalMAE={row3['lat_mae_mean']:.4f}+/-{row3['lat_mae_sd']:.4f}, "
            f"StressMAE={row3['stress_mae_mean']:.4f}, Q99={row3['q99_err_mean']:.4f}, BinTV={row3['bin_tv_mean']:.4f}",
            flush=True,
        )
    pd.DataFrame(ablation_rows).to_csv(out_dir / "ablation_2d3d.csv", index=False)

    # Save exact 2-panel curves for clean Fig 4 (fig4_3d_stiou_operator)
    pred_rbf_te, _, _, _ = cmhn.fit_predict_3d_pca_rbf(cfg_3d_tr, surv_3d_tr, cfg_3d_te, n_components=12)
    idx_t2 = int(np.argmin(np.abs(tau_3d - 2.0)))
    order_3 = np.argsort(surv_3d_te[:, idx_t2])
    pick_3 = [int(order_3[8]), int(order_3[36])]
    fig4_save: Dict[str, np.ndarray] = {"tau_3d": tau_3d}
    with torch.no_grad():
        p_mlp3_te = mlp_3d_s0(te3_tau, *te3_cols).cpu().numpy().reshape(n_te3, n_t3)
    for k_i, idx3 in enumerate(pick_3):
        fig4_save[f"cfg_{k_i}"] = cfg_3d_te[idx3]
        fig4_save[f"mc_{k_i}"] = surv_3d_te[idx3]
        fig4_save[f"cmhn_{k_i}"] = eval_3d_groups["CMHN-3D"][0]["p_te"][idx3]
        fig4_save[f"rbf_{k_i}"] = pred_rbf_te[idx3]
        fig4_save[f"mlp_{k_i}"] = p_mlp3_te[idx3]
    np.savez(out_dir / "fig4_curves.npz", **fig4_save)

    # 3D quantile identifiability breakdown on 64 curves
    p3_cmhn_5m = np.mean([r["p_te"] for r in eval_3d_groups["CMHN-3D"]], axis=0)
    q_id_3d = {}
    for alpha, atag in [(0.01, "q01"), (0.05, "q05")]:
        ref_id, sur_id, both_id, errs = 0, 0, 0, []
        for i3 in range(n_te3):
            qm = invert_survival_quantile(tau_3d, surv_3d_te[i3], alpha)
            qc = invert_survival_quantile(tau_3d, p3_cmhn_5m[i3], alpha)
            r_ok = not math.isnan(qm)
            s_ok = not math.isnan(qc)
            ref_id += int(r_ok)
            sur_id += int(s_ok)
            if r_ok and s_ok:
                both_id += 1
                errs.append(abs(qc - qm))
        q_id_3d[atag] = {
            "n_total": n_te3, "ref_identifiable": ref_id,
            "surrogate_identifiable": sur_id, "joint_identifiable": both_id,
            "joint_rate_pct": 100.0 * both_id / n_te3,
            "mae_on_joint": float(np.mean(errs)),
        }
    (out_dir / "quantile_identifiability.json").write_text(
        json.dumps({"2D_48curves": q_id_2d, "3D_64curves": q_id_3d}, indent=2), encoding="utf-8"
    )

    # Raw KL failure separation (negative bin mass vs non-negative zero mass) for 3D baselines
    raw_kl_split = {}
    with torch.no_grad():
        for bname, ck_path, bld in [
            ("EqualCap-MLP-3D", val_ckpt / "3d_EqualCap-MLP-3D_seed0.pt", lambda: cmhn.EqualCapacityHalfBCMLP3D(hidden=190)),
            ("Vanilla-PINN-3D", val_ckpt / "3d_Vanilla-PINN-3D_seed0.pt", lambda: cmhn.VanillaPINN3D(hidden=192)),
        ]:
            bm = bld().to(device)
            bm.load_state_dict(torch.load(ck_path, map_location=device, weights_only=True))
            bm.eval()
            pb = bm(te3_tau, *te3_cols).cpu().numpy().reshape(n_te3, n_t3)
            raw_kl_split[bname] = compute_detailed_bin_validity(pb, surv_3d_te, tau_3d)
    raw_kl_split["PCA-RBF-3D"] = compute_detailed_bin_validity(pred_rbf_te, surv_3d_te, tau_3d)
    raw_kl_split["CMHN-3D"] = compute_detailed_bin_validity(eval_3d_groups["CMHN-3D"][0]["p_te"], surv_3d_te, tau_3d)

    # Descriptive 3D fixed-Sobol paired differences
    c3_5m = np.mean([r["curve_maes"] for r in eval_3d_groups["CMHN-3D"]], axis=0)
    m16_3_5m = np.mean([r["curve_maes"] for r in eval_3d_groups["CMHN-3D-Macro16"]], axis=0)
    so_3_5m = np.mean([r["curve_maes"] for r in eval_3d_groups["CMHN-3D-SurvOnly"]], axis=0)
    regime_clustered_stats.extend([
        paired_unit_stats(c3_5m, m16_3_5m, "3D_64_CMHN_vs_Macro16_5seedMean", "64_fixed_sobol_descriptive"),
        paired_unit_stats(c3_5m, so_3_5m, "3D_64_CMHN_vs_SurvOnly_5seedMean", "64_fixed_sobol_descriptive"),
    ])

    # 3D coupled monitoring bias with exact discrepant-path counts out of 250,000
    print("\n[6/6] Computing 3D coupled monitoring bias and unified Feynman-Kac checks...", flush=True)
    tau_3d_sens = np.array([0.0, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0])
    sens_3d_cfgs = np.array([
        [0.80,  0.20,  0.30, 1.5, 1.2, 0.4, 0.5],
        [0.09,  1.50,  0.00, 1.0, 1.0, 0.0, 0.5],
        [0.08,  0.00,  0.10, 1.2, 1.0, 0.2, 0.5],
        [0.08, -0.60, -0.20, 1.5, 1.5, 0.3, 0.6],
    ], dtype=np.float64)
    sens_labels = ["Interior_Moderate", "NearWall_Ballistic", "NearWall_Grazing", "NearWall_Inflow"]
    dt_f3 = 5e-4
    n_st_f3 = int(round(4.0 / dt_f3))
    eval_st_map = {int(round(float(tv) / dt_f3)): idx for idx, tv in enumerate(tau_3d_sens)}
    n_p_sens = 250_000
    strides_3 = (20, 10, 5)
    disc_rows = []
    for ic in range(4):
        x0, u0, m0, kap, gam, mu_v, sm = [float(v) for v in sens_3d_cfgs[ic]]
        Phi, b_sh, L_ch = cmhn.exact_3d_stiou_van_loan(kap, gam, mu_v, sm, dt_f3)
        Phi_T = torch.from_numpy(Phi.T.astype(np.float32)).to(device)
        b_t = torch.from_numpy(b_sh.astype(np.float32)).to(device)
        L_T = torch.from_numpy(L_ch.T.astype(np.float32)).to(device)
        gen = torch.Generator(device=device)
        gen.manual_seed(88001 + ic * 31)
        z = torch.tensor([x0, u0, m0], dtype=torch.float32, device=device).unsqueeze(0).expand(n_p_sens, 3).clone()
        alive_f = torch.ones((n_p_sens,), dtype=torch.bool, device=device)
        alive_c = {M: alive_f.clone() for M in strides_3}
        last_xi = {M: z[:, 0].clone() for M in strides_3}
        last_u = {M: z[:, 1].clone() for M in strides_3}
        ever_disc = {M: torch.zeros((n_p_sens,), dtype=torch.bool, device=device) for M in strides_3}
        diff_m = {M: np.zeros(len(tau_3d_sens), dtype=np.float64) for M in strides_3}
        diff_se = {M: np.zeros(len(tau_3d_sens), dtype=np.float64) for M in strides_3}
        with torch.no_grad():
            for step in range(1, n_st_f3 + 1):
                eps = torch.randn((n_p_sens, 3), generator=gen, dtype=torch.float32, device=device)
                z_next = z @ Phi_T + b_t + eps @ L_T
                alive_f &= ~cmhn._cubic_hermite_substep_hit(z[:, 0], z_next[:, 0], z[:, 1], z_next[:, 1], alive_f, dt_f3)
                for M in strides_3:
                    if step % M == 0:
                        alive_c[M] &= ~cmhn._cubic_hermite_substep_hit(last_xi[M], z_next[:, 0], last_u[M], z_next[:, 1], alive_c[M], dt_f3 * M)
                        last_xi[M] = z_next[:, 0].clone()
                        last_u[M] = z_next[:, 1].clone()
                z = z_next
                if step in eval_st_map:
                    ti = eval_st_map[step]
                    af_f = alive_f.float()
                    for M in strides_3:
                        ever_disc[M] |= (alive_c[M] != alive_f)
                        dv = alive_c[M].float() - af_f
                        dm = float(dv.mean().item())
                        diff_m[M][ti] = dm
                        diff_se[M][ti] = math.sqrt(max(float(((dv - dm) ** 2).mean().item()), 0.0) / n_p_sens)
        for M in strides_3:
            im = int(np.argmax(np.abs(diff_m[M])))
            cnt_d = int(ever_disc[M].sum().item())
            disc_rows.append({
                "case": sens_labels[ic], "dt_mc": dt_f3 * M, "n_paths": n_p_sens,
                "sup_bias_vs_fine": float(abs(diff_m[M][im])),
                "sup_paired_mcse": float(diff_se[M][im]),
                "discrepant_paths": cnt_d,
                "cp95_ub_rate": clopper_pearson_one_sided_ub(cnt_d, n_p_sens, 0.05),
            })
    pd.DataFrame(disc_rows).to_csv(out_dir / "coupled_stepsize_3d_counts.csv", index=False)

    (out_dir / "inference_and_invariance.json").write_text(
        json.dumps({
            "paired_stats": regime_clustered_stats,
            "per_seed_diffs_2d": per_seed_diffs_2d,
            "mu_invariance_test_kappa0": mu_invariance_test,
            "raw_kl_failure_split_3d": raw_kl_split,
        }, indent=2),
        encoding="utf-8",
    )

    print("\nRunning unified 2D and 3D Feynman–Kac error estimates...", flush=True)
    tau_fk = np.array([0.0, 0.4, 0.8, 1.2, 1.8, 2.4, 3.0, 3.6, 4.0])
    fk2_models = {"CMHN-PDE": cmhn_2d_pde_s0, "CMHN": cmhn_2d_5s[0]}
    fk2_cases = [
        ("Case_1", 0.75,  0.35, 1.0, -0.4, 8111, False),
        ("Case_2", 2.05,  0.60, 0.9,  0.3, 8112, True),
        ("Case_3", 0.12,  0.25, 1.1,  0.0, 8113, True),
        ("Case_4", 1.35, -0.25, 0.7, -0.6, 8114, False),
    ]
    fk_summary_all = []
    fk_sh_all = []
    fk_curves_all: Dict[str, np.ndarray] = {"tau_eval": tau_fk}
    for cid, kv, mv, xv0, uv0, sd_fk, do_sh in fk2_cases:
        srows, shrows, cdict = unified_fk_2d_case(
            fk2_models, cid, kv, mv, xv0, uv0, tau_fk, device, seed=sd_fk, run_step_halving=do_sh
        )
        fk_summary_all.extend(srows)
        fk_sh_all.extend(shrows)
        for ck_k, ck_v in cdict.items():
            if ck_k != "tau_eval":
                fk_curves_all[ck_k] = ck_v

    fk3_models = {"CMHN-3D-PDE": cmhn_3d_pde_s0, "CMHN-3D": cmhn_3d_5s[0]}
    fk3_cases = [
        ("Case_3D_1", (0.80, 0.20, 0.30, 1.5, 1.2, 0.4, 0.5), 9201),
        ("Case_3D_2", (0.25, 0.60, 0.10, 1.0, 1.0, 0.2, 0.5), 9202),
    ]
    for cid3, cfg3, sd3 in fk3_cases:
        fk_summary_all.extend(unified_fk_3d_case(fk3_models, cid3, cfg3, tau_fk, device, seed=sd3))

    pd.DataFrame(fk_summary_all).to_csv(out_dir / "fk_unified_2d3d.csv", index=False)
    pd.DataFrame(fk_sh_all).to_csv(out_dir / "fk_stephalving_unified.csv", index=False)
    np.savez(out_dir / "fk_curves.npz", **fk_curves_all)

    manifest = {
        "suite": "nearwall",
        "device": str(device),
        "total_runtime_s": time.perf_counter() - t0_all,
        "anchor_pass": anchor_detail["sandwich_pass"],
        "elem_C_B_core_ceil": l1_checks["C_B_core_elem_M12_ceil"],
        "elem_C_B_u_ceil": l1_checks["C_B_u_ceil"],
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nNear-wall and ablation analyses complete in {manifest['total_runtime_s']:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
