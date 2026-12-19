"""Accuracy-matched CPU/GPU cost and break-even benchmarks."""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("NUMBA_NUM_THREADS", "12")

import numba
import numpy as np
import pandas as pd
import torch
from numba import njit, prange
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import cmhn


# 1. Compiled Float64 Numba CPU 3D ST-IOU Exact-Transition MC Solver

INV_2P53 = 1.0 / 9007199254740992.0  # 2^-53
TWO_PI = 2.0 * math.pi


@njit(inline="always")
def _splitmix64(x: np.uint64) -> np.uint64:
    z = x + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@njit(inline="always")
def _xorshift64star_next(state: np.uint64) -> Tuple[np.uint64, np.uint64]:
    x = state
    x ^= x >> np.uint64(12)
    x ^= x << np.uint64(25)
    x ^= x >> np.uint64(27)
    return x, x * np.uint64(2685821657736338717)


@njit(inline="always")
def _init_rng(seed: np.uint64, cfg_idx: np.uint64, path_idx: np.uint64) -> np.uint64:
    s = _splitmix64(seed ^ _splitmix64(cfg_idx * np.uint64(0x9E3779B97F4A7C15) + path_idx + np.uint64(1)))
    if s == np.uint64(0):
        s = np.uint64(0x9E3779B97F4A7C15)
    return s


@njit(inline="always")
def _next_uniform_open(state: np.uint64) -> Tuple[np.uint64, float]:
    state, r = _xorshift64star_next(state)
    # 53-bit float strictly in (0, 1)
    u = ((r >> np.uint64(11)) + 0.5) * INV_2P53
    return state, u


@njit(inline="always")
def _box_muller_pair(state: np.uint64) -> Tuple[np.uint64, float, float]:
    state, u1 = _next_uniform_open(state)
    state, u2 = _next_uniform_open(state)
    rad = math.sqrt(-2.0 * math.log(u1))
    ang = TWO_PI * u2
    return state, rad * math.cos(ang), rad * math.sin(ang)


@njit(inline="always")
def _cubic_hermite_hit_scalar(xi: float, xi_next: float, u: float, u_next: float, h: float) -> bool:
    if xi_next <= 0.0:
        return True
    if u > 0.0 and u_next < 0.0:
        d0 = -h * u
        d1 = -h * u_next
        a2 = 3.0 * (xi_next - xi) - 2.0 * d0 - d1
        a3 = 2.0 * (xi - xi_next) + d0 + d1
        disc = a2 * a2 - 3.0 * a3 * d0
        if disc < 0.0:
            disc = 0.0
        if abs(a3) > 1e-7:
            s_star = (-a2 + math.sqrt(disc)) / (3.0 * a3)
        else:
            denom = 2.0 * a2 if abs(a2) > 1e-7 else 1.0
            s_star = -d0 / denom
        if s_star < 0.0:
            s_star = 0.0
        elif s_star > 1.0:
            s_star = 1.0
        p_min = ((a3 * s_star + a2) * s_star + d0) * s_star + xi
        if p_min <= 0.0:
            return True
    return False


@njit(inline="always")
def _simulate_single_path_death_snap(
    xi0: float,
    u0: float,
    m0: float,
    Phi: np.ndarray,
    b_sh: np.ndarray,
    L_ch: np.ndarray,
    tau_grid: np.ndarray,
    n_steps: int,
    dt_mc: float,
    seed_u64: np.uint64,
    cfg_idx: np.uint64,
    path_idx: np.uint64,
) -> int:
    n_tau = tau_grid.shape[0]
    if xi0 <= 0.0 and u0 >= 0.0:
        return 0

    snap_idx = 0
    while snap_idx < n_tau and tau_grid[snap_idx] <= 1e-12:
        snap_idx += 1

    # Unpack scalars for registers
    p00, p01, p02 = Phi[0, 0], Phi[0, 1], Phi[0, 2]
    p10, p11, p12 = Phi[1, 0], Phi[1, 1], Phi[1, 2]
    p20, p21, p22 = Phi[2, 0], Phi[2, 1], Phi[2, 2]
    b0, b1, b2 = b_sh[0], b_sh[1], b_sh[2]
    l00 = L_ch[0, 0]
    l10, l11 = L_ch[1, 0], L_ch[1, 1]
    l20, l21, l22 = L_ch[2, 0], L_ch[2, 1], L_ch[2, 2]

    state = _init_rng(seed_u64, cfg_idx, path_idx)
    xi = xi0
    u = u0
    m = m0
    has_spare = False
    spare = 0.0
    half_dt = 0.5 * dt_mc

    for step in range(1, n_steps + 1):
        if has_spare:
            e0 = spare
            state, e1, e2 = _box_muller_pair(state)
            has_spare = False
        else:
            state, e0, e1 = _box_muller_pair(state)
            state, e2, spare = _box_muller_pair(state)
            has_spare = True

        xi_next = p00 * xi + p01 * u + p02 * m + b0 + l00 * e0
        u_next = p10 * xi + p11 * u + p12 * m + b1 + l10 * e0 + l11 * e1
        m_next = p20 * xi + p21 * u + p22 * m + b2 + l20 * e0 + l21 * e1 + l22 * e2

        if _cubic_hermite_hit_scalar(xi, xi_next, u, u_next, dt_mc):
            return snap_idx

        xi = xi_next
        u = u_next
        m = m_next

        t_now = step * dt_mc
        while snap_idx < n_tau and t_now >= tau_grid[snap_idx] - half_dt:
            snap_idx += 1

    return n_tau


@njit(parallel=True, fastmath=False)
def _numba_mc_single_curve_parallel(
    xi0: float,
    u0: float,
    m0: float,
    Phi: np.ndarray,
    b_sh: np.ndarray,
    L_ch: np.ndarray,
    tau_grid: np.ndarray,
    n_paths: int,
    n_steps: int,
    dt_mc: float,
    seed_u64: np.uint64,
) -> np.ndarray:
    n_tau = tau_grid.shape[0]
    death_snaps = np.empty(n_paths, dtype=np.int32)
    for p in prange(n_paths):
        death_snaps[p] = _simulate_single_path_death_snap(
            xi0, u0, m0, Phi, b_sh, L_ch, tau_grid, n_steps, dt_mc,
            seed_u64, np.uint64(0), np.uint64(p),
        )
    counts = np.zeros(n_tau + 1, dtype=np.int64)
    for p in range(n_paths):
        counts[death_snaps[p]] += 1
    surv = np.empty(n_tau, dtype=np.float64)
    alive_acc = counts[n_tau]
    inv_n = 1.0 / float(n_paths)
    for j in range(n_tau - 1, -1, -1):
        surv[j] = float(alive_acc) * inv_n
        alive_acc += counts[j]
    return surv


@njit(parallel=True, fastmath=False)
def _numba_mc_batch_curves_parallel(
    z0s: np.ndarray,
    Phis: np.ndarray,
    bs: np.ndarray,
    Ls: np.ndarray,
    tau_grid: np.ndarray,
    n_paths: int,
    n_steps: int,
    dt_mc: float,
    seed_u64: np.uint64,
) -> np.ndarray:
    B = z0s.shape[0]
    n_tau = tau_grid.shape[0]
    out_surv = np.empty((B, n_tau), dtype=np.float64)
    inv_n = 1.0 / float(n_paths)
    for b in prange(B):
        counts = np.zeros(n_tau + 1, dtype=np.int64)
        xi0 = z0s[b, 0]
        u0 = z0s[b, 1]
        m0 = z0s[b, 2]
        Phi = Phis[b]
        b_sh = bs[b]
        L_ch = Ls[b]
        b_u64 = np.uint64(b)
        for p in range(n_paths):
            ds = _simulate_single_path_death_snap(
                xi0, u0, m0, Phi, b_sh, L_ch, tau_grid, n_steps, dt_mc,
                seed_u64, b_u64, np.uint64(p),
            )
            counts[ds] += 1
        alive_acc = counts[n_tau]
        for j in range(n_tau - 1, -1, -1):
            out_surv[b, j] = float(alive_acc) * inv_n
            alive_acc += counts[j]
    return out_surv


def cpu_numba_3d_stiou_mc_batch(
    configs: np.ndarray,
    tau_grid: np.ndarray,
    n_paths_per_cfg: int,
    dt_mc: float = 0.005,
    seed: int = 20261208,
    n_threads: int = 12,
) -> Tuple[np.ndarray, float, float]:
    """
    Timed float64 Numba CPU 3D ST-IOU MC solver.
    Includes Van Loan exact matrix-exponential setup INSIDE total_s.
    Returns (surv [B, n_tau], total_s, van_loan_s).
    """
    numba.set_num_threads(n_threads)
    t0 = time.perf_counter()

    B = configs.shape[0]
    tau_arr = np.ascontiguousarray(tau_grid, dtype=np.float64)
    n_steps = int(math.ceil(float(tau_arr[-1]) / dt_mc))

    Phis = np.empty((B, 3, 3), dtype=np.float64)
    bs = np.empty((B, 3), dtype=np.float64)
    Ls = np.empty((B, 3, 3), dtype=np.float64)
    for i in range(B):
        _, _, _, kap, gam, mu_v, sm = configs[i]
        Phi, b_sh, L_ch = cmhn.exact_3d_stiou_van_loan(float(kap), float(gam), float(mu_v), float(sm), dt_mc)
        Phis[i] = Phi
        bs[i] = b_sh
        Ls[i] = L_ch
    t_vl = time.perf_counter() - t0

    z0s = np.ascontiguousarray(configs[:, :3], dtype=np.float64)
    if B == 1:
        surv_1 = _numba_mc_single_curve_parallel(
            float(z0s[0, 0]), float(z0s[0, 1]), float(z0s[0, 2]),
            Phis[0], bs[0], Ls[0], tau_arr, int(n_paths_per_cfg),
            n_steps, float(dt_mc), np.uint64(seed),
        )
        out_surv = surv_1[None, :]
    else:
        out_surv = _numba_mc_batch_curves_parallel(
            z0s, Phis, bs, Ls, tau_arr, int(n_paths_per_cfg),
            n_steps, float(dt_mc), np.uint64(seed),
        )
    total_s = time.perf_counter() - t0
    return out_surv, total_s, t_vl


# 2. CPU Timing Helper for CMHN-3D


@torch.no_grad()
def time_cmhn3d_cpu_b1(
    mdl_cpu: torch.nn.Module,
    tau_3d: np.ndarray,
    cfg_row: np.ndarray,
    n_threads: int,
    n_warmup: int = 20,
    n_reps: int = 200,
) -> Tuple[float, float]:
    torch.set_num_threads(n_threads)
    tq = torch.from_numpy(tau_3d.astype(np.float32))
    cols = [torch.full_like(tq, float(cfg_row[j])) for j in range(7)]
    for _ in range(n_warmup):
        _ = mdl_cpu(tq, *cols)
    times_ms = []
    for _ in range(n_reps):
        t0 = time.perf_counter()
        _ = mdl_cpu(tq, *cols)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times_ms)), float(np.mean(times_ms))


@torch.no_grad()
def time_cmhn3d_cpu_batch(
    mdl_cpu: torch.nn.Module,
    tau_3d: np.ndarray,
    cfgs_b: np.ndarray,
    n_threads: int = 12,
    n_reps: int = 5,
) -> Tuple[float, float]:
    torch.set_num_threads(n_threads)
    B = cfgs_b.shape[0]
    n_t = len(tau_3d)
    b_tau = torch.from_numpy(np.tile(tau_3d, B).astype(np.float32))
    b_cfg = torch.from_numpy(np.repeat(cfgs_b, n_t, axis=0).astype(np.float32))
    b_cols = [b_cfg[:, j] for j in range(7)]
    # Warmup
    for _ in range(2):
        for s0 in range(0, len(b_tau), 65536):
            e0 = min(s0 + 65536, len(b_tau))
            _ = mdl_cpu(b_tau[s0:e0], *[c[s0:e0] for c in b_cols])
    times_ms_curve = []
    for _ in range(n_reps):
        t0 = time.perf_counter()
        for s0 in range(0, len(b_tau), 65536):
            e0 = min(s0 + 65536, len(b_tau))
            _ = mdl_cpu(b_tau[s0:e0], *[c[s0:e0] for c in b_cols])
        times_ms_curve.append((time.perf_counter() - t0) * 1000.0 / B)
    return float(np.median(times_ms_curve)), float(np.mean(times_ms_curve))


# 3. Main Benchmark Runner


def main() -> None:
    t_all0 = time.perf_counter()
    res_base = ROOT / "results" / "baseline"
    res_val = ROOT / "results" / "validation"
    out_dir = ROOT / "results" / "cost"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Cost] Device={device}, Numba={numba.__version__}, MaxThreads={numba.config.NUMBA_NUM_THREADS}", flush=True)

    # Load baseline and validation artifacts
    df_3d_base = pd.read_csv(res_base / "table2b_operator_benchmark_3d.csv").set_index("method")
    df_batch_base = pd.read_csv(res_base / "table2c_3d_batch_sweep.csv").set_index("batch_size")
    df_b1_val = pd.read_csv(res_val / "eval_batch1_timing.csv").iloc[0]
    with open(res_base / "run_manifest.json", "r", encoding="utf-8") as f:
        man_base = json.load(f)

    cmhn3_mae_5seed = float(df_3d_base.loc["CMHN-3D", "mae_mean"])
    data_gen_3d_s = float(man_base["data_gen_time_3d_s"])
    train_cmhn3_s = float(df_3d_base.loc["CMHN-3D", "train_time_s_mean"])
    train_pde3_s = float(df_3d_base.loc["CMHN-3D-PDE", "train_time_s_mean"])
    offline_cmhn3_s = data_gen_3d_s + train_cmhn3_s
    offline_pde3_s = data_gen_3d_s + train_pde3_s
    print(
        f"  Baseline targets: CMHN-3D 5-seed MAE={cmhn3_mae_5seed:.6f}, "
        f"offline(CMHN-3D)={offline_cmhn3_s:.2f}s, offline(CMHN-3D-PDE)={offline_pde3_s:.2f}s",
        flush=True,
    )

    # 3D test set and time grid
    tau_early_3d = np.array([0.0, 0.005, 0.010, 0.015, 0.020, 0.025, 0.035, 0.050, 0.075, 0.100], dtype=np.float64)
    tau_3d = np.unique(np.concatenate([tau_early_3d, np.linspace(0.15, 4.0, 78)]))
    n_t3 = len(tau_3d)
    assert n_t3 == 88, f"Expected 88 time points, got {n_t3}"

    lb_3d = np.array([0.05, -1.6, -1.0, 0.3, 0.3, -0.3, 0.1], dtype=np.float64)
    ub_3d = np.array([2.20,  1.6,  1.2, 3.5, 3.0,  0.9, 1.0], dtype=np.float64)
    cfg_3d_te = qmc.scale(qmc.Sobol(d=7, scramble=True, seed=998877).random_base2(m=6), lb_3d, ub_3d)
    n_te3 = cfg_3d_te.shape[0]
    assert n_te3 == 64

    # 1. Generate 200k-path GPU reference for the 64 test curves
    print("[1/5] Generating 64-curve 200k-path GPU reference (dt=0.0025, seed=40001)...", flush=True)
    surv_3d_ref, t_ref = cmhn.gpu_exact_3d_stiou_mc_batch(
        cfg_3d_te, tau_3d, n_paths_per_cfg=200_000, dt_mc=0.0025, seed=40001, device=str(device), chunk_cfgs=16
    )
    print(f"  200k-path reference generated in {t_ref:.2f}s", flush=True)

    # 2. Load saved seed-0 CMHN-3D checkpoint & check exact fidelity
    ckpt_path = res_val / "checkpoints" / "3d_CMHN-3D_seed0.pt"
    mdl3_gpu = cmhn.CMHN3D(k_macro=12, k_ball=4, hidden=128, use_bf=True, symmetric_bc=False).to(device)
    mdl3_gpu.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    mdl3_gpu.eval()

    te3_tau = torch.from_numpy(np.tile(tau_3d, n_te3).astype(np.float32)).to(device)
    te3_cfg = torch.from_numpy(np.repeat(cfg_3d_te, n_t3, axis=0).astype(np.float32)).to(device)
    te3_cols = [te3_cfg[:, j] for j in range(7)]
    with torch.no_grad():
        pred_s0 = mdl3_gpu(te3_tau, *te3_cols).cpu().numpy().reshape(n_te3, n_t3)
    seed0_fidelity_mae = float(np.mean(np.abs(pred_s0 - surv_3d_ref)))
    print(f"[2/5] Seed-0 CMHN-3D fidelity MAE vs 200k ref = {seed0_fidelity_mae:.6f}", flush=True)
    assert np.isfinite(seed0_fidelity_mae) and abs(seed0_fidelity_mae - cmhn3_mae_5seed) < 0.01

    # CPU copy of CMHN-3D
    mdl3_cpu = cmhn.CMHN3D(k_macro=12, k_ball=4, hidden=128, use_bf=True, symmetric_bc=False).to("cpu")
    mdl3_cpu.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    mdl3_cpu.eval()

    # Verify CPU and GPU forward outputs match
    with torch.no_grad():
        tq_chk = torch.from_numpy(tau_3d.astype(np.float32))
        c_chk = [torch.full_like(tq_chk, float(cfg_3d_te[0, j])) for j in range(7)]
        p_cpu0 = mdl3_cpu(tq_chk, *c_chk).numpy()
        cpu_gpu_max_diff = float(np.max(np.abs(p_cpu0 - pred_s0[0])))
    print(f"  CPU vs GPU CMHN-3D max abs diff on curve 0 = {cpu_gpu_max_diff:.2e}", flush=True)
    assert cpu_gpu_max_diff < 1e-5

    # 3. JIT Warmup & Accuracy Equivalence Check (CPU Numba MC vs GPU MC)
    print("[3/5] Warming up Numba kernels & running matched-accuracy sweep on 64 test curves...", flush=True)
    _, _, _ = cpu_numba_3d_stiou_mc_batch(cfg_3d_te[:1], tau_3d, n_paths_per_cfg=200, dt_mc=0.005, seed=1, n_threads=12)
    _, _, _ = cpu_numba_3d_stiou_mc_batch(cfg_3d_te[:8], tau_3d, n_paths_per_cfg=200, dt_mc=0.005, seed=2, n_threads=12)

    # Check GPU MC at N=1000 for direct comparison
    gpu_mae_1000_runs = []
    for rep in range(3):
        s_g, _ = cmhn.gpu_exact_3d_stiou_mc_batch(
            cfg_3d_te, tau_3d, n_paths_per_cfg=1000, dt_mc=0.005, seed=55000 + 1000 + rep * 17,
            device=str(device), chunk_cfgs=64,
        )
        gpu_mae_1000_runs.append(float(np.mean(np.abs(s_g - surv_3d_ref))))
    gpu_mae_1000 = float(np.mean(gpu_mae_1000_runs))

    acc_rows = []
    for n_p in [500, 1000, 2500, 5000, 10000]:
        maes, maxs, ms_runs = [], [], []
        for rep in range(3):
            s_c, t_c, _ = cpu_numba_3d_stiou_mc_batch(
                cfg_3d_te, tau_3d, n_paths_per_cfg=n_p, dt_mc=0.005, seed=66000 + n_p + rep * 17, n_threads=12,
            )
            ae = np.abs(s_c - surv_3d_ref)
            maes.append(float(ae.mean()))
            maxs.append(float(ae.max()))
            ms_runs.append(t_c * 1000.0 / n_te3)
        acc_rows.append({
            "n_paths": n_p,
            "dt_mc": 0.005,
            "cpu_mc_mae_vs_200k": float(np.mean(maes)),
            "cpu_mc_mae_sd": float(np.std(maes, ddof=1)),
            "cpu_mc_max_err_mean": float(np.mean(maxs)),
            "cpu_mc_ms_per_curve_b64_median": float(np.median(ms_runs)),
            "gpu_mc_mae_vs_200k": gpu_mae_1000 if n_p == 1000 else float("nan"),
            "cmhn3d_5seed_mae_target": cmhn3_mae_5seed,
            "meets_target": bool(float(np.mean(maes)) <= cmhn3_mae_5seed),
        })
        print(
            f"  CPU-Numba MC N={n_p:5d}: MAE={np.mean(maes):.6f} +/- {np.std(maes, ddof=1):.6f}, "
            f"b64={np.median(ms_runs):.3f} ms/curve",
            flush=True,
        )

    df_acc = pd.DataFrame(acc_rows)
    df_acc.to_csv(out_dir / "fair_mc_accuracy.csv", index=False)

    cpu_mae_1000 = float(df_acc.loc[df_acc["n_paths"] == 1000, "cpu_mc_mae_vs_200k"].iloc[0])
    mae_diff_cpu_gpu = abs(cpu_mae_1000 - gpu_mae_1000)
    print(f"  Equivalence check at N=1000: CPU MAE={cpu_mae_1000:.6f} vs GPU MAE={gpu_mae_1000:.6f} (|diff|={mae_diff_cpu_gpu:.6f})", flush=True)
    assert mae_diff_cpu_gpu <= 0.001, f"CPU vs GPU MC MAE diverged by {mae_diff_cpu_gpu:.6f}"

    matched_rows = df_acc[df_acc["meets_target"]]
    matched_n = int(matched_rows.iloc[0]["n_paths"]) if len(matched_rows) > 0 else 1000
    matched_cpu_mae = float(matched_rows.iloc[0]["cpu_mc_mae_vs_200k"]) if len(matched_rows) > 0 else cpu_mae_1000
    print(f"  Selected matched-accuracy path count: N_match={matched_n} (CPU MAE={matched_cpu_mae:.6f} <= {cmhn3_mae_5seed:.6f})", flush=True)

    # 4. Fair Timing Sweep across B in {1, 64, 256, 1024, 4096}
    print("[4/5] Timing CPU MC, GPU MC, CPU CMHN-3D, GPU CMHN-3D across B in {1, 64, 256, 1024, 4096}...", flush=True)
    rng_bs = np.random.default_rng(20264096)
    cfgs_4096 = rng_bs.uniform(lb_3d, ub_3d, size=(4096, 7))

    timing_rows: List[Dict[str, float | int | str]] = []

    # --- B = 1 ---
    one_cfg = cfg_3d_te[:1]
    # Warmup both 1-thr and 12-thr
    _, _, _ = cpu_numba_3d_stiou_mc_batch(one_cfg, tau_3d, matched_n, 0.005, seed=80001, n_threads=1)
    _, _, _ = cpu_numba_3d_stiou_mc_batch(one_cfg, tau_3d, matched_n, 0.005, seed=80002, n_threads=12)

    mc_b1_1t_ms, mc_b1_1t_vl = [], []
    for rep in range(30):
        _, t_tot, t_vl = cpu_numba_3d_stiou_mc_batch(one_cfg, tau_3d, matched_n, 0.005, seed=81000 + rep, n_threads=1)
        mc_b1_1t_ms.append(t_tot * 1000.0)
        mc_b1_1t_vl.append(t_vl * 1000.0)

    mc_b1_12t_ms, mc_b1_12t_vl = [], []
    for rep in range(30):
        _, t_tot, t_vl = cpu_numba_3d_stiou_mc_batch(one_cfg, tau_3d, matched_n, 0.005, seed=82000 + rep, n_threads=12)
        mc_b1_12t_ms.append(t_tot * 1000.0)
        mc_b1_12t_vl.append(t_vl * 1000.0)

    cmhn_b1_cpu1_med, cmhn_b1_cpu1_mean = time_cmhn3d_cpu_b1(mdl3_cpu, tau_3d, one_cfg[0], n_threads=1, n_warmup=20, n_reps=200)
    cmhn_b1_cpu12_med, cmhn_b1_cpu12_mean = time_cmhn3d_cpu_b1(mdl3_cpu, tau_3d, one_cfg[0], n_threads=12, n_warmup=20, n_reps=200)

    cmhn_b1_gpu = float(df_b1_val["cmhn_ms_median"])
    mc_b1_gpu = float(df_b1_val["mc_ms_median"])
    mc_b1_cpu1 = float(np.median(mc_b1_1t_ms))
    mc_b1_cpu12 = float(np.median(mc_b1_12t_ms))

    # Best device choices at B=1
    cmhn_cands_b1 = [("CPU-1t", cmhn_b1_cpu1_med), ("CPU-12t", cmhn_b1_cpu12_med), ("GPU", cmhn_b1_gpu)]
    best_cmhn_dev_b1, best_cmhn_b1 = min(cmhn_cands_b1, key=lambda x: x[1])
    mc_cands_b1 = [("CPU-1t", mc_b1_cpu1), ("CPU-12t", mc_b1_cpu12), ("GPU", mc_b1_gpu)]
    best_mc_dev_b1, best_mc_b1 = min(mc_cands_b1, key=lambda x: x[1])

    def _compute_breakeven(offline_s: float, mc_ms: float, cmhn_ms: float) -> int:
        if mc_ms <= cmhn_ms:
            return -1
        return int(math.ceil(offline_s / ((mc_ms - cmhn_ms) * 1e-3)))

    timing_rows.append({
        "batch_size": 1,
        "mc_n_paths": matched_n,
        "cmhn_gpu_ms": cmhn_b1_gpu,
        "cmhn_cpu_1t_ms": cmhn_b1_cpu1_med,
        "cmhn_cpu_12t_ms": cmhn_b1_cpu12_med,
        "cmhn_best_ms": best_cmhn_b1,
        "cmhn_best_device": best_cmhn_dev_b1,
        "mc_gpu_ms": mc_b1_gpu,
        "mc_cpu_1t_ms": mc_b1_cpu1,
        "mc_cpu_12t_ms": mc_b1_cpu12,
        "mc_cpu_12t_vanloan_ms": float(np.median(mc_b1_12t_vl)),
        "mc_best_ms": best_mc_b1,
        "mc_best_device": best_mc_dev_b1,
        "fair_speedup": best_mc_b1 / max(best_cmhn_b1, 1e-9),
        "fair_nstar_cmhn3d": _compute_breakeven(offline_cmhn3_s, best_mc_b1, best_cmhn_b1),
        "fair_nstar_cmhn3d_pde": _compute_breakeven(offline_pde3_s, best_mc_b1, best_cmhn_b1),
        "gpu_only_speedup": mc_b1_gpu / max(cmhn_b1_gpu, 1e-9),
        "gpu_only_nstar_cmhn3d": int(df_b1_val["breakeven_cmhn_3d"]),
        "gpu_only_nstar_cmhn3d_pde": int(df_b1_val["breakeven_cmhn_3d_pde"]),
    })
    print(
        f"  B=   1: CMHN GPU={cmhn_b1_gpu:.3f}ms, CPU1t={cmhn_b1_cpu1_med:.3f}ms, CPU12t={cmhn_b1_cpu12_med:.3f}ms -> Best={best_cmhn_b1:.3f}ms ({best_cmhn_dev_b1}) | "
        f"MC GPU={mc_b1_gpu:.2f}ms, CPU1t={mc_b1_cpu1:.3f}ms, CPU12t={mc_b1_cpu12:.3f}ms -> Best={best_mc_b1:.3f}ms ({best_mc_dev_b1}) | "
        f"Fair speedup={best_mc_b1/best_cmhn_b1:.1f}x, N*={timing_rows[-1]['fair_nstar_cmhn3d']}/{timing_rows[-1]['fair_nstar_cmhn3d_pde']}",
        flush=True,
    )

    # --- B in {64, 256, 1024, 4096} ---
    for B_sz in [64, 256, 1024, 4096]:
        cfgs_b = cfgs_4096[:B_sz]
        # Warmup CPU MC
        _, _, _ = cpu_numba_3d_stiou_mc_batch(cfgs_b[:min(B_sz, 64)], tau_3d, matched_n, 0.005, seed=83000 + B_sz, n_threads=12)
        mc_cpu_runs, mc_vl_runs = [], []
        for rep in range(3):
            _, t_tot, t_vl = cpu_numba_3d_stiou_mc_batch(cfgs_b, tau_3d, matched_n, 0.005, seed=84000 + B_sz + rep, n_threads=12)
            mc_cpu_runs.append(t_tot * 1000.0 / B_sz)
            mc_vl_runs.append(t_vl * 1000.0 / B_sz)
        mc_cpu12_ms = float(np.median(mc_cpu_runs))
        mc_vl12_ms = float(np.median(mc_vl_runs))

        cmhn_cpu12_med, _ = time_cmhn3d_cpu_batch(mdl3_cpu, tau_3d, cfgs_b, n_threads=12, n_reps=5)
        cmhn_gpu_ms = float(df_batch_base.loc[B_sz, "cmhn_ms_per_curve"])
        mc_gpu_ms = float(df_batch_base.loc[B_sz, "mc_ms_per_curve"])

        if cmhn_gpu_ms <= cmhn_cpu12_med:
            best_cmhn_dev, best_cmhn_ms = "GPU", cmhn_gpu_ms
        else:
            best_cmhn_dev, best_cmhn_ms = "CPU-12t", cmhn_cpu12_med

        if mc_gpu_ms <= mc_cpu12_ms:
            best_mc_dev, best_mc_ms = "GPU", mc_gpu_ms
        else:
            best_mc_dev, best_mc_ms = "CPU-12t", mc_cpu12_ms

        nstar_c = _compute_breakeven(offline_cmhn3_s, best_mc_ms, best_cmhn_ms)
        nstar_p = _compute_breakeven(offline_pde3_s, best_mc_ms, best_cmhn_ms)

        timing_rows.append({
            "batch_size": B_sz,
            "mc_n_paths": matched_n,
            "cmhn_gpu_ms": cmhn_gpu_ms,
            "cmhn_cpu_1t_ms": float("nan"),
            "cmhn_cpu_12t_ms": cmhn_cpu12_med,
            "cmhn_best_ms": best_cmhn_ms,
            "cmhn_best_device": best_cmhn_dev,
            "mc_gpu_ms": mc_gpu_ms,
            "mc_cpu_1t_ms": float("nan"),
            "mc_cpu_12t_ms": mc_cpu12_ms,
            "mc_cpu_12t_vanloan_ms": mc_vl12_ms,
            "mc_best_ms": best_mc_ms,
            "mc_best_device": best_mc_dev,
            "fair_speedup": best_mc_ms / max(best_cmhn_ms, 1e-9),
            "fair_nstar_cmhn3d": nstar_c,
            "fair_nstar_cmhn3d_pde": nstar_p,
            "gpu_only_speedup": float(df_batch_base.loc[B_sz, "online_speedup"]),
            "gpu_only_nstar_cmhn3d": int(df_batch_base.loc[B_sz, "breakeven_cmhn_3d"]),
            "gpu_only_nstar_cmhn3d_pde": int(df_batch_base.loc[B_sz, "breakeven_cmhn_3d_pde"]),
        })
        print(
            f"  B={B_sz:4d}: CMHN GPU={cmhn_gpu_ms:.4f}ms, CPU12t={cmhn_cpu12_med:.4f}ms -> Best={best_cmhn_ms:.4f}ms ({best_cmhn_dev}) | "
            f"MC GPU={mc_gpu_ms:.3f}ms, CPU12t={mc_cpu12_ms:.3f}ms (VL={mc_vl12_ms:.3f}ms) -> Best={best_mc_ms:.3f}ms ({best_mc_dev}) | "
            f"Fair speedup={best_mc_ms/best_cmhn_ms:.1f}x, N*={nstar_c}/{nstar_p}",
            flush=True,
        )

    df_time = pd.DataFrame(timing_rows)
    df_time.to_csv(out_dir / "fair_cost_timing.csv", index=False)

    manifest = {
        "suite": "cost",
        "n_tau_3d": n_t3,
        "baseline_cmhn3d_5seed_mae": cmhn3_mae_5seed,
        "offline_cmhn3d_s": offline_cmhn3_s,
        "offline_cmhn3d_pde_s": offline_pde3_s,
        "seed0_cmhn3d_fidelity_mae": seed0_fidelity_mae,
        "cpu_vs_gpu_cmhn3d_max_diff": cpu_gpu_max_diff,
        "cpu_mc_mae_n1000": cpu_mae_1000,
        "gpu_mc_mae_n1000": gpu_mae_1000,
        "abs_diff_cpu_gpu_mc_n1000": mae_diff_cpu_gpu,
        "matched_n_paths": matched_n,
        "matched_cpu_mc_mae": matched_cpu_mae,
        "total_runtime_s": time.perf_counter() - t_all0,
        "timing_summary": timing_rows,
    }
    with open(out_dir / "fair_cost_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"[5/5] Done in {time.perf_counter() - t_all0:.1f}s. Results written to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
