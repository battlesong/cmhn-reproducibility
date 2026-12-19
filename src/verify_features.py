"""Feature, covariance, residual, and near-wall verification routines."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import mpmath as mp
import numpy as np
import sympy as sp
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cmhn


mp.mp.dps = 50


def verify_feature_identifiability_and_silu() -> dict:
    # 1. Low-kappa clamping check on CMHN3D (kappa_1=0.01 vs kappa_2=0.04 < 0.05)
    torch.manual_seed(20261215)
    mdl3 = cmhn.CMHN3D(use_bf=True, symmetric_bc=False).double().eval()
    tau = torch.tensor([2.0], dtype=torch.float64)
    z1 = [torch.tensor([val], dtype=torch.float64) for val in (1.0, 0.0, 0.0, 0.01, 1.0, 0.0, 0.5)]
    z2 = [torch.tensor([val], dtype=torch.float64) for val in (1.0, 0.0, 0.0, 0.04, 1.0, 0.0, 0.5)]

    with torch.no_grad():
        s1, f1 = mdl3.forward_with_density(tau, *z1)
        s2, f2 = mdl3.forward_with_density(tau, *z2)
        c1 = mdl3._params_from_trunk(*z1)
        c2 = mdl3._params_from_trunk(*z2)

    param_max_diff = max(float(torch.max(torch.abs(a - b)).item()) for a, b in zip(c1, c2))
    surv_diff_clamp = float(torch.abs(s1 - s2).item())
    dens_diff_clamp = float(torch.abs(f1 - f2).item())
    target_err_lb = 0.5 * abs(math.exp(-0.01 * 2.0) - math.exp(-0.04 * 2.0))

    # 2. Symbolic injectivity of coordinate projection submaps on Z_id^(2) and Z_id^(3)
    xi, u, m, kap, gam, mu, sm = sp.symbols("xi u m kappa gamma mu sigma_m", real=True)
    # On Z_id^(2): kappa >= 0 => kappa_+ = kappa
    proj_2d = sp.Matrix([kap, mu, xi, u])
    vars_2d = sp.Matrix([kap, mu, xi, u])
    jac_2d = int(proj_2d.jacobian(vars_2d).det())

    # On Z_id^(3): kappa >= 0.05, gamma >= 0.05 => kappa_e = kappa, gamma_e = gamma
    proj_3d = sp.Matrix([kap, gam, mu, sm, xi, u, m])
    vars_3d = sp.Matrix([kap, gam, mu, sm, xi, u, m])
    jac_3d = int(proj_3d.jacobian(vars_3d).det())

    # Numerical random-pair separation test on 10,000 distinct pairs inside Z_id^(2) and Z_id^(3)
    rng = np.random.default_rng(20261215)
    n_pairs = 10_000
    # 2D pairs in (0, 3] x [-3, 3] x [0, 4] x [-1, 1]
    a2 = np.column_stack([
        rng.uniform(1e-4, 3.0, n_pairs), rng.uniform(-3.0, 3.0, n_pairs),
        rng.uniform(0.0, 4.0, n_pairs), rng.uniform(-1.0, 1.0, n_pairs),
    ])
    b2 = np.column_stack([
        rng.uniform(1e-4, 3.0, n_pairs), rng.uniform(-3.0, 3.0, n_pairs),
        rng.uniform(0.0, 4.0, n_pairs), rng.uniform(-1.0, 1.0, n_pairs),
    ])
    def _feat2(arr):
        xi_, u_, k_, m_ = arr[:, 0], arr[:, 1], np.maximum(arr[:, 2], 0.0), arr[:, 3]
        return np.column_stack([k_, np.log1p(k_), m_, m_ / (1.0 + k_), xi_, u_])
    min_ratio_2d = float(np.min(np.linalg.norm(_feat2(a2) - _feat2(b2), axis=1) / np.linalg.norm(a2 - b2, axis=1)))

    # 3D pairs in Z_id^(3): kappa >= 0.05, gamma >= 0.05
    a3 = np.column_stack([
        rng.uniform(1e-4, 3.0, n_pairs), rng.uniform(-3.0, 3.0, n_pairs), rng.uniform(-2.0, 2.0, n_pairs),
        rng.uniform(0.05, 4.0, n_pairs), rng.uniform(0.05, 4.0, n_pairs),
        rng.uniform(-1.0, 1.0, n_pairs), rng.uniform(1e-3, 2.0, n_pairs),
    ])
    b3 = np.column_stack([
        rng.uniform(1e-4, 3.0, n_pairs), rng.uniform(-3.0, 3.0, n_pairs), rng.uniform(-2.0, 2.0, n_pairs),
        rng.uniform(0.05, 4.0, n_pairs), rng.uniform(0.05, 4.0, n_pairs),
        rng.uniform(-1.0, 1.0, n_pairs), rng.uniform(1e-3, 2.0, n_pairs),
    ])
    def _feat3(arr):
        xi_, u_, m_, k_, g_, mu_, sm_ = [arr[:, j] for j in range(7)]
        ke, ge = np.maximum(k_, 0.05), np.maximum(g_, 0.05)
        return np.column_stack([ke, np.log1p(ke), ge, np.log1p(ge), mu_, sm_, xi_, u_, m_])
    min_ratio_3d = float(np.min(np.linalg.norm(_feat3(a3) - _feat3(b3), axis=1) / np.linalg.norm(a3 - b3, axis=1)))

    # 3. Symbolic verification of SiLU head scaling lemma: (2/delta)*SiLU(delta*w) -> w
    w = sp.Symbol("w", real=True)
    silu = w / (1 + sp.exp(-w))
    silu_0 = sp.simplify(silu.subs(w, 0))
    silu_d1 = sp.simplify(sp.diff(silu, w))
    silu_d1_0 = sp.simplify(silu_d1.subs(w, 0))
    silu_d2 = sp.simplify(sp.diff(silu_d1, w))
    silu_d2_0 = sp.simplify(silu_d2.subs(w, 0))
    # Numerical check of sup_{w in R} |silu''(w)|
    ws = np.linspace(-20.0, 20.0, 400_001)
    sig = 1.0 / (1.0 + np.exp(-ws))
    d2_vals = sig * (1.0 - sig) * (2.0 + ws * (1.0 - 2.0 * sig))
    sup_abs_silu_d2 = float(np.max(np.abs(d2_vals)))

    # Empirical check of |(2/delta)*SiLU(delta*w) - w| <= 0.5 * delta * w^2
    scale_checks = []
    for delta in [1e-1, 1e-2, 1e-4]:
        w_test = np.linspace(-10.0, 10.0, 20_001)
        approx = (2.0 / delta) * (delta * w_test / (1.0 + np.exp(-delta * w_test)))
        err = np.abs(approx - w_test)
        bound = 0.5 * delta * (w_test ** 2)
        scale_checks.append({
            "delta": delta,
            "max_err_on_neg10_10": float(np.max(err)),
            "max_bound_violation": float(np.max(err - bound)),
        })

    return {
        "low_kappa_clamping_check_3d": {
            "z1_kappa": 0.01,
            "z2_kappa": 0.04,
            "tau": 2.0,
            "cmhn3d_param_max_diff": param_max_diff,
            "cmhn3d_surv_diff": surv_diff_clamp,
            "cmhn3d_dens_diff": dens_diff_clamp,
            "irreducible_error_lb_for_h_eq_kappa": target_err_lb,
            "clamping_invariance_verified": bool(surv_diff_clamp == 0.0 and param_max_diff == 0.0),
        },
        "injectivity_on_Z_id": {
            "jac_det_2d": jac_2d,
            "jac_det_3d": jac_3d,
            "min_lip_ratio_2d_10k_pairs": min_ratio_2d,
            "min_lip_ratio_3d_10k_pairs": min_ratio_3d,
            "both_injective_biLipschitz_lower_ge_1": bool(min_ratio_2d >= 1.0 - 1e-12 and min_ratio_3d >= 1.0 - 1e-12),
        },
        "silu_head_scaling": {
            "silu_0": str(silu_0),
            "silu_d1_0": str(silu_d1_0),
            "silu_d2_0": str(silu_d2_0),
            "sup_abs_silu_d2": sup_abs_silu_d2,
            "scale_checks": scale_checks,
        },
    }


def verify_short_time_cov_det_and_rice() -> dict:
    # 1. Symbolic short-time covariance matrix expansion via exact Picard / Taylor recursion
    # dSigma/ds = A*Sigma + Sigma*A^T + Q, Sigma(0) = 0 => Sigma(s) = sum_{n>=1} C_n s^n / n
    # with C_1 = Q, C_{n+1} = A C_n + C_n A^T.
    s, kap, gam, sm = sp.symbols("s kappa gamma sigma_m", positive=True)

    A2 = sp.Matrix([[0, -1], [0, -kap]])
    Q2 = sp.Matrix([[0, 0], [0, 1]])
    C2 = [Q2]
    for _ in range(6):
        C2.append(sp.expand(A2 * C2[-1] + C2[-1] * A2.T))
    Sig2 = sum((C2[k] * s ** (k + 1) / sp.factorial(k + 1) for k in range(len(C2))), sp.zeros(2, 2))
    det2_series = sp.series(Sig2.det(), s, 0, 7).removeO()

    A3 = sp.Matrix([[0, -1, 0], [0, -kap, kap], [0, 0, -gam]])
    Q3 = sp.Matrix([[0, 0, 0], [0, 1, 0], [0, 0, sm**2]])
    C3 = [Q3]
    for _ in range(7):
        C3.append(sp.expand(A3 * C3[-1] + C3[-1] * A3.T))
    Sig3 = sum((C3[k] * s ** (k + 1) / sp.factorial(k + 1) for k in range(len(C3))), sp.zeros(3, 3))
    det3_series = sp.series(Sig3.det(), s, 0, 7).removeO()

    # 2. 50-digit mpmath Rice downcrossing intensity nu_0^-(s, z) = p_{xi_s}(0) * E[(u_s)_+ | xi_s = 0]
    mp.mp.dps = 50
    def _mp_expm(M):
        return mp.expm(M)

    def rice_intensity_3d_mp(s_val, xi0, u0, m0, kap_v, gam_v, mu_v, sm_v):
        sv = mp.mpf(str(s_val))
        A = mp.matrix([[0, -1, 0], [0, -kap_v, kap_v], [0, 0, -gam_v]])
        c = mp.matrix([0, 0, gam_v * mu_v])
        Q = mp.matrix([[0, 0, 0], [0, 1, 0], [0, 0, sm_v**2]])
        M_vl = mp.zeros(6, 6)
        for i in range(3):
            for j in range(3):
                M_vl[i, j] = -A[i, j]
                M_vl[i, j + 3] = Q[i, j]
                M_vl[i + 3, j + 3] = A[j, i]
        E_vl = _mp_expm(M_vl * sv)
        Phi = mp.matrix(3, 3)
        B = mp.matrix(3, 3)
        for i in range(3):
            for j in range(3):
                Phi[i, j] = E_vl[j + 3, i + 3]
                B[i, j] = E_vl[i, j + 3]
        Cov = Phi * B
        M_aug = mp.zeros(4, 4)
        for i in range(3):
            for j in range(3):
                M_aug[i, j] = A[i, j]
            M_aug[i, 3] = c[i]
        E_aug = _mp_expm(M_aug * sv)
        z0 = mp.matrix([xi0, u0, m0])
        mean = Phi * z0 + mp.matrix([E_aug[0, 3], E_aug[1, 3], E_aug[2, 3]])

        m_x, m_u = mean[0], mean[1]
        v_xx, v_xu, v_uu = Cov[0, 0], Cov[0, 1], Cov[1, 1]
        p_x0 = mp.exp(-(m_x**2) / (2 * v_xx)) / mp.sqrt(2 * mp.pi * v_xx)
        m_cond = m_u + (v_xu / v_xx) * (-m_x)
        v_cond = max(v_uu - (v_xu**2) / v_xx, mp.mpf("1e-45"))
        sd_c = mp.sqrt(v_cond)
        zc = m_cond / sd_c
        ncdf = mp.erfc(-zc / mp.sqrt(2)) / 2
        npdf = mp.exp(-(zc**2) / 2) / mp.sqrt(2 * mp.pi)
        eu_pos = m_cond * ncdf + sd_c * npdf
        return p_x0 * eu_pos

    rice_cases = [
        ("2D_Kolm_k0",  0.10, 0.5, 0.0, 0.0, 1.0, 0.0, 0.0),
        ("2D_OU_k3p6",  0.10, 0.5, 0.5, 3.6, 1.0, 0.5, 0.0),
        ("3D_STIOU_hi", 0.10, 0.5, 0.4, 3.5, 3.0, 0.9, 1.0),
    ]
    rice_rows = []
    for name, xi0, u0, m0, kv, gv, muv, smv in rice_cases:
        per_s = []
        for sv in [0.05, 0.02, 0.01, 0.005]:
            nu = rice_intensity_3d_mp(sv, mp.mpf(str(xi0)), mp.mpf(str(u0)), mp.mpf(str(m0)),
                                      mp.mpf(str(kv)), mp.mpf(str(gv)), mp.mpf(str(muv)), mp.mpf(str(smv)))
            # Compare against s^{-5/2} * exp(-c * xi0^2 / s^3) with c = 0.25 (since leading exponent is 3/2 * xi_eff^2 / s^3)
            env = (mp.mpf(str(sv)) ** mp.mpf("-2.5")) * mp.exp(-mp.mpf("0.25") * (mp.mpf(str(xi0)) ** 2) / (mp.mpf(str(sv)) ** 3))
            per_s.append({
                "s": sv,
                "log10_rice_nu": float(mp.log10(nu)) if nu > 0 else -999.0,
                "ratio_nu_over_env": float(nu / env) if env > 0 else 0.0,
            })
        rice_rows.append({"case": name, "short_time_sweep": per_s})

    return {
        "det_Sigma_2d_series": str(det2_series),
        "det_Sigma_3d_series": str(det3_series),
        "d_eff_2d": 2.0,
        "d_eff_3d": 2.5,
        "rice_short_time_checks": rice_rows,
    }


def verify_complete_l1_ledger() -> dict:
    # 1. Exact SymPy check of R[exp(-Lambda - B)] = exp(-B)*R[exp(-Lambda)] + exp(-Lambda-B)*[...]
    t, xi, u, m, kap, gam, mu, sm = sp.symbols("t xi u m kappa gamma mu sigma_m", real=True)
    Lam = sp.Function("Lambda")(t, xi, u, m)
    B = sp.Function("B")(t, xi, u)
    S = sp.exp(-Lam - B)
    g = sp.exp(-Lam)

    def op_R(f):
        return (
            sp.diff(f, t) + u * sp.diff(f, xi)
            - kap * (m - u) * sp.diff(f, u) - gam * (mu - m) * sp.diff(f, m)
            - sp.Rational(1, 2) * sp.diff(f, u, 2)
            - sp.Rational(1, 2) * (sm**2) * sp.diff(f, m, 2)
        )

    lhs = op_R(S)
    rhs = sp.exp(-B) * op_R(g) + S * (
        -sp.diff(B, t) - u * sp.diff(B, xi)
        + (kap * (m - u) - sp.diff(Lam, u)) * sp.diff(B, u)
        + sp.Rational(1, 2) * sp.diff(B, u, 2)
        - sp.Rational(1, 2) * (sp.diff(B, u) ** 2)
    )
    residual_identity_diff = sp.simplify(lhs - rhs)

    # 2. Check sign of d_u B_F >= 0 on {u > 0, r > r0}
    r0_s, rho_s, beta_s, ell_s = sp.symbols("r0 rho_r beta_F ell_F", positive=True)
    t_p, xi_p, u_p = sp.symbols("t_p xi_p u_p", positive=True)
    r_expr = t_p * u_p / xi_p
    rm_s = sp.Symbol("rm", positive=True)
    chi_rm = rm_s**3 / (rm_s**3 + rho_s**3)
    dchi_rm = sp.factor(sp.diff(chi_rm, rm_s))
    # B_F = beta * chi(r) * u^3/xi * exp(-xi/ell) => d_u B_F = beta*(u^2/xi)*exp(-xi/ell)*(r*chi'(r) + 3*chi(r)) > 0

    # 3. 50-digit mpmath evaluation of complete two-zone ledger (core + |B_u| term)
    mp.mp.dps = 50
    beta = mp.mpf("0.18")
    r0 = mp.mpf("1.5")
    rho_r = mp.mpf("1.5")
    ell_F = mp.mpf("0.025")
    xi_star = 2 * ell_F  # 0.05
    xi_max = mp.mpf("9.0")
    u_max = mp.mpf("6.5")
    tau_max = mp.mpf("4.0")
    q0 = beta * mp.exp(-2)

    def chi(r):
        if r <= r0:
            return mp.mpf(0)
        rm = r - r0
        return rm**3 / (rm**3 + rho_r**3)

    def dchi(r):
        if r <= r0:
            return mp.mpf(0)
        rm = r - r0
        d = rm**3 + rho_r**3
        return 3 * (rho_r**3) * (rm**2) / (d**2)

    def d2chi(r):
        if r <= r0:
            return mp.mpf(0)
        rm = r - r0
        d = rm**3 + rho_r**3
        return 6 * (rho_r**3) * rm * (rho_r**3 - 2 * rm**3) / (d**3)

    grid_r = [r0 + mp.mpf(i) / mp.mpf(200) for i in range(1, 4000)]
    sup_dchi = max(abs(dchi(r)) for r in grid_r)
    sup_r_dchi = max(r * abs(dchi(r)) for r in grid_r)
    sup_r2_d2chi = max((r**2) * abs(d2chi(r)) for r in grid_r)

    exp_ratio = mp.exp(xi_star / ell_F)  # e^2
    cf_dt = exp_ratio * (u_max**2) / (2 * r0)
    cf_phi = exp_ratio * (u_max**2) / 2
    cf_chi_extra = (xi_star / ell_F) * (cf_phi + 2 * beta * tau_max / (q0**2 * (r0 + rho_r)))
    cf_adv = cf_phi + cf_chi_extra
    int_r_d2chi = mp.quad(lambda r: r * abs(d2chi(r)), [r0, r0 + 1, r0 + 10, mp.inf])
    cf_d2u_12 = mp.mpf("0.5") * beta * (int_r_d2chi + 6) * (u_max**2 / 2)
    cf_d2u_3 = mp.mpf("0.5") * beta * (3 * mp.log((r0 + rho_r) / r0) * (u_max**2) + 3 * tau_max / (q0 * (r0 + rho_r)))
    cf_d2u = cf_d2u_12 + cf_d2u_3
    cf_du2 = mp.mpf("0.5") * beta * (sup_r_dchi + 3) * (cf_phi + 2 * (cf_phi + 2 * beta * tau_max / (q0**2 * (r0 + rho_r))))
    near_core_total = cf_dt + cf_adv + cf_d2u + cf_du2

    I_xm2 = ell_F / (xi_star**2) * mp.exp(-xi_star / ell_F)
    I_xm1 = ell_F / xi_star * mp.exp(-xi_star / ell_F)
    far_dt = beta * sup_dchi * (u_max**5 / 5) * I_xm2
    far_adv = beta * ((sup_r_dchi + 1) * I_xm2 + (1 / ell_F) * I_xm1) * (u_max**5 / 5)
    far_d2u = mp.mpf("0.5") * beta * (sup_r2_d2chi + 6 * sup_r_dchi + 6) * (u_max**2 / 2) * I_xm1
    far_du2 = mp.mpf("0.5") * (beta**2) * ((sup_r_dchi + 3) ** 2) * (u_max**5 / 5) * (ell_F / (xi_star**2) * mp.exp(-2 * xi_star / ell_F) / 2)
    far_core_total = far_dt + far_adv + far_d2u + far_du2
    c_b_core_total = near_core_total + far_core_total

    # Exact two-zone bound for int_{D_t} |d_u B_F| e^{-B_F} du dxi
    # Since d_u B_F >= 0, int_0^{u_max} d_u B_F e^{-B_F} du = 1 - exp(-B_F(t, xi, u_max)) <= min(1, B_F(t, xi, u_max))
    # Near-wall (0, xi_*]: <= xi_* = 0.05
    # Far-wall (xi_*, xi_max): <= beta * u_max^3 * int_{xi_*}^inf xi^{-1} e^{-xi/ell_F} dxi <= beta * u_max^3 * (ell_F/xi_*) * e^{-2}
    c_bu_near = xi_star
    c_bu_far = beta * (u_max**3) * I_xm1
    c_bu_two_zone = c_bu_near + c_bu_far

    # Direct exact numerical integral of int_0^{xi_max} (1 - exp(-B_F(t, xi, u_max))) dxi across t
    bu_exact_by_t = []
    for tv in [mp.mpf("4.0"), mp.mpf("1.0"), mp.mpf("0.1"), mp.mpf("0.01"), mp.mpf("0.001")]:
        def _integrand(x):
            rv = tv * u_max / x
            if rv <= r0:
                return mp.mpf(0)
            bf_umax = beta * chi(rv) * (u_max**3 / x) * mp.exp(-x / ell_F)
            return 1 - mp.exp(-bf_umax)
        xi_cut = min(xi_max, tv * u_max / r0)
        pts = sorted(set([mp.mpf(0), min(xi_star, xi_cut), min(mp.mpf("0.25"), xi_cut), xi_cut]))
        val = mp.quad(_integrand, pts) if xi_cut > 0 else mp.mpf(0)
        bu_exact_by_t.append({"t": float(tv), "exact_int_duB_expB": float(val)})

    return {
        "residual_identity_exact_zero": bool(residual_identity_diff == 0),
        "dchi_dr_positive_form": str(dchi_rm),
        "near_wall_core_ledger": {
            "dt": float(cf_dt),
            "adv": float(cf_adv),
            "d2u": float(cf_d2u),
            "du_sq": float(cf_du2),
            "near_core_total": float(near_core_total),
        },
        "far_wall_core_ledger": {
            "dt": float(far_dt),
            "adv": float(far_adv),
            "d2u": float(far_d2u),
            "du_sq": float(far_du2),
            "far_core_total": float(far_core_total),
        },
        "C_B_core_total": float(c_b_core_total),
        "C_B_u_ledger": {
            "near_wall_bound": float(c_bu_near),
            "far_wall_bound": float(c_bu_far),
            "two_zone_total": float(c_bu_two_zone),
            "trivial_xi_max_bound": float(xi_max),
            "exact_int_by_t": bu_exact_by_t,
            "all_exact_below_two_zone": bool(all(r["exact_int_duB_expB"] <= float(c_bu_two_zone) for r in bu_exact_by_t)),
        },
    }


def verify_nearwall_ray_bounds() -> dict:
    mp.mp.dps = 50
    ncdf = lambda z: mp.erfc(-z / mp.sqrt(2)) / 2
    beta, r0, rho_r, ell_F = mp.mpf("0.18"), mp.mpf("1.5"), mp.mpf("1.5"), mp.mpf("0.025")
    u = mp.mpf("1.0")
    xis = [mp.mpf(str(x)) for x in [0.16, 0.08, 0.04, 0.02, 0.01, 0.005, 0.0025]]
    rs = [mp.mpf(str(r)) for r in [0.9, 1.1, 1.3, 1.5, 1.7]]
    rows = []
    for xv in xis:
        rec = {"xi": float(xv)}
        for rv in rs:
            if rv > 1:
                g_ub = ncdf(-mp.sqrt(3) * (rv - 1) / (rv ** mp.mpf("1.5")) * mp.sqrt((u**3) / xv))
            else:
                g_ub = mp.mpf("1.0")
            if rv > r0:
                rm = rv - r0
                ch = rm**3 / (rm**3 + rho_r**3)
                bf = beta * ch * (u**3 / xv) * mp.exp(-xv / ell_F)
            else:
                bf = mp.mpf("0.0")
            rec[f"gauss_ub_r{str(float(rv)).replace('.','p')}"] = float(g_ub)
            rec[f"exp_neg_bf_r{str(float(rv)).replace('.','p')}"] = float(mp.exp(-bf))
        rows.append(rec)
    return {"u": 1.0, "kappa": 0.0, "ray_bounds": rows}


def main() -> None:
    out_dir = ROOT / "results" / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {
        "feature_identifiability_and_silu": verify_feature_identifiability_and_silu(),
        "short_time_cov_det_and_rice": verify_short_time_cov_det_and_rice(),
        "complete_l1_ledger": verify_complete_l1_ledger(),
        "nearwall_ray_bounds": verify_nearwall_ray_bounds(),
    }
    out_path = out_dir / "theorem_checks.json"
    out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved feature and residual verification to {out_path}", flush=True)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
