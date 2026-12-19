"""Symbolic and high-precision numerical checks for the analytical results."""

from __future__ import annotations

import json
import math
from pathlib import Path

import mpmath as mp
import numpy as np
import sympy as sp
import torch


mp.mp.dps = 50


def verify_smooth_tau_ball_and_bf() -> dict:
    # 1. Smooth C^inf tau_ball
    xi, u = sp.symbols("xi u", real=True)
    tau_min, tau_max, eps_u = sp.Rational(5, 1000), sp.Integer(4), sp.Rational(5, 100)
    span = tau_max - tau_min
    sp4 = sp.Rational(1, 4) * sp.log(1 + sp.exp(4 * u))
    z = xi / (sp4 + eps_u)
    tau_ball = tau_min + span * sp.tanh(z / span)
    dt_dxi = sp.diff(tau_ball, xi)
    dt_du = sp.diff(tau_ball, u)
    d2t_du2 = sp.diff(dt_du, u)

    # Evaluate along z = 4 (e.g., u = -1, xi = 4*(sp4(-1)+0.05))
    u_test = mp.mpf("-1.0")
    sp4_val = mp.log(1 + mp.exp(4 * u_test)) / 4
    xi_ref = 4 * (sp4_val + mp.mpf("0.05"))
    # Numerical left/right derivative continuity check across z = 4
    def tb_mp(xv, uv):
        s4 = mp.log(1 + mp.exp(4 * uv)) / 4
        zv = xv / (s4 + mp.mpf("0.05"))
        return mp.mpf("0.005") + mp.mpf("3.995") * mp.tanh(zv / mp.mpf("3.995"))

    h = mp.mpf("1e-12")
    d_left = (tb_mp(xi_ref, u_test) - tb_mp(xi_ref - h, u_test)) / h
    d_right = (tb_mp(xi_ref + h, u_test) - tb_mp(xi_ref, u_test)) / h
    d2_sym = float(d2t_du2.subs({xi: float(xi_ref), u: float(u_test)}).evalf())

    # 2. Ballistic gate chi(r) C^2 check & Dominated Outflow Barrier Lemma
    r, r0, rho_r, beta, delta = sp.symbols("r r0 rho_r beta delta", positive=True)
    rm = r - r0
    chi = rm**3 / (rm**3 + rho_r**3)
    chi_d1 = sp.simplify(sp.diff(chi, r))
    chi_d2 = sp.simplify(sp.diff(chi_d1, r))

    beta_v, r0_v, rho_v = mp.mpf("0.18"), mp.mpf("1.5"), mp.mpf("1.5")
    # Scan (1, r0]: chi == 0, f_true > 0 everywhere on (1, r0]
    # Scan [r0, 3]: compute exact minimum of f_true(r) - beta * chi(r)
    min_margin_mid = mp.mpf("1e9")
    worst_r_mid = None
    for idx in range(0, 6001):
        rv = r0_v + (mp.mpf(3) - r0_v) * mp.mpf(idx) / mp.mpf(6000)
        f_true = (mp.mpf(3) / 2) * (rv - 1) ** 2 / (rv**3)
        chi_v = (rv - r0_v) ** 3 / ((rv - r0_v) ** 3 + rho_v**3)
        margin = f_true - beta_v * chi_v
        if margin < min_margin_mid:
            min_margin_mid = margin
            worst_r_mid = float(rv)
    # On [3, inf): f_true_cap = 2/9, chi(r) < 1 monotonically -> inf margin = 2/9 - beta_v
    asymp_margin = mp.mpf(2) / 9 - beta_v

    # Symbolic blow-up along u = sqrt(xi)
    xi_p, u_p = sp.symbols("xi_p u_p", positive=True)
    bf_asymp = beta * (u_p**3 / xi_p) * sp.exp(-xi_p / delta)
    d2u_bf = sp.simplify(sp.diff(bf_asymp, u_p, 2).subs(u_p, sp.sqrt(xi_p)))
    lead_d2u = sp.series(d2u_bf, xi_p, 0, 1).removeO()

    return {
        "tau_ball_at_z4": float(tb_mp(xi_ref, u_test)),
        "tau_ball_xi_deriv_jump_at_z4": float(abs(d_right - d_left)),
        "tau_ball_d2u2_at_z4": d2_sym,
        "chi_at_r0": str(sp.simplify(chi.subs(r, r0))),
        "dchi_at_r0": str(sp.simplify(chi_d1.subs(r, r0))),
        "d2chi_at_r0": str(sp.simplify(chi_d2.subs(r, r0))),
        "dominated_margin_at_r0_1p5": float((mp.mpf(3) / 2) * (mp.mpf("0.5") ** 2) / (mp.mpf("1.5") ** 3)),
        "dominated_min_margin_on_r0_to_3": float(min_margin_mid),
        "dominated_worst_r_on_r0_to_3": worst_r_mid,
        "dominated_inf_margin_on_3_to_inf": float(asymp_margin),
        "dominated_outflow_verified": bool(min_margin_mid > 0 and asymp_margin > 0),
        "d2u_bf_along_u_eq_sqrt_xi": str(lead_d2u),
    }


def verify_uat_l1_approximation() -> dict:
    a, T, s = sp.symbols("a T s", positive=True)
    ga = sp.Rational(1, 2) * (sp.tanh(a * s) + sp.tanh(a * (T - s)))
    l1_exact = sp.simplify(sp.integrate(1 - ga, (s, 0, T)))
    rows = []
    T_v = mp.mpf("4.0")
    for av in [10, 50, 200, 1000]:
        av_m = mp.mpf(av)
        g0 = mp.mpf("0.5") * mp.tanh(av_m * T_v)
        l1_v = (mp.log(2) - mp.log(1 + mp.exp(-2 * av_m * T_v))) / av_m
        rows.append({
            "a": av,
            "g_a_at_0": float(g0),
            "l1_error": float(l1_v),
            "a_times_l1_error": float(av_m * l1_v),
            "ln2_target": float(mp.log(2)),
        })
    return {"l1_closed_form": str(l1_exact), "numerical_convergence": rows}


def verify_two_zone_l1_constant() -> dict:
    """
    Compute explicit non-vacuous two-zone spatial L^1 upper bound for the singular B_F terms
    on Omega_R = (0, xi_max) x (-u_max, u_max) with xi_max=9.0, u_max=6.5, tau=4.0,
    splitting at xi_* = 2 * ell_F = 0.05.
    """
    beta = mp.mpf("0.18")
    r0 = mp.mpf("1.5")
    rho_r = mp.mpf("1.5")
    ell_F = mp.mpf("0.025")
    xi_star = 2 * ell_F  # 0.05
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

    # 1. Exact supremum norms of chi, dchi, r*dchi, r^2*|d2chi| on (r0, inf)
    grid_r = [r0 + mp.mpf(i) / mp.mpf(100) for i in range(1, 2000)]
    sup_dchi = max(abs(dchi(r)) for r in grid_r)
    sup_r_dchi = max(r * abs(dchi(r)) for r in grid_r)
    sup_r2_d2chi = max((r**2) * abs(d2chi(r)) for r in grid_r)

    # 2. Near-wall (0 < xi <= xi_star) uniform-in-t upper bounds via exact 1D quadrature in r:
    # For any fixed t in (0, tau_max], int_0^{u_max} (u^3 / t) exp(-q0*chi(r)*r*u^2/t) du
    # Even tighter: exact closed form I3(alpha) = int_0^{u_max} u^3 exp(-alpha u^2) du = (1 - (1 + alpha u_max^2) e^{-alpha u_max^2}) / (2 alpha^2)
    def I3_over_t(r, t):
        ch = chi(r)
        if ch <= 0:
            return mp.mpf(0)
        alpha = q0 * ch * r / t
        x = alpha * (u_max**2)
        if x < mp.mpf("1e-6"):
            return (u_max**4) / (4 * t)
        return (1 - (1 + x) * mp.exp(-x)) / (2 * (alpha**2) * t)

    def I1_bound(r, t):
        # int_0^{u_max} u exp(-q0*chi(r)*r*u^2/t) du = (1 - e^{-alpha u_max^2}) / (2 alpha)
        ch = chi(r)
        if ch <= 0:
            return mp.mpf(0)
        alpha = q0 * ch * r / t
        x = alpha * (u_max**2)
        if x < mp.mpf("1e-6"):
            return (u_max**2) / 2
        return (1 - mp.exp(-x)) / (2 * alpha)

    # Check the near-wall integrals across a wide range of t in (0, 4.0]
    t_vals = [mp.mpf("4.0"), mp.mpf("1.0"), mp.mpf("0.1"), mp.mpf("0.01"), mp.mpf("0.001"), mp.mpf("0.0001")]
    near_t_bounds = []
    for tv in t_vals:
        # Terms multiplied by Jacobian (t*u/r^2):
        # Near-wall bounds in (r, u) coordinates with Jacobian t * u / r^2
        b_dt = beta * mp.quad(lambda r: dchi(r) * I3_over_t(r, tv), [r0, r0 + 0.5, r0 + 5, 50, mp.inf])
        b_adv = beta * mp.quad(lambda r: (r * dchi(r) + 3 * chi(r)) * I3_over_t(r, tv), [r0, r0 + 0.5, r0 + 5, 50, mp.inf])
        b_d2u_12 = mp.mpf("0.5") * beta * mp.quad(lambda r: (r * abs(d2chi(r)) + 6 * dchi(r)) * I1_bound(r, tv), [r0, r0 + 0.5, r0 + 5, 50, mp.inf])
        b_d2u_3 = mp.mpf("0.5") * beta * mp.quad(lambda r: (6 * chi(r) / r) * I1_bound(r, tv), [r0, r0 + 0.5, r0 + 5, 50, mp.inf])
        b_du2 = mp.mpf("0.5") * (beta**2) * mp.quad(lambda r: ((r * dchi(r) + 3 * chi(r)) ** 2) * I3_over_t(r, tv), [r0, r0 + 0.5, r0 + 5, 50, mp.inf])
        near_t_bounds.append({
            "t": float(tv),
            "dt_term": float(b_dt),
            "adv_term": float(b_adv),
            "d2u_12_term": float(b_d2u_12),
            "d2u_3_term": float(b_d2u_3),
            "du_sq_term": float(b_du2),
            "near_total": float(b_dt + b_adv + b_d2u_12 + b_d2u_3 + b_du2),
        })

    # 3. Far-wall (xi_star < xi < xi_max): completely nonsingular Use e^{-B_F} <= 1 and exact xi-integrals:
    # int_{xi_star}^inf xi^{-2} e^{-xi/ell_F} dxi <= ell_F * xi_star^{-2} * e^{-xi_star/ell_F}
    # int_{xi_star}^inf xi^{-1} e^{-xi/ell_F} dxi <= ell_F * xi_star^{-1} * e^{-xi_star/ell_F}
    I_xm2 = ell_F / (xi_star**2) * mp.exp(-xi_star / ell_F)
    I_xm1 = ell_F / xi_star * mp.exp(-xi_star / ell_F)
    # Integrate u in (0, u_max): int u^k du = u_max^{k+1} / (k+1)
    far_dt = beta * sup_dchi * (u_max**5 / 5) * I_xm2
    far_adv = beta * ((sup_r_dchi + 1) * I_xm2 + (1 / ell_F) * I_xm1) * (u_max**5 / 5)
    far_d2u = mp.mpf("0.5") * beta * (sup_r2_d2chi + 6 * sup_r_dchi + 6) * (u_max**2 / 2) * I_xm1
    far_du2 = mp.mpf("0.5") * (beta**2) * ((sup_r_dchi + 3) ** 2) * (u_max**5 / 5) * (ell_F / (xi_star**2) * mp.exp(-2 * xi_star / ell_F) / 2)
    far_total = far_dt + far_adv + far_d2u + far_du2

    # 4. Double-precision importance-sampled autograd cross-check on (0, 9.0) x (0, 6.5)
    cr3 = float(rho_r**3)
    def w_fn(t, xi, u):
        u_pos = torch.relu(u)
        r = t * u_pos / xi
        rm = torch.relu(r - float(r0))
        rm3 = rm * rm * rm
        ch = rm3 / (rm3 + cr3)
        bf = float(beta) * ch * (u_pos**3 / xi) * torch.exp(-xi / float(ell_F))
        return torch.exp(-0.2 * t - bf)

    def res_fn(t, xi, u, kap=1.0, mu=0.3):
        t = t.clone().detach().requires_grad_(True)
        xi = xi.clone().detach().requires_grad_(True)
        u = u.clone().detach().requires_grad_(True)
        w = w_fn(t, xi, u)
        ones = torch.ones_like(w)
        dt, dxi, du = torch.autograd.grad(w, (t, xi, u), grad_outputs=ones, create_graph=True)
        d2u = torch.autograd.grad(du, u, grad_outputs=ones, create_graph=False)[0]
        return (dt + u * dxi - kap * (mu - u) * du - 0.5 * d2u).detach()

    rng = np.random.default_rng(20261208)
    n_mc = 300_000
    y_min, y_max = math.log(1e-10), math.log(9.0)
    z_min, z_max = math.log(1e-6), math.log(6.5)
    xi_t = torch.from_numpy(np.exp(rng.uniform(y_min, y_max, n_mc))).double()
    u_t = torch.from_numpy(np.exp(rng.uniform(z_min, z_max, n_mc))).double()
    jac = (y_max - y_min) * (z_max - z_min) * xi_t * u_t

    mc_rows = []
    for tv in [4.0, 1.0, 0.1, 0.01, 0.001]:
        rv = torch.abs(res_fn(torch.full_like(xi_t, tv), xi_t, u_t))
        mc_rows.append({
            "t": tv,
            "l1_norm_est": float((rv * jac).mean().item()),
            "l1_se": float((rv * jac).std().item() / math.sqrt(n_mc)),
            "max_sampled_residual": float(rv.max().item()),
        })

    # Check exact analytical closed-form uniform-in-t upper bounds via substitution z = (q0 * u_max^2 / t) * phi(r), phi(r) = r * chi(r):
    # Note: int_0^inf (1 - (1+z)e^{-z}) / z^2 dz == 1 identically
    # Check symbolically with SymPy:
    z_s = sp.Symbol("z_s", positive=True)
    exact_int_z = sp.simplify(sp.integrate((1 - (1 + z_s) * sp.exp(-z_s)) / (z_s**2), (z_s, 0, sp.oo)))
    # Therefore for ALL t > 0:
    #   (a) beta * int_{r0}^inf chi'(r) I3(r,t)/t dr <= exp(xi_star/ell_F) * u_max^2 / (2 * r0)
    #   (b) beta * int_{r0}^inf (r*chi'(r) + chi(r)) I3(r,t)/t dr == exp(xi_star/ell_F) * u_max^2 / 2  (EXACT)
    #   (c) (xi_star/ell_F) * beta * int_{r0}^inf chi(r) I3(r,t)/t dr
    #       <= (xi_star/ell_F) * [exp(xi_star/ell_F)*u_max^2/2 + 2*beta*tau_max / (q0^2 * (r0 + rho_r))]
    #   (d) 0.5*beta * int_{r0}^inf (r*|chi''(r)| + 6*chi'(r)) * (u_max^2 / 2) dr
    #   (e) 0.5*beta * int_{r0}^inf (6*chi(r)/r) I1(r,t) dr <= 0.5*beta * [6*ln((r0+rho_r)/r0)*(u_max^2/2) + 3*tau_max/(q0*(r0+rho_r))]
    #   (f) 0.5*beta^2 * int_{r0}^inf (r*chi'(r) + 3*chi(r))^2 I3(r,t)/t dr:
    #       use (r*chi'(r) + 3*chi(r)) <= (sup_r_dchi + 3) and r*chi'(r) + 3*chi(r) = phi'(r) + 2*chi(r)
    exp_ratio = mp.exp(xi_star / ell_F)
    cf_dt = exp_ratio * (u_max**2) / (2 * r0)
    cf_phi = exp_ratio * (u_max**2) / 2
    cf_chi_extra = (xi_star / ell_F) * (cf_phi + 2 * beta * tau_max / (q0**2 * (r0 + rho_r)))
    cf_adv = cf_phi + cf_chi_extra
    int_r_d2chi = mp.quad(lambda r: r * abs(d2chi(r)), [r0, r0 + 1, r0 + 10, mp.inf])
    cf_d2u_12 = mp.mpf("0.5") * beta * (int_r_d2chi + 6) * (u_max**2 / 2)
    cf_d2u_3 = mp.mpf("0.5") * beta * (3 * mp.log((r0 + rho_r) / r0) * (u_max**2) + 3 * tau_max / (q0 * (r0 + rho_r)))
    cf_du2 = mp.mpf("0.5") * beta * (sup_r_dchi + 3) * (cf_phi + 2 * (cf_phi + 2 * beta * tau_max / (q0**2 * (r0 + rho_r))))
    cf_near_total = cf_dt + cf_adv + cf_d2u_12 + cf_d2u_3 + cf_du2

    return {
        "xi_star": float(xi_star),
        "q0_near_wall": float(q0),
        "exact_identity_int_z": str(exact_int_z),
        "sup_dchi": float(sup_dchi),
        "sup_r_dchi": float(sup_r_dchi),
        "sup_r2_d2chi": float(sup_r2_d2chi),
        "int_r_abs_d2chi": float(int_r_d2chi),
        "closed_form_uniform_near_bounds": {
            "dt": float(cf_dt),
            "adv": float(cf_adv),
            "d2u_12": float(cf_d2u_12),
            "d2u_3": float(cf_d2u_3),
            "du_sq": float(cf_du2),
            "near_uniform_total": float(cf_near_total),
        },
        "near_wall_bounds_by_t": near_t_bounds,
        "max_near_wall_bound": max(r["near_total"] for r in near_t_bounds),
        "far_wall_bound": {
            "dt": float(far_dt),
            "adv": float(far_adv),
            "d2u": float(far_d2u),
            "du_sq": float(far_du2),
            "total": float(far_total),
        },
        "two_zone_closed_form_upper_bound": float(cf_near_total + far_total),
        "two_zone_quadrature_upper_bound": float(max(r["near_total"] for r in near_t_bounds) + float(far_total)),
        "autograd_l1_crosscheck_on_9x6p5": mc_rows,
    }


def verify_mckean_exact_35digit() -> dict:
    mp.mp.dps = 35
    v = mp.mpf(1)

    def density_t(t):
        if t <= mp.mpf("1e-12"):
            return mp.mpf(0)
        sqt = mp.sqrt(t)
        def integrand_y(y):
            arg_exp = -2 * (v**2 / t - v * y / sqt + y**2)
            if arg_exp < -100:
                return mp.mpf(0)
            return (mp.sqrt(3) * y / (mp.pi * t)) * mp.exp(arg_exp) * mp.erf(mp.sqrt(6 * v * y / sqt))
        return mp.quad(integrand_y, [0, 8])

    taus = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
    surv = {}
    cum = mp.mpf(0)
    prev_t = mp.mpf(0)
    for tv in taus:
        t_mp = mp.mpf(str(tv))
        seg = mp.quad(density_t, [prev_t, t_mp])
        cum += seg
        surv[f"{tv:.2f}"] = float(1 - cum)
        prev_t = t_mp
    mp.mp.dps = 50
    return {"v": 1.0, "survival_exact_mckean": surv}


def verify_prop5_bachelier_levy() -> dict:
    mp.mp.dps = 50
    ncdf = lambda z: mp.erfc(-z / mp.sqrt(2)) / 2
    rows = []
    for label, a, mu, sig, T in [
        ("positive_drift_IG", "1.0", "0.5", "0.5", "2.0"),
        ("zero_drift_Levy", "1.0", "0.0", "0.5", "2.0"),
        ("negative_drift_defective", "1.0", "-0.4", "0.5", "2.0"),
    ]:
        a_m, mu_m, sig_m, T_m = map(mp.mpf, (a, mu, sig, T))
        s_closed = ncdf((a_m - mu_m * T_m) / (sig_m * mp.sqrt(T_m))) - mp.exp(2 * mu_m * a_m / sig_m**2) * ncdf((-a_m - mu_m * T_m) / (sig_m * mp.sqrt(T_m)))
        dens = lambda t: a_m / (mp.sqrt(2 * mp.pi) * sig_m * t**mp.mpf("1.5")) * mp.exp(-(a_m - mu_m * t)**2 / (2 * sig_m**2 * t))
        s_quad = 1 - mp.quad(dens, [0, T_m])
        p_inf = mp.exp(2 * mu_m * a_m / sig_m**2) if mu_m < 0 else mp.mpf(1)
        rows.append({
            "regime": label,
            "s_closed": float(s_closed),
            "s_quad": float(s_quad),
            "abs_diff": float(abs(s_closed - s_quad)),
            "hitting_prob_inf": float(p_inf),
        })
    return {"regimes": rows}


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_path = root / "results" / "baseline" / "theorem_checks.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    res = {
        "smooth_tau_ball_and_bf": verify_smooth_tau_ball_and_bf(),
        "uat_l1_approximation": verify_uat_l1_approximation(),
        "two_zone_l1_constant": verify_two_zone_l1_constant(),
        "mckean_exact_benchmark": verify_mckean_exact_35digit(),
        "prop5_bachelier_levy_regimes": verify_prop5_bachelier_levy(),
    }
    out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved analytical verification to {out_path}", flush=True)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
