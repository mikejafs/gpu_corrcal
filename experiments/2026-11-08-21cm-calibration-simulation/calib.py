"""Per-channel calibration of an 8x8 CHORD-spacing sub-array (Pathfinder-sized) with true gains = 1.

Three estimators, all given the same sky model (the N_CAL brightest sources, exact):
  sky   : sky-based least squares, min sum |V_ij - g_i g_j* M_ij|^2  (StEFCal)
  red   : redundant calibration (alternating LS for g and per-group visibilities), then abscal of the
          degenerate amplitude and phase gradient against the same model
  cov   : covariance-based (CorrCal-style) Gaussian likelihood: mean = G M (model sources),
          covariance = N + G Delta Delta^H G^H, Delta = one column per redundant group carrying the
          variance of the unmodelled sky; minimise r^H C^-1 r + log det C.
"""
import numpy as np, time
from scipy.optimize import minimize
import common as c

d = np.load("sky_vis.npz")
import os
NX, NY = int(os.environ.get("NX", 8)), int(os.environ.get("NY", 8))
B = c.baselines(NX, NY)
# map 8x8 groups onto the simulated 22x24 groups
lut = {tuple(np.round(v, 4)): n for n, v in enumerate(d["gvec"])}
gidx = np.array([lut[tuple(np.round(v, 4))] for v in B["gvec"]])
V_true = (d["V_diff"] + d["V_faint"] + d["V_bright"] + d["V_sig"])[gidx]      # (ngrp, NCHAN) canonical
NANT, NBL, NG = B["nant"], len(B["i"]), B["ngrp"]
flip, grp = B["flip"], B["grp"]
U = np.where(flip, B["j"], B["i"]); Vv = np.where(flip, B["i"], B["j"])      # canonical: p_b = g_U g_V*
bvec = B["gvec"][grp]                                                       # canonical baseline vector = r_V - r_U


def run(ncal, t_cal_hours, seed=0, verbose=True):
    rng = np.random.default_rng(seed)
    M_grp = d["V_cal_src"][:ncal].sum(0)[gidx]                              # (ngrp, NCHAN) model
    sig = 30.0 * c.OMEGA_P.mean() / np.sqrt(c.DNU * t_cal_hours * 3600) / np.sqrt(2)
    Nvar = 2 * sig ** 2
    # prior variance of the unmodelled sky per group: power law in |b| fitted to annular averages
    resid = V_true - M_grp
    bl = np.hypot(*B["gvec"].T)
    lp = np.polyfit(np.log(bl), np.log(np.mean(np.abs(resid) ** 2, 1)), 2)       # band-averaged power vs |b|
    s_grp_all = np.exp(np.polyval(lp, np.log(bl)))[:, None] * np.ones((1, c.NCHAN))
    out = {k: np.ones((NANT, c.NCHAN), complex) for k in ["sky", "red", "cov"]}
    t0 = time.time()
    for k in range(c.NCHAN):
        dat = V_true[grp, k] + sig * (rng.standard_normal(NBL) + 1j * rng.standard_normal(NBL))   # canonical, g=1
        mod = M_grp[grp, k]
        out["sky"][:, k] = stefcal(dat, mod)
        g_rel = redcal(dat)
        out["red"][:, k] = abscal(g_rel, dat, mod)
        out["cov"][:, k] = covcal_red(dat, mod, s_grp_all[:, k], Nvar, g_rel)
        if verbose and k % 32 == 0:
            print(f"  chan {k} ({time.time()-t0:.0f}s)")
    return out


def to_matrix(v):
    """canonical per-baseline values -> Hermitian (NANT, NANT) with R[U,V] = v."""
    R = np.zeros((NANT, NANT), complex)
    R[U, Vv] = v; R[Vv, U] = np.conj(v)
    return R


def stefcal(dat, mod, g0=None, niter=300, tol=1e-12):
    R, M = to_matrix(dat), to_matrix(mod)
    g = np.ones(NANT, complex) if g0 is None else g0.copy()
    for it in range(niter):
        Z = M * np.conj(g)[None, :]            # Z[p, q] = M_pq g_q*  ;  R_pq ~ g_p Z_pq
        gn = np.sum(np.conj(Z) * R, 1) / np.sum(np.abs(Z) ** 2, 1)
        if it % 2 == 1:
            gn = 0.5 * (gn + g)
        if np.max(np.abs(gn - g)) < tol:
            g = gn; break
        g = gn
    return g


def pair(g):
    return g[U] * np.conj(g[Vv])


def redcal(dat, niter=500, tol=1e-12):
    g = np.ones(NANT, complex)
    for it in range(niter):
        p = pair(g)
        y = (np.bincount(grp, (np.conj(p) * dat).real, NG) + 1j * np.bincount(grp, (np.conj(p) * dat).imag, NG)) \
            / np.bincount(grp, np.abs(p) ** 2, NG)
        gn = stefcal(dat, y[grp], g0=g, niter=1)
        gn = 0.5 * (gn + g)
        if np.max(np.abs(gn - g)) < tol:
            g = gn; break
        g = gn
    return g


def abscal(g, dat, mod, niter=200):
    """Fix the redundant degeneracies (amplitude, phase gradient) against the sky model.
    Degenerate move: g_i -> g_i (1+a) exp(i Phi . r_i)  =>  p_b -> p_b (1+a)^2 exp(-i Phi . b)."""
    pos = B["pos"]
    for _ in range(niter):
        vc = dat / pair(g)
        r = vc - mod
        A = np.stack([2 * mod, -1j * bvec[:, 0] * mod, -1j * bvec[:, 1] * mod], 1)   # d vc_model / d(a, Phx, Phy)
        Ar = np.vstack([A.real, A.imag]); rr = np.concatenate([r.real, r.imag])
        a, phx, phy = np.linalg.lstsq(Ar, rr, rcond=None)[0]
        # model of the calibrated data is mod*(1+2a)exp(-i Phi.b); absorb it into the gains
        g = g * np.exp(a) * np.exp(1j * (phx * pos[:, 0] + phy * pos[:, 1]))
        if max(abs(a), abs(phx) * 250, abs(phy) * 250) < 1e-12:
            break
    abscal.nit = _
    return g


def covcal(dat, mod, s_grp, Nvar, g0=None):
    s = s_grp[grp]

    def f_and_grad(th):
        a, ph = th[:NANT], th[NANT:]
        g = np.exp(a + 1j * ph)
        p = pair(g)
        r = dat - p * mod
        q = np.bincount(grp, (np.conj(p) * r).real, NG) + 1j * np.bincount(grp, (np.conj(p) * r).imag, NG)
        n2 = np.bincount(grp, np.abs(p) ** 2, NG)
        D = Nvar + s_grp * n2
        f = (np.sum(np.abs(r) ** 2) - np.sum(s_grp * np.abs(q) ** 2 / D)) / Nvar + np.sum(np.log1p(s_grp * n2 / Nvar))
        qb, Db = q[grp], D[grp]
        W = (-mod * np.conj(r) - s * ((-np.conj(qb) * np.conj(p) * mod + qb * np.conj(r)) / Db
                                      - np.abs(qb) ** 2 * s * np.conj(p) / Db ** 2)) / Nvar + s * np.conj(p) / Db
        t = W * p
        ga = 2 * (np.bincount(U, t.real, NANT) + np.bincount(Vv, t.real, NANT))
        gp = -2 * np.bincount(U, t.imag, NANT) + 2 * np.bincount(Vv, t.imag, NANT)
        return f, np.concatenate([ga, gp])

    kappa = Nvar / np.sum(np.abs(dat) ** 2)          # rescale to O(1); minimiser unchanged

    def fg_scaled(th):
        f, gr = f_and_grad(th)
        return kappa * f, kappa * gr

    th0 = np.zeros(2 * NANT) if g0 is None else np.concatenate([np.log(np.abs(g0)), np.angle(g0)])
    res = minimize(fg_scaled, th0, jac=True, method="L-BFGS-B", bounds=[(-1, 1)] * NANT + [(None, None)] * NANT,
                   options=dict(maxiter=20000, maxfun=40000, ftol=1e-16, gtol=1e-12, maxcor=50))
    covcal.last = res
    th = res.x
    return np.exp(th[:NANT] + 1j * th[NANT:])


def check_gradient():
    rng = np.random.default_rng(3)
    k = 60
    M_grp = d["V_cal_src"][:5].sum(0)[gidx]
    dat = V_true[grp, k] + 1e-6 * (rng.standard_normal(NBL) + 1j * rng.standard_normal(NBL))
    s_grp = np.full(NG, np.mean(np.abs(V_true[:, k] - M_grp[:, k]) ** 2))
    Nvar = 2e-12
    s = s_grp[grp]
    # replicate f_and_grad
    import types
    captured = {}
    def fg(th):
        a, ph = th[:NANT], th[NANT:]
        g = np.exp(a + 1j * ph); p = pair(g); mod = M_grp[grp, k]; r = dat - p * mod
        q = np.bincount(grp, (np.conj(p) * r).real, NG) + 1j * np.bincount(grp, (np.conj(p) * r).imag, NG)
        n2 = np.bincount(grp, np.abs(p) ** 2, NG); D = Nvar + s_grp * n2
        return (np.sum(np.abs(r) ** 2) - np.sum(s_grp * np.abs(q) ** 2 / D)) / Nvar + np.sum(np.log1p(s_grp * n2 / Nvar))
    return fg, s_grp, Nvar, dat, M_grp[grp, k]


if __name__ == "__main__":
    # gradient check against finite differences
    fg, s_grp, Nvar, dat, mod = check_gradient()
    import types
    s = s_grp[grp]
    th = 1e-3 * np.random.default_rng(0).standard_normal(2 * NANT)
    # analytic gradient via covcal internals
    def f_and_grad(th):
        a, ph = th[:NANT], th[NANT:]
        g = np.exp(a + 1j * ph); p = pair(g); r = dat - p * mod
        q = np.bincount(grp, (np.conj(p) * r).real, NG) + 1j * np.bincount(grp, (np.conj(p) * r).imag, NG)
        n2 = np.bincount(grp, np.abs(p) ** 2, NG); D = Nvar + s_grp * n2
        qb, Db = q[grp], D[grp]
        W = (-mod * np.conj(r) - s * ((-np.conj(qb) * np.conj(p) * mod + qb * np.conj(r)) / Db
                                      - np.abs(qb) ** 2 * s * np.conj(p) / Db ** 2)) / Nvar + s * np.conj(p) / Db
        t = W * p
        return np.concatenate([2 * (np.bincount(U, t.real, NANT) + np.bincount(Vv, t.real, NANT)),
                               -2 * np.bincount(U, t.imag, NANT) + 2 * np.bincount(Vv, t.imag, NANT)])
    ga = f_and_grad(th)
    eps = 1e-6
    for idx in [0, 5, NANT + 3, NANT + 40]:
        e = np.zeros_like(th); e[idx] = eps
        fd = (fg(th + e) - fg(th - e)) / (2 * eps)
        print(f"param {idx}: analytic {ga[idx]:.6e}  FD {fd:.6e}")


def covcal_deg(dat, mod, s_grp, Nvar, g_rel):
    """CorrCal-style likelihood maximised over the redundant degeneracies (amplitude a, phase gradient Phi)
    with the relative gains fixed at the redundant solution g_rel. Well conditioned (3 parameters)."""
    pos = B["pos"]
    s = s_grp[grp]

    def full(th):
        a, ph = th[:NANT], th[NANT:]
        g = np.exp(a + 1j * ph); p = pair(g); r = dat - p * mod
        q = np.bincount(grp, (np.conj(p) * r).real, NG) + 1j * np.bincount(grp, (np.conj(p) * r).imag, NG)
        n2 = np.bincount(grp, np.abs(p) ** 2, NG); D = Nvar + s_grp * n2
        f = (np.sum(np.abs(r) ** 2) - np.sum(s_grp * np.abs(q) ** 2 / D)) / Nvar + np.sum(np.log1p(s_grp * n2 / Nvar))
        qb, Db = q[grp], D[grp]
        W = (-mod * np.conj(r) - s * ((-np.conj(qb) * np.conj(p) * mod + qb * np.conj(r)) / Db
                                      - np.abs(qb) ** 2 * s * np.conj(p) / Db ** 2)) / Nvar + s * np.conj(p) / Db
        t = W * p
        ga = 2 * (np.bincount(U, t.real, NANT) + np.bincount(Vv, t.real, NANT))
        gp = -2 * np.bincount(U, t.imag, NANT) + 2 * np.bincount(Vv, t.imag, NANT)
        return f, ga, gp

    a0, p0 = np.log(np.abs(g_rel)), np.angle(g_rel)
    f00 = full(np.concatenate([a0, p0]))[0]

    def fd(x):
        a, phx, phy = x
        f, ga, gp = full(np.concatenate([a0 + a, p0 + phx * pos[:, 0] + phy * pos[:, 1]]))
        return f - f00, np.array([ga.sum(), gp @ pos[:, 0], gp @ pos[:, 1]])

    res = minimize(fd, np.zeros(3), jac=True, method="BFGS", options=dict(gtol=1e-9, maxiter=500))
    covcal_deg.last = res
    a, phx, phy = res.x
    return np.exp(a0 + a + 1j * (p0 + phx * pos[:, 0] + phy * pos[:, 1]))


def covcal_gls(dat, mod, s_grp, Nvar, g_rel):
    """Fix the redundant degeneracies (amplitude a, phase gradient Phi) by generalised least squares with the
    CorrCal covariance C0 = N + G Delta Delta^H G^H evaluated at the redundant solution: minimise
    r^H C0^-1 r, r = d - G M. C0 encodes that the unmodelled sky is (i) shared by all baselines of a redundant
    group and (ii) has a known variance as a function of baseline length."""
    pos = B["pos"]
    p0 = pair(g_rel)
    n20 = np.bincount(grp, np.abs(p0) ** 2, NG)
    D0 = Nvar + s_grp * n20
    a0, ph0 = np.log(np.abs(g_rel)), np.angle(g_rel)

    def Wr(r):
        q = np.bincount(grp, (np.conj(p0) * r).real, NG) + 1j * np.bincount(grp, (np.conj(p0) * r).imag, NG)
        return (r - s_grp[grp] * p0 * q[grp] / D0[grp]) / Nvar

    x0 = None
    def fd(x):
        a, phx, phy = x
        g = np.exp(a0 + a + 1j * (ph0 + phx * pos[:, 0] + phy * pos[:, 1]))
        p = pair(g); r = dat - p * mod; w = Wr(r)
        f = np.real(np.vdot(r, w))
        t = -mod * np.conj(w) * p
        ga = 2 * (np.bincount(U, t.real, NANT) + np.bincount(Vv, t.real, NANT))
        gp = -2 * np.bincount(U, t.imag, NANT) + 2 * np.bincount(Vv, t.imag, NANT)
        return f * kap, kap * np.array([ga.sum(), gp @ pos[:, 0], gp @ pos[:, 1]])

    r0 = dat - p0 * mod
    kap = 1.0 / max(np.real(np.vdot(r0, Wr(r0))), 1e-300)
    res = minimize(fd, np.zeros(3), jac=True, method="BFGS", options=dict(gtol=1e-12, maxiter=1000))
    covcal_gls.last = res
    a, phx, phy = res.x
    return np.exp(a0 + a + 1j * (ph0 + phx * pos[:, 0] + phy * pos[:, 1]))


def covcal_gn(dat, mod, s_grp, Nvar, g_rel, niter=200):
    """Same estimator as covcal_gls, solved by Gauss-Newton (exact normal equations, no line search):
    minimise r^H C0^-1 r over (a, Phi_x, Phi_y), C0 = N + G Delta Delta^H G^H at the redundant solution."""
    pos = B["pos"]
    p0 = pair(g_rel)
    D0 = Nvar + s_grp * np.bincount(grp, np.abs(p0) ** 2, NG)

    def Wr(r):
        q = np.bincount(grp, (np.conj(p0) * r).real, NG) + 1j * np.bincount(grp, (np.conj(p0) * r).imag, NG)
        return (r - s_grp[grp] * p0 * q[grp] / D0[grp]) / Nvar

    g = g_rel.copy()
    for _ in range(niter):
        p = pair(g); r = dat - p * mod; pm = p * mod
        J = [2 * pm, -1j * bvec[:, 0] * pm, -1j * bvec[:, 1] * pm]       # d(model)/d(a, Phx, Phy)
        WJ = [Wr(j) for j in J]
        A = np.array([[np.real(np.vdot(J[m], WJ[n])) for n in range(3)] for m in range(3)])
        y = np.array([np.real(np.vdot(WJ[m], r)) for m in range(3)])
        a, phx, phy = np.linalg.solve(A, y)
        g = g * np.exp(a) * np.exp(1j * (phx * pos[:, 0] + phy * pos[:, 1]))
        if max(abs(a), abs(phx) * 250, abs(phy) * 250) < 1e-12:
            break
    covcal_gn.nit = _
    return g


def covcal_red(dat, mod, s_grp, Nvar, g_rel, niter=200):
    """Covariance (CorrCal-style) likelihood restricted to the redundant degeneracies, in its exact reduced form
    on a perfectly redundant array: with y_g the redundant-group visibilities from g_rel (noise var N/n_g),
        minimise  sum_g |y_g - exp(2a - i Phi.b_g) M_g|^2 / (s_g + N/n_g).
    abscal instead minimises sum_b |V_b - ...|^2 = sum_g n_g |y_g - ...|^2 (+ const)."""
    pos = B["pos"]
    p0 = pair(g_rel)
    n_g = np.bincount(grp, np.abs(p0) ** 2, NG)
    y = (np.bincount(grp, (np.conj(p0) * dat).real, NG) + 1j * np.bincount(grp, (np.conj(p0) * dat).imag, NG)) / n_g
    Mg = np.bincount(grp, mod.real, NG) / np.bincount(grp, minlength=NG) + 1j * np.bincount(grp, mod.imag, NG) / np.bincount(grp, minlength=NG)
    w = 1.0 / (s_grp + Nvar / n_g)
    bg = B["gvec"]
    x = np.zeros(3)
    for it in range(niter):
        m = np.exp(2 * x[0] - 1j * (x[1] * bg[:, 0] + x[2] * bg[:, 1])) * Mg
        r = y - m
        J = np.stack([2 * m, -1j * bg[:, 0] * m, -1j * bg[:, 1] * m], 1)
        A = np.real(J.conj().T @ (w[:, None] * J)); rhs = np.real(J.conj().T @ (w * r))
        dx = np.linalg.solve(A, rhs); x += dx
        if max(abs(dx[0]), abs(dx[1]) * 250, abs(dx[2]) * 250) < 1e-13:
            break
    covcal_red.nit = it
    a, phx, phy = x
    return g_rel * np.exp(a + 1j * (phx * pos[:, 0] + phy * pos[:, 1]))
