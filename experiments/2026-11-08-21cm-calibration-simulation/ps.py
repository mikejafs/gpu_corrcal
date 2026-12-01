"""Cylindrical (k_perp, k_par) delay power spectrum from per-baseline data on a redundant grid."""
import numpy as np
import common as c

T_SYS = 30.0             # K


def noise_sigma(t_hours):
    """rms of the real and imaginary parts of one visibility in one channel [K sr]."""
    return T_SYS * c.OMEGA_P.mean() / np.sqrt(c.DNU * t_hours * 3600) / np.sqrt(2)


def pair_gains(h, B):
    """h: (nant, NCHAN) multiplicative gain on each antenna's signal. Returns (nbl, NCHAN) factor for the
    canonical-orientation visibility of each baseline."""
    i, j, f = B["i"], B["j"], B["flip"][:, None]
    return np.where(f, h[j] * np.conj(h[i]), h[i] * np.conj(h[j]))


def cyl_ps(Vgrp, B, h=None, t_hours=None, rng=None, chunk=20000):
    """Vgrp: (ngrp, NCHAN) true sky visibility per redundant group (canonical orientation).
    h: (nant, NCHAN) residual gain factor applied to the data (None = perfect).
    Data per baseline in two independent noise halves; groups averaged coherently; P = Re(Va Vb*).
    Returns P (ngrp, NCHAN) in K^2 Mpc^3 vs KPAR (fftshifted)."""
    ngrp, nbl = B["ngrp"], len(B["i"])
    if h is None:
        cnt = np.bincount(B["grp"], minlength=ngrp)[:, None]
        Va, Vb = Vgrp.copy(), Vgrp.copy()
        if t_hours is not None:
            s = noise_sigma(t_hours) / np.sqrt(cnt)
            Va = Va + s * (rng.standard_normal(Va.shape) + 1j * rng.standard_normal(Va.shape))
            Vb = Vb + s * (rng.standard_normal(Vb.shape) + 1j * rng.standard_normal(Vb.shape))
        Ta, Tb = c.delay_transform(Va), c.delay_transform(Vb)
        return np.real(Ta * np.conj(Tb)) * c.ps_norm()
    Sa = np.zeros((ngrp, c.NCHAN), complex); Sb = np.zeros_like(Sa)
    cnt = np.bincount(B["grp"], minlength=ngrp)[:, None]
    for s0 in range(0, nbl, chunk):
        sl = slice(s0, min(s0 + chunk, nbl))
        sub = dict(i=B["i"][sl], j=B["j"][sl], flip=B["flip"][sl])
        g = B["grp"][sl]
        v = Vgrp[g] * pair_gains(h, sub)
        va, vb = v, v
        if t_hours is not None:
            s = noise_sigma(t_hours)
            va = v + s * (rng.standard_normal(v.shape) + 1j * rng.standard_normal(v.shape))
            vb = v + s * (rng.standard_normal(v.shape) + 1j * rng.standard_normal(v.shape))
        for k in range(c.NCHAN):
            Sa[:, k] += np.bincount(g, weights=va[:, k].real, minlength=ngrp) + 1j * np.bincount(g, weights=va[:, k].imag, minlength=ngrp)
            Sb[:, k] += np.bincount(g, weights=vb[:, k].real, minlength=ngrp) + 1j * np.bincount(g, weights=vb[:, k].imag, minlength=ngrp)
    Ta, Tb = c.delay_transform(Sa / cnt), c.delay_transform(Sb / cnt)
    return np.real(Ta * np.conj(Tb)) * c.ps_norm()


KPERP_EDGES = np.linspace(0.0, 0.62, 32)


def bin_cyl(P, B, edges=KPERP_EDGES):
    """Average groups into k_perp bins and fold +-k_par. Returns (nbin, nkpar_pos) and kpar_pos."""
    kp = c.kperp_of(B["gvec"])
    n = c.NCHAN // 2
    kpar_pos = c.KPAR[n:]
    Pf = np.empty((P.shape[0], n))
    Pf[:, 0] = P[:, n]
    Pf[:, 1:] = 0.5 * (P[:, n + 1:] + P[:, n - 1:0:-1])
    out = np.full((len(edges) - 1, n), np.nan)
    for b in range(len(edges) - 1):
        m = (kp >= edges[b]) & (kp < edges[b + 1])
        if m.any():
            out[b] = Pf[m].mean(0)
    return out, kpar_pos
