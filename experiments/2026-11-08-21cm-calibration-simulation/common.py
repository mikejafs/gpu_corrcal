"""Shared setup: cosmology, band, array, beam, sky grid, delay power spectrum estimator.

Units: sky brightness in K, visibilities in K sr, distances in Mpc (no h), k in 1/Mpc.
"""
import numpy as np
from colossus.cosmology import cosmology

C = 299792458.0
NU21 = 1420.405751e6

# ---------------- band ----------------
NCHAN = 128
DNU = 0.46875e6                       # 60 MHz total, 540-600 MHz -> z ~ 1.37-1.63
NU = 540e6 + DNU * (np.arange(NCHAN) + 0.5)
NU_C = NU.mean()
Z_C = NU21 / NU_C - 1

# ---------------- cosmology ----------------
cosmo = cosmology.setCosmology("planck18")
h = cosmo.h
CHI = cosmo.comovingDistance(0.0, Z_C, transverse=True) / h          # X [Mpc / rad]
HZ = cosmo.Hz(Z_C)                                                    # km/s/Mpc
Y = (C / 1e3) * (1 + Z_C) ** 2 / (HZ * NU21)                          # dchi/dnu [Mpc / Hz]

OMEGA_HI = 4.8e-4
B_HI = 1.6
TB_MEAN = 0.180 * OMEGA_HI * h * (1 + Z_C) ** 2 / (HZ / (100.0 * h))
F_GROWTH = cosmo.Om(Z_C) ** 0.55
BETA = F_GROWTH / B_HI


def p_matter(k):
    """Linear matter power at Z_C, k in 1/Mpc, returns Mpc^3 (Eisenstein & Hu with BAO)."""
    return cosmo.matterPowerSpectrum(k / h, z=Z_C, model="eisenstein98") / h ** 3


def p_matter_nowiggle(k):
    return cosmo.matterPowerSpectrum(k / h, z=Z_C, model="eisenstein98_zb") / h ** 3


def p21(k, mu=0.0, wiggle=True):
    """21 cm brightness temperature power spectrum [K^2 Mpc^3], linear Kaiser RSD."""
    pm = p_matter(k) if wiggle else p_matter_nowiggle(k)
    return TB_MEAN ** 2 * B_HI ** 2 * (1 + BETA * mu ** 2) ** 2 * pm


# ---------------- array ----------------
DISH_D = 6.0
DX, DY = 6.3, 8.5          # CHORD E-W and N-S dish spacing [m]


def grid_array(nx, ny):
    ix, iy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    ix, iy = ix.ravel(), iy.ravel()
    pos = np.stack([ix * DX, iy * DY], axis=1)
    return pos, ix, iy


def baselines(nx, ny):
    """All i<j baselines, their redundant-group index and the unique group offsets (dx_idx, dy_idx)."""
    pos, ix, iy = grid_array(nx, ny)
    nant = len(pos)
    ii, jj = np.triu_indices(nant, k=1)
    mx, my = ix[jj] - ix[ii], iy[jj] - iy[ii]
    # canonical half-plane: my > 0, or my == 0 and mx > 0; conjugate otherwise
    flip = (my < 0) | ((my == 0) & (mx < 0))
    mx_c, my_c = np.where(flip, -mx, mx), np.where(flip, -my, my)
    key = (mx_c + nx) * (2 * ny + 1) + my_c
    ukey, grp = np.unique(key, return_inverse=True)
    gmx = ukey // (2 * ny + 1) - nx
    gmy = ukey % (2 * ny + 1)
    gvec = np.stack([gmx * DX, gmy * DY], axis=1)
    return dict(pos=pos, nant=nant, i=ii, j=jj, flip=flip, grp=grp, gvec=gvec, ngrp=len(ukey))


# ---------------- sky grid (flat sky, centred on zenith) ----------------
NPIX = 640
FOV = 0.6                                  # rad
DTH = FOV / NPIX
th = (np.arange(NPIX) - NPIX // 2) * DTH
TX, TY = np.meshgrid(th, th, indexing="ij")
TR = np.hypot(TX, TY)
DOMEGA = DTH ** 2


def airy_power(nu, r=None):
    from scipy.special import j1
    r = TR if r is None else r
    x = np.pi * DISH_D * nu / C * np.sin(r)
    out = np.ones_like(x)
    m = x > 1e-8
    out[m] = (2 * j1(x[m]) / x[m]) ** 2
    return out


OMEGA_P = np.array([airy_power(n).sum() * DOMEGA for n in NU])        # int A dOmega
OMEGA_PP = np.array([(airy_power(n) ** 2).sum() * DOMEGA for n in NU])


def vis_from_slices(slices, uvec):
    """slices: (NCHAN, NPIX, NPIX) sky brightness [K] (beam not applied).
    uvec: (ngrp, 2) baseline vectors [m]. Returns V (ngrp, NCHAN) [K sr]
    with V(b, nu) = sum_p A T exp(-2 pi i b.theta nu / c) dOmega."""
    from scipy.ndimage import map_coordinates
    out = np.empty((len(uvec), NCHAN), complex)
    for k, nu in enumerate(NU):
        img = slices[k] * airy_power(nu)
        F = np.fft.fft2(np.fft.ifftshift(img)) * DOMEGA       # F[m] = sum img e^{-2 pi i m n / N}
        u = uvec * nu / C                                     # wavelengths
        g = u / (1.0 / FOV)                                   # grid index (u = m / FOV)
        g = np.mod(g, NPIX)
        Fp = np.pad(F, ((0, 3), (0, 3)), mode="wrap")         # periodic padding for interpolation
        coords = [g[:, 0], g[:, 1]]
        out[:, k] = (map_coordinates(Fp.real, coords, order=3, mode="nearest")
                     + 1j * map_coordinates(Fp.imag, coords, order=3, mode="nearest"))
    return out


# ---------------- delay power spectrum ----------------
from scipy.signal.windows import blackmanharris
WIN = blackmanharris(NCHAN)
BEFF = (WIN ** 2).sum() * DNU
TAU = np.fft.fftshift(np.fft.fftfreq(NCHAN, DNU))
KPAR = 2 * np.pi * TAU / Y


def delay_transform(V):
    """V (..., NCHAN) -> (..., NCHAN) fftshifted in delay, units K sr Hz."""
    return np.fft.fftshift(np.fft.fft(V * WIN, axis=-1), axes=-1) * DNU


def ps_norm():
    return CHI ** 2 * Y / (OMEGA_PP.mean() * BEFF)


def kperp_of(gvec):
    return 2 * np.pi * np.hypot(gvec[:, 0], gvec[:, 1]) * NU_C / C / CHI


def wedge_slope():
    """k_par / k_perp at the horizon: X / (Y nu)."""
    return CHI / (Y * NU_C)
