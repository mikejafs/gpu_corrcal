"""Simulate the sky (21 cm, diffuse synchrotron, point sources) and the unique-baseline visibilities
of a perfectly redundant 22 x 24 CHORD-spacing grid. Output: sky_vis.npz"""
import numpy as np, time
from scipy import fft as sfft
import common as c

rng = np.random.default_rng(2026)
t0 = time.time()
B = c.baselines(22, 24)
gvec = B["gvec"]

# ---------------- 21 cm cube: Gaussian field with linear P_21(k, mu) incl. BAO and Kaiser RSD ----------------
dx = c.CHI * c.DTH                     # transverse cell [Mpc]
dz = c.Y * c.DNU                       # line-of-sight cell [Mpc]
shape = (c.NPIX, c.NPIX, c.NCHAN)
kx = 2 * np.pi * np.fft.fftfreq(shape[0], dx)
kz = 2 * np.pi * np.fft.rfftfreq(shape[2], dz)
KX, KY, KZ = np.meshgrid(kx, kx, kz, indexing="ij", sparse=True)
K = np.sqrt(KX ** 2 + KY ** 2 + KZ ** 2)
MU = np.where(K > 0, KZ / np.where(K > 0, K, 1), 0)
kgrid = np.logspace(-4, 1.5, 4000)
pk_interp = np.interp(np.log(K.ravel() + 1e-12), np.log(kgrid), c.p21(kgrid) / (1 + c.BETA * 0) ** 2)
amp = np.sqrt(pk_interp.reshape(K.shape).astype(np.float32) * (1 + c.BETA * MU ** 2).astype(np.float32) ** 2
              / (dx * dx * dz))
amp[0, 0, 0] = 0
del K, MU, pk_interp
w = rng.standard_normal(shape, dtype=np.float32)
cube = sfft.irfftn(sfft.rfftn(w, workers=2) * amp, s=shape, workers=2).astype(np.float32)   # K
del w, amp
print(f"21cm cube rms {cube.std()*1e3:.3f} mK  ({time.time()-t0:.0f}s)")

# check: measured 3D power of the box against input in a few k bins
def box_ps_check(cube):
    F = sfft.rfftn(cube, workers=2) * dx * dx * dz
    P = (np.abs(F) ** 2 / (shape[0] * shape[1] * shape[2] * dx * dx * dz)).ravel()
    Kf = np.sqrt(KX ** 2 + KY ** 2 + KZ ** 2).ravel()
    MUf = (KZ / np.where(np.sqrt(KX**2+KY**2+KZ**2) > 0, np.sqrt(KX**2+KY**2+KZ**2), 1)).ravel()
    for k0 in [0.05, 0.1, 0.2]:
        m = (Kf > k0 * 0.95) & (Kf < k0 * 1.05)
        theory = np.mean(c.p21(Kf[m], MUf[m]))
        print(f"  box P(k={k0}) / theory = {P[m].mean()/theory:.3f}  ({m.sum()} modes)")
box_ps_check(cube)
cube = np.moveaxis(cube, 2, 0)          # (NCHAN, NPIX, NPIX); channel k <-> frequency NU[k]

# ---------------- diffuse synchrotron (Santos et al. 2005 style) ----------------
u_grid = np.fft.fftfreq(c.NPIX, c.DTH)
UU = np.hypot(*np.meshgrid(u_grid, u_grid, indexing="ij"))
ELL = np.maximum(2 * np.pi * UU, 2 * np.pi / c.FOV)
NU_REF = 130e6
A_SYN, BETA_SYN, ALPHA_SYN = 700e-6, 2.4, 2.80          # K^2 at ell=1000, nu=130 MHz
cl_ref = A_SYN * (1000 / ELL) ** BETA_SYN
field = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((c.NPIX, c.NPIX))) * np.sqrt(cl_ref / c.DOMEGA)))
alpha_map = ALPHA_SYN + 0.05 * np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((c.NPIX, c.NPIX)))
                                                     * np.sqrt((1000 / ELL) ** 2.4 / c.DOMEGA)))
alpha_map = ALPHA_SYN + 0.1 * (alpha_map - ALPHA_SYN) / (alpha_map - ALPHA_SYN).std()   # 0.1 rms index scatter
diffuse = lambda nu: field * (nu / NU_REF) ** (-alpha_map)
print(f"diffuse rms at {c.NU_C/1e6:.0f} MHz: {diffuse(c.NU_C).std():.2f} K")

# ---------------- point sources ----------------
SMIN, N1 = 0.02, 1400.0                       # N(>S) = N1 (S/1 Jy)^-1.5 per sr at 570 MHz
nsrc = rng.poisson(N1 * c.FOV ** 2 * SMIN ** -1.5)
S0 = SMIN * rng.uniform(size=nsrc) ** (-1 / 1.5)
spec = rng.normal(-0.8, 0.2, nsrc)
px = rng.integers(0, c.NPIX, nsrc); py = rng.integers(0, c.NPIX, nsrc)
sx, sy = c.th[px], c.th[py]
jy_to_ksr = lambda nu: 1e-26 * (c.C / nu) ** 2 / (2 * 1.380649e-23)
app = S0 * c.airy_power(c.NU_C, np.hypot(sx, sy))
order = np.argsort(app)[::-1]
NDIRECT = 300                                   # brightest-apparent sources simulated exactly by direct sum
direct, gridded = order[:NDIRECT], order[NDIRECT:]
print(f"{nsrc} sources; brightest apparent fluxes (Jy): {np.round(app[order[:8]],2)}")

def src_vis(idx):
    """exact direct-sum visibilities (ngrp, NCHAN) of sources idx"""
    out = np.zeros((len(gvec), c.NCHAN), complex)
    for k, nu in enumerate(c.NU):
        A = c.airy_power(nu, np.hypot(sx[idx], sy[idx]))
        flux = S0[idx] * (nu / c.NU_C) ** spec[idx] * jy_to_ksr(nu) * A
        ph = np.exp(-2j * np.pi * (np.outer(gvec[:, 0], sx[idx]) + np.outer(gvec[:, 1], sy[idx])) * nu / c.C)
        out[:, k] = ph @ flux
    return out

# ---------------- visibilities ----------------
from scipy.ndimage import map_coordinates
def fft_vis(img_fn):
    out = np.empty((len(gvec), c.NCHAN), complex)
    for k, nu in enumerate(c.NU):
        img = img_fn(k, nu) * c.airy_power(nu)
        F = np.fft.fft2(np.fft.ifftshift(img)) * c.DOMEGA
        g = np.mod(gvec * nu / c.C * c.FOV, c.NPIX)
        Fp = np.pad(F, ((0, 4), (0, 4)), mode="wrap")
        out[:, k] = (map_coordinates(Fp.real, [g[:, 0], g[:, 1]], order=3)
                     + 1j * map_coordinates(Fp.imag, [g[:, 0], g[:, 1]], order=3))
    return out

def pts_img(k, nu, idx):
    img = np.zeros((c.NPIX, c.NPIX))
    np.add.at(img, (px[idx], py[idx]), S0[idx] * (nu / c.NU_C) ** spec[idx])
    return img * jy_to_ksr(nu) / c.DOMEGA

V_sig = fft_vis(lambda k, nu: cube[k]);                 print(f"21cm vis done ({time.time()-t0:.0f}s)")
V_diff = fft_vis(lambda k, nu: diffuse(nu));            print(f"diffuse vis done ({time.time()-t0:.0f}s)")
V_faint = fft_vis(lambda k, nu: pts_img(k, nu, gridded)); print(f"faint src vis done ({time.time()-t0:.0f}s)")
V_bright = src_vis(direct);                              print(f"bright src vis done ({time.time()-t0:.0f}s)")

# interpolation accuracy check: 20 sources through the FFT path vs direct sum
test = direct[:20]
err = fft_vis(lambda k, nu: pts_img(k, nu, test)) - src_vis(test)
print(f"FFT-vs-direct relative error: {np.abs(err).max()/np.abs(src_vis(test)).max():.2e}")

# exact visibilities of the N brightest (calibration model), kept per source
NCAL_MAX = 10
V_cal_src = np.stack([src_vis(order[[n]]) for n in range(NCAL_MAX)])     # (NCAL_MAX, ngrp, NCHAN)

np.savez_compressed("sky_vis.npz", gvec=gvec, V_sig=V_sig, V_diff=V_diff, V_faint=V_faint,
                    V_bright=V_bright, V_cal_src=V_cal_src, app_sorted=app[order[:50]],
                    src_xy=np.stack([sx[order[:50]], sy[order[:50]]], 1))
print(f"saved ({time.time()-t0:.0f}s)")
