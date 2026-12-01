"""Full 22x24 CHORD-spacing grid: perfect calibration, uncalibrated instrument, and residual gain errors."""
import numpy as np, time, common as c, ps

rng = np.random.default_rng(7)
d = np.load("sky_vis.npz"); B = c.baselines(22, 24)
FG = d["V_diff"] + d["V_faint"] + d["V_bright"]
SIG = d["V_sig"]
NANT, NU = B["nant"], c.NU
T_OBS = 1000.0
x = (NU - c.NU_C) / (NU[-1] - NU[0])          # -0.5 .. 0.5

def cplx(shape, s):
    return s * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)

# uncalibrated instrument: per-antenna amplitude shape, cable delay, cable reflection
amp = 1 + 0.1 * (rng.standard_normal((NANT, 1)) + rng.standard_normal((NANT, 1)) * x + rng.standard_normal((NANT, 1)) * x**2)
tau_cable = rng.normal(0, 2e-9, (NANT, 1))
refl = 0.02 * rng.uniform(0.5, 1.5, (NANT, 1)) * np.exp(2j * np.pi * (NU * rng.uniform(150e-9, 250e-9, (NANT, 1)))
                                                          + 1j * rng.uniform(0, 2 * np.pi, (NANT, 1)))
g_raw = amp * np.exp(2j * np.pi * NU * tau_cable + 1j * rng.uniform(0, 2 * np.pi, (NANT, 1))) * (1 + refl)

cases = {
    "perfect": None,
    "uncalibrated": g_raw,
    "common smooth 1e-2": 1 + 1e-2 * (cplx((1, 1), 1) + cplx((1, 1), 1) * x + cplx((1, 1), 1) * x**2) + 0 * np.zeros((NANT, 1)),
    "common reflection 1e-3": 1 + 1e-3 * np.exp(2j * np.pi * NU * 200e-9) * np.ones((NANT, 1)),
    "indep reflection 1e-3": 1 + 1e-3 * np.exp(2j * np.pi * NU * 200e-9 + 1j * rng.uniform(0, 2 * np.pi, (NANT, 1))),
}
SIGMAS = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
for s in SIGMAS:
    cases[f"indep white {s:.0e}"] = 1 + cplx((NANT, c.NCHAN), s)
    cases[f"common white {s:.0e}"] = 1 + cplx((1, c.NCHAN), s) * np.ones((NANT, 1))
out = {}
t0 = time.time()
out["sig_only"] = ps.bin_cyl(ps.cyl_ps(SIG, B), B)[0]
out["fg_only"] = ps.bin_cyl(ps.cyl_ps(FG, B), B)[0]
for name, h in cases.items():
    P = ps.cyl_ps(FG + SIG, B, h=h, t_hours=T_OBS, rng=rng)
    out[name], kpar = ps.bin_cyl(P, B)
    print(f"{name:18s} done ({time.time()-t0:.0f}s)")
# noise-only realisation for the noise level
out["noise"] = ps.bin_cyl(np.abs(ps.cyl_ps(0 * FG, B, t_hours=T_OBS, rng=rng)), B)[0]
np.savez("sweep.npz", kpar=kpar, kperp_edges=ps.KPERP_EDGES, names=np.array(list(out)), **{k.replace(" ", "_"): v for k, v in out.items()})
