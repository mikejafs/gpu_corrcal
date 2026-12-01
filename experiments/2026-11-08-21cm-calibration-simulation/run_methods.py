import numpy as np, sys, time, common as c, ps, calib
ncal = int(sys.argv[1]); tcal = float(sys.argv[2]); tag = sys.argv[3]
t0 = time.time()
sol = calib.run(ncal, tcal)
B = calib.B
Vg = (calib.d["V_diff"] + calib.d["V_faint"] + calib.d["V_bright"])[calib.gidx]
Sg = calib.d["V_sig"][calib.gidx]
rng = np.random.default_rng(11)
res = {"sig_only": ps.bin_cyl(ps.cyl_ps(Sg, B), B)[0], "fg_only": ps.bin_cyl(ps.cyl_ps(Vg, B), B)[0],
       "perfect": ps.bin_cyl(ps.cyl_ps(Vg + Sg, B, t_hours=1000, rng=rng), B)[0]}
gains = {}
for m, g in sol.items():
    h = 1 / g
    h = h * np.exp(-1j * np.angle(h.mean(0)))[None, :]     # overall phase is unobservable
    gains[m] = h
    res[m] = ps.bin_cyl(ps.cyl_ps(Vg + Sg, B, h=h, t_hours=1000, rng=rng), B)[0]
    e = h - 1
    com = e.mean(0)
    print(f"{m}: rms |h-1| = {np.sqrt(np.mean(np.abs(e)**2)):.2e}   common-mode rms = {np.sqrt(np.mean(np.abs(com)**2)):.2e}"
          f"   antenna-independent rms = {np.sqrt(np.mean(np.abs(e-com)**2)):.2e}")
np.savez(f"methods_{tag}_{calib.NX}x{calib.NY}.npz", kpar=ps.bin_cyl(res['perfect']*0+1, B)[1] if False else c.KPAR[c.NCHAN//2:],
         names=np.array(list(res)), **res, **{f"h_{k}": v for k, v in gains.items()})
print(f"done {time.time()-t0:.0f}s")
