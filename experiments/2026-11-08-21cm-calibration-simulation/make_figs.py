"""Slide figures. Run after sim_sky.py, run_sweep.py, run_methods.py (8x8 and 22x24)."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
import common as c

S = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]   # categorical, fixed order
INK, MUTED, GRID = "#1f1e1d", "#6b6a64", "#e4e2dc"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight", "lines.linewidth": 2})
BLUES = LinearSegmentedColormap.from_list("b", ["#f2f7fd", "#9ec5f4", "#3987e5", "#1c5cab", "#0d366b"])
DIV = LinearSegmentedColormap.from_list("d", [(0, "#1c5cab"), (0.3, "#86b6ef"), (0.5, "#dddbd4"), (0.56, "#f2c4ae"), (0.75, "#eb6834"), (1, "#7a2809")])
KAISER0 = 1 + 2 * c.BETA / 3 + c.BETA ** 2 / 5
UNIT = 1e6        # K^2 Mpc^3 -> mK^2 Mpc^3

sw = np.load("sweep.npz")
e = sw["kperp_edges"]; KPc = 0.5 * (e[1:] + e[:-1]); KL = sw["kpar"]
KPg, KLg = np.meshgrid(KPc, KL, indexing="ij")
KK = np.hypot(KPg, KLg); MU = np.where(KK > 0, KLg / np.where(KK > 0, KK, 1), 0)
P21_cell = c.p21(np.maximum(KK, 1e-3), MU)
slope = c.wedge_slope()


def kgrid_axes(ax):
    ax.set_xlabel(r"$k_\perp$ [Mpc$^{-1}$]"); ax.set_ylabel(r"$k_\parallel$ [Mpc$^{-1}$]")
    ax.set_xlim(0, 0.6); ax.set_ylim(0, 0.8)


def horizon(ax):
    x = np.linspace(0, 0.6, 10)
    ax.plot(x, slope * x, ls="--", lw=1.2, color=INK)


# ---------------- Fig 1: what the signal is ----------------
fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.6), gridspec_kw=dict(wspace=0.32))
kp = np.linspace(0.003, 0.6, 400); kl = np.linspace(0.003, 0.8, 500)
KP, KLL = np.meshgrid(kp, kl, indexing="ij"); KT = np.hypot(KP, KLL); MUT = KLL / KT
P2 = c.p21(KT, MUT)
im = axs[0].pcolormesh(kp, kl, np.log10(P2 * UNIT).T, cmap=BLUES, shading="auto")
axs[0].contour(kp, kl, np.log10(P2 * UNIT).T, levels=[0, 1, 2, 2.5], colors="white", linewidths=0.8)
cb = fig.colorbar(im, ax=axs[0]); cb.set_label(r"log$_{10}\,P_{21}$ [mK$^2$ Mpc$^3$]")
kgrid_axes(axs[0]); axs[0].set_title("(a) 21 cm power in the cylindrical plane", loc="left")
axs[0].text(0.58, 0.77, "Kaiser RSD: contours\nstretched along $k_\\parallel$", ha="right", va="top", fontsize=9, color=INK)

from scipy.ndimage import gaussian_filter1d
_lk = np.linspace(np.log(1e-3), np.log(2.0), 3000); _r = c.p21(np.exp(_lk)) / c.p21(np.exp(_lk), wiggle=False)
_r = _r / np.exp(gaussian_filter1d(np.log(_r), 250))          # remove the slow drift between the two EH98 fits
bao = lambda k: np.interp(np.log(k), _lk, _r)
R = bao(KT)
im = axs[1].pcolormesh(kp, kl, R.T, cmap=DIV, norm=TwoSlopeNorm(1.0, 0.9, 1.1), shading="auto")
cb = fig.colorbar(im, ax=axs[1]); cb.set_label(r"$P_{21}\,/\,P_{21}^{\rm no\ BAO}$")
kgrid_axes(axs[1]); axs[1].set_xlim(0, 0.35); axs[1].set_ylim(0, 0.35); axs[1].set_aspect("equal")
axs[1].set_title("(b) BAO: rings of constant |k|", loc="left")
for kr in [0.1, 0.2, 0.3]:
    t = np.linspace(0, np.pi / 2, 100)
    axs[1].plot(kr * np.cos(t), kr * np.sin(t), lw=0.8, color=INK, alpha=0.5)
axs[1].text(0.215, 0.215, "|k| = 0.3", fontsize=9, color=INK)

k1 = np.logspace(-2, 0, 400)
axs[2].loglog(k1, KAISER0 * c.p21(k1) * UNIT, color=INK, lw=2, label="theory, monopole")
axs[2].loglog(k1, KAISER0 * c.p21(k1, wiggle=False) * UNIT, color=MUTED, lw=1.2, ls="--", label="theory, no BAO")
# spherical average of the simulated 21 cm visibilities (full array, noiseless)
sim = sw["sig_only"]; kb = np.logspace(np.log10(0.02), np.log10(0.8), 22)
ks, ps_, rat = [], [], []
for a, b in zip(kb[:-1], kb[1:]):
    m = (KK >= a) & (KK < b) & np.isfinite(sim) & (KPg > 0.01)
    if m.sum() > 2:
        ks.append(np.sqrt(a * b)); rat.append(np.mean(sim[m] / P21_cell[m]))
        ps_.append(rat[-1] * KAISER0 * c.p21(np.sqrt(a * b)) * UNIT)
axs[2].loglog(ks, ps_, "o", ms=6, color=S[0], mec="white", mew=1.2, label="simulated sky through CHORD-like array")
axs[2].set_xlabel(r"$|k|$ [Mpc$^{-1}$]"); axs[2].set_ylabel(r"$P_{21}(k)$ [mK$^2$ Mpc$^3$]")
axs[2].set_title("(c) 1D spectrum = average over shells", loc="left"); axs[2].legend(frameon=False, fontsize=9, loc="lower left")
ins = axs[2].inset_axes([0.66, 0.66, 0.32, 0.26])
ins.plot(k1, bao(k1), color=INK, lw=1.5); ins.axhline(1, color=MUTED, lw=0.8)
ins.set_xlim(0.02, 0.35); ins.set_title("$P/P^{\\rm no\\ BAO}$", fontsize=8); ins.tick_params(labelsize=7)
ins.set_xticks([0.1, 0.2, 0.3])
fig.suptitle(f"21 cm signal at z = {c.Z_C:.2f} ({c.NU[0]/1e6:.0f}–{c.NU[-1]/1e6:.0f} MHz):  "
             r"$\bar T_b$ = %.2f mK, $b_{\rm HI}$ = %.1f, Planck18 linear $P_m$" % (c.TB_MEAN * 1e3, c.B_HI), x=0.08, ha="left", y=1.02)
fig.savefig("fig1_signal.png"); plt.close(fig)
print("fig1: sim/theory ratio per |k| bin:", np.round(rat, 2))

# ---------------- Fig 2: cylindrical maps, ratio to the expected 21 cm signal ----------------
panels = [("fg_only", "(a) foregrounds only, perfect instrument"),
          ("perfect", "(b) perfect calibration\n    foregrounds + 21 cm + 1000 h noise"),
          ("uncalibrated", "(c) no calibration\n    (cable delays, bandpasses, reflections)"),
          ("indep_white_1e-03", "(d) residual 10$^{-3}$ per channel,\n    independent per antenna"),
          ("common_white_1e-04", "(e) residual 10$^{-4}$ per channel,\n    common to all antennas"),
          ("common_reflection_1e-3", "(f) residual 10$^{-3}$ cable reflection\n    (200 ns, common)")]
fig, axs = plt.subplots(2, 3, figsize=(15.5, 9.2), gridspec_kw=dict(hspace=0.42, wspace=0.22))
norm = TwoSlopeNorm(0.0, -1.5, 6.0)
for ax, (key, title) in zip(axs.ravel(), panels):
    P = sw[key]
    Z = np.log10(np.clip(np.abs(P), 1e-30, None) / P21_cell)
    im = ax.pcolormesh(e, np.concatenate([KL - (KL[1] - KL[0]) / 2, [KL[-1] + (KL[1] - KL[0]) / 2]]), Z.T, cmap=DIV,
                       norm=norm, shading="flat")
    horizon(ax); kgrid_axes(ax); ax.set_title(title, loc="left", fontsize=10.5)
cb = fig.colorbar(im, ax=axs, shrink=0.8, pad=0.02)
cb.set_label(r"log$_{10}$ ( measured $P$ / expected $P_{21}$ )      0 = you are measuring the 21 cm signal")
axs[0, 0].text(0.45, 0.47, "horizon\nwedge", fontsize=9, color=INK, rotation=0)
fig.suptitle("Cylindrical delay power spectrum, 528-dish CHORD-spacing grid (6.3 m × 8.5 m), "
             "orange = contaminated, grey = 21 cm signal", x=0.08, ha="left", y=0.96)
fig.savefig("fig2_cylindrical.png"); plt.close(fig)

# ---------------- Fig 3: slice + requirement ----------------
fig, axs = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw=dict(wspace=0.28))
ib = np.argmin(np.abs(KPc - 0.06))
ax = axs[0]
ax.semilogy(KL, P21_cell[ib] * UNIT, color=INK, lw=2.5, label="expected 21 cm")
for n, (key, lab) in enumerate([("perfect", "perfect calibration"), ("indep_white_1e-03", "10$^{-3}$ independent"),
                                ("common_white_1e-04", "10$^{-4}$ common"), ("common_reflection_1e-3", "10$^{-3}$ reflection, common")]):
    ax.semilogy(KL, np.abs(sw[key][ib]) * UNIT, color=S[n], lw=1.6, label=lab)
ax.semilogy(KL, np.abs(sw["fg_only"][ib]) * UNIT, color=MUTED, lw=1.2, ls=":", label="foregrounds alone")
ax.axvline(slope * KPc[ib], color=INK, ls="--", lw=1)
ax.text(slope * KPc[ib] + 0.01, 3e8, "horizon", fontsize=9, color=INK)
ax.set_ylim(1e-2, 1e10); ax.set_xlim(0, 0.8)
ax.set_xlabel(r"$k_\parallel$ [Mpc$^{-1}$]"); ax.set_ylabel(r"$P$ [mK$^2$ Mpc$^3$]")
ax.set_title(r"(a) one column of Fig. 2: $k_\perp \approx$ %.2f Mpc$^{-1}$ (~%.0f m baselines)" % (KPc[ib], KPc[ib] * c.CHI * c.C / (2 * np.pi * c.NU_C)), loc="left", fontsize=10.5)
ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper right")

ax = axs[1]
win = np.isfinite(sw["sig_only"]) & (sw["fg_only"] < 0.1 * sw["sig_only"]) & (KLg < 0.6)
sig_ = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]
for n, (fam, lab) in enumerate([("indep", "independent per antenna"), ("common", "common to all antennas")]):
    y = [np.nanmedian((np.abs(sw[f"{fam}_white_{s:.0e}"] - sw["perfect"]) / sw["sig_only"])[win]) for s in sig_]
    ax.loglog(sig_, y, "o-", color=S[n], ms=8, mec="white", mew=1.5, label=lab)
    print(f"fig3 {fam}:", np.round(y, 3))
ax.axhline(1, color=INK, lw=1); ax.text(1.2e-6, 1.25, "contamination = 21 cm signal", fontsize=9, color=INK)
ax.axhline(0.1, color=MUTED, lw=1, ls=":"); ax.text(1.2e-6, 0.125, "10% of signal", fontsize=9, color=MUTED)
ax.set_xlabel("rms residual gain error per frequency channel"); ax.set_ylabel("median |excess power| / $P_{21}$ in the window")
ax.set_title("(b) how good the calibration has to be", loc="left", fontsize=10.5); ax.legend(frameon=False, fontsize=9)
fig.savefig("fig3_requirement.png"); plt.close(fig)

# ---------------- Fig 4: calibration methods ----------------
import calib  # noqa: E402  (8x8 by default; positions are only used through the full-array file below)
import os
pos22 = c.grid_array(22, 24)[0]


def degen(h, pos):
    """amplitude and phase-gradient part of the gain error ghat = 1/h, per channel."""
    lg = np.log(1 / h); A = np.column_stack([np.ones(len(pos)), pos]); out = []
    for k in range(lg.shape[1]):
        ca = np.linalg.lstsq(A, lg[:, k].real, rcond=None)[0]; cp = np.linalg.lstsq(A, lg[:, k].imag, rcond=None)[0]
        out.append([ca[0], cp[1], cp[2], np.sqrt(np.mean((lg[:, k].real - A @ ca) ** 2 + (lg[:, k].imag - A @ cp) ** 2))])
    return np.array(out)


m0 = np.load("methods_n5_t1000_22x24.npz"); m1 = np.load("methods_n5_t1_22x24.npz")
lab = {"sky": "sky-based (5 brightest sources)", "red": "redundant + abscal", "cov": "covariance (CorrCal-style)"}
fig, axs = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw=dict(wspace=0.3))
nu = c.NU / 1e6
for n, m in enumerate(["sky", "red", "cov"]):
    dg = degen(m0["h_" + m], pos22)
    axs[0].plot(nu, np.hypot(dg[:, 1], dg[:, 2]) * 1e3, color=S[n], lw=1.6, label=lab[m])
    axs[1].plot(nu, dg[:, 0] * 100, color=S[n], lw=1.6, label=lab[m])
axs[0].set_yscale("log"); axs[0].set_xlabel("frequency [MHz]"); axs[0].set_ylabel("phase-gradient error [mrad / m]")
axs[0].set_title("(a) array-wide phase tilt error", loc="left", fontsize=10.5); axs[0].legend(frameon=False, fontsize=9)
axs[1].axhline(0, color=MUTED, lw=0.8); axs[1].set_xlabel("frequency [MHz]"); axs[1].set_ylabel("overall amplitude error [%]")
axs[1].set_title("(b) overall amplitude (flux-scale) error", loc="left", fontsize=10.5)

ax = axs[2]
xs = np.arange(3); wbar = 0.36
import ps as psm  # noqa: E402
vals = {}
B22 = c.baselines(22, 24)
d = np.load("sky_vis.npz"); FG = d["V_diff"] + d["V_faint"] + d["V_bright"]; SIG = d["V_sig"]
Pper = psm.bin_cyl(psm.cyl_ps(FG + SIG, B22), B22)[0]
x = (c.NU - c.NU_C) / (c.NU[-1] - c.NU[0])


def smooth(h, deg=4):
    lh = np.log(h); out = np.empty_like(lh)
    for i in range(len(h)):
        out[i] = np.polyval(np.polyfit(x, lh[i].real, deg), x) + 1j * np.polyval(np.polyfit(x, lh[i].imag, deg), x)
    return np.exp(out)


for n, m in enumerate(["sky", "red", "cov"]):
    for j, hh in enumerate([m1["h_" + m], smooth(m1["h_" + m])]):
        P = psm.bin_cyl(psm.cyl_ps(FG + SIG, B22, h=hh), B22)[0]
        vals[(m, j)] = np.nanmedian((np.abs(P - Pper) / sw["sig_only"])[win])
ax.bar(xs - wbar / 2 - 0.01, [vals[(m, 0)] for m in ["sky", "red", "cov"]], wbar, color=S[1], label="independent solution per channel")
ax.bar(xs + wbar / 2 + 0.01, [vals[(m, 1)] for m in ["sky", "red", "cov"]], wbar, color=S[0], label="smoothed across frequency")
ax.set_yscale("log"); ax.axhline(1, color=INK, lw=1)
ax.set_xticks(xs); ax.set_xticklabels(["sky-based", "redundant\n+ abscal", "covariance"])
ax.set_ylabel("median |excess| / $P_{21}$ in window"); ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.set_title("(c) leakage with 1 h of calibration data", loc="left", fontsize=10.5)
for k_, v in vals.items():
    pass
print("fig4 leakage:", {k: round(float(v), 3) for k, v in vals.items()})
fig.suptitle("Calibrating a typical zenith field (brightest source ~2 Jy apparent) with the same 5-source sky model; "
             "true gains = 1, perfectly redundant 528-dish grid", x=0.08, ha="left", y=1.02, fontsize=11)
fig.savefig("fig4_methods.png"); plt.close(fig)
