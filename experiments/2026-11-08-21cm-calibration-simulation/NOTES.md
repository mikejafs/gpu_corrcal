# Why calibration matters for CHORD 21 cm science: a minimal simulation

Run order: `python sim_sky.py` (30 s) → `python run_sweep.py` (40 s) → `python run_methods.py 5 1000 n5_t1000` and
`python run_methods.py 5 1 n5_t1` with `NX=22 NY=24` (≈90 s each) → `python make_figs.py`.
Dependencies: numpy, scipy, matplotlib, colossus.

## 1. What is being measured

The 21 cm brightness-temperature fluctuation field δT_b(**x**) is a biased tracer of matter,
δT_b = T̄_b b_HI δ_m in linear theory, so its power spectrum is

P_21(k, μ) = T̄_b² b_HI² (1 + βμ²)² P_m(k),  β = f/b_HI,  μ = k_∥/|k|.

The (1 + βμ²)² factor is the Kaiser redshift-space distortion. At z = 1.49 (540–600 MHz) the simulation uses
T̄_b = 0.15 mK (Ω_HI = 4.8×10⁻⁴), b_HI = 1.6 (β = 0.58), and the Planck18 linear P_m from Eisenstein & Hu (1998),
which contains the BAO.

An interferometer measures this field in two different ways along two different axes:

- **Transverse (k_⊥)**: a baseline **b** at frequency ν samples the angular Fourier mode **u** = **b**ν/c, which is the
  comoving transverse wavenumber k_⊥ = 2π|**u**|/X, with X = χ(z) = 4462 Mpc.
- **Line of sight (k_∥)**: frequency maps to comoving distance through the 21 cm line, dχ/dν = Y = 8.26 Mpc/MHz. The Fourier
  transform of a visibility over frequency (the delay transform, τ conjugate to ν) samples k_∥ = 2πτ/Y.

So each (baseline, delay) cell is a measurement of P_21 at (k_⊥, k_∥). The cylindrical power spectrum P(k_⊥, k_∥) is
the natural data product because the instrument's systematics are organised by those two axes, not by |k|.

**The 1D spectrum is an average, not a slice.** Linear-theory P_21 depends on |k| (plus the μ dependence from RSD), so
the BAO appear in the cylindrical plane as **rings of constant |k|** (Fig. 1b). The 1D P(k) is obtained by averaging
the cylindrical cells over shells |k| = const (with the Legendre monopole if one wants the RSD-averaged amplitude,
1 + 2β/3 + β²/5). A horizontal or vertical slice through the plane crosses the rings at a different rate and mixes
μ values, so it is not P(k). Averaging over shells is what lets one throw away the wedge cells (below) and still
estimate P(k) from the remaining cells on each shell.

The BAO are a ±5% modulation of P_21 at k ≈ 0.05–0.3 Mpc⁻¹ (Fig. 1b, inset of 1c). Measuring them requires the
excess power from systematics in the cells used to be well below ~5% of P_21 at those k.

**Check that the simulated signal is the 21 cm signal.** The 21 cm cube is a Gaussian random field drawn with
P_21(k, μ) on a 640×640×128 grid (4.2 Mpc transverse, 3.9 Mpc line-of-sight cells); the box power recovers the input
to 1% at k = 0.1 and 0.2 Mpc⁻¹. Passed through the beam and the array and averaged over shells, the simulated
visibilities reproduce the theory curve to within cosmic variance (ratios 0.93–1.03 above k = 0.1 Mpc⁻¹; Fig. 1c).

## 2. The simulation

- **Array**: a perfectly redundant 22 × 24 grid with CHORD spacings (6.3 m E-W, 8.5 m N-S), 6 m dishes, zenith
  pointing. 528 dishes, 139,128 baselines, 1,010 redundant groups. (Your surveyed-CSV layout has 512 dishes with 16
  empty sites; the grid version is used here so the method comparison stays exactly redundant.)
- **Beam**: chromatic Airy power pattern A(θ, ν) = [2J₁(x)/x]², x = πDν sinθ/c.
- **Sky** (flat-sky patch of 0.6 × 0.6 rad around zenith, which keeps the main lobe and the first few sidelobes):
  - Diffuse synchrotron: Gaussian field with C_ℓ = 700 mK² (1000/ℓ)^2.4 (ν/130 MHz)^(−2×2.8) (Santos et al. 2005),
    spectral index 2.8 with 0.1 rms spatial scatter. 0.7 K rms at 570 MHz.
  - Point sources: N(>S) = 1400 (S/1 Jy)^(−1.5) sr⁻¹ down to 20 mJy, spectral index −0.8 ± 0.2. In this realisation the
    brightest sources have 2.2 and 2.1 Jy apparent (beam-weighted) flux, which is typical for a zenith field at DRAO
    that does not contain a 3C-class source.
  - 21 cm: the cube above.
- **Visibilities**: V(**b**, ν) = Σ_p A(θ_p, ν) T(θ_p, ν) exp(−2πi **b**·θ_p ν/c) ΔΩ. Diffuse emission, faint sources and the
  21 cm field go through a 2D FFT per channel with cubic interpolation to **u** = **b**ν/c (2×10⁻⁴ relative error against
  a direct sum); the 300 brightest sources are a direct sum, exact. On a redundant array with identical beams, only the
  1,010 unique baselines need simulating.
- **Thermal noise**: T_sys = 30 K, two independent halves of 1000 h each; the power spectrum is the cross-power of the
  halves, so noise adds variance but no bias.
- **Power spectrum**: each baseline's data is averaged coherently within its redundant group, delay-transformed with a
  Blackman–Harris taper over the 60 MHz band (128 × 0.47 MHz), and normalised as P = |Ṽ|² X²Y / (Ω_pp B_eff).

**The wedge.** A source at angle θ from zenith produces a delay τ = |**b**| sinθ / c on baseline **b**. Spectrally smooth
emission therefore lands at k_∥ ≤ (X/(Yν)) k_⊥ sinθ, below the horizon line k_∥ = 0.95 k_⊥ (dashed in Figs. 2–3).
Above it is the window, where in Fig. 2a the foreground power falls 2–5 orders of magnitude below P_21.

## 3. Results

**Fig. 2: what each kind of gain error does.** Colour is log₁₀(measured P / expected P_21). Grey means the cell
measures the 21 cm signal; orange means systematics dominate.

- (a) Foregrounds through a perfect instrument: 10⁵–10⁹ × P_21 inside the wedge, ≪ P_21 in the window.
- (b) Perfect calibration: the whole window is grey. This is the existence proof that the measurement works.
- (c) No calibration (per-dish bandpass shape at the 10% level, ±2 ns cable-delay mismatch, random per-dish phase,
  2% cable reflections at 150–250 ns): the redundant group averages decohere. Both the foregrounds and the signal are
  scrambled, and foreground power is thrown to k_∥ ≈ 0.2 Mpc⁻¹ (the reflection delays) across all k_⊥.
- (d) A residual of 10⁻³ per channel, independent for each dish: the window is filled to 1–100 × P_21.
- (e) A residual of 10⁻⁴ per channel, common to all dishes: comparable damage from an error 10× smaller.
- (f) A residual 200 ns reflection at 10⁻³, common to all dishes: a ghost copy of the wedge at k_∥ = 2π·200 ns / Y = 0.15
  Mpc⁻¹, 10³ × P_21 (Fig. 3a).

**The mechanism.** Calibrated data are V_cal,ij(ν) = h_i(ν) h_j*(ν) V_ij(ν), where h = g_true/ĝ is the residual gain.
Multiplication in frequency is convolution in delay: Ṽ_cal = (h_i h_j*)~ ∗ Ṽ. Any spectral structure in h at delay τ
copies the foreground power at τ ≈ 0, which is 10⁵–10⁹ × P_21, out to τ. Smooth residuals stay in the wedge (a
smooth 10⁻² common residual changes nothing in the window); unsmooth residuals do not.

**Fig. 3b: the requirement.** Median |excess| / P_21 over the window cells (cells where the perfect-instrument
foregrounds are < 10% of P_21, k_∥ < 0.6 Mpc⁻¹):

| rms residual per channel | 10⁻² | 10⁻³ | 10⁻⁴ | 10⁻⁵ | 10⁻⁶ |
|---|---|---|---|---|---|
| independent per dish | 150 | 1.4 | 0.06 | 0.05 | 0.06 |
| common to all dishes | 1.3×10⁴ | 410 | 2.2 | 0.08 | 0.05 |

(The 0.05 floor is the 1000 h noise.) For a 528-dish array, channel-to-channel residuals must be below ~3×10⁻⁴ if
they are independent between dishes and below ~10⁻⁵ if they are common to all dishes. The factor ~30 between the two
curves is the redundant averaging: a redundant group with N_g baselines averages independent per-dish errors down
by ~√N_g, but an error common to every dish is identical on every baseline and does not average. Errors in the
redundant degeneracies (overall amplitude, array-wide phase tilt) are common errors by construction, which is why
the absolute calibration step matters as much as the relative one.

## 4. Calibration methods (Fig. 4)

Set-up: true gains = 1, so any departure of ĝ from 1 is calibration error. Each frequency channel is solved
independently, as in standard practice. All three methods receive the same sky model: the 5 brightest (apparent)
sources, with exact positions, fluxes and spectra. Everything else in the sky (diffuse emission, the other 177,578
sources) is unmodelled.

- **Sky-based**: least squares Σ|V_ij − g_i g_j* M_ij|², solved with StEFCal.
- **Redundant + abscal**: alternating least squares for gains and per-group visibilities, then the four redundant
  degeneracies (overall amplitude, 2D phase tilt; overall phase is unobservable) fit by least squares against the
  same 5-source model, Σ_b |V_b − (1+2a) e^{−iΦ·b} M_b|².
- **Covariance (CorrCal-style)**: the likelihood with mean G M (the 5 sources) and covariance N + G ΔΔᴴ Gᴴ, where Δ has
  one column per redundant group carrying the variance s_g of the unmodelled sky (a power law in |**b**| fitted to the
  band-averaged unmodelled power). On a perfectly redundant array the relative gains come out identical to redundant
  calibration, and the likelihood restricted to the degenerate parameters reduces exactly to
  Σ_g |y_g − e^{2a − iΦ·b_g} M_g|² / (s_g + N/n_g), where y_g is the redundant-group visibility. (Checked: this reduced
  form and a direct optimisation of the full block-diagonal likelihood agree to 5 digits.)

  This shows what the covariance buys on a redundant array. Abscal weights each redundant group by its number of
  baselines n_g, which treats the unmodelled sky as independent noise on every baseline and puts most weight on the
  shortest baselines, where unmodelled diffuse emission is brightest. The covariance model counts each group once,
  weighted by the inverse variance of the sky it does not model.

  Two differences from production CorrCal: the bright sources enter as a known mean rather than as columns of Σ with
  a separate flux normalisation step, and the relative gains are not re-fit jointly with the degeneracies (on an
  exactly redundant array this changes nothing at first order).

**Results with 1000 h of calibration data (sky-model limit)**, full array:

- rms |ĝ − 1|: sky-based 4.8%, redundant + abscal 2.9%, covariance 1.6%.
- Phase tilt (Fig. 4a): the covariance estimator is 2–5× more accurate over 545–585 MHz (e.g. 0.3 vs 0.9 mrad/m
  at 570 MHz; over 220 m baselines, 0.07 vs 0.2 rad), and somewhat worse above 590 MHz. It is better on average, not
  in every channel.
- Overall amplitude (Fig. 4b): all three are wrong by ~1%. Five 2 Jy sources do not set the flux scale better than that
  when the unmodelled sky is comparable in power, whatever the weighting.
- These sky-model-induced errors are smooth in frequency (their delay power is concentrated below ~100 ns), because
  they inherit the chromaticity of the unmodelled sky. They stay in the wedge: median window excess ≤ 0.03 × P_21 for
  all three methods.

**Results with 1 h of calibration data** (Fig. 4c): noise in the per-channel solutions is white in frequency. The
noise-induced per-dish residual is 5×10⁻⁴ (identical for redundant and covariance, 8×10⁻⁴ for sky-based) plus a
common amplitude jitter of ~5×10⁻⁵. Solved independently per channel, all three methods contaminate the window
(median excess 0.8, 0.6 and 2.7 × P_21). The covariance estimator is worst here: by down-weighting the short, high-SNR
baselines it lowers the smooth sky-induced tilt error but raises the white noise-induced tilt error from 4×10⁻⁷ to
7×10⁻⁷ rad/m, which is a common-mode error. Fitting each dish's gain with a 4th-order polynomial across the band
removes the white component and brings all three to ≤ 0.03 × P_21.

## 5. What to say, and what not to claim

1. **Calibration is the measurement.** Foregrounds are 10⁵–10⁹ × P_21 inside the wedge. Gains with channel-to-channel
   structure above ~10⁻⁴ (independent) or ~10⁻⁵ (common) move them into the window and bury the 21 cm signal, and the
   BAO are a 5% feature of that signal.
2. **What matters is the spectral structure of the residual, not its size.** A 1% smooth error is harmless; a 10⁻⁴
   white error is not. Per-channel independent calibration puts noise directly into the worst place. This is the
   case for the bandpass work: a solution that is constrained jointly across frequency.
3. **Why a redundancy-plus-sky-model approach.** A typical CHORD zenith field has no dominant calibrator: the brightest
   sources are ~2 Jy apparent, and the modelled flux is smaller than the unmodelled sky on every baseline length.
   Sky-based calibration alone is biased at the 5–25% level (full array / 8×8 sub-array). Redundancy gives the
   relative gains to the noise limit without any sky model, leaving only the degeneracies to the sky model.
   CorrCal does both inside one likelihood and weights the sky-model information by the variance of what is not
   modelled, which in this simulation fixes the phase tilt 2–5× better than abscal over most of the band.
4. **Do not claim** from this simulation that CorrCal yields a cleaner power spectrum than redundant calibration on a
   perfectly redundant array. It does not here: the window contamination is set by solution noise and by how the
   solutions are smoothed across frequency, not by the method. CorrCal's distinctive advantage in Pascua et al. is
   for arrays that are only quasi-redundant (dish position errors, beam variations), where redundant calibration's
   assumption fails and the extra covariance terms absorb it. That case is not simulated here; it is the next step
   (per-baseline visibilities with position jitter, which this code supports with a direct per-baseline simulation).

## 6. Caveats

- Flat-sky patch of ±0.3 rad: emission near the horizon, which produces the "pitchfork" at the wedge edge, is
  missing, so the wedge here ends below the horizon line (Fig. 2a). The real wedge is wider.
- One sky realisation, a single snapshot (no drift scan, no time averaging, no LST variation).
- Identical, perfectly known beams; no polarisation; no mutual coupling; no RFI flagging.
- Linear-theory 21 cm signal with constant T̄_b and b_HI across the band (no light-cone evolution).
- The 1000 h noise level is an illustrative "deep integration" chosen so that the perfect-calibration case is
  signal-dominated; it is not a CHORD sensitivity forecast.

## 7. Sky and catalogue notes for DRAO

DRAO is at latitude +49.3°, so zenith drift scans cover declination ~+43° to +55° within the 6 m dish main beam at
these frequencies (FWHM ≈ 6°). GLEAM covers only declinations south of +30° and does not reach CHORD's zenith strip.
Northern catalogues that do: NVSS (1.4 GHz, δ > −40°), WENSS (325 MHz, δ > +30°), LoTSS (144 MHz) and TGSS (150 MHz),
with spectral indices from pairs of them to extrapolate into 300–1500 MHz. Cas A (δ ≈ +58.8°) and Cyg A (δ ≈ +40.7°)
transit ~9° from zenith, outside the main beam but in the first sidelobe region at ~600 MHz.
