# Validating optiTMM

This document describes how optiTMM's physics is tested, what each test proves, and what the tests found. It is the basis for the "Validation" chapter of the package documentation.

All figures come from `docs/scripts/make_validation_figures.py`. It uses the same reference formulas as the tests. In every figure, **lines are independent closed-form results and markers are optiTMM**.

```bash
uv run pytest                       # everything, including slow tests (~5 min)
```

```bash
uv run pytest -m "not slow"         # quick run (~1 min)
```

```bash
uv run python docs/scripts/make_validation_figures.py
```

## 1. Three kinds of reference

A transfer-matrix code can be wrong in ways that are not obvious from its output: a sign convention, a branch of a square root, a normalisation of power in an absorbing medium. The tests compare optiTMM against three kinds of reference, because each catches errors the others miss:

| Reference | Catches | Blind spot | Where |
|---|---|---|---|
| **Another code** (Byrnes' `tmm`) | porting and algebra errors, on random stacks | errors both codes share (conventions, method limits) | `tests/test_core.py`, `tests/test_reference_values.py` |
| **Closed-form optics** (textbook formulas, written out independently in `tests/analytic.py`, which never imports optiTMM) | shared conventions, wrong physics | only simple structures have closed forms | `tests/test_physics.py` §1–2, §8 |
| **Exact rules** every passive, linear, reciprocal stack obeys (conservation, reciprocity, invariances, passivity) | errors in any structure, including random ones | a wrong answer that happens to obey the rules | `tests/test_physics.py` §3–7 |

Pinned values for real devices guard against silent drift (`tests/test_reference_values.py`). A calibration test checks that the inversion's error bars are honest (`tests/test_inversion.py`).

## 2. Closed-form optics

### 2.1 Single interface: Fresnel, Brewster, total internal reflection

A layer made of the exit material is just more exit medium, so the stack reduces to one interface. Its R and T must equal the Fresnel equations [Born & Wolf §1.5]. The interfaces tested are dielectric/dielectric in both directions, air/silicon, air/silver-like metal (n = 0.05 + 4i) and a lossy semiconductor, each at 12 angles from 0° to 89° (`test_single_interface_matches_fresnel`, agreement 1e-13).

Special cases:
- **Brewster angle**, arctan(n₂/n₁): R_p < 1e-28 while R_s stays finite.
- **Normal incidence:** s = p, and unpolarized is the mean of s and p.
- **Grazing incidence** (89.999°): R > 0.999.

![Fresnel reflectance](figures/validation/fresnel.png)

**Total internal reflection.** Beyond the critical angle into air, a lossless stack must give R = 1 and T = A = 0. This holds even when some films are themselves evanescent (n = 1.3 < n_glass sin θ), and with an incoherent layer in the stack (`test_total_internal_reflection`).

**Attenuated total reflection (ATR).** An absorbing film under TIR absorbs part of the evanescent field, so R + A = 1 with A > 0. Here R, A and the field |E|² inside the films are also compared point by point with `tmm` (`test_attenuated_total_reflection_matches_byrnes_including_fields`). That compares the evanescent code path, which the older cross-code tests never exercised.

### 2.2 Frustrated total internal reflection (optical tunnelling)

Glass | air gap | glass beyond the critical angle transmits through the gap by tunnelling. For s-polarization:

T = 1 / (1 + ((k_z² + κ²) / (2 k_z κ))² sinh²(κ d))

with k_z = k₀ n₁ cos θ and κ = k₀ √(n₁² sin²θ − n₂²) [Zhu et al. 1986]. optiTMM matches this to 1e-10 relative, down to T ≈ 1e-12 (`test_frustrated_total_internal_reflection`).

An **incoherent** gap cannot tunnel, because tunnelling is an interference effect. optiTMM gives R = 1, T = 0 for it (`test_incoherent_evanescent_layer_blocks_light`).

![FTIR](figures/validation/ftir.png)

### 2.3 Thin films: Airy formula, Fabry–Pérot, anti-reflection coating

- **Single film:** compared with the Airy summation r = (r₀₁ + r₁₂ e^{2iδ}) / (1 + r₀₁ r₁₂ e^{2iδ}) [Born & Wolf §1.6]. Covered: propagating, evanescent, absorbing and metallic films, s and p, at 0°, 29° and 69°, all to 1e-13 (`test_single_film_matches_airy_formula`).
- **Lossless slab in air:** T = 1 / (1 + F sin² δ) with F = 4R/(1 − R)², the Fabry–Pérot formula [Born & Wolf §7.6] (`test_fabry_perot_transmission`).
- **Quarter-wave anti-reflection coating:** n₁ = √(n₀ n_s), d = λ₀ / (4 n₁) gives R < 1e-28 at λ₀, and less than the bare substrate's R elsewhere [Macleod ch. 4] (`test_quarter_wave_antireflection_coating`).

### 2.4 Bragg mirror and Bloch's theorem

For a quarter-wave stack n₀ | (HL)^N | n_s, the peak reflectance follows from the optical admittance Y = n_s (n_H/n_L)^{2N}: R = ((n₀ − Y)/(n₀ + Y))² [Macleod]. optiTMM matches it to 1e-12.

The stop band is checked two independent ways:
1. **Bloch's theorem** for the infinite periodic stack: light cannot propagate where |Tr M / 2| > 1, M being one period's characteristic matrix [Yeh ch. 6].
2. **The closed-form edges** λ₀ / (1 ± Δg), with Δg = (2/π) arcsin((n_H − n_L)/(n_H + n_L)).

The two agree, and a 25-period stack computed by optiTMM reflects > 99.9% inside the band (`test_bragg_mirror_peak_and_stop_band`).

![Bragg mirror](figures/validation/bragg.png)

### 2.5 Thick incoherent slab

A 1 mm slab with k = 2e-5 has αd ≈ 0.4–0.6. Summing its multiply reflected intensities in closed form gives T = (1 − R)² x / (1 − R² x²), with x = e^{−αd}. optiTMM's incoherent R, T and A match to 1e-9 (`test_thick_incoherent_slab_matches_beer_lambert_series`).

## 3. Exact rules

| Rule | Test | Agreement |
|---|---|---|
| **Reciprocity:** T is the same from both sides (at the Snell-conjugate angle) for any absorbing stack, coherent or with an incoherent layer; R is not, once something absorbs [Potton 2004] | `test_transmission_reciprocity` | 1e-14 |
| A **zero-thickness** layer (even a metal) changes nothing | `test_zero_thickness_layer_is_invisible` | 1e-14 |
| **Splitting** a layer in two changes nothing: R, T, the summed A and the absorption profile | `test_splitting_a_layer_changes_nothing` | 1e-14 (profile 1e-11) |
| A layer with the **incident medium's index** is invisible | `test_index_matched_layer_is_invisible` | 1e-14 |
| Thickening a lossless layer by **λ / (n cos θ)** (a 2π phase) changes nothing | `test_adding_one_optical_wavelength_changes_nothing` | 1e-12 |
| **Energy:** R + T + ΣA = 1 | `test_energy_conservation` (test_core) and every random-stack test | 1e-12 |

## 4. The coherent → incoherent limit

An incoherent layer is one whose round-trip phase is random: thickness variation over the light spot, or a source bandwidth wider than the layer's free spectral range. The intensity method of Byrnes and Katsidis & Siapkas [Byrnes 2016; Katsidis & Siapkas 2002] used by optiTMM (and `tmm`) must therefore equal the coherent result **averaged over that phase**.

`test_incoherent_layer_is_the_phase_average_of_coherent` scans the slab thickness over one phase period (256 points) and averages the coherent R, T and A of every layer:
- **Lossless slab:** agreement to 1e-12.
- **Absorbing slab:** a thickness scan also changes e^{−αd} by a factor α × period. That bias is a property of the check, not of optiTMM. At fixed αd = 1 the residual falls from 1e-4 (5 µm slab) to 1e-7 (5 mm slab) as the bias shrinks (right panel), so the test uses a 5 mm slab with tolerance 1e-6.

![Coherent and incoherent](figures/validation/coherent_incoherent.png)

### 4.1 Incoherent layers below 1 µm are solved coherently

The intensity method is exact for lossless incoherent layers. For absorbing ones it is an approximation, and for **thin absorbing layers it breaks down**: results can be far outside [0, 1].

The figure shows R for a stack with an absorbing layer (n = 0.15 + 0.35i) treated incoherently, against its thickness. Up to ~100 nm the result is unphysical, with a pole near 5.5 nm where R runs from −1351 to well above 1. Byrnes' `tmm.inc_tmm` gives the same numbers to 1e-10, so this is the method's limit, not a porting error. It is also not physical to call such a layer incoherent: incoherence needs a thickness well above the coherence length of the light (around 1 µm for sunlight).

Random tests (2000 stacks per case, 0.1 nm–10 µm layers, all angles) found:
- Non-physical results from about half of the absorbing incoherent layers thinner than 30 nm.
- None from 80,000 random incoherent layers between 1 and 3 µm with n ≥ 1 and k up to 2.
- None at ≥ 3 µm, any index.
- Small, rare violations (0.1% of cases, up to 0.34 in A) only for exotic layers 1–3 µm thick with n < 1 and almost no loss.

**Rule (since this review):** a layer thinner than 1 µm (`optitmm.stack.MIN_INCOHERENT_THICKNESS`) is always solved coherently, even if marked incoherent. A `UserWarning` says so when the stack is built. The rule is applied per thickness in `Run.solve(thicknesses=...)` and in thickness sweeps, where a sweep through 1 µm is split into a coherent part and an incoherent part. As a backstop, `Run` emits an `IncoherentApproximationWarning` if an incoherent result still leaves [0, 1]. The low-level `core.solve_arrays` applies the flags exactly as given.

Tests: `test_thin_incoherent_layer_breaks_the_approximation_and_is_solved_coherently`, `test_thickness_override_and_sweep_apply_the_1um_rule`, `test_non_passive_incoherent_result_warns`.

![Incoherent breakdown](figures/validation/incoherent_breakdown.png)

## 5. Fields and absorption profiles

- **Field continuity:** for s-polarization |E|² = |E_y|² is the tangential field, so it must be continuous across every interface. In a lossless exit medium it must also equal |t|² = T · Re(n₀ cos θ₀) / Re(n_out cos θ_out) (`test_tangential_field_is_continuous_and_matches_exit_field`, 1e-11). For p-polarization, |E|² includes the normal component E_z, which jumps because ε E_z is continuous; the figure shows both.
- **Profile integrals:** the analytic absorption profile, integrated over each layer by adaptive quadrature, equals the layer absorptance from optiTMM's closed-form integrals. This holds for s and p, coherent and incoherent, to 1e-8 (`test_absorption_profile_integrates_to_layer_absorptance`). It checks that G(x) and Jsc can never disagree.
- **Photon balance:** the incident photon current splits exactly into reflected, transmitted and per-layer absorbed currents (`test_photon_balance_of_currents`, 1e-12).

![Fields](figures/validation/fields.png)

## 6. Passivity on random stacks

`test_random_stacks_are_passive` solves 2000 random stacks in one vmapped call:
- 5 layers each, 30% metals (k up to 5)
- thicknesses from 0.1 nm to 10 µm
- angles from 0° to 89°, which covers total internal reflection
- random incident and exit media
- run once all coherent, and once with two incoherent layers ≥ 3 µm

Every R, T and per-layer A must be finite, lie in [0, 1] (A ≥ 0) and sum to 1 within 1e-11. This is property-based testing in the sense of Hypothesis [MacIver et al. 2019], with a fixed seed so failures are reproducible.

## 7. Differentiability and precision

- **Second-order gradients** (slow): `jax.test_util.check_grads` compares first and second derivatives, in forward and reverse mode, with finite differences. It covers thickness, n, k and angle, through a stack with an incoherent layer (`test_second_order_gradients_forward_and_reverse`).
- **At k = 0:** lossless layers sit on the boundary of the usual fit bounds. The gradient there is finite and equals the one-sided derivative from k > 0 (`test_gradient_at_zero_extinction_matches_finite_differences`). A central difference is not valid there: k < 0 is a gain medium, where the decaying-wave branch of n cos θ flips by design.
- **Near the critical angle:** dR/dθ diverges like 1/√(θ − θ_c), so the gradient is NaN exactly at θ_c, where the true derivative is infinite. 1e-4 rad either side, it matches finite differences (`test_angle_gradient_near_critical_angle`).
- **jit and vmap** give the same results as eager execution (`test_jit_and_vmap_agree_with_eager`).
- **float32:** on a glass | TCO | absorber | metal device at 30°, float32 differs from float64 by less than 1e-4 in R and A, and by less than 1e-4 relative in Jsc (`test_float32_error_budget`).

## 8. Dispersion models

The Tauc–Lorentz [Jellison & Modine 1996], Cody–Lorentz [Ferlauto et al. 2002] and Gaussian oscillators define ε₂, and optiTMM computes ε₁ with a piecewise-linear Kramers–Kronig matrix. The test checks both independently:
- ε₂ equals the formula in the original paper, rewritten in NumPy in `tests/analytic.py` (1e-10).
- ε₁ equals an adaptive-quadrature KK transform of ε₂ [Lucarini et al. 2005], with the principal value done by QUADPACK's Cauchy rule (5e-4, the expected accuracy of the 5 meV model grid).

That is `test_oscillator_eps2_matches_paper_and_eps1_is_kramers_kronig`. In addition:
- The Gaussian ε₁ also matches its Dawson-function closed form, (2A/√π)[D((E + E₀)/σ) − D((E − E₀)/σ)] (`test_gaussian_eps1_matches_dawson_closed_form`).
- The analytic Lorentz and Drude terms are KK pairs (`test_lorentz_and_drude_are_kramers_kronig_pairs`).

![Kramers-Kronig](figures/validation/kk.png)

## 9. Devices: cross-code and pinned values

`tests/test_reference_values.py`:
- **OPV cross-code check:** the glass | ITO | PEDOT | P3HT:PCBM | Ca | Al cell [Burkhard et al. 2010; Pettersson et al. 1999] is recomputed with `tmm.inc_tmm` from the same SIMsalabim n,k tables. The active layer's absorptance and Jsc agree to 1e-9.
- **Pinned values** to 1e-9 relative (drift guards):
  - that OPV cell: Jsc_max 13.94 mA/cm², parasitic 5.00 mA/cm², G(x) at four depths
  - a p-i-n MAPI cell at 30°, unpolarized: 21.30 mA/cm²
  - notebook 05's SiNx-coated 180 µm c-Si wafer: 36.89 mA/cm²

If a change is meant to move these, recompute the value, check it, update the pin and say so in the commit message.

## 10. Inversion

- **Round trip** (slow): synthetic R, T from known n,k and thicknesses are inverted back (`test_roundtrip_recovers_nk_and_thickness`).
- **Uncertainty calibration** (slow): 30 noisy copies of the same data are refitted. If the stage-1 standard errors are honest, z = (estimate − truth) / σ has unit spread, and the 1σ interval covers the truth about 68% of the time. This is simulation-based calibration [Talts et al. 2018]. Measured over the 4 free parameters: z spread 0.93–1.04, coverage 68–78% (`test_reported_uncertainties_are_calibrated`).

## 11. What this review found and changed

1. **Bug, fixed: NaN under total internal reflection.** Each coherent group is also solved from its far side. When that side is an evanescent medium (glass → air beyond 41.8°), its power normalisation is zero, and 0 × ∞ turned every absorption and field value into NaN. R and T were still right. An incoherent layer beyond its critical angle made everything NaN. The fix uses gradient-safe division that returns 0 where no power can flow (`core._safe_div`). No earlier test reached this path, because all of them illuminated from air.
2. **Method limit, now guarded: thin absorbing incoherent layers** (§4.1). These are now solved coherently below 1 µm, with a warning as a backstop.
3. **Confirmed correct:**
   - the analytic oscillators' KK consistency
   - transmission reciprocity with absorbing and incoherent layers
   - that the incoherent method is the exact phase average for lossless layers
   - gradients to second order

## 12. Not covered (yet)

- **Textured interfaces** and partially coherent layers (only fully coherent or fully incoherent).
- **Gain media** (k < 0) are not supported.
- **Absorbing incident medium:** `Run` rejects it, because R and T are not uniquely defined there.
- **The closed-form Tauc–Lorentz ε₁** [Jellison & Modine eq. 5] is not compared directly; the numerical-KK check covers it to 5e-4.
- **Other codes:** comparisons with tmm_fast, tmmax and the Stanford MATLAB code, and with experimental benchmarks, are left to the documentation phase.

## References

- M. Born, E. Wolf, *Principles of Optics*, 7th ed., Cambridge University Press (1999): §1.5 Fresnel equations, §1.6 stratified media, §7.6 Fabry–Pérot.
- H. A. Macleod, *Thin-Film Optical Filters*, 4th ed., CRC Press (2010): admittance, quarter-wave stacks.
- P. Yeh, *Optical Waves in Layered Media*, Wiley (1988): periodic media and Bloch waves.
- S. J. Byrnes, "Multilayer optical calculations", arXiv:1603.02720 (2016).
- C. C. Katsidis, D. I. Siapkas, "General transfer-matrix method for optical multilayer systems with coherent, partially coherent, and incoherent interference", *Appl. Opt.* **41**, 3978 (2002).
- E. Centurioni, "Generalized matrix method for calculation of internal light energy flux in mixed coherent and incoherent multilayers", *Appl. Opt.* **44**, 7532 (2005).
- M. C. Troparevsky, A. S. Sabau, A. R. Lupini, Z. Zhang, "Transfer-matrix formalism for the calculation of optical response in multilayer systems: from coherent to incoherent interference", *Opt. Express* **18**, 24715 (2010).
- R. J. Potton, "Reciprocity in optics", *Rep. Prog. Phys.* **67**, 717 (2004).
- S. Zhu, A. W. Yu, D. Hawley, R. Roy, "Frustrated total internal reflection: a demonstration and review", *Am. J. Phys.* **54**, 601 (1986).
- G. E. Jellison, F. A. Modine, "Parameterization of the optical functions of amorphous materials in the interband region", *Appl. Phys. Lett.* **69**, 371 (1996); erratum **69**, 2137 (1996).
- A. S. Ferlauto et al., "Analytical model for the optical functions of amorphous semiconductors from the near-infrared to ultraviolet", *J. Appl. Phys.* **92**, 2424 (2002).
- H. Fujiwara, *Spectroscopic Ellipsometry: Principles and Applications*, Wiley (2007).
- V. Lucarini, J. J. Saarinen, K.-E. Peiponen, E. M. Vartiainen, *Kramers–Kronig Relations in Optical Materials Research*, Springer (2005).
- L. A. A. Pettersson, L. S. Roman, O. Inganäs, "Modeling photocurrent action spectra of photovoltaic devices based on organic thin films", *J. Appl. Phys.* **86**, 487 (1999).
- G. F. Burkhard, E. T. Hoke, M. D. McGehee, "Accounting for interference, scattering, and electrode absorption to make accurate internal quantum efficiency measurements in organic and other thin solar cells", *Adv. Mater.* **22**, 3293 (2010).
- S. Talts, M. Betancourt, D. Simpson, A. Vehtari, A. Gelman, "Validating Bayesian inference algorithms with simulation-based calibration", arXiv:1804.06788 (2018).
- D. R. MacIver, Z. Hatfield-Dodds et al., "Hypothesis: a new approach to property-based testing", *J. Open Source Softw.* **4**, 1891 (2019).
- M. N. Polyanskiy, "Refractiveindex.info database of optical constants", *Sci. Data* **11**, 94 (2024).
