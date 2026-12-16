# optiTMM design specification

Status: agreed design, December 2026. Vocabulary follows [`CONTEXT.md`](../CONTEXT.md); decisions with real trade-offs are recorded in [`docs/adr/`](adr/).

optiTMM is a JAX transfer-matrix optics package for thin-film and wafer solar cells (OPV, perovskite, Si, tandems). It has two parts:

1. **Forward solve**: reflectance, transmittance, layer absorptance, generation rate G(x), Jsc_max, AVT and LUE of a known stack.
2. **Inversion**: recovering a material's n,k (primary goal) and optionally film thicknesses from measured R/T spectra, NKFinder-style but gradient-based and Kramers–Kronig-consistent.

It will replace the NumPy transfer-matrix model behind optimPV's `TransferMatrixAgent`, and it feeds a new `NKFinderAgent` in optimPV (ADR 0002).

## 1. Scope

| In scope (v1) | Deferred (room left in the design) |
|---|---|
| Flat interfaces | Texture, Lambertian light trapping, roughness/EMA layers |
| Coherent and incoherent layers, any position | Partial coherence (phase averaging) |
| Any angle, s / p / unpolarized | Angular averaging (cone, diffuse) |
| Front or back illumination | Simultaneous bifacial illumination |
| Tabulated materials and dispersion models | refractiveindex.info import, PSEMI |
| R and T measured spectra for inversion | Ellipsometry (Ψ, Δ), Student-t likelihood, slit-function convolution |

## 2. Units and file formats (ADR 0001)

SI everywhere: wavelengths, thicknesses and positions in m; G in m⁻³ s⁻¹; current density in A m⁻²; spectral irradiance in W m⁻² m⁻¹. Angles are the one exception: they are given in degrees and the keyword always says so (`angle_deg`).

All text files are SIMsalabim-style: whitespace-separated columns with one header line.

| File | Header | Notes |
|---|---|---|
| `nk_<name>.txt` | `lambda n k` | Tabulated material |
| Illumination spectrum, e.g. `AM15G.txt` | `lambda I` | I in W m⁻² m⁻¹ |
| Photopic response | `lambda photopic` | For AVT and LUE (same format as optimPV) |
| Generation profile (output) | `x G_ehp` | Readable by SIMsalabim as `genProfile` |
| Measured spectrum (inversion) | `lambda R` or `lambda T` | Fractions 0–1; `scale: percent` accepted |

## 3. Domain model

```
Run ─┬─ Stack ─┬─ incident medium : Material
     │         ├─ layers : [Layer(material, thickness, coherent=True, name=None)]
     │         └─ exit medium     : Material
     ├─ wavelengths, angle_deg, polarization ('s' | 'p' | 'unpolarized')
     ├─ illumination (spectrum), illumination_side ('front' | 'back')
     ├─ subcells : {name: [layer names]}   (optional)
     ├─ photopic (optional; enables AVT and LUE)
     ├─ sweep (optional): one layer's thickness over a set of values
     └─ output settings (profile points per layer or uniform step, plots)

Material = TabulatedMaterial (nk file) | DispersionModel (sum of terms in ε(E))
```

* A **layer name** defaults to its material name. Duplicates get a suffix (`ITO`, `ITO_2`), so names are unique and subcells and outputs can refer to them.
* Incident and exit media are semi-infinite. The incident medium must be non-absorbing.
* Layer coherence is a static property of the stack (it fixes the compiled program). Thicknesses, n,k and angle are data (they can be batched and differentiated).
* Every `Stack` can be built in Python or loaded from YAML. Loading YAML only builds the same Python objects.

### 3.1 Materials

* **`Air` / `Vacuum`** always mean n = 1. A tabulated air file would only limit the wavelength range.
* **Tabulated material**: `nk_<name>.txt`, searched in the run's `materials_dir`. It is interpolated linearly in wavelength. Asking for a wavelength outside the file's range raises an error, unless the material has `extrapolate: true`, in which case the end values are held constant.
* **Dispersion model**: a sum of terms in ε(E), E = hc/λ in eV. n + ik = √ε, taking the root with k ≥ 0.

| Term | Parameters | KK-consistent | Milestone |
|---|---|---|---|
| `constant` (n, k) | n, k | trivially | forward |
| `eps_inf` | ε∞ | yes | forward |
| `cauchy` | A, B, C (n = A + B/λ² + C/λ⁴, λ in µm) | k = 0 only | forward |
| `sellmeier` | B_i, C_i (λ in µm) | k = 0 only | forward |
| `lorentz` | A, E0, C (eV) | yes | forward |
| `drude` | E_p, Γ (eV) | yes | forward |
| `tauc_lorentz` | A, E0, C, Eg | yes (numerical KK) | done |
| `cody_lorentz` | A, E0, C, Eg, Ep, optional Et, Eu | yes (numerical KK) | done |
| `gaussian` | A, E0, B (FWHM) | yes (numerical KK) | done |

Terms defined only through ε₂ get ε₁ from an exact piecewise-linear KK matrix on a fixed 0.005–80 eV grid (`optitmm.kk`). The matrix is precomputed with NumPy and applied in JAX, so it stays differentiable.

## 4. Forward-solve physics

### 4.1 Angles

The Snell invariant is β = n₀ sin θ₀, which is real because the incident medium is non-absorbing. In each medium, n cos θ = √(n² − β²), taking the branch of a forward-going wave: Im > 0, or Re > 0 when Im ≈ 0. Then k_z = 2π n cos θ / λ.

### 4.2 Coherent group: stable amplitude recursion (ADR 0004)

A coherent group is solved between two semi-infinite media (the neighbouring incoherent media). It uses the Fresnel coefficients r_ab, t_ab (Byrnes' conventions, r_ba = −r_ab) and phase δ_j = k_z,j d_j. Only bounded exponentials e^{+iδ} with Im δ ≥ 0 ever appear, so a 150 µm absorbing layer never overflows:

* Backward pass: Γ_N = r_{N,N+1}, ρ_j = Γ_j e^{2iδ_j}, Γ_{j−1} = (r_{j−1,j} + ρ_j)/(1 + r_{j−1,j} ρ_j). Then r = Γ_0.
* Forward pass: the forward amplitude at the left side of layer j is a_j = t_{j−1,j} a_{j−1} e^{iδ_{j−1}} / (1 + r_{j−1,j} ρ_j), with a_0 e^{iδ_0} ≡ 1. The backward amplitude at the left side is b_j = ρ_j a_j. Then t = a_{N+1}.
* R = |r|². T = |t|² Re(n_out cos θ_out)/Re(n_in cos θ_in) for s. For p, cos is replaced by conj(cos).

### 4.3 Absorption profile (analytic, no grid)

In every layer, the absorbed power per unit length, normalised to incident power, has the closed form

    A(x) = c_f e^{−α x} + c_b e^{−α (d − x)} + Re(c_x e^{i q x}),   α = 2 Im k_z,  q = 2 Re k_z,  0 ≤ x ≤ d.

* **Coherent layers**: the coefficients follow Byrnes' `absorp_analytic_fn` for s and p, written in terms of the stable amplitudes above. c_b refers to the right-hand side of the layer, so no coefficient grows exponentially.
* **Incoherent layers**: Beer–Lambert, with c_f = α F (forward power at the left side), c_b = α B (backward power at the right side), and c_x = 0.
* Integrated layer absorptance comes from the exact integral, using `expm1` and safe limits at α → 0 and q → 0 so gradients stay finite.
* Unpolarized results are the mean of s and p for R, T and every coefficient.

### 4.4 Incoherent stack: stable intensity recursion

The incoherent media m₀ (incident), m₁…m_K (incoherent layers) and m_{K+1} (exit) are separated by interfaces I₀…I_K. Each interface is a coherent group, possibly with zero layers. Each interface has front and back reflectance and transmittance (R_f, T_f, R_b, T_b), obtained by solving the group from both sides. Each incoherent layer has single-pass power transmission P_j = e^{−α_j d_j}, which never needs inverting.

* Backward pass: G_K = R_f(I_K), and G_{j−1} = R_f + T_f T_b P_j² G_j / (1 − R_b P_j² G_j). Then R = G_0.
* Forward pass: F₀ᵉⁿᵈ = 1, F_{j+1} = T_f(I_j) F_jᵉⁿᵈ / (1 − R_b(I_j) P_{j+1}² G_{j+1}), F_jᵉⁿᵈ = P_j F_j. Then T = F_{K+1}.
* A coherent group's absorption profile is F_jᵉⁿᵈ × (profile lit from the left) + B_{j+1}ˡᵉᶠᵗ × (profile lit from the right). The right-lit profile comes from solving the reversed group and mirroring its coefficients (c_f ↔ c_b, c_x → conj(c_x e^{iqd})).

Absorbing incoherent media used as a coherent group's "incident medium" at oblique incidence are an approximation, the same as in Byrnes' `inc_tmm`. For a lossless incoherent layer the recursion is the exact phase average of the coherent result. For thin absorbing layers it can give R < 0 or A < 0 (as `inc_tmm` does), so **layers thinner than 1 µm (`stack.MIN_INCOHERENT_THICKNESS`) are always solved coherently**, even when marked incoherent. This applies per thickness in `solve(thicknesses=...)` and in sweeps. `Run` warns if an incoherent result is still non-passive. See docs/source/validation.md.

### 4.5 Illumination side

`illumination_side: back` solves `stack.reversed()`. It then maps layer order, positions and profile coefficients back, so every output stays in the original front-to-back orientation.

### 4.6 Derived quantities

Photon flux: Φ(λ) = I(λ) λ / (hc). Integrals over wavelength use the trapezoid rule.

* G(x) = ∫ A(x, λ) Φ(λ) dλ, in m⁻³ s⁻¹, assuming one electron–hole pair per absorbed photon.
* Jsc_max (layer) = q ∫ A_layer(λ) Φ(λ) dλ, in A m⁻². Jsc_max (subcell) is the sum over the subcell's layers.
* Parasitic absorption: the photon-weighted absorption in layers that belong to no subcell, reported per wavelength and as a current.
* Current mismatch (≥ 2 subcells): max − min of the subcell Jsc_max.
* AVT = ∫ I V T dλ / ∫ I V dλ, where V is the photopic response. LUE = Jsc_max · AVT, matching optimPV's existing definition, where Jsc_max is the sum over subcells. Without subcells, LUE is not reported (AVT still is).

## 5. JAX architecture

* **Precision**: `jax_enable_x64` is switched on when `optitmm` is imported. `optitmm.use_float32()` opts out for fast sweeps.
* **Pure core**: `solve_arrays(n[L, W], d[L], n_in[W], n_out[W], wavelengths[W], angle_rad, structure, pol)` returns a pytree (`OpticalResult`) of R, T, A[L, W], profile coefficients and incoherent powers. `structure` (which layers are coherent) and `pol` are static. Everything else is traced, so `jax.grad` works with respect to d, n,k (or dispersion-model parameters, through the material layer) and angle.
* **Batching**: the wavelength axis is vectorised inside the core. Several angles at once use `jax.vmap`. **Sweeps** use `jax.vmap` over one layer's thickness, so each one is a single compiled call. Different structures are separate calls.
* No Python control flow depends on traced values. Loops over layers are unrolled at trace time; layer counts are small.

## 6. Python API sketch

```python
import optitmm as ot

stack = ot.Stack(
    incident="Air",
    layers=[ot.Layer("glass", 1e-3, coherent=False), ot.Layer("ITO", 110e-9),
            ot.Layer("PM6Y6", 100e-9), ot.Layer("Ag", 100e-9)],
    exit="Air",
)
run = ot.Run(stack, wavelengths=ot.wavelength_range(300e-9, 1000e-9, 1e-9),
             illumination="AM15G", materials_dir="Data",
             subcells={"bulk": ["PM6Y6"]}, angle_deg=0.0, polarization="unpolarized")
res = run.solve()                      # ot.RunResult
res.R, res.T, res.absorptance["PM6Y6"], res.jsc_max["bulk"]
x, G = res.generation_profile("bulk")  # analytic, evaluated on output grid
sweep = run.sweep("PM6Y6", np.linspace(50e-9, 300e-9, 251))   # one compiled call
run = ot.load_run("device.yaml")        # same objects from YAML
```

## 7. YAML run file (`optitmm run device.yaml [--out DIR] [--plot]`)

```yaml
materials_dir: ../Data            # relative to this file
stack:
  incident: Air
  layers:
    - {material: glass, thickness: 1.0e-3, coherent: false}
    - {material: ITO, thickness: 110e-9}
    - {material: PM6Y6, thickness: 100e-9}
    - {material: {model: [{term: constant, n: 1.5, k: 0.0}]}, thickness: 10e-9, name: spacer}
    - {material: Ag, thickness: 100e-9}
  exit: Air
wavelengths: {start: 300e-9, stop: 1000e-9, step: 1e-9}
illumination: AM15G               # <materials_dir>/AM15G.txt, or a path
illumination_side: front
angle_deg: 0
polarization: unpolarized
photopic: photopic_curve.txt      # optional: enables AVT and LUE
subcells: {bulk: [PM6Y6]}
sweep: {layer: PM6Y6, start: 50e-9, stop: 300e-9, num: 26}   # optional
output: {points_per_layer: 100}   # or {step: 1e-9}
```

Only `stack` is required. Defaults: `materials_dir` is the file's own directory; wavelengths 300–1000 nm in 1 nm steps; illumination `AM15G`; front; 0°; unpolarized; 100 points per layer.

## 8. Output files

| File | Content |
|---|---|
| `RTA.txt` | `lambda R T A_<layer>…` |
| `gen_profile_<subcell>.txt` | `x G_ehp`, with x measured from the start of the subcell. Without subcells, `gen_profile.txt` covers every layer |
| `summary.txt` | Jsc_max per layer and subcell, parasitic Jsc, current mismatch, AVT and LUE when available, as `key value` lines |
| `sweep.txt` | `thickness Jsc_<subcell>…` (when a sweep is defined) |
| `run.yaml` | Copy of the run file, for reproducibility |
| `*.png` | Only with `--plot`: R/T/A and G(x) |

## 9. Inversion (ADR 0002, ADR 0003)

### 9.1 Problem definition

An **inversion problem** contains:

* the unknown material: a dispersion model with starting values, bounds and free/fixed flags
* the samples: each a stack using forward-solve syntax, with `material: unknown` marking the film; thicknesses are fixed (e.g. profilometry) or free with bounds
* the measured spectra of each sample: kind (R or T), angle, polarization, illumination side, noise level σ (fixed, a file column, or free), and baseline correction (`a·X + b`, fixed or free)
* the thickness spread σ_d of each sample, fixed or free (spectra averaged over a Gaussian distribution of thicknesses)
* the transparent range, used by the thickness search
* the KK refinement settings (on/off, smoothness strength)

It exposes pure-JAX functions over one parameter pytree θ:

* `residuals(θ)`: (model − data)/σ, stacked over all spectra
* `log_likelihood(θ)`: Gaussian, with a σ per spectrum
* `log_prior(θ)`: uniform or log-uniform from bounds; a smoothness (GP-like) prior on Δk
* `nk(θ, λ)`: the resulting optical constants

The built-in fitter, optimPV's emcee/BO/pymoo agents and the planned numpyro NUTS backend all consume these same functions.

### 9.2 Stages

0. **Thickness search** (skipped if all thicknesses are fixed): Cauchy n(λ) plus free thicknesses, fitted only over the transparent range. Many starting thicknesses within the bounds are evaluated at once with `vmap`; the best are refined by gradient descent.
1. **Model fit**: the full dispersion model plus free thicknesses, baselines, σ and σ_d, by gradient-based maximum a posteriori fitting (L-BFGS / optax). Uncertainties come from the Hessian.
2. **KK refinement**: k = k_model + Δk(λ), with Δk ≥ −k_model enforced by a penalty, and Δk = 0 outside the measured range. n = n_model + KK[Δk], computed with the exact piecewise-linear KK matrix on the fit grid. Δk is also held at zero inside the transparent range, as NKFinder keeps k = 0 in its Cauchy regime. The smoothness prior is on the second difference of Δk. By default the stage-1 parameters stay fixed (`refit_parameters=False`); refitting them jointly with Δk proved ill-conditioned on real T-only data.

Optimisation uses SciPy's L-BFGS-B with JAX gradients, with bounded parameters scaled to [0, 1]. JAX's own BFGS line search failed on these problems.

**Status (December 2026):** the Python API (`optitmm.inversion`: `Measurement`, `Sample`, `InversionProblem`) implements stages 0–2, baseline correction and thickness spread. Still to do: free noise levels in the built-in fitter (the NKFinderAgent already has them), and the YAML file and `optitmm invert` CLI.

### 9.3 Inversion YAML (`optitmm invert fit.yaml`)

```yaml
materials_dir: ../Data
unknown:
  name: PM6Y6
  model:
    - {term: eps_inf, value: 2.5}
    - {term: tauc_lorentz, E0: 1.9, A: 50, C: 0.3, Eg: 1.4}
    - {term: gaussian, E0: 2.1, A: 1.0, B: 0.15}
  transparent_range: [1.0e-6, 1.6e-6]
samples:
  - name: thick
    stack:
      incident: Air
      layers:
        - {material: unknown, thickness: {start: 150e-9, bounds: [120e-9, 200e-9]}}
        - {material: glass, thickness: 1.0e-3, coherent: false}
      exit: Air
    thickness_spread: {value: 2e-9, free: true}
    spectra:
      - {file: thick_T.txt, kind: T, angle_deg: 0, noise: {value: 0.005, free: true}}
      - {file: thick_R.txt, kind: R, angle_deg: 8, baseline: {free: true}}
refinement: {kk: true, smoothness: 1e-3}
```

Outputs: `nk_<name>.txt` (final), `nk_<name>_model.txt` (stage 1 only), `fit_summary.txt` (parameters and thicknesses with uncertainties), `fit_<sample>_<kind>.txt` (measured vs fitted), and plots with `--plot`.

## 10. optimPV agents

These are staged in this repo under `integrations/optimpv/`, mirroring optimPV's layout, and copied into optimPV later. Their tests are skipped when `optimpv` is not installed.

* **`models/TransferMatrix/TransferMatrixAgent.py`** (new version):
  * takes `stack=` (an optiTMM `Stack` or a YAML path)
  * still accepts the old `layers`, `thicknesses`, `activeLayer`, `mat_dir`, `spectrum`, `photopic_file`, `lambda_min/max/step` and `x_step`, converting them to a stack, so existing notebooks run unchanged
  * keeps `d_<i>` and `nk_<i>` parameters and adds `d_<layer name>` and dispersion-model parameters
  * `exp_format` adds `Jsc_<subcell>`, `mismatch`, `parasitic`, and `R`/`T`/`A_<layer>` spectra to the existing Jsc, AVT and LUE
* **`models/NKFinder/NKFinderAgent.py`**:
  * wraps an optiTMM inversion problem
  * its FitParams are thicknesses, model parameters, baselines and σ
  * `run_Ax` returns one loss per measured spectrum
  * `refine()` runs optiTMM's KK refinement from the best point
  * exposes `log_likelihood` and `log_prior` for a future NUTS backend

**Status (December 2026):** both agents are built and tested (`tests/test_optimpv_agents.py`, skipped without `optimpv`); see `integrations/optimpv/README.md`. As built:

* TransferMatrixAgent:
  * In the old-argument mode, `layers[0]` is an incoherent substrate whose absorption counts. The old agents' thickness 0 (a bare air/substrate interface) now means 1.1 mm of glass; a non-zero thickness or `d_0` sets it. With a non-absorbing substrate, Jsc agrees with the old model to 0.15% (rectangle vs trapezoid sum over wavelength) and AVT to 1e-4.
  * Dispersion-model parameters are named `model__<layer>__<term index>__<parameter>`.
  * `run()` still returns `(Jsc, AVT, LUE)`; `solve()` returns the full `RunResult`.
* NKFinderAgent:
  * FitParam names: `model__<term>__<parameter>`, `d_<sample>` (the optimizer sees nm), `a_/b_<measurement>` and `sigma_<measurement>`.
  * The default metric `chi2` is −2 log L, which includes Σ log 2πσ² so that free noise levels stay bounded. optimPV's emcee optimizer (log L = −0.5·loss) therefore samples the right posterior.
  * `log_likelihood_jax` takes {FitParam name: value} and is pure JAX. `numpyro_model()` adds the FitParam priors, and NUTS on it has been checked on a synthetic film.
  * Stage 0 is available two ways: `thickness_search()` (optiTMM's built-in) or `cauchy_agent()` (an agent for optimPV's optimizers).

## 11. Testing

* **Against Byrnes' `tmm`**: R, T, layer absorptance and absorption profile for coherent, incoherent and mixed stacks, at oblique angles and with s/p polarization.
* **Energy conservation**: R + T + ΣA = 1.
* **Stability**: a 150 µm Si-like absorber at short wavelengths gives finite values and finite gradients.
* **Gradients**: they match finite differences with respect to thickness, n, k and angle.
* **Front/back illumination**: reversing the stack twice is the identity; with no absorption, R and T are symmetric.
* **Dispersion models**: KK consistency checked numerically.
* **Inversion**: synthetic round-trip recovery of n,k and thicknesses, and calibration of the reported uncertainties.
* **Physics validation** (tests/test_physics.py, documented in docs/source/validation.md): closed-form optics (Fresnel, Brewster, total and frustrated total internal reflection, Airy, Fabry–Pérot, quarter-wave coating, Bragg mirror, Beer–Lambert slab), reciprocity, invariances, the coherent → incoherent limit, field continuity, passivity on random stacks, second-order gradients, float32 budget and Kramers–Kronig checks of the oscillator models. Pinned reference values guard against drift.
* **Agents**: regression test of the new TransferMatrixAgent against optimPV's current NumPy model.
* CI: GitHub Actions on CPU, Python 3.11.

## 12. Milestones

1. **Forward solver**: core physics, materials (tabulated plus the analytic terms), Stack/Run API, YAML, outputs, CLI `run`, sweeps, AVT/LUE, tests.
2. **Dispersion models for inversion**: Tauc–Lorentz, Cody–Lorentz, Gaussian, discrete KK transform.
3. **Inversion**: problem definition, likelihood and priors, stages 0–2, CLI `invert`.
4. **optimPV agents**: TransferMatrixAgent v2, NKFinderAgent.
