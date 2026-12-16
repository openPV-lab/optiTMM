# n,k inversion

An **inversion** recovers a material's optical constants (and, optionally, film
thicknesses) from measured reflectance and transmittance spectra by fitting the forward
solve to them. It follows the approach of NKFinder (Kerremans *et al.*), rebuilt on JAX so
that every stage uses exact gradients and can be differentiated and sampled:

| Stage | What is free | What it is for |
|---|---|---|
| 0 – thickness search | Cauchy n(λ) (k = 0) and the thicknesses, on the transparent range only | starting thicknesses, without knowing the absorption |
| 1 – model fit | a Kramers–Kronig-consistent dispersion model, thicknesses, baselines | n,k that are physical by construction, with uncertainties |
| 2 – KK refinement | a smooth correction Δk(λ), with Δn = KK[Δk] | features the model cannot describe |

## The building blocks

* {class}`~optitmm.inversion.Measurement`: one spectrum (`kind="R"` or `"T"`), its wavelengths
  (m) and values (fractions), angle, polarization, illumination side and noise level σ.
  {meth}`Measurement.from_file <optitmm.inversion.Measurement.from_file>` reads two-column
  files, with `scale="percent"` and `wavelength_unit="nm"` for typical spectrometer exports.
* {class}`~optitmm.inversion.Sample`: a {class}`~optitmm.Stack` in which exactly one layer
  has `material="unknown"`, its measurements, the bounds of the film thickness
  (`None` keeps it fixed, e.g. from profilometry) and an optional `thickness_spread`
  (spectra averaged over a Gaussian thickness distribution, for non-uniform films).
* {class}`~optitmm.inversion.InversionProblem`: the starting
  {class}`~optitmm.DispersionModel`, the samples, the fit wavelength grid, which model
  parameters are free (`model_bounds`, keyed by `(term index, parameter)`) and whether
  each spectrum gets a free baseline `measured = a·computed + b` (`baseline=True`).

## A complete example

A synthetic film (ε∞ + one Gaussian oscillator, 180 nm on 1.1 mm glass) with 0.3 % noise.
Its thickness starts 20 nm off.

```python
import numpy as np
import optitmm as ot
from optitmm import DispersionModel
from optitmm.core import solve_arrays
from optitmm.inversion import InversionProblem, Measurement, Sample

wl = np.arange(400e-9, 1200.1e-9, 10e-9)
truth = DispersionModel.from_spec([{"term": "eps_inf", "value": 2.6},
                                   {"term": "gaussian", "A": 2.0, "E0": 2.0, "B": 0.4}])
n = np.stack([np.asarray(truth.nk(wl)), np.full(wl.size, 1.52 + 0j)])
clean = solve_arrays(n, np.array([180e-9, 1.1e-3]), np.ones(wl.size), np.ones(wl.size), wl, 0.0,
                     (False, True), "unpolarized")
rng = np.random.default_rng(0)
meas = [Measurement("T", wl, np.asarray(clean.T) + 0.003 * rng.standard_normal(wl.size), noise=0.003),
        Measurement("R", wl, np.asarray(clean.R) + 0.003 * rng.standard_normal(wl.size), noise=0.003)]

stack = ot.Stack([ot.Layer("unknown", 160e-9),
                  ot.Layer({"n": 1.52}, 1.1e-3, coherent=False, name="glass")])
sample = Sample("film", stack, meas, thickness_bounds=(120e-9, 250e-9))

start = DispersionModel.from_spec([{"term": "eps_inf", "value": 2.3},
                                   {"term": "gaussian", "A": 1.5, "E0": 2.2, "B": 0.3}])
bounds = {(0, "value"): (1.5, 4.0), (1, "A"): (0.1, 5.0), (1, "E0"): (1.5, 2.8), (1, "B"): (0.1, 0.8)}
problem = InversionProblem(start, [sample], wl, model_bounds=bounds)

result = problem.run(transparent_range=(900e-9, 1200e-9), refine=False)
print(result.summary())
print(f"d = {result.thicknesses['film'] * 1e9:.1f} nm")
```

```text
[thickness_search] reduced chi2 = 0.929
  thickness.film = 1.73257e-07
  cauchy.A = 1.67345
  cauchy.B = 0.0653882
[model_fit] reduced chi2 = 0.868
  model[0].value = 2.5922 +/- 0.0051
  model[1].A = 1.99109 +/- 0.0079
  model[1].E0 = 2.00031 +/- 0.00029
  model[1].B = 0.400776 +/- 0.00061
  thickness.film = 1.80382e-07 +/- 4.2e-10
d = 180.4 nm
```

The truth is ε∞ = 2.6, A = 2.0, E0 = 2.0 eV, B = 0.4 eV and d = 180 nm: every value lies
within about 2σ of it, and the reduced χ² is close to 1.

{meth}`~optitmm.inversion.InversionProblem.run` performs stage 0 (only when a thickness is
free and `transparent_range` is given), stage 1 and, with `refine=True`, stage 2. Each stage
can also be called on its own:

| Method | Stage |
|---|---|
| `thickness_search(transparent_range)` | 0: grid over Cauchy A × thickness, vectorised, then gradient refinement |
| `fit_model(maxiter=1000)` | 1: all free parameters at once with L-BFGS-B and JAX gradients |
| `refine_kk(smoothness=2e-3, transparent_range=None)` | 2: Δk with a smoothness prior on its second difference; returns `(stage, dk)` |
| `result(stages, dk)` | bundles the current values into an {class}`~optitmm.inversion.InversionResult` |

## Results

{class}`~optitmm.inversion.InversionResult` holds:

| Attribute | Content |
|---|---|
| `wavelengths` | the fit grid (m) |
| `nk_model` | n + ik of the stage-1 dispersion model |
| `nk` | after the KK refinement (equals `nk_model` without it) |
| `thicknesses` | `{sample: thickness}` |
| `stages` | `{stage name: FitStage}` with `params`, `std` (1σ), `chi2`, `n_points` |
| `fitted`, `measured` | `{measurement name: spectrum}` on the fit grid |
| `model` | the fitted {class}`~optitmm.DispersionModel`, usable directly as a layer material |

<!-- no-test -->
```python
result.write_nk("nk_MyFilm.txt")                   # SIMsalabim format, refined n,k
result.write_nk("nk_MyFilm_model.txt", refined=False)
device_layer = ot.Layer(result.model, 180e-9, name="film")   # or use the model directly
```

## Practical advice

* **Reduced χ².** After stage 1, `chi2 / n_points` near 1 means the model describes the
  data to within the noise. Well above 1, the model is incomplete and stage 1's
  uncertainties are too optimistic: add a term or use the KK refinement.
* **Smoothness.** Choose `smoothness` so that the refined reduced χ² ends up near 1 with a
  smooth Δk. Too stiff cannot follow real features; too loose fits noise.
* **What to measure.** R together with T, and two film thicknesses, determine n much better
  than T of one film. Where every film is opaque, T carries no information and the refined
  n,k are poorly constrained: trust them only where the data are.
* **Uncertainties** come from the Jacobian, scaled by the reduced χ². They are calibrated
  (tested on 30 noisy repeats, see {doc}`validation`) when the model is right.
* **Bayesian sampling.** {class}`~optitmm.inversion.InversionProblem` exposes pure-JAX
  `residuals`, `log_likelihood` and `nk`, which the optimPV NKFinderAgent wraps for emcee,
  Bayesian optimisation or NUTS: see {doc}`optimpv_agents`.

The notebooks go further: {doc}`examples/02_nkfinder_style_inversion` reproduces NKFinder's
workflow on its real PCE12:IT-4F data, {doc}`examples/03_inversion_tutorial` walks through
each stage on synthetic data with a model that is deliberately incomplete, and
{doc}`examples/04_inversion_optimpv_agents` runs the same problem through optimPV.
