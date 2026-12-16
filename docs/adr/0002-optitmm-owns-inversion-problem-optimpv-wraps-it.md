# optiTMM owns the inversion problem; optimPV wraps it

optiTMM is a standalone package that will replace the NumPy transfer-matrix model behind optimPV's `TransferMatrixAgent`. The inversion problem (dispersion model, samples and their measured spectra, free parameters with bounds, residual/loss) is defined once in optiTMM, which also ships a built-in gradient-based fitter so it works without optimPV. optimPV wraps that same problem definition in an agent to reach its global optimizers (BoTorch/Ax, pymoo) and Bayesian inference (emcee, UltraNest) — it must not re-implement the physics or the loss.

## Considered Options

- Gradient fit only inside optiTMM — rejected: thickness fits are multimodal (NKFinder resorts to grid search) and users want posteriors/error bars, which optimPV already provides.
- Inversion only in optimPV — rejected: optiTMM must be usable on its own, and a differentiable problem with many parameters (point-by-point k) is best served by a native gradient fitter.

## Consequences

The inversion problem exposes pure-JAX `residuals(θ)` and a Gaussian `log_likelihood(θ)` (per-spectrum noise level, fixed or free) plus priors derived from the parameter definitions. The built-in fitter maximises it, and optimPV's samplers — including a planned numpyro/NUTS backend — sample the very same function; optimPV never defines its own likelihood for optical fits.
