Change Log
==========
All notable changes to this project will be documented in this file.

v0.1.0 - 2026-12-15 - VMLC-PV
---------------------------------------
- First release of optiTMM, a JAX transfer-matrix code for thin-film solar cells.
- Forward solve: coherent and incoherent layers with stable Airy-type recursions (finite values and gradients for any thickness), analytic absorption profiles, generation rate G(x), Jsc_max per layer and subcell, parasitic absorption, current mismatch, AVT and LUE, front or back illumination, s, p or unpolarized light at any angle.
- Layers thinner than 1 µm are always solved coherently, even when marked incoherent (the incoherent approximation fails for thin absorbing layers); a warning flags any non-passive incoherent result.
- Thickness sweeps as one compiled call per coherence pattern; `jax.grad`, `jit` and `vmap` with respect to thicknesses, n, k and angle; float64 by default, float32 optional.
- Materials: SIMsalabim `nk_<name>.txt` files (SI units), constants and dispersion models (eps_inf, Cauchy, Sellmeier, Lorentz, Drude, Tauc–Lorentz, Cody–Lorentz, Gaussian) with Kramers–Kronig-consistent ε₁.
- YAML run files and the `optitmm run` command, with SIMsalabim-style output files and optional plots.
- n,k inversion (`optitmm.inversion`): thickness search, dispersion-model fit with uncertainties, and Kramers–Kronig refinement; baselines and thickness spread.
- `optitmm.refractiveindex`: search, fetch and convert entries of the refractiveindex.info database (by file path or `shelf/book/page` id).
- optimPV agents staged in `integrations/optimpv`: TransferMatrixAgent v2 (backward compatible; 1.1 mm incoherent glass by default) and NKFinderAgent.
- Physics validation suite against closed-form optics, Byrnes' `tmm` and pinned device values, documented with figures; notebooks 01–05; this documentation.
