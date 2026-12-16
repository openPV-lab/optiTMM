<p align="center">
  <img src="docs/logo/optiTMM_logo.png" alt="optiTMM logo" width="220">
</p>

# optiTMM

[![Docs](https://github.com/openPV-lab/optiTMM/actions/workflows/documentation.yaml/badge.svg)](https://openpv-lab.github.io/optiTMM/)

📖 **Documentation: https://openpv-lab.github.io/optiTMM/**

JAX transfer-matrix optics for thin-film and tandem solar cells (OPV, perovskite, Si, tandems), and the future optics engine behind [optimPV](https://github.com/openPV-lab/optimPV)'s transfer-matrix agent.

* Reflectance, transmittance and absorptance of each layer for coherent and incoherent layers anywhere in the stack, at any angle, with s, p or unpolarized light, lit from the front or the back.
* **Analytic** absorption profiles and generation rate G(x), with no grid. Jsc_max per layer and per subcell, parasitic absorption, current mismatch, AVT and LUE.
* Thickness sweeps in a single compiled call. Everything can be differentiated with respect to thicknesses, n,k and angle.
* SI units and SIMsalabim file formats throughout: `nk_<name>.txt`, `AM15G.txt`, and `gen_profile_*.txt` outputs that SIMsalabim can read as `genProfile`.
* Overflow-free formulation: a 150 µm absorbing wafer stays finite in the UV.

* **n,k inversion** from R/T spectra, NKFinder-style but gradient-based and Kramers–Kronig consistent: a thickness search, then a dispersion-model fit (Tauc–Lorentz, Cody–Lorentz, Gaussian, Lorentz, Drude, …), then a KK-consistent refinement. It is available from Python for now; the YAML/CLI interface comes next. See [`docs/design.md`](docs/design.md).
* **optimPV agents**: a new `TransferMatrixAgent`, backward compatible with optimPV's current one, and an `NKFinderAgent` (BO, emcee, or NUTS through numpyro). They are staged in [`integrations/optimpv/`](integrations/optimpv/README.md).

## Notebooks

* [`notebooks/01_stanford_style_forward.ipynb`](notebooks/01_stanford_style_forward.ipynb): the Burkhard/Hoke/McGehee Stanford calculation (|E|², absorption per layer, G(x), Jsc, thickness sweep), plus 2D thickness maps, gradients, thickness optimisation and angle dependence.
* [`notebooks/02_nkfinder_style_inversion.ipynb`](notebooks/02_nkfinder_style_inversion.ipynb): NKFinder's PCE12:IT-4F example (T of two films on glass) to n,k and thicknesses, then the result used in a device.
* [`notebooks/03_inversion_tutorial.ipynb`](notebooks/03_inversion_tutorial.ipynb): the three inversion stages on a synthetic perovskite film where the answer is known. Shows what the model fit misses and what the KK refinement recovers, how much R, T and a second thickness each add, the choice of smoothness, and the effect on a device's Jsc.
* [`notebooks/04_inversion_optimpv_agents.ipynb`](notebooks/04_inversion_optimpv_agents.ipynb): the same with the optimPV agents. optimPV's optimizer handles stages 0 and 1, NUTS (numpyro) gives a Bayesian posterior with free noise levels, and the posterior n,k are propagated to a Jsc distribution with the `TransferMatrixAgent`. Needs `optimpv` (or a checkout on `OPTIMPV_PATH`) and `numpyro`.

* [`notebooks/05_refractiveindex_info.ipynb`](notebooks/05_refractiveindex_info.ipynb): fetches n,k from the [refractiveindex.info](https://refractiveindex.info) database, compares sources, converts a solar-cell starter set (c-Si, SiNx, glass, ITO, ZnO, TiO2, MoO3, MAPbI3, CsPbI3, PEDOT:PSS, P3HT:PCBM, CdTe, GaAs, Ag, Au, Al) to SIMsalabim nk files in `data/refractiveindex/`, and uses them in a c-Si anti-reflection-coating example. The module behind it is `optitmm.refractiveindex`.

Data from SIMsalabim, NKFinder and refractiveindex.info are in [`data/`](data/README.md), with their sources and licences.

## Install

```bash
uv sync            # or: pip install -e ".[plot]"
```

## Use

From YAML (see [`examples/opv_p3ht.yaml`](examples/opv_p3ht.yaml)):

```bash
uv run optitmm run examples/opv_p3ht.yaml --plot
```

This writes `RTA.txt`, `gen_profile_<subcell>.txt`, `summary.txt`, `sweep.txt` and a copy of the run file. With `--plot` it also writes PNG plots.

From Python:

```python
import numpy as np
import optitmm as ot

stack = ot.Stack(
    [ot.Layer("SiO2", 1e-3, coherent=False), ot.Layer("ITO", 110e-9), ot.Layer("PEDOT", 35e-9),
     ot.Layer("P3HTPCBM_BHJ", 220e-9), ot.Layer("Ca", 7e-9), ot.Layer("Al", 200e-9)],
    incident="Air", exit="Air",
)
run = ot.Run(stack, ot.wavelength_range(350e-9, 800e-9, 1e-9), materials_dir="SIMsalabim/Data",
             subcells={"active": ["P3HTPCBM_BHJ"]})
res = run.solve()
res.jsc_subcells["active"]          # A/m^2
x, G = res.generation_profile("active")   # m, m^-3 s^-1
sweep = run.run_sweep("P3HTPCBM_BHJ", np.linspace(50e-9, 300e-9, 251))
```

Materials are `nk_<name>.txt` files (header `lambda n k`, wavelength in m) or dispersion models, e.g. `{model: [{term: eps_inf, value: 1}, {term: lorentz, A: 1, E0: 3, C: 0.3}]}`.

## Documentation

The user documentation (installation, getting started, user guide, notebooks, theory, validation and API reference) is online at **https://openpv-lab.github.io/optiTMM/**. It is a Sphinx site in [`docs/source`](docs/source), built and published to GitHub Pages by the `Docs` workflow on pushes to `main`. To build it locally:

```bash
uv sync --extra docs --extra plot
uv run sphinx-build docs/source docs/build
```

Then open `docs/build/index.html`. The Python examples in the pages are tested by `tests/test_docs.py`.

Developer documents:

* [`docs/design.md`](docs/design.md): design specification
* [`docs/source/validation.md`](docs/source/validation.md): how the physics is validated (closed-form optics, exact rules, cross-code, pinned values), with figures
* [`CONTEXT.md`](CONTEXT.md): glossary
* [`docs/adr/`](docs/adr/): architecture decisions

## Tests

```bash
uv run pytest
```

Results are checked against Byrnes' [`tmm`](https://github.com/sbyrnes321/tmm) for coherent and incoherent stacks, at oblique angles with s and p polarization. They are also checked against closed-form optics (Fresnel, total and frustrated total internal reflection, Airy, Bragg mirrors, Beer–Lambert), against exact rules (reciprocity, invariances, the coherent → incoherent limit, passivity on thousands of random stacks), and for gradients, Kramers–Kronig consistency and pinned device values. See [`docs/source/validation.md`](docs/source/validation.md). `uv run pytest -m "not slow"` skips the slow tests (inversion round trips, calibration, second-order gradients).

Layers thinner than 1 µm are always solved coherently, even if marked incoherent: the incoherent treatment is unphysical for thin absorbing layers.

## License

optiTMM is released under the GNU General Public License v3, see [LICENSE](LICENSE). The optical data in `data/` keep their own licences, listed with their sources.
