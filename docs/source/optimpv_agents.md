# optimPV agents

optiTMM is designed to replace the transfer-matrix code of
[optimPV](https://github.com/openPV-lab/optimPV). Two optimPV agents backed by optiTMM are
staged in this repository under `integrations/optimpv/`, in a layout that mirrors optimPV's
so that moving them is a copy:

| Here | In optimPV |
|---|---|
| `models/TransferMatrix/TransferMatrixAgent.py` | replaces `optimpv/models/TransferMatrix/TransferMatrixAgent.py` |
| `models/NKFinder/NKFinderAgent.py` | new folder `optimpv/models/NKFinder/` |

After the copy, optimPV needs `optitmm` as a dependency, and the old
`TransferMatrixModel.py` can be removed.

The examples below need optimPV, so they are not run when the documentation is built.
{doc}`examples/04_inversion_optimpv_agents` runs the NKFinderAgent end to end.

## TransferMatrixAgent (v2)

Existing notebooks run unchanged. The old arguments (`layers`, `thicknesses`, `activeLayer`, `mat_dir`, `spectrum`, `photopic_file`, `lambda_min/max/step`) keep their meaning:

* `layers[0]` is an incoherent substrate lit from air. One thing changes: the old model treated it as a bare air/substrate interface (thickness 0, no absorption). Now a thickness of 0 means a 1.1 mm glass substrate whose absorption counts. A non-zero thickness, or `d_0`, sets it.
* The last entry is the exit medium.
* `activeLayer` becomes the subcell `active`.
* `d_<i>` and `nk_<i>` parameters work as before.

With a non-absorbing substrate, Jsc agrees with the old model to 0.15% (the old rectangle sum over wavelength against optiTMM's trapezoids) and AVT to 1e-4. Substrates that absorb in the UV now cost current. For example, optimPV's `nk_SiOx` has k up to 2e-4 near 350 nm, which takes about 1.2% off Jsc on the PCE10:FOIC example. Each evaluation is about 6x faster after the first, which compiles.

New:

<!-- no-test -->
```python
import optitmm as ot
from optimpv import FitParam
from optimpv.models.TransferMatrix.TransferMatrixAgent import TransferMatrixAgent

stack = ot.Stack([ot.Layer("Glass", 1e-3, coherent=False), ot.Layer("ITO", 100e-9),
                  ot.Layer("PM6Y6", 100e-9, name="top"), ot.Layer("ICL", 20e-9),
                  ot.Layer("MAPI", 500e-9, name="bottom"), ot.Layer("Ag", 100e-9)])
params = [FitParam(name="d_top", value=100e-9, bounds=[50e-9, 300e-9], rescale=True, fscale=1e-9, unit="m"),
          FitParam(name="d_bottom", value=500e-9, bounds=[200e-9, 900e-9], rescale=True, fscale=1e-9, unit="m")]
agent = TransferMatrixAgent(params, stack=stack, materials_dir="data", subcells={"top": ["top"], "bottom": ["bottom"]},
                            exp_format=["Jsc", "mismatch"], metric=[None, None], loss=[None, None],
                            threshold=[0, 0], minimize=[False, True])
```

* `stack=` takes an `optitmm.Stack`, an `optitmm.Run` or a YAML run file.
* Parameters:
  * `d_<i>` and `d_<layer name>`: thickness
  * `nk_<i>` and `nk_<layer name>`: material; `nk_exit` and `nk_incident` change the outer media
  * `model__<layer>__<term index>__<parameter>`: parameter of a dispersion-model material
* `exp_format` values:
  * scalars: `Jsc` (sum over subcells), `Jsc_<subcell>`, `mismatch`, `parasitic`, `AVT`, `LUE`
  * spectra: `R`, `T`, `A_<layer or subcell>`, compared with `y` at wavelengths `X`
* `agent.solve(parameters)` returns the full `optitmm.RunResult`, with profiles, G(x) and per-layer currents.

## NKFinderAgent

This agent wraps an `optitmm.inversion.InversionProblem`. The optimizer finds the n,k; thicknesses are optional.

<!-- no-test -->
```python
from optitmm.inversion import InversionProblem, Measurement, Sample
from optimpv.models.NKFinder.NKFinderAgent import NKFinderAgent

problem = InversionProblem(model, samples, wavelengths, materials_dir="data", model_bounds=bounds, baseline=True)
agent = NKFinderAgent(problem)                 # FitParams for everything the problem leaves free
agent.thickness_search((900e-9, 1600e-9))      # optional: optiTMM's fast stage 0 sets start thicknesses
# ... run any optimPV optimizer with params=agent.params, agents=[agent] ...
result = agent.refine(best_parameters, transparent_range=(900e-9, 1600e-9))   # KK refinement
result.write_nk("nk_MyFilm.txt")
```

* FitParams:
  * `model__<term>__<parameter>`: dispersion-model parameter
  * `d_<sample>`: thickness; the optimizer sees nm (`fscale=1e-9`)
  * `a_<meas>` and `b_<meas>`: baseline
  * `sigma_<meas>`: noise level, only with `free_noise=True`
* `run_Ax` returns one loss per measured spectrum. The default metric `chi2` is `-2 log L` of the Gaussian likelihood, so optimPV's emcee optimizer (`log L = -0.5 * loss`) samples the right posterior.
* Stage 0 inside optimPV: `agent.cauchy_agent(transparent_range)` builds an agent with a Cauchy n on the transparent range. Optimize it, then call `agent.set_values(best_point_of_that_agent)`.
* For a NUTS backend:
  * `agent.log_likelihood_jax({name: value})` is a pure JAX function you can differentiate, jit and vmap.
  * `agent.log_prior(parameters)` is the uniform (or log-uniform) prior from the FitParam bounds.
  * `agent.numpyro_model()` puts the two together. On the synthetic test film, `MCMC(NUTS(agent.numpyro_model()), num_warmup=100, num_samples=100)` takes about 20 s on a CPU.

## Testing the agents

The tests are in `tests/test_optimpv_agents.py` and are skipped when `optimpv` cannot be
imported. To run them against a local optimPV checkout:

```bash
uv pip install scikit-learn pandas
PYTHONPATH=/path/to/optimPV uv run pytest tests/test_optimpv_agents.py
```

`pandas` is only needed for the regression test against the old NumPy model; the NUTS test
also needs `numpyro` (`uv run --with numpyro`).
