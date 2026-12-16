"""Synthetic round trip: generate T (and R) from known n,k and thicknesses, then recover them."""

import numpy as np
import pytest

from optitmm import DispersionModel, Layer, Stack
from optitmm.inversion import InversionProblem, Measurement, Sample
from optitmm.core import solve_arrays

WL = np.arange(400e-9, 1500.1e-9, 10e-9)
TRUE = [{"term": "eps_inf", "value": 2.6},
        {"term": "gaussian", "A": 2.0, "E0": 1.75, "B": 0.25},
        {"term": "gaussian", "A": 1.2, "E0": 2.2, "B": 0.35}]


def synth(d, kinds=("T",)):
    nk = np.asarray(DispersionModel.from_spec(TRUE).nk(WL))
    n = np.stack([nk, np.full(WL.size, 1.52 + 0j)])
    out = []
    for kind in kinds:
        r = solve_arrays(n, np.array([d, 1e-3]), np.ones(WL.size), np.ones(WL.size), WL, 0.0,
                         (False, True), "unpolarized")
        out.append(Measurement(kind, WL, np.asarray(r.T if kind == "T" else r.R), noise=0.002,
                               name=f"{kind}_{d * 1e9:.0f}"))
    return out


def sample(name, d_guess, bounds, meas):
    stack = Stack([Layer("unknown", d_guess), Layer({"n": 1.52}, 1e-3, coherent=False, name="glass")])
    return Sample(name, stack, meas, thickness_bounds=bounds)


@pytest.mark.slow
def test_roundtrip_recovers_nk_and_thickness():
    samples = [sample("thick", 150e-9, (120e-9, 200e-9), synth(163e-9, ("T", "R"))),
               sample("thin", 100e-9, (60e-9, 130e-9), synth(91e-9))]
    start = DispersionModel.from_spec([{"term": "eps_inf", "value": 2.3},
                                       {"term": "gaussian", "A": 1.5, "E0": 1.7, "B": 0.3},
                                       {"term": "gaussian", "A": 1.0, "E0": 2.3, "B": 0.3}])
    bounds = {(0, "value"): (1.5, 4.0)}
    for ti in (1, 2):
        bounds.update({(ti, "A"): (0.1, 5.0), (ti, "E0"): (1.4, 2.8), (ti, "B"): (0.05, 0.8)})
    problem = InversionProblem(start, samples, WL, model_bounds=bounds)
    res = problem.run(transparent_range=(1100e-9, 1500e-9), refine=True)
    assert res.thicknesses["thick"] == pytest.approx(163e-9, rel=5e-3)
    assert res.thicknesses["thin"] == pytest.approx(91e-9, rel=5e-3)
    true_nk = np.asarray(DispersionModel.from_spec(TRUE).nk(WL))
    np.testing.assert_allclose(res.nk_model.real, true_nk.real, atol=0.02)
    np.testing.assert_allclose(res.nk_model.imag, true_nk.imag, atol=0.02)
    np.testing.assert_allclose(res.nk.imag, true_nk.imag, atol=0.03)
    for name, fit in res.fitted.items():
        np.testing.assert_allclose(fit, res.measured[name], atol=0.01)


@pytest.mark.slow
def test_reported_uncertainties_are_calibrated():
    """Refit 30 noisy copies of the same data: the stage-1 standard errors must be honest.

    For each parameter, z = (estimate - truth) / reported std should have unit spread, and the
    reported 1-sigma interval should cover the truth ~68% of the time (simulation-based
    calibration, Talts et al. 2018). Pooled over 4 parameters x 30 fits, 3-sigma binomial
    bounds on the coverage are [0.55, 0.81].
    """
    wl = np.arange(400e-9, 1200.1e-9, 10e-9)
    truth = [{"term": "eps_inf", "value": 2.6}, {"term": "gaussian", "A": 2.0, "E0": 2.0, "B": 0.4}]
    d_true, sigma = 180e-9, 0.003
    nk = np.asarray(DispersionModel.from_spec(truth).nk(wl))
    n = np.stack([nk, np.full(wl.size, 1.52 + 0j)])
    clean = solve_arrays(n, np.array([d_true, 1.1e-3]), np.ones(wl.size), np.ones(wl.size), wl, 0.0,
                         (False, True), "unpolarized")
    keys = [("model", 0, "value"), ("model", 1, "A"), ("model", 1, "E0"), ("thickness", "s")]
    true_values = [2.6, 2.0, 2.0, d_true]
    rng = np.random.default_rng(11)
    z = []
    for _ in range(30):
        meas = [Measurement("T", wl, np.asarray(clean.T) + sigma * rng.standard_normal(wl.size), noise=sigma),
                Measurement("R", wl, np.asarray(clean.R) + sigma * rng.standard_normal(wl.size), noise=sigma)]
        stack = Stack([Layer("unknown", d_true), Layer({"n": 1.52}, 1.1e-3, coherent=False, name="glass")])
        problem = InversionProblem(DispersionModel.from_spec(truth), [Sample("s", stack, meas, (150e-9, 210e-9))],
                                   wl, model_bounds={(0, "value"): (1.5, 4.0), (1, "A"): (0.5, 5.0),
                                                     (1, "E0"): (1.5, 2.5)})
        stage = problem.fit_model()
        z.append([(stage.params[k] - v) / stage.std[k] for k, v in zip(keys, true_values)])
    z = np.array(z)
    assert np.all(np.abs(z) < 4)
    assert np.all((z.std(0) > 0.7) & (z.std(0) < 1.35))
    assert 0.55 < np.mean(np.abs(z) < 1) < 0.81
