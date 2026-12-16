"""optimPV agents staged in integrations/optimpv (skipped when optimpv is not installed)."""

import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

optimpv = pytest.importorskip("optimpv")
from optimpv import FitParam  # noqa: E402

import optitmm as ot  # noqa: E402
from optitmm import DispersionModel, Layer, Stack  # noqa: E402
from optitmm.core import solve_arrays  # noqa: E402
from optitmm.inversion import InversionProblem, Measurement, Sample  # noqa: E402

ROOT = Path(__file__).resolve().parents[1] / "integrations" / "optimpv" / "models"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TransferMatrixAgent = _load(ROOT / "TransferMatrix" / "TransferMatrixAgent.py", "tm_agent").TransferMatrixAgent
NKFinderAgent = _load(ROOT / "NKFinder" / "NKFinderAgent.py", "nk_agent").NKFinderAgent


# --------------------------------------------------------------------------------------------
# TransferMatrixAgent
# --------------------------------------------------------------------------------------------

LEGACY_LAYERS = ["Glass", "TCO", "Absorber", "TCO", "Air"]
LEGACY_D = [0, 100e-9, 150e-9, 50e-9, 100e-9]


@pytest.fixture
def legacy_kwargs(data_dir):
    wl = np.arange(280e-9, 1201e-9, 5e-9)
    (data_dir / "nk_Air.txt").write_text("lambda n k\n" + "".join(f"{w:.6e} 1 0\n" for w in wl))
    return dict(layers=LEGACY_LAYERS, thicknesses=LEGACY_D, activeLayer=2, lambda_min=350e-9,
                lambda_max=800e-9, lambda_step=1e-9, x_step=1e-9, mat_dir=str(data_dir),
                spectrum=str(data_dir / "AM15G.txt"), photopic_file=str(data_dir / "photopic.txt"))


def _d_param(name, value, lo, hi):
    return FitParam(name=name, value=value, bounds=[lo, hi], rescale=True, fscale=1e-9, unit="m")  # nm for the optimiser


def test_legacy_arguments_match_old_numpy_model(legacy_kwargs):
    pytest.importorskip("pandas")
    old = pytest.importorskip("optimpv.models.TransferMatrix.TransferMatrixModel")
    params = [_d_param("d_2", 150e-9, 50e-9, 300e-9)]
    agent = TransferMatrixAgent(params, [None] * 3, exp_format=["Jsc", "AVT", "LUE"], metric=[None] * 3,
                                loss=[None] * 3, threshold=[0] * 3, minimize=[False] * 3, **legacy_kwargs)
    for d in (80.0, 220.0):  # nm
        p = {"d_2": d}
        new = agent.run(p)
        ref = old.TMM(agent.params_rescale(p, params), LEGACY_LAYERS, list(LEGACY_D), 350e-9, 800e-9, 1e-9, 1e-9,
                      2, legacy_kwargs["spectrum"], legacy_kwargs["mat_dir"], legacy_kwargs["photopic_file"])
        # The old model sums over wavelength with rectangles, optiTMM with trapezoids.
        assert new[0] == pytest.approx(ref[0], rel=3e-3)
        assert new[1] == pytest.approx(ref[1], abs=1e-4)
        assert new[2] == pytest.approx(ref[2], rel=3e-3)
    res = agent.run_Ax({"d_2": 80.0})
    assert set(res) == {"TM_Jsc", "TM_AVT", "TM_LUE"}


def test_legacy_substrate_is_thick_incoherent_glass(legacy_kwargs, data_dir):
    agent = TransferMatrixAgent([], exp_format="Jsc", **legacy_kwargs)
    substrate = agent.stack.layers[0]
    assert substrate.thickness == pytest.approx(1.1e-3) and not substrate.coherent
    # Its absorption counts: a UV-absorbing glass lowers Jsc, the more the thicker it is.
    wl = np.arange(280e-9, 1201e-9, 5e-9)
    k = 2e-4 * np.exp(-(wl - 280e-9) / 40e-9)
    (data_dir / "nk_UVGlass.txt").write_text("lambda n k\n" + "".join(f"{w:.6e} 1.5 {kk:.6e}\n" for w, kk in zip(wl, k)))
    params = [FitParam(name="nk_0", value="Glass", values=["Glass", "UVGlass"], value_type="str", type="choice"),
              FitParam(name="d_0", value=1.1e-3, bounds=[0.5e-3, 3e-3], rescale=True, fscale=1e-3, unit="m")]
    agent = TransferMatrixAgent(params, exp_format="Jsc", **legacy_kwargs)
    clear = agent.run({"nk_0": "Glass", "d_0": 1.1})[0]
    uv = agent.run({"nk_0": "UVGlass", "d_0": 1.1})[0]
    uv_thick = agent.run({"nk_0": "UVGlass", "d_0": 3.0})[0]
    assert uv_thick < uv < clear
    assert agent.run({"nk_0": "Glass", "d_0": 0.0})[0] == pytest.approx(clear)  # 0 still means 1.1 mm


def test_legacy_nk_choice_and_exit_medium(legacy_kwargs):
    params = [FitParam(name="nk_2", value="Absorber", values=["Absorber", "Si"], value_type="str", type="choice"),
              FitParam(name="nk_4", value="Air", values=["Air", "Metal"], value_type="str", type="choice")]
    agent = TransferMatrixAgent(params, exp_format=["Jsc", "AVT"], **legacy_kwargs)
    jsc_abs, avt_air, _ = agent.run({"nk_2": "Absorber", "nk_4": "Air"})
    jsc_si, _, _ = agent.run({"nk_2": "Si", "nk_4": "Air"})
    _, avt_metal, _ = agent.run({"nk_2": "Absorber", "nk_4": "Metal"})
    assert jsc_si != pytest.approx(jsc_abs)
    assert avt_metal < 0.5 * avt_air  # nk_<last> is the exit medium, as in the old agent
    assert agent.solve({"nk_2": "Absorber", "nk_4": "Metal"}).run.stack.exit == "Metal"


def _tandem(data_dir):
    stack = Stack([Layer("Glass", 1e-3, coherent=False), Layer("TCO", 100e-9),
                   Layer({"model": [{"term": "eps_inf", "value": 3.0},
                                    {"term": "gaussian", "A": 2.0, "E0": 2.2, "B": 0.4}]}, 120e-9, name="top"),
                   Layer("TCO", 20e-9, name="recomb"), Layer("Absorber", 300e-9, name="bottom"),
                   Layer("Metal", 100e-9, name="back")])
    return ot.Run(stack, ot.wavelength_range(350e-9, 1000e-9, 5e-9), illumination="AM15G", materials_dir=data_dir,
                  subcells={"top": ["top"], "bottom": ["bottom"]})


def test_stack_mode_names_and_model_parameters(data_dir):
    run = _tandem(data_dir)
    params = [_d_param("d_top", 120e-9, 50e-9, 300e-9),
              FitParam(name="model__top__1__E0", value=2.2, bounds=[1.8, 2.6])]
    agent = TransferMatrixAgent(params, stack=run, exp_format=["Jsc", "Jsc_top", "Jsc_bottom", "mismatch", "parasitic"])
    out = agent.run_Ax({"d_top": 120.0, "model__top__1__E0": 2.2})
    assert out["TM_Jsc"] == pytest.approx(out["TM_Jsc_top"] + out["TM_Jsc_bottom"])
    assert out["TM_mismatch"] == pytest.approx(abs(out["TM_Jsc_top"] - out["TM_Jsc_bottom"]))
    # Same thing straight from optiTMM.
    res = run.solve()
    assert out["TM_Jsc_top"] == pytest.approx(res.jsc_subcells["top"], rel=1e-10)
    # The parameters do something: thicker top cell, and a shifted oscillator.
    thicker = agent.run_Ax({"d_top": 200.0, "model__top__1__E0": 2.2})
    assert thicker["TM_Jsc_top"] > out["TM_Jsc_top"] and thicker["TM_Jsc_bottom"] < out["TM_Jsc_bottom"]
    shifted = agent.run_Ax({"d_top": 120.0, "model__top__1__E0": 1.9})
    assert shifted["TM_Jsc_top"] != pytest.approx(out["TM_Jsc_top"])
    # Index and name refer to the same layer.
    by_index = TransferMatrixAgent([_d_param("d_2", 120e-9, 50e-9, 300e-9)], stack=run, exp_format="Jsc_top")
    assert by_index.run_Ax({"d_2": 200.0})["TM_Jsc_top"] == pytest.approx(thicker["TM_Jsc_top"])


def test_spectral_targets_fit_at_true_parameters(data_dir):
    run = _tandem(data_dir)
    truth = run.solve()
    X = np.linspace(400e-9, 900e-9, 51)
    y_R = np.interp(X, truth.wavelengths, truth.R)
    y_A = np.interp(X, truth.wavelengths, truth.absorptance["top"])
    agent = TransferMatrixAgent([_d_param("d_top", 120e-9, 50e-9, 300e-9)], y=[y_R, y_A], X=[X, X], stack=run,
                                exp_format=["R", "A_top"], metric=["mse", "mse"], loss=["linear", "linear"],
                                threshold=[1, 1], minimize=[True, True])
    at_truth = agent.run_Ax({"d_top": 120.0})
    off = agent.run_Ax({"d_top": 150.0})
    assert at_truth["TM_R_mse_linear"] < 1e-20 and at_truth["TM_A_top_mse_linear"] < 1e-20
    assert off["TM_R_mse_linear"] > 1e-5


def test_yaml_stack_and_format_checks(data_dir, tmp_path):
    yml = tmp_path / "run.yaml"
    yml.write_text(f"""
materials_dir: {data_dir}
wavelengths: {{start: 400e-9, stop: 800e-9, step: 10e-9}}
stack:
  layers:
    - {{material: Glass, thickness: 1.0e-3, coherent: false}}
    - {{material: Absorber, thickness: 200e-9, name: absorber}}
    - {{material: Metal, thickness: 100e-9}}
subcells: {{cell: [absorber]}}
""")
    agent = TransferMatrixAgent([_d_param("d_absorber", 200e-9, 50e-9, 400e-9)], stack=str(yml), exp_format="Jsc_cell")
    assert agent.run_Ax({"d_absorber": 200.0})["TM_Jsc_cell"] > 0
    with pytest.raises(ValueError, match="photopic"):
        TransferMatrixAgent([], stack=str(yml), exp_format="AVT")
    with pytest.raises(ValueError, match="two subcells"):
        TransferMatrixAgent([], stack=str(yml), exp_format="mismatch")
    with pytest.raises(ValueError, match="invalid exp_format"):
        TransferMatrixAgent([], stack=str(yml), exp_format="Voc")


# --------------------------------------------------------------------------------------------
# NKFinderAgent
# --------------------------------------------------------------------------------------------

WL = np.arange(400e-9, 1400.1e-9, 20e-9)
TRUE = [{"term": "eps_inf", "value": 2.6}, {"term": "gaussian", "A": 2.0, "E0": 1.9, "B": 0.3}]


def _measure(d, kind):
    nk = np.asarray(DispersionModel.from_spec(TRUE).nk(WL))
    n = np.stack([nk, np.full(WL.size, 1.52 + 0j)])
    r = solve_arrays(n, np.array([d, 1e-3]), np.ones(WL.size), np.ones(WL.size), WL, 0.0, (False, True), "unpolarized")
    return Measurement(kind, WL, np.asarray(r.T if kind == "T" else r.R), noise=0.002)


def _problem(baseline=False, d=140e-9, guess=130e-9, bounds=(100e-9, 200e-9)):
    meas = [_measure(d, "T"), _measure(d, "R")]
    stack = Stack([Layer("unknown", guess), Layer({"n": 1.52}, 1e-3, coherent=False, name="glass")])
    sample = Sample("film", stack, meas, thickness_bounds=bounds)
    start = DispersionModel.from_spec([{"term": "eps_inf", "value": 2.4},
                                       {"term": "gaussian", "A": 1.5, "E0": 1.8, "B": 0.35}])
    bounds = {(0, "value"): (1.5, 4.0), (1, "A"): (0.1, 5.0), (1, "E0"): (1.4, 2.6), (1, "B"): (0.05, 0.8)}
    return InversionProblem(start, [sample], WL, model_bounds=bounds, baseline=baseline)


TRUE_POINT = {"model__0__value": 2.6, "model__1__A": 2.0, "model__1__E0": 1.9, "model__1__B": 0.3, "d_film": 140.0}


def test_nkfinder_default_params_and_losses():
    agent = NKFinderAgent(_problem(baseline=True), free_noise=True)
    names = [p.name for p in agent.params]
    assert names == ["model__0__value", "model__1__A", "model__1__E0", "model__1__B", "d_film",
                     "a_film_T", "b_film_T", "a_film_R", "b_film_R", "sigma_film_T", "sigma_film_R"]
    assert agent.exp_format == ["film_T", "film_R"]
    assert agent.all_agent_metrics == ["NK_film_T_chi2_linear", "NK_film_R_chi2_linear"]
    point = dict(TRUE_POINT, sigma_film_T=0.002, sigma_film_R=0.002)
    at_truth = agent.run_Ax(point)
    off = agent.run_Ax(dict(point, d_film=150.0))
    const = WL.size * np.log(2 * np.pi * 0.002**2)
    for name in agent.all_agent_metrics:
        assert at_truth[name] == pytest.approx(const, abs=1e-6)  # chi2 = 0 at the truth
        assert off[name] > const + 100
    # -0.5 * sum(losses) is the log-likelihood (what optimPV's emcee optimizer assumes).
    assert agent.log_likelihood(dict(point, d_film=150.0)) == pytest.approx(-0.5 * sum(off.values()), rel=1e-10)


def test_nkfinder_likelihood_matches_problem_and_is_differentiable():
    problem = _problem()
    agent = NKFinderAgent(problem)
    p = problem.current()
    assert agent.log_likelihood({}) == pytest.approx(float(problem.log_likelihood(p)), rel=1e-12)
    values = {"model__1__E0": 1.85, "d_film": 1.45e-7}  # physical units
    grad = jax.grad(lambda v: agent.log_likelihood_jax(v))({k: jnp.asarray(v) for k, v in values.items()})
    assert all(np.isfinite(float(g)) and float(g) != 0 for g in grad.values())
    assert agent.log_prior(TRUE_POINT) == pytest.approx(
        -np.log(2.5) - np.log(4.9) - np.log(1.2) - np.log(0.75) - np.log(100e-9))
    assert agent.log_prior(dict(TRUE_POINT, d_film=250.0)) == -np.inf


def test_nkfinder_refine_from_best_point():
    agent = NKFinderAgent(_problem())
    res = agent.refine(TRUE_POINT, smoothness=1e-3, maxiter=200)
    assert res.thicknesses["film"] == pytest.approx(140e-9)
    true_nk = np.asarray(DispersionModel.from_spec(TRUE).nk(WL))
    np.testing.assert_allclose(res.nk, true_nk, atol=2e-3)  # nothing left for dk to fix
    assert [p.value for p in agent.params if p.name == "d_film"] == [pytest.approx(140e-9)]


def test_nkfinder_stage0_helpers():
    # Thick enough for fringes in the transparent range (a 140 nm film is not: n and d trade off).
    agent = NKFinderAgent(_problem(d=400e-9, guess=370e-9, bounds=(300e-9, 500e-9)))
    stage0 = agent.cauchy_agent((1100e-9, 1400e-9))
    assert [p.name for p in stage0.params] == ["model__0__A", "model__0__B", "d_film"]
    assert len(stage0.run_Ax({"model__0__A": 1.7, "model__0__B": 0.0, "d_film": 380.0})) == 2
    stage = agent.thickness_search((900e-9, 1400e-9))
    d = [p.value for p in agent.params if p.name == "d_film"][0]
    assert d == pytest.approx(stage.params[("thickness", "film")])
    assert d == pytest.approx(400e-9, rel=0.05)  # a starting point, not the final fit


def test_nkfinder_numpyro_model():
    numpyro = pytest.importorskip("numpyro")
    from numpyro.infer.util import log_density

    agent = NKFinderAgent(_problem())
    values = {"model__0__value": 2.6, "model__1__A": 2.0, "model__1__E0": 1.9, "model__1__B": 0.3, "d_film": 1.4e-7}
    ld, _ = log_density(agent.numpyro_model(), (), {}, values)
    expected = agent.log_likelihood_jax(values) + agent.log_prior(dict(TRUE_POINT))
    assert float(ld) == pytest.approx(float(expected), rel=1e-9)
