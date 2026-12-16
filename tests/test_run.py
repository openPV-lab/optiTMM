import numpy as np
import pytest

from optitmm import Layer, MaterialError, Run, Stack
from optitmm.constants import Q
from optitmm.run import wavelength_range

WL = wavelength_range(350e-9, 1000e-9, 5e-9)


def opv_stack():
    return Stack(
        [Layer("Glass", 1e-3, coherent=False), Layer("TCO", 110e-9), Layer("Absorber", 150e-9),
         Layer("Metal", 100e-9)],
        incident="Air", exit="Air",
    )


def test_stack_names_and_reverse():
    s = Stack([Layer("TCO", 1e-7), Layer("Absorber", 1e-7), Layer("TCO", 2e-7)])
    assert s.names == ("TCO", "Absorber", "TCO_2")
    r = s.reversed()
    assert r.names == ("TCO_2", "Absorber", "TCO")
    assert r.reversed().names == s.names
    assert s.with_thickness("TCO_2", 5e-8).layers[2].thickness == 5e-8
    with pytest.raises(ValueError, match="metres"):
        Layer("TCO", 110)


def test_energy_and_jsc_consistency(data_dir):
    run = Run(opv_stack(), WL, materials_dir=data_dir, subcells={"cell": ["Absorber"]})
    res = run.solve()
    np.testing.assert_allclose(res.R + res.T + res.A.sum(0), 1.0, atol=1e-12)
    # Integrating G(x) over the absorber gives Jsc_max / q.
    x = np.linspace(0, 150e-9, 4001)
    G = res.generation("Absorber", x)
    np.testing.assert_allclose(Q * np.trapezoid(G, x), res.jsc_layers["Absorber"], rtol=1e-6)
    assert res.jsc_subcells["cell"] == pytest.approx(res.jsc_layers["Absorber"])
    para = sum(v for k, v in res.jsc_layers.items() if k != "Absorber")
    assert res.jsc_parasitic == pytest.approx(para)
    assert 0 < res.jsc_layers["Absorber"] < 1000  # A/m^2, i.e. < 100 mA/cm^2


def test_generation_profile_grid(data_dir):
    run = Run(opv_stack(), WL, materials_dir=data_dir, subcells={"cell": ["Absorber"]}, points_per_layer=50)
    res = run.solve()
    x, G = res.generation_profile("cell")
    assert x.size == 50 and x[0] > 0 and x[-1] < 150e-9
    np.testing.assert_allclose(Q * np.sum(G) * 150e-9 / 50, res.jsc_subcells["cell"], rtol=1e-3)
    run2 = Run(opv_stack(), WL, materials_dir=data_dir, subcells={"cell": ["Absorber"]}, profile_step=1e-9)
    x2, _ = run2.solve().generation_profile("cell")
    assert x2.size == 150


def test_incoherent_layer_generation_consistent(data_dir):
    """Thick Si wafer (incoherent) in a tandem-like stack: G integrates to Jsc_max."""
    stack = Stack([Layer("TCO", 80e-9), Layer("Absorber", 400e-9), Layer("TCO", 20e-9),
                   Layer("Si", 150e-6, coherent=False), Layer("Metal", 200e-9)])
    run = Run(stack, WL, materials_dir=data_dir,
              subcells={"top": ["Absorber"], "bottom": ["Si"]})
    res = run.solve()
    np.testing.assert_allclose(res.R + res.T + res.A.sum(0), 1.0, atol=1e-12)
    x = np.linspace(0, 150e-6, 200001)
    G = res.generation("Si", x)
    np.testing.assert_allclose(Q * np.trapezoid(G, x), res.jsc_layers["Si"], rtol=1e-4)
    assert res.current_mismatch == pytest.approx(abs(res.jsc_subcells["top"] - res.jsc_subcells["bottom"]))


def test_back_illumination_matches_reversed_stack(data_dir):
    stack = opv_stack()
    back = Run(stack, WL, materials_dir=data_dir, illumination_side="back", angle_deg=20).solve()
    rev = Run(stack.reversed(), WL, materials_dir=data_dir, angle_deg=20).solve()
    np.testing.assert_allclose(back.R, rev.R)
    for name in stack.names:
        np.testing.assert_allclose(back.absorptance[name], rev.absorptance[name], atol=1e-14)
    x = np.linspace(0, 150e-9, 7)
    np.testing.assert_allclose(back.generation("Absorber", x), rev.generation("Absorber", 150e-9 - x),
                               rtol=1e-9)


def test_symmetric_lossless_stack_front_equals_back(data_dir):
    stack = Stack([Layer("Glass", 2e-7), Layer({"n": 2.3}, 1e-7, name="hi"), Layer("Glass", 3e-7)])
    f = Run(stack, WL, materials_dir=data_dir, illumination=None).solve()
    b = Run(stack, WL, materials_dir=data_dir, illumination=None, illumination_side="back").solve()
    np.testing.assert_allclose(f.T, b.T, atol=1e-12)
    np.testing.assert_allclose(f.R, b.R, atol=1e-12)


def test_sweep_matches_individual_solves(data_dir):
    run = Run(opv_stack(), WL, materials_dir=data_dir, subcells={"cell": ["Absorber"]})
    values = np.array([80e-9, 150e-9, 220e-9])
    sweep = run.run_sweep("Absorber", values)
    for v, j in zip(values, sweep.jsc_subcells["cell"]):
        single = Run(opv_stack().with_thickness("Absorber", v), WL, materials_dir=data_dir,
                     subcells={"cell": ["Absorber"]}).solve()
        assert j == pytest.approx(single.jsc_subcells["cell"], rel=1e-10)


def test_run_sweep_defaults_to_the_runs_own_sweep(data_dir):
    from optitmm.run import SweepSpec
    values = np.array([80e-9, 150e-9])
    run = Run(opv_stack(), WL, materials_dir=data_dir, sweep=SweepSpec("Absorber", values))
    default, explicit = run.run_sweep(), run.run_sweep("Absorber", values)
    np.testing.assert_array_equal(default.R, explicit.R)
    assert default.layer == "Absorber"
    np.testing.assert_array_equal(run.run_sweep(thicknesses=values[:1]).R, explicit.R[:1])
    with pytest.raises(ValueError, match="needs a layer"):
        Run(opv_stack(), WL, materials_dir=data_dir).run_sweep()


def test_check_passive_flags_absorptance_above_one():
    from optitmm.run import IncoherentApproximationWarning, check_passive
    stack = opv_stack()
    ok = np.zeros((1, 4, 3))
    assert check_passive(stack, np.full(3, 0.1), np.full(3, 0.1), ok)
    bad = ok.copy()
    bad[0, 2, 1] = 1.01
    with pytest.warns(IncoherentApproximationWarning):
        assert not check_passive(stack, np.full(3, 0.1), np.full(3, 0.1), bad)


def test_avt_and_lue(data_dir):
    stack = Stack([Layer("TCO", 100e-9), Layer("Absorber", 60e-9), Layer("TCO", 100e-9, name="top")],
                  incident="Air", exit="Glass")
    res = Run(stack, WL, materials_dir=data_dir, photopic="photopic", subcells={"c": ["Absorber"]}).solve()
    assert 0 < res.avt < 1
    assert res.lue == pytest.approx(res.jsc_subcells["c"] * res.avt)


def test_optics_only_without_spectrum(data_dir):
    (data_dir / "AM15G.txt").unlink()
    res = Run(opv_stack(), WL, materials_dir=data_dir).solve()
    assert not res.has_illumination
    with pytest.raises(MaterialError):
        res.jsc_layers
    with pytest.raises(MaterialError, match="not found"):
        Run(opv_stack(), WL, materials_dir=data_dir, illumination="mylamp").solve()


def test_validation_errors(data_dir):
    with pytest.raises(MaterialError, match="tabulated"):
        Run(opv_stack(), wavelength_range(200e-9, 800e-9, 10e-9), materials_dir=data_dir).solve()
    with pytest.raises(ValueError, match="contiguous"):
        Run(opv_stack(), WL, materials_dir=data_dir, subcells={"x": ["TCO", "Metal"]})
    with pytest.raises(MaterialError, match="non-absorbing"):
        Run(Stack([Layer("Glass", 1e-7)], incident="Metal"), WL, materials_dir=data_dir).solve()


def test_float32_mode_runs(data_dir):
    import jax

    import optitmm

    optitmm.use_float32()
    try:
        res = Run(opv_stack(), WL, materials_dir=data_dir).solve()
        assert res.R.dtype == np.float32
        np.testing.assert_allclose(res.R + res.T + res.A.sum(0), 1.0, atol=1e-4)
    finally:
        optitmm.use_float64()
    assert jax.config.jax_enable_x64
