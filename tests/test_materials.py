import numpy as np
import pytest

from optitmm import (ConstantMaterial, DispersionModel, MaterialError, MaterialLibrary, load_nk_file,
                     write_nk_file)


def test_load_and_interpolate(data_dir):
    mat = load_nk_file(data_dir / "nk_Glass.txt")
    assert mat.name == "Glass"
    np.testing.assert_allclose(mat.nk(np.array([500e-9, 502.5e-9])), 1.52)


def test_out_of_range_raises_unless_extrapolate(data_dir):
    mat = load_nk_file(data_dir / "nk_Glass.txt")
    with pytest.raises(MaterialError, match="extrapolate"):
        mat.nk(np.array([250e-9]))
    mat = load_nk_file(data_dir / "nk_Glass.txt", extrapolate=True)
    np.testing.assert_allclose(mat.nk(np.array([250e-9, 2e-6])), 1.52)


def test_nm_wavelengths_rejected(tmp_path):
    (tmp_path / "nk_X.txt").write_text("lambda n k\n300 1.5 0\n400 1.5 0\n")
    with pytest.raises(MaterialError, match="SI units"):
        load_nk_file(tmp_path / "nk_X.txt")


def test_header_columns_required(tmp_path):
    (tmp_path / "nk_X.txt").write_text("wl n\n3e-7 1.5\n4e-7 1.5\n")
    with pytest.raises(MaterialError, match="header"):
        load_nk_file(tmp_path / "nk_X.txt")


def test_roundtrip_write(tmp_path):
    wl = np.linspace(400e-9, 800e-9, 5)
    write_nk_file(tmp_path / "nk_Y.txt", wl, 1.7 + 0.2j * np.ones(5))
    np.testing.assert_allclose(load_nk_file(tmp_path / "nk_Y.txt").nk(wl), 1.7 + 0.2j)


def test_library_resolution(data_dir):
    lib = MaterialLibrary(data_dir)
    assert lib.resolve("Glass").name == "Glass"
    assert isinstance(lib.resolve("Air"), ConstantMaterial)
    assert lib.resolve({"n": 2.0, "k": 0.1}).nk(np.array([5e-7]))[0] == 2.0 + 0.1j
    assert lib.resolve({"name": "Glass", "extrapolate": True}).extrapolate
    assert lib.resolve({"file": "nk_Glass.txt"}).name == "Glass"
    with pytest.raises(MaterialError, match="not found"):
        lib.resolve("Unobtainium")


def test_dispersion_terms():
    wl = np.linspace(300e-9, 1500e-9, 50)
    cauchy = DispersionModel.from_spec([{"term": "cauchy", "A": 1.5, "B": 0.01}])
    np.testing.assert_allclose(cauchy.nk(wl), 1.5 + 0.01 / (wl * 1e6) ** 2)
    sell = DispersionModel.from_spec([{"term": "eps_inf", "value": 1.0},
                                      {"term": "sellmeier", "B": [1.0], "C": [0.01]}])
    lam2 = (wl * 1e6) ** 2
    np.testing.assert_allclose(sell.nk(wl), np.sqrt(1 + lam2 / (lam2 - 0.01)))
    for spec in ([{"term": "eps_inf", "value": 2.0}, {"term": "lorentz", "A": 1.0, "E0": 3.0, "C": 0.3}],
                 [{"term": "eps_inf", "value": 1.0}, {"term": "drude", "Ep": 2.0, "Gamma": 0.1}]):
        nk = np.asarray(DispersionModel.from_spec(spec).nk(wl))
        assert np.all(nk.imag >= 0) and np.all(np.isfinite(nk))


def test_lorentz_is_kramers_kronig_consistent():
    """eps1 - eps_inf = (2/pi) P int E' eps2(E') / (E'^2 - E^2) dE'."""
    model = DispersionModel.from_spec([{"term": "lorentz", "A": 1.0, "E0": 3.0, "C": 0.5}])
    E = np.linspace(0.0, 400.0, 400001)[1:]
    eps = np.asarray(model.eps(1239.84198e-9 / E))
    for E0 in (1.5, 2.5, 4.0):
        e2_0 = np.interp(E0, E, eps.imag)
        # Subtract the singularity (P int_0^inf dE/(E^2 - E0^2) = 0) and add the truncated tail.
        with np.errstate(invalid="ignore", divide="ignore"):
            regular = (E * eps.imag - E0 * e2_0) / (E**2 - E0**2)
        regular = np.where(np.isfinite(regular), regular, 0.0)  # one removable point
        kk = 2 / np.pi * (np.trapezoid(regular, E) - E0 * e2_0 / E[-1])
        exact = np.interp(E0, E, eps.real)
        assert abs(kk - exact) < 2e-3 * abs(exact)


def test_unknown_term_and_bad_params():
    with pytest.raises(MaterialError, match="Unknown dispersion term"):
        DispersionModel.from_spec([{"term": "nope"}])
    with pytest.raises(MaterialError, match="missing"):
        DispersionModel.from_spec([{"term": "lorentz", "A": 1}])


def test_kk_matrix_reproduces_lorentz():
    """Numerical KK of the Lorentz eps2 on the model grid matches its analytic eps1."""
    from optitmm.kk import MODEL_GRID, kk_matrix

    lor = DispersionModel.from_spec([{"term": "lorentz", "A": 1.0, "E0": 3.0, "C": 0.5}])
    E_t = np.linspace(0.5, 6.0, 40)
    eps_t = np.asarray(lor.eps(1239.84198e-9 / E_t))
    eps_grid = np.asarray(lor.eps(1239.84198e-9 / MODEL_GRID))
    eps1 = kk_matrix(MODEL_GRID, E_t) @ eps_grid.imag
    np.testing.assert_allclose(eps1, eps_t.real, atol=2e-3)


def test_kk_of_k_gives_n_for_refractive_index():
    """n - 1 = KK[k] for a causal N = sqrt(eps) (used by the KK refinement)."""
    from optitmm.kk import kk_matrix

    model = DispersionModel.from_spec([{"term": "eps_inf", "value": 1.0},
                                       {"term": "lorentz", "A": 1.5, "E0": 2.5, "C": 0.4}])
    E = np.concatenate([np.arange(0.01, 10, 0.002), np.arange(10, 200, 0.1)])
    nk = np.asarray(model.nk(1239.84198e-9 / E))
    E_t = np.linspace(1.0, 4.0, 13)
    n_t = np.asarray(model.nk(1239.84198e-9 / E_t)).real
    np.testing.assert_allclose(1 + kk_matrix(E, E_t) @ nk.imag, n_t, atol=2e-3)


@pytest.mark.parametrize("spec", [
    [{"term": "eps_inf", "value": 2.0}, {"term": "tauc_lorentz", "A": 60, "E0": 3.5, "C": 1.0, "Eg": 1.6}],
    [{"term": "eps_inf", "value": 2.0},
     {"term": "cody_lorentz", "A": 60, "E0": 3.5, "C": 1.0, "Eg": 1.6, "Ep": 1.0, "Et": 1.8, "Eu": 0.05}],
    [{"term": "eps_inf", "value": 2.5}, {"term": "gaussian", "A": 2.0, "E0": 1.8, "B": 0.2}],
])
def test_kk_terms_physical(spec):
    wl = np.linspace(300e-9, 1600e-9, 200)
    model = DispersionModel.from_spec(spec)
    nk = np.asarray(model.nk(wl))
    E = 1239.84198e-9 / wl
    assert np.all(np.isfinite(nk)) and np.all(nk.imag >= -1e-12)
    # Far below the absorption, k vanishes and n exceeds sqrt(eps_inf) (normal dispersion).
    low = E < 1.0
    assert np.all(nk.imag[low] < 1e-3)
    assert np.all(nk.real[low] > np.sqrt(spec[0]["value"]))


def test_kk_model_is_differentiable():
    import jax

    model = DispersionModel.from_spec([{"term": "eps_inf", "value": 2.5},
                                       {"term": "gaussian", "A": 2.0, "E0": 1.8, "B": 0.2}])
    wl = np.linspace(500e-9, 900e-9, 20)

    def f(a):
        p = model.params()
        p[1]["A"] = a
        return model.nk(wl, p).real.sum()

    g = jax.grad(f)(2.0)
    fd = (f(2.0 + 1e-6) - f(2.0 - 1e-6)) / 2e-6
    np.testing.assert_allclose(g, fd, rtol=1e-6)
