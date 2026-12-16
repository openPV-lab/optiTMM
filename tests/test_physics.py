"""Physics validation of the optical core against closed-form optics and exact symmetries.

These tests do not use a second transfer-matrix code as the reference (that is
test_core.py, against Byrnes' tmm): they check optiTMM against textbook formulas
written out independently in tests/analytic.py, and against rules every passive,
reciprocal, linear stack must obey. docs/source/validation.md explains each test, with
references and figures (docs/scripts/make_validation_figures.py).
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tmm

import analytic as an
import optitmm  # noqa: F401  (float64)
from optitmm import Layer, Run, Stack
from optitmm.constants import HC_EV_M
from optitmm.core import profile, solve_arrays, solve_arrays_jit
from optitmm.run import IncoherentApproximationWarning

RNG = np.random.default_rng(2024)
WL = np.array([450e-9, 633e-9, 900e-9])
ONE = np.ones(WL.size)


def solve(layers, d, n_in, n_out, angle=0.0, pol="s", incoherent=None, wl=WL):
    """Layers given as one complex index per layer (dispersionless) or (L, W) arrays."""
    wl = np.atleast_1d(wl)
    n = np.array([np.broadcast_to(np.asarray(x, complex), wl.shape) for x in layers], complex).reshape(
        len(layers), wl.size)
    inc = tuple(incoherent) if incoherent is not None else (False,) * len(layers)
    one = np.ones(wl.size)
    return solve_arrays(n, np.asarray(d, float), n_in * one, n_out * one, wl, angle, inc, pol)


def random_stack(L, kmax=0.5, dmin=10e-9, dmax=300e-9):
    n = 1.2 + 2.0 * RNG.random((L, WL.size)) + 1j * kmax * RNG.random((L, WL.size))
    d = dmin + (dmax - dmin) * RNG.random(L)
    return n, d


def arr(x):
    return np.asarray(x)


# ---------------------------------------------------------------------------
# 1. Single interface: Fresnel, Brewster, total internal reflection
# ---------------------------------------------------------------------------

INTERFACES = [(1.0, 1.5), (1.5, 1.0), (1.0, 3.9 + 0.02j), (1.0, 0.05 + 4.0j), (1.33, 2.4 + 0.3j)]


@pytest.mark.parametrize("pol", ["s", "p"])
@pytest.mark.parametrize("n1,n2", INTERFACES)
def test_single_interface_matches_fresnel(pol, n1, n2):
    """A layer of the exit material is just more exit medium: R, T are the Fresnel values."""
    for theta in np.linspace(0, 1.55, 12):
        res = solve([n2], [137e-9], n1, n2, theta, pol)
        R, T = an.interface_RT(pol, n1, n2, theta)
        np.testing.assert_allclose(arr(res.R), R, atol=1e-13)
        if np.imag(n2) == 0:
            np.testing.assert_allclose(arr(res.T), T, atol=1e-13)


@pytest.mark.parametrize("n1,n2", [(1.0, 1.5), (1.5, 1.0), (1.0, 3.5)])
def test_brewster_angle_p_reflection_vanishes(n1, n2):
    res = solve([n2], [100e-9], n1, n2, an.brewster(n1, n2), "p")
    assert np.max(arr(res.R)) < 1e-28
    assert np.min(arr(solve([n2], [100e-9], n1, n2, an.brewster(n1, n2), "s").R)) > 1e-3


def test_normal_incidence_s_equals_p_and_unpolarized_is_mean():
    n, d = random_stack(4)
    s = solve_arrays(n, d, ONE, 1.5 * ONE, WL, 0.0, (False,) * 4, "s")
    p = solve_arrays(n, d, ONE, 1.5 * ONE, WL, 0.0, (False,) * 4, "p")
    np.testing.assert_allclose(arr(s.R), arr(p.R), atol=1e-14)
    np.testing.assert_allclose(arr(s.A), arr(p.A), atol=1e-14)
    u = solve_arrays(n, d, ONE, 1.5 * ONE, WL, 0.7, (False,) * 4, "unpolarized")
    s = solve_arrays(n, d, ONE, 1.5 * ONE, WL, 0.7, (False,) * 4, "s")
    p = solve_arrays(n, d, ONE, 1.5 * ONE, WL, 0.7, (False,) * 4, "p")
    np.testing.assert_allclose(arr(u.R), 0.5 * (arr(s.R) + arr(p.R)), atol=1e-15)
    np.testing.assert_allclose(arr(u.A), 0.5 * (arr(s.A) + arr(p.A)), atol=1e-15)


def test_grazing_incidence_reflects_everything():
    n, d = random_stack(3)
    for pol in ("s", "p"):
        res = solve_arrays(n, d, ONE, 1.5 * ONE, WL, np.deg2rad(89.999), (False,) * 3, pol)
        assert np.min(arr(res.R)) > 0.999


@pytest.mark.parametrize("pol", ["s", "p"])
@pytest.mark.parametrize("incoherent", [(False, False), (True, False)])
def test_total_internal_reflection(pol, incoherent):
    """Beyond the critical angle into air, a lossless stack reflects everything: R = 1, T = A = 0,
    even when some films are themselves evanescent (n = 1.3 < n_glass sin(theta))."""
    theta = an.critical(1.5, 1.0) + 0.2
    d = [3e-6 if incoherent[0] else 80e-9, 120e-9]
    res = solve([2.0, 1.3], d, 1.5, 1.0, theta, pol, incoherent)
    np.testing.assert_allclose(arr(res.R), 1.0, atol=1e-13)
    np.testing.assert_allclose(arr(res.T), 0.0, atol=1e-13)
    np.testing.assert_allclose(arr(res.A), 0.0, atol=1e-13)
    for field in res:
        assert np.all(np.isfinite(arr(field)))


@pytest.mark.parametrize("pol", ["s", "p"])
def test_attenuated_total_reflection_matches_byrnes_including_fields(pol):
    """Absorbing film under TIR (ATR geometry): R + A = 1 and fields agree with tmm."""
    theta = an.critical(1.5, 1.0) + 0.15
    n = np.array([[2.0 + 0.2j] * WL.size, [1.2 + 0.0j] * WL.size])
    d = np.array([40e-9, 90e-9])
    res = solve_arrays(n, d, 1.5 * ONE, ONE, WL, theta, (False, False), pol)
    np.testing.assert_allclose(arr(res.R) + arr(res.A).sum(0), 1.0, atol=1e-13)
    assert np.min(arr(res.A)[0]) > 1e-3
    for w in range(WL.size):
        ref = tmm.coh_tmm(pol, [1.5, *n[:, w], 1.0], [np.inf, *d, np.inf], theta, WL[w])
        np.testing.assert_allclose(arr(res.R)[w], ref["R"], atol=1e-13)
        np.testing.assert_allclose(arr(res.A)[:, w], tmm.absorp_in_each_layer(ref)[1:-1], atol=1e-13)
        for layer in range(2):
            x = np.linspace(0, d[layer], 5)
            e = profile(res.e_f[layer], res.e_b[layer], res.e_x[layer], res.alpha[layer], res.q[layer],
                        d[layer], x)
            pr = [tmm.position_resolved(layer + 1, xi, ref) for xi in x]
            expected = [abs(p["Ex"]) ** 2 + abs(p["Ey"]) ** 2 + abs(p["Ez"]) ** 2 for p in pr]
            np.testing.assert_allclose(arr(e)[:, w], expected, rtol=1e-9)


@pytest.mark.parametrize("gap", [30e-9, 150e-9, 400e-9, 1.5e-6])
def test_frustrated_total_internal_reflection(gap):
    """Glass | air gap | glass beyond the critical angle: the optical tunnelling formula."""
    theta = 0.9
    res = solve([1.0], [gap], 1.5, 1.5, theta, "s")
    np.testing.assert_allclose(arr(res.T), an.ftir_T_s(1.5, 1.0, gap, WL, theta), rtol=1e-10, atol=1e-300)
    np.testing.assert_allclose(arr(res.R + res.T), 1.0, atol=1e-13)


def test_incoherent_evanescent_layer_blocks_light():
    """An incoherent layer has no phase, so it cannot tunnel: R = 1, T = 0 (and nothing is NaN)."""
    res = solve([1.0], [200e-9], 1.5, 1.5, 0.9, "s", incoherent=(True,))
    np.testing.assert_allclose(arr(res.R), 1.0, atol=1e-14)
    np.testing.assert_allclose(arr(res.T), 0.0, atol=1e-14)


# ---------------------------------------------------------------------------
# 2. Thin films: Airy summation, Fabry-Perot, anti-reflection, Bragg mirror
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pol", ["s", "p"])
@pytest.mark.parametrize("n_film", [2.2, 1.0, 2.0 + 0.5j, 0.2 + 3.0j])
@pytest.mark.parametrize("theta", [0.0, 0.5, 1.2])
def test_single_film_matches_airy_formula(pol, n_film, theta):
    """Covers propagating, evanescent (n = 1 beyond critical), absorbing and metallic films."""
    R, T = an.airy_slab(pol, 1.5, n_film, 1.33, 150e-9, WL, theta)
    res = solve([n_film], [150e-9], 1.5, 1.33, theta, pol)
    np.testing.assert_allclose(arr(res.R), R, atol=1e-13)
    np.testing.assert_allclose(arr(res.T), T, atol=1e-13)


def test_fabry_perot_transmission():
    wl = np.linspace(400e-9, 900e-9, 301)
    res = solve([2.0], [500e-9], 1.0, 1.0, 0.0, "s", wl=wl)
    np.testing.assert_allclose(arr(res.T), an.fabry_perot_T(2.0, 500e-9, wl), atol=1e-13)


def test_quarter_wave_antireflection_coating():
    """n1 = sqrt(n0 ns), d = lambda0 / (4 n1): zero reflectance at lambda0 (normal incidence)."""
    wl0, ns = 600e-9, 2.25
    n1 = np.sqrt(ns)
    res = solve([n1], [wl0 / (4 * n1)], 1.0, ns, 0.0, "s", wl=np.array([wl0]))
    assert float(res.R[0]) < 1e-28
    bare = (ns - 1) ** 2 / (ns + 1) ** 2
    off = solve([n1], [wl0 / (4 * n1)], 1.0, ns, 0.0, "s", wl=np.array([450e-9, 800e-9]))
    assert np.all(arr(off.R) < bare)


def test_bragg_mirror_peak_and_stop_band():
    """(HL)^N quarter-wave stack: peak R from the admittance formula; stop band from Bloch's theorem."""
    wl0, nH, nL, ns, N = 600e-9, 2.3, 1.45, 1.52, 8
    layers = [nH, nL] * N
    d = [wl0 / (4 * nH), wl0 / (4 * nL)] * N
    peak = solve(layers, d, 1.0, ns, 0.0, "s", wl=np.array([wl0]))
    np.testing.assert_allclose(float(peak.R[0]), an.bragg_peak_R(1.0, ns, nH, nL, N), rtol=1e-12)

    lo, hi = an.bragg_band_edges(wl0, nH, nL)
    wl = np.linspace(450e-9, 850e-9, 801)
    half_trace = np.array([an.bloch_trace([nH, nL], d[:2], w).real for w in wl])
    inside = np.abs(half_trace) > 1
    # Bloch band edges coincide with the closed-form quarter-wave edges.
    assert wl[inside].min() == pytest.approx(lo, abs=1e-9)
    assert wl[inside].max() == pytest.approx(hi, abs=1e-9)
    # A long stack reflects (almost) everything inside the band, much less outside it.
    long = solve([nH, nL] * 25, [wl0 / (4 * nH), wl0 / (4 * nL)] * 25, 1.0, ns, 0.0, "s", wl=wl)
    deep = np.abs(half_trace) > 1.01
    assert np.min(arr(long.R)[deep]) > 0.999
    assert np.mean(arr(long.R)[~inside]) < 0.5


def test_thick_incoherent_slab_matches_beer_lambert_series():
    """1 mm weakly absorbing slab in air: the summed incoherent multiple reflections."""
    k = 2e-5
    for n in (1.5, 3.5):
        res = solve([n + 1j * k], [1e-3], 1.0, 1.0, 0.0, "s", incoherent=(True,))
        R, T, A = an.thick_slab_RTA(1.0, n, k, 1e-3, WL)
        np.testing.assert_allclose(arr(res.R), R, atol=1e-9)
        np.testing.assert_allclose(arr(res.T), T, atol=1e-9)
        np.testing.assert_allclose(arr(res.A)[0], A, atol=1e-9)


# ---------------------------------------------------------------------------
# 3. Exact rules: reciprocity and invariances
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pol", ["s", "p"])
@pytest.mark.parametrize("incoherent", [(False,) * 4, (False, True, False, False)])
def test_transmission_reciprocity(pol, incoherent):
    """T is the same in both directions for any linear, reciprocal stack, absorbing or not
    (Potton 2004). R is not, once something absorbs."""
    n, d = random_stack(4, kmax=0.4)
    d[1] = 3e-6 if incoherent[1] else d[1]
    n_in, n_out, theta = 1.0, 1.7, 0.6
    theta_out = np.arcsin(n_in * np.sin(theta) / n_out)
    f = solve_arrays(n, d, n_in * ONE, n_out * ONE, WL, theta, incoherent, pol)
    b = solve_arrays(n[::-1], d[::-1], n_out * ONE, n_in * ONE, WL, theta_out, incoherent[::-1], pol)
    np.testing.assert_allclose(arr(f.T), arr(b.T), atol=1e-14)
    assert np.max(np.abs(arr(f.R) - arr(b.R))) > 1e-3


def test_zero_thickness_layer_is_invisible():
    n, d = random_stack(3)
    ref = solve_arrays(n, d, ONE, 1.5 * ONE, WL, 0.4, (False,) * 3, "p")
    metal = np.full((1, WL.size), 0.1 + 4.0j)
    n2 = np.concatenate([n[:1], metal, n[1:]])
    d2 = np.concatenate([d[:1], [0.0], d[1:]])
    res = solve_arrays(n2, d2, ONE, 1.5 * ONE, WL, 0.4, (False,) * 4, "p")
    np.testing.assert_allclose(arr(res.R), arr(ref.R), atol=1e-14)
    np.testing.assert_allclose(arr(res.T), arr(ref.T), atol=1e-14)
    np.testing.assert_allclose(arr(res.A)[[0, 2, 3]], arr(ref.A), atol=1e-14)
    np.testing.assert_allclose(arr(res.A)[1], 0.0, atol=1e-14)


def test_splitting_a_layer_changes_nothing():
    n, d = random_stack(3)
    ref = solve_arrays(n, d, ONE, 1.5 * ONE, WL, 0.4, (False,) * 3, "s")
    split = 0.37 * d[1]
    n2 = np.concatenate([n[:2], n[1:]])
    d2 = np.array([d[0], split, d[1] - split, d[2]])
    res = solve_arrays(n2, d2, ONE, 1.5 * ONE, WL, 0.4, (False,) * 4, "s")
    np.testing.assert_allclose(arr(res.R), arr(ref.R), atol=1e-14)
    np.testing.assert_allclose(arr(res.A)[1] + arr(res.A)[2], arr(ref.A)[1], atol=1e-14)
    x = np.linspace(0, d[1], 9)
    whole = arr(profile(ref.c_f[1], ref.c_b[1], ref.c_x[1], ref.alpha[1], ref.q[1], d[1], x))
    left = x <= split
    a = arr(profile(res.c_f[1], res.c_b[1], res.c_x[1], res.alpha[1], res.q[1], split, x[left]))
    b = arr(profile(res.c_f[2], res.c_b[2], res.c_x[2], res.alpha[2], res.q[2], d[1] - split, x[~left] - split))
    np.testing.assert_allclose(np.concatenate([a, b]), whole, rtol=1e-11)


def test_index_matched_layer_is_invisible():
    """A layer with the incident medium's index only moves the stack: R, T and A are unchanged."""
    n, d = random_stack(3)
    ref = solve_arrays(n, d, 1.4 * ONE, 1.5 * ONE, WL, 0.5, (False,) * 3, "p")
    n2 = np.concatenate([np.full((1, WL.size), 1.4 + 0j), n])
    res = solve_arrays(n2, np.concatenate([[321e-9], d]), 1.4 * ONE, 1.5 * ONE, WL, 0.5, (False,) * 4, "p")
    np.testing.assert_allclose(arr(res.R), arr(ref.R), atol=1e-14)
    np.testing.assert_allclose(arr(res.A)[1:], arr(ref.A), atol=1e-14)


@pytest.mark.parametrize("theta", [0.0, 0.6])
def test_adding_one_optical_wavelength_changes_nothing(theta):
    """A lossless layer thickened by lambda / (n cos theta) adds a 2 pi phase: same R, T, A."""
    n, d = random_stack(3)
    n[1] = n[1].real
    for w, wl in enumerate(WL):
        nc = np.sqrt(n[1, w] ** 2 - np.sin(theta) ** 2).real
        d2 = d.copy()
        d2[1] += wl / nc
        a = solve_arrays(n[:, w:w + 1], d, ONE[:1], 1.5 * ONE[:1], WL[w:w + 1], theta, (False,) * 3, "p")
        b = solve_arrays(n[:, w:w + 1], d2, ONE[:1], 1.5 * ONE[:1], WL[w:w + 1], theta, (False,) * 3, "p")
        np.testing.assert_allclose(arr(b.R), arr(a.R), atol=1e-12)
        np.testing.assert_allclose(arr(b.A)[[0, 2]], arr(a.A)[[0, 2]], atol=1e-12)


# ---------------------------------------------------------------------------
# 4. Coherent -> incoherent limit
# ---------------------------------------------------------------------------


def _phase_averaged(n, d, slab, theta, pol, M=256):
    """Coherent results averaged over one round-trip phase period of the slab, per wavelength."""
    out = []
    for w, wl in enumerate(WL):
        nc = np.sqrt(n[slab, w] ** 2 - np.sin(theta) ** 2)
        period = wl / (2 * nc.real)
        ds = d[slab] + period * (np.arange(M) / M - 0.5)

        def one(t, w=w):
            return solve_arrays(n[:, w:w + 1], jnp.asarray(d).at[slab].set(t), ONE[:1], 1.5 * ONE[:1],
                                WL[w:w + 1], theta, (False,) * n.shape[0], pol)

        r = jax.vmap(one)(jnp.asarray(ds))
        out.append((float(r.R.mean()), float(r.T.mean()), arr(r.A.mean(0))[:, 0]))
    return out


@pytest.mark.parametrize("pol", ["s", "p"])
@pytest.mark.parametrize("k_slab,d_slab,tol", [(0.0, 5e-6, 1e-12), (1.0 * 633e-9 / (4 * np.pi * 5e-3), 5e-3, 1e-6)])
def test_incoherent_layer_is_the_phase_average_of_coherent(pol, k_slab, d_slab, tol):
    """Averaging the coherent solution over the slab's round-trip phase reproduces the incoherent
    result (Katsidis & Siapkas 2002). Exact for a lossless slab. For an absorbing slab the
    thickness scan also changes exp(-alpha d) by alpha*period, so the check is done on a 5 mm
    slab with alpha*d ~ 1, where that bias is below 1e-7."""
    n = np.array([[2.1 + 0.05j] * WL.size, [1.9 + 1j * k_slab] * WL.size, [2.1 + 0.05j] * WL.size])
    d = np.array([90e-9, d_slab, 70e-9])
    theta = 0.4
    inc = solve_arrays(n, d, ONE, 1.5 * ONE, WL, theta, (False, True, False), pol)
    for w, (R, T, A) in enumerate(_phase_averaged(n, d, 1, theta, pol)):
        assert R == pytest.approx(float(inc.R[w]), abs=tol)
        assert T == pytest.approx(float(inc.T[w]), abs=tol)
        np.testing.assert_allclose(A, arr(inc.A)[:, w], atol=tol)


# ---------------------------------------------------------------------------
# 5. Fields and absorption profiles
# ---------------------------------------------------------------------------


def test_tangential_field_is_continuous_and_matches_exit_field():
    """s-pol |E|^2 = |E_y|^2 is tangential, so continuous across every interface; in the lossless
    exit medium it equals |t|^2 = T Re(n0 cos0) / Re(n_out cos_out)."""
    n, d = random_stack(4)
    theta, n_out = 0.5, 1.5
    res = solve_arrays(n, d, ONE, n_out * ONE, WL, theta, (False,) * 4, "s")

    def E2(j, x):
        return arr(profile(res.e_f[j], res.e_b[j], res.e_x[j], res.alpha[j], res.q[j], d[j], np.array([x])))[0]

    for j in range(3):
        np.testing.assert_allclose(E2(j, d[j]), E2(j + 1, 0.0), rtol=1e-11)
    t2 = arr(res.T) * np.cos(theta) / np.sqrt(n_out**2 - np.sin(theta) ** 2)
    np.testing.assert_allclose(E2(3, d[3]), t2, rtol=1e-11)


@pytest.mark.parametrize("pol", ["s", "p"])
@pytest.mark.parametrize("incoherent", [(False,) * 3, (False, True, False)])
def test_absorption_profile_integrates_to_layer_absorptance(pol, incoherent):
    """Numerical quadrature of A(x) (independent of the closed-form layer integrals)."""
    from scipy.integrate import quad

    n, d = random_stack(3)
    if incoherent[1]:
        d[1] = 2e-6
    res = solve_arrays(n, d, ONE, 1.5 * ONE, WL, 0.5, incoherent, pol)
    for j in range(3):
        for w in range(WL.size):
            args = (res.c_f[j, w], res.c_b[j, w], res.c_x[j, w], res.alpha[j, w], res.q[j, w], d[j])
            f = lambda x: float(arr(profile(*args, np.array([x]))).ravel()[0])  # noqa: E731
            val = quad(f, 0, d[j], limit=200, epsabs=1e-14)[0]
            assert val == pytest.approx(float(res.A[j, w]), rel=1e-8, abs=1e-14)


def test_photon_balance_of_currents(data_dir):
    """q * photon flux splits exactly into reflected, transmitted and per-layer absorbed currents."""
    from optitmm.constants import Q
    from optitmm.run import trapezoid_weights

    stack = Stack([Layer("Glass", 1e-3, coherent=False), Layer("TCO", 100e-9), Layer("Absorber", 250e-9),
                   Layer("Metal", 100e-9)])
    wl = np.arange(300e-9, 1100e-9, 5e-9)
    res = Run(stack, wl, materials_dir=data_dir).solve()
    flux = res.photon_flux
    wts = trapezoid_weights(wl)
    total = Q * np.sum(wts * flux)
    parts = Q * np.sum(wts * flux * (res.R + res.T)) + sum(res.jsc_layers.values())
    assert parts == pytest.approx(total, rel=1e-12)
    assert 0 < res.jsc_layers["Absorber"] < total


# ---------------------------------------------------------------------------
# 6. Passivity on random stacks
# ---------------------------------------------------------------------------


def _random_batch(N, L, incoherent_thick=None):
    W = WL.size
    nr = 0.05 + 3.5 * RNG.random((N, L, W))
    metal = RNG.random((N, L, 1)) < 0.3
    nk = np.where(metal, 5 * RNG.random((N, L, W)), 0.5 * RNG.random((N, L, W)) ** 3)
    d = np.exp(np.log(1e-10) + np.log(1e5) * RNG.random((N, L)))  # 0.1 nm .. 10 um
    if incoherent_thick is not None:
        idx = [i for i, f in enumerate(incoherent_thick) if f]
        d[:, idx] = np.exp(np.log(3e-6) + np.log(1e-3 / 3e-6) * RNG.random((N, len(idx))))
    angle = 1.55 * RNG.random(N)
    n_in = 1 + 0.8 * RNG.random(N)
    n_out = 1 + 0.8 * RNG.random(N)
    return nr + 1j * nk, d, angle, n_in, n_out


@pytest.mark.parametrize("incoherent", [(False,) * 5, (False, True, False, False, True)])
def test_random_stacks_are_passive(incoherent):
    """2000 random stacks (dielectrics, metals, 0.1 nm .. 10 um, 0 .. 89 deg, total internal
    reflection included): R, T, A in [0, 1], every layer absorbs >= 0, and they sum to 1.
    Incoherent layers are drawn >= 3 um thick (see test_thin_absorbing_incoherent_layer_warns)."""
    n, d, angle, n_in, n_out = _random_batch(2000, 5, incoherent if any(incoherent) else None)
    f = jax.jit(jax.vmap(lambda n, d, a, i, o: solve_arrays(n, d, i * ONE, o * ONE, WL, a, incoherent,
                                                            "unpolarized")))
    res = f(n, d, angle, n_in, n_out)
    R, T, A = arr(res.R), arr(res.T), arr(res.A)
    assert np.all(np.isfinite(R)) and np.all(np.isfinite(T)) and np.all(np.isfinite(A))
    tol = 1e-12
    assert R.min() > -tol and R.max() < 1 + tol
    assert T.min() > -tol and T.max() < 1 + tol
    assert A.min() > -tol
    np.testing.assert_allclose(R + T + A.sum(1), 1.0, atol=1e-11)


def test_thin_incoherent_layer_breaks_the_approximation_and_is_solved_coherently():
    """A 5 nm absorbing layer treated incoherently gives R = -312 (tmm's inc_tmm agrees, so this
    is the method's limit, not a porting error). optiTMM therefore solves layers thinner than
    1 um coherently even when they are marked incoherent, and says so."""
    from optitmm.stack import MIN_INCOHERENT_THICKNESS

    assert MIN_INCOHERENT_THICKNESS == 1e-6
    theta = np.deg2rad(38.5)
    n = np.array([[0.15 + 0.35j], [2.4 + 0.1j]])
    d = np.array([5e-9, 20e-9])
    raw = solve_arrays(n, d, np.ones(1), np.array([1.5]), np.array([700e-9]), theta, (True, False), "s")
    ref = tmm.inc_tmm("s", [1, 0.15 + 0.35j, 2.4 + 0.1j, 1.5], [np.inf, 5e-9, 20e-9, np.inf],
                      ["i", "i", "c", "i"], theta, 700e-9)
    assert float(raw.R[0]) == pytest.approx(ref["R"], rel=1e-10) and ref["R"] < -300

    def stack(coherent):
        return Stack([Layer({"n": 0.15, "k": 0.35}, 5e-9, coherent=coherent, name="thin"),
                      Layer({"n": 2.4, "k": 0.1}, 20e-9, name="film")], incident="Air", exit={"n": 1.5})

    with pytest.warns(UserWarning, match="solved coherently"):
        marked = stack(False)
    assert marked.incoherent == (False, False)
    kw = dict(angle_deg=38.5, polarization="s", illumination=None)
    a = Run(marked, np.array([700e-9]), **kw).solve()
    b = Run(stack(True), np.array([700e-9]), **kw).solve()
    np.testing.assert_allclose(a.R, b.R, rtol=1e-14)
    assert 0 < a.R[0] < 1 and a.A.min() > 0


def test_thickness_override_and_sweep_apply_the_1um_rule(data_dir):
    stack = Stack([Layer("Glass", 2e-6, coherent=False), Layer("Absorber", 200e-9)])
    run = Run(stack, WL, materials_dir=data_dir, illumination=None)
    thin = run.solve(thicknesses=[500e-9, 200e-9])
    coherent = Run(Stack([Layer("Glass", 500e-9), Layer("Absorber", 200e-9)]), WL, materials_dir=data_dir,
                   illumination=None).solve()
    np.testing.assert_allclose(thin.R, coherent.R, rtol=1e-12)
    sweep = run.run_sweep("Glass", [500e-9, 2e-6])
    np.testing.assert_allclose(sweep.R[0], coherent.R, rtol=1e-12)
    np.testing.assert_allclose(sweep.R[1], run.solve().R, rtol=1e-12)


def test_non_passive_incoherent_result_warns():
    """Backstop: a lossless-ish n < 1 layer (as near a metal's plasma edge) can still give a
    non-physical incoherent result at 1.15 um; Run warns. With n >= 1, 80 000 random >= 1 um
    incoherent layers gave none (docs/source/validation.md)."""
    stack = Stack([Layer({"n": 1.923, "k": 0.0409}, 185e-9, name="film"),
                   Layer({"n": 0.309, "k": 6.44e-4}, 1.15e-6, coherent=False, name="slab")],
                  incident={"n": 1.0763}, exit="Air")
    run = Run(stack, np.array([700e-9]), angle_deg=np.rad2deg(0.3088), polarization="p", illumination=None)
    with pytest.warns(IncoherentApproximationWarning):
        res = run.solve()
    assert res.A.min() < -0.1 or res.R.max() > 1.1 or res.T.min() < -0.1


# ---------------------------------------------------------------------------
# 7. Differentiability
# ---------------------------------------------------------------------------


def _loss(nr, nk, d, angle, pol="unpolarized", incoherent=(False, True, False)):
    wl = jnp.array([480e-9, 720e-9])
    one = jnp.ones(2)
    r = solve_arrays(nr + 1j * nk, d, one, 1.5 * one, wl, angle, incoherent, pol)
    return jnp.sum(r.R) + jnp.sum(r.A[0]) + 2 * jnp.sum(r.A[2]) + 0.3 * jnp.sum(r.T)


def _grad_case():
    rng = np.random.default_rng(7)
    nr = jnp.asarray(1.4 + 1.2 * rng.random((3, 2)))
    nk = jnp.asarray(0.3 * rng.random((3, 2)))
    d = jnp.asarray([70e-9, 2e-6, 120e-9])
    return nr, nk, d


@pytest.mark.slow
def test_second_order_gradients_forward_and_reverse():
    """jax.test_util.check_grads: first and second derivatives, forward and reverse mode,
    w.r.t. thicknesses (nm), n, k and angle, through coherent and incoherent layers."""
    from jax.test_util import check_grads

    nr, nk, d = _grad_case()
    kw = dict(order=2, modes=["fwd", "rev"], atol=1e-5, rtol=1e-5)
    check_grads(lambda x: _loss(nr, nk, x * 1e-9, 0.5), (d * 1e9,), **kw)
    check_grads(lambda a, b: _loss(a, b, d, 0.5), (nr, nk), **kw)
    check_grads(lambda a: _loss(nr, nk, d, a), (jnp.asarray(0.5),), **kw)


def test_gradient_at_zero_extinction_matches_finite_differences():
    """Lossless layers sit on the k = 0 boundary of the usual fit bounds: the gradient there
    must be finite and equal the one-sided derivative from k > 0. (k < 0 is a gain medium, where
    the decaying-wave branch of n cos(theta) flips, so a central difference is not valid.)"""
    nr, _, d = _grad_case()
    k0 = jnp.zeros((3, 2))
    g = arr(jax.grad(lambda k: _loss(nr, k, d, 0.3))(k0))
    h = 1e-6
    for idx in [(0, 0), (1, 1), (2, 0)]:
        e = jnp.zeros((3, 2)).at[idx].set(h)
        fd = (-3 * _loss(nr, k0, d, 0.3) + 4 * _loss(nr, k0 + e, d, 0.3) - _loss(nr, k0 + 2 * e, d, 0.3)) / (2 * h)
        assert g[idx] == pytest.approx(float(fd), rel=1e-5, abs=1e-8)


@pytest.mark.parametrize("pol", ["s", "p"])
@pytest.mark.parametrize("offset", [-1e-4, 1e-4])
def test_angle_gradient_near_critical_angle(pol, offset):
    """dR/dtheta diverges like 1/sqrt at the critical angle itself (so the exact point gives
    NaN, as the true derivative is infinite). Just beside it, it must match finite differences."""
    crit = an.critical(1.5, 1.0)

    def f(a):
        r = solve_arrays(jnp.array([[2.0 + 0.1j]]), jnp.array([60e-9]), jnp.array([1.5 + 0j]), jnp.array([1.0 + 0j]),
                         jnp.array([633e-9]), a, (False,), pol)
        return r.R[0] + 0.5 * r.A[0, 0]

    a = crit + offset
    h = 1e-8
    fd = (f(a + h) - f(a - h)) / (2 * h)
    assert float(jax.grad(f)(a)) == pytest.approx(float(fd), rel=1e-5, abs=1e-6)


def test_jit_and_vmap_agree_with_eager():
    n, d = random_stack(3)
    inc = (False, True, False)
    d[1] = 2e-6
    eager = solve_arrays(n, d, ONE, 1.5 * ONE, WL, 0.4, inc, "unpolarized")
    jitted = solve_arrays_jit(n, d, ONE, 1.5 * ONE, WL, 0.4, inc, "unpolarized")
    for a, b in zip(eager, jitted):
        np.testing.assert_allclose(arr(a), arr(b), rtol=1e-12, atol=1e-14)
    angles = jnp.array([0.0, 0.4, 1.0])
    batched = jax.vmap(lambda a: solve_arrays(n, d, ONE, 1.5 * ONE, WL, a, inc, "s").R)(angles)
    for i, a in enumerate(angles):
        np.testing.assert_allclose(arr(batched[i]), arr(solve_arrays(n, d, ONE, 1.5 * ONE, WL, a, inc, "s").R),
                                   rtol=1e-12)


def test_float32_error_budget(data_dir):
    """float32 is for speed (GPU); its error on a full device stack stays below 1e-4 absolute."""
    stack = Stack([Layer("Glass", 1e-3, coherent=False), Layer("TCO", 120e-9), Layer("Absorber", 300e-9),
                   Layer("Metal", 100e-9)])
    wl = np.arange(300e-9, 1100e-9, 5e-9)
    ref = Run(stack, wl, materials_dir=data_dir, angle_deg=30.0).solve()
    optitmm.use_float32()
    try:
        low = Run(stack, wl, materials_dir=data_dir, angle_deg=30.0).solve()
    finally:
        optitmm.use_float64()
    assert low.R.dtype == np.float32
    assert np.max(np.abs(low.R - ref.R)) < 1e-4
    assert np.max(np.abs(low.A - ref.A)) < 1e-4
    assert low.jsc_layers["Absorber"] == pytest.approx(ref.jsc_layers["Absorber"], rel=1e-4)


# ---------------------------------------------------------------------------
# 8. Dispersion models: Kramers-Kronig consistency and the published formulas
# ---------------------------------------------------------------------------

OSCILLATORS = {
    "tauc_lorentz": ({"A": 60.0, "E0": 3.5, "C": 1.0, "Eg": 1.6}, an.tauc_lorentz_eps2),
    "cody_lorentz": ({"A": 60.0, "E0": 3.5, "C": 1.0, "Eg": 1.6, "Ep": 1.0, "Et": 1.8, "Eu": 0.05},
                     an.cody_lorentz_eps2),
    "gaussian": ({"A": 2.0, "E0": 1.8, "B": 0.2}, an.gaussian_eps2),
}
E_TEST = np.array([0.8, 1.5, 1.62, 1.8, 1.9, 2.5, 3.5, 4.5])


@pytest.mark.parametrize("term", sorted(OSCILLATORS))
def test_oscillator_eps2_matches_paper_and_eps1_is_kramers_kronig(term):
    """eps2 equals the formula of the original paper; eps1 equals an adaptive-quadrature KK
    transform of it (independent of optiTMM's piecewise-linear KK matrix) to 5e-4."""
    from optitmm import DispersionModel

    p, eps2 = OSCILLATORS[term]
    model = DispersionModel.from_spec([{"term": "eps_inf", "value": 2.0}, {"term": term, **p}])
    eps = arr(model.eps(HC_EV_M / E_TEST))
    np.testing.assert_allclose(eps.imag, eps2(E_TEST, **p), rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(eps.real, an.kk_eps1(lambda x: eps2(x, **p), E_TEST, 2.0), atol=5e-4)


def test_gaussian_eps1_matches_dawson_closed_form():
    from optitmm import DispersionModel

    p = OSCILLATORS["gaussian"][0]
    E = np.linspace(0.5, 4.0, 36)
    model = DispersionModel.from_spec([{"term": "eps_inf", "value": 1.0}, {"term": "gaussian", **p}])
    np.testing.assert_allclose(arr(model.eps(HC_EV_M / E)).real, 1.0 + an.gaussian_eps1(E, **p), atol=1e-3)


def test_lorentz_and_drude_are_kramers_kronig_pairs():
    from optitmm import DispersionModel

    p = {"A": 1.5, "E0": 3.0, "C": 0.4}
    model = DispersionModel.from_spec([{"term": "eps_inf", "value": 2.0}, {"term": "lorentz", **p}])
    eps = arr(model.eps(HC_EV_M / E_TEST))

    def e2(x):
        return np.imag(p["A"] * p["E0"] ** 2 / (p["E0"] ** 2 - x**2 - 1j * p["C"] * x))

    np.testing.assert_allclose(eps.real, an.kk_eps1(e2, E_TEST, 2.0), atol=1e-8)
    # Drude: eps2 ~ 1/E^3 at low energy; compare above the plasma edge region.
    q = {"Ep": 2.0, "Gamma": 0.3}
    model = DispersionModel.from_spec([{"term": "eps_inf", "value": 1.0}, {"term": "drude", **q}])
    E = np.array([1.0, 2.0, 3.0])
    eps = arr(model.eps(HC_EV_M / E))

    def d2(x):
        return np.imag(-q["Ep"] ** 2 / (x**2 + 1j * q["Gamma"] * x))

    # The reference quadrature is limited to ~1e-5 here by the 1/E rise of the Drude eps2.
    np.testing.assert_allclose(eps.real, an.kk_eps1(d2, E, 1.0), atol=3e-5)
