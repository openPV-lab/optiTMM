"""Core physics checked against Byrnes' tmm, plus conservation, stability and gradients."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tmm

import optitmm  # noqa: F401  (enables float64)
from optitmm.core import profile, reverse_result, solve_arrays

RNG = np.random.default_rng(0)
WL = np.array([400e-9, 550e-9, 800e-9])


def random_stack(num_layers, absorbing=True):
    n = 1.3 + 1.5 * RNG.random((num_layers, WL.size))
    k = (0.5 * RNG.random((num_layers, WL.size))) if absorbing else 0 * n
    d = 20e-9 + 200e-9 * RNG.random(num_layers)
    return n + 1j * k, d


def byrnes_inc(pol, n, d, n_in, n_out, incoherent, angle, w):
    c_list = ["i"] + ["i" if f else "c" for f in incoherent] + ["i"]
    return tmm.inc_tmm(pol, [n_in, *n[:, w], n_out], [np.inf, *d, np.inf], c_list, angle, WL[w])


@pytest.mark.parametrize("pol", ["s", "p"])
@pytest.mark.parametrize("angle", [0.0, 0.4, 1.1])
def test_coherent_matches_byrnes(pol, angle):
    n, d = random_stack(4)
    res = solve_arrays(n, d, np.ones(WL.size), 1.52 * np.ones(WL.size), WL, angle, (False,) * 4, pol)
    for w in range(WL.size):
        ref = tmm.coh_tmm(pol, [1.0, *n[:, w], 1.52], [np.inf, *d, np.inf], angle, WL[w])
        np.testing.assert_allclose(res.R[w], ref["R"], atol=1e-12)
        np.testing.assert_allclose(res.T[w], ref["T"], atol=1e-12)
        np.testing.assert_allclose(res.A[:, w], tmm.absorp_in_each_layer(ref)[1:-1], atol=1e-12)


@pytest.mark.parametrize("pol", ["s", "p"])
@pytest.mark.parametrize("angle", [0.0, 0.5])
def test_coherent_profile_matches_byrnes(pol, angle):
    n, d = random_stack(3)
    res = solve_arrays(n, d, np.ones(WL.size), 1.5 * np.ones(WL.size), WL, angle, (False,) * 3, pol)
    for layer in range(3):
        x = np.linspace(0, d[layer], 7)
        ours = profile(res.c_f[layer], res.c_b[layer], res.c_x[layer], res.alpha[layer],
                       res.q[layer], d[layer], x)
        for w in range(WL.size):
            ref = tmm.coh_tmm(pol, [1.0, *n[:, w], 1.5], [np.inf, *d, np.inf], angle, WL[w])
            expected = [tmm.position_resolved(layer + 1, xi, ref)["absor"] for xi in x]
            np.testing.assert_allclose(ours[:, w], expected, rtol=1e-9, atol=1e-3)


INCOHERENT_CASES = [
    (False, True, False, False),  # thick layer in the middle
    (True, False, False),  # thick superstrate first (Stanford case)
    (False, False, True),  # thick layer last
    (True, True, False),  # two adjacent incoherent layers (empty coherent group)
    (False, True, False, True, False),
]


@pytest.mark.parametrize("pol", ["s", "p"])
@pytest.mark.parametrize("angle", [0.0, 0.6])
@pytest.mark.parametrize("incoherent", INCOHERENT_CASES)
def test_incoherent_matches_byrnes(pol, angle, incoherent):
    L = len(incoherent)
    n, d = random_stack(L)
    n = np.where(np.array(incoherent)[:, None], n.real + 1j * 1e-3 * n.imag, n)
    d = np.where(np.array(incoherent), 5e-6 + 20e-6 * RNG.random(L), d)
    res = solve_arrays(n, d, np.ones(WL.size), 1.45 * np.ones(WL.size), WL, angle, incoherent, pol)
    for w in range(WL.size):
        ref = byrnes_inc(pol, n, d, 1.0, 1.45, incoherent, angle, w)
        np.testing.assert_allclose(res.R[w], ref["R"], atol=1e-12)
        np.testing.assert_allclose(res.T[w], ref["T"], atol=1e-12)
        np.testing.assert_allclose(res.A[:, w], tmm.inc_absorp_in_each_layer(ref)[1:-1], atol=1e-12)


@pytest.mark.parametrize("pol", ["s", "p"])
def test_incoherent_profile_matches_byrnes(pol):
    incoherent = (False, True, False, False)
    n, d = random_stack(4)
    n[1] = n[1].real + 1e-3j
    d[1] = 3e-6
    angle = 0.3
    res = solve_arrays(n, d, np.ones(WL.size), 1.45 * np.ones(WL.size), WL, angle, incoherent, pol)
    for w in range(WL.size):
        ref = byrnes_inc(pol, n, d, 1.0, 1.45, incoherent, angle, w)
        for layer in [0, 2, 3]:  # coherent layers: Byrnes' analytic function
            x = np.linspace(0, d[layer], 5)
            ours = profile(res.c_f[layer], res.c_b[layer], res.c_x[layer], res.alpha[layer],
                           res.q[layer], d[layer], x)[:, w]
            expected = tmm.inc_find_absorp_analytic_fn(layer + 1, ref).run(x)
            np.testing.assert_allclose(ours, expected, rtol=1e-8, atol=1e-9 * np.max(abs(expected)))
    # Incoherent layer: the Beer-Lambert profile integrates to the flux-balance absorptance.
    x = np.linspace(0, d[1], 2001)
    prof = profile(res.c_f[1], res.c_b[1], res.c_x[1], res.alpha[1], res.q[1], d[1], x)
    np.testing.assert_allclose(np.trapezoid(prof, x, axis=0), res.A[1], rtol=1e-6)


@pytest.mark.parametrize("incoherent", [(False,) * 3, (True, False, False), (False, True, False)])
def test_energy_conservation(incoherent):
    n, d = random_stack(3)
    d = np.where(np.array(incoherent), 2e-6, d)
    for pol in ["s", "p", "unpolarized"]:
        res = solve_arrays(n, d, np.ones(WL.size), 1.5 * np.ones(WL.size), WL, 0.5, incoherent, pol)
        np.testing.assert_allclose(res.R + res.T + res.A.sum(0), 1.0, atol=1e-12)


def test_thick_absorber_is_finite():
    """150 um of a Si-like absorber in the UV: no overflow, no NaN, including gradients."""
    wl = np.array([300e-9, 400e-9, 1100e-9])
    n = np.array([[5.0 + 4.2j, 5.6 + 0.4j, 3.55 + 1e-4j]])
    for coh in [(False,), (True,)]:
        res = solve_arrays(n, np.array([150e-6]), np.ones(3), np.ones(3), wl, 0.2, coh, "unpolarized")
        for arr in res:
            assert np.all(np.isfinite(np.asarray(arr)))
        np.testing.assert_allclose(res.R + res.T + res.A.sum(0), 1.0, atol=1e-12)

        def f(d):
            return solve_arrays(n, d, np.ones(3), np.ones(3), wl, 0.2, coh, "unpolarized").A.sum()

        g = jax.grad(f)(jnp.array([150e-6]))
        assert np.all(np.isfinite(np.asarray(g)))


def test_gradients_match_finite_differences():
    n, d = random_stack(3)
    incoherent = (False, False, False)

    def jsc_like(d, nk, angle):
        res = solve_arrays(nk, d, np.ones(WL.size), 1.5 * np.ones(WL.size), WL, angle, incoherent, "p")
        return res.A[1].sum() + 0.3 * res.R.sum()

    d0 = jnp.array(d)
    gd, gn, ga = jax.grad(jsc_like, argnums=(0, 1, 2))(d0, jnp.array(n), 0.3)
    eps = 1e-12
    for i in range(3):
        e = jnp.zeros(3).at[i].set(eps)
        fd = (jsc_like(d0 + e, n, 0.3) - jsc_like(d0 - e, n, 0.3)) / (2 * eps)
        np.testing.assert_allclose(gd[i], fd, rtol=1e-5)
    fd_a = (jsc_like(d0, n, 0.3 + 1e-6) - jsc_like(d0, n, 0.3 - 1e-6)) / 2e-6
    np.testing.assert_allclose(ga, fd_a, rtol=1e-5)
    # Gradient w.r.t. k of one entry (JAX returns conj-convention for complex inputs).
    e = np.zeros_like(n)
    e[2, 1] = 1e-7j
    fd_k = (jsc_like(d0, n + e, 0.3) - jsc_like(d0, n - e, 0.3)) / 2e-7
    np.testing.assert_allclose(-np.imag(gn[2, 1]), fd_k, rtol=1e-5)


def test_back_illumination_mapping():
    """Solving the reversed stack and mapping back keeps per-layer quantities aligned."""
    n, d = random_stack(3)
    incoherent = (False, True, False)
    d[1] = 2e-6
    n_air = np.ones(WL.size)
    rev = solve_arrays(n[::-1], d[::-1], n_air, n_air, WL, 0.0, incoherent[::-1], "s")
    back = reverse_result(rev)
    np.testing.assert_allclose(back.A, rev.A[::-1])
    for layer in range(3):
        x = np.linspace(0, d[layer], 4)
        a = profile(back.c_f[layer], back.c_b[layer], back.c_x[layer], back.alpha[layer],
                    back.q[layer], d[layer], x)
        r = 2 - layer
        b = profile(rev.c_f[r], rev.c_b[r], rev.c_x[r], rev.alpha[r], rev.q[r], d[layer], d[layer] - x)
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-6)


@pytest.mark.parametrize("pol", ["s", "p"])
def test_field_intensity_matches_byrnes(pol):
    n, d = random_stack(3)
    angle = 0.4
    res = solve_arrays(n, d, np.ones(WL.size), 1.5 * np.ones(WL.size), WL, angle, (False,) * 3, pol)
    for layer in range(3):
        x = np.linspace(0, d[layer], 6)
        ours = profile(res.e_f[layer], res.e_b[layer], res.e_x[layer], res.alpha[layer],
                       res.q[layer], d[layer], x)
        for w in range(WL.size):
            ref = tmm.coh_tmm(pol, [1.0, *n[:, w], 1.5], [np.inf, *d, np.inf], angle, WL[w])
            pr = [tmm.position_resolved(layer + 1, xi, ref) for xi in x]
            expected = [abs(p["Ex"]) ** 2 + abs(p["Ey"]) ** 2 + abs(p["Ez"]) ** 2 for p in pr]
            np.testing.assert_allclose(ours[:, w], expected, rtol=1e-9)


def test_field_consistent_with_absorption_in_incoherent_stack():
    """s-pol: absorption density = Im(n cos(theta) k_z) |E|^2 / Re(n0 cos(theta0)), in every layer."""
    incoherent = (False, True, False)
    n, d = random_stack(3)
    n[1] = n[1].real + 0.01j
    d[1] = 2e-6
    angle = 0.3
    res = solve_arrays(n, d, np.ones(WL.size), 1.4 * np.ones(WL.size), WL, angle, incoherent, "s")
    beta = np.sin(angle)
    for layer in (0, 2):  # coherent layers: exact relation
        nc = np.sqrt(n[layer] ** 2 - beta**2)
        kz = 2 * np.pi * nc / WL
        x = np.linspace(0, d[layer], 5)
        a = profile(res.c_f[layer], res.c_b[layer], res.c_x[layer], res.alpha[layer], res.q[layer], d[layer], x)
        e = profile(res.e_f[layer], res.e_b[layer], res.e_x[layer], res.alpha[layer], res.q[layer], d[layer], x)
        np.testing.assert_allclose(a, (nc * kz).imag * e / np.cos(angle), rtol=1e-9)
