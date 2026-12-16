"""Closed-form optics used as independent references by the physics tests.

Nothing here imports optitmm: every formula is written out from the textbook
expression so that a convention shared by optitmm and other transfer-matrix
codes (e.g. Byrnes' ``tmm``) cannot hide an error. See docs/source/validation.md.

Conventions: complex index n + ik with k >= 0 absorbing, time dependence
exp(-i omega t), angles in radians in the incident medium, lengths in metres.
"""

from __future__ import annotations

import numpy as np


def n_cos(n, beta):
    """n cos(theta) in a medium of index n for Snell invariant beta = n0 sin(theta0).

    Branch of a wave travelling or decaying away from the interface (+z):
    Im > 0, or Re > 0 for a propagating wave in a lossless medium.
    """
    nc = np.sqrt(n * n - beta * beta + 0j)
    flip = (nc.imag < 0) | ((np.abs(nc.imag) < 1e-14) & (nc.real < 0))
    return np.where(flip, -nc, nc)


def fresnel_rt(pol, n1, n2, beta):
    """Fresnel amplitude coefficients (Born & Wolf sec. 1.5.2), E-field convention.

    s: r = (n1c1 - n2c2) / (n1c1 + n2c2),   t = 2 n1c1 / (n1c1 + n2c2)
    p: r = (n2 c1 - n1 c2) / (n2 c1 + n1 c2), t = 2 n1 c1 / (n2 c1 + n1 c2), c = cos(theta)
    """
    nc1, nc2 = n_cos(n1, beta), n_cos(n2, beta)
    if pol == "s":
        den = nc1 + nc2
        return (nc1 - nc2) / den, 2 * nc1 / den
    c1, c2 = nc1 / n1, nc2 / n2
    den = n2 * c1 + n1 * c2
    return (n2 * c1 - n1 * c2) / den, 2 * n1 * c1 / den


def _power(pol, n, beta):
    """Normal component of the Poynting vector per |E|^2 (up to a common constant)."""
    nc = n_cos(n, beta)
    return nc.real if pol == "s" else (n * np.conj(nc / n)).real


def interface_RT(pol, n1, n2, theta1):
    """Power reflectance and transmittance of one interface (lossless incident medium n1)."""
    beta = n1 * np.sin(theta1)
    r, t = fresnel_rt(pol, n1, n2, beta)
    return np.abs(r) ** 2, np.abs(t) ** 2 * _power(pol, n2, beta) / _power(pol, n1, beta)


def brewster(n1, n2):
    return np.arctan(n2 / n1)


def critical(n1, n2):
    return np.arcsin(n2 / n1)


def airy_slab(pol, n0, n1, n2, d, wl, theta0):
    """Single film n1 (thickness d) between n0 and n2: Airy summation of multiple beams.

    r = (r01 + r12 e^{2 i delta}) / (1 + r01 r12 e^{2 i delta}),
    t = t01 t12 e^{i delta} / (1 + r01 r12 e^{2 i delta}),  delta = 2 pi n1 cos(theta1) d / wl.
    Valid for absorbing and evanescent films (complex delta). Returns (R, T).
    """
    beta = n0 * np.sin(theta0)
    r01, t01 = fresnel_rt(pol, n0, n1, beta)
    r12, t12 = fresnel_rt(pol, n1, n2, beta)
    delta = 2 * np.pi * n_cos(n1, beta) * d / wl
    ph = np.exp(2j * delta)
    r = (r01 + r12 * ph) / (1 + r01 * r12 * ph)
    t = t01 * t12 * np.exp(1j * delta) / (1 + r01 * r12 * ph)
    return np.abs(r) ** 2, np.abs(t) ** 2 * _power(pol, n2, beta) / _power(pol, n0, beta)


def fabry_perot_T(n, d, wl):
    """Lossless slab in air at normal incidence: T = 1 / (1 + F sin^2 delta) (Born & Wolf 7.6)."""
    R = ((n - 1) / (n + 1)) ** 2
    F = 4 * R / (1 - R) ** 2
    delta = 2 * np.pi * n * d / wl
    return 1 / (1 + F * np.sin(delta) ** 2)


def ftir_T_s(n1, n2, d, wl, theta):
    """Frustrated total internal reflection, s-pol: prism n1 | gap n2 (thickness d) | prism n1.

    The optical analogue of tunnelling through a rectangular barrier:
    T = 1 / (1 + ((kz^2 + kappa^2) / (2 kz kappa))^2 sinh^2(kappa d)),
    kz = k0 n1 cos(theta), kappa = k0 sqrt(n1^2 sin^2(theta) - n2^2).
    """
    k0 = 2 * np.pi / wl
    kz = k0 * n1 * np.cos(theta)
    kappa = k0 * np.sqrt(n1**2 * np.sin(theta) ** 2 - n2**2)
    return 1 / (1 + ((kz**2 + kappa**2) / (2 * kz * kappa)) ** 2 * np.sinh(kappa * d) ** 2)


def thick_slab_RTA(n0, n, k, d, wl):
    """Incoherent slab (index n + ik, thickness d) in medium n0, normal incidence.

    Sums the multiply reflected intensities (Beer-Lambert between reflections):
    T = (1-R)^2 x / (1 - R^2 x^2), R_tot = R + R (1-R)^2 x^2 / (1 - R^2 x^2), x = exp(-alpha d).
    For small k the interface transmittance is 1 - R to O(k^2).
    """
    R = np.abs((n0 - (n + 1j * k)) / (n0 + n + 1j * k)) ** 2
    x = np.exp(-4 * np.pi * k * d / wl)
    den = 1 - R**2 * x**2
    T = (1 - R) ** 2 * x / den
    Rt = R + R * (1 - R) ** 2 * x**2 / den
    return Rt, T, 1 - Rt - T


def bragg_peak_R(n0, ns, nH, nL, N):
    """Peak reflectance of (HL)^N quarter-wave stack on substrate ns (Macleod, Thin-Film Optical Filters).

    Stack order from the incident side: n0 | H L H L ... H L | ns.
    The admittance at the front is Y = ns (nH / nL)^(2N).
    """
    Y = ns * (nH / nL) ** (2 * N)
    return ((n0 - Y) / (n0 + Y)) ** 2


def bragg_band_edges(wl0, nH, nL):
    """Edges of the quarter-wave stop band: Delta g = (2/pi) arcsin((nH - nL)/(nH + nL)), g = wl0/wl."""
    dg = 2 / np.pi * np.arcsin((nH - nL) / (nH + nL))
    return wl0 / (1 + dg), wl0 / (1 - dg)


def bloch_trace(n_list, d_list, wl):
    """Half-trace of the characteristic (Abeles) matrix of one period at normal incidence.

    |Tr M / 2| > 1 inside a photonic stop band (Bloch theorem; Yeh, Optical Waves in Layered Media).
    """
    M = np.eye(2, dtype=complex)
    for n, d in zip(n_list, d_list):
        delta = 2 * np.pi * n * d / wl
        Mj = np.array([[np.cos(delta), -1j * np.sin(delta) / n], [-1j * n * np.sin(delta), np.cos(delta)]])
        M = M @ Mj
    return 0.5 * np.trace(M)


def kk_eps1(eps2_fn, E, eps_inf, E_max=2000.0):
    """eps1(E) = eps_inf + (2/pi) P int_0^inf E' eps2(E') / (E'^2 - E^2) dE' (Kramers-Kronig).

    Adaptive quadrature on log-spaced sub-intervals (so narrow peaks are not
    missed), with the principal value around E' = E done by QUADPACK's
    Cauchy-weighted rule. Independent of optitmm's piecewise-linear KK matrix.
    """
    from scipy.integrate import quad

    out = []
    for e in np.atleast_1d(E):
        g = lambda x: x * eps2_fn(x) / (x + e)  # noqa: E731
        lo, hi = 0.8 * e, 1.25 * e
        edges = np.geomspace(1e-6, E_max, 300)
        edges = np.unique(np.concatenate([edges[(edges < lo) | (edges > hi)], [lo, hi]]))
        total = 0.0
        for a, b in zip(edges[:-1], edges[1:]):
            if a == lo:
                total += quad(g, a, b, weight="cauchy", wvar=e, limit=200)[0]
            else:
                total += quad(lambda x: g(x) / (x - e), a, b, limit=200)[0]
        out.append(eps_inf + 2 / np.pi * total)
    return np.array(out)


# -- Oscillator imaginary parts, written from the original papers (energies in eV) --------


def tauc_lorentz_eps2(E, A, E0, C, Eg):
    """Jellison & Modine, Appl. Phys. Lett. 69, 371 (1996), eq. 4."""
    E = np.asarray(E, float)
    val = A * E0 * C * (E - Eg) ** 2 / ((E**2 - E0**2) ** 2 + C**2 * E**2) / np.maximum(E, 1e-300)
    return np.where(E > Eg, val, 0.0)


def cody_lorentz_eps2(E, A, E0, C, Eg, Ep, Et, Eu):
    """Ferlauto et al., J. Appl. Phys. 92, 2424 (2002), eqs. 5-7: Cody gap x Lorentz, Urbach tail."""
    E = np.asarray(E, float)

    def GL(x):
        G = (x - Eg) ** 2 / ((x - Eg) ** 2 + Ep**2)
        return G * A * E0 * C * x / ((x**2 - E0**2) ** 2 + C**2 * x**2)

    E1 = Et * GL(Et)
    tail = E1 / np.maximum(E, 1e-300) * np.exp(np.minimum(E - Et, 0.0) / Eu)
    return np.where(E > Et, GL(E), tail)


def gaussian_eps2(E, A, E0, B):
    """Antisymmetric Gaussian oscillator, B = FWHM (as in Fujiwara, Spectroscopic Ellipsometry, 2007)."""
    s = B / (2 * np.sqrt(np.log(2)))
    return A * (np.exp(-(((E - E0) / s) ** 2)) - np.exp(-(((E + E0) / s) ** 2)))


def gaussian_eps1(E, A, E0, B):
    """Closed-form KK partner of gaussian_eps2: (2A/sqrt(pi)) [D((E+E0)/s) - D((E-E0)/s)], D = Dawson."""
    from scipy.special import dawsn

    s = B / (2 * np.sqrt(np.log(2)))
    return 2 * A / np.sqrt(np.pi) * (dawsn((E + E0) / s) - dawsn((E - E0) / s))
