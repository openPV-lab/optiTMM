"""Pure-JAX optical core: stable coherent and incoherent recursions.

Everything here works on plain arrays so it can be jitted, vmapped and
differentiated. Shapes: ``L`` layers, ``W`` wavelengths. Layer coherence and
polarization are static; thicknesses, refractive indices, wavelengths and the
angle are traced.

Conventions follow Byrnes' ``tmm`` (n + ik with k >= 0 absorbing, Fresnel
coefficients for the E-field), but the recursions are written so that every
exponential has magnitude <= 1 (see docs/adr/0004).

Absorption profile in each layer (power per unit length, normalised to the
incident power), for 0 <= x <= d::

    A(x) = c_f exp(-alpha x) + c_b exp(-alpha (d - x)) + Re(c_x exp(i q x))
"""

from __future__ import annotations

from typing import NamedTuple, Sequence

import jax
import jax.numpy as jnp

POLARIZATIONS = ("s", "p", "unpolarized")


class OpticalResult(NamedTuple):
    """Result of one optical solve. All arrays carry a trailing wavelength axis."""

    R: jax.Array  # (W,) reflectance
    T: jax.Array  # (W,) transmittance
    A: jax.Array  # (L, W) layer absorptance
    c_f: jax.Array  # (L, W) profile coefficient, decays from the layer's left side
    c_b: jax.Array  # (L, W) profile coefficient, decays from the layer's right side
    c_x: jax.Array  # (L, W) complex interference coefficient
    alpha: jax.Array  # (L, W) power attenuation coefficient, 1/m
    q: jax.Array  # (L, W) interference wavenumber, 1/m
    d: jax.Array  # (L,) thicknesses, m
    e_f: jax.Array  # (L, W) |E|^2 coefficients, same form as the absorption profile,
    e_b: jax.Array  # normalised to a unit incident field amplitude
    e_x: jax.Array


# ----------------------------------------------------------------------------
# Elementary pieces
# ----------------------------------------------------------------------------


def n_cos(n: jax.Array, beta: jax.Array) -> jax.Array:
    """n cos(theta) in a medium of index ``n`` for Snell invariant ``beta``.

    Picks the forward-going branch: Im > 0 (decaying), or Re > 0 when the
    imaginary part vanishes.
    """
    z = jnp.sqrt(n * n - beta * beta + 0j)
    tol = 1e-12 * (jnp.abs(z) + 1.0)
    flip = (z.imag < -tol) | ((jnp.abs(z.imag) <= tol) & (z.real < 0))
    return jnp.where(flip, -z, z)


def fresnel(pol: str, n_i, n_f, nc_i, nc_f):
    """Amplitude r, t at an interface i -> f. ``nc`` is n cos(theta)."""
    if pol == "s":
        den = nc_i + nc_f
        return (nc_i - nc_f) / den, 2 * nc_i / den
    # p polarization: cos(theta) = nc / n
    c_i = nc_i / n_i
    c_f = nc_f / n_f
    den = n_f * c_i + n_i * c_f
    return (n_f * c_i - n_i * c_f) / den, 2 * n_i * c_i / den


def _power_norm(pol: str, n, nc):
    """Quantity whose real part converts |amplitude|^2 into normal power flow."""
    if pol == "s":
        return nc.real
    return (n * jnp.conj(nc / n)).real


def _safe_div(a, b):
    """a / b, or 0 where b == 0, with finite gradients on both branches.

    b vanishes for the power normalisation of an evanescent medium (no
    propagating power, e.g. beyond the critical angle). Amplitudes normalised
    to it are then multiplied by zero power, so the quotient is set to 0.
    """
    ok = b != 0
    return jnp.where(ok, a / jnp.where(ok, b, 1.0), 0.0)


def _integral_exp(alpha, d):
    """Integral of exp(-alpha x) over [0, d], safe as alpha*d -> 0."""
    ad = alpha * d
    small = ad < 1e-8
    alpha_safe = jnp.where(small, 1.0, alpha)
    return jnp.where(small, d * (1.0 - 0.5 * ad), -jnp.expm1(-ad) / alpha_safe)


def _integral_osc(c_x, q, d):
    """Integral of Re(c_x exp(i q x)) over [0, d], safe as q -> 0."""
    qd = q * d
    # (exp(i q d) - 1) / (i q) = d exp(i q d / 2) sinc(q d / 2)
    val = c_x * d * jnp.exp(0.5j * qd) * jnp.sinc(qd / (2 * jnp.pi))
    return val.real


def layer_absorptance(c_f, c_b, c_x, alpha, q, d):
    """Exact integral of the absorption profile over each layer."""
    d = d[:, None] if jnp.ndim(d) == 1 and jnp.ndim(c_f) == 2 else d
    e = _integral_exp(alpha, d)
    return c_f * e + c_b * e + _integral_osc(c_x, q, d)


def profile(c_f, c_b, c_x, alpha, q, d, x):
    """Evaluate A(x) for one layer. Coefficients (W,), positions x (P,) -> (P, W)."""
    x = jnp.asarray(x)[:, None]
    return (
        c_f * jnp.exp(-alpha * x)
        + c_b * jnp.exp(-alpha * (d - x))
        + (c_x * jnp.exp(1j * q * x)).real
    )


# ----------------------------------------------------------------------------
# Coherent group
# ----------------------------------------------------------------------------


class _Group(NamedTuple):
    r: jax.Array
    t: jax.Array
    R: jax.Array
    T: jax.Array
    c_f: jax.Array  # (N, W)
    c_b: jax.Array
    c_x: jax.Array
    alpha: jax.Array
    q: jax.Array
    e_f: jax.Array
    e_b: jax.Array
    e_x: jax.Array


def coherent_group(pol: str, n: jax.Array, nc: jax.Array, d: jax.Array, wl: jax.Array) -> _Group:
    """Solve a coherent group bounded by two semi-infinite media.

    ``n`` and ``nc`` have shape (N + 2, W): incident medium, N layers, exit
    medium. ``d`` has shape (N,). Light comes from the incident medium with unit
    power.
    """
    num_layers = n.shape[0] - 2
    rs, ts = [], []
    for j in range(num_layers + 1):
        r, t = fresnel(pol, n[j], n[j + 1], nc[j], nc[j + 1])
        rs.append(r)
        ts.append(t)

    kz = [2 * jnp.pi * nc[j + 1] / wl for j in range(num_layers)]
    phase = [jnp.exp(1j * kz[j] * d[j]) for j in range(num_layers)]  # |.| <= 1

    # Backward pass: Gamma[j] is the reflection coefficient seen at the right
    # side of medium j (j = 0 is the incident medium); rho is at the left side.
    gamma = [None] * (num_layers + 1)
    rho = [None] * (num_layers + 1)
    gamma[num_layers] = rs[num_layers]
    for j in range(num_layers, 0, -1):
        rho[j] = gamma[j] * phase[j - 1] ** 2
        gamma[j - 1] = (rs[j - 1] + rho[j]) / (1 + rs[j - 1] * rho[j])
    r_tot = gamma[0]

    # Forward pass: forward amplitude at the left side of each layer.
    v = [None] * (num_layers + 1)
    incoming = jnp.ones_like(r_tot)  # forward amplitude arriving at interface j
    for j in range(1, num_layers + 1):
        v[j] = ts[j - 1] * incoming / (1 + rs[j - 1] * rho[j])
        incoming = v[j] * phase[j - 1]
    t_tot = ts[num_layers] * incoming

    norm_in = _power_norm(pol, n[0], nc[0])
    R = jnp.abs(r_tot) ** 2
    T = _safe_div(jnp.abs(t_tot) ** 2 * _power_norm(pol, n[-1], nc[-1]), norm_in)

    c_f, c_b, c_x, alphas, qs = [], [], [], [], []
    e_f, e_b, e_x = [], [], []
    for j in range(1, num_layers + 1):
        k = kz[j - 1]
        nj, ncj = n[j], nc[j]
        w = rho[j] * v[j]  # backward amplitude at the left side (bounded)
        b_right = gamma[j] * v[j] * phase[j - 1]  # backward amplitude at the right side
        if pol == "s":
            temp = _safe_div((ncj * k).imag, norm_in)
            cx = 2 * temp * v[j] * jnp.conj(w)
        else:
            n_cos_conj = nj * jnp.conj(ncj / nj)
            temp = _safe_div(2 * k.imag * n_cos_conj.real, norm_in)
            cx = 2 * v[j] * jnp.conj(w) * _safe_div(-2 * k.real * n_cos_conj.imag, norm_in)
        if pol == "s":
            e_f.append(jnp.abs(v[j]) ** 2)
            e_b.append(jnp.abs(b_right) ** 2)
            e_x.append(2 * v[j] * jnp.conj(w))
        else:  # |Ex|^2 + |Ez|^2 with Ex ~ cos (Ef - Eb), Ez ~ -sin (Ef + Eb)
            cos2 = jnp.abs(ncj / nj) ** 2
            sin2 = jnp.abs(1 - (ncj / nj) ** 2)
            e_f.append((cos2 + sin2) * jnp.abs(v[j]) ** 2)
            e_b.append((cos2 + sin2) * jnp.abs(b_right) ** 2)
            e_x.append(2 * (sin2 - cos2) * v[j] * jnp.conj(w))
        c_f.append(temp * jnp.abs(v[j]) ** 2)
        c_b.append(temp * jnp.abs(b_right) ** 2)
        c_x.append(cx)
        alphas.append(2 * k.imag)
        qs.append(2 * k.real)

    def stack(xs, like):
        return jnp.stack(xs) if xs else jnp.zeros((0,) + like.shape, like.dtype)

    zero_real = jnp.zeros_like(R)
    return _Group(
        r_tot,
        t_tot,
        R,
        T,
        stack(c_f, zero_real),
        stack(c_b, zero_real),
        stack(c_x, r_tot),
        stack(alphas, zero_real),
        stack(qs, zero_real),
        stack(e_f, zero_real),
        stack(e_b, zero_real),
        stack(e_x, r_tot),
    )


def _mirror_coeffs(f, b, x, q, d):
    """Coefficients of a profile solved from the right, mapped to left-to-right x."""
    return b[::-1], f[::-1], jnp.conj(x[::-1] * jnp.exp(1j * q[::-1] * d[:, None]))


# ----------------------------------------------------------------------------
# Full stack (incoherent framework)
# ----------------------------------------------------------------------------


def _solve_pol(pol, n, d, n_in, n_out, wl, angle, incoherent):
    num_layers = n.shape[0]
    media_n = jnp.concatenate([n_in[None], n, n_out[None]], axis=0)  # (L + 2, W)
    beta = n_in.real * jnp.sin(angle)
    media_nc = n_cos(media_n, beta)

    # Incoherent media indices in media numbering (0 = incident, L + 1 = exit).
    inc_media = [0] + [i + 1 for i, flag in enumerate(incoherent) if flag] + [num_layers + 1]
    K = len(inc_media) - 2  # number of incoherent layers

    # Interfaces I_0..I_K, each a coherent group between consecutive incoherent media.
    fronts, backs, group_layers = [], [], []
    for a, b in zip(inc_media[:-1], inc_media[1:]):
        idx = list(range(a, b + 1))
        layer_idx = [m - 1 for m in idx[1:-1]]
        d_g = d[jnp.array(layer_idx, dtype=int)] if layer_idx else jnp.zeros((0,), d.dtype)
        sel = jnp.array(idx)
        g_f = coherent_group(pol, media_n[sel], media_nc[sel], d_g, wl)
        g_b = coherent_group(pol, media_n[sel[::-1]], media_nc[sel[::-1]], d_g[::-1], wl)
        fronts.append(g_f)
        backs.append(g_b)
        group_layers.append((layer_idx, d_g))

    # Single-pass power transmission through each incoherent layer.
    alpha_inc, P = [], []
    for m in inc_media[1:-1]:
        kz = 2 * jnp.pi * media_nc[m] / wl
        alpha = 2 * kz.imag
        alpha_inc.append(alpha)
        P.append(jnp.exp(-alpha * d[m - 1]))

    # Backward pass: G[j] = reflectance looking right from the right end of medium j.
    G = [None] * (K + 1)
    G[K] = fronts[K].R
    for j in range(K, 0, -1):
        rho = P[j - 1] ** 2 * G[j]  # reflectance at the left end of incoherent layer j
        g = fronts[j - 1]
        G[j - 1] = g.R + g.T * backs[j - 1].T * rho / (1 - backs[j - 1].R * rho)
    R = G[0]

    # Forward pass: forward power at the left end of each incoherent layer.
    F = [None] * (K + 2)
    F_end = [None] * (K + 2)
    F_end[0] = jnp.ones_like(R)
    for j in range(K):
        rho = P[j] ** 2 * G[j + 1]
        F[j + 1] = fronts[j].T * F_end[j] / (1 - backs[j].R * rho)
        F_end[j + 1] = F[j + 1] * P[j]
    T = fronts[K].T * F_end[K]

    # Backward powers inside incoherent layer j (1-based): at left and right ends.
    B_left = [None] * (K + 2)
    B_right = [None] * (K + 2)
    for j in range(1, K + 1):
        B_right[j] = G[j] * F_end[j]
        B_left[j] = B_right[j] * P[j - 1]

    W = wl.shape[0]
    zeros = jnp.zeros((num_layers, W))
    c_f = c_b = e_f = e_b = alpha_all = q_all = zeros
    c_x = e_x = jnp.zeros((num_layers, W), dtype=media_n.dtype)
    norm = _power_norm(pol, media_n, media_nc)  # (L + 2, W)

    for gi, (layer_idx, d_g) in enumerate(group_layers):
        if not layer_idx:
            continue
        from_left = F_end[gi]
        from_right = B_left[gi + 1] if gi + 1 <= K else jnp.zeros_like(R)
        gf, gb = fronts[gi], backs[gi]
        mf, mb, mx = _mirror_coeffs(gb.c_f, gb.c_b, gb.c_x, gb.q, d_g)
        sel = jnp.array(layer_idx)
        c_f = c_f.at[sel].set(from_left * gf.c_f + from_right * mf)
        c_b = c_b.at[sel].set(from_left * gf.c_b + from_right * mb)
        c_x = c_x.at[sel].set(from_left * gf.c_x + from_right * mx)
        # Field: power P arriving in medium m corresponds to |E_inc|^2 = P norm_0 / norm_m.
        amp_left = from_left * _safe_div(norm[0], norm[inc_media[gi]])
        amp_right = from_right * _safe_div(norm[0], norm[inc_media[gi + 1]])
        ff, fb, fx = _mirror_coeffs(gb.e_f, gb.e_b, gb.e_x, gb.q, d_g)
        e_f = e_f.at[sel].set(amp_left * gf.e_f + amp_right * ff)
        e_b = e_b.at[sel].set(amp_left * gf.e_b + amp_right * fb)
        e_x = e_x.at[sel].set(amp_left * gf.e_x + amp_right * fx)
        alpha_all = alpha_all.at[sel].set(gf.alpha)
        q_all = q_all.at[sel].set(gf.q)

    for j, m in enumerate(inc_media[1:-1], start=1):
        li = m - 1
        alpha = alpha_inc[j - 1]
        c_f = c_f.at[li].set(alpha * F[j])
        c_b = c_b.at[li].set(alpha * B_right[j])
        e_f = e_f.at[li].set(F[j] * _safe_div(norm[0], norm[m]))
        e_b = e_b.at[li].set(B_right[j] * _safe_div(norm[0], norm[m]))
        alpha_all = alpha_all.at[li].set(alpha)

    A = layer_absorptance(c_f, c_b, c_x, alpha_all, q_all, d)

    # Integrated absorptance of incoherent layers by flux balance (as Byrnes'
    # inc_tmm). Splitting the power in an absorbing incoherent layer into
    # independent forward and backward beams neglects their interference
    # cross-term at a coherent neighbour; the flux balance keeps R + T + sum(A)
    # exactly 1. The Beer-Lambert profile is rescaled to integrate to it, so the
    # generation profile and Jsc_max stay consistent.
    def entering_front(gi):  # net power entering group gi through its left side, per unit F
        g = fronts[gi]
        return g.T + layer_absorptance(g.c_f, g.c_b, g.c_x, g.alpha, g.q, group_layers[gi][1]).sum(0)

    def entering_back(gi):
        g = backs[gi]
        return g.T + layer_absorptance(g.c_f, g.c_b, g.c_x, g.alpha, g.q, group_layers[gi][1][::-1]).sum(0)

    for j, m in enumerate(inc_media[1:-1], start=1):
        b_next = B_left[j + 1] if j + 1 <= K else jnp.zeros_like(R)
        flux_in = F_end[j - 1] * fronts[j - 1].T - B_left[j] * entering_back(j - 1)
        flux_out = F_end[j] * entering_front(j) - b_next * backs[j].T
        a_flux = flux_in - flux_out
        a_beer = A[m - 1]
        ok = jnp.abs(a_beer) > 1e-300
        scale = jnp.where(ok, a_flux / jnp.where(ok, a_beer, 1.0), 1.0)
        c_f = c_f.at[m - 1].multiply(scale)
        c_b = c_b.at[m - 1].multiply(scale)
        e_f = e_f.at[m - 1].multiply(scale)
        e_b = e_b.at[m - 1].multiply(scale)
        A = A.at[m - 1].set(a_flux)

    return OpticalResult(R, T, A, c_f, c_b, c_x, alpha_all, q_all, d, e_f, e_b, e_x)


def _average(a: OpticalResult, b: OpticalResult) -> OpticalResult:
    return OpticalResult(
        0.5 * (a.R + b.R),
        0.5 * (a.T + b.T),
        0.5 * (a.A + b.A),
        0.5 * (a.c_f + b.c_f),
        0.5 * (a.c_b + b.c_b),
        0.5 * (a.c_x + b.c_x),
        a.alpha,
        a.q,
        a.d,
        0.5 * (a.e_f + b.e_f),
        0.5 * (a.e_b + b.e_b),
        0.5 * (a.e_x + b.e_x),
    )


def solve_arrays(
    n: jax.Array,
    d: jax.Array,
    n_in: jax.Array,
    n_out: jax.Array,
    wavelengths: jax.Array,
    angle: jax.Array | float,
    incoherent: Sequence[bool],
    pol: str = "unpolarized",
) -> OpticalResult:
    """Solve a stack given as arrays.

    Parameters
    ----------
    n : (L, W) complex refractive index of each layer.
    d : (L,) thicknesses in m.
    n_in, n_out : (W,) complex index of the incident and exit media.
    wavelengths : (W,) vacuum wavelengths in m.
    angle : angle of incidence in radians (in the incident medium).
    incoherent : static tuple of L booleans.
    pol : 's', 'p' or 'unpolarized'.
    """
    incoherent = tuple(bool(x) for x in incoherent)
    if len(incoherent) != n.shape[0]:
        raise ValueError("incoherent must have one entry per layer")
    if pol not in POLARIZATIONS:
        raise ValueError(f"pol must be one of {POLARIZATIONS}")
    n = jnp.asarray(n) + 0j
    d = jnp.asarray(d, dtype=n.real.dtype)
    n_in = jnp.asarray(n_in) + 0j
    n_out = jnp.asarray(n_out) + 0j
    wl = jnp.asarray(wavelengths, dtype=n.real.dtype)
    angle = jnp.asarray(angle, dtype=n.real.dtype)
    if pol == "unpolarized":
        return _average(
            _solve_pol("s", n, d, n_in, n_out, wl, angle, incoherent),
            _solve_pol("p", n, d, n_in, n_out, wl, angle, incoherent),
        )
    return _solve_pol(pol, n, d, n_in, n_out, wl, angle, incoherent)


solve_arrays_jit = jax.jit(solve_arrays, static_argnames=("incoherent", "pol"))


def reverse_result(res: OpticalResult) -> OpticalResult:
    """Map a result solved on the reversed stack back to the original orientation."""
    d = res.d[::-1]
    c_f, c_b, c_x = _mirror_coeffs(res.c_f, res.c_b, res.c_x, res.q, d)
    e_f, e_b, e_x = _mirror_coeffs(res.e_f, res.e_b, res.e_x, res.q, d)
    return OpticalResult(
        res.R, res.T, res.A[::-1], c_f, c_b, c_x, res.alpha[::-1], res.q[::-1], d, e_f, e_b, e_x
    )
