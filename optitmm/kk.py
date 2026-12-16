"""Kramers-Kronig transforms as matrices.

For a function f(E) that is piecewise linear on ``source`` energies and zero
outside them, the principal-value integral::

    g(c) = (2 / pi) P int_0^inf E' f(E') / (E'^2 - c^2) dE'

is exactly ``kk_matrix(source, target) @ f``. It turns eps2 into eps1 - eps_inf,
or k into n - n_inf. The matrix depends only on the grids, so it is computed
once with NumPy and then used inside JAX code (linear, so differentiable).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

_TINY = 1e-12


def _cauchy_coeffs(src: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Build the principal-value Cauchy integral of a piecewise-linear function.

    Returns ``M`` with ``sum_j M[t, j] f_j = P int f(E') / (E' - c_t) dE'`` over
    the source range, for ``f`` piecewise linear on ``src`` with node values
    ``f_j``. Logarithms that diverge where a node coincides with ``c_t`` are
    dropped, since their infinite parts cancel between neighbouring segments.

    Parameters
    ----------
    src : numpy.ndarray
        Strictly increasing source nodes, shape ``(S,)``.
    c : numpy.ndarray
        Pole positions ``c_t``, shape ``(T,)``, in the units of ``src``.

    Returns
    -------
    M : numpy.ndarray
        Coefficient matrix, shape ``(T, S)``.
    """
    a, b = src[:-1], src[1:]
    h = b - a
    ca = c[:, None] - a[None, :]
    bc = b[None, :] - c[:, None]
    # ln|b - c| - ln|a - c|, dropping logs that vanish at nodes coinciding with c
    # (their infinite parts cancel between neighbouring segments).
    la = np.where(np.abs(ca) < _TINY, 0.0, np.log(np.maximum(np.abs(ca), _TINY)))
    lb = np.where(np.abs(bc) < _TINY, 0.0, np.log(np.maximum(np.abs(bc), _TINY)))
    L = lb - la
    coef_a = bc / h * L - 1.0
    coef_b = ca / h * L + 1.0
    M = np.zeros((c.size, src.size))
    M[:, :-1] += coef_a
    M[:, 1:] += coef_b
    return M


def kk_matrix(source, target) -> np.ndarray:
    """Build the matrix K with g(target) = K @ f(source); see the module docstring.

    ``f`` is taken as piecewise linear on ``source`` and zero outside
    [source[0], source[-1]], so it should go to zero at the ends to avoid a log
    singularity there.

    Parameters
    ----------
    source : array_like
        Energies on which ``f`` is given, shape ``(S,)``; must be strictly
        increasing and non-negative.
    target : array_like
        Energies at which ``g`` is evaluated, shape ``(T,)``, in the same unit
        as ``source``.

    Returns
    -------
    K : numpy.ndarray
        Kramers-Kronig matrix, shape ``(T, S)``.

    Raises
    ------
    ValueError
        If ``source`` is not strictly increasing or ``source[0]`` is negative.
    """
    src = np.asarray(source, dtype=float)
    tgt = np.asarray(target, dtype=float)
    if np.any(np.diff(src) <= 0) or src[0] < 0:
        raise ValueError("source energies must be positive and strictly increasing")
    return (_cauchy_coeffs(src, tgt) + _cauchy_coeffs(src, -tgt)) / np.pi


# Fine energy grid (eV) for models defined through eps2 only.
MODEL_GRID = np.concatenate([np.arange(0.005, 10.0, 0.005), np.arange(10.0, 80.0 + 1e-9, 0.05)])


@lru_cache(maxsize=64)
def _model_matrix_cached(target_bytes: bytes) -> np.ndarray:
    """Return :func:`kk_matrix` from ``MODEL_GRID`` to float64 energies given as bytes.

    The energies are passed as bytes so they are hashable for the LRU cache.
    """
    target = np.frombuffer(target_bytes, dtype=float)
    return kk_matrix(MODEL_GRID, target)


def model_kk_matrix(target_energies) -> np.ndarray:
    """Return the KK matrix from ``MODEL_GRID`` to the given energies (cached).

    Used for dispersion models defined through eps2 only, which are evaluated
    on the fine energy grid ``MODEL_GRID``.

    Parameters
    ----------
    target_energies : array_like
        Energies at which the transform is evaluated, shape ``(T,)``, in eV.

    Returns
    -------
    K : numpy.ndarray
        Kramers-Kronig matrix, shape ``(T, len(MODEL_GRID))``. The array is
        shared through the cache, so it should not be modified in place.
    """
    return _model_matrix_cached(np.ascontiguousarray(target_energies, dtype=float).tobytes())
