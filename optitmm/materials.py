"""Materials: tabulated nk files (SIMsalabim format) and dispersion models.

Every material returns its complex refractive index n + ik (k >= 0 absorbing)
at vacuum wavelengths given in metres.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from .constants import HC_EV_M
from .kk import MODEL_GRID, model_kk_matrix


class MaterialError(ValueError):
    """A material could not be found, parsed or evaluated.

    Subclass of :class:`ValueError`, raised by the readers, the material classes and
    :class:`MaterialLibrary`.
    """


def _is_concrete(x) -> bool:
    """Return True if `x` is a concrete value rather than a JAX tracer.

    Parameters
    ----------
    x : object
        Value to test.

    Returns
    -------
    concrete : bool
        False when `x` is a :class:`jax.core.Tracer` (inside ``jit``/``grad``).
    """
    return not isinstance(x, jax.core.Tracer)


class Material:
    """Base class for materials: anything with a name and ``nk(wavelengths)``.

    Subclasses provide a ``name`` attribute and implement :meth:`nk`; they may
    override :attr:`wavelength_range` when the optical constants are only defined
    over a limited wavelength range.

    Attributes
    ----------
    name : str
        Display name of the material (defined by the subclasses).
    """


    def nk(self, wavelengths) -> jax.Array:  # pragma: no cover - interface
        """Complex refractive index at the given wavelengths.

        Parameters
        ----------
        wavelengths : array_like
            Vacuum wavelengths in m.

        Returns
        -------
        nk : jax.Array
            Complex refractive index n + ik (k >= 0 for absorption), same shape as
            `wavelengths`.

        Raises
        ------
        NotImplementedError
            Always, in the base class; subclasses implement it.
        """
        raise NotImplementedError

    @property
    def wavelength_range(self) -> tuple[float, float] | None:
        """Valid wavelength range ``(min, max)`` in m, or None if unbounded."""
        return None


# ----------------------------------------------------------------------------
# Tabulated materials
# ----------------------------------------------------------------------------


@dataclass
class TabulatedMaterial(Material):
    """Tabulated material: n, k measured at discrete wavelengths, interpolated linearly.

    Requests outside the tabulated range raise :class:`MaterialError` unless
    `extrapolate` is True, in which case the end values are held constant.
    The data are sorted by wavelength on construction. Usually created with
    :func:`load_nk_file` from a SIMsalabim ``nk_<name>.txt`` file.

    Parameters
    ----------
    name : str
        Display name of the material.
    wavelengths : numpy.ndarray
        Tabulated vacuum wavelengths in m (at least two, no duplicates).
    n : numpy.ndarray
        Real part of the refractive index at `wavelengths`.
    k : numpy.ndarray
        Extinction coefficient (imaginary part, >= 0 for absorption) at
        `wavelengths`.
    extrapolate : bool, optional
        If True, hold the end values constant outside the tabulated range instead
        of raising. Default is False.
    source : str or None, optional
        Where the data came from (e.g. the file path); used in error messages.
        Default is None.

    Raises
    ------
    MaterialError
        If fewer than two wavelengths are given or a wavelength is duplicated.
    """

    name: str
    wavelengths: np.ndarray
    n: np.ndarray
    k: np.ndarray
    extrapolate: bool = False
    source: str | None = None

    def __post_init__(self):
        wl = np.asarray(self.wavelengths, dtype=float)
        order = np.argsort(wl)
        self.wavelengths = wl[order]
        self.n = np.asarray(self.n, dtype=float)[order]
        self.k = np.asarray(self.k, dtype=float)[order]
        if self.wavelengths.size < 2:
            raise MaterialError(f"{self.name}: need at least two tabulated wavelengths")
        if np.any(np.diff(self.wavelengths) <= 0):
            raise MaterialError(f"{self.name}: duplicate wavelengths in nk data")

    @property
    def wavelength_range(self):
        """Tabulated wavelength range ``(min, max)`` in m."""
        return float(self.wavelengths[0]), float(self.wavelengths[-1])

    def check_range(self, wavelengths) -> None:
        """Check that the requested wavelengths lie in the tabulated range.

        The check is skipped when `extrapolate` is True or when `wavelengths` is a
        JAX tracer. A relative tolerance of 1e-6 of the range width is allowed at
        both ends.

        Parameters
        ----------
        wavelengths : array_like
            Vacuum wavelengths in m.

        Raises
        ------
        MaterialError
            If any wavelength lies outside the tabulated range and `extrapolate`
            is False.
        """
        if self.extrapolate or not _is_concrete(wavelengths):
            return
        wl = np.asarray(wavelengths)
        lo, hi = self.wavelength_range
        tol = 1e-6 * (hi - lo)
        if wl.min() < lo - tol or wl.max() > hi + tol:
            where = f" ({self.source})" if self.source else ""
            raise MaterialError(
                f"Material '{self.name}'{where} is tabulated from {lo * 1e9:.1f} to {hi * 1e9:.1f} nm, "
                f"but {wl.min() * 1e9:.1f}-{wl.max() * 1e9:.1f} nm was requested. Narrow the wavelength "
                "range or set extrapolate: true for this material."
            )

    def nk(self, wavelengths):
        """Complex refractive index, linearly interpolated in wavelength.

        Parameters
        ----------
        wavelengths : array_like
            Vacuum wavelengths in m.

        Returns
        -------
        nk : jax.Array
            Complex refractive index n + ik, same shape as `wavelengths`. Outside the
            tabulated range (with `extrapolate` True) the end values are used.

        Raises
        ------
        MaterialError
            If a wavelength lies outside the tabulated range and `extrapolate` is
            False (see :meth:`check_range`).
        """
        self.check_range(wavelengths)
        wl = jnp.asarray(wavelengths)
        n = jnp.interp(wl, self.wavelengths, self.n)
        k = jnp.interp(wl, self.wavelengths, self.k)
        return n + 1j * k


def read_table(path: str | os.PathLike, columns: Sequence[str]) -> dict[str, np.ndarray]:
    """Read a SIMsalabim-style whitespace table with a one-line header.

    The header must contain the requested column names (any order, case
    insensitive). Comment lines starting with ``#`` or ``*`` and blank lines are
    ignored; commas are treated as whitespace.

    Parameters
    ----------
    path : str or os.PathLike
        Path of the table file.
    columns : sequence of str
        Column names to read.

    Returns
    -------
    table : dict of str to numpy.ndarray
        One array per requested column, keyed by the names as given in `columns`.

    Raises
    ------
    MaterialError
        If the file does not exist or is empty, the header lacks a requested
        column, a value cannot be parsed as a number, or there are no data rows.
    """
    path = Path(path)
    if not path.is_file():
        raise MaterialError(f"File not found: {path}")
    lines = [ln.strip() for ln in path.read_text().splitlines()]
    lines = [ln for ln in lines if ln and not ln.startswith(("#", "*"))]
    if not lines:
        raise MaterialError(f"{path} is empty")
    header = lines[0].replace(",", " ").split()
    lower = [h.lower() for h in header]
    try:
        idx = [lower.index(c.lower()) for c in columns]
    except ValueError:
        raise MaterialError(
            f"{path}: header {header} must contain columns {list(columns)}"
        ) from None
    try:
        data = np.array([[float(v) for v in ln.replace(",", " ").split()] for ln in lines[1:]])
    except ValueError as exc:
        raise MaterialError(f"{path}: could not parse numbers ({exc})") from None
    if data.ndim != 2 or data.shape[0] == 0:
        raise MaterialError(f"{path}: no data rows")
    return {c: data[:, i] for c, i in zip(columns, idx)}


def load_nk_file(path: str | os.PathLike, name: str | None = None, extrapolate: bool = False) -> TabulatedMaterial:
    """Load a tabulated material from an nk file with header ``lambda n k``.

    The file is a SIMsalabim-style table (see :func:`read_table`) with
    wavelengths in m.

    Parameters
    ----------
    path : str or os.PathLike
        Path of the nk file.
    name : str or None, optional
        Material name. Default is None: the file stem, without an ``nk_`` prefix
        (``nk_ITO.txt`` gives ``"ITO"``).
    extrapolate : bool, optional
        If True, hold the end values constant outside the tabulated range instead
        of raising. Default is False.

    Returns
    -------
    material : TabulatedMaterial
        The tabulated material, with `source` set to the file path.

    Raises
    ------
    MaterialError
        If the file cannot be read (see :func:`read_table`), or if the largest
        wavelength exceeds 1e-3, i.e. the wavelengths look like nm instead of m.
    """
    path = Path(path)
    if name is None:
        name = path.stem[3:] if path.stem.startswith("nk_") else path.stem
    t = read_table(path, ["lambda", "n", "k"])
    if t["lambda"].max() > 1e-3:
        raise MaterialError(
            f"{path}: wavelengths look like nm, but SI units (m) are expected, e.g. 300E-9"
        )
    return TabulatedMaterial(name, t["lambda"], t["n"], t["k"], extrapolate, str(path))


def write_nk_file(path: str | os.PathLike, wavelengths, nk) -> None:
    """Write n, k to a file in SIMsalabim format.

    The file has the header ``lambda n k`` and one row per wavelength, written
    with format ``%.6e``.

    Parameters
    ----------
    path : str or os.PathLike
        Output file path.
    wavelengths : array_like
        Vacuum wavelengths in m.
    nk : array_like
        Complex refractive index n + ik at `wavelengths`.
    """
    nk = np.asarray(nk)
    data = np.column_stack([np.asarray(wavelengths), nk.real, nk.imag])
    np.savetxt(path, data, fmt="%.6e", header="lambda n k", comments="")


# ----------------------------------------------------------------------------
# Constant and dispersion-model materials
# ----------------------------------------------------------------------------


@dataclass
class ConstantMaterial(Material):
    """Material with a wavelength-independent refractive index n + ik.

    Parameters
    ----------
    n : float
        Real part of the refractive index.
    k : float, optional
        Extinction coefficient. Default is 0.
    name : str, optional
        Display name. Default is ``"constant"``.
    """

    n: float
    k: float = 0.0
    name: str = "constant"

    def nk(self, wavelengths):
        """Constant complex refractive index at the given wavelengths.

        Parameters
        ----------
        wavelengths : array_like
            Vacuum wavelengths in m (only their shape is used).

        Returns
        -------
        nk : jax.Array
            Complex index n + ik, same shape as `wavelengths`.
        """
        wl = jnp.asarray(wavelengths)
        return jnp.full(wl.shape, self.n + 1j * self.k)


def _energy_ev(wavelengths):
    """Convert vacuum wavelengths in m to photon energies in eV."""
    return HC_EV_M / jnp.asarray(wavelengths)


def _um(wavelengths):
    """Convert wavelengths from m to um."""
    return jnp.asarray(wavelengths) * 1e6


def _eps_inf(wl, p):
    return jnp.full(jnp.shape(wl), p["value"] + 0j)


def _cauchy(wl, p):
    lam = _um(wl)
    n = p["A"] + p.get("B", 0.0) / lam**2 + p.get("C", 0.0) / lam**4
    return (n + 0j) ** 2


def _sellmeier(wl, p):
    lam2 = _um(wl) ** 2
    eps = jnp.zeros(jnp.shape(wl)) + 0j
    for b, c in zip(p["B"], p["C"]):
        eps = eps + b * lam2 / (lam2 - c)
    return eps


def _lorentz(wl, p):
    E = _energy_ev(wl)
    return p["A"] * p["E0"] ** 2 / (p["E0"] ** 2 - E**2 - 1j * p["C"] * E)


def _drude(wl, p):
    E = _energy_ev(wl)
    return -p["Ep"] ** 2 / (E**2 + 1j * p["Gamma"] * E)


def _safe_above(E, Eg):
    """Mask energies above a gap and replace the others by a safe value.

    Parameters
    ----------
    E : jax.Array
        Photon energies in eV.
    Eg : float
        Gap energy in eV.

    Returns
    -------
    above : jax.Array
        Boolean mask ``E > Eg``.
    Es : jax.Array
        `E` where `above`, otherwise ``Eg + 1``, so that expressions evaluated on
        `Es` stay finite (and have finite gradients) below the gap.
    """
    above = E > Eg
    return above, jnp.where(above, E, Eg + 1.0)


def _tauc_lorentz_e2(E, p):
    """Tauc-Lorentz imaginary permittivity (Jellison-Modine).

    Parameters
    ----------
    E : jax.Array
        Photon energies in eV.
    p : mapping
        Term parameters ``A``, ``E0``, ``C`` and ``Eg`` (energies in eV).

    Returns
    -------
    eps2 : jax.Array
        ``A E0 C (E - Eg)^2 / ((E^2 - E0^2)^2 + C^2 E^2) / E`` above ``Eg``,
        zero below.
    """
    above, Es = _safe_above(E, p["Eg"])
    val = p["A"] * p["E0"] * p["C"] * (Es - p["Eg"]) ** 2 / (
        ((Es**2 - p["E0"] ** 2) ** 2 + p["C"] ** 2 * Es**2) * Es)
    return jnp.where(above, val, 0.0)


def _cody_lorentz_e2(E, p):
    """Cody-Lorentz imaginary permittivity (Ferlauto et al., 2002).

    Above ``Et`` the result is the Cody gap function
    ``G(E) = (E - Eg)^2 / ((E - Eg)^2 + Ep^2)`` times the Lorentz oscillator
    ``L(E) = A E0 C E / ((E^2 - E0^2)^2 + C^2 E^2)``. Below ``Et`` an Urbach tail
    ``Et G(Et) L(Et) / E exp((E - Et) / Eu)`` continues it; the tail is zero when
    ``Et <= Eg``.

    Parameters
    ----------
    E : jax.Array
        Photon energies in eV.
    p : mapping
        Term parameters ``A``, ``E0``, ``C``, ``Eg``, ``Ep`` and optionally ``Et``
        (default ``Eg``) and ``Eu`` (default 0.05), all in eV except ``A``.

    Returns
    -------
    eps2 : jax.Array
        Imaginary part of the permittivity at `E`.
    """
    Eg, Ep = p["Eg"], p["Ep"]
    Et = p.get("Et", Eg)
    Eu = p.get("Eu", 0.05)

    def GL(x):
        G = (x - Eg) ** 2 / ((x - Eg) ** 2 + Ep**2)
        L = p["A"] * p["E0"] * p["C"] * x / ((x**2 - p["E0"] ** 2) ** 2 + p["C"] ** 2 * x**2)
        return G * L

    above, Es = _safe_above(E, Et)
    Eb = jnp.where(above, Et, E)
    urbach = Et * jnp.where(Et > Eg, GL(Et), 0.0) / Eb * jnp.exp((Eb - Et) / Eu)
    return jnp.where(above, GL(Es), urbach)


def _gaussian_e2(E, p):
    """Gaussian oscillator imaginary permittivity, antisymmetric in E.

    Parameters
    ----------
    E : jax.Array
        Photon energies in eV.
    p : mapping
        Term parameters ``A`` (amplitude), ``E0`` (centre, eV) and ``B`` (full
        width at half maximum, eV).

    Returns
    -------
    eps2 : jax.Array
        ``A (exp(-((E - E0)/sigma)^2) - exp(-((E + E0)/sigma)^2))`` with
        ``sigma = B / (2 sqrt(ln 2))``.
    """
    sigma = p["B"] / (2 * jnp.sqrt(jnp.log(2.0)))
    return p["A"] * (jnp.exp(-(((E - p["E0"]) / sigma) ** 2)) - jnp.exp(-(((E + p["E0"]) / sigma) ** 2)))


@dataclass(frozen=True)
class TermType:
    """A kind of dispersion term: its parameters and contribution to epsilon.

    Registered in :data:`TERM_TYPES` by `name`. A term type is defined either by a
    closed-form `eps` (as a function of wavelength) or by `eps2` (as a function of
    energy), in which case the real part follows by a numerical Kramers-Kronig
    transform.

    Parameters
    ----------
    name : str
        Term name used in model specifications (e.g. ``"tauc_lorentz"``).
    parameters : tuple of str
        Required parameter names.
    eps : callable or None
        ``eps(wavelengths, params)`` giving the complex permittivity contribution
        at wavelengths in m, or None for terms defined by `eps2`.
    optional : tuple of str, optional
        Optional parameter names. Default is ``()``.
    eps2 : callable or None, optional
        ``eps2(energies_ev, params)`` giving the imaginary permittivity at photon
        energies in eV; the real part is obtained by Kramers-Kronig. Default is
        None.
    kk_consistent : bool, optional
        Whether the contribution satisfies the Kramers-Kronig relations. Default
        is True.
    doc : str, optional
        Short human-readable description. Default is ``""``.
    """

    name: str
    parameters: tuple[str, ...]
    eps: Callable[[Any, Mapping[str, Any]], jax.Array] | None
    optional: tuple[str, ...] = ()
    eps2: Callable[[Any, Mapping[str, Any]], jax.Array] | None = None  # eV -> eps2; eps1 by KK
    kk_consistent: bool = True
    doc: str = ""


TERM_TYPES: dict[str, TermType] = {
    t.name: t
    for t in [
        TermType("eps_inf", ("value",), _eps_inf, doc="constant background epsilon"),
        TermType("cauchy", ("A",), _cauchy, ("B", "C"), kk_consistent=False,
                 doc="n = A + B/lambda^2 + C/lambda^4 (lambda in um); use alone, k = 0"),
        TermType("sellmeier", ("B", "C"), _sellmeier, kk_consistent=False,
                 doc="eps += sum B_i lambda^2/(lambda^2 - C_i) (lambda in um); add eps_inf 1"),
        TermType("lorentz", ("A", "E0", "C"), _lorentz,
                 doc="eps += A E0^2/(E0^2 - E^2 - i C E), energies in eV"),
        TermType("drude", ("Ep", "Gamma"), _drude, doc="eps += -Ep^2/(E^2 + i Gamma E), eV"),
        TermType("tauc_lorentz", ("A", "E0", "C", "Eg"), None, eps2=_tauc_lorentz_e2,
                 doc="Jellison-Modine Tauc-Lorentz (eV); eps1 by numerical KK"),
        TermType("cody_lorentz", ("A", "E0", "C", "Eg", "Ep"), None, ("Et", "Eu"), eps2=_cody_lorentz_e2,
                 doc="Cody-Lorentz with optional Urbach tail Et, Eu (eV); eps1 by numerical KK"),
        TermType("gaussian", ("A", "E0", "B"), None, eps2=_gaussian_e2,
                 doc="Gaussian oscillator, B = FWHM (eV); eps1 by numerical KK"),
    ]
}


@dataclass
class Term:
    """One term of a dispersion model with its parameter values.

    Parameters
    ----------
    kind : str
        Term type, a key of :data:`TERM_TYPES`: ``"eps_inf"``, ``"cauchy"``,
        ``"sellmeier"``, ``"lorentz"``, ``"drude"``, ``"tauc_lorentz"``,
        ``"cody_lorentz"`` or ``"gaussian"``.
    params : dict
        Parameter values by name. Energies and widths are in eV; Cauchy and
        Sellmeier wavelengths are in um.

    Raises
    ------
    MaterialError
        If `kind` is unknown, or a required parameter is missing or an unknown
        parameter is given.
    """

    kind: str
    params: dict[str, Any]

    def __post_init__(self):
        if self.kind not in TERM_TYPES:
            raise MaterialError(
                f"Unknown dispersion term '{self.kind}'. Available: {sorted(TERM_TYPES)}"
            )
        tt = TERM_TYPES[self.kind]
        missing = [p for p in tt.parameters if p not in self.params]
        unknown = [p for p in self.params if p not in tt.parameters + tt.optional]
        if missing or unknown:
            raise MaterialError(
                f"Term '{self.kind}' takes parameters {list(tt.parameters + tt.optional)}; "
                f"missing {missing}, unknown {unknown}"
            )

    @property
    def kk_numerical(self) -> bool:
        """Whether the term is defined by eps2 (eps1 from a numerical KK transform)."""
        return TERM_TYPES[self.kind].eps2 is not None

    def eps(self, wavelengths, params=None):
        """Analytic epsilon contribution (terms with a closed form only).

        Parameters
        ----------
        wavelengths : array_like
            Vacuum wavelengths in m.
        params : mapping, optional
            Parameter values to use instead of :attr:`params`. Default is None.

        Returns
        -------
        eps : jax.Array
            Complex permittivity contribution at `wavelengths`.
        """
        return TERM_TYPES[self.kind].eps(wavelengths, self.params if params is None else params)

    def eps2(self, energies_ev, params=None):
        """Imaginary permittivity of an eps2-defined term (see :attr:`kk_numerical`).

        Parameters
        ----------
        energies_ev : array_like
            Photon energies in eV.
        params : mapping, optional
            Parameter values to use instead of :attr:`params`. Default is None.

        Returns
        -------
        eps2 : jax.Array
            Imaginary part of the permittivity at `energies_ev`.
        """
        return TERM_TYPES[self.kind].eps2(energies_ev, self.params if params is None else params)


@dataclass
class DispersionModel(Material):
    """Dispersion model: n + ik = sqrt(sum of epsilon terms), root with k >= 0.

    Terms with a closed form contribute their complex permittivity directly. Terms
    defined only by eps2 contribute eps2 at the requested energies, and their eps1
    is obtained by an exact Kramers-Kronig transform of the summed eps2 on the
    fixed energy grid :data:`~optitmm.kk.MODEL_GRID`
    (:func:`~optitmm.kk.model_kk_matrix`). Energies are E = hc/lambda in eV.
    The parameters form a JAX pytree (:meth:`params`), so the model can be
    differentiated and fitted in an inversion.

    Parameters
    ----------
    terms : list of Term
        The terms, summed in the permittivity.
    name : str, optional
        Display name. Default is ``"model"``.

    Raises
    ------
    MaterialError
        If `terms` is empty.
    """

    terms: list[Term]
    name: str = "model"

    def __post_init__(self):
        if not self.terms:
            raise MaterialError(f"Dispersion model '{self.name}' has no terms")

    def params(self) -> list[dict[str, Any]]:
        """Parameter values, one dict per term (a JAX pytree).

        Returns
        -------
        params : list of dict
            Copies of each term's parameter dict, in term order.
        """
        return [dict(t.params) for t in self.terms]

    def eps(self, wavelengths, params=None):
        """Complex permittivity: the sum of all term contributions.

        Parameters
        ----------
        wavelengths : array_like
            Vacuum wavelengths in m. Must be concrete (not traced) if the model
            has eps2-defined (Kramers-Kronig) terms.
        params : list of dict, optional
            Parameter values, one dict per term, as returned by :meth:`params`.
            Default is None (the terms' own values).

        Returns
        -------
        eps : jax.Array
            Complex permittivity at `wavelengths`.

        Raises
        ------
        MaterialError
            If the model has Kramers-Kronig terms and `wavelengths` is a JAX tracer.
        """
        params = self.params() if params is None else params
        total = 0j
        eps2_grid = None
        E = None
        for term, p in zip(self.terms, params):
            if term.kk_numerical:
                if E is None:
                    E = _energy_ev(wavelengths)
                total = total + 1j * term.eps2(E, p)
                g = term.eps2(jnp.asarray(MODEL_GRID), p)
                eps2_grid = g if eps2_grid is None else eps2_grid + g
            else:
                total = total + term.eps(wavelengths, p)
        if eps2_grid is not None:
            if not _is_concrete(wavelengths):
                raise MaterialError("KK-based terms need concrete (non-traced) wavelengths")
            K = model_kk_matrix(HC_EV_M / np.asarray(wavelengths, dtype=float))
            total = total + jnp.asarray(K) @ eps2_grid
        return total

    def nk(self, wavelengths, params=None):
        """Complex refractive index, the square root of :meth:`eps` with k >= 0.

        Parameters
        ----------
        wavelengths : array_like
            Vacuum wavelengths in m.
        params : list of dict, optional
            Parameter values, one dict per term. Default is None (the terms' own
            values).

        Returns
        -------
        nk : jax.Array
            Complex refractive index n + ik at `wavelengths`.

        Raises
        ------
        MaterialError
            See :meth:`eps`.
        """
        nk = jnp.sqrt(self.eps(wavelengths, params))
        return jnp.where(nk.imag < 0, -nk, nk)

    @classmethod
    def from_spec(cls, spec: Sequence[Mapping[str, Any]], name: str = "model") -> "DispersionModel":
        """Build a dispersion model from a list of term mappings.

        Parameters
        ----------
        spec : sequence of mapping
            One mapping per term, with the term type under ``"term"`` and its
            parameters as the other keys, e.g.
            ``{"term": "tauc_lorentz", "A": 60, "E0": 3.5, "C": 1.0, "Eg": 1.6}``.
        name : str, optional
            Display name. Default is ``"model"``.

        Returns
        -------
        model : DispersionModel
            The dispersion model.

        Raises
        ------
        MaterialError
            If a term has no ``"term"`` key (or is invalid, see :class:`Term`).
        """
        terms = []
        for item in spec:
            item = dict(item)
            kind = item.pop("term", None)
            if kind is None:
                raise MaterialError(f"Each model term needs a 'term' key, got {item}")
            terms.append(Term(kind, item))
        return cls(terms, name)


# ----------------------------------------------------------------------------
# Resolving material references
# ----------------------------------------------------------------------------

VACUUM_NAMES = {"air", "vacuum"}


class MaterialLibrary:
    """Resolves material references (names, dicts, Material objects) from a directory.

    A name ``X`` refers to ``<materials_dir>/nk_X.txt``. ``Air`` and ``Vacuum``
    always mean n = 1 (tabulated air files would only limit the wavelength range).
    Materials resolved by name are cached.

    Parameters
    ----------
    materials_dir : str or os.PathLike, optional
        Directory holding the ``nk_<name>.txt`` files. Default is ``"."``.

    Attributes
    ----------
    materials_dir : pathlib.Path
        The materials directory.
    """

    def __init__(self, materials_dir: str | os.PathLike = "."):
        self.materials_dir = Path(materials_dir)
        self._cache: dict[str, Material] = {}

    def resolve(self, spec: Any) -> Material:
        """Turn a material reference into a :class:`Material`.

        Parameters
        ----------
        spec : Material, str or mapping
            A :class:`Material` (returned as is); a name (``nk_<name>.txt`` in the
            materials directory, a file in it, or a path; ``Air``/``Vacuum``
            give n = 1); or a mapping with ``"model"`` (a dispersion model
            specification, see :meth:`DispersionModel.from_spec`), ``"file"`` (an
            nk file, relative to the materials directory unless absolute),
            ``"n"`` (and optionally ``"k"``) for a constant material, or
            ``"name"``. Mappings may also give ``"name"`` (display name) and
            ``"extrapolate"`` (for tabulated materials).

        Returns
        -------
        material : Material
            The resolved material.

        Raises
        ------
        MaterialError
            If `spec` cannot be interpreted, or the material cannot be found or
            loaded.
        """
        if isinstance(spec, Material):
            return spec
        if isinstance(spec, str):
            return self._by_name(spec)
        if isinstance(spec, Mapping):
            return self._from_mapping(spec)
        raise MaterialError(f"Cannot interpret material {spec!r}")

    def _by_name(self, name: str, extrapolate: bool = False) -> Material:
        """Resolve a material by name, with caching.

        Looks for ``<materials_dir>/nk_<name>.txt``, then ``<materials_dir>/<name>``,
        then `name` as a path. ``Air`` and ``Vacuum`` (any case) give a constant
        n = 1 material.

        Parameters
        ----------
        name : str
            Material name or file path.
        extrapolate : bool, optional
            Passed to :func:`load_nk_file`. Default is False.

        Returns
        -------
        material : Material
            The resolved material.

        Raises
        ------
        MaterialError
            If no matching file is found.
        """
        key = f"{name}|{extrapolate}"
        if key in self._cache:
            return self._cache[key]
        if name.lower() in VACUUM_NAMES:
            self._cache[key] = ConstantMaterial(1.0, 0.0, name)
            return self._cache[key]
        candidates = [self.materials_dir / f"nk_{name}.txt", self.materials_dir / name, Path(name)]
        for path in candidates:
            if path.is_file():
                mat = load_nk_file(path, name if path.name.startswith("nk_") else None, extrapolate)
                break
        else:
            raise MaterialError(
                f"Material '{name}' not found: looked for {candidates[0]} (SIMsalabim format, "
                "header 'lambda n k', wavelength in m)"
            )
        self._cache[key] = mat
        return mat

    def _from_mapping(self, spec: Mapping[str, Any]) -> Material:
        """Resolve a material given as a mapping.

        The keys are checked in the order ``"model"``, ``"file"``, ``"n"``,
        ``"name"``; the first one present decides the material type.

        Parameters
        ----------
        spec : mapping
            Material specification (see :meth:`resolve`).

        Returns
        -------
        material : Material
            The resolved material.

        Raises
        ------
        MaterialError
            If none of the recognised keys is present.
        """
        spec = dict(spec)
        extrapolate = bool(spec.pop("extrapolate", False))
        if "model" in spec:
            return DispersionModel.from_spec(spec["model"], spec.get("name", "model"))
        if "file" in spec:
            path = Path(spec["file"])
            if not path.is_absolute():
                path = self.materials_dir / path
            return load_nk_file(path, spec.get("name"), extrapolate)
        if "n" in spec:
            return ConstantMaterial(float(spec["n"]), float(spec.get("k", 0.0)), spec.get("name", "constant"))
        if "name" in spec:
            return self._by_name(spec["name"], extrapolate)
        raise MaterialError(
            f"Material {spec} needs one of: a name, 'file', 'model', or 'n' (and 'k')"
        )


def material_label(spec: Any) -> str:
    """Default display name for a material reference.

    Parameters
    ----------
    spec : Material, str or mapping
        Material reference, as accepted by :meth:`MaterialLibrary.resolve`.

    Returns
    -------
    label : str
        For a :class:`Material`, its name. A string is returned unchanged unless
        it starts with ``nk_``, in which case the prefix and file extension are
        dropped. For a mapping, its ``"name"``, else the ``"file"`` stem without
        ``nk_``, else ``"model"`` or ``"constant"``. Anything else gives
        ``"material"``.
    """
    if isinstance(spec, Material):
        return spec.name
    if isinstance(spec, str):
        return Path(spec).stem[3:] if spec.startswith("nk_") else spec
    if isinstance(spec, Mapping):
        if "name" in spec:
            return str(spec["name"])
        if "file" in spec:
            stem = Path(spec["file"]).stem
            return stem[3:] if stem.startswith("nk_") else stem
        if "model" in spec:
            return "model"
        return "constant"
    return "material"
