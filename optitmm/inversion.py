"""Inversion: recover n, k (and optionally thicknesses) from measured R/T spectra.

The inversion runs in three stages (docs/design.md section 9, ADR 0003):

0. Thickness search: a Cauchy n plus the sample thicknesses over the transparent
   range, many starting points evaluated at once, then refined by gradients.
1. Model fit: a Kramers-Kronig-consistent dispersion model plus thicknesses.
2. KK refinement: ``k = k_model + dk``, ``n = n_model + KK[dk]``, smoothness-penalised.

All fitting functions are pure JAX (:meth:`InversionProblem.residuals`,
:meth:`InversionProblem.log_likelihood`), so other samplers (optimPV, numpyro NUTS)
can reuse them.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from . import core
from .constants import HC_EV_M
from .kk import kk_matrix
from .materials import DispersionModel, MaterialError, MaterialLibrary, write_nk_file
from .stack import Stack

UNKNOWN = "unknown"
_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(7)  # Gauss-Hermite (probabilists') nodes
_GH_W = _GH_W / _GH_W.sum()


@dataclass
class Measurement:
    """One measured spectrum of one sample (values as fractions 0-1).

    The wavelengths and values are converted to float arrays and sorted by
    increasing wavelength on construction.

    Parameters
    ----------
    kind : str
        ``"R"`` (reflectance) or ``"T"`` (transmittance).
    wavelengths : numpy.ndarray
        Vacuum wavelengths in m, shape ``(N,)``.
    values : numpy.ndarray
        Measured reflectance or transmittance as fractions 0-1, shape ``(N,)``.
    angle_deg : float, optional
        Angle of incidence in the incident medium, in deg. Default is ``0.0``.
    polarization : str, optional
        ``"s"``, ``"p"`` or ``"unpolarized"``. Default is ``"unpolarized"``.
    illumination_side : str, optional
        ``"front"`` (light from the incident medium) or ``"back"`` (light from the
        exit medium). Default is ``"front"``.
    noise : float, optional
        Noise level: the standard deviation of the spectrum's random error, as a
        fraction; it sets the spectrum's weight in the residuals and likelihood.
        Default is ``0.005``.
    name : str, optional
        Label of the spectrum. If empty, :class:`InversionProblem` names it
        ``"<sample>_<kind>"``. Default is ``""``.

    Raises
    ------
    ValueError
        If ``kind`` is not ``"R"`` or ``"T"``.
    """

    kind: str  # "R" or "T"
    wavelengths: np.ndarray  # m
    values: np.ndarray
    angle_deg: float = 0.0
    polarization: str = "unpolarized"
    illumination_side: str = "front"
    noise: float = 0.005
    name: str = ""

    def __post_init__(self):
        if self.kind not in ("R", "T"):
            raise ValueError("Measurement kind must be 'R' or 'T'")
        order = np.argsort(self.wavelengths)
        self.wavelengths = np.asarray(self.wavelengths, dtype=float)[order]
        self.values = np.asarray(self.values, dtype=float)[order]

    @classmethod
    def from_file(cls, path, kind: str, scale: str = "fraction", wavelength_unit: str = "m",
                  **kwargs) -> "Measurement":
        """Read a measured spectrum from a two-column text file.

        The first line is a header and is skipped; columns are whitespace or comma
        separated, and only the first two columns (wavelength, value) are read.

        Parameters
        ----------
        path : str or os.PathLike
            File to read.
        kind : str
            ``"R"`` or ``"T"``.
        scale : str, optional
            ``"fraction"`` (values 0-1) or ``"percent"`` (values are divided by
            100). Default is ``"fraction"``.
        wavelength_unit : str, optional
            ``"m"`` or ``"nm"`` (converted to m, e.g. NKFinder's CSV exports).
            Default is ``"m"``.
        **kwargs
            Further :class:`Measurement` fields (``angle_deg``, ``noise``, ...).
            ``name`` defaults to the file name without its suffix.

        Returns
        -------
        measurement : Measurement
            The spectrum, sorted by wavelength.
        """
        path = Path(path)
        rows = [ln.replace(",", " ").split() for ln in path.read_text().splitlines()[1:] if ln.strip()]
        data = np.array([[float(v) for v in r[:2]] for r in rows])
        wl = data[:, 0] * (1e-9 if wavelength_unit == "nm" else 1.0)
        val = data[:, 1] / (100.0 if scale == "percent" else 1.0)
        return cls(kind, wl, val, name=kwargs.pop("name", path.stem), **kwargs)

    def on(self, wavelengths) -> np.ndarray:
        """Interpolate the measured values linearly onto a wavelength grid.

        Parameters
        ----------
        wavelengths : array_like
            Target wavelengths in m; must lie within the measured range (up to a
            relative tolerance of 1e-9).

        Returns
        -------
        values : numpy.ndarray
            Measured values on ``wavelengths``.

        Raises
        ------
        MaterialError
            If ``wavelengths`` extends beyond the measured wavelength range.
        """
        lo, hi = self.wavelengths[0], self.wavelengths[-1]
        wl = np.asarray(wavelengths)
        if wl.min() < lo * (1 - 1e-9) or wl.max() > hi * (1 + 1e-9):
            raise MaterialError(
                f"Measurement {self.name} covers {lo * 1e9:.0f}-{hi * 1e9:.0f} nm, fit grid needs "
                f"{wl.min() * 1e9:.0f}-{wl.max() * 1e9:.0f} nm")
        return np.interp(wl, self.wavelengths, self.values)


@dataclass
class Sample:
    """A measured sample: a stack whose unknown layer has ``material="unknown"``.

    Parameters
    ----------
    name : str
        Sample label; also used in the parameter key ``("thickness", name)``.
    stack : Stack
        The sample's stack. Exactly one layer must have the material
        ``"unknown"``; its thickness is the starting (or fixed) thickness.
    measurements : sequence of Measurement
        Measured spectra of this sample.
    thickness_bounds : tuple of float, optional
        ``(lo, hi)`` bounds in m for the unknown layer's thickness, which is then
        free. ``None`` (default) keeps the thickness fixed at the stack value.
    thickness_spread : float, optional
        Thickness spread in m: the standard deviation of the unknown layer's
        thickness over the measurement spot. Computed spectra are averaged over it
        with 7-point Gauss-Hermite quadrature. Default is ``0.0``.

    Attributes
    ----------
    unknown_index : int
        Index of the unknown layer in ``stack.layers``.

    Raises
    ------
    ValueError
        If the stack does not contain exactly one layer with material ``"unknown"``.
    """

    name: str
    stack: Stack
    measurements: Sequence[Measurement]
    thickness_bounds: tuple[float, float] | None = None  # None: thickness fixed at the stack value
    thickness_spread: float = 0.0  # m, std of the unknown film's thickness over the spot

    def __post_init__(self):
        idx = [i for i, layer in enumerate(self.stack.layers) if layer.material == UNKNOWN]
        if len(idx) != 1:
            raise ValueError(f"Sample {self.name}: exactly one layer must have material='{UNKNOWN}'")
        self.unknown_index = idx[0]


@dataclass
class Param:
    """A scalar inversion parameter: its current value and optional bounds.

    Parameters
    ----------
    value : float
        Current (physical) value.
    bounds : tuple of float, optional
        ``(lo, hi)`` bounds; the parameter is free within them. ``None`` (default)
        means the parameter is fixed at ``value``.
    """

    value: float
    bounds: tuple[float, float] | None = None  # None: fixed

    @property
    def free(self) -> bool:
        """Whether the parameter is free (has bounds) rather than fixed."""
        return self.bounds is not None


def _to_unit(x, lo, hi):
    """Map ``x`` in ``[lo, hi]`` to ``[0, 1]`` (clipped), as a Python float."""
    return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))


def _to_physical(u, lo, hi):
    """Map ``u`` in ``[0, 1]`` back to ``[lo, hi]`` (inverse of :func:`_to_unit`)."""
    return lo + (hi - lo) * u


@dataclass
class FitStage:
    """Outcome of one inversion stage: parameter values, uncertainties and fit quality.

    Parameter keys are tuples such as ``("model", term_index, name)``,
    ``("thickness", sample)``, ``("baseline_a", measurement)``,
    ``("baseline_b", measurement)`` or, for the thickness search,
    ``("cauchy", "A")`` and ``("cauchy", "B")``.

    Attributes
    ----------
    params : dict
        Physical parameter values by key.
    std : dict
        Standard deviations of the free parameters by key, from the linearised
        (Jacobian) covariance scaled by the reduced chi-square; empty if not
        computed.
    chi2 : float
        Sum of squared noise-weighted residuals.
    n_points : int
        Number of residuals in ``chi2``.
    success : bool
        Whether the optimiser reported convergence.
    """

    params: dict[Any, float]
    std: dict[Any, float]
    chi2: float
    n_points: int
    success: bool


@dataclass
class InversionResult:
    """Result of an inversion: optical constants, thicknesses, stages and spectra.

    Attributes
    ----------
    wavelengths : numpy.ndarray
        Fit wavelength grid in m, shape ``(W,)``.
    nk_model : numpy.ndarray
        Complex refractive index n + ik of the fitted dispersion model, shape ``(W,)``.
    nk : numpy.ndarray
        Complex refractive index after KK refinement, shape ``(W,)``; equals
        ``nk_model`` if not refined.
    thicknesses : dict of str to float
        Unknown-layer thickness in m by sample name.
    stages : dict of str to FitStage
        Stage outcomes by stage name (``"thickness_search"``, ``"model_fit"``,
        ``"kk_refinement"``).
    fitted : dict of str to numpy.ndarray
        Computed (fitted) spectrum by measurement name.
    measured : dict of str to numpy.ndarray
        Measured spectrum on the fit grid by measurement name.
    model : DispersionModel
        The dispersion model with the fitted parameter values.
    """

    wavelengths: np.ndarray
    nk_model: np.ndarray
    nk: np.ndarray  # after KK refinement (equals nk_model if not refined)
    thicknesses: dict[str, float]
    stages: dict[str, FitStage]
    fitted: dict[str, np.ndarray]  # measurement name -> fitted spectrum
    measured: dict[str, np.ndarray]
    model: DispersionModel

    def write_nk(self, path, refined: bool = True) -> None:
        """Write the recovered n, k to a file in SIMsalabim format.

        Parameters
        ----------
        path : str or os.PathLike
            Output file, e.g. ``nk_<name>.txt``.
        refined : bool, optional
            Write ``nk`` (after KK refinement) if True, else ``nk_model``.
            Default is True.
        """
        write_nk_file(path, self.wavelengths, self.nk if refined else self.nk_model)

    def summary(self) -> str:
        """Human-readable summary of every stage.

        Returns
        -------
        text : str
            One block per stage: the reduced chi-square, then each parameter value
            with its standard deviation where available.
        """
        lines = []
        for name, st in self.stages.items():
            lines.append(f"[{name}] reduced chi2 = {st.chi2 / max(st.n_points, 1):.3g}")
            for k, v in st.params.items():
                s = st.std.get(k)
                lines.append(f"  {_key_str(k)} = {v:.6g}" + (f" +/- {s:.2g}" if s is not None else ""))
        return "\n".join(lines)


def _key_str(key) -> str:
    """Format a parameter key for display, e.g. ``model[1].A`` or ``thickness.s1``."""
    if key[0] == "model":
        return f"model[{key[1]}].{key[2]}"
    return ".".join(str(k) for k in key)


class InversionProblem:
    """Inversion problem: samples, dispersion model and free parameters on one grid.

    Every scalar parameter of the model becomes a :class:`Param` with key
    ``("model", term_index, name)``; each sample's unknown-layer thickness has key
    ``("thickness", sample)``; with a baseline correction each measurement adds
    ``("baseline_a", measurement)`` and ``("baseline_b", measurement)``.
    Measurements without a name are named ``"<sample>_<kind>"``; duplicate names
    get a suffix ``_2``, ``_3``, ...

    Parameters
    ----------
    model : DispersionModel
        Starting dispersion model of the unknown material.
    samples : sequence of Sample
        Measured samples.
    wavelengths : array_like
        Fit wavelength grid in m; measurements are interpolated onto it.
    materials_dir : str or os.PathLike, optional
        Folder with the known layers' nk files. Default is ``"."``.
    model_bounds : mapping, optional
        ``{(term_index, parameter): (lo, hi)}`` for the free model parameters;
        all others are fixed. Default is None (all fixed).
    baseline : bool, optional
        If True, each measurement gets a baseline correction: a free scale ``a``
        and offset ``b`` (``measured = a * computed + b``). Default is False.
    baseline_bounds : tuple, optional
        ``((a_lo, a_hi), (b_lo, b_hi))`` bounds of the baseline scale and offset.
        Default is ``((0.9, 1.1), (-0.05, 0.05))``.

    Attributes
    ----------
    params : dict
        :class:`Param` by parameter key.
    energies : numpy.ndarray
        Photon energies of the fit grid in eV.
    cauchy : tuple of float
        Cauchy ``(A, B)`` found by :meth:`thickness_search` (set only after it runs).
    dk : numpy.ndarray
        k correction found by :meth:`refine_kk` (set only after it runs).

    Raises
    ------
    KeyError
        If ``model_bounds`` refers to a parameter that is not a scalar parameter
        of ``model``.
    MaterialError
        If a measurement does not cover the fit grid, or a known material cannot
        be resolved.
    """

    def __init__(self, model: DispersionModel, samples: Sequence[Sample], wavelengths,
                 materials_dir: str | os.PathLike = ".",
                 model_bounds: Mapping[tuple[int, str], tuple[float, float]] | None = None,
                 baseline: bool = False, baseline_bounds=((0.9, 1.1), (-0.05, 0.05))):
        self.model = model
        self.samples = list(samples)
        self.wavelengths = np.asarray(wavelengths, dtype=float)
        self.energies = HC_EV_M / self.wavelengths
        self.library = MaterialLibrary(materials_dir)
        self.baseline = baseline
        self.params: dict[Any, Param] = {}
        model_bounds = dict(model_bounds or {})
        for ti, term in enumerate(model.terms):
            for name, value in term.params.items():
                if np.ndim(value) == 0:
                    self.params[("model", ti, name)] = Param(float(value), model_bounds.pop((ti, name), None))
        if model_bounds:
            raise KeyError(f"model_bounds refer to unknown parameters: {list(model_bounds)}")
        for s in self.samples:
            d0 = s.stack.layers[s.unknown_index].thickness
            self.params[("thickness", s.name)] = Param(d0, s.thickness_bounds)
        self._meas = []  # (sample index, Measurement, data on grid)
        seen = set()
        for si, s in enumerate(self.samples):
            for m in s.measurements:
                if not m.name:
                    m.name = f"{s.name}_{m.kind}"
                base, j = m.name, 2
                while m.name in seen:
                    m.name, j = f"{base}_{j}", j + 1
                seen.add(m.name)
                if baseline:
                    self.params[("baseline_a", m.name)] = Param(1.0, baseline_bounds[0])
                    self.params[("baseline_b", m.name)] = Param(0.0, baseline_bounds[1])
                self._meas.append((si, m, jnp.asarray(m.on(self.wavelengths))))
        self._known = [self._known_arrays(s) for s in self.samples]
        self._kk = self._refinement_kk_matrix()

    # -- setup ----------------------------------------------------------------

    def _known_arrays(self, s: Sample):
        """Fixed arrays of a sample: layer n + ik (unknown layer zeroed), d, media."""
        wl = self.wavelengths
        rows = []
        for i, layer in enumerate(s.stack.layers):
            rows.append(jnp.zeros(wl.size, complex) if i == s.unknown_index
                        else self.library.resolve(layer.material).nk(wl))
        n_in = self.library.resolve(s.stack.incident).nk(wl)
        n_out = self.library.resolve(s.stack.exit).nk(wl)
        return jnp.stack(rows), jnp.asarray(s.stack.thicknesses), n_in, n_out

    def _refinement_kk_matrix(self):
        """KK matrix ``K`` with ``dn(E) = K @ dk(E)``.

        ``dk`` lives on the fit grid and is taken as zero beyond it.

        Returns
        -------
        K : jax.Array
            Matrix of shape ``(W, W)`` in the fit-grid (wavelength) order.
        """
        order = np.argsort(self.energies)
        E = self.energies[order]
        dE0, dE1 = E[1] - E[0], E[-1] - E[-2]
        src = np.concatenate([[E[0] - dE0], E, [E[-1] + dE1]])
        K = kk_matrix(src, self.energies)[:, 1:-1]  # pads carry dk = 0
        Kfull = np.zeros((self.wavelengths.size, self.wavelengths.size))
        Kfull[:, order] = K
        return jnp.asarray(Kfull)

    # -- forward model ----------------------------------------------------------

    def model_params(self, p: Mapping) -> list[dict]:
        """Dispersion-model parameters with the ``("model", ...)`` entries of ``p``.

        Parameters
        ----------
        p : mapping
            Parameter values by key; keys other than ``("model", ti, name)`` are
            ignored.

        Returns
        -------
        params : list of dict
            One dict per model term (a JAX pytree), as
            :meth:`~optitmm.materials.DispersionModel.params`.
        """
        params = self.model.params()
        for (kind, *rest), v in p.items():
            if kind == "model":
                params[rest[0]][rest[1]] = v
        return params

    def nk(self, p: Mapping, dk=None, model: DispersionModel | None = None):
        """Complex refractive index n + ik of the unknown material on the fit grid.

        Parameters
        ----------
        p : mapping
            Parameter values by key.
        dk : jax.Array, optional
            KK refinement correction to k, shape ``(W,)``. If given, ``k + dk`` and
            ``n + KK[dk]`` are returned.
        model : DispersionModel, optional
            Model to evaluate instead of the problem's own; it is evaluated with its
            own parameters (``p`` is not applied). Default is the problem's model.

        Returns
        -------
        nk : jax.Array
            Complex n + ik, shape ``(W,)``.
        """
        model = model or self.model
        nk = model.nk(self.wavelengths, self.model_params(p) if model is self.model else None)
        if dk is not None:
            nk = nk + self._kk @ dk + 1j * dk
        return nk

    def _spectrum(self, si, m: Measurement, nk_unknown, d_unknown, p):
        """Computed spectrum of measurement ``m`` of sample ``si`` (pure JAX).

        Applies the measurement's angle, polarization and illumination side,
        averages over the thickness spread and applies the baseline correction.
        """
        s = self.samples[si]
        n, d, n_in, n_out = self._known[si]
        n = n.at[s.unknown_index].set(nk_unknown)
        angle = np.deg2rad(m.angle_deg)
        inc = s.stack.incoherent

        def solve(dd):
            dvec = d.at[s.unknown_index].set(dd)
            if m.illumination_side == "back":
                r = core.solve_arrays(n[::-1], dvec[::-1], n_out, n_in, self.wavelengths, angle, inc[::-1],
                                      m.polarization)
            else:
                r = core.solve_arrays(n, dvec, n_in, n_out, self.wavelengths, angle, inc, m.polarization)
            return r.R if m.kind == "R" else r.T

        if s.thickness_spread > 0:
            spec = sum(w * solve(d_unknown + s.thickness_spread * x) for x, w in zip(_GH_X, _GH_W))
        else:
            spec = solve(d_unknown)
        if self.baseline:
            spec = p[("baseline_a", m.name)] * spec + p[("baseline_b", m.name)]
        return spec

    def predict(self, p: Mapping, dk=None, nk=None) -> list[jax.Array]:
        """Computed spectra of all measurements (pure JAX).

        Parameters
        ----------
        p : mapping
            Parameter values by key.
        dk : jax.Array, optional
            KK refinement correction to k, shape ``(W,)``.
        nk : jax.Array, optional
            Complex index n + ik of the unknown material, shape ``(W,)``;
            overrides the model (and ``dk``) if given.

        Returns
        -------
        spectra : list of jax.Array
            One spectrum of shape ``(W,)`` per measurement, in the order of
            :attr:`measurement_names`.
        """
        nk = self.nk(p, dk) if nk is None else nk
        return [self._spectrum(si, m, nk, p[("thickness", self.samples[si].name)], p)
                for si, m, _ in self._meas]

    def residuals(self, p: Mapping, dk=None, mask=None, nk=None) -> jax.Array:
        """Noise-weighted residuals, stacked over all measurements (pure JAX).

        Parameters
        ----------
        p : mapping
            Parameter values by key.
        dk : jax.Array, optional
            KK refinement correction to k, shape ``(W,)``.
        mask : array_like of bool, optional
            Wavelengths to keep, shape ``(W,)``; applied to every measurement.
        nk : jax.Array, optional
            Complex index n + ik of the unknown material, overriding the model.

        Returns
        -------
        r : jax.Array
            ``(computed - measured) / noise``, concatenated over measurements.
        """
        out = []
        for (si, m, data), spec in zip(self._meas, self.predict(p, dk, nk)):
            r = (spec - data) / m.noise
            out.append(r if mask is None else r[mask])
        return jnp.concatenate(out)

    def log_likelihood(self, p: Mapping, dk=None) -> jax.Array:
        """Gaussian log-likelihood with each measurement's noise level (pure JAX).

        Parameters
        ----------
        p : mapping
            Parameter values by key.
        dk : jax.Array, optional
            KK refinement correction to k, shape ``(W,)``.

        Returns
        -------
        logL : jax.Array
            Scalar log-likelihood of all measurements.
        """
        r = self.residuals(p, dk)
        sig = jnp.concatenate([jnp.full(self.wavelengths.size, m.noise) for _, m, _ in self._meas])
        return -0.5 * jnp.sum(r**2) - jnp.sum(jnp.log(sig * jnp.sqrt(2 * jnp.pi)))

    # -- parameter packing ------------------------------------------------------

    def current(self) -> dict:
        """Current parameter values.

        Returns
        -------
        p : dict
            Value of every parameter (free and fixed) by key.
        """
        return {k: v.value for k, v in self.params.items()}

    def _free_keys(self, keys=None):
        """Free parameter keys, from ``keys`` if given, else from all parameters."""
        keys = keys if keys is not None else [k for k, v in self.params.items() if v.free]
        return [k for k in keys if self.params[k].free]

    def _pack(self, p, keys):
        """Values of ``keys`` scaled to ``[0, 1]`` by their bounds, as a JAX array."""
        return jnp.array([_to_unit(p[k], *self.params[k].bounds) for k in keys])

    def _unpack(self, u, keys, base):
        """Copy of ``base`` with ``keys`` set from scaled values ``u``."""
        p = dict(base)
        for i, k in enumerate(keys):
            p[k] = _to_physical(u[i], *self.params[k].bounds)
        return p

    def _stage_stats(self, p, keys, dk=None, mask=None, success=True) -> FitStage:
        """Build a :class:`FitStage`: chi-square and standard deviations of ``keys``.

        The covariance is ``inv(J.T @ J) * chi2 / dof`` with ``J`` the Jacobian of
        the residuals with respect to the physical values of ``keys``; ``std`` is
        empty if ``J.T @ J`` is singular.
        """
        r = self.residuals(p, dk, mask)
        chi2 = float(jnp.sum(r**2))
        std = {}
        if keys:
            def res_phys(x):
                q = dict(p)
                q.update({k: x[i] for i, k in enumerate(keys)})
                return self.residuals(q, dk, mask)

            J = np.asarray(jax.jacfwd(res_phys)(jnp.array([p[k] for k in keys])))
            dof = max(r.size - len(keys), 1)
            try:
                cov = np.linalg.inv(J.T @ J) * chi2 / dof
                std = {k: float(np.sqrt(max(cov[i, i], 0))) for i, k in enumerate(keys)}
            except np.linalg.LinAlgError:
                std = {}
        return FitStage({k: float(v) for k, v in p.items()}, std, chi2, int(r.size), bool(success))

    def _minimize(self, loss_fn, x0, bounds, maxiter=500):
        """Minimise ``loss_fn`` with L-BFGS-B and JAX gradients.

        ``bounds`` is given per entry, ``(0, 1)`` for scaled parameters.

        Returns
        -------
        x : jax.Array
            Optimised vector.
        success : bool
            Whether SciPy reported convergence.
        """
        vg = jax.jit(jax.value_and_grad(loss_fn))

        def fun(x):
            v, g = vg(jnp.asarray(x))
            return float(v), np.asarray(g, dtype=float)

        res = minimize(fun, np.asarray(x0, dtype=float), jac=True, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": maxiter, "maxfun": 4 * maxiter, "ftol": 1e-14, "gtol": 1e-10})
        return jnp.asarray(res.x), bool(res.success)

    # -- stages -----------------------------------------------------------------

    def thickness_search(self, transparent_range, n_range=(1.3, 2.6), num_n=53, num_d=121) -> FitStage:
        """Stage 0: fit a Cauchy n and the free thicknesses over the transparent range.

        Within the transparent range the unknown material is taken as
        ``n = A + B / lambda^2`` (lambda in µm, B in µm^2) with k = 0. A coarse grid
        of ``A`` values over ``n_range`` and thicknesses over each sample's
        thickness bounds (or the fixed thickness) is evaluated at once, the best
        ``A`` over all samples is kept, and ``A``, ``B`` and the free thicknesses are
        then refined with L-BFGS-B. The free thickness parameters are updated in
        place and ``(A, B)`` is stored in :attr:`cauchy`.

        Parameters
        ----------
        transparent_range : tuple of float
            ``(lo, hi)`` wavelengths in m of the transparent range.
        n_range : tuple of float, optional
            Range of the Cauchy ``A`` grid. Default is ``(1.3, 2.6)``; the refinement
            allows ``A`` 0.2 beyond it and ``B`` in ``(-0.05, 0.2)``.
        num_n : int, optional
            Number of ``A`` grid points. Default is 53.
        num_d : int, optional
            Number of thickness grid points per sample with free thickness.
            Default is 121.

        Returns
        -------
        stage : FitStage
            Free thicknesses and ``("cauchy", "A")``, ``("cauchy", "B")``; no
            standard deviations. ``chi2`` is over the transparent range only.

        Raises
        ------
        ValueError
            If the transparent range contains fewer than 5 fit wavelengths.
        """
        mask = (self.wavelengths >= transparent_range[0]) & (self.wavelengths <= transparent_range[1])
        if mask.sum() < 5:
            raise ValueError("Transparent range contains fewer than 5 fit wavelengths")
        p0 = self.current()
        lam_um = self.wavelengths * 1e6
        A_grid = jnp.linspace(*n_range, num_n)

        def cauchy_nk(A, B):
            return (A + B / lam_um**2) + 0j

        # Coarse grid: per sample, error(A, d) evaluated in one vmapped call.
        best_d, err_total = {}, jnp.zeros(num_n)
        for si, s in enumerate(self.samples):
            sample_meas = [(m, data) for (j, m, data) in self._meas if j == si]
            bounds = self.params[("thickness", s.name)].bounds
            d_grid = jnp.linspace(*bounds, num_d) if bounds else jnp.array([p0[("thickness", s.name)]])

            def err(A, d, si=si, sample_meas=sample_meas):
                nk = cauchy_nk(A, 0.0)
                tot = 0.0
                for m, data in sample_meas:
                    spec = self._spectrum(si, m, nk, d, p0)
                    tot = tot + jnp.sum((((spec - data) / m.noise)[mask]) ** 2)
                return tot

            E = jax.jit(jax.vmap(jax.vmap(err, (None, 0)), (0, None)))(A_grid, d_grid)  # (nA, nd)
            err_total = err_total + E.min(axis=1)
            best_d[s.name] = np.asarray(d_grid)[np.asarray(E.argmin(axis=1))]
        ia = int(jnp.argmin(err_total))
        A0 = float(A_grid[ia])

        # Gradient refinement of A, B and the free thicknesses.
        tkeys = self._free_keys([("thickness", s.name) for s in self.samples])
        start = dict(p0)
        for s in self.samples:
            if ("thickness", s.name) in tkeys:
                start[("thickness", s.name)] = float(best_d[s.name][ia])
        ab_bounds = {("cauchy", "A"): (n_range[0] - 0.2, n_range[1] + 0.2), ("cauchy", "B"): (-0.05, 0.2)}

        def unpack(u):
            p = self._unpack(u[2:], tkeys, start)
            A = _to_physical(u[0], *ab_bounds[("cauchy", "A")])
            B = _to_physical(u[1], *ab_bounds[("cauchy", "B")])
            return p, A, B

        def loss(u):
            p, A, B = unpack(u)
            return 0.5 * jnp.sum(self.residuals(p, mask=mask, nk=cauchy_nk(A, B)) ** 2)

        u0 = jnp.concatenate([jnp.array([_to_unit(A0, *ab_bounds[("cauchy", "A")]),
                                         _to_unit(0.0, *ab_bounds[("cauchy", "B")])]),
                              self._pack(start, tkeys)])
        u, ok = self._minimize(loss, u0, [(0.0, 1.0)] * u0.size)
        p, A, B = unpack(u)
        for k in tkeys:
            self.params[k].value = float(p[k])
        stage = FitStage({**{k: float(p[k]) for k in tkeys}, ("cauchy", "A"): float(A),
                          ("cauchy", "B"): float(B)}, {},
                         float(2 * loss(u)), int(mask.sum()) * len(self._meas), ok)
        self.cauchy = (float(A), float(B))
        return stage

    def fit_model(self, maxiter=1000) -> FitStage:
        """Stage 1: model fit of all free parameters by gradient-based optimisation.

        Fits the free dispersion-model parameters, thicknesses and baselines with
        L-BFGS-B and JAX gradients (parameters scaled to their bounds), starting
        from the current values, and updates the parameters in place.

        Parameters
        ----------
        maxiter : int, optional
            Maximum number of L-BFGS-B iterations. Default is 1000.

        Returns
        -------
        stage : FitStage
            All parameter values, with standard deviations of the free ones.
        """
        keys = self._free_keys()
        base = self.current()

        def loss(u):
            return 0.5 * jnp.sum(self.residuals(self._unpack(u, keys, base)) ** 2)

        u0 = self._pack(base, keys)
        u, ok = self._minimize(loss, u0, [(0.0, 1.0)] * u0.size, maxiter)
        p = self._unpack(u, keys, base)
        for k in keys:
            self.params[k].value = float(p[k])
        return self._stage_stats(self.current(), keys, success=ok)

    def refine_kk(self, smoothness=2e-3, maxiter=5000, refit_parameters=False, transparent_range=None):
        """Stage 2: KK refinement, ``k = k_model + dk`` and ``n = n_model + KK[dk]``.

        A free per-wavelength correction ``dk`` is fitted on top of the model fit,
        with the matching correction to n from the Kramers-Kronig relation. The
        loss adds a smoothness penalty on the second difference of ``dk`` (in
        energy order) and a strong penalty on negative total k. The result is
        stored in :attr:`dk`.

        Parameters
        ----------
        smoothness : float, optional
            Prior standard deviation of the second difference of ``dk`` between
            neighbouring wavelengths (smaller = smoother). Default is ``2e-3``.
        maxiter : int, optional
            Maximum number of L-BFGS-B iterations. Default is 5000.
        refit_parameters : bool, optional
            If True, the free parameters are fitted together with ``dk`` (and
            updated in place); otherwise they are held. Default is False.
        transparent_range : tuple of float, optional
            ``(lo, hi)`` in m. Inside it ``dk`` is held at zero, as NKFinder keeps
            k = 0 in its Cauchy regime: the dispersion model alone describes that
            range. Default is None.

        Returns
        -------
        stage : FitStage
            Fit quality with the correction applied (standard deviations only of
            refitted parameters).
        dk : numpy.ndarray
            Correction to k on the fit grid, shape ``(W,)``.
        """
        keys = self._free_keys() if refit_parameters else []
        base = self.current()
        W = self.wavelengths.size
        order = jnp.asarray(np.argsort(self.energies))

        free = np.ones(W, bool)
        if transparent_range is not None:
            free &= ~((self.wavelengths >= transparent_range[0]) & (self.wavelengths <= transparent_range[1]))
        free = jnp.asarray(free)

        def unpack(u):
            return self._unpack(u[W:], keys, base), jnp.where(free, u[:W], 0.0)

        def loss(u):
            p, dk = unpack(u)
            r = self.residuals(p, dk)
            dks = dk[order]
            curv = dks[2:] - 2 * dks[1:-1] + dks[:-2]
            k_tot = self.nk(p).imag + dk
            return 0.5 * (jnp.sum(r**2) + jnp.sum((curv / smoothness) ** 2)
                          + jnp.sum((jax.nn.relu(-k_tot) / 1e-4) ** 2))

        u0 = jnp.concatenate([jnp.zeros(W), self._pack(base, keys)])
        u, ok = self._minimize(loss, u0, [(None, None)] * W + [(0.0, 1.0)] * len(keys), maxiter)
        p, dk = unpack(u)
        self.dk = np.asarray(dk)
        for k in keys:
            self.params[k].value = float(p[k])
        return self._stage_stats(self.current(), keys, dk=dk, success=ok), np.asarray(dk)

    # -- pipeline ---------------------------------------------------------------

    def result(self, stages: Mapping[str, FitStage] | None = None, dk=None) -> InversionResult:
        """Bundle the current parameter values and an optional KK correction.

        Parameters
        ----------
        stages : mapping of str to FitStage, optional
            Stage outcomes to include. Default is None (no stages).
        dk : array_like, optional
            KK refinement correction to k, shape ``(W,)``. Default is None.

        Returns
        -------
        result : InversionResult
            The n, k, thicknesses, fitted and measured spectra and the fitted model.
        """
        p = self.current()
        dk = None if dk is None else jnp.asarray(dk)
        nk = np.asarray(self.nk(p, dk))
        nk_model = np.asarray(self.nk(p))
        fitted = {m.name: np.asarray(s) for (_, m, _), s in zip(self._meas, self.predict(p, dk))}
        measured = {m.name: np.asarray(data) for _, m, data in self._meas}
        fitted_model = DispersionModel.from_spec(
            [{"term": t.kind, **mp} for t, mp in zip(self.model.terms, self.model_params(p))],
            self.model.name)
        return InversionResult(self.wavelengths, nk_model, nk,
                               {s.name: p[("thickness", s.name)] for s in self.samples},
                               dict(stages or {}), fitted, measured, fitted_model)

    @property
    def measurement_names(self) -> list[str]:
        """Names of all measurements, in residual and :meth:`predict` order."""
        return [m.name for _, m, _ in self._meas]

    def run(self, transparent_range=None, refine=True, smoothness=2e-3, **search_kwargs) -> InversionResult:
        """Run the inversion: thickness search, model fit, then KK refinement.

        The thickness search runs only if ``transparent_range`` is given and at least
        one thickness is free.

        Parameters
        ----------
        transparent_range : tuple of float, optional
            ``(lo, hi)`` wavelengths in m of the transparent range, used by the
            thickness search and by the KK refinement. Default is None.
        refine : bool, optional
            Whether to run the KK refinement. Default is True.
        smoothness : float, optional
            Smoothness of the KK refinement (see :meth:`refine_kk`). Default is
            ``2e-3``.
        **search_kwargs
            Passed to :meth:`thickness_search` (``n_range``, ``num_n``, ``num_d``).

        Returns
        -------
        result : InversionResult
            Result with stages ``"thickness_search"`` (if run), ``"model_fit"`` and
            ``"kk_refinement"`` (if refined).
        """
        stages = {}
        if transparent_range is not None and any(
                self.params[("thickness", s.name)].free for s in self.samples):
            stages["thickness_search"] = self.thickness_search(transparent_range, **search_kwargs)
        stages["model_fit"] = self.fit_model()
        dk = None
        if refine:
            stages["kk_refinement"], dk = self.refine_kk(smoothness, transparent_range=transparent_range)
        return self.result(stages, dk)
