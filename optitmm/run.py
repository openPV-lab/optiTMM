"""Run: a stack plus wavelengths, illumination and settings; and its results.

A :class:`Run` bundles a :class:`~optitmm.Stack` with the wavelengths, illumination
spectrum, angle of incidence, polarization, subcells, photopic curve and profile output
grid needed for a forward solve. :meth:`Run.solve` returns a :class:`RunResult` and
:meth:`Run.run_sweep` a :class:`SweepResult`. All quantities are in SI units.
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from . import core
from .constants import C, H, Q
from .materials import MaterialError, MaterialLibrary, read_table
from .stack import Stack

DEFAULT_WAVELENGTHS = (300e-9, 1000e-9, 1e-9)


class IncoherentApproximationWarning(UserWarning):
    """Warning: the incoherent-layer approximation gave non-physical results.

    Issued by :func:`check_passive`.
    """


def check_passive(stack: Stack, R, T, A, tol: float = 1e-9) -> bool:
    """Warn if R, T or a layer absorptance is non-physical; return whether all pass.

    R, T and every layer absorptance must lie in [0, 1], within the tolerance. On a violation an :class:`IncoherentApproximationWarning` naming the
    stack's incoherent layers is issued.

    Coherent stacks never trigger this (exact theory). The incoherent treatment
    (Byrnes/Katsidis intensity combination) is exact for lossless incoherent layers
    but is an approximation for absorbing ones, and for thin absorbing layers it can
    give R < 0 or A < 0; tmm's ``inc_tmm`` gives the same numbers. Layers below
    ``MIN_INCOHERENT_THICKNESS`` (1 um) are therefore always solved coherently. Random
    tests found no violation for incoherent layers >= 1 um with n >= 1; this check is
    a backstop for exotic cases (e.g. n < 1 with little loss). See
    ``docs/source/validation.md``.

    Parameters
    ----------
    stack : Stack
        The stack that was solved; used to name its incoherent layers in the warning.
    R : array_like
        Reflectance, any shape.
    T : array_like
        Transmittance, any shape.
    A : array_like
        Layer absorptance, any shape.
    tol : float, optional
        Allowed excursion outside the physical range. Default is ``1e-9``; it is raised to
        ``1e3`` times the machine epsilon of ``R``'s dtype (float32 rounding is ~1e-7).

    Returns
    -------
    passive : bool
        True if all values are physical, False if the warning was issued.
    """
    R, T, A = (np.asarray(x) for x in (R, T, A))
    tol = max(tol, 1e3 * float(np.finfo(R.dtype).eps))  # float32 rounding is ~1e-7
    bad = (np.min(R) < -tol or np.max(R) > 1 + tol or np.min(T) < -tol or np.max(T) > 1 + tol
           or np.min(A) < -tol or np.max(A) > 1 + tol)
    if bad:
        inc = [name for name, flag in zip(stack.names, stack.incoherent) if flag]
        warnings.warn(
            "Non-physical result (R, T or A outside [0, 1]) from the incoherent-layer approximation. "
            f"Incoherent layers: {inc}. Consider making them coherent.",
            IncoherentApproximationWarning,
            stacklevel=3,
        )
    return not bad


def wavelength_range(start: float, stop: float, step: float) -> np.ndarray:
    """Inclusive, evenly spaced wavelengths in m.

    Parameters
    ----------
    start : float
        First wavelength, in m.
    stop : float
        Last wavelength, in m; included when ``stop - start`` is a whole number of steps
        (the number of points is ``round((stop - start) / step) + 1``).
    step : float
        Spacing, in m.

    Returns
    -------
    wavelengths : numpy.ndarray
        The wavelengths, in m.

    Raises
    ------
    ValueError
        If not ``0 < start < stop`` or if ``step <= 0``.
    """
    if not (0 < start < stop) or step <= 0:
        raise ValueError("Need 0 < start < stop and step > 0 (all in m)")
    num = int(round((stop - start) / step)) + 1
    return start + step * np.arange(num)


def trapezoid_weights(x: np.ndarray) -> np.ndarray:
    """Weights ``w`` such that ``sum(w * f)`` is the trapezoid integral of ``f``.

    Parameters
    ----------
    x : numpy.ndarray
        Sample positions, shape ``(N,)``.

    Returns
    -------
    w : numpy.ndarray
        Integration weights, shape ``(N,)``; a single point gets weight 1.
    """
    x = np.asarray(x, dtype=float)
    if x.size == 1:
        return np.ones(1)
    dx = np.diff(x)
    w = np.zeros_like(x)
    w[:-1] += 0.5 * dx
    w[1:] += 0.5 * dx
    return w


@dataclass
class Spectrum:
    """A tabulated spectrum (e.g. AM1.5G irradiance or the photopic response).

    Parameters
    ----------
    wavelengths : numpy.ndarray
        Wavelengths in m.
    values : numpy.ndarray
        Spectrum values at ``wavelengths`` (e.g. irradiance in W m^-2 m^-1).
    source : str, optional
        Where the spectrum came from (e.g. its file path), used in error messages.
        Default is ``""``.
    """

    wavelengths: np.ndarray
    values: np.ndarray
    source: str = ""

    @classmethod
    def from_file(cls, path, column: str) -> "Spectrum":
        """Read a spectrum from a text file with columns ``lambda`` and ``column``.

        Parameters
        ----------
        path : str or os.PathLike
            The file to read.
        column : str
            Header name of the value column, e.g. ``"I"`` or ``"photopic"``.

        Returns
        -------
        spectrum : Spectrum
            The spectrum, with ``source`` set to ``path``.
        """
        t = read_table(path, ["lambda", column])
        return cls(t["lambda"], t[column], str(path))

    def at(self, wavelengths) -> np.ndarray:
        """Linearly interpolate the spectrum at the given wavelengths.

        Parameters
        ----------
        wavelengths : array_like
            Wavelengths in m; must lie within the tabulated range (to a relative
            tolerance of 1e-6 of its span).

        Returns
        -------
        values : numpy.ndarray
            Interpolated values, same shape as ``wavelengths``.

        Raises
        ------
        MaterialError
            If a requested wavelength lies outside the tabulated range.
        """
        wl = np.asarray(wavelengths)
        lo, hi = self.wavelengths.min(), self.wavelengths.max()
        tol = 1e-6 * (hi - lo)
        if wl.min() < lo - tol or wl.max() > hi + tol:
            raise MaterialError(
                f"Spectrum {self.source} covers {lo * 1e9:.1f}-{hi * 1e9:.1f} nm but "
                f"{wl.min() * 1e9:.1f}-{wl.max() * 1e9:.1f} nm was requested"
            )
        order = np.argsort(self.wavelengths)
        return np.interp(wl, self.wavelengths[order], self.values[order])


def _find_file(spec, materials_dir: Path) -> Path | None:
    """Find a spectrum file.

    Tries ``<materials_dir>/<spec>.txt``, then ``<materials_dir>/<spec>``, then ``spec``
    as a path.

    Parameters
    ----------
    spec : str or os.PathLike
        File name (with or without ``.txt``) or path.
    materials_dir : pathlib.Path
        Directory searched first.

    Returns
    -------
    path : pathlib.Path or None
        The first existing file, or None if none exists.
    """
    for path in (materials_dir / f"{spec}.txt", materials_dir / str(spec), Path(spec)):
        if path.is_file():
            return path
    return None


@dataclass
class SweepSpec:
    """Definition of a sweep: one layer and the thicknesses it takes.

    Parameters
    ----------
    layer : str
        Name of the swept layer.
    values : numpy.ndarray
        Thicknesses of that layer, in m.
    """

    layer: str
    values: np.ndarray


@dataclass
class Run:
    """Everything needed for a forward solve.

    Parameters
    ----------
    stack : Stack
        The layer stack.
    wavelengths : sequence of float or numpy.ndarray, optional
        Vacuum wavelengths in m. Default (None) is 300-1000 nm in 1 nm steps.
    illumination : str, os.PathLike, Spectrum or None, optional
        Name of a ``lambda I`` file in ``materials_dir`` (without ``.txt``), a path,
        a :class:`Spectrum`, or None for optics only. The default ``"AM15G"`` is
        skipped silently if the file does not exist.
    materials_dir : str or os.PathLike, optional
        Where ``nk_<name>.txt`` and spectra are looked up. Default is ``"."``.
    angle_deg : float, optional
        Angle of incidence in the incident medium, in deg, 0 <= angle < 90.
        Default is 0.
    polarization : str, optional
        ``"s"``, ``"p"`` or ``"unpolarized"`` (the mean of s and p). Default is
        ``"unpolarized"``.
    illumination_side : str, optional
        ``"front"`` (light from the incident medium) or ``"back"`` (from the exit
        medium). Default is ``"front"``.
    subcells : mapping of str to sequence of str, optional
        ``{name: [layer names]}``, each a contiguous, non-empty run of layers; a layer
        belongs to at most one subcell. Default is no subcells.
    photopic : str, os.PathLike, Spectrum or None, optional
        ``lambda photopic`` file or :class:`Spectrum`; enables AVT and LUE.
        Default is None.
    points_per_layer : int, optional
        Number of output points per layer for profiles (used when ``profile_step`` is
        not set). Default is 100.
    profile_step : float or None, optional
        Uniform output grid spacing for profiles, in m; overrides
        ``points_per_layer``. Default is None.
    sweep : SweepSpec or None, optional
        Default sweep of :meth:`run_sweep`, which uses it when called without
        arguments (as the command-line interface does). :meth:`solve` ignores it.
        Default is None.

    Raises
    ------
    ValueError
        If a wavelength is not in (0, 1e-3] m, ``polarization``, ``illumination_side``
        or ``angle_deg`` is invalid, a subcell is not a contiguous non-empty run of
        layers, a layer is in more than one subcell, or ``points_per_layer < 1``.
    """

    stack: Stack
    wavelengths: Sequence[float] | np.ndarray | None = None
    illumination: Any = "AM15G"
    materials_dir: str | os.PathLike = "."
    angle_deg: float = 0.0
    polarization: str = "unpolarized"
    illumination_side: str = "front"
    subcells: Mapping[str, Sequence[str]] | None = None
    photopic: Any = None
    points_per_layer: int = 100
    profile_step: float | None = None
    sweep: SweepSpec | None = None
    _library: MaterialLibrary = field(init=False, repr=False)

    def __post_init__(self):
        if self.wavelengths is None:
            self.wavelengths = wavelength_range(*DEFAULT_WAVELENGTHS)
        self.wavelengths = np.atleast_1d(np.asarray(self.wavelengths, dtype=float))
        if np.any(self.wavelengths <= 0) or np.any(self.wavelengths > 1e-3):
            raise ValueError("Wavelengths must be in metres, e.g. 300e-9")
        if self.polarization not in core.POLARIZATIONS:
            raise ValueError(f"polarization must be one of {core.POLARIZATIONS}")
        if self.illumination_side not in ("front", "back"):
            raise ValueError("illumination_side must be 'front' or 'back'")
        if not 0 <= self.angle_deg < 90:
            raise ValueError("angle_deg must be in [0, 90)")
        self.materials_dir = Path(self.materials_dir)
        self._library = MaterialLibrary(self.materials_dir)
        self.subcells = {k: list(v) for k, v in (self.subcells or {}).items()}
        for name, layers in self.subcells.items():
            idx = sorted(self.stack.index(layer) for layer in layers)
            if not idx or idx != list(range(idx[0], idx[-1] + 1)):
                raise ValueError(f"Subcell '{name}' must be a contiguous, non-empty run of layers")
        claimed = [layer for layers in self.subcells.values() for layer in layers]
        if len(claimed) != len(set(claimed)):
            raise ValueError("A layer can belong to at most one subcell")
        if self.points_per_layer < 1:
            raise ValueError("points_per_layer must be >= 1")

    # -- inputs -------------------------------------------------------------

    def illumination_spectrum(self) -> Spectrum | None:
        """Load the illumination spectrum.

        Returns
        -------
        spectrum : Spectrum or None
            The ``illumination`` spectrum (column ``I``), or None for optics only,
            including when the default ``"AM15G"`` file does not exist.

        Raises
        ------
        MaterialError
            If a non-default illumination file is not found.
        """
        spec = self.illumination
        if spec is None or isinstance(spec, Spectrum):
            return spec
        path = _find_file(spec, self.materials_dir)
        if path is None:
            if spec == "AM15G":
                return None  # default: optics-only when no spectrum is available
            raise MaterialError(f"Illumination spectrum '{spec}' not found in {self.materials_dir}")
        return Spectrum.from_file(path, "I")

    def photopic_spectrum(self) -> Spectrum | None:
        """Load the photopic (eye) response.

        Returns
        -------
        spectrum : Spectrum or None
            The ``photopic`` spectrum (column ``photopic``), or None if not set.

        Raises
        ------
        MaterialError
            If the photopic file is not found.
        """
        spec = self.photopic
        if spec is None or isinstance(spec, Spectrum):
            return spec
        path = _find_file(spec, self.materials_dir)
        if path is None:
            raise MaterialError(f"Photopic file '{spec}' not found in {self.materials_dir}")
        return Spectrum.from_file(path, "photopic")

    def arrays(self):
        """Optical constants, thicknesses and wavelengths as arrays, front to back.

        The arrays describe the stack as lit from the front, whatever
        ``illumination_side`` is.

        Returns
        -------
        n : jax.Array
            Complex refractive index of each layer, shape ``(L, W)``.
        d : jax.Array
            Layer thicknesses in m, shape ``(L,)``.
        n_in : jax.Array
            Complex refractive index of the incident medium, shape ``(W,)``.
        n_out : jax.Array
            Complex refractive index of the exit medium, shape ``(W,)``.
        wavelengths : jax.Array
            Vacuum wavelengths in m, shape ``(W,)``.
        """
        wl = self.wavelengths
        lib = self._library
        n = jnp.stack([lib.resolve(layer.material).nk(wl) for layer in self.stack.layers])
        n_in = lib.resolve(self.stack.incident).nk(wl)
        n_out = lib.resolve(self.stack.exit).nk(wl)
        return n, jnp.asarray(self.stack.thicknesses), n_in, n_out, jnp.asarray(wl)

    # -- solving ------------------------------------------------------------

    def _optics(self, n, d, n_in, n_out, wl, incoherent=None) -> core.OpticalResult:
        """Solve the optics for the given arrays, honouring ``illumination_side``.

        With back illumination the reversed stack is solved and the result mapped back
        to front-to-back order. ``incoherent`` defaults to the stack's flags for the
        thicknesses ``d`` (or the stack's own flags when ``d`` is traced).
        """
        angle = np.deg2rad(self.angle_deg)
        if incoherent is None:
            concrete = not isinstance(d, jax.core.Tracer)
            incoherent = self.stack.incoherent_for(np.asarray(d)) if concrete else self.stack.incoherent
        if self.illumination_side == "back":
            res = core.solve_arrays_jit(
                n[::-1], d[::-1], n_out, n_in, wl, angle, incoherent[::-1], self.polarization
            )
            return core.reverse_result(res)
        return core.solve_arrays_jit(n, d, n_in, n_out, wl, angle, incoherent, self.polarization)

    def _check_media(self, n_in, n_out):
        """Raise :class:`MaterialError` if the medium light comes from is absorbing."""
        lit = n_in if self.illumination_side == "front" else n_out
        if np.max(np.abs(np.imag(np.asarray(lit)))) > 1e-9:
            raise MaterialError("The medium light comes from must be non-absorbing (k = 0)")

    def solve(self, thicknesses=None) -> "RunResult":
        """Forward solve.

        When the stack has incoherent layers, the result is checked with
        :func:`check_passive`. A :class:`MaterialError` is raised if the medium light
        comes from is absorbing.

        Parameters
        ----------
        thicknesses : array_like, optional
            Layer thicknesses in m, shape ``(L,)``, overriding the stack's.

        Returns
        -------
        result : RunResult
            The optical response and derived quantities.
        """
        n, d, n_in, n_out, wl = self.arrays()
        self._check_media(n_in, n_out)
        if thicknesses is not None:
            d = jnp.asarray(thicknesses, dtype=d.dtype)
        optics = self._optics(n, d, n_in, n_out, wl)
        if any(self.stack.incoherent_for(np.asarray(d))) and not isinstance(optics.R, jax.core.Tracer):
            check_passive(self.stack, optics.R, optics.T, optics.A)
        return RunResult(self, optics, self.illumination_spectrum(), self.photopic_spectrum())

    def run_sweep(self, layer: str | int | None = None, thicknesses=None) -> "SweepResult":
        """Solve for each thickness of one layer in a single compiled, vmapped call.

        A swept layer marked incoherent is solved coherently below 1 um, so the values
        are grouped by the resulting coherence pattern, with one compiled call per group.
        Groups with incoherent layers are checked with :func:`check_passive`. A
        :class:`MaterialError` is raised if the medium light comes from is absorbing.

        Parameters
        ----------
        layer : str or int, optional
            Name or index of the swept layer. Default is the layer of the run's own
            :attr:`sweep`.
        thicknesses : array_like, optional
            Thicknesses of that layer, in m, shape ``(N,)``. Default is the values of
            the run's own :attr:`sweep`.

        Returns
        -------
        result : SweepResult
            R, T and A for every thickness, with the sweep axis first.

        Raises
        ------
        ValueError
            If ``layer`` or ``thicknesses`` is not given and the run defines no sweep.
        """
        if layer is None or thicknesses is None:
            if self.sweep is None:
                raise ValueError("run_sweep needs a layer and thicknesses, or a Run with a sweep")
            layer = self.sweep.layer if layer is None else layer
            thicknesses = self.sweep.values if thicknesses is None else thicknesses
        i = self.stack.index(layer)
        values = np.asarray(thicknesses, dtype=float)
        n, d, n_in, n_out, wl = self.arrays()
        self._check_media(n_in, n_out)

        # A swept layer marked incoherent is solved coherently below 1 um: group the values by
        # the resulting coherence pattern, one compiled call per group.
        d_np = np.asarray(d)
        flags = [self.stack.incoherent_for(np.where(np.arange(d_np.size) == i, t, d_np)) for t in values]
        R = np.zeros((values.size, wl.size))
        T = np.zeros((values.size, wl.size))
        A = np.zeros((values.size, d.size, wl.size))
        for pattern in dict.fromkeys(flags):
            sel = np.array([f == pattern for f in flags])

            def one(t, pattern=pattern):
                res = self._optics(n, d.at[i].set(t), n_in, n_out, wl, incoherent=pattern)
                return res.R, res.T, res.A

            r, tt, a = jax.jit(jax.vmap(one))(jnp.asarray(values[sel]))
            R[sel], T[sel], A[sel] = np.asarray(r), np.asarray(tt), np.asarray(a)
            if any(pattern):
                check_passive(self.stack, R[sel], T[sel], A[sel])
        return SweepResult(self, self.stack.names[i], values, R, T, A,
                           self.illumination_spectrum())


def _photon_flux(spectrum: Spectrum | None, wl: np.ndarray) -> np.ndarray | None:
    """Photon flux in m^-2 s^-1 m^-1 from an irradiance spectrum; None without one."""
    if spectrum is None:
        return None
    return spectrum.at(wl) * wl / (H * C)  # photons m^-2 s^-1 m^-1


class _JscMixin:
    """Shared Jsc_max integration for :class:`RunResult` and :class:`SweepResult`."""

    run: Run

    def _layer_jsc(self, A: np.ndarray) -> np.ndarray:
        """Jsc_max in A/m^2: q times the wavelength integral of A times photon flux.

        Parameters
        ----------
        A : numpy.ndarray
            Absorptance, any shape with wavelengths on the last axis.

        Returns
        -------
        jsc : numpy.ndarray
            Jsc_max in A/m^2, with the wavelength axis integrated out.

        Raises
        ------
        MaterialError
            If there is no illumination spectrum.
        """
        flux = _photon_flux(self.illumination, self.run.wavelengths)
        if flux is None:
            raise MaterialError("No illumination spectrum: Jsc needs e.g. AM15G.txt")
        return Q * np.tensordot(A, flux * trapezoid_weights(self.run.wavelengths), axes=([-1], [0]))


class RunResult(_JscMixin):
    """Result of :meth:`Run.solve`. Arrays are NumPy; units are SI.

    R + T + sum of A = 1 at every wavelength. Spectra have ``W`` wavelengths and the
    stack ``L`` layers.

    Parameters
    ----------
    run : Run
        The run that was solved.
    optics : core.OpticalResult
        The raw optical result.
    illumination : Spectrum or None
        Illumination spectrum, or None for optics only.
    photopic : Spectrum or None
        Photopic response, or None.

    Attributes
    ----------
    run : Run
        The run that was solved.
    optics : core.OpticalResult
        The raw optical result, including the profile coefficients.
    illumination : Spectrum or None
        Illumination spectrum, or None for optics only.
    photopic : Spectrum or None
        Photopic response, or None.
    wavelengths : numpy.ndarray
        Vacuum wavelengths in m, shape ``(W,)``.
    layer_names : tuple of str
        Layer names in stack order.
    R : numpy.ndarray
        Reflectance, shape ``(W,)``.
    T : numpy.ndarray
        Transmittance, shape ``(W,)``.
    A : numpy.ndarray
        Absorptance of every layer, in stack order, shape ``(L, W)``.
    """

    def __init__(self, run: Run, optics: core.OpticalResult, illumination, photopic):
        self.run = run
        self.optics = optics
        self.illumination = illumination
        self.photopic = photopic
        self.wavelengths = run.wavelengths
        self.layer_names = run.stack.names
        self.R = np.asarray(optics.R)
        self.T = np.asarray(optics.T)
        self.A = np.asarray(optics.A)

    # -- spectra ------------------------------------------------------------

    @property
    def absorptance(self) -> dict[str, np.ndarray]:
        """Layer absorptance as ``{layer name: (W,) array}``, in stack order."""
        return dict(zip(self.layer_names, self.A))

    @property
    def photon_flux(self) -> np.ndarray | None:
        """Incident photon flux in m^-2 s^-1 m^-1, shape ``(W,)``.

        None without an illumination spectrum.
        """
        return _photon_flux(self.illumination, self.wavelengths)

    def subcell_absorptance(self) -> dict[str, np.ndarray]:
        """Absorptance of each subcell, summed over its layers.

        Returns
        -------
        absorptance : dict of str to numpy.ndarray
            ``{subcell name: (W,) array}``; empty without subcells.
        """
        stack = self.run.stack
        return {name: sum(self.A[stack.index(layer)] for layer in layers)
                for name, layers in self.run.subcells.items()}

    @property
    def parasitic_absorptance(self) -> np.ndarray | None:
        """Parasitic absorptance (in layers outside all subcells), shape ``(W,)``.

        None without subcells; zeros when every layer belongs to a subcell.
        """
        if not self.run.subcells:
            return None
        claimed = {self.run.stack.index(layer) for layers in self.run.subcells.values() for layer in layers}
        rest = [i for i in range(len(self.layer_names)) if i not in claimed]
        return self.A[rest].sum(0) if rest else np.zeros_like(self.R)

    # -- currents -----------------------------------------------------------

    @property
    def has_illumination(self) -> bool:
        """Whether an illumination spectrum is available (needed for currents and G)."""
        return self.illumination is not None

    @property
    def jsc_layers(self) -> dict[str, float]:
        """Jsc_max of each layer in A/m^2, as ``{layer name: float}``.

        Assumes one collected carrier per absorbed photon. Raises
        :class:`MaterialError` without illumination.
        """
        return dict(zip(self.layer_names, (float(j) for j in self._layer_jsc(self.A))))

    @property
    def jsc_subcells(self) -> dict[str, float]:
        """Jsc_max of each subcell in A/m^2, as ``{subcell name: float}``.

        Raises :class:`MaterialError` without illumination.
        """
        return {k: float(self._layer_jsc(v)) for k, v in self.subcell_absorptance().items()}

    @property
    def jsc_parasitic(self) -> float | None:
        """Current lost to parasitic absorption, in A/m^2; None without subcells."""
        pa = self.parasitic_absorptance
        return None if pa is None else float(self._layer_jsc(pa))

    @property
    def current_mismatch(self) -> float | None:
        """Max minus min subcell Jsc_max in A/m^2; None with fewer than two subcells."""
        js = self.jsc_subcells
        return max(js.values()) - min(js.values()) if len(js) >= 2 else None

    @property
    def avt(self) -> float | None:
        """Average visible transmittance (AVT), a fraction.

        AVT = integral of I V T over wavelength / integral of I V, with I the
        illumination and V the photopic response. None without photopic data or
        illumination.
        """
        if self.photopic is None or self.illumination is None:
            return None
        w = trapezoid_weights(self.wavelengths) * self.illumination.at(self.wavelengths) \
            * self.photopic.at(self.wavelengths)
        return float(np.sum(w * self.T) / np.sum(w))

    @property
    def lue(self) -> float | None:
        """Light utilisation efficiency (LUE): Jsc_max (sum over subcells) times AVT.

        In A/m^2. None without subcells or photopic data (or illumination).
        """
        avt = self.avt
        if avt is None or not self.run.subcells:
            return None
        return sum(self.jsc_subcells.values()) * avt

    # -- profiles -----------------------------------------------------------

    def absorption_profile(self, layer: str | int, x) -> np.ndarray:
        """Absorption profile: absorbed power per length, normalised to incident power.

        The profile is analytic, so it is exact at any position.

        Parameters
        ----------
        layer : str or int
            Name or index of the layer.
        x : array_like
            Positions in m, measured from the layer's front side, shape ``(P,)``.

        Returns
        -------
        profile : numpy.ndarray
            Absorbed power per unit length in 1/m, shape ``(P, W)``.

        Raises
        ------
        ValueError
            If a position lies outside the layer (0 to its thickness).
        """
        i = self.run.stack.index(layer)
        o = self.optics
        d = float(o.d[i])
        x = np.asarray(x, dtype=float)
        if np.any(x < -1e-15) or np.any(x > d * (1 + 1e-12) + 1e-15):
            raise ValueError(f"Positions must lie inside layer {self.layer_names[i]} (0..{d} m)")
        return np.asarray(core.profile(o.c_f[i], o.c_b[i], o.c_x[i], o.alpha[i], o.q[i], d, x))

    def field_intensity(self, layer: str | int, x) -> np.ndarray:
        """Field intensity ``|E|^2``, normalised to the incident field, inside a layer.

        Parameters
        ----------
        layer : str or int
            Name or index of the layer.
        x : array_like
            Positions in m, measured from the layer's front side, shape ``(P,)``.

        Returns
        -------
        intensity : numpy.ndarray
            ``|E|^2 / |E_incident|^2``, shape ``(P, W)``.
        """
        i = self.run.stack.index(layer)
        o = self.optics
        x = np.asarray(x, dtype=float)
        return np.asarray(core.profile(o.e_f[i], o.e_b[i], o.e_x[i], o.alpha[i], o.q[i], float(o.d[i]), x))

    def field_profile(self, layers: Sequence[str] | None = None):
        """Field intensity ``|E|^2`` on the output grid over the given layers.

        Parameters
        ----------
        layers : sequence of str, optional
            Layers to cover. Default (None) is all layers.

        Returns
        -------
        x : numpy.ndarray
            Positions in m from the start of the first layer, shape ``(P,)``; see
            :meth:`profile_grid`.
        E2 : numpy.ndarray
            ``|E|^2`` normalised to the incident field, shape ``(P, W)``.
        """
        x, owners, local = self.profile_grid(layers)
        E2 = np.empty((x.size, self.wavelengths.size))
        for i in np.unique(owners):
            sel = owners == i
            E2[sel] = self.field_intensity(int(i), local[sel])
        return x, E2

    def generation(self, layer: str | int, x) -> np.ndarray:
        """Generation rate G(x) at positions inside a layer.

        The absorption profile weighted by the photon flux and integrated over
        wavelength (trapezoid rule).

        Parameters
        ----------
        layer : str or int
            Name or index of the layer.
        x : array_like
            Positions in m, measured from the layer's front side, shape ``(P,)``.

        Returns
        -------
        G : numpy.ndarray
            Generation rate in m^-3 s^-1, shape ``(P,)``.

        Raises
        ------
        MaterialError
            If there is no illumination spectrum.
        """
        flux = self.photon_flux
        if flux is None:
            raise MaterialError("No illumination spectrum: G(x) needs e.g. AM15G.txt")
        prof = self.absorption_profile(layer, x)
        return prof @ (flux * trapezoid_weights(self.wavelengths))

    def profile_grid(self, layers: Sequence[str] | None = None):
        """Positions for profile output.

        With ``profile_step`` set on the run, points are spaced by ``profile_step``,
        starting at ``profile_step / 2``, over the total thickness of the layers;
        otherwise each layer gets ``points_per_layer`` points at the centres of equal
        sub-intervals. Layers are taken in stack order and ``x`` accumulates only their
        thicknesses.

        Parameters
        ----------
        layers : sequence of str, optional
            Layers to cover. Default (None) is all layers.

        Returns
        -------
        x : numpy.ndarray
            Positions in m from the start of the first layer, shape ``(P,)``.
        owners : numpy.ndarray
            Index of the layer containing each point, shape ``(P,)``.
        local : numpy.ndarray
            Positions in m from the front of the owning layer, shape ``(P,)``.
        """
        stack = self.run.stack
        idx = [stack.index(layer) for layer in layers] if layers else list(range(len(stack.layers)))
        idx.sort()
        d = stack.thicknesses
        offset = np.concatenate([[0.0], np.cumsum(d[idx])])
        xs, owners, local = [], [], []
        if self.run.profile_step:
            step = self.run.profile_step
            total = offset[-1]
            grid = np.arange(step / 2, total, step)
            for x in grid:
                j = min(np.searchsorted(offset, x, side="right") - 1, len(idx) - 1)
                xs.append(x)
                owners.append(idx[j])
                local.append(x - offset[j])
        else:
            m = self.run.points_per_layer
            for j, i in enumerate(idx):
                loc = (np.arange(m) + 0.5) * d[i] / m
                xs.extend(offset[j] + loc)
                owners.extend([i] * m)
                local.extend(loc)
        return np.array(xs), np.array(owners), np.array(local)

    def generation_profile(self, subcell: str | None = None):
        """Generation profile over a subcell or over all layers, on the output grid.

        Parameters
        ----------
        subcell : str, optional
            Subcell to cover. Default (None) is all layers.

        Returns
        -------
        x : numpy.ndarray
            Positions in m from the front of the subcell (or of the first layer),
            shape ``(P,)``.
        G : numpy.ndarray
            Generation rate in m^-3 s^-1, shape ``(P,)``.

        Raises
        ------
        KeyError
            If ``subcell`` is not a subcell of the run.
        """
        if subcell is not None:
            if subcell not in self.run.subcells:
                raise KeyError(f"No subcell '{subcell}'. Subcells: {list(self.run.subcells)}")
            layers = self.run.subcells[subcell]
        else:
            layers = None
        x, owners, local = self.profile_grid(layers)
        G = np.empty_like(x)
        for i in np.unique(owners):
            sel = owners == i
            G[sel] = self.generation(int(i), local[sel])
        return x, G


class SweepResult(_JscMixin):
    """Result of a thickness sweep: arrays have the sweep axis first.

    Returned by :meth:`Run.run_sweep`.

    ``N`` is the number of swept thicknesses, ``L`` the number of layers and ``W`` the
    number of wavelengths.

    Parameters
    ----------
    run : Run
        The run that was swept.
    layer : str
        Name of the swept layer.
    values : numpy.ndarray
        Thicknesses of the swept layer in m, shape ``(N,)``.
    R : numpy.ndarray
        Reflectance, shape ``(N, W)``.
    T : numpy.ndarray
        Transmittance, shape ``(N, W)``.
    A : numpy.ndarray
        Layer absorptance, shape ``(N, L, W)``.
    illumination : Spectrum or None
        Illumination spectrum, or None for optics only.

    Attributes
    ----------
    run : Run
        The run that was swept.
    layer : str
        Name of the swept layer.
    values : numpy.ndarray
        Thicknesses of the swept layer in m, shape ``(N,)``.
    R : numpy.ndarray
        Reflectance, shape ``(N, W)``.
    T : numpy.ndarray
        Transmittance, shape ``(N, W)``.
    A : numpy.ndarray
        Layer absorptance, shape ``(N, L, W)``.
    illumination : Spectrum or None
        Illumination spectrum, or None for optics only.
    layer_names : tuple of str
        Layer names in stack order.
    """

    def __init__(self, run, layer, values, R, T, A, illumination):
        self.run = run
        self.layer = layer
        self.values = values
        self.R, self.T, self.A = R, T, A
        self.illumination = illumination
        self.layer_names = run.stack.names

    @property
    def jsc_layers(self) -> dict[str, np.ndarray]:
        """Jsc_max of each layer in A/m^2, as ``{layer name: (N,) array}``.

        Raises :class:`MaterialError` without illumination.
        """
        jsc = self._layer_jsc(self.A)  # (N, L)
        return {name: jsc[:, i] for i, name in enumerate(self.layer_names)}

    @property
    def jsc_subcells(self) -> dict[str, np.ndarray]:
        """Jsc_max of each subcell in A/m^2, as ``{subcell name: (N,) array}``.

        Empty without subcells. Raises :class:`MaterialError` without illumination.
        """
        jl = self.jsc_layers
        return {k: sum(jl[layer] for layer in v) for k, v in self.run.subcells.items()}
