"""Run: a stack plus wavelengths, illumination and settings; and its results."""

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
    """The incoherent-layer approximation produced non-physical (non-passive) results."""


def check_passive(stack: Stack, R, T, A, tol: float = 1e-9) -> bool:
    """Warn if R, T or a layer absorptance leaves [0, 1]; return True if all are physical.

    Coherent stacks never trigger this (exact theory). The incoherent treatment
    (Byrnes/Katsidis intensity combination) is exact for lossless incoherent layers
    but is an approximation for absorbing ones, and for thin absorbing layers it can
    give R < 0 or A < 0; tmm's inc_tmm gives the same numbers. Layers below
    MIN_INCOHERENT_THICKNESS (1 um) are therefore always solved coherently. Random
    tests found no violation for incoherent layers >= 1 um with n >= 1; this check is
    a backstop for exotic cases (e.g. n < 1 with little loss). See docs/source/validation.md.
    """
    R, T, A = (np.asarray(x) for x in (R, T, A))
    tol = max(tol, 1e3 * float(np.finfo(R.dtype).eps))  # float32 rounding is ~1e-7
    bad = (np.min(R) < -tol or np.max(R) > 1 + tol or np.min(T) < -tol or np.max(T) > 1 + tol
           or np.min(A) < -tol)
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
    """Inclusive, evenly spaced wavelengths in m."""
    if not (0 < start < stop) or step <= 0:
        raise ValueError("Need 0 < start < stop and step > 0 (all in m)")
    num = int(round((stop - start) / step)) + 1
    return start + step * np.arange(num)


def trapezoid_weights(x: np.ndarray) -> np.ndarray:
    """Weights w such that sum(w * f) is the trapezoid integral of f over x."""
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
    """A tabulated spectrum (e.g. AM1.5G irradiance or the photopic response)."""

    wavelengths: np.ndarray
    values: np.ndarray
    source: str = ""

    @classmethod
    def from_file(cls, path, column: str) -> "Spectrum":
        t = read_table(path, ["lambda", column])
        return cls(t["lambda"], t[column], str(path))

    def at(self, wavelengths) -> np.ndarray:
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
    for path in (materials_dir / f"{spec}.txt", materials_dir / str(spec), Path(spec)):
        if path.is_file():
            return path
    return None


@dataclass
class SweepSpec:
    layer: str
    values: np.ndarray


@dataclass
class Run:
    """Everything needed for a forward solve.

    Parameters
    ----------
    stack : the layer stack.
    wavelengths : vacuum wavelengths in m (default 300-1000 nm, 1 nm step).
    illumination : name of a ``lambda I`` file in ``materials_dir`` (without
        ``.txt``), a path, a :class:`Spectrum`, or None for optics only. The
        default ``"AM15G"`` is skipped silently if the file does not exist.
    materials_dir : where ``nk_<name>.txt`` and spectra are looked up.
    angle_deg : angle of incidence in the incident medium, degrees.
    polarization : 's', 'p' or 'unpolarized'.
    illumination_side : 'front' (from the incident medium) or 'back'.
    subcells : {name: [layer names]}, each a contiguous run of layers.
    photopic : ``lambda photopic`` file or Spectrum; enables AVT and LUE.
    points_per_layer / profile_step : output grid for generation profiles.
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
        spec = self.photopic
        if spec is None or isinstance(spec, Spectrum):
            return spec
        path = _find_file(spec, self.materials_dir)
        if path is None:
            raise MaterialError(f"Photopic file '{spec}' not found in {self.materials_dir}")
        return Spectrum.from_file(path, "photopic")

    def arrays(self):
        """(n[L, W], d[L], n_in[W], n_out[W], wavelengths[W]) for the front-lit stack."""
        wl = self.wavelengths
        lib = self._library
        n = jnp.stack([lib.resolve(layer.material).nk(wl) for layer in self.stack.layers])
        n_in = lib.resolve(self.stack.incident).nk(wl)
        n_out = lib.resolve(self.stack.exit).nk(wl)
        return n, jnp.asarray(self.stack.thicknesses), n_in, n_out, jnp.asarray(wl)

    # -- solving ------------------------------------------------------------

    def _optics(self, n, d, n_in, n_out, wl, incoherent=None) -> core.OpticalResult:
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
        lit = n_in if self.illumination_side == "front" else n_out
        if np.max(np.abs(np.imag(np.asarray(lit)))) > 1e-9:
            raise MaterialError("The medium light comes from must be non-absorbing (k = 0)")

    def solve(self, thicknesses=None) -> "RunResult":
        """Forward solve. ``thicknesses`` (L,) optionally overrides the stack's."""
        n, d, n_in, n_out, wl = self.arrays()
        self._check_media(n_in, n_out)
        if thicknesses is not None:
            d = jnp.asarray(thicknesses, dtype=d.dtype)
        optics = self._optics(n, d, n_in, n_out, wl)
        if any(self.stack.incoherent_for(np.asarray(d))) and not isinstance(optics.R, jax.core.Tracer):
            check_passive(self.stack, optics.R, optics.T, optics.A)
        return RunResult(self, optics, self.illumination_spectrum(), self.photopic_spectrum())

    def run_sweep(self, layer: str | int, thicknesses) -> "SweepResult":
        """Solve for each thickness of one layer in a single compiled, vmapped call."""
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
    if spectrum is None:
        return None
    return spectrum.at(wl) * wl / (H * C)  # photons m^-2 s^-1 m^-1


class _JscMixin:
    run: Run

    def _layer_jsc(self, A: np.ndarray) -> np.ndarray:
        """q * integral of A * photon flux over wavelength; A has wavelengths last."""
        flux = _photon_flux(self.illumination, self.run.wavelengths)
        if flux is None:
            raise MaterialError("No illumination spectrum: Jsc needs e.g. AM15G.txt")
        return Q * np.tensordot(A, flux * trapezoid_weights(self.run.wavelengths), axes=([-1], [0]))


class RunResult(_JscMixin):
    """Result of :meth:`Run.solve`. Arrays are NumPy; units are SI."""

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
        return dict(zip(self.layer_names, self.A))

    @property
    def photon_flux(self) -> np.ndarray | None:
        return _photon_flux(self.illumination, self.wavelengths)

    def subcell_absorptance(self) -> dict[str, np.ndarray]:
        stack = self.run.stack
        return {name: sum(self.A[stack.index(layer)] for layer in layers)
                for name, layers in self.run.subcells.items()}

    @property
    def parasitic_absorptance(self) -> np.ndarray | None:
        if not self.run.subcells:
            return None
        claimed = {self.run.stack.index(layer) for layers in self.run.subcells.values() for layer in layers}
        rest = [i for i in range(len(self.layer_names)) if i not in claimed]
        return self.A[rest].sum(0) if rest else np.zeros_like(self.R)

    # -- currents -----------------------------------------------------------

    @property
    def has_illumination(self) -> bool:
        return self.illumination is not None

    @property
    def jsc_layers(self) -> dict[str, float]:
        """Jsc_max of each layer, A/m^2."""
        return dict(zip(self.layer_names, (float(j) for j in self._layer_jsc(self.A))))

    @property
    def jsc_subcells(self) -> dict[str, float]:
        return {k: float(self._layer_jsc(v)) for k, v in self.subcell_absorptance().items()}

    @property
    def jsc_parasitic(self) -> float | None:
        pa = self.parasitic_absorptance
        return None if pa is None else float(self._layer_jsc(pa))

    @property
    def current_mismatch(self) -> float | None:
        js = self.jsc_subcells
        return max(js.values()) - min(js.values()) if len(js) >= 2 else None

    @property
    def avt(self) -> float | None:
        if self.photopic is None or self.illumination is None:
            return None
        w = trapezoid_weights(self.wavelengths) * self.illumination.at(self.wavelengths) \
            * self.photopic.at(self.wavelengths)
        return float(np.sum(w * self.T) / np.sum(w))

    @property
    def lue(self) -> float | None:
        """Jsc_max (sum over subcells) times AVT; None without subcells or photopic data."""
        avt = self.avt
        if avt is None or not self.run.subcells:
            return None
        return sum(self.jsc_subcells.values()) * avt

    # -- profiles -----------------------------------------------------------

    def absorption_profile(self, layer: str | int, x) -> np.ndarray:
        """Absorbed power per unit length (1/m, normalised to incident power).

        ``x`` is measured from the layer's front side; returns (len(x), W).
        """
        i = self.run.stack.index(layer)
        o = self.optics
        d = float(o.d[i])
        x = np.asarray(x, dtype=float)
        if np.any(x < -1e-15) or np.any(x > d * (1 + 1e-12) + 1e-15):
            raise ValueError(f"Positions must lie inside layer {self.layer_names[i]} (0..{d} m)")
        return np.asarray(core.profile(o.c_f[i], o.c_b[i], o.c_x[i], o.alpha[i], o.q[i], d, x))

    def field_intensity(self, layer: str | int, x) -> np.ndarray:
        """``|E|^2`` normalised to the incident field, at positions x in a layer; (len(x), W)."""
        i = self.run.stack.index(layer)
        o = self.optics
        x = np.asarray(x, dtype=float)
        return np.asarray(core.profile(o.e_f[i], o.e_b[i], o.e_x[i], o.alpha[i], o.q[i], float(o.d[i]), x))

    def field_profile(self, layers: Sequence[str] | None = None):
        """``(x, |E|^2[P, W])`` on the output grid over the given layers (default: all)."""
        x, owners, local = self.profile_grid(layers)
        E2 = np.empty((x.size, self.wavelengths.size))
        for i in np.unique(owners):
            sel = owners == i
            E2[sel] = self.field_intensity(int(i), local[sel])
        return x, E2

    def generation(self, layer: str | int, x) -> np.ndarray:
        """Generation rate G(x) in m^-3 s^-1 at positions x inside a layer."""
        flux = self.photon_flux
        if flux is None:
            raise MaterialError("No illumination spectrum: G(x) needs e.g. AM15G.txt")
        prof = self.absorption_profile(layer, x)
        return prof @ (flux * trapezoid_weights(self.wavelengths))

    def profile_grid(self, layers: Sequence[str] | None = None):
        """Positions for profile output: (x from start of the first layer, layer index, local x)."""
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
        """(x, G) over a subcell (x from its front) or, with None, over all layers."""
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
    """Result of a thickness sweep: arrays have the sweep axis first."""

    def __init__(self, run, layer, values, R, T, A, illumination):
        self.run = run
        self.layer = layer
        self.values = values
        self.R, self.T, self.A = R, T, A
        self.illumination = illumination
        self.layer_names = run.stack.names

    @property
    def jsc_layers(self) -> dict[str, np.ndarray]:
        jsc = self._layer_jsc(self.A)  # (N, L)
        return {name: jsc[:, i] for i, name in enumerate(self.layer_names)}

    @property
    def jsc_subcells(self) -> dict[str, np.ndarray]:
        jl = self.jsc_layers
        return {k: sum(jl[layer] for layer in v) for k, v in self.run.subcells.items()}
