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
    """A material could not be found, parsed or evaluated."""


def _is_concrete(x) -> bool:
    return not isinstance(x, jax.core.Tracer)


class Material:
    """Base class: anything with a name and ``nk(wavelengths)``."""


    def nk(self, wavelengths) -> jax.Array:  # pragma: no cover - interface
        raise NotImplementedError

    @property
    def wavelength_range(self) -> tuple[float, float] | None:
        """Valid wavelength range in m, or None if unbounded."""
        return None


# ----------------------------------------------------------------------------
# Tabulated materials
# ----------------------------------------------------------------------------


@dataclass
class TabulatedMaterial(Material):
    """n, k measured at discrete wavelengths, interpolated linearly.

    Requests outside the tabulated range raise ``MaterialError`` unless
    ``extrapolate`` is True, in which case the end values are held constant.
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
        return float(self.wavelengths[0]), float(self.wavelengths[-1])

    def check_range(self, wavelengths) -> None:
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
        self.check_range(wavelengths)
        wl = jnp.asarray(wavelengths)
        n = jnp.interp(wl, self.wavelengths, self.n)
        k = jnp.interp(wl, self.wavelengths, self.k)
        return n + 1j * k


def read_table(path: str | os.PathLike, columns: Sequence[str]) -> dict[str, np.ndarray]:
    """Read a SIMsalabim-style whitespace table with a one-line header.

    The header must contain the requested column names (any order, case
    insensitive). Comment lines starting with '#' or '*' are ignored.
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
    """Load an nk file with header ``lambda n k`` (wavelength in m)."""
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
    """Write n, k in SIMsalabim format."""
    nk = np.asarray(nk)
    data = np.column_stack([np.asarray(wavelengths), nk.real, nk.imag])
    np.savetxt(path, data, fmt="%.6e", header="lambda n k", comments="")


# ----------------------------------------------------------------------------
# Constant and dispersion-model materials
# ----------------------------------------------------------------------------


@dataclass
class ConstantMaterial(Material):
    """Wavelength-independent n + ik."""

    n: float
    k: float = 0.0
    name: str = "constant"

    def nk(self, wavelengths):
        wl = jnp.asarray(wavelengths)
        return jnp.full(wl.shape, self.n + 1j * self.k)


def _energy_ev(wavelengths):
    return HC_EV_M / jnp.asarray(wavelengths)


def _um(wavelengths):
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
    above = E > Eg
    return above, jnp.where(above, E, Eg + 1.0)


def _tauc_lorentz_e2(E, p):
    """Jellison-Modine: A E0 C (E - Eg)^2 / ((E^2 - E0^2)^2 + C^2 E^2) / E above Eg."""
    above, Es = _safe_above(E, p["Eg"])
    val = p["A"] * p["E0"] * p["C"] * (Es - p["Eg"]) ** 2 / (
        ((Es**2 - p["E0"] ** 2) ** 2 + p["C"] ** 2 * Es**2) * Es)
    return jnp.where(above, val, 0.0)


def _cody_lorentz_e2(E, p):
    """Ferlauto et al. (2002): Cody gap G(E) times Lorentz L(E), Urbach tail below Et."""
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
    """Antisymmetric Gaussian; B is the full width at half maximum (eV)."""
    sigma = p["B"] / (2 * jnp.sqrt(jnp.log(2.0)))
    return p["A"] * (jnp.exp(-(((E - p["E0"]) / sigma) ** 2)) - jnp.exp(-(((E + p["E0"]) / sigma) ** 2)))


@dataclass(frozen=True)
class TermType:
    """A kind of dispersion term: its parameters and contribution to epsilon."""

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
    """One term of a dispersion model with its parameter values."""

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
        return TERM_TYPES[self.kind].eps2 is not None

    def eps(self, wavelengths, params=None):
        """Analytic epsilon contribution (terms with a closed form only)."""
        return TERM_TYPES[self.kind].eps(wavelengths, self.params if params is None else params)

    def eps2(self, energies_ev, params=None):
        return TERM_TYPES[self.kind].eps2(energies_ev, self.params if params is None else params)


@dataclass
class DispersionModel(Material):
    """n + ik = sqrt(sum of epsilon terms), choosing the root with k >= 0."""

    terms: list[Term]
    name: str = "model"

    def __post_init__(self):
        if not self.terms:
            raise MaterialError(f"Dispersion model '{self.name}' has no terms")

    def params(self) -> list[dict[str, Any]]:
        """Parameter values, one dict per term (a JAX pytree)."""
        return [dict(t.params) for t in self.terms]

    def eps(self, wavelengths, params=None):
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
        nk = jnp.sqrt(self.eps(wavelengths, params))
        return jnp.where(nk.imag < 0, -nk, nk)

    @classmethod
    def from_spec(cls, spec: Sequence[Mapping[str, Any]], name: str = "model") -> "DispersionModel":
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
    """

    def __init__(self, materials_dir: str | os.PathLike = "."):
        self.materials_dir = Path(materials_dir)
        self._cache: dict[str, Material] = {}

    def resolve(self, spec: Any) -> Material:
        if isinstance(spec, Material):
            return spec
        if isinstance(spec, str):
            return self._by_name(spec)
        if isinstance(spec, Mapping):
            return self._from_mapping(spec)
        raise MaterialError(f"Cannot interpret material {spec!r}")

    def _by_name(self, name: str, extrapolate: bool = False) -> Material:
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
    """Default display name for a material reference."""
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
