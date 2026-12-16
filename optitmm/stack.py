"""Stack and Layer: the structure light passes through."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, replace
from typing import Any, Sequence

import numpy as np

from .materials import material_label

#: Layers thinner than this are always solved coherently, even if marked incoherent.
#: Incoherence needs a thickness well above the coherence length of the light, and the
#: incoherent approximation can give non-physical results for thin absorbing layers
#: (docs/source/validation.md, "Incoherent layers").
MIN_INCOHERENT_THICKNESS = 1e-6


def incoherent_flags(layers: Sequence["Layer"], thicknesses=None) -> tuple[bool, ...]:
    """Which layers are solved incoherently: marked incoherent and >= MIN_INCOHERENT_THICKNESS."""
    d = [layer.thickness for layer in layers] if thicknesses is None else np.asarray(thicknesses, float)
    return tuple((not layer.coherent) and float(t) >= MIN_INCOHERENT_THICKNESS for layer, t in zip(layers, d))


@dataclass(frozen=True)
class Layer:
    """One film: a material reference, a thickness in m, and its coherence.

    ``material`` is a name (``nk_<name>.txt`` in the materials directory), a
    dict (``{"model": [...]}``, ``{"n": 1.5, "k": 0}``, ``{"file": ...}``) or a
    :class:`~optitmm.materials.Material`.
    """

    material: Any
    thickness: float
    coherent: bool = True
    name: str | None = None

    def __post_init__(self):
        t = float(self.thickness)
        if not np.isfinite(t) or t < 0:
            raise ValueError(f"Layer thickness must be a finite value >= 0 m, got {self.thickness}")
        if t > 1e-2:
            raise ValueError(
                f"Layer thickness {t} m is larger than 1 cm; thicknesses are in metres (e.g. 100e-9)"
            )
        object.__setattr__(self, "thickness", t)

    @property
    def label(self) -> str:
        return self.name or material_label(self.material)


@dataclass(frozen=True)
class Stack:
    """Ordered layers between a semi-infinite incident and exit medium."""

    layers: Sequence[Layer]
    incident: Any = "Air"
    exit: Any = "Air"
    names: tuple[str, ...] = field(init=False)

    def __post_init__(self):
        layers = tuple(self.layers)
        if not layers:
            raise ValueError("A stack needs at least one layer")
        for layer in layers:
            if not isinstance(layer, Layer):
                raise TypeError(f"Stack layers must be Layer objects, got {layer!r}")
        object.__setattr__(self, "layers", layers)
        names, seen = [], {}
        for layer in layers:
            base = layer.label
            seen[base] = seen.get(base, 0) + 1
            names.append(base if seen[base] == 1 else f"{base}_{seen[base]}")
        if len(set(names)) != len(names):
            raise ValueError(f"Layer names must be unique, got {names}")
        object.__setattr__(self, "names", tuple(names))
        thin = [n for n, layer in zip(names, layers)
                if not layer.coherent and layer.thickness < MIN_INCOHERENT_THICKNESS]
        if thin:
            warnings.warn(
                f"Layers {thin} are marked incoherent but thinner than "
                f"{MIN_INCOHERENT_THICKNESS * 1e9:.0f} nm; they are solved coherently.",
                UserWarning,
                stacklevel=3,
            )

    @property
    def thicknesses(self) -> np.ndarray:
        return np.array([layer.thickness for layer in self.layers])

    @property
    def incoherent(self) -> tuple[bool, ...]:
        """Layers solved incoherently (marked incoherent and at least 1 um thick)."""
        return incoherent_flags(self.layers)

    def incoherent_for(self, thicknesses) -> tuple[bool, ...]:
        """As :attr:`incoherent`, for other (concrete) thicknesses, e.g. in a sweep."""
        return incoherent_flags(self.layers, thicknesses)

    def index(self, name: str | int) -> int:
        """Index of a layer given its name (or an index, passed through)."""
        if isinstance(name, (int, np.integer)):
            if not -len(self.layers) <= name < len(self.layers):
                raise IndexError(f"Layer index {name} out of range")
            return int(name) % len(self.layers)
        try:
            return self.names.index(name)
        except ValueError:
            raise KeyError(f"No layer named '{name}'. Layers: {list(self.names)}") from None

    def with_thickness(self, name: str | int, thickness: float) -> "Stack":
        i = self.index(name)
        layers = list(self.layers)
        layers[i] = replace(layers[i], thickness=thickness, name=self.names[i])
        return Stack(layers, self.incident, self.exit)

    def reversed(self) -> "Stack":
        """The same stack seen from the exit side (layer names are kept)."""
        layers = [replace(layer, name=name) for layer, name in zip(self.layers, self.names)]
        return Stack(layers[::-1], self.exit, self.incident)

    def __str__(self) -> str:
        parts = [str(material_label(self.incident))]
        for layer, name in zip(self.layers, self.names):
            if layer.coherent:
                coh = ""
            elif layer.thickness >= MIN_INCOHERENT_THICKNESS:
                coh = ", incoherent"
            else:
                coh = ", marked incoherent, solved coherently (< 1 um)"
            parts.append(f"{name} ({layer.thickness * 1e9:g} nm{coh})")
        parts.append(str(material_label(self.exit)))
        return " | ".join(parts)
