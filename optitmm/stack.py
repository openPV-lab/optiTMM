"""Stack and Layer: the structure light passes through.

A :class:`Stack` is an ordered sequence of :class:`Layer` objects between a
semi-infinite incident medium and exit medium. Layers marked incoherent are only
solved incoherently when at least :data:`MIN_INCOHERENT_THICKNESS` (1 um) thick.
"""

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
    """Flag the layers that are solved incoherently.

    A layer is solved incoherently when it is marked incoherent
    (``coherent=False``) and at least :data:`MIN_INCOHERENT_THICKNESS` thick.

    Parameters
    ----------
    layers : sequence of Layer
        The layers, front to back.
    thicknesses : array_like, optional
        Concrete thicknesses in m to use instead of the layers' own, one per layer.
        Default is None (use ``layer.thickness``).

    Returns
    -------
    flags : tuple of bool
        One flag per layer, True where the layer is solved incoherently.
    """
    d = [layer.thickness for layer in layers] if thicknesses is None else np.asarray(thicknesses, float)
    return tuple((not layer.coherent) and float(t) >= MIN_INCOHERENT_THICKNESS for layer, t in zip(layers, d))


@dataclass(frozen=True)
class Layer:
    """One film in a stack: a material reference, a thickness in m, and its coherence.

    Layers marked incoherent but thinner than :data:`MIN_INCOHERENT_THICKNESS`
    (1 um) are solved coherently.

    Parameters
    ----------
    material : str, dict or Material
        Material reference: a name (``nk_<name>.txt`` in the materials directory),
        a dict (``{"model": [...]}``, ``{"n": 1.5, "k": 0}``, ``{"file": ...}``)
        or a :class:`~optitmm.materials.Material`.
    thickness : float
        Layer thickness in m; finite, >= 0 and at most 1 cm. Stored as a float.
    coherent : bool, optional
        Whether the layer is treated coherently. Default is True.
    name : str or None, optional
        Layer name. Default is None (the material's label is used, see
        :attr:`label`).

    Raises
    ------
    ValueError
        If `thickness` is not finite, is negative, or exceeds 1e-2 m (1 cm), which
        usually means it was not given in metres.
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
        """Layer name, or the material's default display name if no name was given."""
        return self.name or material_label(self.material)


@dataclass(frozen=True)
class Stack:
    """Ordered layers between a semi-infinite incident medium and exit medium.

    Layer names are made unique by appending ``_2``, ``_3``, ... to repeated
    labels. A :class:`UserWarning` is issued for layers marked incoherent but
    thinner than :data:`MIN_INCOHERENT_THICKNESS`, which are solved coherently.

    Parameters
    ----------
    layers : sequence of Layer
        The layers, in the order light passes through them (at least one).
        Stored as a tuple.
    incident : str, dict or Material, optional
        Incident medium material reference. Default is ``"Air"``.
    exit : str, dict or Material, optional
        Exit medium material reference. Default is ``"Air"``.

    Attributes
    ----------
    names : tuple of str
        Unique layer names, front to back.

    Raises
    ------
    ValueError
        If `layers` is empty or the layer names are not unique.
    TypeError
        If an element of `layers` is not a :class:`Layer`.
    """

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
        """Layer thicknesses in m, front to back."""
        return np.array([layer.thickness for layer in self.layers])

    @property
    def incoherent(self) -> tuple[bool, ...]:
        """Per-layer flags: solved incoherently (marked incoherent, >= 1 um)."""
        return incoherent_flags(self.layers)

    def incoherent_for(self, thicknesses) -> tuple[bool, ...]:
        """As :attr:`incoherent`, for other (concrete) thicknesses, e.g. in a sweep.

        Parameters
        ----------
        thicknesses : array_like
            Layer thicknesses in m, one per layer.

        Returns
        -------
        flags : tuple of bool
            One flag per layer, True where the layer is solved incoherently.
        """
        return incoherent_flags(self.layers, thicknesses)

    def index(self, name: str | int) -> int:
        """Index of a layer given its name (or an index, passed through).

        Parameters
        ----------
        name : str or int
            Layer name (see :attr:`names`) or integer index; negative indices count
            from the back.

        Returns
        -------
        index : int
            Non-negative layer index.

        Raises
        ------
        IndexError
            If an integer index is out of range.
        KeyError
            If no layer has the given name.
        """
        if isinstance(name, (int, np.integer)):
            if not -len(self.layers) <= name < len(self.layers):
                raise IndexError(f"Layer index {name} out of range")
            return int(name) % len(self.layers)
        try:
            return self.names.index(name)
        except ValueError:
            raise KeyError(f"No layer named '{name}'. Layers: {list(self.names)}") from None

    def with_thickness(self, name: str | int, thickness: float) -> "Stack":
        """Return a copy of the stack with one layer's thickness changed.

        The modified layer keeps its current name from :attr:`names`.

        Parameters
        ----------
        name : str or int
            Layer name or index (see :meth:`index`).
        thickness : float
            New thickness in m.

        Returns
        -------
        stack : Stack
            The new stack.
        """
        i = self.index(name)
        layers = list(self.layers)
        layers[i] = replace(layers[i], thickness=thickness, name=self.names[i])
        return Stack(layers, self.incident, self.exit)

    def reversed(self) -> "Stack":
        """The same stack seen from the exit side (layer names are kept).

        Returns
        -------
        stack : Stack
            A stack with the layers in reverse order and the incident and exit
            media swapped.
        """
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
