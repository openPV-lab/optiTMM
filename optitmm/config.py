"""YAML run files: build the same Python objects as the API.

A run file is parsed into a :class:`~optitmm.Run` (with its :class:`~optitmm.Stack`,
layers, wavelengths and optional sweep); see ``docs/source/yaml_and_cli.md`` for the
keys and their defaults.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml

from .run import Run, SweepSpec, wavelength_range
from .stack import Layer, Stack


class ConfigError(ValueError):
    """A run file is malformed (unknown key, missing section or invalid value)."""


RUN_KEYS = {
    "materials_dir", "stack", "wavelengths", "illumination", "illumination_side", "angle_deg",
    "polarization", "photopic", "subcells", "sweep", "output",
}


def _num(value, what):
    """Convert ``value`` to float (YAML may read ``1e-9`` as a string).

    Raises
    ------
    ConfigError
        If ``value`` is not a number; the message names it as ``what``.
    """
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ConfigError(f"{what} must be a number, got {value!r}") from None


def _check_keys(mapping: Mapping, allowed: set, where: str):
    """Raise :class:`ConfigError` if ``mapping`` has keys outside ``allowed``."""
    unknown = set(mapping) - allowed
    if unknown:
        raise ConfigError(f"Unknown key(s) {sorted(unknown)} in {where}; allowed: {sorted(allowed)}")


def parse_layer(spec: Mapping[str, Any], i: int) -> Layer:
    """Build a :class:`~optitmm.Layer` from one entry of ``stack.layers``.

    Parameters
    ----------
    spec : mapping
        Layer entry with keys ``material`` and ``thickness`` (in m, required),
        ``coherent`` (default ``True``) and ``name`` (default: the material name).
    i : int
        Index of the entry in ``stack.layers``, used in error messages.

    Returns
    -------
    layer : Layer
        The layer.

    Raises
    ------
    ConfigError
        If ``spec`` is not a mapping, has unknown keys, lacks ``material`` or
        ``thickness``, or the thickness is not a number.
    """
    if not isinstance(spec, Mapping):
        raise ConfigError(f"stack.layers[{i}] must be a mapping, got {spec!r}")
    _check_keys(spec, {"material", "thickness", "coherent", "name"}, f"stack.layers[{i}]")
    if "material" not in spec or "thickness" not in spec:
        raise ConfigError(f"stack.layers[{i}] needs 'material' and 'thickness'")
    return Layer(
        material=spec["material"],
        thickness=_num(spec["thickness"], f"stack.layers[{i}].thickness"),
        coherent=bool(spec.get("coherent", True)),
        name=spec.get("name"),
    )


def parse_stack(spec: Mapping[str, Any]) -> Stack:
    """Build a :class:`~optitmm.Stack` from the ``stack`` section.

    Parameters
    ----------
    spec : mapping
        Section with keys ``layers`` (required, non-empty list, front to back),
        ``incident`` (incident medium, default ``"Air"``) and ``exit`` (exit
        medium, default ``"Air"``).

    Returns
    -------
    stack : Stack
        The stack.

    Raises
    ------
    ConfigError
        If ``spec`` is not a mapping, has unknown keys or has no layers, or a
        layer entry is invalid.
    """
    if not isinstance(spec, Mapping):
        raise ConfigError("'stack' must be a mapping with 'layers'")
    _check_keys(spec, {"incident", "layers", "exit"}, "stack")
    layers = spec.get("layers")
    if not layers:
        raise ConfigError("stack.layers must be a non-empty list")
    return Stack(
        [parse_layer(layer, i) for i, layer in enumerate(layers)],
        incident=spec.get("incident", "Air"),
        exit=spec.get("exit", "Air"),
    )


def parse_wavelengths(spec) -> np.ndarray:
    """Build the wavelength grid from the ``wavelengths`` entry.

    Parameters
    ----------
    spec : mapping or list
        ``{start, stop, step}`` (inclusive, evenly spaced) or an explicit list of
        wavelengths, all in m.

    Returns
    -------
    wavelengths : numpy.ndarray
        Wavelengths in m.

    Raises
    ------
    ConfigError
        If ``spec`` is neither form, has unknown or missing keys, or contains a
        value that is not a number.
    """
    if isinstance(spec, Mapping):
        _check_keys(spec, {"start", "stop", "step"}, "wavelengths")
        try:
            return wavelength_range(*(_num(spec[k], f"wavelengths.{k}") for k in ("start", "stop", "step")))
        except KeyError as exc:
            raise ConfigError(f"wavelengths needs start, stop and step ({exc} missing)") from None
    if isinstance(spec, list):
        return np.array([_num(v, "wavelengths entry") for v in spec])
    raise ConfigError("wavelengths must be {start, stop, step} or a list (in m)")


def parse_sweep(spec) -> SweepSpec:
    """Build a sweep from the ``sweep`` entry.

    Parameters
    ----------
    spec : mapping
        ``{layer, start, stop, num}`` (evenly spaced values, inclusive) or
        ``{layer, values: [...]}``; ``values`` takes precedence if both are given.

    Returns
    -------
    sweep : SweepSpec
        Layer name and the values to sweep (thicknesses in m).

    Raises
    ------
    ConfigError
        If ``spec`` is not a mapping with ``layer``, has unknown keys, lacks
        ``start``, ``stop`` or ``num`` without ``values``, or contains a value
        that is not a number.
    """
    if not isinstance(spec, Mapping) or "layer" not in spec:
        raise ConfigError("sweep needs 'layer' and either start/stop/num or values")
    _check_keys(spec, {"layer", "start", "stop", "num", "values"}, "sweep")
    if "values" in spec:
        values = np.array([_num(v, "sweep value") for v in spec["values"]])
    else:
        try:
            values = np.linspace(_num(spec["start"], "sweep.start"), _num(spec["stop"], "sweep.stop"),
                                 int(spec["num"]))
        except KeyError as exc:
            raise ConfigError(f"sweep needs start, stop and num ({exc} missing)") from None
    return SweepSpec(str(spec["layer"]), values)


def run_from_dict(cfg: Mapping[str, Any], base_dir: str | os.PathLike = ".") -> Run:
    """Build a :class:`~optitmm.Run` from a parsed run file.

    Only ``stack`` is required. Defaults: ``materials_dir`` ``"."`` (relative to
    ``base_dir``), ``illumination`` ``"AM15G"``, ``illumination_side`` ``"front"``,
    ``angle_deg`` ``0``, ``polarization`` ``"unpolarized"``, no ``photopic``,
    ``subcells`` or ``sweep``, ``output.points_per_layer`` ``100``; ``wavelengths``
    defaults to the :class:`~optitmm.Run` default (300-1000 nm, 1 nm step).

    Parameters
    ----------
    cfg : mapping
        Top-level run-file mapping (keys in :data:`RUN_KEYS`).
    base_dir : str or os.PathLike, optional
        Directory against which ``materials_dir`` is resolved. Default is ``"."``.

    Returns
    -------
    run : Run
        The run, ready for :meth:`~optitmm.Run.solve`.

    Raises
    ------
    ConfigError
        If ``cfg`` is not a mapping, has unknown keys, lacks ``stack``, contains
        an invalid entry, or :class:`~optitmm.Run` rejects the values
        (``ValueError`` or ``KeyError``).
    """
    if not isinstance(cfg, Mapping):
        raise ConfigError("A run file must be a mapping at the top level")
    _check_keys(cfg, RUN_KEYS, "run file")
    if "stack" not in cfg:
        raise ConfigError("A run file needs a 'stack' section")
    base_dir = Path(base_dir)
    materials_dir = base_dir / cfg.get("materials_dir", ".")
    output = cfg.get("output") or {}
    _check_keys(output, {"points_per_layer", "step"}, "output")
    kwargs: dict[str, Any] = dict(
        stack=parse_stack(cfg["stack"]),
        materials_dir=materials_dir,
        illumination=cfg.get("illumination", "AM15G"),
        illumination_side=cfg.get("illumination_side", "front"),
        angle_deg=_num(cfg.get("angle_deg", 0.0), "angle_deg"),
        polarization=cfg.get("polarization", "unpolarized"),
        photopic=cfg.get("photopic"),
        subcells=cfg.get("subcells"),
        points_per_layer=int(output.get("points_per_layer", 100)),
        profile_step=_num(output["step"], "output.step") if "step" in output else None,
    )
    if "wavelengths" in cfg:
        kwargs["wavelengths"] = parse_wavelengths(cfg["wavelengths"])
    if "sweep" in cfg:
        kwargs["sweep"] = parse_sweep(cfg["sweep"])
    try:
        return Run(**kwargs)
    except (ValueError, KeyError) as exc:
        raise ConfigError(str(exc)) from exc


def load_run(path: str | os.PathLike) -> Run:
    """Load a YAML run file.

    Relative paths are resolved from the file's directory.

    Parameters
    ----------
    path : str or os.PathLike
        The YAML run file.

    Returns
    -------
    run : Run
        The run described by the file.
    """
    path = Path(path)
    with path.open() as fh:
        cfg = yaml.safe_load(fh)
    return run_from_dict(cfg, path.parent)
