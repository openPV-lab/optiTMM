"""Writing results as SIMsalabim-style text files.

Each table has a single header line of space-separated column names (no comment
character) followed by the values in ``%.6e`` format. Units are SI; see
``docs/source/units_and_files.md``.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np

from .run import RunResult, SweepResult


def _write_table(path: Path, header: list[str], columns: list[np.ndarray]) -> None:
    """Write columns as a text table with a one-line header of column names.

    Parameters
    ----------
    path : pathlib.Path
        File to write.
    header : list of str
        Column names.
    columns : list of numpy.ndarray
        Column values, all of the same length.
    """
    data = np.column_stack([np.asarray(c, dtype=float) for c in columns])
    np.savetxt(path, data, fmt="%.6e", header=" ".join(header), comments="")


def write_rta(result: RunResult, path: Path) -> None:
    """Write ``RTA.txt``-style reflectance, transmittance and layer absorptance.

    Columns are ``lambda R T A_<layer> ...``, with ``lambda`` in m and one absorptance
    column per layer in stack order.

    Parameters
    ----------
    result : RunResult
        The forward-solve result.
    path : pathlib.Path
        File to write.
    """
    names = [f"A_{n}" for n in result.layer_names]
    _write_table(path, ["lambda", "R", "T", *names], [result.wavelengths, result.R, result.T, *result.A])


def write_generation_profiles(result: RunResult, outdir: Path) -> list[Path]:
    """Write the generation profile of each subcell, or of all layers without subcells.

    Files are ``gen_profile_<subcell>.txt`` (x measured from the start of the subcell)
    or, without subcells, ``gen_profile.txt`` covering every layer. Columns are ``x G_ehp``
    with x in m and G in m^-3 s^-1. Needs an illumination spectrum.

    Parameters
    ----------
    result : RunResult
        The forward-solve result.
    outdir : pathlib.Path
        Directory to write into.

    Returns
    -------
    written : list of pathlib.Path
        The files written.
    """
    written = []
    targets = list(result.run.subcells) or [None]
    for subcell in targets:
        x, G = result.generation_profile(subcell)
        path = outdir / ("gen_profile.txt" if subcell is None else f"gen_profile_{subcell}.txt")
        _write_table(path, ["x", "G_ehp"], [x, G])
        written.append(path)
    return written


def summary_lines(result: RunResult, sweep: SweepResult | None = None) -> list[str]:
    """Lines of ``summary.txt``: Jsc_max values, current mismatch, AVT and LUE.

    The first lines are comments giving the stack and the current units (A/m^2). Each
    following line is ``key value``; quantities that are not available (no subcells,
    fewer than two subcells, no photopic data) are omitted. Without an illumination
    spectrum only a comment saying so is added.

    Parameters
    ----------
    result : RunResult
        The forward-solve result.
    sweep : SweepResult, optional
        Accepted but not used. Default is None.

    Returns
    -------
    lines : list of str
        The summary lines, without newlines.
    """
    lines = [f"# stack: {result.run.stack}", "# units: A/m^2 for currents"]
    if result.has_illumination:
        for name, j in result.jsc_layers.items():
            lines.append(f"Jsc_max_layer_{name} {j:.6e}")
        for name, j in result.jsc_subcells.items():
            lines.append(f"Jsc_max_subcell_{name} {j:.6e}")
        if result.jsc_parasitic is not None:
            lines.append(f"Jsc_parasitic {result.jsc_parasitic:.6e}")
        if result.current_mismatch is not None:
            lines.append(f"current_mismatch {result.current_mismatch:.6e}")
        if result.avt is not None:
            lines.append(f"AVT {result.avt:.6e}")
        if result.lue is not None:
            lines.append(f"LUE {result.lue:.6e}")
    else:
        lines.append("# no illumination spectrum: currents and generation not computed")
    return lines


def write_sweep(sweep: SweepResult, path: Path) -> None:
    """Write ``sweep.txt``: Jsc_max versus the swept thickness.

    Columns are ``thickness Jsc_<subcell> ...`` (thickness in m, currents in A/m^2), or
    one ``Jsc_<layer>`` column per layer when the run has no subcells.

    Parameters
    ----------
    sweep : SweepResult
        The sweep result.
    path : pathlib.Path
        File to write.
    """
    js = sweep.jsc_subcells or sweep.jsc_layers
    _write_table(path, ["thickness", *[f"Jsc_{k}" for k in js]], [sweep.values, *js.values()])


def write_outputs(result: RunResult, outdir: str | os.PathLike, source: str | os.PathLike | None = None,
                  sweep: SweepResult | None = None, plot: bool = False) -> list[Path]:
    """Write RTA, generation-profile, summary and sweep files and copy the run file.

    ``RTA.txt`` and ``summary.txt`` are always written; the generation profiles only
    with an illumination spectrum, and ``sweep.txt`` only with a sweep and an
    illumination spectrum. The run file is copied to ``run.yaml`` unless it already is
    that file. With ``plot`` the PNG plots of :func:`~optitmm.plotting.plot_result` are
    added.

    Parameters
    ----------
    result : RunResult
        The forward-solve result.
    outdir : str or os.PathLike
        Output directory; created (with parents) if needed.
    source : str or os.PathLike, optional
        The run file to copy to ``run.yaml``. Default is None (no copy).
    sweep : SweepResult, optional
        Sweep result to write to ``sweep.txt``. Default is None.
    plot : bool, optional
        Also write PNG plots (needs matplotlib). Default is False.

    Returns
    -------
    written : list of pathlib.Path
        The files written.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    written = [outdir / "RTA.txt"]
    write_rta(result, written[0])
    if result.has_illumination:
        written += write_generation_profiles(result, outdir)
    summary = outdir / "summary.txt"
    summary.write_text("\n".join(summary_lines(result, sweep)) + "\n")
    written.append(summary)
    if sweep is not None and result.has_illumination:
        written.append(outdir / "sweep.txt")
        write_sweep(sweep, written[-1])
    if source is not None:
        dest = outdir / "run.yaml"
        if Path(source).resolve() != dest.resolve():
            shutil.copyfile(source, dest)
            written.append(dest)
    if plot:
        from .plotting import plot_result

        written += plot_result(result, outdir, sweep)
    return written
