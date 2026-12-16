"""Writing results as SIMsalabim-style text files."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np

from .run import RunResult, SweepResult


def _write_table(path: Path, header: list[str], columns: list[np.ndarray]) -> None:
    data = np.column_stack([np.asarray(c, dtype=float) for c in columns])
    np.savetxt(path, data, fmt="%.6e", header=" ".join(header), comments="")


def write_rta(result: RunResult, path: Path) -> None:
    names = [f"A_{n}" for n in result.layer_names]
    _write_table(path, ["lambda", "R", "T", *names], [result.wavelengths, result.R, result.T, *result.A])


def write_generation_profiles(result: RunResult, outdir: Path) -> list[Path]:
    written = []
    targets = list(result.run.subcells) or [None]
    for subcell in targets:
        x, G = result.generation_profile(subcell)
        path = outdir / ("gen_profile.txt" if subcell is None else f"gen_profile_{subcell}.txt")
        _write_table(path, ["x", "G_ehp"], [x, G])
        written.append(path)
    return written


def summary_lines(result: RunResult, sweep: SweepResult | None = None) -> list[str]:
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
    js = sweep.jsc_subcells or sweep.jsc_layers
    _write_table(path, ["thickness", *[f"Jsc_{k}" for k in js]], [sweep.values, *js.values()])


def write_outputs(result: RunResult, outdir: str | os.PathLike, source: str | os.PathLike | None = None,
                  sweep: SweepResult | None = None, plot: bool = False) -> list[Path]:
    """Write RTA.txt, gen_profile*.txt, summary.txt, sweep.txt and a copy of the run file."""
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
