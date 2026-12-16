"""Command line: ``optitmm run device.yaml [--out DIR] [--plot]``.

``optitmm run`` performs the forward solve (and sweep, if any) of a YAML run file and
writes the outputs with :func:`~optitmm.io.write_outputs`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import ConfigError, load_run
from .io import write_outputs
from .materials import MaterialError


def _cmd_run(args) -> int:
    """Run ``optitmm run``: forward solve, optional sweep, write outputs.

    Prints each subcell's (or, without subcells, each layer's) Jsc_max in mA/cm^2
    when the run has an illumination, and the number of files written. The output
    directory defaults to the run file's path without its suffix.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments with ``file``, ``out`` and ``plot``.

    Returns
    -------
    status : int
        Exit status, 0.
    """
    run = load_run(args.file)
    result = run.solve()
    sweep = run.run_sweep(run.sweep.layer, run.sweep.values) if run.sweep else None
    outdir = Path(args.out) if args.out else Path(args.file).with_suffix("")
    written = write_outputs(result, outdir, source=args.file, sweep=sweep, plot=args.plot)
    if result.has_illumination:
        for name, j in (result.jsc_subcells or result.jsc_layers).items():
            print(f"Jsc_max {name}: {j * 0.1:.3f} mA/cm^2")
    print(f"Wrote {len(written)} files to {outdir}")
    return 0


def main(argv=None) -> int:
    """Entry point of the ``optitmm`` command.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments without the program name. Default is
        ``sys.argv[1:]``.

    Returns
    -------
    status : int
        Exit status: 0 on success, 2 if the run file or a material cannot be read
        (:class:`ConfigError`, :class:`MaterialError` or ``FileNotFoundError``,
        reported on stderr).
    """
    parser = argparse.ArgumentParser(prog="optitmm", description="JAX transfer-matrix optics")
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run", help="forward solve of a YAML run file")
    p_run.add_argument("file", help="YAML run file")
    p_run.add_argument("--out", help="output directory (default: next to the run file)")
    p_run.add_argument("--plot", action="store_true", help="also write PNG plots")
    p_run.set_defaults(func=_cmd_run)
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ConfigError, MaterialError, FileNotFoundError) as exc:
        print(f"optitmm: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
