"""Optional plots (requires matplotlib: pip install optitmm[plot])."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def plot_result(result, outdir, sweep=None) -> list[Path]:
    """Plot a forward-solve result (and sweep) to PNG files.

    Writes ``RTA.png`` (R, layer absorptances and T stacked versus wavelength in nm);
    with an illumination spectrum also ``generation.png`` (G versus position in nm, one
    curve per subcell or one over all layers); and with a sweep and an illumination
    spectrum ``sweep.png`` (Jsc_max in mA/cm^2 versus the swept thickness in nm, per
    subcell or, without subcells, per layer). Uses the non-interactive ``Agg`` backend.

    Parameters
    ----------
    result : RunResult
        The forward-solve result.
    outdir : str or os.PathLike
        Directory to write into; must exist.
    sweep : SweepResult, optional
        Sweep result to plot. Default is None.

    Returns
    -------
    written : list of pathlib.Path
        The PNG files written.

    Raises
    ------
    ImportError
        If matplotlib is not installed.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Plotting needs matplotlib: pip install 'optitmm[plot]'") from exc

    outdir = Path(outdir)
    written = []
    wl = result.wavelengths * 1e9

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.stackplot(wl, result.R, *result.A, result.T,
                 labels=["R", *result.layer_names, "T"], alpha=0.85)
    ax.set(xlabel="Wavelength (nm)", ylabel="Fraction of incident light", xlim=(wl[0], wl[-1]), ylim=(0, 1))
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8, frameon=False)
    fig.tight_layout()
    written.append(outdir / "RTA.png")
    fig.savefig(written[-1], dpi=150)
    plt.close(fig)

    if result.has_illumination:
        fig, ax = plt.subplots(figsize=(7, 4))
        for subcell in list(result.run.subcells) or [None]:
            x, G = result.generation_profile(subcell)
            ax.plot(x * 1e9, G, label=subcell or "all layers")
        ax.set(xlabel="Position (nm)", ylabel=r"G (m$^{-3}$ s$^{-1}$)")
        ax.legend(frameon=False)
        fig.tight_layout()
        written.append(outdir / "generation.png")
        fig.savefig(written[-1], dpi=150)
        plt.close(fig)

    if sweep is not None and result.has_illumination:
        fig, ax = plt.subplots(figsize=(6, 4))
        js = sweep.jsc_subcells or sweep.jsc_layers
        for name, j in js.items():
            ax.plot(sweep.values * 1e9, np.asarray(j) * 0.1, label=name)  # A/m^2 -> mA/cm^2
        ax.set(xlabel=f"{sweep.layer} thickness (nm)", ylabel=r"$J_{sc,max}$ (mA cm$^{-2}$)")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        written.append(outdir / "sweep.png")
        fig.savefig(written[-1], dpi=150)
        plt.close(fig)
    return written
