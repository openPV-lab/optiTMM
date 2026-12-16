"""Synthetic SIMsalabim-style data files for tests (no third-party data needed)."""

import numpy as np
import pytest

import optitmm  # noqa: F401


def _write(path, header, *cols):
    np.savetxt(path, np.column_stack(cols), fmt="%.8e", header=header, comments="")


@pytest.fixture
def data_dir(tmp_path):
    wl = np.arange(280e-9, 1201e-9, 5e-9)
    E = 1239.84193e-9 / wl  # eV
    # Absorber with a band edge at 1.6 eV, transparent glass, lossy TCO, metal.
    k_abs = 0.6 / (1 + np.exp((1.6 - E) / 0.05))
    _write(tmp_path / "nk_Absorber.txt", "lambda n k", wl, 2.0 + 0.1 * k_abs, k_abs)
    _write(tmp_path / "nk_Glass.txt", "lambda n k", wl, 1.52 + 0 * wl, 0 * wl)
    _write(tmp_path / "nk_TCO.txt", "lambda n k", wl, 1.9 + 0 * wl, 0.01 + 0 * wl)
    _write(tmp_path / "nk_Metal.txt", "lambda n k", wl, 0.1 + 0 * wl, 4.0 + 0 * wl)
    _write(tmp_path / "nk_Si.txt", "lambda n k", wl, 3.6 + 0 * wl,
           0.02 / (1 + np.exp((1.12 - E) / 0.03)))
    # Smooth sun-like spectrum (W m^-2 m^-1) and a Gaussian photopic curve.
    irr = 1.5e9 * np.exp(-(((wl - 600e-9) / 300e-9) ** 2))
    _write(tmp_path / "AM15G.txt", "lambda I", wl, irr)
    _write(tmp_path / "photopic.txt", "lambda photopic", wl, np.exp(-(((wl - 555e-9) / 50e-9) ** 2)))
    return tmp_path
