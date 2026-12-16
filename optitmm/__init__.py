"""optiTMM: JAX transfer-matrix optics for solar cells.

Importing optitmm switches JAX to 64-bit floats; call :func:`use_float32` to opt out.
"""

import jax

jax.config.update("jax_enable_x64", True)

from .config import ConfigError, load_run, run_from_dict  # noqa: E402
from .core import OpticalResult, solve_arrays  # noqa: E402
from .materials import (  # noqa: E402
    ConstantMaterial,
    DispersionModel,
    Material,
    MaterialError,
    MaterialLibrary,
    TabulatedMaterial,
    Term,
    load_nk_file,
    write_nk_file,
)
from .run import Run, RunResult, Spectrum, SweepResult, wavelength_range  # noqa: E402
from .stack import Layer, Stack  # noqa: E402

__version__ = "0.1.0"


def use_float32() -> None:
    """Switch JAX to 32-bit floats.

    Faster on GPU, less robust. Call before solving.
    """
    jax.config.update("jax_enable_x64", False)


def use_float64() -> None:
    """Switch JAX back to 64-bit floats (the default).

    Undoes :func:`use_float32`.
    """
    jax.config.update("jax_enable_x64", True)
