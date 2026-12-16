Installation
================================

optiTMM needs Python 3.11 or newer. Its dependencies are JAX, NumPy, SciPy and PyYAML.

With pip
**********************
Install optiTMM from the GitHub repository:

.. code-block:: bash

    pip install git+https://github.com/openPV-lab/optiTMM

or clone the repository and install it in editable mode, with the plotting extra:

.. code-block:: bash

    git clone https://github.com/openPV-lab/optiTMM
    cd optiTMM
    pip install -e ".[plot]"

With uv
**********************
The repository is set up for `uv <https://docs.astral.sh/uv/>`_, which creates the environment and installs the locked dependencies, including the test tools:

.. code-block:: bash

    uv sync --extra plot

With conda
**********************
.. code-block:: bash

    conda create -n optitmm python=3.11
    conda activate optitmm
    pip install -e ".[plot]"

if you want you can also clone your base environment by replacing the first line with:

.. code-block:: bash

    conda create -n optitmm --clone base

Optional extras
**********************
.. list-table::
   :header-rows: 1

   * - Extra
     - Installs
     - Needed for
   * - ``plot``
     - matplotlib
     - ``optitmm run --plot`` and the notebooks
   * - ``docs``
     - Sphinx, nbsphinx, MyST and the theme
     - building this documentation

The optimPV agents (:doc:`optimpv_agents`) also need `optimPV <https://github.com/openPV-lab/optimPV>`_. The Bayesian example uses `numpyro <https://num.pyro.ai>`_.

Precision and GPUs
**********************
Importing ``optitmm`` switches JAX to 64-bit floats. That is the default because it is the robust choice for thick absorbing layers and for inversion. Call ``optitmm.use_float32()`` before solving for faster runs on a GPU; on a full device stack float32 stays within 1e-4 of float64 (see :doc:`validation`).

optiTMM runs on CPU out of the box. For a GPU, install the CUDA build of JAX as described in the `JAX installation guide <https://docs.jax.dev/en/latest/installation.html>`_.

Optical data
**********************
optiTMM reads SIMsalabim-style ``nk_<name>.txt`` files. The repository ships three sets in ``data/``:

- ``data/simsalabim``: n,k data from SIMsalabim, and the AM1.5G spectrum
- ``data/nkfinder``: the NKFinder example spectra
- ``data/refractiveindex``: a starter set converted from refractiveindex.info

Each set comes with its sources and licences. :doc:`materials` explains how to add your own, including from `refractiveindex.info <https://refractiveindex.info>`_.

Testing
**********************
The physics of the solver is validated against closed-form optics, exact physical rules, Byrnes' ``tmm`` and pinned device results, as described in :doc:`validation`. Run the tests with:

.. code-block:: bash

    uv run pytest

``uv run pytest -m "not slow"`` skips the slow tests (inversion round trips, uncertainty calibration and second-order gradients) and takes about a minute.

Building the documentation
**************************
.. code-block:: bash

    uv sync --extra docs
    uv run sphinx-build docs/source docs/build

The figures of :doc:`validation` are regenerated with ``uv run python docs/scripts/make_validation_figures.py``.
