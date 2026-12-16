.. image:: ../logo/optiTMM_logo.png
   :alt: optiTMM logo
   :width: 200px
   :align: left

|

optiTMM: JAX transfer-matrix optics for solar cells
===================================================

|
|

Welcome to the optiTMM documentation!

**optiTMM** computes the optics of thin-film and wafer solar cells (OPV, perovskite, Si and tandems) with the transfer-matrix method, written in `JAX <https://docs.jax.dev>`_. It also recovers physical n,k from measured reflectance and transmittance spectra. It uses SIMsalabim's units and file formats throughout, and it is the optics engine behind the transfer-matrix and NKFinder agents of `optimPV <https://github.com/openPV-lab/optimPV>`_.

Authors
-------
- `Vincent M. Le Corre <https://github.com/VMLC-PV>`_

Institution
-----------
.. image:: ../logo/sdu_logo.jpg
   :alt: SDU logo
   :width: 100px

CAPE - Centre for Advanced Photovoltaics and Thin-film Energy Devices, University of Southern Denmark, Denmark

Description
-----------
optiTMM has two parts:

1. **Forward simulation** of a known stack:

   - reflectance, transmittance and the absorptance of every layer
   - coherent layers, and incoherent ones (glass, wafers) anywhere in the stack
   - any angle; s, p or unpolarized light; lit from the front or the back
   - **analytic** absorption profiles and generation rate G(x), with no spatial grid
   - Jsc_max per layer and per subcell, parasitic absorption, current mismatch, AVT and LUE
   - thickness sweeps in one compiled call, and gradients with respect to thicknesses, n,k and angle

2. **n,k inversion** from R/T spectra, in the spirit of NKFinder but gradient-based and Kramers–Kronig consistent, in three stages:

   - a thickness search
   - a dispersion-model fit (Tauc–Lorentz, Cody–Lorentz, Gaussian, Lorentz, Drude, …) with uncertainties
   - a KK-consistent refinement of n and k

Inputs and outputs follow `SIMsalabim <https://github.com/kostergroup/SIMsalabim>`_: SI units, ``nk_<name>.txt`` material files and ``AM15G.txt`` spectra. The generation profiles optiTMM writes can be read directly by SIMsalabim as ``genProfile``.

Installation
------------
.. code-block:: bash

    pip install git+https://github.com/openPV-lab/optiTMM

See :doc:`installation` for uv, conda, optional extras and GPU support.

Disclaimer
----------
This package is still under development. If you find any bugs or have any questions, please contact us.

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   installation
   getting_started
   change_log

.. toctree::
   :maxdepth: 2
   :caption: User guide:

   units_and_files
   materials
   forward_simulation
   yaml_and_cli
   inversion
   optimpv_agents

.. toctree::
   :maxdepth: 2
   :caption: Forward simulations:

   examples/01_stanford_style_forward.ipynb
   examples/05_refractiveindex_info.ipynb

.. toctree::
   :maxdepth: 2
   :caption: n,k inversion:

   examples/02_nkfinder_style_inversion.ipynb
   examples/03_inversion_tutorial.ipynb
   examples/04_inversion_optimpv_agents.ipynb

.. toctree::
   :maxdepth: 2
   :caption: Notebook gallery:

   Notebook_Gallery

.. toctree::
   :maxdepth: 2
   :caption: Physics:

   theory
   validation
   glossary

.. toctree::
   :maxdepth: 2
   :caption: API:

   modules
