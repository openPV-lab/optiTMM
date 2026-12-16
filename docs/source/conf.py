# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html
#
# Build from the repository root:  uv run sphinx-build docs/source docs/build
# (or `make html` in docs/). The notebooks in ../../notebooks are copied to
# examples/ at build time and rendered without being executed.
import os
import shutil
import sys
from pathlib import Path

# import optitmm from the source tree
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import optitmm  # noqa: E402

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = 'optiTMM'
copyright = '2026, Vincent M. Le Corre'
author = 'Vincent M. Le Corre'
release = optitmm.__version__

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = ['myst_parser',
              "sphinx.ext.viewcode",
              "sphinx.ext.autodoc",
              "sphinx.ext.napoleon",
              "sphinx.ext.todo",
              "sphinx.ext.intersphinx",
              "nbsphinx",
              "sphinx_gallery.load_style",
              "IPython.sphinxext.ipython_console_highlighting",
              "sphinx.ext.mathjax",  # Maths visualization
              "sphinx_copybutton",
              "notfound.extension",
              ]

templates_path = ['_templates']
exclude_patterns = ['_build', '**.ipynb_checkpoints']
source_suffix = {
    '.rst': 'restructuredtext',
    '.md': 'markdown',
}

myst_enable_extensions = ["dollarmath", "colon_fence"]
myst_heading_anchors = 3

autodoc_member_order = 'bysource'
autodoc_typehints = 'description'
napoleon_numpy_docstring = True
napoleon_use_ivar = True  # Attributes sections as :ivar:, no duplicates of autodoc members
intersphinx_mapping = {
    'python': ('https://docs.python.org/3', None),
    'numpy': ('https://numpy.org/doc/stable/', None),
    'jax': ('https://docs.jax.dev/en/latest/', None),
}

# -- Notebooks ---------------------------------------------------------------
# Copy the repository notebooks into examples/ (like optimPV and pySIMsalabim,
# which keep them in docs/source/examples) so there is a single source of truth.
examples = Path(__file__).parent / 'examples'
examples.mkdir(exist_ok=True)
for nb in sorted((ROOT / 'notebooks').glob('*.ipynb')):
    shutil.copy2(nb, examples / nb.name)

nbsphinx_execute = 'never'  # so we don't run the notebooks

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

# ensure custom.css lives in _static/css for HTML builds
src = Path(__file__).parent / 'custom.css'
dest_dir = Path(__file__).parent / '_static' / 'css'
dest_dir.mkdir(parents=True, exist_ok=True)
shutil.copy2(src, dest_dir / 'custom.css')

html_theme = 'sphinx_rtd_theme'
html_static_path = ['_static']
html_logo = "optiTMM_logo.png"
html_theme_options = {
    'logo_only': True,
}
# load a custom CSS to size the logo
html_css_files = [
    'css/custom.css',
]

html_context = {
    "display_github": True,  # Integrate GitHub
    "github_user": "openPV-lab",
    "github_repo": "optiTMM",
    "github_version": "main",
    "conf_py_path": "/docs/source/",  # Path in the checkout to the docs root
}
